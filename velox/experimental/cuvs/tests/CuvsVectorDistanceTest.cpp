/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cmath>
#include <limits>

#include "velox/experimental/cuvs/CuvsVectorDistance.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/tests/utils/FunctionBaseTest.h"

namespace facebook::velox::functions::prestosql {
namespace {

constexpr vector_size_t kRows = 1024;
constexpr vector_size_t kWidth = 512;

class CuvsVectorDistanceTest : public test::FunctionBaseTest {
 protected:
  static void SetUpTestCase() {
    test::FunctionBaseTest::SetUpTestCase();
    registerCuvsVectorDistanceFunctions();
  }

  template <typename T>
  void checkMetrics() {
    auto left = makeArrayVector<T>(
        kRows,
        [](auto) { return kWidth; },
        [](auto row, auto feature) { return feature == row % kWidth ? 2 : 0; });
    auto right = makeArrayVector<T>(
        kRows,
        [](auto) { return kWidth; },
        [](auto row, auto feature) {
          return feature == row % kWidth ? -3 : 1;
        });
    auto literal = BaseVector::wrapInConstant(kRows, 0, right);

    const auto check = [&](const RowVectorPtr& input, bool broadcast) {
      const auto cosine =
          evaluate<SimpleVector<T>>("cosine_similarity(c0, c1)", input);
      const auto dot = evaluate<SimpleVector<T>>("dot_product(c0, c1)", input);
      const auto squaredDistance =
          evaluate<SimpleVector<T>>("l2_squared(c0, c1)", input);
      for (auto row = 0; row < kRows; ++row) {
        const auto value = !broadcast || row % kWidth == 0 ? -3 : 1;
        ASSERT_FALSE(cosine->isNullAt(row));
        ASSERT_FALSE(dot->isNullAt(row));
        ASSERT_FALSE(squaredDistance->isNullAt(row));
        EXPECT_NEAR(cosine->valueAt(row), value / std::sqrt(kWidth + 8), 1e-6);
        EXPECT_EQ(dot->valueAt(row), 2 * value);
        EXPECT_EQ(squaredDistance->valueAt(row), kWidth + 12 - 4 * value);
      }
    };
    check(makeRowVector({left, right}), false);
    check(makeRowVector({left, literal}), true);
    check(makeRowVector({literal, left}), true);
  }
};

TEST_F(CuvsVectorDistanceTest, metricsAndBroadcast) {
  checkMetrics<float>();
  checkMetrics<double>();
}

TEST_F(CuvsVectorDistanceTest, cosineRoundingAndNaNs) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }
  auto left = makeArrayVector<float>(
      kRows,
      [](auto) { return kWidth; },
      [](auto row, auto feature) -> float {
        if (feature != 0) {
          return 0;
        }
        switch (row) {
          case 0:
            return 0;
          case 1:
            return 1e-30f;
          case 2:
            return std::numeric_limits<float>::quiet_NaN();
          default:
            return 1;
        }
      });
  auto right = makeArrayVector<float>(
      kRows,
      [](auto) { return kWidth; },
      [](auto feature) -> float {
        return feature % kWidth == 0 ? 1e-9f : (feature % kWidth == 1);
      });
  const auto input = makeRowVector({left, right});
  const auto expression = "cosine_similarity(c0, c1)";

  // A tiny positive similarity rounds away when cuVS returns cosine distance.
  // It lets this test distinguish GPU results from the CPU fallback.
  const auto gpu = evaluate<SimpleVector<float>>(expression, input);
  for (auto row = 0; row < 3; ++row) {
    ASSERT_FALSE(gpu->isNullAt(row));
    EXPECT_TRUE(std::isnan(gpu->valueAt(row)));
  }
  EXPECT_EQ(gpu->valueAt(3), 0.0f);

  const auto broadcast = evaluate<SimpleVector<float>>(
      "cosine_similarity(c0, concat(array[cast(1e-9 as real), cast(1 as real)], "
      "repeat(cast(0 as real), cast(510 as integer))))",
      input);
  EXPECT_EQ(broadcast->valueAt(3), 0.0f);

  SelectivityVector subset(kRows);
  subset.setValid(0, false);
  subset.setValid(kRows - 1, false);
  subset.updateBounds();
  const auto sliced = evaluate<SimpleVector<float>>(expression, input, subset);
  EXPECT_EQ(sliced->valueAt(3), 0.0f);

  subset.setValid(5, false);
  subset.updateBounds();
  const auto cpu = evaluate<SimpleVector<float>>(expression, input, subset);
  EXPECT_FLOAT_EQ(cpu->valueAt(3), 1e-9f);
}

TEST_F(CuvsVectorDistanceTest, registersGpuOverloadsOnlyOnRequest) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }

  const auto input = makeRowVector({
      makeArrayVector<float>({{1, 0}}),
      makeArrayVector<float>({{1e-9f, 1}}),
  });
  const auto expression = "opt_in_cosine_similarity(c0, c1)";

  registerAllScalarFunctions("opt_in_");
  const auto cpu = evaluate<SimpleVector<float>>(expression, input);
  EXPECT_FLOAT_EQ(cpu->valueAt(0), 1e-9f);

  registerCuvsVectorDistanceFunctions("opt_in_");
  const auto gpu = evaluate<SimpleVector<float>>(expression, input);
  // Converting the cuVS distance to similarity rounds this value to zero.
  EXPECT_EQ(gpu->valueAt(0), 0);
}

TEST_F(CuvsVectorDistanceTest, smallBatchesUseCuvs) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }

  const auto check = [this]<typename T>() {
    auto left = makeArrayVector<T>({{1, 0}, {1, 0}});
    const auto tiny = static_cast<T>(1e-9);
    auto right = makeArrayVector<T>({{tiny, 1}, {tiny, 1}});
    auto leftConstant = BaseVector::wrapInConstant(2, 0, left);
    auto rightConstant = BaseVector::wrapInConstant(2, 0, right);

    // Cosine distance rounds to 1 for these vectors, so the similarity
    // returned through cuVS is zero. CPU FAISS returns the tiny positive value.
    for (const auto& input :
         {makeRowVector({left, right}),
          makeRowVector({left, rightConstant}),
          makeRowVector({leftConstant, rightConstant})}) {
      const auto scores =
          evaluate<SimpleVector<T>>("cosine_similarity(c0, c1)", input);
      EXPECT_EQ(scores->valueAt(0), 0);
      EXPECT_EQ(scores->valueAt(1), 0);
    }
  };
  check.operator()<float>();
  check.operator()<double>();
}

TEST_F(CuvsVectorDistanceTest, emptyArraysReturnNaN) {
  const auto empty = makeArrayVector<float>({{}, {}});
  const auto input = makeRowVector({empty, empty});
  for (const char* expression :
       {"cosine_similarity(c0, c1)",
        "dot_product(c0, c1)",
        "l2_squared(c0, c1)"}) {
    const auto scores = evaluate<SimpleVector<float>>(expression, input);
    ASSERT_FALSE(scores->isNullAt(0));
    EXPECT_TRUE(std::isnan(scores->valueAt(0)));
    EXPECT_TRUE(std::isnan(scores->valueAt(1)));
  }
}

TEST_F(CuvsVectorDistanceTest, nullsAndIrregularLengths) {
  auto left = makeArrayVector<double>(
      kRows,
      [](auto row) { return row == 3 ? 1 : kWidth; },
      [](auto) { return 1.0; },
      [](auto row) { return row == 0; },
      [](auto feature) { return feature == kWidth; });
  auto right = makeArrayVector<double>(
      kRows, [](auto) { return kWidth; }, [](auto) { return 2.0; });
  auto literal = BaseVector::wrapInConstant(kRows, 0, right);
  const auto input = makeRowVector({left, literal});
  const auto scores =
      evaluate<SimpleVector<double>>("try(dot_product(c0, c1))", input);
  EXPECT_TRUE(scores->isNullAt(0));
  EXPECT_TRUE(scores->isNullAt(2));
  EXPECT_TRUE(scores->isNullAt(3));
  EXPECT_EQ(scores->valueAt(4), 2 * kWidth);
}

} // namespace
} // namespace facebook::velox::functions::prestosql
