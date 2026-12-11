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

#include "velox/experimental/cuvs/CuvsVectorDistance.h"

#include <folly/Function.h>
#include <folly/ScopeGuard.h>
#include <raft/util/cuda_rt_essentials.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/tests/utils/FunctionBaseTest.h"

namespace facebook::velox::functions::prestosql {
namespace {

constexpr vector_size_t kRows = 1024;
constexpr vector_size_t kWidth = 512;

void withGpuAllocationCounter(
    int& allocations,
    folly::FunctionRef<void()> check,
    folly::FunctionRef<void(int)> beforeAllocate = {}) {
  rmm::mr::cuda_memory_resource upstream;
  auto previousResource = rmm::mr::set_current_device_resource(
      rmm::mr::callback_memory_resource(
          [&](cuda::stream_ref stream, size_t bytes, size_t alignment, void*) {
            ++allocations;
            if (beforeAllocate) {
              beforeAllocate(allocations);
            }
            return upstream.allocate(stream, bytes, alignment);
          },
          [&](cuda::stream_ref stream,
              void* ptr,
              size_t bytes,
              size_t alignment,
              void*) { upstream.deallocate(stream, ptr, bytes, alignment); }));
  SCOPE_EXIT {
    rmm::mr::set_current_device_resource(std::move(previousResource));
  };
  check();
}

class CuvsVectorDistanceTest : public test::FunctionBaseTest {
 protected:
  static void SetUpTestCase() {
    test::FunctionBaseTest::SetUpTestCase();
    registerCuvsVectorDistanceFunctions();
  }

  template <typename Error>
  void checkGpuErrorFallback();

  template <typename T>
  void checkMetrics(const int* gpuAllocations) {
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
      const auto run = [&](const char* sql) {
        const int before = gpuAllocations != nullptr ? *gpuAllocations : 0;
        const auto result = evaluate<SimpleVector<T>>(sql, input);
        if (gpuAllocations != nullptr) {
          EXPECT_GT(*gpuAllocations, before) << sql;
        }
        return result;
      };
      const auto cosine = run("cosine_similarity(c0, c1)");
      const auto dot = run("dot_product(c0, c1)");
      const auto squaredDistance = run("l2_squared(c0, c1)");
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
  int allocations = 0;
  const bool hasGpu = detail::hasCudaDevice();
  const auto check = [&] {
    const auto* gpuAllocations = hasGpu ? &allocations : nullptr;
    checkMetrics<float>(gpuAllocations);
    checkMetrics<double>(gpuAllocations);
  };
  if (hasGpu) {
    withGpuAllocationCounter(allocations, check);
  } else {
    check();
  }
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
  const auto empty = makeArrayVector<float>({{}, {}, {}});
  using Array = std::vector<std::optional<float>>;
  const auto nullable = makeNullableArrayVector<float>(
      std::vector<std::optional<Array>>{Array{}, std::nullopt, Array{}});
  const auto literal = BaseVector::wrapInConstant(3, 0, empty);

  for (const char* expression :
       {"cosine_similarity(c0, c1)",
        "dot_product(c0, c1)",
        "l2_squared(c0, c1)"}) {
    const auto dense = evaluate<SimpleVector<float>>(
        expression, makeRowVector({empty, empty}));
    const auto masked = evaluate<SimpleVector<float>>(
        expression, makeRowVector({nullable, literal}));
    for (auto row : {0, 2}) {
      ASSERT_FALSE(dense->isNullAt(row));
      ASSERT_FALSE(masked->isNullAt(row));
      EXPECT_TRUE(std::isnan(dense->valueAt(row)));
      EXPECT_TRUE(std::isnan(masked->valueAt(row)));
    }
    ASSERT_FALSE(dense->isNullAt(1));
    EXPECT_TRUE(std::isnan(dense->valueAt(1)));
    EXPECT_TRUE(masked->isNullAt(1));
  }
}

TEST_F(CuvsVectorDistanceTest, broadcastsNullableConstant) {
  using Array = std::vector<std::optional<float>>;
  const auto arrays = makeArrayVector<float>({{1, 2, 3}, {4, 5, 6}});
  const auto literals = makeNullableArrayVector<float>(
      std::vector<Array>{{1, 2, 3}, {1, std::nullopt, 3}});
  const auto literal = BaseVector::wrapInConstant(2, 1, literals);
  for (const auto& input :
       {makeRowVector({arrays, literal}), makeRowVector({literal, arrays})}) {
    const auto scores =
        evaluate<SimpleVector<float>>("dot_product(c0, c1)", input);
    EXPECT_TRUE(scores->isNullAt(0));
    EXPECT_TRUE(scores->isNullAt(1));
  }
}

TEST_F(CuvsVectorDistanceTest, contiguousArrayWithNullRow) {
  auto left = makeArrayVector<float>({{1, 0}, {1, 0}, {1, 0}});
  // Keep offsets and sizes contiguous after marking the last array NULL.
  left->setNull(2, true);
  const auto right =
      makeArrayVector<float>({{1e-9f, 1}, {1e-9f, 1}, {1e-9f, 1}});
  const auto scores = evaluate<SimpleVector<float>>(
      "cosine_similarity(c0, c1)", makeRowVector({left, right}));

  const auto expected = detail::hasCudaDevice() ? 0.0f : 1e-9f;
  for (auto row : {0, 1}) {
    ASSERT_FALSE(scores->isNullAt(row));
    EXPECT_FLOAT_EQ(scores->valueAt(row), expected);
  }
  EXPECT_TRUE(scores->isNullAt(2));
}

TEST_F(CuvsVectorDistanceTest, packsSelectedNullableRows) {
  using Array = std::vector<std::optional<double>>;
  const auto left = makeNullableArrayVector<double>({
      Array{0, 1},
      std::nullopt,
      Array{1, std::nullopt},
      Array{0, 0},
      Array{1, 0},
  });
  const auto right = BaseVector::wrapInConstant(
      left->size(), 0, makeArrayVector<double>({{1e-9, 1}}));
  const auto scores = evaluate<SimpleVector<double>>(
      "cosine_similarity(c0, c1)", makeRowVector({left, right}));

  const auto expected =
      detail::hasCudaDevice() ? 0.0 : static_cast<double>(1e-9f);
  ASSERT_FALSE(scores->isNullAt(0));
  EXPECT_DOUBLE_EQ(scores->valueAt(0), 1.0);
  ASSERT_FALSE(scores->isNullAt(4));
  EXPECT_DOUBLE_EQ(scores->valueAt(4), expected);
  EXPECT_TRUE(scores->isNullAt(1));
  EXPECT_TRUE(scores->isNullAt(2));
  ASSERT_FALSE(scores->isNullAt(3));
  EXPECT_TRUE(std::isnan(scores->valueAt(3)));
}

TEST_F(CuvsVectorDistanceTest, slicedElementMask) {
  constexpr vector_size_t kSize = 70;
  constexpr vector_size_t kBegin = 3;
  auto left = makeArrayVector<float>(
      kSize, [](auto) { return 2; }, [](auto, auto i) { return i == 0; });
  left->elements()->setNull(2 * 17 + 1, true);
  left->elements()->setNull(2 * 40, true);
  const auto right = BaseVector::wrapInConstant(
      kSize, 0, makeArrayVector<float>({{1e-9f, 1}}));
  SelectivityVector rows(kSize);
  rows.setValidRange(0, kBegin, false);
  rows.setValid(kSize - 1, false);
  rows.updateBounds();
  const auto scores = evaluate<SimpleVector<float>>(
      "cosine_similarity(c0, c1)", makeRowVector({left, right}), rows);

  const auto expected = detail::hasCudaDevice() ? 0.0f : 1e-9f;
  for (auto row = kBegin; row < kSize - 1; ++row) {
    if (row == 17 || row == 40) {
      EXPECT_TRUE(scores->isNullAt(row)) << row;
    } else {
      ASSERT_FALSE(scores->isNullAt(row)) << row;
      EXPECT_FLOAT_EQ(scores->valueAt(row), expected) << row;
    }
  }
}

TEST_F(CuvsVectorDistanceTest, cuvsCombinesRowAndElementMasks) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }
  const std::array<float, 8> left{1, 2, 3, 4, 5, 6, 7, 8};
  const std::array<float, 8> right{1, 1, 1, 1, 1, 1, 1, 1};
  // NULL array on row 1 and NULL first element on row 2.
  const std::array<uint8_t, 2> rowMask{0b10100000, 0b00000001};
  const std::array<uint8_t, 2> elementMask{0b11000000, 0b00111011};
  std::array<float, 4> scores{};
  std::array<uint32_t, 1> validity{};
  ASSERT_TRUE(
      detail::tryCuvsVectorDistance(
          detail::VectorDistanceMetric::kDotProduct,
          {left, 4, {std::as_bytes(std::span(rowMask)), 5}, {}},
          {right, 4, {}, {std::as_bytes(std::span(elementMask)), 6}},
          2,
          scores,
          validity));
  EXPECT_EQ(validity[0], 0b1001u);
  EXPECT_EQ(scores[0], 3);
  EXPECT_EQ(scores[3], 15);
}

template <typename Error>
void CuvsVectorDistanceTest::checkGpuErrorFallback() {
  const auto left = makeNullableArrayVector<float>(
      std::vector<std::vector<std::optional<float>>>{
          {1, 0}, {1, std::nullopt}});
  const auto right = makeArrayVector<float>({{1e-9f, 1}, {1e-9f, 1}});
  const auto input = makeRowVector({left, right});
  auto expression =
      compileExpression("cosine_similarity(c0, c1)", input->rowType());
  const auto check = [&](float expected) {
    const auto result = evaluate(*expression, input);
    const auto* scores = result->as<SimpleVector<float>>();
    ASSERT_NE(scores, nullptr);
    ASSERT_FALSE(scores->isNullAt(0));
    EXPECT_FLOAT_EQ(scores->valueAt(0), expected);
    EXPECT_TRUE(scores->isNullAt(1));
  };

  int allocations = 0;
  withGpuAllocationCounter(
      allocations,
      [&] {
        // CPU FAISS retains this similarity. cuVS rounds it to zero when Velox
        // converts the cosine distance back to similarity.
        check(1e-9f);
        EXPECT_EQ(allocations, 2);
        check(0.0f);
        EXPECT_EQ(allocations, 4);
      },
      [](int count) {
        // The first allocation holds the operands and scores.
        if (count == 2) {
          throw Error("injected GPU mask allocation failure");
        }
      });
}

TEST_F(CuvsVectorDistanceTest, fallsBackOnMaskAllocationFailure) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }
  checkGpuErrorFallback<rmm::out_of_memory>();
}

TEST_F(CuvsVectorDistanceTest, fallsBackOnRmmCudaError) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }
  checkGpuErrorFallback<rmm::cuda_error>();
}

TEST_F(CuvsVectorDistanceTest, fallsBackOnRaftCudaError) {
  if (!detail::hasCudaDevice()) {
    GTEST_SKIP() << "CUDA device required";
  }
  checkGpuErrorFallback<raft::cuda_error>();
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
