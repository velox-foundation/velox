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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/exec/ToCudf.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/expression/prestosql/VectorDistanceFunctions.h"
#include "velox/experimental/cudf/tests/CudfFunctionBaseTest.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"

#include <fmt/format.h>

#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace facebook::velox;

namespace {

class CudfVectorDistanceFunctionsTest
    : public cudf_velox::CudfFunctionBaseTest {
 protected:
  static void SetUpTestCase() {
    parse::registerTypeResolver();
    functions::prestosql::registerAllScalarFunctions();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    cudf_velox::CudfConfig::getInstance().allowCpuFallback = false;
    cudf_velox::registerCudf();
    // registerCudf() installs the shared builtins only. Presto scalar
    // functions, including the distance kernels, are registered separately.
    cudf_velox::registerPrestoFunctions("");
  }

  static void TearDownTestCase() {
    cudf_velox::unregisterCudf();
  }

  // Random arrays of 'dimensions' elements, with the special rows the CPU
  // treats differently: null arrays, null elements, empty arrays and zero
  // vectors.
  // 'includeEmpty' is false when the other argument has a fixed length, such
  // as a literal. An empty array is a size mismatch, and the CPU function
  // throws instead of returning null.
  template <typename T = float>
  ArrayVectorPtr makeVectors(
      vector_size_t numRows,
      vector_size_t dimensions,
      int seed,
      bool includeEmpty = true) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<T> distribution(T{-1}, T{1});
    std::vector<std::optional<std::vector<std::optional<T>>>> rows;
    for (vector_size_t row = 0; row < numRows; ++row) {
      if (row % 17 == 3) {
        rows.push_back(std::nullopt);
        continue;
      }
      if (includeEmpty && row % 23 == 5) {
        rows.push_back(std::vector<std::optional<T>>{});
        continue;
      }
      std::vector<std::optional<T>> values(dimensions);
      for (auto& value : values) {
        value = row % 29 == 7 ? T{0} : distribution(generator);
      }
      if (row % 31 == 11) {
        values[dimensions / 2] = std::nullopt;
      }
      rows.push_back(std::move(values));
    }
    return makeNullableArrayVector<T>(rows);
  }

  // Evaluates on the CPU and the GPU and compares the results with a
  // tolerance because the two paths sum products in different orders.
  template <typename T = float>
  void assertMatchesCpu(const std::string& sql, const RowVectorPtr& input) {
    SCOPED_TRACE(sql);
    const auto rowType = asRowType(input->type());
    auto exprSet = compileExpression(sql, rowType);
    const auto expected =
        functions::test::FunctionBaseTest::evaluate(*exprSet, input);
    const auto actual = evaluate(makeTypedExpr(sql, rowType), input);
    ASSERT_EQ(actual->size(), expected->size());
    constexpr auto kind =
        std::is_same_v<T, double> ? TypeKind::DOUBLE : TypeKind::REAL;
    ASSERT_EQ(actual->type()->kind(), kind);
    const auto* expectedValues = expected->as<SimpleVector<T>>();
    const auto* actualValues = actual->as<SimpleVector<T>>();
    for (vector_size_t row = 0; row < expected->size(); ++row) {
      ASSERT_EQ(actual->isNullAt(row), expected->isNullAt(row))
          << "row " << row;
      if (expected->isNullAt(row)) {
        continue;
      }
      const auto expectedValue = expectedValues->valueAt(row);
      const auto actualValue = actualValues->valueAt(row);
      if (std::isnan(expectedValue)) {
        EXPECT_TRUE(std::isnan(actualValue)) << "row " << row;
        continue;
      }
      if (std::isinf(expectedValue)) {
        EXPECT_EQ(actualValue, expectedValue) << "row " << row;
        continue;
      }
      EXPECT_NEAR(
          actualValue,
          expectedValue,
          static_cast<T>(1e-4) * std::max(T{1}, std::abs(expectedValue)))
          << "row " << row;
    }
  }

  // Formats a query vector as an array literal of T.
  template <typename T>
  static std::string arrayLiteral(const std::vector<T>& values) {
    const char* sqlType = std::is_same_v<T, double> ? "DOUBLE" : "REAL";
    std::string sql = "ARRAY[";
    for (size_t i = 0; i < values.size(); ++i) {
      sql += fmt::format(
          "{}CAST({} AS {})", i == 0 ? "" : ", ", values[i], sqlType);
    }
    return sql + "]";
  }

  static constexpr const char* kFunctions[]{
      "cosine_similarity",
      "l2_squared",
      "dot_product",
  };
};

// The FAISS-backed CPU implementation rounds DOUBLE inputs to float.
TEST_F(CudfVectorDistanceFunctionsTest, doublePrecisionMatchesCpu) {
  const auto dotInputs = makeRowVector({
      makeArrayVector<double>({{16'777'217.0, -16'777'216.0}}),
      makeArrayVector<double>({{1.0, 1.0}}),
  });
  assertMatchesCpu<double>("dot_product(c0, c1)", dotInputs);
}

TEST_F(CudfVectorDistanceFunctionsTest, cosineExtremeNormsMatchCpu) {
  const auto check = [this]<typename T>() {
    for (const auto value : {T{1e-30}, T{1e30}}) {
      const auto input = makeRowVector({
          makeArrayVector<T>({{value}}),
          makeArrayVector<T>({{value}}),
      });
      assertMatchesCpu<T>("cosine_similarity(c0, c1)", input);
      const auto literal = arrayLiteral<T>({value});
      assertMatchesCpu<T>(
          fmt::format("cosine_similarity(c0, {})", literal), input);
    }
  };
  check.template operator()<float>();
  check.template operator()<double>();
}

TEST_F(CudfVectorDistanceFunctionsTest, coalesceKeepsLazyDistanceOnCpu) {
  const auto input = makeRowVector({
      makeNullableFlatVector<double>({0.8, std::nullopt}),
      makeArrayVector<double>({{1.0, 2.0, 3.0}, {1.0, 2.0}}),
      makeArrayVector<double>({{1.0, 2.0}, {1.0, 2.0}}),
  });
  const std::string sql = "coalesce(c0, abs(dot_product(c1, c2)))";
  const auto rowType = asRowType(input->type());
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr(sql, rowType), execCtx_.queryCtx(), pool()));
  EXPECT_TRUE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("coalesce(dot_product(c1, c2), c0)", rowType),
          execCtx_.queryCtx(),
          pool()));

  auto exprSet = compileExpression(sql, rowType);
  auto result = functions::test::FunctionBaseTest::evaluate(*exprSet, input);
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<double>({0.8, 5.0}), result);
}

// The CPU never evaluates a distance call on a row its guard excludes, so a
// size mismatch there is not an error. The GPU evaluates both branches or both
// AND inputs on every row, so these must stay on the CPU.
TEST_F(CudfVectorDistanceFunctionsTest, guardedSizeMismatchKeepsDistanceOnCpu) {
  const auto input = makeRowVector({
      makeArrayVector<double>({{1.0, 2.0, 3.0}, {1.0, 2.0}}),
      makeArrayVector<double>({{1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}}),
  });
  const auto rowType = asRowType(input->type());

  const std::vector<std::string> guardedSqls = {
      "case when cardinality(c0) = cardinality(c1) then dot_product(c0, c1) end",
      "cardinality(c0) = cardinality(c1) and dot_product(c0, c1) > 0.0",
  };
  for (const auto& sql : guardedSqls) {
    EXPECT_FALSE(
        cudf_velox::canExprRunOnGpu(
            makeTypedExpr(sql, rowType), execCtx_.queryCtx(), pool()))
        << sql;
  }
  // The IF condition is evaluated for every row.
  EXPECT_TRUE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("if(dot_product(c0, c1) > 0.0, 1.0, 0.0)", rowType),
          execCtx_.queryCtx(),
          pool()));

  auto ifExprSet = compileExpression(guardedSqls[0], rowType);
  auto ifResult =
      functions::test::FunctionBaseTest::evaluate(*ifExprSet, input);
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<double>({14.0, std::nullopt}), ifResult);

  auto andExprSet = compileExpression(guardedSqls[1], rowType);
  auto andResult =
      functions::test::FunctionBaseTest::evaluate(*andExprSet, input);
  facebook::velox::test::assertEqualVectors(
      makeFlatVector<bool>({true, false}), andResult);
}

// A default-null function skips rows where another argument is NULL, so the
// CPU never evaluates dot_product on row 0 and its size mismatch is not an
// error. The GPU would evaluate dot_product before the addition.
TEST_F(CudfVectorDistanceFunctionsTest, nullArgumentSkipsDistanceOnCpu) {
  const auto input = makeRowVector({
      makeNullableFlatVector<double>({std::nullopt, 1.0}),
      makeArrayVector<double>({{1.0}, {2.0}}),
      makeArrayVector<double>({{1.0, 2.0}, {3.0}}),
  });
  const auto rowType = asRowType(input->type());
  const std::string sql = "c0 + dot_product(c1, c2)";
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr(sql, rowType), execCtx_.queryCtx(), pool()));
  // A constant beside the distance call has no NULL to skip.
  EXPECT_TRUE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr("dot_product(c1, c2) + 1.0", rowType),
          execCtx_.queryCtx(),
          pool()));

  auto exprSet = compileExpression(sql, rowType);
  auto result = functions::test::FunctionBaseTest::evaluate(*exprSet, input);
  facebook::velox::test::assertEqualVectors(
      makeNullableFlatVector<double>({std::nullopt, 7.0}), result);
}

TEST_F(CudfVectorDistanceFunctionsTest, fallbackMatchesRegisteredDistances) {
  cudf_velox::prestosql::registerVectorDistanceFunctions("prefixed_");
  // Register addition both under a lookalike name and as another overload of
  // the registered distance name.
  cudf_velox::registerCudfFunctions(
      {"my_dot_product", "prefixed_dot_product"},
      [](const std::string&,
         const core::TypedExprPtr& expr,
         memory::MemoryPool* pool,
         const core::QueryConfig& config) {
        return cudf_velox::createCudfFunction("plus", expr, pool, config);
      },
      {exec::FunctionSignatureBuilder()
           .returnType("double")
           .argumentType("double")
           .argumentType("double")
           .build()});

  // These calls are only registered with cuDF, so construct typed expressions
  // directly and check routing without the CPU expression optimizer.
  const auto call = [](const TypePtr& type,
                       std::vector<core::TypedExprPtr> inputs,
                       const std::string& name) {
    return std::make_shared<core::CallTypedExpr>(type, std::move(inputs), name);
  };
  const auto scalar =
      std::make_shared<core::FieldAccessTypedExpr>(DOUBLE(), "s");
  const auto left =
      std::make_shared<core::FieldAccessTypedExpr>(ARRAY(DOUBLE()), "a");
  const auto right =
      std::make_shared<core::FieldAccessTypedExpr>(ARRAY(DOUBLE()), "b");
  const auto zero = std::make_shared<core::ConstantTypedExpr>(DOUBLE(), 0.0);

  const auto checkRouting = [&](const core::TypedExprPtr& inner, bool gpu) {
    SCOPED_TRACE(inner->toString());
    const auto guarded = call(DOUBLE(), {scalar, inner}, "plus");
    EXPECT_EQ(cudf_velox::canExprRunOnGpu(guarded, nullptr, nullptr), gpu);
    const auto filter = call(BOOLEAN(), {inner, zero}, "gt");
    ASSERT_TRUE(cudf_velox::canExprRunOnGpu(filter, nullptr, nullptr));
    EXPECT_EQ(cudf_velox::canJoinFilterRunOnGpu(filter, nullptr, nullptr), gpu);
  };
  checkRouting(call(DOUBLE(), {left, right}, "prefixed_dot_product"), false);
  checkRouting(call(DOUBLE(), {scalar, scalar}, "my_dot_product"), true);
  checkRouting(call(DOUBLE(), {scalar, scalar}, "prefixed_dot_product"), true);
}

TEST_F(CudfVectorDistanceFunctionsTest, innerJoinFilterSkipsUnmatchedRows) {
  const auto probe = makeRowVector(
      {"p_key", "v"},
      {makeFlatVector<int64_t>({1, 2}),
       makeArrayVector<float>({{1, 2}, {1, 2, 3}})});
  const auto build = makeNamedRowVector("b_key", makeFlatVector<int64_t>({1}));
  const auto filter = fmt::format(
      "dot_product(v, {}) > cast(0 as real)", arrayLiteral<float>({1, 1}));
  EXPECT_TRUE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr(filter, probe->rowType()),
          execCtx_.queryCtx(),
          pool()));

  exec::test::PlanBuilder builder;
  const auto plan = builder.values({probe})
                        .hashJoin(
                            {"p_key"},
                            {"b_key"},
                            builder.newPlan().values({build}).planNode(),
                            filter,
                            {"p_key", "b_key"},
                            core::JoinType::kInner)
                        .planNode();
  const auto expected = makeRowVector(
      {"p_key", "b_key"},
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({1})});
  exec::TaskPtr task;
  const auto result =
      exec::test::AssertQueryBuilder(plan)
          .config(cudf_velox::CudfConfig::kCudfAllowCpuFallback, true)
          .copyResults(pool(), task);
  facebook::velox::test::assertEqualVectors(expected, result);
  EXPECT_EQ(task->taskStats().operatorStats().count("HashProbe"), 1);
}

TEST_F(CudfVectorDistanceFunctionsTest, doubleL2AtFloatRoundingBoundary) {
  const auto input = makeRowVector({
      makeArrayVector<double>({{16'777'217.0}}),
      makeArrayVector<double>({{16'777'216.0}}),
  });
  assertMatchesCpu<double>("l2_squared(c0, c1)", input);
}

TEST_F(CudfVectorDistanceFunctionsTest, columnColumn) {
  constexpr vector_size_t kNumRows{1'000};
  constexpr vector_size_t kDimensions{96};
  const auto input = makeRowVector({
      makeVectors(kNumRows, kDimensions, /*seed=*/1),
      makeVectors(kNumRows, kDimensions, /*seed=*/2),
  });
  for (const auto* function : kFunctions) {
    assertMatchesCpu(fmt::format("{}(c0, c1)", function), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, columnConstant) {
  constexpr vector_size_t kNumRows{1'000};
  constexpr vector_size_t kDimensions{8};
  const auto input = makeRowVector(
      {makeVectors(kNumRows, kDimensions, /*seed=*/3, /*includeEmpty=*/false)});
  const auto query = arrayLiteral(
      std::vector<float>{0.5f, -0.25f, 1.0f, 0.0f, 2.0f, -1.5f, 0.75f, 0.125f});
  for (const auto* function : kFunctions) {
    assertMatchesCpu(fmt::format("{}(c0, {})", function, query), input);
    assertMatchesCpu(fmt::format("{}({}, c0)", function, query), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, mixedDimensionsNullsAndNaNs) {
  const auto check = [this]<typename T>() {
    using Array = std::vector<std::optional<T>>;
    const auto nan = std::numeric_limits<T>::quiet_NaN();
    const auto infinity = std::numeric_limits<T>::infinity();
    const auto input = makeRowVector({
        makeNullableArrayVector<T>(std::vector<std::optional<Array>>{
            Array{1, 2},
            Array{nan, 2},
            std::nullopt,
            Array{nan, std::nullopt, 3},
            Array{},
            Array{0, 0, 0},
            Array{infinity, 1},
            Array{1, 2, 3},
            Array{1, 2},
        }),
        makeNullableArrayVector<T>(std::vector<std::optional<Array>>{
            Array{-3, 4},
            Array{1, 2},
            Array{1, 2, 3},
            Array{1},
            Array{},
            Array{1, 2, 3},
            Array{2, 1},
            Array{3, 1, 2},
            Array{4, nan},
        }),
    });

    for (const auto* function : kFunctions) {
      assertMatchesCpu<T>(fmt::format("{}(c0, c1)", function), input);
    }
  };
  check.template operator()<float>();
  check.template operator()<double>();
}

TEST_F(CudfVectorDistanceFunctionsTest, fixedWidthAcrossBlocks) {
  // The layout inspection uses 128 threads per block.
  constexpr vector_size_t kRows{257};
  constexpr vector_size_t kDimensions{8};
  const auto makeColumn = [&](int seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    return makeArrayVector<float>(
        kRows,
        [](auto) { return kDimensions; },
        [&](auto) { return distribution(generator); });
  };
  const auto input = makeRowVector({makeColumn(4), makeColumn(5)});
  const auto literal = arrayLiteral<float>(
      {0.5f, -0.25f, 1.0f, 0.0f, 2.0f, -1.5f, 0.75f, 0.125f});

  for (const auto* function : kFunctions) {
    assertMatchesCpu(fmt::format("{}(c0, c1)", function), input);
    assertMatchesCpu(fmt::format("{}(c0, {})", function, literal), input);
    assertMatchesCpu(fmt::format("{}({}, c0)", function, literal), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, fixedWidthNullableElements) {
  constexpr vector_size_t kRows{67};
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::optional<std::vector<std::optional<float>>>> left(
      kRows, std::vector<std::optional<float>>{1.0f, 2.0f, 3.0f});
  auto right = left;
  for (const auto row : {0, 31, 32, 66}) {
    (*left[row])[1] = std::nullopt;
  }
  (*right[33])[2] = std::nullopt;
  (*left[7])[0] = nan;
  left[11] = std::vector<std::optional<float>>{0.0f, 0.0f, 0.0f};
  const auto inputs = makeRowVector(
      {makeNullableArrayVector<float>(left),
       makeNullableArrayVector<float>(right)});
  const auto literal = arrayLiteral<float>({1.0f, 2.0f, 3.0f});
  for (const auto* function : kFunctions) {
    assertMatchesCpu(fmt::format("{}(c0, c1)", function), inputs);
    assertMatchesCpu(fmt::format("{}(c0, {})", function, literal), inputs);
    assertMatchesCpu(fmt::format("{}({}, c0)", function, literal), inputs);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, literalNaN) {
  using Array = std::vector<std::optional<float>>;
  const auto input = makeRowVector(
      {makeNullableArrayVector<float>(std::vector<std::optional<Array>>{
          Array{1, 2},
          std::nullopt,
          Array{1, std::nullopt, 3},
          Array{0, 0},
      })});
  for (const auto* function : kFunctions) {
    constexpr auto kLiteral = "ARRAY[CAST(nan() AS REAL), REAL '1']";
    assertMatchesCpu(fmt::format("{}(c0, {})", function, kLiteral), input);
    assertMatchesCpu(fmt::format("{}({}, c0)", function, kLiteral), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, literalWithNullElementStaysOnCpu) {
  const auto rowType = ROW({"c0"}, {ARRAY(REAL())});
  EXPECT_FALSE(
      cudf_velox::canExprRunOnGpu(
          makeTypedExpr(
              "dot_product(c0, ARRAY[REAL '1', CAST(NULL AS REAL)])", rowType),
          execCtx_.queryCtx(),
          pool()));
}

TEST_F(CudfVectorDistanceFunctionsTest, cosineSimilarityRoundsNearZero) {
  const auto input = makeRowVector({
      makeArrayVector<float>({{1.0f, 0.0f}}),
      makeArrayVector<float>({{1e-9f, 1.0f}}),
  });
  for (const auto* sql : {
           "cosine_similarity(c0, c1)",
           "cosine_similarity(ARRAY[REAL '1', REAL '0'], c1)",
       }) {
    const auto result = evaluate(makeTypedExpr(sql, input->rowType()), input);
    ASSERT_FALSE(result->isNullAt(0));
    // The FP32 cosine distance rounds to one before conversion to similarity.
    EXPECT_FLOAT_EQ(result->as<SimpleVector<float>>()->valueAt(0), 0.0f);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, sizeMismatchThrows) {
  const auto input = makeRowVector({
      makeArrayVector<float>({{1.0f, 2.0f}, {1.0f, 2.0f, 3.0f}}),
      makeArrayVector<float>({{1.0f, 2.0f}, {1.0f, 2.0f}}),
  });
  const auto rowType = asRowType(input->type());
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("cosine_similarity(c0, c1)", rowType), input),
      "Both arrays need to have identical size");
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("dot_product(c0, c1)", rowType), input),
      "Both array arguments must have identical sizes");

  const auto doubles = makeRowVector({
      makeArrayVector<double>({{1.0, 2.0}, {1.0, 2.0, 3.0}}),
      makeArrayVector<double>({{1.0, 2.0}, {1.0, 2.0}}),
  });
  const auto doubleType = asRowType(doubles->type());
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("cosine_similarity(c0, c1)", doubleType), doubles),
      "Both arrays need to have identical size");
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("l2_squared(c0, c1)", doubleType), doubles),
      "Both arrays need to have identical size");
  VELOX_ASSERT_USER_THROW(
      evaluate(makeTypedExpr("dot_product(c0, c1)", doubleType), doubles),
      "Both array arguments must have identical sizes");
}

TEST_F(CudfVectorDistanceFunctionsTest, doubleColumnColumn) {
  // More than 1,024 non-null, non-empty rows remain, so the packed DOUBLE
  // path needs a second tile at this width.
  constexpr vector_size_t kNumRows{1'200};
  constexpr vector_size_t kDimensions{1'024};
  const auto input = makeRowVector({
      makeVectors<double>(kNumRows, kDimensions, /*seed=*/11),
      makeVectors<double>(kNumRows, kDimensions, /*seed=*/12),
  });
  for (const auto* function : kFunctions) {
    assertMatchesCpu<double>(fmt::format("{}(c0, c1)", function), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, doubleColumnConstant) {
  constexpr vector_size_t kNumRows{200};
  constexpr vector_size_t kDimensions{8};
  const auto input = makeRowVector({makeVectors<double>(
      kNumRows, kDimensions, /*seed=*/13, /*includeEmpty=*/false)});
  const auto query =
      arrayLiteral<double>({0.5, -0.25, 1.0, 0.0, 2.0, -1.5, 0.75, 0.125});
  for (const auto* function : kFunctions) {
    assertMatchesCpu<double>(fmt::format("{}(c0, {})", function, query), input);
    assertMatchesCpu<double>(fmt::format("{}({}, c0)", function, query), input);
  }
}

TEST_F(CudfVectorDistanceFunctionsTest, nullElementSkipsSizeCheck) {
  const std::vector<std::vector<std::optional<float>>> left{
      {1.0f, std::nullopt, 3.0f}};
  const std::vector<std::vector<std::optional<float>>> right{{1.0f, 2.0f}};
  const auto input = makeRowVector({
      makeNullableArrayVector<float>(left),
      makeNullableArrayVector<float>(right),
  });
  for (const auto* function : kFunctions) {
    assertMatchesCpu(fmt::format("{}(c0, c1)", function), input);
  }

  const std::vector<std::vector<std::optional<double>>> doubleLeft{
      {1.0, std::nullopt, 3.0}};
  const std::vector<std::vector<std::optional<double>>> doubleRight{{1.0, 2.0}};
  const auto doubleInput = makeRowVector({
      makeNullableArrayVector<double>(doubleLeft),
      makeNullableArrayVector<double>(doubleRight),
  });
  for (const auto* function : kFunctions) {
    assertMatchesCpu<double>(fmt::format("{}(c0, c1)", function), doubleInput);
  }
}

} // namespace
