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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <future>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/OrdinaryEquality.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

using namespace facebook::velox::test;

namespace facebook::velox::exec::test {
namespace {

class NullIfExprTest : public testing::Test, public VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    functions::prestosql::registerAllScalarFunctions();
    parse::registerTypeResolver();
  }

  // Parses a SQL expression string into a TypedExprPtr.
  core::TypedExprPtr parseExpr(
      const std::string& sql,
      const RowTypePtr& rowType) {
    parse::ParseOptions options;
    auto iExpr = parse::DuckSqlExpressionsParser(options).parseExpr(sql);
    return core::Expressions::inferTypes(iExpr, rowType, pool());
  }

  // Evaluates NULLIF(a, b). Common type defaults to a's type.
  VectorPtr evaluateNullIf(
      const core::TypedExprPtr& aExpr,
      const core::TypedExprPtr& bExpr,
      const RowVectorPtr& input,
      const TypePtr& commonType = nullptr) {
    auto nullIfExpr = std::make_shared<core::NullIfTypedExpr>(
        aExpr, bExpr, commonType ? commonType : aExpr->type());

    ExprSet exprSet({nullIfExpr}, execCtx_.get());
    EvalCtx context(execCtx_.get(), &exprSet, input.get());

    std::vector<VectorPtr> result(1);
    SelectivityVector rows(input->size());
    exprSet.eval(rows, context, result);
    return result[0];
  }

  // Evaluates NULLIF(a, b) using column references.
  VectorPtr evaluateNullIf(
      const VectorPtr& a,
      const VectorPtr& b,
      const TypePtr& commonType = nullptr) {
    auto aField = std::make_shared<core::FieldAccessTypedExpr>(a->type(), "a");
    auto bField = std::make_shared<core::FieldAccessTypedExpr>(b->type(), "b");
    return evaluateNullIf(
        aField, bField, makeRowVector({"a", "b"}, {a, b}), commonType);
  }

  // Evaluates 'expr' over 'input'.
  VectorPtr evaluate(
      const core::TypedExprPtr& typedExpr,
      const RowVectorPtr& input) {
    ExprSet exprSet({typedExpr}, execCtx_.get());
    EvalCtx context(execCtx_.get(), &exprSet, input.get());

    std::vector<VectorPtr> result(1);
    SelectivityVector rows(input->size());
    exprSet.eval(rows, context, result);
    return result[0];
  }

  std::shared_ptr<core::QueryCtx> queryCtx_{core::QueryCtx::create()};
  std::unique_ptr<core::ExecCtx> execCtx_{
      std::make_unique<core::ExecCtx>(pool_.get(), queryCtx_.get())};
};

// Same-type inputs, some equal, some not.
TEST_F(NullIfExprTest, sameType) {
  auto a = makeFlatVector<int32_t>({1, 2, 3, 4, 5});
  auto b = makeFlatVector<int32_t>({1, 0, 3, 0, 5});

  auto result = evaluateNullIf(a, b);

  auto expected = makeNullableFlatVector<int32_t>(
      {std::nullopt, 2, std::nullopt, 4, std::nullopt});
  assertEqualVectors(expected, result);
}

// All rows equal — should return constant null.
TEST_F(NullIfExprTest, allEqual) {
  auto a = makeFlatVector<int32_t>({1, 2, 3});
  auto b = makeFlatVector<int32_t>({1, 2, 3});

  auto result = evaluateNullIf(a, b);

  auto expected = makeNullableFlatVector<int32_t>(
      {std::nullopt, std::nullopt, std::nullopt});
  assertEqualVectors(expected, result);
}

// No rows equal — should return a as is.
TEST_F(NullIfExprTest, noneEqual) {
  auto a = makeFlatVector<int32_t>({1, 2, 3});
  auto b = makeFlatVector<int32_t>({4, 5, 6});

  auto result = evaluateNullIf(a, b);
  assertEqualVectors(a, result);
}

// Null in first argument.
TEST_F(NullIfExprTest, nullInFirst) {
  auto a = makeNullableFlatVector<int32_t>({std::nullopt, 2, std::nullopt});
  auto b = makeFlatVector<int32_t>({1, 2, 3});

  auto result = evaluateNullIf(a, b);

  // NULLIF(NULL, x) returns NULL (the first argument).
  auto expected = makeNullableFlatVector<int32_t>(
      {std::nullopt, std::nullopt, std::nullopt});
  assertEqualVectors(expected, result);
}

// NULLIF(NULL, b) is NULL without evaluating 'b', like COALESCE skips the
// inputs after the first non-null one.
TEST_F(NullIfExprTest, nullInFirstSkipsSecond) {
  auto input = makeRowVector(
      {"a", "c"},
      {makeNullableFlatVector<int64_t>({std::nullopt, 2, std::nullopt}),
       makeFlatVector<int64_t>({0, 1, 0})});

  auto result = evaluateNullIf(
      parseExpr("a", input->rowType()),
      parseExpr("1 / c", input->rowType()),
      input);

  assertEqualVectors(
      makeNullableFlatVector<int64_t>({std::nullopt, 2, std::nullopt}), result);
}

// Null in second argument.
TEST_F(NullIfExprTest, nullInSecond) {
  auto a = makeFlatVector<int32_t>({1, 2, 3});
  auto b = makeNullableFlatVector<int32_t>(
      {std::nullopt, std::nullopt, std::nullopt});

  auto result = evaluateNullIf(a, b);

  // NULLIF(x, NULL) returns x (comparison is indeterminate).
  assertEqualVectors(a, result);
}

// Both arguments null.
TEST_F(NullIfExprTest, bothNull) {
  auto a = makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt});
  auto b = makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt});

  auto result = evaluateNullIf(a, b);

  // NULLIF(NULL, NULL) returns NULL (first argument).
  auto expected = makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt});
  assertEqualVectors(expected, result);
}

// Different types with common supertype.
TEST_F(NullIfExprTest, differentTypes) {
  auto a = makeFlatVector<int16_t>({1, 2, 3, 4});
  auto b = makeFlatVector<int64_t>({1, 0, 3, 0});

  auto result = evaluateNullIf(a, b, BIGINT());

  // Return type is SMALLINT (first argument's type).
  EXPECT_EQ(result->type()->kind(), TypeKind::SMALLINT);
  auto expected =
      makeNullableFlatVector<int16_t>({std::nullopt, 2, std::nullopt, 4});
  assertEqualVectors(expected, result);
}

// Native simple CASE and NULLIF match exactly the rows where Presto equality
// is TRUE. An unequal element after a nested null makes equality FALSE.
TEST_F(NullIfExprTest, arrayWithNestedNulls) {
  auto a = makeArrayVectorFromJson<int32_t>({
      "[1, null, 3]",
      "[4, 5]",
      "[null]",
      "[1, 2, null]",
      "[null, 4]",
      "null",
      "[1]",
  });
  auto b = makeArrayVectorFromJson<int32_t>({
      "[1, null, 3]",
      "[4, 5]",
      "[null]",
      "[1, 1, null]",
      "[null, 5]",
      "null",
      "null",
  });
  auto input = makeRowVector({"a", "b"}, {a, b});
  auto aExpr = parseExpr("a", input->rowType());
  auto bExpr = parseExpr("b", input->rowType());

  // Construct both forms directly so parser rewrites cannot bypass them.
  auto eq =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "eq", aExpr, bExpr);
  auto simpleCase = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "case",
      aExpr,
      bExpr,
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true),
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false));

  assertEqualVectors(
      makeNullableFlatVector<bool>({
          std::nullopt,
          true,
          std::nullopt,
          false,
          false,
          std::nullopt,
          std::nullopt,
      }),
      evaluate(eq, input));
  assertEqualVectors(
      makeFlatVector<bool>({false, true, false, false, false, false, false}),
      evaluate(simpleCase, input));
  assertEqualVectors(
      makeArrayVectorFromJson<int32_t>({
          "[1, null, 3]",
          "null",
          "[null]",
          "[1, 2, null]",
          "[null, 4]",
          "null",
          "[1]",
      }),
      evaluateNullIf(aExpr, bExpr, input));
}

TEST_F(NullIfExprTest, ordinaryEqualityAdmission) {
  using Mode = CompareFlags::NullHandlingMode;
  for (auto expected : {Mode::kNullAsValue, Mode::kNullAsIndeterminate}) {
    auto query = core::QueryCtx::create();
    VELOX_ASSERT_USER_THROW(
        detail::requireOrdinaryEquality(*query, expected),
        "Missing or incompatible ordinary equality binding");
    detail::bindOrdinaryEquality(*query, expected);
    detail::requireOrdinaryEquality(*query, expected);
    auto other = expected == Mode::kNullAsValue ? Mode::kNullAsIndeterminate
                                                : Mode::kNullAsValue;
    VELOX_ASSERT_USER_THROW(
        detail::requireOrdinaryEquality(*query, other),
        "Missing or incompatible ordinary equality binding");
    VELOX_ASSERT_THROW(
        detail::bindOrdinaryEquality(*query, other), "Registry already set");
    detail::requireOrdinaryEquality(*query, expected);

    // A generic registry copy bypasses the single-install helper.
    auto replacement = core::QueryCtx::create();
    detail::bindOrdinaryEquality(*replacement, other);
    query->copyRegistriesFrom(*replacement, /*overwrite=*/true);
    VELOX_ASSERT_USER_THROW(
        detail::requireOrdinaryEquality(*query, expected),
        "Missing or incompatible ordinary equality binding");
  }
}

TEST_F(NullIfExprTest, sparkNullIfRejectsImplicitCast) {
  auto query = core::QueryCtx::create();
  detail::bindOrdinaryEquality(
      *query, CompareFlags::NullHandlingMode::kNullAsValue);
  core::ExecCtx context(pool(), query.get());
  auto a = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "a");
  auto b = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "b");
  auto expr = std::make_shared<core::NullIfTypedExpr>(a, b, BIGINT());
  VELOX_ASSERT_USER_THROW(
      ExprSet({expr}, &context), "NULLIF requires same-type operands");
}

TEST_F(NullIfExprTest, queryScopedOrdinaryEquality) {
  using Mode = CompareFlags::NullHandlingMode;
  auto run = [](std::optional<Mode> mode) {
    auto query = core::QueryCtx::create();
    if (mode) {
      exec::detail::bindOrdinaryEquality(*query, *mode);
    }
    auto pool = memory::memoryManager()->addLeafPool();
    core::ExecCtx execCtx(pool.get(), query.get());
    velox::test::VectorMaker maker(pool.get());
    auto array = maker.arrayVectorFromJson<int32_t>({"[1, null]"});
    auto input = maker.rowVector({"a"}, {array});
    auto constant = std::make_shared<core::ConstantTypedExpr>(array);
    auto field =
        std::make_shared<core::FieldAccessTypedExpr>(array->type(), "a");
    const bool matches = mode == Mode::kNullAsValue;

    // Compile constant and live inputs together so a nested fold must
    // restore the outer query's mode before the live forms are constructed.
    std::vector<core::TypedExprPtr> expressions;
    for (const auto& lhs : std::vector<core::TypedExprPtr>{constant, field}) {
      expressions.push_back(
          std::make_shared<core::CallTypedExpr>(
              BOOLEAN(),
              "case",
              lhs,
              constant,
              std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true),
              std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false)));
      expressions.push_back(
          std::make_shared<core::NullIfTypedExpr>(
              lhs, constant, array->type()));
    }
    for (bool fold : {false, true}) {
      SCOPED_TRACE(fmt::format("matches={}, fold={}", matches, fold));
      ExprSet set(expressions, &execCtx, fold);
      EvalCtx context(&execCtx, &set, input.get());
      std::vector<VectorPtr> results(expressions.size());
      set.eval(SelectivityVector(1), context, results);
      for (int i : {0, 2}) {
        SCOPED_TRACE(i);
        EXPECT_EQ(set.expr(i)->isConstant(), fold && i == 0);
        EXPECT_EQ(set.expr(i + 1)->isConstant(), fold && i == 0);
        ASSERT_FALSE(results[i]->isNullAt(0));
        EXPECT_EQ(results[i]->as<SimpleVector<bool>>()->valueAt(0), matches);
        EXPECT_EQ(results[i + 1]->isNullAt(0), matches);
        if (!matches) {
          assertEqualVectors(array, results[i + 1]);
        }
      }
    }
  };

  auto spark = std::async(std::launch::async, run, Mode::kNullAsValue);
  run(Mode::kNullAsIndeterminate);
  run(std::nullopt);
  spark.get();
}

// Asserts the result has at least one null and returns the set of unique
// non-null values.
template <typename T>
std::unordered_set<T> uniqueNonNullValues(const VectorPtr& result) {
  auto* values = result->as<SimpleVector<T>>();
  VELOX_CHECK_NOT_NULL(values);

  std::unordered_set<T> unique;
  bool hasNull = false;
  for (vector_size_t row = 0; row < result->size(); ++row) {
    if (result->isNullAt(row)) {
      hasNull = true;
    } else {
      unique.insert(values->valueAt(row));
    }
  }

  EXPECT_TRUE(hasNull) << "Expected some null rows";
  EXPECT_FALSE(unique.empty()) << "Expected some non-null rows";
  return unique;
}

// Non-deterministic expression evaluated once. NULLIF(rand() < 0.5, true)
// should produce only NULL and false, never true. If the expression is
// evaluated twice, the condition and return value can diverge, producing true.
TEST_F(NullIfExprTest, nonDeterministic) {
  auto input = makeRowVector(ROW({}), 1'000);

  auto aExpr = parseExpr("rand() < 0.5", input->rowType());
  auto bExpr = parseExpr("true", input->rowType());

  auto result = evaluateNullIf(aExpr, bExpr, input);

  // Only 'false' should appear as a non-null value.
  EXPECT_THAT(uniqueNonNullValues<bool>(result), testing::ElementsAre(false));
}

// Same as nonDeterministic but with different input types to exercise the cast
// path. NULLIF(cast(rand() * 10 as smallint), 5::bigint) returns NULL when the
// cast result is 5, else returns the smallint value. Value 5 should never
// appear in the output. The return type must be SMALLINT.
TEST_F(NullIfExprTest, nonDeterministicWithCast) {
  auto input = makeRowVector(ROW({}), 1'000);

  auto aExpr = parseExpr("cast(rand() * 5.0 as smallint)", input->rowType());
  auto bExpr = parseExpr("3::bigint", input->rowType());

  auto result = evaluateNullIf(aExpr, bExpr, input, BIGINT());

  EXPECT_EQ(result->type()->kind(), TypeKind::SMALLINT);

  // All values 0-5 except 3 (which is nulled out).
  EXPECT_THAT(
      uniqueNonNullValues<int16_t>(result),
      testing::UnorderedElementsAre(0, 1, 2, 4, 5));
}

// COALESCE evaluates its later arguments only on the rows the earlier ones
// left null, so a nested NULLIF sees a subset of the batch. It must write only
// those rows: the rows COALESCE already resolved keep their values.
TEST_F(NullIfExprTest, nestedInCoalesce) {
  auto empty =
      std::make_shared<core::ConstantTypedExpr>(VARCHAR(), Variant(""));
  auto field = [](const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), name);
  };
  auto coalesce = std::make_shared<core::CallTypedExpr>(
      VARCHAR(),
      std::vector<core::TypedExprPtr>{
          std::make_shared<core::NullIfTypedExpr>(field("a"), empty, VARCHAR()),
          std::make_shared<core::NullIfTypedExpr>(field("b"), empty, VARCHAR()),
          std::make_shared<core::ConstantTypedExpr>(VARCHAR(), Variant("zz"))},
      "coalesce");

  // Row 1 is the only row reaching the nested NULLIF, and it equals ''.
  auto b = makeFlatVector<std::string>({"", "", ""});
  auto input = makeRowVector(
      {"a", "b"}, {makeFlatVector<std::string>({"keep", "", "keep2"}), b});
  assertEqualVectors(
      makeFlatVector<std::string>({"keep", "zz", "keep2"}),
      evaluate(coalesce, input));

  // The same, with that row before the batch's last row.
  input = makeRowVector(
      {"a", "b"}, {makeFlatVector<std::string>({"", "keep", "keep2"}), b});
  assertEqualVectors(
      makeFlatVector<std::string>({"zz", "keep", "keep2"}),
      evaluate(coalesce, input));
}

} // namespace
} // namespace facebook::velox::exec::test
