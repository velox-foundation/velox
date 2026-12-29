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

#include <folly/ScopeGuard.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <array>
#include <future>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExprOptimizer.h"
#include "velox/expression/ExprRewriteRegistry.h"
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
    auto unbound = core::QueryCtx::create();
    auto query =
        core::QueryCtx::Builder().ordinaryEqualityMode(expected).build();
    query->requireOrdinaryEqualityMode(expected);
    const auto other = expected == Mode::kNullAsValue
        ? Mode::kNullAsIndeterminate
        : Mode::kNullAsValue;
    VELOX_ASSERT_USER_THROW(
        query->requireOrdinaryEqualityMode(other),
        "Missing or incompatible ordinary equality");

    // Registry copies cannot install or replace a query's equality mode.
    unbound->copyRegistriesFrom(*query);
    EXPECT_FALSE(unbound->ordinaryEqualityMode().has_value());
    VELOX_ASSERT_USER_THROW(
        unbound->requireOrdinaryEqualityMode(expected),
        "Missing or incompatible ordinary equality");
    auto replacement =
        core::QueryCtx::Builder().ordinaryEqualityMode(other).build();
    query->copyRegistriesFrom(*replacement, /*overwrite=*/true);
    EXPECT_EQ(query->ordinaryEqualityMode(), expected);
  }
}

TEST_F(NullIfExprTest, ordinaryEqualityAcrossEvaluators) {
  using Mode = CompareFlags::NullHandlingMode;
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({"a"}, {array});
  auto constant = std::make_shared<core::ConstantTypedExpr>(array);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(array->type(), "a");
  auto literal = std::make_shared<core::NullIfTypedExpr>(
      constant, constant, array->type());
  auto live =
      std::make_shared<core::NullIfTypedExpr>(field, constant, array->type());
  for (auto mode : {Mode::kNullAsValue, Mode::kNullAsIndeterminate}) {
    auto source = core::QueryCtx::Builder().ordinaryEqualityMode(mode).build();
    core::ExecCtx compiler(pool(), source.get());
    ExprSet folded({literal}, &compiler);
    ASSERT_TRUE(folded.expr(0)->isConstant());
    ExprSet regular({live}, &compiler);
    ExprSetSimplified simplified({live}, &compiler);
    for (auto target : {Mode::kNullAsValue, Mode::kNullAsIndeterminate}) {
      auto query =
          core::QueryCtx::Builder().ordinaryEqualityMode(target).build();
      core::ExecCtx evaluator(pool(), query.get());
      for (ExprSet* set :
           std::array<ExprSet*, 3>{&folded, &regular, &simplified}) {
        EvalCtx context(&evaluator, set, input.get());
        std::vector<VectorPtr> results(1);
        if (mode != target) {
          VELOX_ASSERT_USER_THROW(
              set->eval(SelectivityVector(1), context, results),
              "Incompatible ordinary equality");
          EXPECT_EQ(results[0], nullptr);
        } else {
          set->eval(SelectivityVector(1), context, results);
          EXPECT_EQ(results[0]->isNullAt(0), mode == Mode::kNullAsValue);
        }
      }
    }
  }
}

TEST_F(NullIfExprTest, foldedCaseRetainsEqualityBinding) {
  using Mode = CompareFlags::NullHandlingMode;
  auto query = core::QueryCtx::Builder()
                   .ordinaryEqualityMode(Mode::kNullAsValue)
                   .build();
  core::ExecCtx compiler(pool(), query.get());
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({array});
  auto value = std::make_shared<core::ConstantTypedExpr>(array);
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto simpleCase = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "case",
      value,
      value,
      yes,
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false));
  ExprSet folded({simpleCase}, &compiler);
  ASSERT_TRUE(folded.expr(0)->isConstant());
  EvalCtx context(execCtx_.get(), &folded, input.get());
  std::vector<VectorPtr> results;
  VELOX_ASSERT_USER_THROW(
      folded.eval(SelectivityVector(1), context, results),
      "Incompatible ordinary equality");

  // A user-written literal has no dependency on the compiler's mode.
  ExprSet literal({yes}, &compiler);
  EvalCtx other(execCtx_.get(), &literal, input.get());
  literal.eval(SelectivityVector(1), other, results);
  EXPECT_TRUE(results[0]->as<SimpleVector<bool>>()->valueAt(0));
}

TEST_F(NullIfExprTest, discardedCompilationDoesNotBindLiteral) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx spark(pool(), query.get());
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "x");
  auto outer =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "if", yes, yes, field);
  auto input = makeRowVector({"x"}, {makeFlatVector<bool>({false})});
  auto& registry = expression::ExprRewriteRegistry::instance();
  // Run this rewrite before the built-in IF simplification.
  registry.clear();
  const auto cleanUp = folly::makeGuard([&] { registry.clear(); });
  bool visited = false;
  registry.registerRewrite(
      [&](const core::TypedExprPtr& expr) -> core::TypedExprPtr {
        if (!expr->isCallKind() ||
            expr->asUnchecked<core::CallTypedExpr>()->name() != "if") {
          return nullptr;
        }
        visited = true;
        auto comparison =
            std::make_shared<core::NullIfTypedExpr>(yes, yes, BOOLEAN());
        ExprSet discarded({comparison}, &spark, false);
        return yes;
      });
  ExprSet set({outer}, &spark);
  ASSERT_TRUE(visited);
  EvalCtx context(execCtx_.get(), &set, input.get());
  std::vector<VectorPtr> results;
  set.eval(SelectivityVector(1), context, results);
  EXPECT_TRUE(results[0]->as<SimpleVector<bool>>()->valueAt(0));
}

TEST_F(NullIfExprTest, equalityOnlyForRequestedRoots) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx spark(pool(), query.get());
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({array});
  auto value = std::make_shared<core::ConstantTypedExpr>(array);
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto simpleCase = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(),
      "case",
      value,
      value,
      yes,
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false));
  // Both roots become TRUE. Sharing their constants must not erase provenance.
  for (bool literalFirst : {false, true}) {
    std::vector<core::TypedExprPtr> roots{yes, simpleCase};
    if (!literalFirst) {
      std::swap(roots[0], roots[1]);
    }
    ExprSet regular(roots, &spark);
    ASSERT_TRUE(regular.expr(0)->isConstant());
    ASSERT_TRUE(regular.expr(1)->isConstant());
    ExprSetSimplified simplified(roots, &spark);
    for (ExprSet* set : std::array<ExprSet*, 2>{&regular, &simplified}) {
      EvalCtx context(execCtx_.get(), set, input.get());
      std::vector<VectorPtr> results;
      SelectivityVector rows(1);
      VELOX_ASSERT_USER_THROW(
          set->eval(rows, context, results), "Incompatible ordinary equality");
      EXPECT_TRUE(results.empty());
      const int literal = literalFirst ? 0 : 1;
      set->eval(literal, literal + 1, true, rows, context, results);
      EXPECT_TRUE(results[literal]->as<SimpleVector<bool>>()->valueAt(0));
      const int comparison = 1 - literal;
      VELOX_ASSERT_USER_THROW(
          set->eval(comparison, comparison + 1, true, rows, context, results),
          "Incompatible ordinary equality");
    }
  }
}

TEST_F(NullIfExprTest, directEqualityEvaluation) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx spark(pool(), query.get());
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({"a"}, {array});
  auto c = std::make_shared<core::ConstantTypedExpr>(array);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(array->type(), "a");
  auto folded = std::make_shared<core::NullIfTypedExpr>(c, c, array->type());
  auto live = std::make_shared<core::NullIfTypedExpr>(field, c, array->type());
  ExprSet set({folded, live}, &spark);
  EvalCtx context(execCtx_.get(), &set, input.get());
  SelectivityVector rows(1);
  for (auto& root : set.exprs()) {
    VectorPtr result;
    VELOX_ASSERT_USER_THROW(
        root->eval(rows, context, result), "Incompatible ordinary equality");
    VELOX_ASSERT_USER_THROW(
        root->evalSimplified(rows, context, result),
        "Incompatible ordinary equality");
    EXPECT_EQ(result, nullptr);
  }
}

TEST_F(NullIfExprTest, retainedFoldRequiresOriginalBinding) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx spark(pool(), query.get());
  auto value = std::make_shared<core::ConstantTypedExpr>(
      makeArrayVectorFromJson<int32_t>({"[1, null]"}));
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);
  auto match = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), "case", value, value, yes, no);
  auto parent =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "if", match, yes, no);
  auto folded = expression::optimize(parent, query.get(), pool());
  ASSERT_TRUE(folded->isConstantKind());
  VELOX_ASSERT_USER_THROW(
      ExprSet({folded}, execCtx_.get(), false),
      "Incompatible ordinary equality");

  auto field = std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "x");
  auto live =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "if", field, match, no);
  auto input = makeRowVector({"x"}, {makeFlatVector<bool>({true})});
  ExprSet set({live, folded}, &spark);
  EvalCtx context(execCtx_.get(), &set, input.get());
  SelectivityVector rows(1);
  VectorPtr result;
  VELOX_ASSERT_USER_THROW(
      set.expr(0)->eval(rows, context, result),
      "Incompatible ordinary equality");
  VELOX_ASSERT_USER_THROW(
      set.expr(1)->evalFlatNoNulls(rows, context, result),
      "Incompatible ordinary equality");
  EXPECT_EQ(result, nullptr);
}

TEST_F(NullIfExprTest, conditionalRewritesPreserveBinding) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx spark(pool(), query.get());
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto value = std::make_shared<core::ConstantTypedExpr>(array);
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);
  auto match = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), "case", value, value, yes, no);
  auto nullIf =
      std::make_shared<core::NullIfTypedExpr>(value, value, array->type());
  auto flag = std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "x");
  auto field = std::make_shared<core::FieldAccessTypedExpr>(array->type(), "a");
  auto input = makeRowVector({"x", "a"}, {makeFlatVector<bool>({true}), array});
  // Simplifying these expressions using the Spark value alone would yield
  // false, x and a respectively, hiding the original comparison.
  std::vector<core::TypedExprPtr> roots{
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "if", match, no, flag),
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "and", match, flag),
      std::make_shared<core::CallTypedExpr>(
          array->type(), "coalesce", nullIf, field)};
  ExprSet set(roots, &spark);
  EvalCtx context(execCtx_.get(), &set, input.get());
  for (const auto& root : set.exprs()) {
    VectorPtr result;
    VELOX_ASSERT_USER_THROW(
        root->eval(SelectivityVector(1), context, result),
        "Incompatible ordinary equality");
  }
  EvalCtx compatible(&spark, &set, input.get());
  std::vector<VectorPtr> results;
  set.eval(SelectivityVector(1), compatible, results);
  EXPECT_FALSE(results[0]->as<SimpleVector<bool>>()->valueAt(0));
  EXPECT_TRUE(results[1]->as<SimpleVector<bool>>()->valueAt(0));
  assertEqualVectors(array, results[2]);
}

TEST_F(NullIfExprTest, sparkNullIfRejectsImplicitCast) {
  auto query =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx context(pool(), query.get());
  auto a = std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "a");
  auto b = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "b");
  auto expr = std::make_shared<core::NullIfTypedExpr>(a, b, BIGINT());
  VELOX_ASSERT_USER_THROW(
      ExprSet({expr}, &context), "NULLIF requires same-type operands");
}

TEST_F(NullIfExprTest, directEqualityBinding) {
  using Mode = CompareFlags::NullHandlingMode;
  auto a = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({"a"}, {a});
  auto field = std::make_shared<core::FieldAccessTypedExpr>(a->type(), "a");
  auto c = std::make_shared<core::ConstantTypedExpr>(a);
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);
  auto live = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), "case", field, field, yes, no);
  auto nullIf =
      std::make_shared<core::NullIfTypedExpr>(field, field, a->type());
  auto constant =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "case", c, c, yes, no);
  SelectivityVector rows(1);
  for (bool spark : {false, true}) {
    auto query =
        core::QueryCtx::Builder()
            .ordinaryEqualityMode(
                spark ? Mode::kNullAsValue : Mode::kNullAsIndeterminate)
            .build();
    core::ExecCtx exec(pool(), query.get());
    auto folded = expression::optimize(constant, query.get(), pool());
    ASSERT_TRUE(folded->isConstantKind());
    ExprSet set({live, nullIf, folded, yes}, &exec, false);
    EvalCtx matching(&exec, &set, input.get());
    EvalCtx legacy(execCtx_.get(), &set, input.get());
    for (int i = 0; i < 4; ++i) {
      for (int method = 0; method < 3; ++method) {
        if (method == 2 && i < 2) {
          continue;
        }
        SCOPED_TRACE(
            fmt::format("spark={}, root={}, method={}", spark, i, method));
        VectorPtr result;
        auto evaluate = [&](EvalCtx& ctx) {
          auto* expr = set.expr(i).get();
          if (method == 0) {
            expr->evalSpecialForm(rows, ctx, result);
          } else if (method == 1) {
            expr->evalSpecialFormSimplified(rows, ctx, result);
          } else {
            expr->evalFlatNoNullsImpl(rows, ctx, result, nullptr);
          }
        };
        if (i != 3) {
          // Keep checking the remaining entry points after a failed assertion.
          auto reject = [&] {
            VELOX_ASSERT_USER_THROW(
                evaluate(legacy), "Incompatible ordinary equality");
          };
          reject();
          EXPECT_EQ(result, nullptr);
        } else {
          evaluate(legacy);
          EXPECT_TRUE(result->as<SimpleVector<bool>>()->valueAt(0));
        }
        result.reset();
        evaluate(matching);
        if (i == 1) {
          EXPECT_EQ(result->isNullAt(0), spark);
          if (!spark) {
            EXPECT_TRUE(result->equalValueAt(a.get(), 0, 0));
          }
        } else {
          EXPECT_EQ(
              result->as<SimpleVector<bool>>()->valueAt(0), spark || i == 3);
        }
      }
    }
  }
}

TEST_F(NullIfExprTest, equalityErrorsBypassFoldRecovery) {
  using Mode = CompareFlags::NullHandlingMode;
  auto spark = core::QueryCtx::Builder()
                   .ordinaryEqualityMode(Mode::kNullAsValue)
                   .build();
  auto presto = core::QueryCtx::Builder()
                    .ordinaryEqualityMode(Mode::kNullAsIndeterminate)
                    .build();
  core::ExecCtx exec(pool(), presto.get());
  auto c = std::make_shared<core::ConstantTypedExpr>(
      makeArrayVectorFromJson<int32_t>({"[1, null]"}));
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);
  auto match =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "case", c, c, yes, no);
  auto folded = expression::optimize(match, spark.get(), pool());
  auto wrapped =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "eq", folded, yes);
  auto input = BaseVector::create<RowVector>(ROW({}), 1, pool());
  for (bool literal : {false, true}) {
    for (bool useTry : {false, true}) {
      SCOPED_TRACE(fmt::format("literal={}, try={}", literal, useTry));
      int calls = 0;
      expression::MakeFailExpr recover =
          [&](const std::string&, const TypePtr&) -> core::TypedExprPtr {
        ++calls;
        if (literal) {
          return no;
        }
        return parseExpr("cast(fail('deferred') as boolean)", ROW({}));
      };
      std::vector<VectorPtr> results(2);
      auto run = [&] {
        auto root =
            expression::optimize(wrapped, presto.get(), pool(), recover);
        if (useTry) {
          root = std::make_shared<core::CallTypedExpr>(BOOLEAN(), "try", root);
        }
        ExprSet set({yes, root}, &exec, false);
        EvalCtx ctx(&exec, &set, input.get());
        set.eval(SelectivityVector(1), ctx, results);
      };
      auto reject = [&] {
        VELOX_ASSERT_USER_THROW(run(), "Incompatible ordinary equality");
      };
      reject();
      EXPECT_EQ(calls, 0);
      EXPECT_EQ(results[0], nullptr);
      EXPECT_EQ(results[1], nullptr);
      auto valid = expression::optimize(wrapped, spark.get(), pool(), recover);
      ASSERT_TRUE(valid->isConstantKind());
      EXPECT_TRUE(valid->asUnchecked<core::ConstantTypedExpr>()->toBool());
      EXPECT_EQ(calls, 0);
    }
  }
  EXPECT_THROW(
      expression::optimize(wrapped, presto.get(), pool()), VeloxUserError);
  auto mixed = std::make_shared<core::NullIfTypedExpr>(
      std::make_shared<core::ConstantTypedExpr>(INTEGER(), int32_t{1}),
      std::make_shared<core::ConstantTypedExpr>(BIGINT(), int64_t{1}),
      BIGINT());
  int recovered = 0;
  expression::MakeFailExpr recover = [&](const std::string&,
                                         const TypePtr& type) {
    ++recovered;
    return std::make_shared<core::ConstantTypedExpr>(type, int32_t{0});
  };
  auto rejectMixed = [&] {
    VELOX_ASSERT_USER_THROW(
        expression::optimize(mixed, spark.get(), pool(), recover),
        "NULLIF requires same-type operands");
  };
  rejectMixed();
  EXPECT_EQ(recovered, 0);
  VELOX_ASSERT_USER_THROW(
      expression::optimize(mixed, spark.get(), pool()),
      "NULLIF requires same-type operands");
}

TEST_F(NullIfExprTest, skippedEqualityDependency) {
  auto spark =
      core::QueryCtx::Builder()
          .ordinaryEqualityMode(CompareFlags::NullHandlingMode::kNullAsValue)
          .build();
  core::ExecCtx exec(pool(), spark.get());
  auto a = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto c = std::make_shared<core::ConstantTypedExpr>(a);
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);
  auto match =
      std::make_shared<core::CallTypedExpr>(BOOLEAN(), "case", c, c, yes, no);
  auto folded = expression::optimize(match, spark.get(), pool());
  auto flag = std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(), "x");
  auto parent = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), "coalesce", flag, folded);
  // The first argument is non-null. Checking only evaluated children would
  // miss the dependency of the second argument.
  auto input = makeRowVector({"x"}, {makeFlatVector<bool>({false})});
  ExprSet set({folded, parent}, &exec, false);
  EvalCtx other(execCtx_.get(), &set, input.get());
  EvalCtx same(&exec, &set, input.get());
  SelectivityVector rows(1);
  for (const auto& root : set.exprs()) {
    VectorPtr result;
    VELOX_ASSERT_USER_THROW(
        root->evalSimplified(rows, other, result),
        "Incompatible ordinary equality");
    EXPECT_EQ(result, nullptr);
    auto reject = [&] {
      VELOX_ASSERT_USER_THROW(
          root->evalSpecialFormSimplified(rows, other, result),
          "Incompatible ordinary equality");
    };
    reject();
    EXPECT_EQ(result, nullptr);
    result.reset();
    root->evalSpecialFormSimplified(rows, same, result);
    ASSERT_FALSE(result->isNullAt(0));
    EXPECT_EQ(
        result->as<SimpleVector<bool>>()->valueAt(0), root == set.expr(0));
  }
}

TEST_F(NullIfExprTest, foldingDependentRowErrorPreservesBinding) {
  using Mode = CompareFlags::NullHandlingMode;
  auto spark = core::QueryCtx::Builder()
                   .ordinaryEqualityMode(Mode::kNullAsValue)
                   .build();
  auto presto = core::QueryCtx::Builder()
                    .ordinaryEqualityMode(Mode::kNullAsIndeterminate)
                    .build();
  core::ExecCtx sparkExec(pool(), spark.get()),
      prestoExec(pool(), presto.get());
  auto array = std::make_shared<core::ConstantTypedExpr>(
      makeArrayVectorFromJson<int32_t>({"[1, null]"}));
  auto integer = [](int64_t value) {
    return std::make_shared<core::ConstantTypedExpr>(BIGINT(), value);
  };
  // The denominator is zero under Spark equality and one under Presto.
  auto denominator = std::make_shared<core::CallTypedExpr>(
      BIGINT(), "case", array, array, integer(0), integer(1));
  auto original = std::make_shared<core::CallTypedExpr>(
      BIGINT(), "divide", integer(7), denominator);
  auto row = BaseVector::create<RowVector>(ROW({}), 1, pool());
  std::vector<VectorPtr> results(2);
  auto evaluate = [&](const core::TypedExprPtr& expr, core::ExecCtx& exec) {
    results.assign(2, nullptr);
    auto wrapped = std::make_shared<core::CallTypedExpr>(BIGINT(), "try", expr);
    ExprSet set({integer(99), wrapped}, &exec, false);
    EvalCtx ctx(&exec, &set, row.get());
    set.eval(SelectivityVector(1), ctx, results);
  };
  evaluate(original, prestoExec);
  ASSERT_FALSE(results[1]->isNullAt(0));
  EXPECT_EQ(results[1]->as<SimpleVector<int64_t>>()->valueAt(0), 7);
  evaluate(original, sparkExec);
  EXPECT_TRUE(results[1]->isNullAt(0));

  int calls = 0;
  auto optimized = expression::optimize(
      original, spark.get(), pool(), [&](const std::string&, const TypePtr&) {
        ++calls;
        return parseExpr("cast(fail('division by zero') as bigint)", ROW({}));
      });
  EXPECT_EQ(calls, 0);
  evaluate(optimized, sparkExec);
  EXPECT_TRUE(results[1]->isNullAt(0));
  VELOX_ASSERT_USER_THROW(
      evaluate(optimized, prestoExec), "Incompatible ordinary equality");
  EXPECT_EQ(results[0], nullptr);
  EXPECT_EQ(results[1], nullptr);
}

TEST_F(NullIfExprTest, unboundEqualityRejectedOnExplicitContexts) {
  using Mode = CompareFlags::NullHandlingMode;
  auto legacyQuery = core::QueryCtx::create();
  core::ExecCtx legacyExecCtx(pool_.get(), legacyQuery.get());
  auto array = makeArrayVectorFromJson<int32_t>({"[1, null]"});
  auto input = makeRowVector({"a"}, {array});
  auto value = std::make_shared<core::ConstantTypedExpr>(array);
  auto field = std::make_shared<core::FieldAccessTypedExpr>(array->type(), "a");
  auto yes = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), true);
  auto no = std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), false);

  // Roots 0 and 1 fold under legacy rules; roots 2 and 3 remain live special
  // forms; root 4 is a plain independent literal.
  std::vector<core::TypedExprPtr> sources{
      std::make_shared<core::NullIfTypedExpr>(value, value, array->type()),
      std::make_shared<core::CallTypedExpr>(
          BOOLEAN(), "case", value, value, yes, no),
      std::make_shared<core::NullIfTypedExpr>(field, value, array->type()),
      std::make_shared<core::CallTypedExpr>(
          BOOLEAN(), "case", field, value, yes, no),
      yes};
  SelectivityVector rows(1);
  const std::string error = "Incompatible ordinary equality";

  for (bool fold : {false, true}) {
    SCOPED_TRACE(fold ? "fold=true" : "fold=false");
    ExprSet legacySet(sources, &legacyExecCtx, fold);

    // On its own unbound context, legacy Presto equality gives [1, null] for
    // NULLIF and false for simple CASE on [1, null].
    {
      EvalCtx legacyEval(&legacyExecCtx, &legacySet, input.get());
      std::vector<VectorPtr> results;
      legacySet.eval(rows, legacyEval, results);
      assertEqualVectors(array, results[0]);
      EXPECT_FALSE(results[1]->as<SimpleVector<bool>>()->valueAt(0));
      assertEqualVectors(array, results[2]);
      EXPECT_FALSE(results[3]->as<SimpleVector<bool>>()->valueAt(0));
      EXPECT_TRUE(results[4]->as<SimpleVector<bool>>()->valueAt(0));
    }

    for (auto explicitMode : {Mode::kNullAsIndeterminate, Mode::kNullAsValue}) {
      SCOPED_TRACE(
          explicitMode == Mode::kNullAsValue ? "explicit=kNullAsValue"
                                             : "explicit=kNullAsIndeterminate");
      auto boundQuery =
          core::QueryCtx::Builder().ordinaryEqualityMode(explicitMode).build();
      core::ExecCtx boundExecCtx(pool_.get(), boundQuery.get());
      auto sentinel = makeFlatVector<bool>({false});

      // Full-range evaluation rejects before writing any slot.
      {
        EvalCtx boundEval(&boundExecCtx, &legacySet, input.get());
        std::vector<VectorPtr> results(5, sentinel);
        VELOX_ASSERT_USER_THROW(
            legacySet.eval(rows, boundEval, results), error);
        for (int j = 0; j < 5; ++j) {
          EXPECT_EQ(results[j].get(), sentinel.get());
        }
      }

      for (int i = 0; i < 4; ++i) {
        SCOPED_TRACE(fmt::format("root={}", i));
        // Single-root slice evaluation rejects before writing.
        {
          EvalCtx boundEval(&boundExecCtx, &legacySet, input.get());
          std::vector<VectorPtr> results(5, sentinel);
          VELOX_ASSERT_USER_THROW(
              legacySet.eval(i, i + 1, true, rows, boundEval, results), error);
          for (int j = 0; j < 5; ++j) {
            EXPECT_EQ(results[j].get(), sentinel.get());
          }
        }
        // Direct node evaluation (regular and simplified) also rejects.
        for (bool simplified : {false, true}) {
          EvalCtx boundEval(&boundExecCtx, &legacySet, input.get());
          VectorPtr result = sentinel;
          if (simplified) {
            VELOX_ASSERT_USER_THROW(
                legacySet.expr(i)->evalSimplified(rows, boundEval, result),
                error);
          } else {
            VELOX_ASSERT_USER_THROW(
                legacySet.expr(i)->eval(rows, boundEval, result), error);
          }
          EXPECT_EQ(result.get(), sentinel.get());
        }
      }

      // The independent literal slice is unaffected by legacy siblings.
      {
        EvalCtx boundEval(&boundExecCtx, &legacySet, input.get());
        std::vector<VectorPtr> results(5, sentinel);
        legacySet.eval(4, 5, true, rows, boundEval, results);
        for (int j = 0; j < 4; ++j) {
          EXPECT_EQ(results[j].get(), sentinel.get());
        }
        EXPECT_FALSE(results[4]->isNullAt(0));
        EXPECT_TRUE(results[4]->as<SimpleVector<bool>>()->valueAt(0));
      }
    }
  }
}

TEST_F(NullIfExprTest, queryScopedOrdinaryEquality) {
  using Mode = CompareFlags::NullHandlingMode;
  auto run = [](std::optional<Mode> mode) {
    auto query = mode
        ? core::QueryCtx::Builder().ordinaryEqualityMode(*mode).build()
        : core::QueryCtx::create();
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
