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
#include <gtest/gtest.h>

#include "velox/core/Expressions.h"
#include "velox/expression/ExprConstants.h"
#include "velox/expression/VectorFunction.h"
#include "velox/functions/lib/SimpleComparisonMatcher.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::functions::prestosql {
namespace {

class SimpleComparisonMatcherTest : public testing::Test,
                                    public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    functions::prestosql::registerAllScalarFunctions(prefix_);
    parse::registerTypeResolver();
  }

  core::TypedExprPtr parseExpression(
      const std::string& text,
      const RowTypePtr& rowType) {
    parse::ParseOptions options;
    options.functionPrefix = prefix_;
    options.parseIntegerAsBigint = false;
    auto untyped = parse::DuckSqlExpressionsParser(options).parseExpr(text);
    return core::Expressions::inferTypes(untyped, rowType, execCtx_->pool());
  }

  std::shared_ptr<core::QueryCtx> queryCtx_{core::QueryCtx::create()};
  std::unique_ptr<core::ExecCtx> execCtx_{
      std::make_unique<core::ExecCtx>(pool_.get(), queryCtx_.get())};
  const std::string prefix_ = "tp.";
};

class TestFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& /* outputType */,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    VELOX_UNSUPPORTED();
  }

  static std::vector<std::shared_ptr<exec::FunctionSignature>> signatures() {
    return {exec::FunctionSignatureBuilder()
                .typeVariable("T")
                .returnType("array(T)")
                .argumentType("array(T)")
                .argumentType("function(T,T,integer)")
                .build()};
  }
};

TEST_F(SimpleComparisonMatcherTest, basic) {
  exec::registerVectorFunction(
      prefix_ + "test_array_sort",
      TestFunction::signatures(),
      std::make_unique<TestFunction>());

  const auto inputType = ROW({"a"}, {ARRAY(ROW({"f", "g"}, INTEGER()))});

  auto checker = std::make_unique<SimpleComparisonChecker>();

  auto testMatcher = [&](const std::string& expr,
                         std::optional<bool> lessThan) {
    SCOPED_TRACE(expr);
    auto parsedExpr = parseExpression(
        fmt::format("test_array_sort(a, (x, y) -> {})", expr), inputType);

    auto lambdaExpr = std::dynamic_pointer_cast<const core::LambdaTypedExpr>(
        parsedExpr->inputs()[1]);

    auto comparison = checker->isSimpleComparison(prefix_, *lambdaExpr);

    ASSERT_EQ(lessThan.has_value(), comparison.has_value());
    if (lessThan.has_value()) {
      ASSERT_EQ(lessThan.value(), comparison->isLessThen);

      auto field = dynamic_cast<const core::DereferenceTypedExpr*>(
          comparison->expr.get());
      ASSERT_TRUE(field != nullptr);
      ASSERT_EQ(0, field->index());
    }
  };

  // Different ways to define x < y (asc) sort order.
  testMatcher("if(x.f > y.f, 1, if(x.f < y.f, -1, 0))", true);
  testMatcher("if(x.f > y.f, 1, if(y.f > x.f, -1, 0))", true);
  testMatcher("if(x.f > y.f, 1, if(x.f = y.f, 0, -1))", true);

  testMatcher("if(x.f < y.f, -1, if(x.f > y.f, 1, 0))", true);
  testMatcher("if(x.f < y.f, -1, if(y.f < x.f, 1, 0))", true);
  testMatcher("if(x.f < y.f, -1, if(x.f = y.f, 0, 1))", true);

  testMatcher("if(x.f = y.f, 0, if(x.f < y.f, -1, 1))", true);
  testMatcher("if(x.f = y.f, 0, if(y.f > x.f, -1, 1))", true);
  testMatcher("if(x.f = y.f, 0, if(x.f > y.f, 1, -1))", true);
  testMatcher("if(x.f = y.f, 0, if(y.f < x.f, 1, -1))", true);

  // Different ways to define x > y (desc) sort order.
  testMatcher("if (x.f < y.f, 1, if (x.f > y.f, -1, 0))", false);
  testMatcher("if (x.f < y.f, 1, if (y.f < x.f, -1, 0))", false);
  testMatcher("if (x.f < y.f, 1, if (y.f = x.f, 0, -1))", false);

  testMatcher("if (x.f > y.f, -1, if (x.f < y.f, 1, 0))", false);
  testMatcher("if (x.f > y.f, -1, if (y.f > x.f, 1, 0))", false);
  testMatcher("if (x.f > y.f, -1, if (y.f = x.f, 0, 1))", false);

  testMatcher("if(x.f = y.f, 0, if(x.f < y.f, 1, -1))", false);
  testMatcher("if(x.f = y.f, 0, if(y.f > x.f, 1, -1))", false);
  testMatcher("if(x.f = y.f, 0, if(x.f > y.f, -1, 1))", false);
  testMatcher("if(x.f = y.f, 0, if(y.f < x.f, -1, 1))", false);

  // Non-matching expressions.
  testMatcher("if(x.f + y.f > 0, 1, -1)", std::nullopt);
  testMatcher("if(x.f < y.f, 1, -1)", std::nullopt);
  testMatcher("if(x.f = y.f, 0, if(x.f > y.f, -1, 0))", std::nullopt);
  testMatcher("if(x.f = y.f, 1, if(x.f > y.f, -1, 0))", std::nullopt);
  testMatcher("if(x.f > (y.f + 5), 1, if(x.f < y.f, -1, 0))", std::nullopt);
  testMatcher("x.f + y.f", std::nullopt);
}

TEST_F(SimpleComparisonMatcherTest, transformSafety) {
  const auto inputType = ROW({
      {"a", ARRAY(INTEGER())},
      {"scale", INTEGER()},
      {"other_scale", INTEGER()},
      {"weights", ARRAY(INTEGER())},
  });
  SimpleComparisonChecker checker;
  const auto matches = [&](const std::string& comparator) {
    auto parsed = parseExpression(
        fmt::format("array_sort(a, (x, y) -> {})", comparator), inputType);
    const auto* lambda =
        parsed->inputs()[1]->asUnchecked<core::LambdaTypedExpr>();
    return checker.isSimpleComparison(prefix_, *lambda).has_value();
  };
  const auto checkTransforms =
      [&](const std::string& left, const std::string& right, bool expected) {
        SCOPED_TRACE(fmt::format("{} versus {}", left, right));
        EXPECT_EQ(
            expected,
            matches(
                fmt::format(
                    "if({0} < {1}, -1, if({0} > {1}, 1, 0))", left, right)));
      };

  checkTransforms("x * scale", "y * scale", true);
  checkTransforms("x * scale", "y * other_scale", false);
  checkTransforms("x * x", "y * y", true);
  checkTransforms("x + y", "y + x", false);
  checkTransforms("x", "x", false);
  checkTransforms("scale", "other_scale", false);
  checkTransforms("x + random()", "y + random()", false);
  checkTransforms(
      "element_at(transform(weights, w -> w * x), 1)",
      "element_at(transform(weights, w -> w * y), 1)",
      true);
  // Renaming 'x' to 'y' would bind it to the nested lambda parameter.
  checkTransforms(
      "element_at(transform(weights, y -> x), 1)",
      "element_at(transform(weights, y -> y), 1)",
      false);
}

TEST_F(SimpleComparisonMatcherTest, comparatorShape) {
  const auto inputType = ROW("a", ARRAY(INTEGER()));
  SimpleComparisonChecker checker;
  const auto matches = [&](const core::LambdaTypedExpr& lambda) {
    return checker.isSimpleComparison(prefix_, lambda).has_value();
  };

  const auto lambda = std::dynamic_pointer_cast<const core::LambdaTypedExpr>(
      parseExpression(
          "array_sort(a, (x, y) -> if(x < y, -1, if(x > y, 1, 0)))", inputType)
          ->inputs()[1]);
  EXPECT_TRUE(matches(*lambda));
  EXPECT_FALSE(matches(
      core::LambdaTypedExpr(ROW({"x", "y", "z"}, INTEGER()), lambda->body())));

  // The SQL parser rejects two-argument IF, but plans may contain it.
  const auto withoutElse = [](const core::TypedExprPtr& ifExpr) {
    return std::make_shared<core::CallTypedExpr>(
        ifExpr->type(),
        expression::kIf,
        ifExpr->inputs()[0],
        ifExpr->inputs()[1]);
  };
  const auto& body = lambda->body();
  EXPECT_FALSE(
      matches(core::LambdaTypedExpr(lambda->signature(), withoutElse(body))));
  EXPECT_FALSE(matches(
      core::LambdaTypedExpr(
          lambda->signature(),
          std::make_shared<core::CallTypedExpr>(
              body->type(),
              expression::kIf,
              body->inputs()[0],
              body->inputs()[1],
              withoutElse(body->inputs()[2])))));
}

} // namespace
} // namespace facebook::velox::functions::prestosql
