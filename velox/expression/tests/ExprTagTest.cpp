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

#include "velox/core/Expressions.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExpressionExceptionProperties.h"
#include "velox/functions/prestosql/tests/utils/FunctionBaseTest.h"

namespace facebook::velox::exec {
namespace {

// The error reports the tag of the expression that throws. The SQL parser tags
// each expression with its offset in the SQL text.
class ExprTagTest : public functions::test::FunctionBaseTest {
 protected:
  // Asserts that evaluating 'exprSet' over data_ fails with an error that
  // contains 'expectedError' and reports 'expectedTag'.
  void assertErrorTag(
      ExprSet& exprSet,
      const std::string& expectedTag,
      const std::string& expectedError) {
    EXPECT_THAT(
        [&] { evaluate(exprSet, data_); },
        ::testing::Throws<VeloxException>(::testing::AllOf(
            ::testing::Property(
                &VeloxException::message, ::testing::HasSubstr(expectedError)),
            ::testing::ResultOf(
                [](const VeloxException& e) {
                  return dynamic_cast<const ExpressionExceptionProperties*>(
                      e.properties().get());
                },
                ::testing::Pointee(
                    ::testing::Field(
                        &ExpressionExceptionProperties::tag, expectedTag))))));
  }

  // With constant folding the optimizer rewrites the expression before
  // compilation. Without it the compiler sees the expression as is.
  void assertExprErrorTag(
      const core::TypedExprPtr& expr,
      const std::string& expectedTag,
      const std::string& expectedError = kDivideByZero) {
    for (const bool enableConstantFolding : {true, false}) {
      SCOPED_TRACE(
          fmt::format(
              "{}, enableConstantFolding: {}",
              expr->toString(),
              enableConstantFolding));
      ExprSet exprSet({expr}, &execCtx_, enableConstantFolding);
      assertErrorTag(exprSet, expectedTag, expectedError);
    }
  }

  void assertSqlErrorTag(
      const std::string& sql,
      const std::string& expectedTag,
      const std::string& expectedError = kDivideByZero) {
    SCOPED_TRACE(sql);
    assertExprErrorTag(parse(sql), expectedTag, expectedError);
  }

  core::TypedExprPtr parse(const std::string& sql) {
    return makeTypedExpr(sql, rowType_);
  }

  // Returns cast(c2 as BIGINT), which fails on row 1 ("x").
  static core::TypedExprPtr castC2(std::string tag = {}) {
    return std::make_shared<core::CastTypedExpr>(
        BIGINT(),
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c2"),
        false,
        std::move(tag));
  }

  static core::TypedExprPtr abs(const core::TypedExprPtr& input) {
    return std::make_shared<core::CallTypedExpr>(
        BIGINT(), std::vector<core::TypedExprPtr>{input}, "abs", "abs");
  }

  static constexpr const char* kDivideByZero = "Cannot divide by 0";
  static constexpr const char* kCastError = "Cannot cast VARCHAR 'x' to BIGINT";

  // c0 % c1 fails on every row: c1 is 0.
  const RowVectorPtr data_ = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}),
      makeFlatVector<int64_t>({0, 0, 0}),
      makeFlatVector<std::string>({"1", "x", "3"}),
  });
  const RowTypePtr rowType_ = data_->rowType();
};

// The tag is the one of the expression that throws, not of its parent.
TEST_F(ExprTagTest, nested) {
  assertSqlErrorTag("c0 % c1", "3");
  assertSqlErrorTag("c0 + c0 % c1", "8");
  assertSqlErrorTag("abs(c0 % c1)", "7");
  assertSqlErrorTag("transform(array[c0], x -> x % c1)", "28");
}

// Special forms get the tag through constructSpecialForm().
TEST_F(ExprTagTest, specialForms) {
  {
    ExprSet exprSet({parse("try(c0 % c1)")}, &execCtx_);
    ASSERT_EQ(exprSet.exprs()[0]->name(), "try");
    ASSERT_EQ(exprSet.exprs()[0]->tag(), "0");
  }
  assertSqlErrorTag("if(c0 > 0, c0 % c1, 0)", "14");
  assertSqlErrorTag("coalesce(c0 % c1, 1)", "12");
  assertSqlErrorTag("c0 > 0 AND c0 % c1 > 0", "14");

  // A cast that fails reports its own tag. A cast to the type of its input
  // compiles to the input, which keeps its own tag.
  assertExprErrorTag(castC2("cast"), "cast", kCastError);
  assertExprErrorTag(
      std::make_shared<core::CastTypedExpr>(BIGINT(), parse("c0 % c1"), false),
      "3");
  assertExprErrorTag(
      std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          "plus",
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0"),
          castC2("cast")),
      "cast",
      kCastError);
}

// An expression without a tag reports no tag, also under a tagged parent.
TEST_F(ExprTagTest, untagged) {
  assertExprErrorTag(
      std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          "mod",
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c0"),
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "c1")),
      "");
  assertExprErrorTag(castC2(), "", kCastError);
  assertExprErrorTag(abs(castC2()), "", kCastError);
  assertExprErrorTag(
      abs(std::make_shared<core::CallTypedExpr>(
          BIGINT(),
          "subscript",
          parse("array[c0]"),
          std::make_shared<core::ConstantTypedExpr>(BIGINT(), 2LL))),
      "",
      "Array subscript index out of bounds");
}

// A rewrite keeps the tag of the expression it replaces.
TEST_F(ExprTagTest, rewrites) {
  // With constant folding, (1 - 1) folds to 0 and the optimizer rebuilds the
  // mod over it.
  assertSqlErrorTag("c0 % (1 - 1)", "3");

  // Constant folding rewrites split_to_map with a lambda to
  // $internal$split_to_map.
  ExprSet exprSet(
      {parse("split_to_map(c2, ',', ':', (k, v1, v2) -> v1)")},
      &execCtx_,
      /*enableConstantFolding=*/true);
  ASSERT_EQ(exprSet.exprs()[0]->name(), "$internal$split_to_map");
  assertErrorTag(exprSet, "0", "No delimiter found");
}

// Expressions that differ only in their tags are compiled once. The one
// compiled first keeps its tag.
TEST_F(ExprTagTest, deduplication) {
  ExprSet exprSet({parse("c0 % c1 + c0 % c1")}, &execCtx_);
  const auto& inputs = exprSet.exprs()[0]->inputs();
  ASSERT_EQ(inputs[0], inputs[1]);
  ASSERT_EQ(inputs[0]->tag(), "3");
  assertErrorTag(exprSet, "3", kDivideByZero);
}

} // namespace
} // namespace facebook::velox::exec
