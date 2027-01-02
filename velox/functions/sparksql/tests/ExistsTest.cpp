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

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

using namespace facebook::velox::test;

class ExistsTest : public SparkFunctionBaseTest {
 protected:
  // The expression parser reads 'exists' as the SQL EXISTS keyword, so the
  // tests call the function through a prefixed name.
  static void SetUpTestCase() {
    SparkFunctionBaseTest::SetUpTestCase();
    sparksql::registerFunctions("spark_");
  }

  void testExists(
      const std::string& expression,
      const RowVectorPtr& input,
      const std::vector<std::optional<bool>>& expected) {
    auto result = evaluate(expression, input);
    assertEqualVectors(makeNullableFlatVector<bool>(expected), result);
  }

  // Checks exists() with the two-argument form, with an explicit 'true' and
  // with 'false' for the third argument.
  void testExists(
      const std::string& lambda,
      const RowVectorPtr& input,
      const std::vector<std::optional<bool>>& threeValued,
      const std::vector<std::optional<bool>>& twoValued) {
    testExists(fmt::format("spark_exists(c0, {})", lambda), input, threeValued);
    testExists(
        fmt::format("spark_exists(c0, {}, true)", lambda), input, threeValued);
    testExists(
        fmt::format("spark_exists(c0, {}, false)", lambda), input, twoValued);
  }
};

TEST_F(ExistsTest, basic) {
  auto input = makeRowVector({makeArrayVectorFromJson<int64_t>({
      "[1, null]",
      "[2, null]",
      "[]",
      "null",
      "[null]",
      "[0, 1]",
      "[null, 3, null]",
  })});

  testExists(
      "x -> greaterthan(x, 1)",
      input,
      // No match, but a NULL predicate result gives NULL.
      {std::nullopt, true, false, std::nullopt, std::nullopt, false, true},
      // A NULL predicate result counts as false. A NULL array is still NULL.
      {false, true, false, std::nullopt, false, false, true});
}

TEST_F(ExistsTest, predicateOnOtherColumn) {
  // The predicate can be NULL for a non-NULL array because of another column,
  // so the result isn't simply NULL when an input is NULL.
  auto input = makeRowVector({
      makeArrayVectorFromJson<int64_t>({"[1, 2]", "[1, 2]", "[1, 2]", "[]"}),
      makeNullableFlatVector<int64_t>({std::nullopt, 0, 5, std::nullopt}),
  });

  testExists(
      "x -> greaterthan(x, c1)",
      input,
      {std::nullopt, true, false, false},
      {false, true, false, false});
}

TEST_F(ExistsTest, encodings) {
  auto base = makeArrayVectorFromJson<int64_t>({
      "[1, null]",
      "[2, null]",
      "null",
      "[0]",
  });
  // Reverse the rows: [0], null, [2, null], [1, null].
  auto input = makeRowVector({wrapInDictionary(makeIndicesInReverse(4), base)});

  testExists(
      "x -> greaterthan(x, 1)",
      input,
      {false, std::nullopt, true, std::nullopt},
      {false, std::nullopt, true, false});
}

TEST_F(ExistsTest, errors) {
  // checked_divide(x, x) fails for x = 0. A matching element still wins over
  // an error in another element, as in any_match; otherwise the error is
  // raised. The flag doesn't change error handling.
  auto lambda = "x -> greaterthan(checked_divide(x, x), x)";
  auto matched = makeRowVector({makeArrayVectorFromJson<int64_t>({
      "[0, -1]",
      "[-1, 0, null]",
  })});
  testExists(lambda, matched, {true, true}, {true, true});

  auto failing = makeRowVector({makeArrayVectorFromJson<int64_t>({
      "[0, null]",
  })});
  for (const auto& flag : {"", ", true", ", false"}) {
    VELOX_ASSERT_THROW(
        evaluate(fmt::format("spark_exists(c0, {}{})", lambda, flag), failing),
        "division by zero");
  }
}

TEST_F(ExistsTest, invalidFlag) {
  auto input = makeRowVector({
      makeArrayVectorFromJson<int64_t>({"[1, null]"}),
      makeFlatVector<bool>({false}),
  });

  VELOX_ASSERT_THROW(
      evaluate("spark_exists(c0, x -> greaterthan(x, 1), c1)", input),
      "Argument must be constant");

  // A NULL flag fails only when the function is evaluated.
  const auto nullFlag =
      "spark_exists(c0, x -> greaterthan(x, 1), cast(null as boolean))";
  VELOX_ASSERT_THROW(
      evaluate(nullFlag, input),
      "followThreeValuedLogic must not be NULL for spark_exists");
  assertEqualVectors(
      makeNullConstant(TypeKind::BOOLEAN, 1),
      evaluate(fmt::format("try({})", nullFlag), input));
  assertEqualVectors(
      makeFlatVector<bool>({false}),
      evaluate(fmt::format("if(c1, {}, false)", nullFlag), input));
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
