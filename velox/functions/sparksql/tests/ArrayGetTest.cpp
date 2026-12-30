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
#include <optional>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"
#include "velox/functions/sparksql/SparkQueryConfig.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

using namespace facebook::velox;
using namespace facebook::velox::test;
using namespace facebook::velox::functions::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

class ArrayGetTest : public SparkFunctionBaseTest {
 protected:
  template <typename T, typename IndexType>
  std::optional<T> arrayGet(
      const ArrayVectorPtr& arrayVector,
      const std::optional<IndexType>& index,
      const std::string& functionName = "get") {
    auto input =
        makeRowVector({arrayVector, makeConstant(index, arrayVector->size())});
    return evaluateOnce<T>(fmt::format("{}(c0, c1)", functionName), input);
  }

  template <typename IndexType>
  void testArrayGet() {
    auto arrayVector = makeNullableArrayVector<int32_t>({{1, std::nullopt, 2}});

    auto result = arrayGet<int32_t, IndexType>(arrayVector, 0);
    EXPECT_EQ(result, 1);
    result = arrayGet<int32_t, IndexType>(arrayVector, 1);
    EXPECT_EQ(result, std::nullopt);
    result = arrayGet<int32_t, IndexType>(arrayVector, 2);
    EXPECT_EQ(result, 2);

    result = arrayGet<int32_t, IndexType>(arrayVector, -1);
    EXPECT_EQ(result, std::nullopt);
    result = arrayGet<int32_t, IndexType>(arrayVector, 3);
    EXPECT_EQ(result, std::nullopt);
    result = arrayGet<int32_t, IndexType>(arrayVector, std::nullopt);
    EXPECT_EQ(result, std::nullopt);
  }
};

TEST_F(ArrayGetTest, basic) {
  testArrayGet<int8_t>();
  testArrayGet<int16_t>();
  testArrayGet<int32_t>();
  testArrayGet<int64_t>();
}

TEST_F(ArrayGetTest, getArrayItem) {
  auto arrayVector = makeNullableArrayVector<int32_t>({{1, std::nullopt, 2}});
  auto getArrayItem = [&](std::optional<int64_t> index) {
    return arrayGet<int32_t, int64_t>(arrayVector, index, "get_array_item");
  };

  for (const auto& ansiEnabled : {"false", "true"}) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          ansiEnabled}});
    EXPECT_EQ(getArrayItem(0), 1);
    EXPECT_EQ(getArrayItem(1), std::nullopt);
    EXPECT_EQ(getArrayItem(2), 2);
    EXPECT_EQ(getArrayItem(std::nullopt), std::nullopt);

    // All integer index types are supported.
    EXPECT_EQ((arrayGet<int32_t, int8_t>(arrayVector, 2, "get_array_item")), 2);
    EXPECT_EQ(
        (arrayGet<int32_t, int16_t>(arrayVector, 2, "get_array_item")), 2);
    EXPECT_EQ(
        (arrayGet<int32_t, int32_t>(arrayVector, 2, "get_array_item")), 2);
  }

  // ANSI disabled: a negative or out-of-bounds index returns NULL.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "false"}});
  EXPECT_EQ(getArrayItem(-1), std::nullopt);
  EXPECT_EQ(getArrayItem(3), std::nullopt);

  // ANSI enabled: throws. get keeps returning NULL.
  queryCtx_->testingOverrideConfigUnsafe(
      {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled), "true"}});
  VELOX_ASSERT_USER_THROW_CODE(
      getArrayItem(-1),
      spark_error_code::kInvalidArrayIndex,
      "Array subscript index cannot be negative, Index: -1");
  VELOX_ASSERT_USER_THROW_CODE(
      getArrayItem(3),
      spark_error_code::kInvalidArrayIndex,
      "Array subscript index out of bounds, Index: 3 Array size: 3");
  VELOX_ASSERT_USER_THROW_CODE(
      (arrayGet<int32_t, int8_t>(arrayVector, 5, "get_array_item")),
      spark_error_code::kInvalidArrayIndex,
      "Array subscript index out of bounds, Index: 5 Array size: 3");
  EXPECT_EQ((arrayGet<int32_t, int64_t>(arrayVector, -1)), std::nullopt);
  EXPECT_EQ((arrayGet<int32_t, int64_t>(arrayVector, 3)), std::nullopt);

  // Without error details, e.g. under TRY, no message or code is attached.
  {
    ScopedThreadSkipErrorDetails skipErrorDetails;
    for (const auto index : {-1, 3}) {
      EXPECT_THAT(
          [&] { getArrayItem(index); },
          ::testing::Throws<VeloxUserError>(::testing::AllOf(
              ::testing::Property(
                  &VeloxUserError::message, ::testing::IsEmpty()),
              ::testing::Property(
                  &VeloxUserError::errorCode,
                  ::testing::Eq(error_code::kInvalidArgument)))))
          << "index " << index;
    }
  }

  // Non-constant index.
  auto input = makeRowVector({
      makeArrayVector<int32_t>({{1, 2, 3}, {1, 2}, {1}}),
      makeFlatVector<int32_t>({0, 1, -2}),
  });
  VELOX_ASSERT_USER_THROW_CODE(
      evaluate("get_array_item(c0, c1)", input),
      spark_error_code::kInvalidArrayIndex,
      "Array subscript index cannot be negative, Index: -2");
  assertEqualVectors(
      makeNullableFlatVector<int32_t>({1, 2, std::nullopt}),
      evaluate("try(get_array_item(c0, c1))", input));

  // The error reports the array size of the failing row.
  input = makeRowVector({
      makeArrayVector<int32_t>({{1, 2, 3}, {1, 2}}),
      makeFlatVector<int32_t>({0, 5}),
  });
  VELOX_ASSERT_USER_THROW_CODE(
      evaluate("get_array_item(c0, c1)", input),
      spark_error_code::kInvalidArrayIndex,
      "Array subscript index out of bounds, Index: 5 Array size: 2");

  // TRY returns NULL for the failing rows.
  assertEqualVectors(
      makeNullableFlatVector<int32_t>({1, std::nullopt}),
      evaluate("try(get_array_item(c0, c1))", input));
}
} // namespace
} // namespace facebook::velox::functions::sparksql::test
