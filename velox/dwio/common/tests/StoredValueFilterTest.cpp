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

#include "velox/dwio/common/StoredValueFilter.h"

#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/type/DecimalUtil.h"

namespace facebook::velox::dwio::common {
namespace {

using velox::common::Filter;
namespace filters = velox::common;

class StoredValueFilterTest : public testing::Test {
 protected:
  // Checks that the filter on stored values of 'fileType' passes the same
  // values and nulls as 'filter' passes on these values read as
  // 'requestedType'.
  static void assertSameRows(
      const Filter& filter,
      const TypePtr& fileType,
      const TypePtr& requestedType) {
    SCOPED_TRACE(
        fmt::format(
            "{} {} -> {}",
            filter.toString(),
            fileType->toString(),
            requestedType->toString()));
    const auto storedFilter =
        toStoredValueFilter(filter, *fileType, *requestedType);
    ASSERT_NE(storedFilter, nullptr);
    const int32_t fileScale =
        fileType->isDecimal() ? getDecimalPrecisionScale(*fileType).second : 0;
    const int128_t multiplier = DecimalUtil::kPowersOfTen
        [getDecimalPrecisionScale(*requestedType).second - fileScale];
    EXPECT_EQ(storedFilter->testNull(), filter.testNull());
    for (int64_t stored = -2'000; stored <= 2'000; ++stored) {
      const int128_t requested = stored * multiplier;
      const bool expected = requestedType->isLongDecimal()
          ? filter.testInt128(requested)
          : filter.testInt64(static_cast<int64_t>(requested));
      const bool actual = fileType->isLongDecimal()
          ? storedFilter->testInt128(stored)
          : storedFilter->testInt64(stored);
      ASSERT_EQ(actual, expected) << "stored value " << stored;
    }
  }
};

TEST_F(StoredValueFilterTest, storedValueTranslation) {
  const auto translation = [](const TypePtr& fileType,
                              const TypePtr& readType) {
    return storedValueTranslation(*fileType, *readType);
  };
  using T = StoredValueTranslation;
  // The values read are the stored values.
  EXPECT_EQ(translation(DECIMAL(7, 2), DECIMAL(10, 2)), T::kNotNeeded);
  EXPECT_EQ(translation(DECIMAL(20, 2), DECIMAL(22, 2)), T::kNotNeeded);
  EXPECT_EQ(translation(INTEGER(), DECIMAL(10, 0)), T::kNotNeeded);
  EXPECT_EQ(translation(INTEGER(), BIGINT()), T::kNotNeeded);
  EXPECT_EQ(translation(INTEGER(), DOUBLE()), T::kNotNeeded);
  // The values read are wider: a larger scale or a long decimal.
  EXPECT_EQ(translation(DECIMAL(7, 2), DECIMAL(12, 4)), T::kNeeded);
  EXPECT_EQ(translation(INTEGER(), DECIMAL(12, 2)), T::kNeeded);
  EXPECT_EQ(translation(DECIMAL(7, 2), DECIMAL(20, 2)), T::kNeeded);
  EXPECT_EQ(translation(BIGINT(), DECIMAL(25, 0)), T::kNeeded);
  EXPECT_EQ(translation(DECIMAL(20, 2), DECIMAL(22, 4)), T::kNeeded);
  // The values read are narrower: a smaller scale or a short decimal read from
  // a long decimal.
  EXPECT_EQ(translation(DECIMAL(38, 18), DECIMAL(38, 2)), T::kNotPossible);
  EXPECT_EQ(translation(DECIMAL(20, 4), DECIMAL(10, 2)), T::kNotPossible);
  EXPECT_EQ(translation(DECIMAL(20, 2), DECIMAL(18, 2)), T::kNotPossible);
  EXPECT_EQ(translation(DECIMAL(20, 2), DECIMAL(18, 4)), T::kNotPossible);
}

TEST_F(StoredValueFilterTest, translationNotNeededOrNotPossible) {
  const auto filter = Filter::greaterThanOrEqual(0);
  VELOX_ASSERT_THROW(
      toStoredValueFilter(*filter, *DECIMAL(7, 2), *DECIMAL(10, 2)), "");
  VELOX_ASSERT_THROW(
      toStoredValueFilter(*filter, *DECIMAL(20, 2), *DECIMAL(18, 2)), "");
}

TEST_F(StoredValueFilterTest, bigintRange) {
  for (const auto& [fileType, requestedType] :
       std::vector<std::pair<TypePtr, TypePtr>>{
           {DECIMAL(7, 2), DECIMAL(12, 4)},
           {DECIMAL(15, 2), DECIMAL(17, 4)},
           {INTEGER(), DECIMAL(12, 2)},
           {BIGINT(), DECIMAL(18, 1)}}) {
    for (bool nullAllowed : {false, true}) {
      // Inclusive, exclusive, negative and one-sided bounds.
      assertSameRows(
          *Filter::between(-150'050, 150'050, nullAllowed),
          fileType,
          requestedType);
      assertSameRows(
          *Filter::between(-150'000, 150'000, nullAllowed),
          fileType,
          requestedType);
      assertSameRows(
          *Filter::greaterThan(-1'000, nullAllowed), fileType, requestedType);
      assertSameRows(
          *Filter::lessThan(-1'000, nullAllowed), fileType, requestedType);
      assertSameRows(
          *Filter::lessThanOrEqual(-999, nullAllowed), fileType, requestedType);
      // No stored value reads as a value in [1, 99] if 10^k is 100.
      assertSameRows(
          *Filter::between(1, 99, nullAllowed), fileType, requestedType);
      assertSameRows(
          *Filter::notBetween(-150'050, 150'050, nullAllowed),
          fileType,
          requestedType);
      assertSameRows(
          *Filter::notBetween(1, 99, nullAllowed), fileType, requestedType);
    }
  }
}

TEST_F(StoredValueFilterTest, bigintValues) {
  const auto fileType = DECIMAL(7, 2);
  const auto requestedType = DECIMAL(12, 4);
  for (bool nullAllowed : {false, true}) {
    // Hash table, bitmask and single value filters, with values that are and
    // are not multiples of 100.
    assertSameRows(
        *Filter::in({-150'000, -1'234, 0, 200, 99'900, 1'000'000}, nullAllowed),
        fileType,
        requestedType);
    assertSameRows(
        *Filter::in({-300, -250, -200, 100, 150}, nullAllowed),
        fileType,
        requestedType);
    assertSameRows(
        *Filter::in({-150, 1'234, 99'999}, nullAllowed),
        fileType,
        requestedType);
    assertSameRows(
        *Filter::notIn(
            {-150'000, -1'234, 0, 200, 99'900, 1'000'000}, nullAllowed),
        fileType,
        requestedType);
    assertSameRows(
        *Filter::notIn({-300, -250, -200, 100, 150}, nullAllowed),
        fileType,
        requestedType);
    assertSameRows(
        *Filter::notIn({-150, 1'234, 99'999}, nullAllowed),
        fileType,
        requestedType);
  }
}

// A filter may hold a value twice. Stored values 0, 0 and 2 are not the range
// [0, 2].
TEST_F(StoredValueFilterTest, bigintValuesWithDuplicates) {
  const auto fileType = DECIMAL(7, 2);
  const auto requestedType = DECIMAL(11, 6);
  for (bool nullAllowed : {false, true}) {
    assertSameRows(
        *Filter::in({0, 0, 20'000}, nullAllowed), fileType, requestedType);
    assertSameRows(
        *Filter::notIn({0, 0, 20'000}, nullAllowed), fileType, requestedType);
  }
}

TEST_F(StoredValueFilterTest, bigintMultiRange) {
  for (bool nullAllowed : {false, true}) {
    assertSameRows(
        *Filter::bigintOr(
            Filter::lessThan(-50'050), Filter::between(1, 99), nullAllowed),
        DECIMAL(7, 2),
        DECIMAL(12, 4));
    assertSameRows(
        *Filter::bigintOr(
            Filter::between(-150, 150),
            Filter::greaterThan(150'050),
            nullAllowed),
        DECIMAL(7, 2),
        DECIMAL(12, 4));
  }
}

TEST_F(StoredValueFilterTest, hugeint) {
  for (const auto& [fileType, requestedType] :
       std::vector<std::pair<TypePtr, TypePtr>>{
           {DECIMAL(5, 2), DECIMAL(20, 2)},
           {DECIMAL(5, 2), DECIMAL(20, 4)},
           {BIGINT(), DECIMAL(25, 5)},
           {DECIMAL(20, 2), DECIMAL(22, 4)},
           {DECIMAL(20, 2), DECIMAL(38, 20)}}) {
    const int128_t multiplier = DecimalUtil::kPowersOfTen
        [getDecimalPrecisionScale(*requestedType).second -
         (fileType->isDecimal() ? getDecimalPrecisionScale(*fileType).second
                                : 0)];
    for (bool nullAllowed : {false, true}) {
      assertSameRows(
          filters::HugeintRange(
              -150 * multiplier + 1, 150 * multiplier - 1, nullAllowed),
          fileType,
          requestedType);
      assertSameRows(
          *Filter::greaterThanOrEqualHugeint(-1'000 * multiplier, nullAllowed),
          fileType,
          requestedType);
      assertSameRows(
          *filters::createHugeintValues(
              {-150 * multiplier, multiplier + 1, 1'999 * multiplier},
              nullAllowed),
          fileType,
          requestedType);
    }
  }
}

TEST_F(StoredValueFilterTest, nullFilters) {
  for (const auto& filter : std::vector<std::shared_ptr<Filter>>{
           std::make_shared<filters::IsNull>(),
           std::make_shared<filters::IsNotNull>(),
           std::make_shared<filters::AlwaysTrue>(),
           std::make_shared<filters::AlwaysFalse>()}) {
    assertSameRows(*filter, DECIMAL(7, 2), DECIMAL(12, 4));
    assertSameRows(*filter, DECIMAL(5, 2), DECIMAL(20, 2));
  }
}

TEST_F(StoredValueFilterTest, boolValue) {
  for (bool value : {false, true}) {
    for (bool nullAllowed : {false, true}) {
      assertSameRows(
          filters::BoolValue(value, nullAllowed),
          DECIMAL(7, 2),
          DECIMAL(12, 4));
    }
  }
}

TEST_F(StoredValueFilterTest, multiRange) {
  for (const auto& [fileType, requestedType] :
       std::vector<std::pair<TypePtr, TypePtr>>{
           {DECIMAL(20, 2), DECIMAL(22, 4)}, {DECIMAL(5, 2), DECIMAL(20, 4)}}) {
    for (bool nullAllowed : {false, true}) {
      std::vector<std::unique_ptr<Filter>> children;
      children.push_back(
          std::make_unique<filters::HugeintRange>(50'050, 99'999, false));
      children.push_back(Filter::lessThanOrEqualHugeint(-100'000));
      children.push_back(std::make_unique<filters::HugeintRange>(1, 99, false));
      assertSameRows(
          filters::MultiRange(std::move(children), nullAllowed),
          fileType,
          requestedType);
    }
  }
}

TEST_F(StoredValueFilterTest, multiRangeWithEmptyChild) {
  for (const auto& [fileType, requestedType] :
       std::vector<std::pair<TypePtr, TypePtr>>{
           {DECIMAL(20, 2), DECIMAL(22, 4)}, {DECIMAL(5, 2), DECIMAL(20, 4)}}) {
    std::vector<std::unique_ptr<Filter>> children;
    children.push_back(std::make_unique<filters::HugeintRange>(0, 0, false));
    children.push_back(filters::createHugeintValues({1, 2}, false));
    assertSameRows(
        filters::MultiRange(std::move(children), false),
        fileType,
        requestedType);
  }
}

TEST_F(StoredValueFilterTest, multiRangeWithNullFilterChild) {
  for (const auto& [fileType, requestedType] :
       std::vector<std::pair<TypePtr, TypePtr>>{
           {DECIMAL(20, 2), DECIMAL(22, 4)}, {DECIMAL(5, 2), DECIMAL(20, 4)}}) {
    for (bool isNull : {false, true}) {
      for (bool nullAllowed : {false, true}) {
        // [1, 99] has no stored value, so only the null filter child is left.
        std::vector<std::unique_ptr<Filter>> children;
        if (isNull) {
          children.push_back(std::make_unique<filters::IsNull>());
        } else {
          children.push_back(std::make_unique<filters::IsNotNull>());
        }
        children.push_back(
            std::make_unique<filters::HugeintRange>(1, 99, false));
        assertSameRows(
            filters::MultiRange(std::move(children), nullAllowed),
            fileType,
            requestedType);
      }
    }
  }
}

TEST_F(StoredValueFilterTest, unsupported) {
  const filters::DoubleRange doubleRange(
      0, false, false, 1, false, false, false);
  EXPECT_EQ(
      toStoredValueFilter(doubleRange, *DECIMAL(7, 2), *DECIMAL(12, 4)),
      nullptr);
  filters::BigintValuesUsingBloomFilter bloomFilter(/*capacity=*/1, false);
  bloomFilter.insert(500'000);
  EXPECT_EQ(
      toStoredValueFilter(bloomFilter, *DECIMAL(7, 2), *DECIMAL(12, 4)),
      nullptr);
}

} // namespace
} // namespace facebook::velox::dwio::common
