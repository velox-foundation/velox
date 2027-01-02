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

#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/type/DecimalUtil.h"

namespace facebook::velox::dwio::common {
namespace {

using velox::common::Filter;
namespace filters = velox::common;

class StoredValueFilterTest : public testing::Test {
 protected:
  // Returns the stored values in [-2'000, 2'000], the values next to each
  // power of ten, and the values next to the largest stored value that reads
  // as a value of the requested physical type, and their negations.
  static std::vector<int128_t>
  storedSamples(int128_t multiplier, bool storedIsHugeint, bool readIsHugeint) {
    const int128_t storedMax = storedIsHugeint
        ? std::numeric_limits<int128_t>::max()
        : std::numeric_limits<int64_t>::max();
    const int128_t readMax = readIsHugeint
        ? std::numeric_limits<int128_t>::max()
        : std::numeric_limits<int64_t>::max();
    const int128_t max = std::min(storedMax, readMax / multiplier);
    std::vector<int128_t> samples;
    const auto addNear = [&](int128_t value) {
      for (int128_t delta = -1; delta <= 1; ++delta) {
        if (value + delta >= 0 && value + delta <= max) {
          samples.push_back(value + delta);
          samples.push_back(-(value + delta));
        }
      }
    };
    for (int128_t value = 0; value <= 2'000; ++value) {
      addNear(value);
    }
    for (int32_t i = 0; i <= LongDecimalType::kMaxPrecision; ++i) {
      addNear(DecimalUtil::kPowersOfTen[i]);
    }
    addNear(max - 1);
    if (storedMax == max) {
      // The smallest stored value, which has no negation.
      samples.push_back(-max - 1);
    }
    return samples;
  }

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
    for (const int128_t stored : storedSamples(
             multiplier,
             fileType->isLongDecimal(),
             requestedType->isLongDecimal())) {
      const int128_t requested = stored * multiplier;
      const bool expected = requestedType->isLongDecimal()
          ? filter.testInt128(requested)
          : filter.testInt64(static_cast<int64_t>(requested));
      const bool actual = fileType->isLongDecimal()
          ? storedFilter->testInt128(stored)
          : storedFilter->testInt64(static_cast<int64_t>(stored));
      ASSERT_EQ(actual, expected)
          << "stored value " << DecimalUtil::toString(stored, DECIMAL(38, 0));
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

// Filter constants at the limits of the read and stored physical types. The
// stored values that read as them are at or beyond the int64 limits.
TEST_F(StoredValueFilterTest, extremeConstants) {
  constexpr int64_t kInt64Min = std::numeric_limits<int64_t>::min();
  constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();
  constexpr int128_t kInt128Min = std::numeric_limits<int128_t>::min();
  constexpr int128_t kInt128Max = std::numeric_limits<int128_t>::max();
  for (bool nullAllowed : {false, true}) {
    // Short decimals read as short decimals: the int64 limits read as no
    // stored value, and the largest multiple of 10^k reads as one.
    for (const auto& [fileType, requestedType] :
         std::vector<std::pair<TypePtr, TypePtr>>{
             {BIGINT(), DECIMAL(18, 1)}, {DECIMAL(10, 2), DECIMAL(18, 10)}}) {
      const auto multiplier = static_cast<int64_t>(
          DecimalUtil::kPowersOfTen
              [getDecimalPrecisionScale(*requestedType).second -
               (fileType->isDecimal()
                    ? getDecimalPrecisionScale(*fileType).second
                    : 0)]);
      const int64_t largest = kInt64Max / multiplier * multiplier;
      for (const auto& filter : std::vector<std::shared_ptr<Filter>>{
               Filter::between(kInt64Min, kInt64Max, nullAllowed),
               Filter::between(-largest, largest, nullAllowed),
               Filter::between(-largest + 1, largest - 1, nullAllowed),
               Filter::greaterThanOrEqual(largest, nullAllowed),
               Filter::greaterThan(largest, nullAllowed),
               Filter::lessThanOrEqual(-largest, nullAllowed),
               Filter::lessThan(-largest, nullAllowed),
               Filter::notBetween(-largest, largest, nullAllowed),
               Filter::notBetween(kInt64Min, kInt64Max, nullAllowed),
               Filter::in(
                   {kInt64Min, -largest, 0, largest, kInt64Max}, nullAllowed),
               Filter::in({kInt64Min, kInt64Max}, nullAllowed),
               Filter::notIn(
                   {kInt64Min, -largest, largest, kInt64Max}, nullAllowed),
               Filter::bigintOr(
                   Filter::lessThanOrEqual(-largest),
                   Filter::greaterThanOrEqual(largest),
                   nullAllowed)}) {
        assertSameRows(*filter, fileType, requestedType);
      }
    }
    // int64 stored values read as long decimals: constants at the int128
    // limits and next to the int64 limits times 10^k translate back to int64
    // constants.
    for (const auto& [fileType, requestedType] :
         std::vector<std::pair<TypePtr, TypePtr>>{
             {BIGINT(), DECIMAL(38, 0)},
             {BIGINT(), DECIMAL(25, 5)},
             {DECIMAL(18, 0), DECIMAL(38, 19)}}) {
      const int128_t multiplier = DecimalUtil::kPowersOfTen
          [getDecimalPrecisionScale(*requestedType).second -
           (fileType->isDecimal() ? getDecimalPrecisionScale(*fileType).second
                                  : 0)];
      const int128_t max = int128_t(kInt64Max) * multiplier;
      const int128_t min = int128_t(kInt64Min) * multiplier;
      for (const auto& filter : std::vector<std::shared_ptr<Filter>>{
               std::make_shared<filters::HugeintRange>(
                   kInt128Min, kInt128Max, nullAllowed),
               std::make_shared<filters::HugeintRange>(min, max, nullAllowed),
               std::make_shared<filters::HugeintRange>(
                   min + 1, max - 1, nullAllowed),
               Filter::greaterThanOrEqualHugeint(max, nullAllowed),
               Filter::greaterThanHugeint(max, nullAllowed),
               Filter::lessThanOrEqualHugeint(min, nullAllowed),
               Filter::lessThanHugeint(min, nullAllowed),
               filters::createHugeintValues(
                   {kInt128Min,
                    min - multiplier,
                    min,
                    0,
                    max,
                    max + multiplier,
                    kInt128Max},
                   nullAllowed),
               filters::createHugeintValues(
                   {kInt128Min, min - multiplier, max + 1, kInt128Max},
                   nullAllowed)}) {
        assertSameRows(*filter, fileType, requestedType);
      }
    }
    // int128 stored values next to the int128 limits.
    for (const auto& [fileType, requestedType] :
         std::vector<std::pair<TypePtr, TypePtr>>{
             {DECIMAL(20, 2), DECIMAL(38, 3)},
             {DECIMAL(20, 2), DECIMAL(38, 4)}}) {
      const int128_t multiplier = DecimalUtil::kPowersOfTen
          [getDecimalPrecisionScale(*requestedType).second - 2];
      const int128_t largest = kInt128Max / multiplier * multiplier;
      for (const auto& filter : std::vector<std::shared_ptr<Filter>>{
               std::make_shared<filters::HugeintRange>(
                   kInt128Min, kInt128Max, nullAllowed),
               std::make_shared<filters::HugeintRange>(
                   -largest, largest, nullAllowed),
               std::make_shared<filters::HugeintRange>(
                   -largest + 1, largest - 1, nullAllowed),
               Filter::greaterThanOrEqualHugeint(largest, nullAllowed),
               Filter::lessThanOrEqualHugeint(-largest, nullAllowed),
               filters::createHugeintValues(
                   {kInt128Min, -largest, 0, largest, kInt128Max},
                   nullAllowed)}) {
        assertSameRows(*filter, fileType, requestedType);
      }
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
