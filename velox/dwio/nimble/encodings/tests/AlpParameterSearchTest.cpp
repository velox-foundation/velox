/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/dwio/nimble/encodings/AlpParameterSearch.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "velox/dwio/nimble/encodings/AlpParameterCache.h"

namespace facebook::nimble {
namespace {

template <typename T>
class AlpParameterSearchTest : public ::testing::Test {
 protected:
  // Returns 500 values with 'numDecimals' decimals, below 10 / 10^decimals.
  static std::vector<T> decimals(int numDecimals, int offset) {
    std::vector<T> values;
    for (int i = 0; i < 500; ++i) {
      values.push_back(
          static_cast<T>(
              (i * 37 + offset) % 997 / std::pow(10.0, numDecimals)));
    }
    return values;
  }

  static AlpParameterSearch<T> searchOf(const std::vector<T>& values) {
    return AlpParameterSearch<T>{
        values,
        AlpParameterSearch<T>::exceptionBits(
            static_cast<uint32_t>(values.size()), Encoding::Options{})};
  }

  static int scale(AlpParameters parameters) {
    return parameters.exponent - parameters.factor;
  }
};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(AlpParameterSearchTest, FloatTypes);

TYPED_TEST(AlpParameterSearchTest, exceptionBitsAddRawValueAndPosition) {
  constexpr uint64_t kValueBits = sizeof(TypeParam) * 8;
  // Positions of 1,000 rows take 10 bits, a byte-rounded 16 by default.
  EXPECT_EQ(
      AlpParameterSearch<TypeParam>::exceptionBits(1'000, Encoding::Options{}),
      kValueBits + 16);
  EXPECT_EQ(
      AlpParameterSearch<TypeParam>::exceptionBits(
          1'000, Encoding::Options{.fixedBitWidthUseExactBits = true}),
      kValueBits + 10);
}

TYPED_TEST(AlpParameterSearchTest, selectsTheScaleOfTheDecimals) {
  const auto values = TestFixture::decimals(2, 0);
  const auto result = TestFixture::searchOf(values).search();
  EXPECT_EQ(TestFixture::scale(result.selected.parameters), 2);
  EXPECT_THAT(result.candidates, testing::Contains(result.selected.parameters));
  EXPECT_LE(result.candidates.size(), 5);
}

TYPED_TEST(AlpParameterSearchTest, selectAmongKeepsFewestBitsThenSmallerPair) {
  const auto values = TestFixture::decimals(2, 0);
  // (2, 0) and (3, 1) make the same integers. (4, 0) makes larger ones.
  const std::vector<AlpParameters> pairs{
      {.exponent = 4, .factor = 0},
      {.exponent = 3, .factor = 1},
      {.exponent = 2, .factor = 0},
  };
  const auto selected = TestFixture::searchOf(values).selectAmong(pairs);
  EXPECT_EQ(selected.parameters, (AlpParameters{.exponent = 2, .factor = 0}));
}

TYPED_TEST(AlpParameterSearchTest, selectWithoutCacheIsTheSearch) {
  const auto values = TestFixture::decimals(3, 0);
  const auto search = TestFixture::searchOf(values);
  EXPECT_EQ(
      search.select(/*cache=*/nullptr), search.search().selected.parameters);
}

TYPED_TEST(AlpParameterSearchTest, selectRemembersTheSample) {
  const auto values = TestFixture::decimals(3, 0);
  const auto search = TestFixture::searchOf(values);
  AlpParameterCache cache{/*maxCandidateReuses=*/0};

  const auto selected = search.select(&cache);
  const auto exceptionBits = AlpParameterSearch<TypeParam>::exceptionBits(
      values.size(), Encoding::Options{});
  EXPECT_EQ(
      cache.find(std::as_bytes(std::span{values}), exceptionBits), selected);
}

TYPED_TEST(AlpParameterSearchTest, reusedCandidatesFollowTheData) {
  AlpParameterCache cache{/*maxCandidateReuses=*/8};
  // A full search of two-decimal values keeps its candidates in the cache.
  const auto first = TestFixture::decimals(2, 0);
  TestFixture::searchOf(first).select(&cache);

  {
    // Other two-decimal values reuse the candidates and select what a full
    // search would.
    const auto values = TestFixture::decimals(2, 500);
    const auto search = TestFixture::searchOf(values);
    EXPECT_EQ(search.select(&cache), search.search().selected.parameters);
  }
  {
    // Every candidate found for two decimals stores most eight-decimal values
    // as exceptions, so a full search selects the pair instead.
    const auto values = TestFixture::decimals(8, 0);
    const auto search = TestFixture::searchOf(values);
    const auto selected = search.select(&cache);
    EXPECT_EQ(selected, search.search().selected.parameters);
    EXPECT_EQ(TestFixture::scale(selected), 8);
  }
}

} // namespace
} // namespace facebook::nimble
