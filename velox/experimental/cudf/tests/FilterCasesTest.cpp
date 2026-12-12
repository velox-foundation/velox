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

#include "velox/experimental/cudf/tests/utils/FilterCases.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/tests/utils/FilterGenerator.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

namespace facebook::velox::cudf_velox::test {
namespace {

using dwio::common::FilterGenerator;

using velox::common::FilterKind;

// A type of each TypeKind a filter tests, and the logical types on them.
std::vector<TypePtr> filteredTypes() {
  return {
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      TIMESTAMP(),
      DATE(),
      DECIMAL(10, 2),
      DECIMAL(38, 6),
      INTERVAL_DAY_TIME(),
      ARRAY(BIGINT()),
      MAP(VARCHAR(), BIGINT()),
      ROW({"a"}, {BIGINT()}),
  };
}

class FilterCasesTest : public testing::Test,
                        public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Columns of 'type' whose values make filters differ: random values with
  // nulls, nulls only, and one value.
  std::vector<VectorPtr> columns(const TypePtr& type) {
    VectorFuzzer::Options options;
    options.vectorSize = 100;
    options.nullRatio = 0.1;
    VectorFuzzer fuzzer(options, pool());
    return {
        fuzzer.fuzzFlat(type),
        BaseVector::createNullConstant(type, 100, pool()),
        fuzzer.fuzzConstant(type),
    };
  }
};

// Every FilterKind has cases, so a test that walks the cases reaches every
// kind, also one added later.
TEST_F(FilterCasesTest, everyKindHasCases) {
  std::set<FilterKind> kinds;
  for (const auto& type : filteredTypes()) {
    for (const auto& filterCase : FilterCases::forType(type)) {
      kinds.insert(filterCase.kind);
    }
  }
  for (int i = 0; i <= static_cast<int>(FilterCases::kLastKind); ++i) {
    EXPECT_TRUE(kinds.contains(static_cast<FilterKind>(i)))
        << static_cast<FilterKind>(i);
  }
  // A kind after kLastKind would be left out of the cases.
  VELOX_ASSERT_THROW(
      velox::common::FilterKindName::toName(
          static_cast<FilterKind>(
              static_cast<int>(FilterCases::kLastKind) + 1)),
      "Invalid enum value");
}

// makeFilter() makes a filter of every case from any column, so it is onto the
// cases: each has a filter that FilterCases::of() maps back to it.
TEST_F(FilterCasesTest, makesEveryCase) {
  size_t numCases = 0;
  for (const auto& type : filteredTypes()) {
    SCOPED_TRACE(type->toString());
    const auto cases = FilterCases::forType(type);
    for (const auto& column : columns(type)) {
      for (const auto& filterCase : cases) {
        for (auto [startPct, selectPct] :
             {std::pair<float, float>{0, 100}, {40, 20}, {99, 1}}) {
          const auto filter =
              FilterCases::makeFilter(filterCase, *column, startPct, selectPct);
          EXPECT_EQ(FilterCases::of(*filter, type), filterCase)
              << filterCase.toString() << " made "
              << FilterCases::of(*filter, type).toString() << ": "
              << filter->toString();
        }
      }
    }
    numCases += cases.size();
  }
  EXPECT_GT(numCases, 300);
}

// The cases cover every filter that FilterGenerator makes from its random
// specs, which the Velox reader tests use.
TEST_F(FilterCasesTest, casesCoverRandomSpecs) {
  for (const auto& type : filteredTypes()) {
    SCOPED_TRACE(type->toString());
    const auto cases = FilterCases::forType(type);
    auto rowType = ROW({"c0"}, {type});
    FilterGenerator generator(rowType, 1);
    for (const auto& column : columns(type)) {
      for (int i = 0; i < 100; ++i) {
        auto specs = generator.makeRandomSpecs({"c0"}, 0);
        std::vector<uint64_t> hitRows;
        const auto filters = generator.makeSubfieldFilters(
            specs, {makeRowVector({"c0"}, {column})}, nullptr, hitRows);
        for (const auto& [_, filter] : filters) {
          const auto filterCase = FilterCases::of(*filter, type);
          EXPECT_NE(std::ranges::find(cases, filterCase), cases.end())
              << filterCase.toString() << ": " << filter->toString();
        }
      }
    }
  }
}

TEST_F(FilterCasesTest, toString) {
  EXPECT_EQ(
      FilterCases::of(velox::common::BigintRange(1, 1, true), INTEGER())
          .toString(),
      "BigintRange INTEGER null allowed lower inclusive upper inclusive single value");
  EXPECT_EQ(
      FilterCases::of(
          velox::common::DoubleRange(0, false, true, 0, true, true, false),
          DOUBLE())
          .toString(),
      "DoubleRange DOUBLE lower exclusive upper unbounded");
  EXPECT_EQ(
      FilterCases::of(velox::common::BoolValue(false, false), BOOLEAN())
          .toString(),
      "BoolValue BOOLEAN passes false");
  std::vector<std::unique_ptr<velox::common::Filter>> ranges;
  ranges.push_back(velox::common::Filter::lessThan(Timestamp(1, 0)));
  ranges.push_back(velox::common::Filter::greaterThan(Timestamp(1, 0)));
  EXPECT_EQ(
      FilterCases::of(
          velox::common::MultiRange(std::move(ranges), false), TIMESTAMP())
          .toString(),
      "MultiRange TIMESTAMP lower unbounded upper unbounded child TimestampRange all but one value");
}

} // namespace
} // namespace facebook::velox::cudf_velox::test
