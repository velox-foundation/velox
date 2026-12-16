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

#include <fmt/ranges.h>
#include <gtest/gtest.h>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/exec/PrefixSort.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

namespace facebook::velox::exec::prefixsort::test {
namespace {

class PrefixSortTest : public exec::test::OperatorTestBase {
 protected:
  std::vector<char*, memory::StlAllocator<char*>>
  storeRows(int numRows, const RowVectorPtr& sortedRows, RowContainer* data);

  static constexpr CompareFlags kAsc{
      true,
      true,
      false,
      CompareFlags::NullHandlingMode::kNullAsValue};

  static constexpr CompareFlags kDesc{
      true,
      false,
      false,
      CompareFlags::NullHandlingMode::kNullAsValue};

  void testPrefixSort(
      const std::vector<CompareFlags>& compareFlags,
      const RowVectorPtr& data,
      const common::PrefixSortConfig& config = {1024, 0, 12}) {
    const auto numRows = data->size();
    const auto expectedResult =
        generateExpectedResult(compareFlags, numRows, data);

    const auto rowType = asRowType(data->type());

    // Store data in a RowContainer.
    const std::vector<TypePtr> keyTypes{
        rowType->children().begin(),
        rowType->children().begin() + compareFlags.size()};
    const std::vector<TypePtr> payloadTypes{
        rowType->children().begin() + compareFlags.size(),
        rowType->children().end()};

    RowContainer rowContainer(keyTypes, payloadTypes, pool_.get());
    auto rows = storeRows(numRows, data, &rowContainer);
    const std::shared_ptr<memory::MemoryPool> sortPool =
        rootPool_->addLeafChild("prefixsort");
    const auto maxBytes = PrefixSort::maxRequiredBytes(
        &rowContainer, compareFlags, config, sortPool.get());
    const auto beforeBytes = sortPool->peakBytes();
    ASSERT_EQ(sortPool->peakBytes(), 0);
    // Use PrefixSort to sort rows.
    PrefixSort::sort(&rowContainer, compareFlags, config, sortPool.get(), rows);
    ASSERT_GE(maxBytes, sortPool->peakBytes() - beforeBytes);

    // Extract data from the RowContainer in order.
    const RowVectorPtr actual =
        BaseVector::create<RowVector>(rowType, numRows, pool_.get());
    for (int column = 0; column < compareFlags.size(); ++column) {
      rowContainer.extractColumn(
          rows.data(), numRows, column, actual->childAt(column));
    }

    velox::test::assertEqualVectors(actual, expectedResult);
  }

 private:
  // Use std::sort to generate expected result.
  const RowVectorPtr generateExpectedResult(
      const std::vector<CompareFlags>& compareFlags,
      int numRows,
      const RowVectorPtr& sortedRows);
};

std::vector<char*, memory::StlAllocator<char*>> PrefixSortTest::storeRows(
    int numRows,
    const RowVectorPtr& sortedRows,
    RowContainer* data) {
  std::vector<char*, memory::StlAllocator<char*>> rows(*pool());
  SelectivityVector allRows(numRows);
  rows.resize(numRows);
  for (int row = 0; row < numRows; ++row) {
    rows[row] = data->newRow();
  }
  for (int column = 0; column < sortedRows->childrenSize(); ++column) {
    DecodedVector decoded(*sortedRows->childAt(column), allRows);
    for (int i = 0; i < numRows; ++i) {
      char* row = rows[i];
      data->store(decoded, i, row, column);
    }
  }
  return rows;
}

const RowVectorPtr PrefixSortTest::generateExpectedResult(
    const std::vector<CompareFlags>& compareFlags,
    int numRows,
    const RowVectorPtr& sortedRows) {
  const auto rowType = asRowType(sortedRows->type());
  const int numKeys = compareFlags.size();
  RowContainer rowContainer(rowType->children(), pool_.get());
  auto rows = storeRows(numRows, sortedRows, &rowContainer);

  std::sort(
      rows.begin(), rows.end(), [&](const char* leftRow, const char* rightRow) {
        for (auto i = 0; i < numKeys; ++i) {
          if (auto result =
                  rowContainer.compare(leftRow, rightRow, i, compareFlags[i])) {
            return result < 0;
          }
        }
        return false;
      });

  const RowVectorPtr result =
      BaseVector::create<RowVector>(rowType, numRows, pool_.get());
  for (int column = 0; column < compareFlags.size(); ++column) {
    rowContainer.extractColumn(
        rows.data(), numRows, column, result->childAt(column));
  }
  return result;
}

TEST_F(PrefixSortTest, shortStringsWithTrailingZeros) {
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    auto data = makeRowVector({
        makeNullableFlatVector<std::string_view>(
            {std::string_view("a\0", 2),
             "a",
             "",
             std::string_view("\0", 1),
             std::nullopt},
            type),
        makeFlatVector<int32_t>({1, 9, 8, 2, 0}),
    });
    testPrefixSort({kAsc, kAsc}, data);
    testPrefixSort({kDesc, kDesc}, data);
  }
}

TEST_F(PrefixSortTest, oneByteKeys) {
  const auto layout = PrefixSortLayout::generate(
      {BOOLEAN(), TINYINT()},
      {false, true},
      {kAsc, kDesc},
      3,
      0,
      {std::nullopt, std::nullopt});
  EXPECT_EQ(layout.numNormalizedKeys, 2);
  EXPECT_EQ(layout.encodeSizes, (std::vector<uint32_t>{1, 2}));
  auto data = makeRowVector({
      makeNullableFlatVector<bool>(
          {true, false, true, true, false, std::nullopt}),
      makeNullableFlatVector<int8_t>({-128, 127, -1, std::nullopt, 0, 1}),
  });
  testPrefixSort({kDesc, kAsc}, data);
  testPrefixSort({kAsc, kDesc}, data);
}

TEST_F(PrefixSortTest, complexKeyFallback) {
  auto ids = makeFlatVector<int32_t>({7, 7, 8, 6});
  auto arrays = makeArrayVector<int32_t>({{1, 3}, {1, 2}, {}, {1, 2}});
  auto maps =
      makeMapVector<int32_t, int32_t>({{{1, 3}}, {{1, 2}}, {}, {{1, 2}}});
  auto structs = makeRowVector({arrays, ids});
  for (const VectorPtr& key : std::vector<VectorPtr>{arrays, maps, structs}) {
    SCOPED_TRACE(key->type()->toString());
    testPrefixSort({kAsc, kDesc}, makeRowVector({key, ids}));
    testPrefixSort({kAsc, kDesc}, makeRowVector({ids, key}));
  }
}

TEST_F(PrefixSortTest, customComparison) {
  auto data = makeRowVector({
      makeFlatVector<int64_t>({1, 2, 3}, TIMESTAMP_WITH_TIME_ZONE()),
      makeFlatVector<int32_t>({9, 2, 1}),
  });
  testPrefixSort({kAsc, kAsc}, data);
}

TEST_F(PrefixSortTest, validateSortFlagsBeforeDispatch) {
  auto data = makeRowVector({makeFlatVector<int32_t>({3, 2, 1})});
  RowContainer container({INTEGER()}, pool());
  auto rows = storeRows(data->size(), data, &container);
  for (const auto& config : std::vector<common::PrefixSortConfig>{
           {16, 0, 8}, {16, 10, 8}, {0, 0, 8}}) {
    for (const auto& flags :
         std::vector<std::vector<CompareFlags>>{{}, {kAsc, kDesc}}) {
      EXPECT_THROW(
          PrefixSort::sortRange(&container, flags, config, pool(), rows),
          VeloxException);
      EXPECT_THROW(
          PrefixSort::maxRequiredBytes(&container, flags, config, pool()),
          VeloxException);
    }
  }
}

TEST_F(PrefixSortTest, cancelledSubrange) {
  const auto data = makeRowVector({makeFlatVector<int32_t>({3, 2, 1})});
  RowContainer container({INTEGER()}, pool());
  auto rows = storeRows(data->size(), data, &container);
  const auto original = rows;
  folly::CancellationSource source;
  source.requestCancellation();
  VELOX_ASSERT_THROW(
      PrefixSort::sortRange(
          &container,
          {kAsc},
          {},
          pool(),
          std::span(rows).first(2),
          source.getToken()),
      "Task cancelled");
  EXPECT_EQ(rows, original);
}

#ifndef NDEBUG
TEST_F(PrefixSortTest, cancelDuringRadixSort) {
  // These keys never require a comparison. The first interval covers the
  // histogram, the second covers either partitioning or a common-word scan.
  constexpr int32_t kRows = (1 << 16) + 1;
  common::PrefixSortConfig config;
  config.enabledRadixSort = true;
  for (bool commonWord : {false, true}) {
    SCOPED_TRACE(commonWord);
    VectorPtr key;
    if (commonWord) {
      key = makeFlatVector<int64_t>(kRows, [](auto) { return 42; });
    } else {
      key = makeFlatVector<int8_t>(kRows, [](auto i) { return i % 127; });
    }
    RowContainer container({key->type()}, pool());
    auto rows = storeRows(kRows, makeRowVector({key}), &container);
    const auto original = rows;
    for (int cancelAt : {1, 2}) {
      SCOPED_TRACE(cancelAt);
      folly::CancellationSource source;
      ConcurrentRuntimeStatWriter writer;
      RuntimeStatWriterScopeGuard guard(&writer);
      int checks = 0;
      SCOPED_TESTVALUE_SET(
          "facebook::velox::exec::PrefixSort::checkCancellation",
          std::function<void(void*)>([&](void*) {
            if (++checks == cancelAt) {
              source.requestCancellation();
            }
          }));
      VELOX_ASSERT_THROW(
          PrefixSort::sortRange(
              &container, {kAsc}, config, pool(), rows, source.getToken()),
          "Task cancelled");
      EXPECT_EQ(
          writer.runtimeStats().at("numFixedWidthRadixSortRows").sum, kRows);
      EXPECT_EQ(checks, cancelAt);
      EXPECT_EQ(rows, original);
    }
  }
}
#endif

TEST_F(PrefixSortTest, largeRangeWorkspace) {
  RowContainer container({TINYINT()}, pool());
  constexpr size_t kRows = size_t{1} << 31;
  // No rows or sort buffers are allocated for this estimate.
  EXPECT_GE(
      PrefixSort::maxRequiredBytes(&container, {kAsc}, {}, pool(), kRows),
      kRows * (sizeof(uint64_t) + sizeof(char*)));
}

TEST_F(PrefixSortTest, subrange) {
  auto data = makeRowVector(
      {makeFlatVector<int8_t>(130, [](auto i) { return 64 - i; })});
  RowContainer container({TINYINT()}, pool());
  auto rows = storeRows(data->size(), data, &container);
  const auto original = rows;
  const std::vector<CompareFlags> flags{kAsc};
  common::PrefixSortConfig config{16, 3, 8};
  config.enabledRadixSort = true;
  ConcurrentRuntimeStatWriter writer;
  RuntimeStatWriterScopeGuard guard(&writer);
  for (size_t count : {0, 1, 2, 4, 63, 64, 127, 128}) {
    SCOPED_TRACE(count);
    writer.clear();
    rows = original;
    auto expected = original;
    std::reverse(expected.begin() + 1, expected.begin() + 1 + count);
    auto sortPool = rootPool_->addLeafChild("subrange");
    const auto estimate = PrefixSort::maxRequiredBytes(
        &container, flags, config, sortPool.get(), count);
    PrefixSort::sortRange(
        &container,
        flags,
        config,
        sortPool.get(),
        std::span(rows).subspan(1, count));
    EXPECT_EQ(rows, expected);
    const auto stats = writer.runtimeStats();
    if (count >= PrefixSortRunner::minRadixRows(16)) {
      ASSERT_TRUE(stats.contains("numFixedWidthRadixSortRows"));
      EXPECT_EQ(stats.at("numFixedWidthRadixSortRows").sum, count);
    } else {
      EXPECT_FALSE(stats.contains("numFixedWidthRadixSortRows"));
    }
    EXPECT_EQ(estimate == 0, count < config.minNumRows);
    EXPECT_GE(estimate, sortPool->peakBytes());
  }
}

TEST_F(PrefixSortTest, singleKey) {
  // Vectors without nulls.
  const std::vector<VectorPtr> testData = {
      makeFlatVector<int64_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int32_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int16_t>({5, 4, 3, 2, 1}),
      makeFlatVector<int128_t>(
          {5,
           HugeInt::parse("1234567"),
           HugeInt::parse("12345678901234567890"),
           HugeInt::parse("12345679"),
           HugeInt::parse("-12345678901234567890")}),
      makeFlatVector<float>({5.5, 4.4, 3.3, 2.2, 1.1}),
      makeFlatVector<double>({5.5, 4.4, 3.3, 2.2, 1.1}),
      makeFlatVector<Timestamp>(
          {Timestamp(5, 5),
           Timestamp(4, 4),
           Timestamp(3, 3),
           Timestamp(2, 2),
           Timestamp(1, 1)}),
      makeFlatVector<std::string_view>({"eee", "ddd", "ccc", "bbb", "aaa"}),
      makeFlatVector<std::string_view>({"e", "dddddd", "bbb", "ddd", "aaa"}),
      makeFlatVector<std::string_view>(
          {"ddd_not_inline",
           "aaa_is_not_inline",
           "aaa_is_not_inline_a",
           "ddd_is_not_inline",
           "aaa_is_not_inline_b"}),
      makeNullableFlatVector<std::string_view>(
          {"\u7231",
           "\u671B\u5E0C\u2014\u5FF5\u4FE1",
           "\u671B\u5E0C",
           "\u7231\u2014",
           "\u4FE1 \u7231"},
          VARBINARY())};
  for (int i = 0; i < testData.size(); ++i) {
    const auto data = makeRowVector({testData[i]});

    testPrefixSort({kAsc}, data);
    testPrefixSort({kDesc}, data);
  }
}

TEST_F(PrefixSortTest, singleKeyWithNulls) {
  // Vectors with nulls.
  const std::vector<VectorPtr> testData = {
      makeNullableFlatVector<int64_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int32_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int16_t>({5, 4, std::nullopt, 2, 1}),
      makeNullableFlatVector<int128_t>(
          {5,
           HugeInt::parse("1234567"),
           std::nullopt,
           HugeInt::parse("12345679"),
           HugeInt::parse("-12345678901234567890")}),
      makeNullableFlatVector<float>({5.5, 4.4, std::nullopt, 2.2, 1.1}),
      makeNullableFlatVector<double>({5.5, 4.4, std::nullopt, 2.2, 1.1}),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(5, 5),
           Timestamp(4, 4),
           std::nullopt,
           Timestamp(2, 2),
           Timestamp(1, 1)}),
      makeNullableFlatVector<std::string_view>(
          {"eee", "ddd", std::nullopt, "bbb", "aaa"}),
      makeNullableFlatVector<std::string_view>(
          {"ee", "aaa", std::nullopt, "d", "aaaaaaaaaaaaaa"}),
      makeNullableFlatVector<std::string_view>(
          {"aaa_is_not_inline",
           "aaa_is_not_inline_2",
           std::nullopt,
           "aaa_is_not_inline_1",
           "aaaaaaaaaaaaaa"}),
      makeNullableFlatVector<std::string_view>(
          {"\u7231",
           "\u671B\u5E0C\u2014\u5FF5\u4FE1",
           std::nullopt,
           "\u7231\u2014",
           "\u4FE1 \u7231"},
          VARBINARY())};

  for (int i = 0; i < testData.size(); ++i) {
    const auto data = makeRowVector({testData[i]});

    testPrefixSort({kAsc}, data);
    testPrefixSort({kDesc}, data);
  }
}

TEST_F(PrefixSortTest, multipleKeys) {
  // Test all keys normalized : bigint, integer
  {
    const auto data = makeRowVector({
        makeNullableFlatVector<int64_t>({5, 2, std::nullopt, 2, 1}),
        makeNullableFlatVector<int32_t>({5, 4, std::nullopt, 2, 1}),
    });

    testPrefixSort({kAsc, kAsc}, data);
    testPrefixSort({kDesc, kDesc}, data);
  }

  // Test keys with semi-normalized : bigint, varchar
  {
    const auto data = makeRowVector({
        makeNullableFlatVector<int64_t>({5, 2, std::nullopt, 2, 1}),
        makeNullableFlatVector<std::string_view>(
            {"eee", "aaa", std::nullopt, "bbb", "aaaa"}),
    });

    testPrefixSort({kAsc, kAsc}, data);
    testPrefixSort({kDesc, kDesc}, data);
  }
}

TEST_F(PrefixSortTest, fuzz) {
  std::vector<TypePtr> keyTypes = {
      INTEGER(),
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      BIGINT(),
      DECIMAL(12, 2),
      DECIMAL(25, 6),
      REAL(),
      DOUBLE(),
      TIMESTAMP(),
      VARCHAR(),
      VARBINARY()};

  auto runFuzzTest = [&](double nullRatio) {
    for (const auto& type : keyTypes) {
      SCOPED_TRACE(fmt::format("{}", type->toString()));
      VectorFuzzer fuzzer(
          {.vectorSize = 10'240, .nullRatio = nullRatio}, pool());
      RowVectorPtr data = fuzzer.fuzzRow(ROW({type}));

      testPrefixSort({kAsc}, data);
      testPrefixSort({kDesc}, data);
    }
  };

  runFuzzTest(0.1);
  runFuzzTest(0.0);
}

TEST_F(PrefixSortTest, fuzzMulti) {
  std::vector<TypePtr> keyTypes = {
      INTEGER(),
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      BIGINT(),
      DECIMAL(12, 2),
      DECIMAL(25, 6),
      REAL(),
      DOUBLE(),
      TIMESTAMP(),
      VARCHAR(),
      VARBINARY()};
  auto runFuzzTest = [&](double nullRatio) {
    VectorFuzzer fuzzer({.vectorSize = 10'240, .nullRatio = nullRatio}, pool());

    for (auto i = 0; i < 20; ++i) {
      auto type1 = fuzzer.randType(keyTypes, 0);
      auto type2 = fuzzer.randType(keyTypes, 0);

      SCOPED_TRACE(fmt::format("{}, {}", type1->toString(), type2->toString()));
      auto data = fuzzer.fuzzRow(ROW({type1, type2, VARCHAR()}));

      testPrefixSort({kAsc, kAsc}, data);
      testPrefixSort({kDesc, kDesc}, data);
    }
  };

  runFuzzTest(0.1);
  runFuzzTest(0.0);
}

TEST_F(PrefixSortTest, checkMaxNormalizedKeySizeForMultipleKeys) {
  // Test the normalizedKeySize doesn't exceed the MaxNormalizedKeySize.
  // The normalizedKeySize for BIGINT should be 8 + 1.
  std::vector<TypePtr> keyTypes = {BIGINT(), BIGINT()};
  std::vector<CompareFlags> compareFlags = {kAsc, kDesc};
  std::vector<std::optional<uint32_t>> maxStringLengths = {
      std::nullopt, std::nullopt};
  std::vector<bool> columnHasNulls = {true, true};
  auto sortLayout = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 8, 9, maxStringLengths);
  ASSERT_FALSE(sortLayout.hasNormalizedKeys);

  auto sortLayoutOneKey = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 9, 9, maxStringLengths);
  ASSERT_TRUE(sortLayoutOneKey.hasNormalizedKeys);
  ASSERT_TRUE(sortLayoutOneKey.hasNonNormalizedKey);
  ASSERT_EQ(sortLayoutOneKey.prefixOffsets.size(), 1);
  ASSERT_EQ(sortLayoutOneKey.prefixOffsets[0], 0);

  auto sortLayoutOneKey1 = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 17, 12, maxStringLengths);
  ASSERT_TRUE(sortLayoutOneKey1.hasNormalizedKeys);
  ASSERT_TRUE(sortLayoutOneKey1.hasNonNormalizedKey);
  ASSERT_EQ(sortLayoutOneKey1.prefixOffsets.size(), 1);
  ASSERT_EQ(sortLayoutOneKey1.prefixOffsets[0], 0);

  auto sortLayoutTwoKeys = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 18, 12, maxStringLengths);
  ASSERT_TRUE(sortLayoutTwoKeys.hasNormalizedKeys);
  ASSERT_FALSE(sortLayoutTwoKeys.hasNonNormalizedKey);
  ASSERT_FALSE(
      sortLayoutTwoKeys.nonPrefixSortStartIndex <
      sortLayoutTwoKeys.numNormalizedKeys);
  ASSERT_EQ(sortLayoutTwoKeys.prefixOffsets.size(), 2);
  ASSERT_EQ(sortLayoutTwoKeys.prefixOffsets[0], 0);
  ASSERT_EQ(sortLayoutTwoKeys.prefixOffsets[1], 9);
  ASSERT_TRUE(sortLayoutTwoKeys.normalizedKeyHasNullByte[0]);
  ASSERT_TRUE(sortLayoutTwoKeys.normalizedKeyHasNullByte[1]);

  columnHasNulls = {false, false};
  auto sortLayoutTwoKeysNoNulls = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 18, 12, maxStringLengths);
  ASSERT_TRUE(sortLayoutTwoKeysNoNulls.hasNormalizedKeys);
  ASSERT_FALSE(sortLayoutTwoKeysNoNulls.hasNonNormalizedKey);
  ASSERT_EQ(sortLayoutTwoKeysNoNulls.prefixOffsets.size(), 2);
  ASSERT_EQ(sortLayoutTwoKeysNoNulls.prefixOffsets[0], 0);
  ASSERT_EQ(sortLayoutTwoKeysNoNulls.prefixOffsets[1], 8);
  ASSERT_FALSE(sortLayoutTwoKeysNoNulls.normalizedKeyHasNullByte[0]);
  ASSERT_FALSE(sortLayoutTwoKeysNoNulls.normalizedKeyHasNullByte[1]);
}

TEST_F(PrefixSortTest, normalizedKeyAlignmentLimit) {
  // Exercise alignment at the size limit without allocating the buffer.
  constexpr uint32_t kMaxAligned = INT32_MAX - 7;
  for (uint32_t width :
       {kMaxAligned - 2, kMaxAligned - 1, kMaxAligned, UINT32_MAX - 1}) {
    SCOPED_TRACE(width);
    const auto layout = PrefixSortLayout::generate(
        {TINYINT(), VARCHAR()},
        {false, false},
        {kAsc, kAsc},
        UINT32_MAX,
        width,
        {std::nullopt, std::nullopt});
    const bool fits = width < kMaxAligned;
    EXPECT_EQ(layout.numNormalizedKeys, fits ? 2 : 1);
    EXPECT_EQ(layout.normalizedBufferSize, fits ? kMaxAligned : 8);
    EXPECT_EQ(layout.nonPrefixSortStartIndex, 1);
  }
}

TEST_F(PrefixSortTest, optimizeSortKeysOrder) {
  struct {
    RowTypePtr inputType;
    std::vector<column_index_t> keyChannels;
    std::vector<column_index_t> expectedSortedKeyChannels;

    std::string debugString() const {
      return fmt::format(
          "inputType {}, keyChannels {}, expectedSortedKeyChannels {}",
          inputType->toString(),
          fmt::join(keyChannels, ":"),
          fmt::join(expectedSortedKeyChannels, ":"));
    }
  } testSettings[] = {
      {ROW({BIGINT(), BIGINT()}), {0, 1}, {0, 1}},
      {ROW({BIGINT(), BIGINT()}), {1, 0}, {1, 0}},
      {ROW({BIGINT(), BIGINT(), BIGINT()}), {1, 0}, {1, 0}},
      {ROW({BIGINT(), BIGINT(), BIGINT()}), {1, 0}, {1, 0}},
      {ROW({BIGINT(), SMALLINT(), BIGINT()}), {0, 1}, {1, 0}},
      {ROW({BIGINT(), SMALLINT(), VARCHAR()}), {0, 1, 2}, {1, 0, 2}},
      {ROW({TINYINT(), BIGINT(), VARCHAR(), TINYINT(), INTEGER(), VARCHAR()}),
       {2, 1, 0, 4, 5, 3},
       {0, 3, 4, 1, 2, 5}},
      {ROW({INTEGER(), BIGINT(), VARCHAR(), TINYINT(), INTEGER(), VARCHAR()}),
       {5, 4, 3, 2, 1, 0},
       {3, 4, 0, 1, 5, 2}}};

  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());

    std::vector<IdentityProjection> projections;
    for (auto i = 0; i < testData.keyChannels.size(); ++i) {
      projections.emplace_back(testData.keyChannels[i], i);
    }
    PrefixSortLayout::optimizeSortKeysOrder(testData.inputType, projections);
    std::unordered_set<column_index_t> outputChannelSet;
    for (auto i = 0; i < projections.size(); ++i) {
      ASSERT_EQ(
          projections[i].inputChannel, testData.expectedSortedKeyChannels[i]);
      ASSERT_EQ(
          testData.keyChannels[projections[i].outputChannel],
          projections[i].inputChannel);
    }
  }
}

TEST_F(PrefixSortTest, makeSortLayoutForString) {
  std::vector<TypePtr> keyTypes = {VARCHAR(), BIGINT()};
  std::vector<CompareFlags> compareFlags = {kAsc, kDesc};
  std::vector<std::optional<uint32_t>> maxStringLengths = {9, std::nullopt};
  std::vector<bool> columnHasNulls = {true, true};

  auto sortLayoutOneKey = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 24, 8, maxStringLengths);
  ASSERT_TRUE(sortLayoutOneKey.hasNormalizedKeys);
  ASSERT_TRUE(sortLayoutOneKey.hasNonNormalizedKey);
  ASSERT_TRUE(
      sortLayoutOneKey.nonPrefixSortStartIndex <
      sortLayoutOneKey.numNormalizedKeys);
  ASSERT_EQ(sortLayoutOneKey.encodeSizes.size(), 1);
  ASSERT_EQ(sortLayoutOneKey.encodeSizes[0], 9);

  auto sortLayoutTwoCompleteKeys = PrefixSortLayout::generate(
      keyTypes, columnHasNulls, compareFlags, 26, 9, maxStringLengths);
  ASSERT_TRUE(sortLayoutTwoCompleteKeys.hasNormalizedKeys);
  ASSERT_FALSE(sortLayoutTwoCompleteKeys.hasNonNormalizedKey);
  ASSERT_TRUE(
      sortLayoutTwoCompleteKeys.nonPrefixSortStartIndex ==
      sortLayoutTwoCompleteKeys.numNormalizedKeys);
  ASSERT_EQ(sortLayoutTwoCompleteKeys.encodeSizes.size(), 2);
  ASSERT_EQ(sortLayoutTwoCompleteKeys.encodeSizes[0], 11);
  ASSERT_EQ(sortLayoutTwoCompleteKeys.encodeSizes[1], 9);

  // The last key type is VARBINARY, indicating that only partial data is
  // encoded in the prefix.
  std::vector<TypePtr> keyTypes1 = {BIGINT(), VARBINARY()};
  maxStringLengths = {std::nullopt, 9};
  auto sortLayoutTwoKeys = PrefixSortLayout::generate(
      keyTypes1, columnHasNulls, compareFlags, 26, 8, maxStringLengths);
  ASSERT_TRUE(sortLayoutTwoKeys.hasNormalizedKeys);
  ASSERT_FALSE(sortLayoutTwoKeys.hasNonNormalizedKey);
  ASSERT_TRUE(
      sortLayoutTwoKeys.nonPrefixSortStartIndex <
      sortLayoutTwoKeys.numNormalizedKeys);
  ASSERT_EQ(sortLayoutTwoKeys.encodeSizes.size(), 2);
  ASSERT_EQ(sortLayoutTwoKeys.encodeSizes[0], 9);
  ASSERT_EQ(sortLayoutTwoKeys.encodeSizes[1], 9);
}

TEST_F(PrefixSortTest, fixedStringLayoutEstimate) {
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    for (uint32_t width : {8, 16}) {
      const auto layout = PrefixSortLayout::generate(
          {type}, {false}, {kAsc}, 128, 16, {width}, true, {true});
      EXPECT_EQ(layout.entrySize, width + sizeof(char*));
      EXPECT_EQ(layout.radixKeyBytes, width);
      const auto variable = PrefixSortLayout::generate(
          {type}, {false}, {kAsc}, 128, 16, {width}, true);
      EXPECT_EQ(variable.entrySize, width + 8 + sizeof(char*));
    }
  }
  const auto partial = PrefixSortLayout::generate(
      {VARCHAR()}, {false}, {kAsc}, 128, 16, {17}, true, {true});
  EXPECT_EQ(partial.nonPrefixSortStartIndex, 0);
  EXPECT_EQ(partial.radixKeyBytes, 0);
}

TEST_F(PrefixSortTest, uniformStringWidth) {
  constexpr int32_t kRows = 1024;
  const auto integers = makeFlatIdentityVector<int64_t>(kRows);
  common::PrefixSortConfig config{16, 0, 16};
  config.enabledRadixSort = true;
  auto workspace = [&](const VectorPtr& key) {
    const auto data = makeRowVector({key});
    RowContainer container({key->type()}, pool());
    storeRows(kRows, data, &container);
    return PrefixSort::maxRequiredBytes(&container, {kAsc}, config, pool());
  };
  const auto bigintWorkspace = workspace(integers);
  ConcurrentRuntimeStatWriter writer;
  RuntimeStatWriterScopeGuard guard(&writer);
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    const auto eightBytes = makeFlatVector<StringView>(
        kRows,
        [](auto i) { return i % 2 ? "abcdefg0"_sv : "abcdefg1"_sv; },
        nullptr,
        type);
    EXPECT_EQ(workspace(eightBytes), bigintWorkspace);
    const auto sixteenBytes = makeFlatVector<StringView>(
        kRows,
        [](auto i) {
          return i % 2 ? "abcdefghijklmno0"_sv : "abcdefghijklmno1"_sv;
        },
        nullptr,
        type);
    const auto nullable = makeFlatVector<StringView>(
        kRows,
        [](auto i) {
          return i % 2 ? "abcdefghijklmn0"_sv : "abcdefghijklmn1"_sv;
        },
        nullEvery(7),
        type);
    for (const auto& key : {sixteenBytes, nullable}) {
      for (const auto& flags : {kAsc, kDesc}) {
        writer.clear();
        testPrefixSort({flags}, makeRowVector({key}), config);
        const auto stats = writer.runtimeStats();
        ASSERT_TRUE(stats.contains("numFixedWidthRadixSortRows"));
        EXPECT_EQ(stats.at("numFixedWidthRadixSortRows").sum, kRows);
      }
    }
  }
}

TEST_F(PrefixSortTest, variableStringAtWordBoundary) {
  // The secondary key orders the two groups oppositely to the trailing zero.
  constexpr int32_t kRows = 1024;
  const auto ids = makeFlatVector<int32_t>(
      kRows, [](auto i) { return i % 2 ? i + kRows : i; });
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    for (auto value : {"abcdefg\0"_sv, "abcdefghijklmno\0"_sv}) {
      const auto keys = makeFlatVector<StringView>(
          kRows,
          [&](auto i) {
            return StringView(value.data(), value.size() - i % 2);
          },
          nullptr,
          type);
      const auto data = makeRowVector({keys, ids});
      for (bool radix : {false, true}) {
        common::PrefixSortConfig config;
        config.enabledRadixSort = radix;
        ConcurrentRuntimeStatWriter writer;
        RuntimeStatWriterScopeGuard guard(&writer);
        testPrefixSort({kAsc, kAsc}, data, config);
        const auto stats = writer.runtimeStats();
        EXPECT_EQ(stats.at("numPrefixSortKeys").sum, 2);
        // Both keys are complete. Only the 13-byte combination fits radix.
        EXPECT_EQ(
            stats.contains("numFixedWidthRadixSortRows"),
            radix && value.size() == 8);
        testPrefixSort({kDesc, kDesc}, data, config);
      }
    }
  }
}

TEST_F(PrefixSortTest, stringWidthAfterErase) {
  constexpr int32_t kRows = 128;
  auto ids = makeFlatIdentityVector<int64_t>(kRows + 1);
  ConcurrentRuntimeStatWriter writer;
  RuntimeStatWriterScopeGuard guard(&writer);
  auto check = [&](bool empty, int nullInterval) {
    SCOPED_TRACE(fmt::format("empty {}, nullInterval {}", empty, nullInterval));
    auto keys = makeFlatVector<StringView>(
        kRows + 1,
        [&](auto i) {
          if (i == kRows) {
            return "longest key"_sv;
          }
          return empty || i % 2 ? ""_sv : StringView("\0", 1);
        },
        [&](auto i) {
          return i < kRows && nullInterval != 0 && i % nullInterval == 0;
        });
    auto data = makeRowVector({keys, ids});
    RowContainer container({VARCHAR(), BIGINT()}, pool());
    auto rows = storeRows(kRows + 1, data, &container);
    container.eraseRows(std::span(rows).last(1));
    rows.pop_back();
    // Empty strings need only the optional null marker alongside the BIGINT,
    // even though the recorded maximum still includes the erased value.
    common::PrefixSortConfig config{nullInterval == 0 ? 8u : 9u, 0, 8};
    config.enabledRadixSort = true;
    std::vector<CompareFlags> flags{kAsc, kDesc};
    auto expected = rows;
    std::sort(expected.begin(), expected.end(), [&](char* a, char* b) {
      return container.compareRows(a, b, flags) < 0;
    });
    writer.clear();
    PrefixSort::sort(&container, flags, config, pool(), rows);
    EXPECT_EQ(rows, expected);
    EXPECT_EQ(
        writer.runtimeStats().contains("numFixedWidthRadixSortRows"), empty);
  };
  check(false, 5); // Mixed lengths, including a trailing zero.
  check(true, 5); // Nulls and empty strings.
  check(true, 1); // All null.
  check(true, 0); // All empty.
}

TEST_F(PrefixSortTest, fixedWidthRadixDispatch) {
  const auto integers = makeFlatVector<int64_t>(
      4096, [](auto i) { return (i * 13) % 251 - 125; });
  const auto nullable = makeFlatVector<int32_t>(
      4096, [](auto i) { return (i * 97) % 257 - 128; }, nullEvery(7));
  common::PrefixSortConfig config{16, 0, 12};
  ConcurrentRuntimeStatWriter writer;
  RuntimeStatWriterScopeGuard guard(&writer);
  auto checkDispatch = [&](const RowVectorPtr& data, bool expectRadix) {
    writer.clear();
    testPrefixSort({kDesc, kAsc}, data, config);
    const auto stats = writer.runtimeStats();
    const auto radix = stats.find("numFixedWidthRadixSortRows");
    if (expectRadix) {
      ASSERT_NE(radix, stats.end());
      EXPECT_EQ(radix->second.sum, data->size());
    } else {
      EXPECT_EQ(radix, stats.end());
    }
  };
  const auto fixed = makeRowVector({integers, nullable});
  checkDispatch(fixed, false);
  config.enabledRadixSort = true;
  checkDispatch(fixed, true);
  config.maxNormalizedKeyBytes = 8;
  checkDispatch(fixed, false);
  config.maxNormalizedKeyBytes = 16;
  const auto strings = makeFlatVector<StringView>(
      4096, [](auto i) { return i % 3 ? "abc"_sv : "abd"_sv; });
  checkDispatch(makeRowVector({integers, strings}), true);
  const auto ids = makeFlatVector<int32_t>(4096, [](auto i) { return -i; });
  const auto elevenBytes = makeFlatVector<StringView>(
      4096, [](auto i) { return i % 2 ? "abcdefghij"_sv : "abcdefghijX"_sv; });
  config.maxStringPrefixLength = 11;
  checkDispatch(makeRowVector({elevenBytes, ids}), true);
  config.maxStringPrefixLength = 10;
  checkDispatch(makeRowVector({elevenBytes, ids}), false);
  config.maxStringPrefixLength = 12;
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    std::vector<std::optional<std::string_view>> values;
    for (auto i = 0; i < integers->size(); ++i) {
      if (i % 7 == 0) {
        values.emplace_back(std::nullopt);
      } else {
        values.emplace_back(i % 2 ? std::string_view("abc\0", 4) : "abc");
      }
    }
    auto key = makeNullableFlatVector<std::string_view>(values, type);
    checkDispatch(makeRowVector({key, integers}), true);
    config.maxStringPrefixLength = 3;
    checkDispatch(makeRowVector({key, integers}), false);
    checkDispatch(makeRowVector({integers, key}), false);
    config.maxStringPrefixLength = 12;
    config.maxNormalizedKeyBytes = 13; // 8-byte integer + null byte + content.
    checkDispatch(makeRowVector({integers, key}), false);
    config.maxNormalizedKeyBytes = 16;
  }
  checkDispatch(
      makeRowVector({integers, makeAllNullArrayVector(4096, INTEGER())}),
      false);

  config.maxNormalizedKeyBytes = 32;
  const auto wide =
      makeFlatVector<int64_t>(4096, [](auto i) { return i; }, nullEvery(13));
  checkDispatch(makeRowVector({integers, wide}), false);
}

} // namespace
} // namespace facebook::velox::exec::prefixsort::test
