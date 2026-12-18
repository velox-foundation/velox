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
#include <array>
#include <cstring>

#include <folly/Random.h>
#include <folly/init/Init.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::row {
namespace {

using namespace facebook::velox::test;

class UnsafeRowTest : public ::testing::Test, public VectorTestBase {
 public:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void doFuzzTest(const RowTypePtr& rowType) {
    VectorFuzzer::Options opts;
    opts.vectorSize = 100;
    opts.nullRatio = 0.1;
    opts.dictionaryHasNulls = false;
    opts.stringVariableLength = true;
    opts.stringLength = 20;
    opts.containerVariableLength = true;
    opts.complexElementsMaxSize = 10'000;

    // Spark uses microseconds to store timestamp
    opts.timestampPrecision =
        VectorFuzzer::Options::TimestampPrecision::kMicroSeconds,
    opts.containerLength = 10;

    VectorFuzzer fuzzer(opts, pool_.get());

    const auto iterations = 200;
    for (size_t i = 0; i < iterations; ++i) {
      auto seed = folly::Random::rand32();

      LOG(INFO) << "seed: " << seed;
      SCOPED_TRACE(fmt::format("seed: {}", seed));

      fuzzer.reSeed(seed);
      const auto& inputVector = fuzzer.fuzzInputRow(rowType);
      testRoundTrip(inputVector);

      if (Test::HasFailure()) {
        break;
      }
    }
  }

  void testRoundTrip(const RowVectorPtr& data) {
    SCOPED_TRACE(data->toString());

    auto rowType = asRowType(data->type());
    auto numRows = data->size();
    std::vector<size_t> rowSize(numRows);
    std::vector<size_t> offsets(numRows);

    UnsafeRowFast row(data);

    size_t totalSize = 0;
    if (auto fixedRowSize = UnsafeRowFast::fixedRowSize(rowType)) {
      totalSize = fixedRowSize.value() * numRows;
      for (auto i = 0; i < numRows; ++i) {
        rowSize[i] = fixedRowSize.value();
        offsets[i] = fixedRowSize.value() * i;
      }
    } else {
      for (auto i = 0; i < numRows; ++i) {
        rowSize[i] = row.rowSize(i);
        offsets[i] = totalSize;
        totalSize += rowSize[i];
      }
    }

    std::vector<vector_size_t> rows(numRows);
    std::iota(rows.begin(), rows.end(), 0);
    std::vector<vector_size_t> serializedRowSizes(numRows);
    std::vector<vector_size_t*> serializedRowSizesPtr(numRows);
    for (auto i = 0; i < numRows; ++i) {
      serializedRowSizesPtr[i] = &serializedRowSizes[i];
    }
    row.serializedRowSizes(
        folly::Range(rows.data(), numRows), serializedRowSizesPtr.data());
    for (auto i = 0; i < numRows; ++i) {
      // The serialized row includes the size of the row.
      ASSERT_EQ(serializedRowSizes[i], row.rowSize(i) + sizeof(uint32_t));
    }

    BufferPtr buffer = AlignedBuffer::allocate<char>(totalSize, pool_.get(), 0);
    auto* rawBuffer = buffer->asMutable<char>();
    size_t offset = 0;
    std::vector<char*> serialized;
    for (auto i = 0; i < numRows; ++i) {
      auto size = row.serialize(i, rawBuffer + offset);
      serialized.push_back(rawBuffer + offset);
      offset += size;

      VELOX_CHECK_EQ(size, row.rowSize(i), "Row {}: {}", i, data->toString(i));
    }
    VELOX_CHECK_EQ(offset, totalSize);

    VectorPtr outputVector =
        UnsafeRowFast::deserialize(serialized, rowType, pool_.get());
    assertEqualVectors(data, outputVector);
  }

  std::shared_ptr<memory::MemoryPool> pool_ =
      memory::memoryManager()->addLeafPool();
};

TEST_F(UnsafeRowTest, fixedWidthMapPadding) {
  auto floats = makeMapVector<int32_t, float>({{{7, 1.25f}}});
  auto strings =
      makeMapVector<int64_t, StringView>({{{9, StringView("after")}}});
  auto data = makeRowVector({floats, strings});
  UnsafeRowFast serializer(data);
  auto buffer =
      AlignedBuffer::allocate<char>(serializer.rowSize(0), pool_.get(), 0);
  EXPECT_EQ(
      serializer.serialize(0, buffer->asMutable<char>()),
      serializer.rowSize(0));

  const auto* words = buffer->as<uint64_t>();
  const auto mapOffset = words[1] >> 32;
  EXPECT_EQ(static_cast<uint32_t>(words[1]), 56);
  EXPECT_EQ(words[2] >> 32, mapOffset + 56);
  const auto* map =
      reinterpret_cast<const uint64_t*>(buffer->as<char>() + mapOffset);
  EXPECT_EQ(map[0], 24);
}

TEST_F(UnsafeRowTest, longDecimalRowPadding) {
  auto decimals = makeNullableFlatVector<int128_t>(
      {1, -1, int128_t{1} << 100, std::nullopt}, DECIMAL(38, 0));
  auto data = makeRowVector({
      decimals,
      makeFlatVector<StringView>({"after", "after", "after", "after"}),
  });
  UnsafeRowFast serializer(data);
  std::string wideDecimal(13, char{0});
  wideDecimal[0] = char{16};
  const std::vector<std::string> decimalBytes{
      std::string(1, char{1}),
      std::string(1, static_cast<char>(0xff)),
      wideDecimal,
      std::string{},
  };
  for (vector_size_t i = 0; i < data->size(); ++i) {
    SCOPED_TRACE(fmt::format("row={}", i));
    constexpr int32_t kRowSize = 48;
    EXPECT_EQ(serializer.rowSize(i), kRowSize);
    auto buffer = AlignedBuffer::allocate<char>(kRowSize, pool_.get(), 0);
    ASSERT_EQ(serializer.serialize(i, buffer->asMutable<char>()), kRowSize);

    // Match Spark UnsafeRowWriter frames: null bits, two field slots, a
    // 16-byte decimal region, and an eight-byte padded string region.
    const std::array<uint64_t, 3> words{
        i == 3 ? 1ULL : 0ULL,
        (24ULL << 32) | decimalBytes[i].size(),
        (40ULL << 32) | 5ULL,
    };
    std::string expected(kRowSize, char{0});
    std::memcpy(expected.data(), words.data(), sizeof(words));
    std::memcpy(
        expected.data() + 24, decimalBytes[i].data(), decimalBytes[i].size());
    std::memcpy(expected.data() + 40, "after", 5);
    EXPECT_EQ(std::string(buffer->as<char>(), kRowSize), expected);
  }
  testRoundTrip(data);
}

TEST_F(UnsafeRowTest, constantLongDecimalRowSize) {
  auto decimals =
      makeNullableFlatVector<int128_t>({1, std::nullopt}, DECIMAL(38, 0));
  for (const bool dictionary : {false, true}) {
    SCOPED_TRACE(fmt::format("dictionary={}", dictionary));
    auto values = dictionary ? BaseVector::wrapInDictionary(
                                   nullptr, makeIndices({1, 0}), 2, decimals)
                             : decimals;
    auto data = makeRowVector({values});
    const auto fixedSize = UnsafeRowFast::fixedRowSize(asRowType(data->type()));
    ASSERT_TRUE(fixedSize.has_value());
    EXPECT_EQ(fixedSize.value(), 32);
    testRoundTrip(data);
  }
  auto shortDecimals = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt}, DECIMAL(18, 0)),
  });
  EXPECT_EQ(UnsafeRowFast::fixedRowSize(asRowType(shortDecimals->type())), 16);
  testRoundTrip(shortDecimals);
}

TEST_F(UnsafeRowTest, nestedLongDecimalRowPadding) {
  auto decimals = makeNullableFlatVector<int128_t>(
      {1, std::nullopt, int128_t{1} << 100}, DECIMAL(38, 0));
  auto nested = makeRowVector({decimals});
  nested->setNull(2, true);
  auto arrays = makeArrayVector({0, 2, 3}, decimals);
  auto maps =
      makeMapVector({0, 2, 3}, makeFlatVector<int64_t>({1, 2, 3}), decimals);
  for (const bool dictionary : {false, true}) {
    SCOPED_TRACE(fmt::format("dictionary={}", dictionary));
    const auto indices = makeIndices({2, 1, 0});
    const auto encoded = [&](const VectorPtr& value) {
      return dictionary
          ? BaseVector::wrapInDictionary(nullptr, indices, 3, value)
          : value;
    };
    auto data =
        makeRowVector({encoded(nested), encoded(arrays), encoded(maps)});
    UnsafeRowFast serializer(data);
    const std::array<int32_t, 3> sizes{184, 176, 64};
    for (vector_size_t i = 0; i < data->size(); ++i) {
      EXPECT_EQ(serializer.rowSize(i), sizes[dictionary ? 2 - i : i]);
    }
    testRoundTrip(data);
  }
}

TEST_F(UnsafeRowTest, decimalRowFieldsInsideCollections) {
  auto decimals =
      makeNullableFlatVector<int128_t>({1, std::nullopt}, DECIMAL(38, 0));
  auto rows = makeRowVector({decimals});
  auto arrays = makeArrayVector({0}, rows);
  auto maps = makeMapVector({0}, makeFlatVector<int64_t>({1, 2}), rows);
  auto data = makeRowVector({arrays, maps});
  UnsafeRowFast serializer(data);
  constexpr int32_t kDecimalRow = 8 + 8 + 16;
  constexpr int32_t kArrayPrefix = 8 + 8 + 2 * 8;
  constexpr int32_t kMapKeys = 8 + kArrayPrefix;
  constexpr int32_t kOuterRow = 8 + 2 * 8;
  EXPECT_EQ(
      serializer.rowSize(0),
      kOuterRow + (kArrayPrefix + 2 * kDecimalRow) +
          (kMapKeys + kArrayPrefix + 2 * kDecimalRow));
  testRoundTrip(data);
}

TEST_F(UnsafeRowTest, readOldLongDecimalRows) {
  std::vector<std::string> buffers;
  buffers.emplace_back(40, char{0});
  buffers.emplace_back(32, char{0});
  for (size_t i = 0; i < buffers.size(); ++i) {
    const auto stringOffset = i == 0 ? 32 : 24;
    const std::array<uint64_t, 3> words{
        i == 0 ? 0ULL : 1ULL,
        i == 0 ? (24ULL << 32) | 1ULL : 0ULL,
        (static_cast<uint64_t>(stringOffset) << 32) | 5ULL,
    };
    std::memcpy(buffers[i].data(), words.data(), sizeof(words));
    if (i == 0) {
      buffers[i][24] = char{1};
    }
    std::memcpy(buffers[i].data() + stringOffset, "after", 5);
  }
  auto expected = makeRowVector({
      makeNullableFlatVector<int128_t>({1, std::nullopt}, DECIMAL(38, 0)),
      makeFlatVector<StringView>({"after", "after"}),
  });
  std::vector<char*> serialized;
  serialized.reserve(buffers.size());
  for (auto& buffer : buffers) {
    serialized.push_back(buffer.data());
  }
  assertEqualVectors(
      expected,
      UnsafeRowFast::deserialize(
          serialized, asRowType(expected->type()), pool_.get()));
}

TEST_F(UnsafeRowTest, fuzz) {
  auto rowType = ROW({
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      VARCHAR(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      UNKNOWN(),
      DECIMAL(20, 2),
      DECIMAL(12, 4),
      // Arrays.
      ARRAY(BOOLEAN()),
      ARRAY(TINYINT()),
      ARRAY(SMALLINT()),
      ARRAY(INTEGER()),
      ARRAY(BIGINT()),
      ARRAY(REAL()),
      ARRAY(DOUBLE()),
      ARRAY(VARCHAR()),
      ARRAY(VARBINARY()),
      ARRAY(UNKNOWN()),
      ARRAY(DECIMAL(20, 2)),
      ARRAY(DECIMAL(12, 4)),
      // Nested arrays.
      ARRAY(ARRAY(INTEGER())),
      ARRAY(ARRAY(BIGINT())),
      ARRAY(ARRAY(VARCHAR())),
      ARRAY(ARRAY(UNKNOWN())),
      // Maps.
      MAP(BIGINT(), REAL()),
      MAP(BIGINT(), BIGINT()),
      MAP(BIGINT(), VARCHAR()),
      MAP(BIGINT(), DECIMAL(20, 2)),
      MAP(BIGINT(), DECIMAL(12, 4)),
      MAP(INTEGER(), MAP(BIGINT(), DOUBLE())),
      MAP(VARCHAR(), BOOLEAN()),
      MAP(INTEGER(), MAP(BIGINT(), ARRAY(REAL()))),
      MAP(INTEGER(), ROW({ARRAY(INTEGER()), INTEGER()})),
      // Timestamp and date types.
      TIMESTAMP(),
      DATE(),
      ARRAY(TIMESTAMP()),
      ARRAY(DATE()),
      MAP(DATE(), ARRAY(TIMESTAMP())),
      // Structs.
      ROW(
          {BOOLEAN(),
           INTEGER(),
           TIMESTAMP(),
           DECIMAL(20, 2),
           VARCHAR(),
           ARRAY(BIGINT())}),
      ROW(
          {BOOLEAN(),
           ROW({INTEGER(), TIMESTAMP()}),
           VARCHAR(),
           ARRAY(BIGINT())}),
      ARRAY({ROW({BIGINT(), VARCHAR()})}),
      MAP(BIGINT(), ROW({BOOLEAN(), TINYINT(), REAL()})),
  });

  doFuzzTest(rowType);
}

TEST_F(UnsafeRowTest, nestedMaps) {
  auto innerMaps = makeRowVector(
      {makeNullableArrayVector<int64_t>({
           {{1, 2, std::nullopt, 3}},
           {{4, 5}},
           {{1}},
           std::nullopt,
           {{3, 2, 4, 5}},
           {{6}},
       }),
       makeNullableFlatVector<int32_t>({1, 2, 3, std::nullopt, 5, 6})},
      [](auto row) { return row == 3; });
  auto keys = makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6});
  auto values = makeMapVector({0, 2, 2, 3, 4, 5}, keys, innerMaps, {1});
  auto data = makeRowVector({values});
  testRoundTrip(data);
}

TEST_F(UnsafeRowTest, flatMapUnsupported) {
  auto data = makeRowVector({makeFlatMapVector<int32_t, int64_t>({
      {{1, 10}, {2, 20}},
      {{1, 11}},
  })});
  VELOX_ASSERT_THROW(
      UnsafeRowFast{data},
      "Unsupported map vector encoding for UnsafeRow: FLAT_MAP");
}

TEST_F(UnsafeRowTest, constantVector) {
  auto data =
      makeRowVector({BaseVector::createNullConstant(ROW({}), 1, pool_.get())});
  testRoundTrip(data);
}

TEST_F(UnsafeRowTest, timestampUtc) {
  auto data = makeRowVector({
      makeFlatVector<Timestamp>(
          {Timestamp::fromMicros(0), Timestamp::fromMicros(1)},
          TIMESTAMP_UTC()),
  });

  testRoundTrip(data);

  data = makeRowVector({
      makeFlatVector<Timestamp>(
          {
              Timestamp::fromMicros(0),
              Timestamp::max(),
              Timestamp::fromMicros(1'000),
              Timestamp::min(),
          },
          TIMESTAMP_UTC()),
  });

  data->childAt(0)->setNull(1, true);
  data->childAt(0)->setNull(3, true);

  testRoundTrip(data);
}

} // namespace
} // namespace facebook::velox::row
