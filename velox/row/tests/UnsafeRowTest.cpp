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

TEST_F(UnsafeRowTest, nullArrayValues) {
  const auto arrays = makeArrayVector<int64_t>({{7, 759, 9}});
  arrays->elements()->setNull(1, true);
  const auto maps = makeMapVector({0}, makeFlatVector<int64_t>({42}), arrays);
  const auto data = makeRowVector({maps});
  UnsafeRowFast serializer(data);
  auto buffer =
      AlignedBuffer::allocate<char>(serializer.rowSize(0), pool_.get(), 0);
  ASSERT_EQ(
      serializer.serialize(0, buffer->asMutable<char>()),
      serializer.rowSize(0));

  const auto mapOffset = buffer->as<uint64_t>()[1] >> 32;
  const auto* map =
      reinterpret_cast<const uint64_t*>(buffer->as<char>() + mapOffset);
  const auto* valueArray = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const char*>(map) + sizeof(uint64_t) + map[0]);
  const auto* nestedArray = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const char*>(valueArray) + (valueArray[2] >> 32));
  ASSERT_EQ(nestedArray[0], 3);
  ASSERT_EQ(nestedArray[1], 2);
  const auto* values = reinterpret_cast<const int64_t*>(nestedArray + 2);
  EXPECT_THAT(
      std::vector<int64_t>(values, values + 3), testing::ElementsAre(7, 0, 9));
}

TEST_F(UnsafeRowTest, nullArrayValuesHaveCanonicalBytes) {
  auto arrays = makeArrayVector<int32_t>({{1, 2, 3}, {7, 759, 9}, {7, 0, 9}});
  arrays->elements()->setNull(4, true);
  arrays->elements()->setNull(7, true);
  auto data = makeRowVector(
      {arrays, makeFlatVector<StringView>({"first", "same", "same"})});
  UnsafeRowFast serializer(data);
  const auto size = serializer.rowSize(1);
  ASSERT_EQ(size, serializer.rowSize(2));
  auto actual = AlignedBuffer::allocate<char>(size, pool_.get(), 0);
  auto expected = AlignedBuffer::allocate<char>(size, pool_.get(), 0);
  ASSERT_EQ(serializer.serialize(1, actual->asMutable<char>()), size);
  ASSERT_EQ(serializer.serialize(2, expected->asMutable<char>()), size);
  EXPECT_EQ(
      std::string(actual->as<char>(), size),
      std::string(expected->as<char>(), size));
  testRoundTrip(data);
}

TEST_F(UnsafeRowTest, hugeintLayout) {
  auto values = makeNullableFlatVector<int128_t>(
      {0,
       1,
       -1,
       int128_t{1} << 100,
       std::numeric_limits<int128_t>::min(),
       std::numeric_limits<int128_t>::max(),
       std::nullopt});
  auto data = makeRowVector({
      values,
      makeFlatVector<StringView>(7, [](auto) { return "after"; }),
  });
  UnsafeRowFast serializer(data);
  for (vector_size_t i = 0; i < data->size(); ++i) {
    SCOPED_TRACE(fmt::format("row={}", i));
    ASSERT_EQ(serializer.rowSize(i), 48);
    auto buffer = AlignedBuffer::allocate<char>(48, pool_.get(), 0);
    ASSERT_EQ(serializer.serialize(i, buffer->asMutable<char>()), 48);
    const auto* words = buffer->as<uint64_t>();
    EXPECT_EQ(words[1], (uint64_t{24} << 32) | 16);
    EXPECT_EQ(words[2], (uint64_t{40} << 32) | 5);
    if (!values->isNullAt(i)) {
      int128_t actual;
      memcpy(&actual, buffer->as<char>() + 24, sizeof(actual));
      EXPECT_EQ(actual, values->valueAt(i));
    }
  }
  testRoundTrip(data);
  auto arrays = makeArrayVector({0, 2, 2, 3, 4, 5, 6}, values);
  auto maps = makeMapVector(
      {0, 2, 2, 3, 4, 5, 6},
      makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6, 7}),
      values);
  testRoundTrip(makeRowVector({arrays, maps, makeRowVector({values})}));
  auto rows = makeRowVector({BaseVector::wrapInDictionary(
      nullptr, makeIndices({6, 0, 5}), 3, values)});
  ASSERT_EQ(UnsafeRowFast::fixedRowSize(asRowType(rows->type())), 32);
  testRoundTrip(rows);
  testRoundTrip(makeRowVector({BaseVector::wrapInConstant(3, 0, values)}));
}

TEST_F(UnsafeRowTest, hugeintPayloadSize) {
  auto data = makeRowVector({makeFlatVector<int128_t>({1})});
  UnsafeRowFast serializer(data);
  auto buffer = AlignedBuffer::allocate<char>(32, pool_.get(), 0);
  ASSERT_EQ(serializer.serialize(0, buffer->asMutable<char>()), 32);
  for (const uint64_t size : {0, 15, 17}) {
    buffer->asMutable<uint64_t>()[1] = (uint64_t{16} << 32) | size;
    VELOX_ASSERT_THROW(
        UnsafeRowFast::deserialize(
            {buffer->asMutable<char>()}, asRowType(data->type()), pool_.get()),
        "Invalid HUGEINT UnsafeRow size");
  }
}

TEST_F(UnsafeRowTest, longDecimalLayout) {
  auto data =
      makeRowVector({makeFlatVector<int128_t>({128, -129}, DECIMAL(38, 0))});
  UnsafeRowFast serializer(data);
  const std::vector<std::vector<uint8_t>> expected{{0x00, 0x80}, {0xff, 0x7f}};
  for (vector_size_t i = 0; i < data->size(); ++i) {
    auto buffer = AlignedBuffer::allocate<char>(24, pool_.get(), 0);
    ASSERT_EQ(serializer.rowSize(i), 24);
    ASSERT_EQ(serializer.serialize(i, buffer->asMutable<char>()), 24);
    EXPECT_EQ(buffer->as<uint64_t>()[1], (uint64_t{16} << 32) | 2);
    EXPECT_EQ(
        std::vector<uint8_t>(
            buffer->as<uint8_t>() + 16, buffer->as<uint8_t>() + 18),
        expected[i]);
  }
  testRoundTrip(data);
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
