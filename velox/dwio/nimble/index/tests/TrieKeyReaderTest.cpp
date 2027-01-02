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

#include "velox/dwio/nimble/index/TrieKeyReader.h"
#include "velox/dwio/nimble/index/TrieClusterIndexWriter.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <folly/String.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/ChunkHeader.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/index/IndexKeyEncoder.h"
#include "velox/dwio/nimble/index/TrieClusterIndexFactory.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::nimble::index {
namespace {

constexpr uint32_t kPackedKeyColumnBytes{1 + sizeof(uint64_t)};

// The bytes that chunks store for the types of their levels must not change.
TEST(TrieKeyFormatTest, levelTypes) {
  using LevelType = TrieKeyFormat::LevelType;
  const std::map<uint8_t, LevelType> levelTypes{
      {0, LevelType::kAscendingString},
      {0x80, LevelType::kDescendingString},
      {1, LevelType::kUint8},
      {2, LevelType::kUint16},
      {4, LevelType::kUint32},
      {8, LevelType::kUint64},
  };
  for (uint32_t value = 0; value <= std::numeric_limits<uint8_t>::max();
       ++value) {
    SCOPED_TRACE(value);
    const auto it = levelTypes.find(static_cast<uint8_t>(value));
    EXPECT_EQ(
        TrieKeyFormat::toLevelType(static_cast<uint8_t>(value)),
        it == levelTypes.end() ? std::nullopt : std::optional{it->second});
  }

  struct TestParam {
    velox::TypeKind kind;
    std::optional<LevelType> ascending;
    std::optional<LevelType> descending;
  };
  for (const auto& testData : std::vector<TestParam>{
           {velox::TypeKind::BOOLEAN, LevelType::kUint8, LevelType::kUint8},
           {velox::TypeKind::TINYINT, LevelType::kUint8, LevelType::kUint8},
           {velox::TypeKind::SMALLINT, LevelType::kUint16, LevelType::kUint16},
           {velox::TypeKind::INTEGER, LevelType::kUint32, LevelType::kUint32},
           {velox::TypeKind::BIGINT, LevelType::kUint64, LevelType::kUint64},
           {velox::TypeKind::VARCHAR,
            LevelType::kAscendingString,
            LevelType::kDescendingString},
           {velox::TypeKind::VARBINARY,
            LevelType::kAscendingString,
            LevelType::kDescendingString},
           {velox::TypeKind::DOUBLE, std::nullopt, std::nullopt},
           {velox::TypeKind::HUGEINT, std::nullopt, std::nullopt},
           {velox::TypeKind::TIMESTAMP, std::nullopt, std::nullopt},
           {velox::TypeKind::ARRAY, std::nullopt, std::nullopt},
       }) {
    SCOPED_TRACE(fmt::format("kind {}", testData.kind));
    EXPECT_EQ(
        TrieKeyFormat::levelTypeOf(testData.kind, /*ascending=*/true),
        testData.ascending);
    EXPECT_EQ(
        TrieKeyFormat::levelTypeOf(testData.kind, /*ascending=*/false),
        testData.descending);
  }
}

std::string makeKey(std::span<const uint64_t> components) {
  std::string key(components.size() * kPackedKeyColumnBytes, '\0');
  char* position = key.data();
  for (const auto component : components) {
    *position++ = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
      *position++ = static_cast<char>(component >> shift);
    }
  }
  return key;
}

std::string makeKey(std::initializer_list<uint64_t> components) {
  return makeKey(
      std::span<const uint64_t>{components.begin(), components.size()});
}

void setUint32(std::string& data, size_t offset, uint32_t value) {
  NIMBLE_CHECK_LE(offset + sizeof(value), data.size());
  std::memcpy(data.data() + offset, &value, sizeof(value));
}

// A trie key codec whose keys are the levels big-endian at their
// widths, with no null indicators. A shorter target is padded with zeros, and a
// longer one lands past the keys of its leading bytes.
class RawKeyCodec : public TrieKeyCodec {
 public:
  size_t keySize(
      std::span<const TrieKeyFormat::LevelType> levelTypes) const override {
    size_t bytes{0};
    for (const auto type : levelTypes) {
      bytes += TrieKeyFormat::integerBytes(type);
    }
    return bytes;
  }

  void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const override {
    for (size_t level = 0; level < levels.size(); ++level) {
      for (int byte = TrieKeyFormat::integerBytes(levelTypes[level]) - 1;
           byte >= 0;
           --byte) {
        *key++ = static_cast<char>(levels[level] >> (8 * byte));
      }
    }
  }

  bool parseKey(
      std::string_view target,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      std::span<uint64_t> levels) const override {
    const auto keyBytes = keySize(levelTypes);
    std::string key{target.substr(0, keyBytes)};
    key.resize(keyBytes, '\0');
    size_t offset{0};
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      const auto width = TrieKeyFormat::integerBytes(levelTypes[level]);
      uint64_t value{0};
      for (size_t byte = 0; byte < width; ++byte) {
        value = (value << 8) | static_cast<uint8_t>(key[offset + byte]);
      }
      levels[level] = value;
      offset += width;
    }
    return target.size() > keyBytes;
  }
};

// A RawKeyCodec whose keys also hold the bytes of their strings as they are.
// Each string ends at its first zero byte, which belongs to it, so no string
// starts with another one.
class RawStringKeyCodec : public RawKeyCodec {
 public:
  using RawKeyCodec::encodeKey;
  using RawKeyCodec::keySize;
  using RawKeyCodec::parseKey;

  size_t keySize(
      std::span<const uint64_t> /*levels*/,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const override {
    size_t bytes{0};
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      bytes += TrieKeyFormat::isStringLevel(levelTypes[level])
          ? strings[level].size()
          : TrieKeyFormat::integerBytes(levelTypes[level]);
    }
    return bytes;
  }

  char* encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const override {
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      if (TrieKeyFormat::isStringLevel(levelTypes[level])) {
        key = std::copy(strings[level].begin(), strings[level].end(), key);
        continue;
      }
      RawKeyCodec::encodeKey(
          levels.subspan(level, 1), levelTypes.subspan(level, 1), key);
      key += TrieKeyFormat::integerBytes(levelTypes[level]);
    }
    return key;
  }

  bool parseKey(
      std::string_view target,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      velox::memory::MemoryPool* /*pool*/,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      velox::BufferPtr& /*buffer*/) const override {
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      if (TrieKeyFormat::isStringLevel(levelTypes[level])) {
        const auto end = target.find('\0');
        if (end == std::string_view::npos) {
          // The target ends within a string. No key has such a string, so the
          // levels after it do not matter.
          strings[level] = target;
          return false;
        }
        strings[level] = target.substr(0, end + 1);
        target.remove_prefix(end + 1);
        continue;
      }
      const auto width = TrieKeyFormat::integerBytes(levelTypes[level]);
      RawKeyCodec::parseKey(
          target.substr(0, width),
          levelTypes.subspan(level, 1),
          levels.subspan(level, 1));
      if (target.size() < width) {
        std::ranges::fill(levels.subspan(level + 1), 0);
        std::ranges::fill(strings.subspan(level + 1), std::string_view{});
        return false;
      }
      target.remove_prefix(width);
    }
    return !target.empty();
  }
};

// A RawStringKeyCodec that overrides the functions with a default for keys with
// strings: it counts the batches that it encodes, and ends the keys that
// nextKey() returns with a '!'.
class CustomStringKeyCodec final : public RawStringKeyCodec {
 public:
  using RawStringKeyCodec::encodeKeys;

  void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      const KeyCursor::BufferAllocator& bufferAllocator,
      std::vector<std::string_view>& keys) const override {
    ++numBatches_;
    RawStringKeyCodec::encodeKeys(
        levels, strings, levelTypes, bufferAllocator, keys);
  }

  std::string nextKey(std::string key) const override {
    return key + '!';
  }

  uint32_t numBatches() const {
    return numBatches_;
  }

 private:
  mutable uint32_t numBatches_{0};
};

// A RawStringKeyCodec whose keySize() returns one byte more than a key takes.
class WrongSizeStringKeyCodec final : public RawStringKeyCodec {
 public:
  using RawStringKeyCodec::keySize;

  size_t keySize(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const override {
    return RawStringKeyCodec::keySize(levels, strings, levelTypes) + 1;
  }
};

// A RawStringKeyCodec whose encodeKey() returns a wrong position after the key:
// call i is off by entry i of 'offsets'.
class WrongEndStringKeyCodec final : public RawStringKeyCodec {
 public:
  using RawStringKeyCodec::encodeKey;

  explicit WrongEndStringKeyCodec(std::vector<int32_t> offsets)
      : offsets_{std::move(offsets)} {}

  char* encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const override {
    return RawStringKeyCodec::encodeKey(levels, strings, levelTypes, key) +
        offsets_.at(numKeys_++);
  }

  size_t numKeys() const {
    return numKeys_;
  }

 private:
  const std::vector<int32_t> offsets_;

  mutable size_t numKeys_{0};
};

// A row of integral and string key columns: the value of each integral column
// in 'ints' and of each string column in 'strings', one entry per column.
struct MixedRow {
  std::vector<int64_t> ints;
  std::vector<std::string> strings;
};

class TrieKeyReaderTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!velox::memory::MemoryManager::testInstance()) {
      velox::memory::MemoryManager::testingSetInstance({});
    }
  }

  void SetUp() override {
    rootPool_ =
        velox::memory::memoryManager()->addRootPool("TrieKeyReaderTest");
    pool_ = rootPool_->addLeafChild("test");
  }

  std::unique_ptr<TrieKeyReader> build(
      const std::vector<std::vector<uint64_t>>& columns) {
    return build(columns, /*readFactors=*/{});
  }

  // Writes 'columns' as one chunk whose sequences select their encodings from
  // 'readFactors' and opens it.
  std::unique_ptr<TrieKeyReader> build(
      const std::vector<std::vector<uint64_t>>& columns,
      std::vector<std::pair<EncodingType, float>> readFactors) {
    std::vector<std::string> names;
    std::vector<velox::VectorPtr> children;
    names.reserve(columns.size());
    children.reserve(columns.size());
    velox::test::VectorMaker vectorMaker{pool_.get()};
    for (size_t i = 0; i < columns.size(); ++i) {
      names.push_back("key" + std::to_string(i));
      std::vector<int64_t> values;
      values.reserve(columns[i].size());
      for (const auto value : columns[i]) {
        values.push_back(
            std::bit_cast<int64_t>(
                value ^ (uint64_t{1} << (sizeof(uint64_t) * 8 - 1))));
      }
      children.push_back(vectorMaker.flatVector<int64_t>(values));
    }

    return buildInput(
        vectorMaker.rowVector(names, children),
        /*sortOrders=*/{},
        std::move(readFactors));
  }

  // Writes 'input' as one trie key chunk and opens it.
  std::unique_ptr<TrieKeyReader> buildInput(
      const velox::RowVectorPtr& input,
      std::vector<SortOrder> sortOrders,
      std::vector<std::pair<EncodingType, float>> readFactors) {
    const auto& names = asRowType(input->type())->names();
    const auto config =
        ClusterIndexConfigBuilder{kTrieClusterIndexName}
            .withKeyColumns(names)
            .withSortOrders(std::move(sortOrders))
            .withEnforceKeyOrder(true)
            .withTrieKeyEncodingReadFactors(std::move(readFactors))
            .build();
    auto writer = TrieClusterIndexWriter::create(
        *config, input->type(), keyCodec_, pool_.get());
    writer->write(input);

    chunkData_.clear();
    const WriteDataFn writeDataFn = [&](const auto& segments) {
      for (const auto segment : segments) {
        chunkData_.append(segment);
      }
      NIMBLE_CHECK_LE(chunkData_.size(), std::numeric_limits<uint32_t>::max());
      return std::pair<uint64_t, uint32_t>{
          0, static_cast<uint32_t>(chunkData_.size())};
    };
    uint32_t nextSectionId{0};
    const CreateMetadataSectionFn createMetadataFn =
        [&](std::string_view metadata) {
          NIMBLE_CHECK_LE(
              metadata.size(), std::numeric_limits<uint32_t>::max());
          return MetadataSection{
              nextSectionId++,
              static_cast<uint32_t>(metadata.size()),
              CompressionType::Uncompressed,
              static_cast<uint32_t>(metadata.size())};
        };
    writer->finishStripeGroup(writeDataFn, createMetadataFn);

    const char* position = chunkData_.data();
    const auto header = readChunkHeader(position);
    NIMBLE_CHECK_EQ(header.compressionType, CompressionType::Uncompressed);
    NIMBLE_CHECK_EQ(
        static_cast<size_t>(position - chunkData_.data()) + header.length,
        chunkData_.size());
    // Readers point into their chunk, so each built chunk stays alive for the
    // rest of the test.
    built_ = *builtChunks_.emplace_back(
        std::make_unique<std::string>(position, header.length));
    return std::make_unique<TrieKeyReader>(
        built_, cacheEncodingViews_, keyCodec_, pool_.get());
  }

  // Returns the encoding of each sequence of the last built chunk in serialized
  // order: the level-0 values, then the child offsets above each further level
  // and its values.
  std::vector<EncodingType> builtSequenceEncodings() const {
    const char* position = built_.data();
    encoding::readChar(position);
    const auto numLevels = static_cast<uint8_t>(encoding::readChar(position));
    position +=
        sizeof(uint32_t) + numLevels * (sizeof(uint8_t) + sizeof(uint32_t));
    std::vector<EncodingType> encodings;
    while (position < built_.data() + built_.size()) {
      encodings.push_back(
          EncodingPrefix::encodingType(encoding::readString(position)));
    }
    return encodings;
  }

  // Row-major view of the same data, for round-trip expectations.
  static std::vector<std::string> packRows(
      const std::vector<std::vector<uint64_t>>& columns) {
    std::vector<std::string> keys;
    for (size_t row = 0; row < columns.front().size(); ++row) {
      std::vector<uint64_t> components;
      components.reserve(columns.size());
      for (const auto& column : columns) {
        components.push_back(column[row]);
      }
      keys.push_back(makeKey(components));
    }
    return keys;
  }

  // Reads the keys of 'index' from 'startRow' to the end through batches of up
  // to 'maxKeys' keys. Checks that each batch makes one allocation and holds
  // 'maxKeys' keys unless the rows end first, and that a batch past the end
  // appends nothing. Copies the keys once all are read, so the keys of a batch
  // must stay valid past later batches.
  static std::vector<std::string>
  readBatches(const TrieKeyReader& index, uint32_t startRow, size_t maxKeys) {
    auto cursor = index.cursor(startRow);
    std::vector<std::unique_ptr<char[]>> buffers;
    const KeyCursor::BufferAllocator bufferAllocator = [&](size_t size) {
      return buffers.emplace_back(std::make_unique<char[]>(size)).get();
    };
    const size_t numRows = index.rowCount() - startRow;
    std::vector<std::string_view> keys;
    while (cursor->hasNext()) {
      const auto numBuffers = buffers.size();
      const auto numKeys = keys.size();
      cursor->next(maxKeys, keys, bufferAllocator);
      EXPECT_EQ(buffers.size(), numBuffers + 1);
      EXPECT_EQ(keys.size() - numKeys, std::min(maxKeys, numRows - numKeys));
    }
    cursor->next(maxKeys, keys, bufferAllocator);
    EXPECT_EQ(keys.size(), numRows);
    return {keys.begin(), keys.end()};
  }

  // Returns the row seek() should return for 'key' in the sorted 'expected'.
  static std::optional<uint32_t> expectedSeek(
      const std::vector<std::string>& expected,
      const std::string& key,
      bool inclusive) {
    const auto it = inclusive
        ? std::lower_bound(expected.begin(), expected.end(), key)
        : std::upper_bound(expected.begin(), expected.end(), key);
    return it == expected.end()
        ? std::nullopt
        : std::optional<uint32_t>{static_cast<uint32_t>(it - expected.begin())};
  }

  // Checks both seek() forms and seek(value) of 'key' against 'expected', the
  // sorted keys of the rows of 'index'.
  static void checkSeeks(
      const TrieKeyReader& index,
      const std::vector<std::string>& expected,
      const std::string& key) {
    const auto numRows = static_cast<uint32_t>(expected.size());
    for (const bool inclusive : {true, false}) {
      EXPECT_EQ(
          index.seek(key, inclusive), expectedSeek(expected, key, inclusive));
    }
    const RowRange expectedRows(
        expectedSeek(expected, key, /*inclusive=*/true).value_or(numRows),
        expectedSeek(expected, key, /*inclusive=*/false).value_or(numRows));
    if (expectedRows.empty()) {
      EXPECT_TRUE(index.seek(key).empty());
    } else {
      EXPECT_EQ(index.seek(key), expectedRows);
    }
  }

  // Checks every read of 'index' against 'expected', the sorted packed keys of
  // its rows: get(), materialize() of sub-ranges, cursors from several rows,
  // and both seek() forms and seek(value) of every key and of keys around
  // them. Each column packs one zero marker byte and big-endian value bytes of
  // equal width.
  static void checkReads(
      const TrieKeyReader& index,
      const std::vector<std::string>& expected) {
    checkRowReads(index, expected);
    const auto numRows = static_cast<uint32_t>(expected.size());

    // Keys that match a stored key up to one column and miss there by one
    // step, which ends each lookup at a different level, plus the smallest and
    // largest possible keys.
    const auto columnBytes = expected[0].size() / index.numLevels();
    ASSERT_EQ(columnBytes * index.numLevels(), expected[0].size());
    std::string smallest = expected[0];
    std::string largest = expected[0];
    for (uint32_t level = 0; level < index.numLevels(); ++level) {
      std::fill_n(
          smallest.begin() + level * columnBytes + 1, columnBytes - 1, '\0');
      std::fill_n(
          largest.begin() + level * columnBytes + 1, columnBytes - 1, '\xff');
    }
    checkSeeks(index, expected, smallest);
    checkSeeks(index, expected, largest);
    const auto stride = std::max<uint32_t>(1, numRows / 100);
    for (uint32_t row = 0; row < numRows; row += stride) {
      SCOPED_TRACE(row);
      for (uint32_t level = 0; level < index.numLevels(); ++level) {
        const auto begin = level * columnBytes + 1;
        const auto end = (level + 1) * columnBytes;
        for (const bool up : {true, false}) {
          // Adds or subtracts one from the big-endian bytes [begin, end),
          // leaving the key unchanged when that would overflow.
          auto key = expected[row];
          auto byte = end;
          while (byte > begin && key[byte - 1] == (up ? '\xff' : '\0')) {
            key[--byte] = up ? '\0' : '\xff';
          }
          if (byte == begin) {
            continue;
          }
          key[byte - 1] = static_cast<char>(key[byte - 1] + (up ? 1 : -1));
          checkSeeks(index, expected, key);
        }
      }
    }
  }

  // Checks the reads of the rows of 'index' against 'expected', the sorted
  // keys of its rows: get() and the seeks of every key, materialize() of
  // sub-ranges, and cursors from several rows, one key at a time and in
  // batches.
  static void checkRowReads(
      const TrieKeyReader& index,
      const std::vector<std::string>& expected) {
    const auto numRows = static_cast<uint32_t>(expected.size());
    ASSERT_EQ(index.rowCount(), numRows);
    for (uint32_t row = 0; row < numRows; ++row) {
      SCOPED_TRACE(row);
      EXPECT_EQ(index.get(row), expected[row]);
      checkSeeks(index, expected, expected[row]);
    }

    for (const auto& [start, count] :
         std::vector<std::pair<uint32_t, uint32_t>>{
             {0, numRows},
             {0, 0},
             {numRows, 0},
             {numRows - 1, 1},
             {numRows / 3, numRows / 2 - numRows / 3},
             {numRows / 2, numRows - numRows / 2}}) {
      SCOPED_TRACE(fmt::format("materialize start={} count={}", start, count));
      EXPECT_EQ(
          index.materialize(start, count),
          std::vector<std::string>(
              expected.begin() + start, expected.begin() + start + count));
    }

    for (const auto startRow : {0u, numRows / 2, numRows - 1}) {
      SCOPED_TRACE(fmt::format("cursor startRow={}", startRow));
      auto cursor = index.cursor(startRow);
      for (auto row = startRow; row < numRows; ++row) {
        ASSERT_TRUE(cursor->hasNext());
        EXPECT_EQ(cursor->next(), expected[row]);
      }
      EXPECT_FALSE(cursor->hasNext());
      for (const auto maxKeys : {size_t{1}, size_t{7}, size_t{numRows}}) {
        SCOPED_TRACE(fmt::format("maxKeys={}", maxKeys));
        EXPECT_EQ(
            readBatches(index, startRow, maxKeys),
            std::vector<std::string>(
                expected.begin() + startRow, expected.end()));
      }
    }
  }

  // Builds sorted keys of type T for each sort order and shape, and checks
  // every read against the keys the index key encoder produces.
  template <typename T>
  void checkTypedKeys() {
    SCOPED_TRACE(fmt::format("keyValueBytes={}", sizeof(T)));
    constexpr SortOrder kAsc{.ascending = true};
    constexpr SortOrder kDesc{.ascending = false};
    const std::vector<std::vector<SortOrder>> orders{
        {kAsc, kAsc, kAsc, kAsc},
        {kDesc, kDesc, kDesc, kDesc},
        {kAsc, kAsc, kDesc, kDesc}};
    struct Shape {
      uint32_t numColumns;
      uint32_t numRows;
    };
    // One row, one level, and several levels whose last column repeats so the
    // leaf row offsets are stored. In the four-column shape, level 2 has a few
    // hundred values, so both its child offsets and the leaf row offsets exceed
    // the 64 entries the reader keeps decoded and are read encoded.
    const std::vector<Shape> shapes{{3, 1}, {1, 200}, {3, 800}, {4, 2'000}};
    // Each column draws from a few values, including the type's extremes and
    // negative values, so parents have several children.
    const std::vector<T> pool{
        std::numeric_limits<T>::min(),
        static_cast<T>(-100),
        static_cast<T>(-1),
        0,
        1,
        static_cast<T>(42),
        static_cast<T>(std::numeric_limits<T>::max() / 2),
        std::numeric_limits<T>::max()};
    velox::test::VectorMaker vectorMaker{pool_.get()};
    std::mt19937 rng{11};
    for (const auto& order : orders) {
      for (const auto& shape : shapes) {
        SCOPED_TRACE(
            fmt::format(
                "columns={} rows={} lastAscending={}",
                shape.numColumns,
                shape.numRows,
                order.back().ascending));
        std::vector<std::vector<T>> rows(
            shape.numRows, std::vector<T>(shape.numColumns));
        for (auto& row : rows) {
          for (auto& value : row) {
            value = pool[rng() % pool.size()];
          }
        }
        std::sort(
            rows.begin(), rows.end(), [&](const auto& lhs, const auto& rhs) {
              for (uint32_t column = 0; column < shape.numColumns; ++column) {
                if (lhs[column] != rhs[column]) {
                  return order[column].ascending == (lhs[column] < rhs[column]);
                }
              }
              return false;
            });
        if (shape.numColumns == 4) {
          // Confirms the shape reaches the encoded offsets it is meant to
          // cover: more than 64 level-2 values and repeated complete keys.
          uint32_t numLevel2Values{1};
          uint32_t numKeys{1};
          for (size_t i = 1; i < rows.size(); ++i) {
            numLevel2Values +=
                std::equal(
                    rows[i].begin(), rows[i].begin() + 3, rows[i - 1].begin())
                ? 0
                : 1;
            numKeys += rows[i] == rows[i - 1] ? 0 : 1;
          }
          ASSERT_GT(numLevel2Values, 64);
          ASSERT_GT(numKeys, 64);
          ASSERT_LT(numKeys, rows.size());
        }
        std::vector<std::string> names;
        std::vector<velox::VectorPtr> children;
        for (uint32_t column = 0; column < shape.numColumns; ++column) {
          names.push_back(fmt::format("key{}", column));
          std::vector<T> values;
          values.reserve(rows.size());
          for (const auto& row : rows) {
            values.push_back(row[column]);
          }
          children.push_back(vectorMaker.flatVector<T>(values));
        }
        const auto input = vectorMaker.rowVector(names, children);
        const std::vector<SortOrder> sortOrders{
            order.begin(), order.begin() + shape.numColumns};

        const auto keyEncoder = createNimbleIndexKeyEncoder(
            names, asRowType(input->type()), sortOrders, pool_.get());
        std::vector<std::string_view> encodedKeys;
        std::vector<std::unique_ptr<char[]>> keyBuffers;
        keyEncoder->encode(input, encodedKeys, [&](size_t size) {
          return keyBuffers.emplace_back(std::make_unique<char[]>(size)).get();
        });
        const std::vector<std::string> expected{
            encodedKeys.begin(), encodedKeys.end()};

        checkReads(
            *buildInput(input, sortOrders, /*readFactors=*/{}), expected);
      }
    }
  }

  // Returns the keys that the flat index key encoder writes for the rows of
  // 'input', whose columns are all key columns.
  std::vector<std::string> flatKeys(
      const velox::RowVectorPtr& input,
      const std::vector<SortOrder>& sortOrders) {
    const auto keyEncoder = createNimbleIndexKeyEncoder(
        asRowType(input->type())->names(),
        asRowType(input->type()),
        sortOrders,
        pool_.get());
    std::vector<std::string_view> encodedKeys;
    std::vector<std::unique_ptr<char[]>> keyBuffers;
    keyEncoder->encode(input, encodedKeys, [&](size_t size) {
      return keyBuffers.emplace_back(std::make_unique<char[]>(size)).get();
    });
    return {encodedKeys.begin(), encodedKeys.end()};
  }

  // Returns a row vector of 'type' whose rows hold 'rows'.
  velox::RowVectorPtr makeMixedRows(
      const velox::RowTypePtr& type,
      const std::vector<MixedRow>& rows) {
    velox::test::VectorMaker vectorMaker{pool_.get()};
    std::vector<velox::VectorPtr> children;
    for (uint32_t column = 0; column < type->size(); ++column) {
      const auto& columnType = type->childAt(column);
      if (columnType->isVarchar() || columnType->isVarbinary()) {
        std::vector<std::string> values;
        values.reserve(rows.size());
        for (const auto& row : rows) {
          values.push_back(row.strings[column]);
        }
        children.push_back(vectorMaker.flatVector(values, columnType));
        continue;
      }
      const auto column64 = [&]() {
        std::vector<int64_t> values;
        values.reserve(rows.size());
        for (const auto& row : rows) {
          values.push_back(row.ints[column]);
        }
        return values;
      }();
      // BIGINT columns take the default.
      // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
      switch (columnType->kind()) {
        case velox::TypeKind::TINYINT:
          children.push_back(vectorMaker.flatVector<int8_t>(
              std::vector<int8_t>(column64.begin(), column64.end())));
          break;
        case velox::TypeKind::SMALLINT:
          children.push_back(vectorMaker.flatVector<int16_t>(
              std::vector<int16_t>(column64.begin(), column64.end())));
          break;
        case velox::TypeKind::INTEGER:
          children.push_back(vectorMaker.flatVector<int32_t>(
              std::vector<int32_t>(column64.begin(), column64.end())));
          break;
        default:
          children.push_back(vectorMaker.flatVector<int64_t>(column64));
          break;
      }
    }
    return vectorMaker.rowVector(type->names(), children);
  }

  // Returns 'numRows' rows of 'type' that draw each string from 'strings' and
  // each integer from a few small values, sorted by every column in its order
  // of 'sortOrders', strings bytewise.
  static std::vector<MixedRow> sortedMixedRows(
      const velox::RowTypePtr& type,
      const std::vector<SortOrder>& sortOrders,
      const std::vector<std::string>& strings,
      uint32_t numRows,
      std::mt19937& rng) {
    const std::vector<int64_t> ints{-3, 0, 1, 7, 100};
    std::vector<MixedRow> rows(numRows);
    for (auto& row : rows) {
      row.ints.resize(type->size());
      row.strings.resize(type->size());
      for (uint32_t column = 0; column < type->size(); ++column) {
        row.ints[column] = ints[rng() % ints.size()];
        row.strings[column] = strings[rng() % strings.size()];
      }
    }
    const auto isString = [&](uint32_t column) {
      return type->childAt(column)->isVarchar() ||
          type->childAt(column)->isVarbinary();
    };
    std::sort(rows.begin(), rows.end(), [&](const auto& lhs, const auto& rhs) {
      for (uint32_t column = 0; column < type->size(); ++column) {
        const auto comparison = isString(column)
            ? lhs.strings[column].compare(rhs.strings[column])
            : (lhs.ints[column] < rhs.ints[column]
                   ? -1
                   : (lhs.ints[column] > rhs.ints[column] ? 1 : 0));
        if (comparison != 0) {
          return sortOrders[column].ascending ? comparison < 0 : comparison > 0;
        }
      }
      return false;
    });
    return rows;
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_;
  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::string chunkData_;
  std::vector<std::unique_ptr<std::string>> builtChunks_;
  std::string_view built_;
  // Whether readers opened by buildInput() cache their encoding views.
  bool cacheEncodingViews_{false};
  // Defines the keys that the built chunks take and return.
  std::shared_ptr<const TrieKeyCodec> keyCodec_{nimbleKeyCodec()};
};

// Assembles chunks by hand. 'values0_', 'childOffsets_' and 'values1_' encode
// two BIGINT levels: values {1, 2}, where 1 owns child {5} and 2 owns children
// {6, 7}, so three distinct keys.
class TrieKeyReaderChunkTest : public TrieKeyReaderTest {
 protected:
  using LevelType = TrieKeyFormat::LevelType;

  void SetUp() override {
    TrieKeyReaderTest::SetUp();
    values0_ = encodeTrivial<uint64_t>({1, 2});
    childOffsets_ = encodeTrivial<uint32_t>({0, 1, 3});
    values1_ = encodeTrivial<uint64_t>({5, 6, 7});
  }

  // Encodes 'values' as one Trivial sequence.
  template <typename T>
  std::string encodeTrivial(const std::vector<T>& values) {
    return encode(values, EncodingType::Trivial);
  }

  // Encodes a Constant sequence of 'value' that claims 'rowCount' rows.
  template <typename T>
  std::string encodeConstant(T value, uint32_t rowCount) {
    auto data = encode(std::vector<T>{value}, EncodingType::Constant);
    setUint32(data, EncodingPrefix::kRowCountOffset, rowCount);
    return data;
  }

  // Encodes 'values' as one sequence of 'encodingType'.
  template <typename T>
  std::string encode(const std::vector<T>& values, EncodingType encodingType) {
    auto policy =
        ManualEncodingSelectionPolicyFactory{
            {{encodingType, 1.0}}, /*compressionOptions=*/std::nullopt}
            .createPolicy(TypeTraits<T>::dataType);
    Buffer buffer{*pool_};
    return std::string{EncodingFactory::encode<T>(
        std::unique_ptr<EncodingSelectionPolicy<T>>(
            static_cast<EncodingSelectionPolicy<T>*>(policy.release())),
        std::span<const T>{values},
        buffer)};
  }

  // Assembles a two-level chunk with 'levelCounts' values per level, whose
  // types are 'levelTypes', from encoded sequences. The levels are BIGINT by
  // default.
  static std::string makeChunk(
      uint32_t rowCount,
      const std::vector<std::string>& sequences,
      std::array<uint32_t, 2> levelCounts = {2, 3},
      std::array<LevelType, 2> levelTypes = {
          LevelType::kUint64,
          LevelType::kUint64}) {
    size_t size{
        TrieKeyFormat::kHeaderSize +
        levelCounts.size() * (sizeof(uint8_t) + sizeof(uint32_t))};
    for (const auto& sequence : sequences) {
      size += sizeof(uint32_t) + sequence.size();
    }
    std::string data(size, '\0');
    char* position = data.data();
    encoding::write<uint8_t>(TrieKeyFormat::kVersion, position);
    encoding::write<uint8_t>(levelCounts.size(), position);
    encoding::writeUint32(rowCount, position);
    for (const auto type : levelTypes) {
      encoding::write<uint8_t>(static_cast<uint8_t>(type), position);
    }
    for (const auto count : levelCounts) {
      encoding::writeUint32(count, position);
    }
    for (const auto& sequence : sequences) {
      encoding::writeString(sequence, position);
    }
    return data;
  }

  // Assembles a chunk whose string level 0, of 'levelType', holds 'strings',
  // and whose BIGINT level 1 holds values1_ under the parents as childOffsets_
  // does.
  std::string makeStringChunk(
      const std::string& strings,
      LevelType levelType = LevelType::kAscendingString) const {
    return makeChunk(
        3,
        {strings, childOffsets_, values1_},
        {2, 3},
        {levelType, LevelType::kUint64});
  }

  // Returns Nimble's key of the string 'value' and the BIGINT level 'level'.
  static std::string makeStringKey(std::string_view value, uint64_t level) {
    return '\0' + std::string{value} + '\0' + makeKey({level});
  }

  // Checks get(), materialize(), batched cursor reads from every row, and the
  // three forms of seek() of 'reader' against 'expected', the sorted keys of
  // its rows. Seeks the keys of the rows and 'absentKeys', which no row has.
  static void checkStringReads(
      const TrieKeyReader& reader,
      const std::vector<std::string>& expected,
      const std::vector<std::string>& absentKeys) {
    ASSERT_TRUE(std::is_sorted(expected.begin(), expected.end()));
    const auto numRows = static_cast<uint32_t>(expected.size());
    ASSERT_EQ(reader.rowCount(), numRows);
    EXPECT_EQ(reader.materialize(0, numRows), expected);
    for (uint32_t row = 0; row < numRows; ++row) {
      SCOPED_TRACE(fmt::format("row {}", row));
      EXPECT_EQ(reader.get(row), expected[row]);
      for (const size_t maxKeys : {size_t{1}, size_t{2}, expected.size()}) {
        SCOPED_TRACE(fmt::format("maxKeys {}", maxKeys));
        EXPECT_EQ(
            readBatches(reader, row, maxKeys),
            std::vector<std::string>(expected.begin() + row, expected.end()));
      }
    }

    auto targets = expected;
    targets.insert(targets.end(), absentKeys.begin(), absentKeys.end());
    for (size_t i = 0; i < targets.size(); ++i) {
      SCOPED_TRACE(fmt::format("target {}", i));
      const auto& target = targets[i];
      const auto first = expectedSeek(expected, target, /*inclusive=*/true);
      const auto past = expectedSeek(expected, target, /*inclusive=*/false);
      EXPECT_EQ(reader.seek(target, /*inclusive=*/true), first);
      EXPECT_EQ(reader.seek(target, /*inclusive=*/false), past);
      const auto range = reader.seek(target);
      if (i < expected.size()) {
        EXPECT_EQ(
            range, RowRange(first.value_or(numRows), past.value_or(numRows)));
      } else {
        EXPECT_TRUE(range.empty());
      }
    }
  }

  // Returns Nimble's key of the descending string 'value', which holds no 00
  // or 01 byte: the bytes of the string and its terminator are inverted.
  static std::string makeDescendingStringKey(std::string_view value) {
    std::string key{'\0'};
    for (const char byte : value) {
      key.push_back(static_cast<char>(~byte));
    }
    key.push_back('\xff');
    return key;
  }

  std::string values0_;
  std::string childOffsets_;
  std::string values1_;
};

TEST_F(TrieKeyReaderTest, roundTripsFourColumnKeys) {
  const std::vector<std::vector<uint64_t>> columns{
      {32'188, 32'188, 32'188, 32'188, 32'188, 32'188},
      {1, 1, 1, 3, 3, 8},
      {10, 10, 20, 4, 4, 9},
      {7, 9, 1, 8, 11, 2},
  };
  const auto index = build(columns);
  const auto expected = packRows(columns);

  EXPECT_EQ(index->rowCount(), expected.size());
  EXPECT_EQ(index->materialize(0, expected.size()), expected);
  for (uint32_t row = 0; row < expected.size(); ++row) {
    SCOPED_TRACE(row);
    EXPECT_EQ(index->get(row), expected[row]);
    EXPECT_EQ(index->seek(expected[row], /*inclusive=*/true), row);
    // Past the last row there is nothing to return, which seek reports as
    // nullopt rather than rowCount.
    const auto next = index->seek(expected[row], /*inclusive=*/false);
    if (row + 1 == expected.size()) {
      EXPECT_EQ(next, std::nullopt);
    } else {
      EXPECT_EQ(next, row + 1);
    }
  }
}

// A reader takes and returns the keys of its codec, which the writer also
// used, and seeks a target that is no key of the index from where the codec
// places it.
TEST_F(TrieKeyReaderTest, readsAndSeeksTheKeysOfItsCodec) {
  keyCodec_ = std::make_shared<const RawKeyCodec>();
  const auto index = build({{7, 7, 7, 9}, {1, 1, 4, 2}});
  const auto rawKey = [](uint64_t first, uint64_t second) {
    std::string key;
    for (const auto value : {first, second}) {
      for (int shift = 56; shift >= 0; shift -= 8) {
        key.push_back(static_cast<char>(value >> shift));
      }
    }
    return key;
  };

  EXPECT_EQ(
      index->materialize(0, 4),
      (std::vector<std::string>{
          rawKey(7, 1), rawKey(7, 1), rawKey(7, 4), rawKey(9, 2)}));
  EXPECT_EQ(index->seek(rawKey(7, 4), /*inclusive=*/true), 2);
  EXPECT_EQ(index->seek(rawKey(7, 1), /*inclusive=*/false), 2);
  // A prefix starts at the first key at or after its padding with zeros.
  EXPECT_EQ(index->seek(rawKey(9, 0).substr(0, 8), /*inclusive=*/true), 3);
  // A longer target lands past the keys of its leading bytes.
  EXPECT_EQ(index->seek(rawKey(7, 1) + '\0', /*inclusive=*/true), 2);
  EXPECT_EQ(index->seek(rawKey(9, 2) + '\0', /*inclusive=*/true), std::nullopt);
  // Such a target matches no row.
  EXPECT_TRUE(index->seek(rawKey(7, 1) + '\0').empty());
}

// The unicorn/Figtable shape: one integer column whose values repeat, so each
// distinct key owns a run of rows rather than a single row.
TEST_F(TrieKeyReaderTest, bracketsDuplicateRunsForSingleColumnKey) {
  const std::vector<std::vector<uint64_t>> columns{
      {10, 10, 10, 20, 30, 30},
  };
  const auto index = build(columns);
  EXPECT_EQ(index->numLevels(), 1);
  EXPECT_EQ(index->rowCount(), 6);
  EXPECT_EQ(index->materialize(0, 6), packRows(columns));

  // seek(inclusive) lands on the run's first row; seek(exclusive) lands past
  // its last, so the pair brackets the whole run.
  const auto ten = makeKey({10});
  EXPECT_EQ(index->seek(ten, /*inclusive=*/true), 0);
  EXPECT_EQ(index->seek(ten, /*inclusive=*/false), 3);

  const auto thirty = makeKey({30});
  EXPECT_EQ(index->seek(thirty, /*inclusive=*/true), 4);
  EXPECT_EQ(index->seek(thirty, /*inclusive=*/false), std::nullopt);

  // A key between two runs resolves to the start of the following run.
  const auto fifteen = makeKey({15});
  EXPECT_EQ(index->seek(fifteen, /*inclusive=*/true), 3);
  EXPECT_EQ(index->seek(fifteen, /*inclusive=*/false), 3);

  EXPECT_EQ(index->seek(makeKey({5}), /*inclusive=*/true), 0);
  EXPECT_EQ(index->seek(makeKey({40}), /*inclusive=*/true), std::nullopt);

  // seek(value) returns the bracket of both seeks in one search.
  EXPECT_EQ(index->seek(ten), RowRange(0, 3));
  EXPECT_EQ(index->seek(thirty), RowRange(4, 6));
  EXPECT_TRUE(index->seek(fifteen).empty());
  EXPECT_TRUE(index->seek(makeKey({40})).empty());
}

TEST_F(TrieKeyReaderTest, duplicatesAcrossInnerColumns) {
  const std::vector<std::vector<uint64_t>> columns{
      {7, 7, 7, 9},
      {1, 1, 4, 2},
  };
  const auto index = build(columns);
  EXPECT_EQ(index->materialize(0, 4), packRows(columns));

  const auto sevenOne = makeKey({7, 1});
  EXPECT_EQ(index->seek(sevenOne, /*inclusive=*/true), 0);
  EXPECT_EQ(index->seek(sevenOne, /*inclusive=*/false), 2);
}

TEST_F(TrieKeyReaderTest, cursorWalksRowsFromStart) {
  const std::vector<std::vector<uint64_t>> columns{
      {7, 7, 7, 9},
      {1, 1, 4, 2},
  };
  const auto index = build(columns);
  const auto expected = packRows(columns);

  for (uint32_t startRow = 0; startRow < expected.size(); ++startRow) {
    SCOPED_TRACE(startRow);
    auto cursor = index->cursor(startRow);
    std::vector<std::string> walked;
    while (cursor->hasNext()) {
      walked.emplace_back(cursor->next());
    }
    EXPECT_EQ(
        walked,
        std::vector<std::string>(expected.begin() + startRow, expected.end()));
  }
}

// A batch of keys holds the keys that next() returns one by one. The rows
// repeat keys and change the values of every level, and a batch starts at
// each row.
TEST_F(TrieKeyReaderTest, cursorReadsKeysInBatches) {
  const std::vector<std::vector<uint64_t>> columns{
      {3, 3, 3, 3, 5, 5, 8, 8, 8},
      {1, 1, 2, 7, 4, 4, 2, 6, 9},
      {9, 9, 0, 1, 5, 5, 3, 3, 4},
  };
  const auto index = build(columns);
  const auto expected = packRows(columns);

  for (uint32_t startRow = 0; startRow < expected.size(); ++startRow) {
    for (const auto maxKeys : {size_t{1}, size_t{2}, size_t{4}, size_t{100}}) {
      SCOPED_TRACE(fmt::format("startRow {}, maxKeys {}", startRow, maxKeys));
      EXPECT_EQ(
          readBatches(*index, startRow, maxKeys),
          std::vector<std::string>(
              expected.begin() + startRow, expected.end()));
    }
  }
}

// readKeys() reads the values that a range of rows spans at each level, and
// their child offsets, with one read each. The middle level has more values
// than a level keeps decoded, so a long range reads many of its child offsets
// through their encoding, as it does those of the leaf.
TEST_F(TrieKeyReaderTest, readKeysOfLongRanges) {
  std::vector<std::vector<uint64_t>> columns(3);
  for (const uint64_t first : {2, 4, 6}) {
    for (uint64_t second = 0; second < 100; ++second) {
      for (uint64_t third = 0; third < 30; ++third) {
        // Every seventh key repeats, so the leaf row offsets are stored.
        const uint32_t numRows = third % 7 == 0 ? 2 : 1;
        for (uint32_t row = 0; row < numRows; ++row) {
          columns[0].push_back(first);
          columns[1].push_back(second);
          columns[2].push_back(third * 3);
        }
      }
    }
  }
  const auto index = build(columns);
  const auto expected = packRows(columns);
  const auto numKeys = static_cast<uint32_t>(expected.size());

  for (const auto& [startRow, numRows] :
       std::vector<std::pair<uint32_t, uint32_t>>{
           {0, numKeys}, {numKeys / 3, numKeys / 3}, {numKeys - 3, 3}}) {
    SCOPED_TRACE(fmt::format("startRow {}, numRows {}", startRow, numRows));
    std::vector<std::unique_ptr<char[]>> buffers;
    std::vector<std::string_view> keys;
    index->readKeys(startRow, numRows, keys, [&](size_t size) {
      return buffers.emplace_back(std::make_unique<char[]>(size)).get();
    });
    EXPECT_EQ(buffers.size(), 1);
    EXPECT_EQ(
        std::vector<std::string>(keys.begin(), keys.end()),
        std::vector<std::string>(
            expected.begin() + startRow,
            expected.begin() + startRow + numRows));
  }
}

TEST_F(TrieKeyReaderTest, readsLongRunsAndRepeatedKeys) {
  // Two parents with long ascending runs of children. Every fourth child
  // repeats, so the leaf row offsets are stored.
  std::vector<std::vector<uint64_t>> columns(2);
  for (const uint64_t parent : {3, 8}) {
    for (uint64_t child = 0; child < 300; ++child) {
      const uint32_t numRows = child % 4 == 0 ? 2 : 1;
      for (uint32_t row = 0; row < numRows; ++row) {
        columns[0].push_back(parent);
        columns[1].push_back(child * 10 + parent);
      }
    }
  }
  const auto index = build(columns);
  const auto expected = packRows(columns);
  checkReads(*index, expected);

  // Keys between and around stored keys resolve to the next stored key.
  for (const auto& probe :
       {makeKey({0, 0}),
        makeKey({3, 5}),
        makeKey({5, 0}),
        makeKey({8, 3'000}),
        makeKey({9, 0})}) {
    EXPECT_EQ(
        index->seek(probe, /*inclusive=*/true),
        expectedSeek(expected, probe, /*inclusive=*/true));
  }
}

TEST_F(TrieKeyReaderTest, readsEveryWidthAndSortOrder) {
  checkTypedKeys<int8_t>();
  checkTypedKeys<int16_t>();
  checkTypedKeys<int32_t>();
  checkTypedKeys<int64_t>();
}

// A string level reads and seeks the keys of the flat index key encoder
// wherever it lies among the levels, ascending or descending, among integral
// levels of either order. Its strings repeat under several parents and
// include the empty string, strings that hold the bytes 00, 01 and FF,
// prefixes of each other and strings longer than a StringView holds inline.
// Seeks of strings that no row holds start where the string would be: before,
// between and after the strings of the chunk, at a prefix, at a string
// followed by a zero byte, and at a string that only other parents hold. Seeks
// of a key followed by a byte start right after the key.
TEST_F(TrieKeyReaderTest, readsStringLevels) {
  using namespace std::string_literals;
  const std::vector<std::string> strings{
      ""s,
      "\0"s,
      "\x01"s,
      "a"s,
      "a\0"s,
      "a\x01"
      "b"s,
      "ab"s,
      "abc"s,
      "a string longer than twelve bytes"s,
      "zz"s,
      "\xff"s,
      "\xff\0"s};
  // Strings that only seek targets hold.
  const std::vector<std::string> absentStrings{
      "\0\0"s, "0"s, "ab\0"s, "abd"s, "b"s, "a string"s, "\xff\xff"s};
  struct TestParam {
    std::string name;
    velox::RowTypePtr type;
    uint32_t numRows;
    // Strings the rows draw from beyond 'strings', so that a level has more
    // values than the reader keeps child offsets decoded for.
    uint32_t numExtraStrings;

    std::string debugString() const {
      return fmt::format(
          "{}, {} rows, {} extra strings", name, numRows, numExtraStrings);
    }
  };
  const std::vector<TestParam> testSettings{
      {"string first",
       velox::ROW({{"s", velox::VARCHAR()}, {"i", velox::BIGINT()}}),
       300,
       0},
      {"string middle",
       velox::ROW(
           {{"i", velox::INTEGER()},
            {"s", velox::VARBINARY()},
            {"t", velox::SMALLINT()}}),
       2'000,
       100},
      {"string last",
       velox::ROW({{"i", velox::TINYINT()}, {"s", velox::VARCHAR()}}),
       200,
       0},
      {"two strings",
       velox::ROW({{"s", velox::VARCHAR()}, {"t", velox::VARCHAR()}}),
       500,
       0},
      {"one string", velox::ROW({{"s", velox::VARCHAR()}}), 50, 0},
      {"one row",
       velox::ROW({{"i", velox::BIGINT()}, {"s", velox::VARCHAR()}}),
       1,
       0},
  };
  // The sort order of the first column, and whether the others alternate.
  struct Orders {
    bool firstAscending;
    bool alternate;
  };
  std::mt19937 rng{7};
  for (const auto& testData : testSettings) {
    for (const auto& orders :
         {Orders{true, false},
          Orders{false, false},
          Orders{true, true},
          Orders{false, true}}) {
      const auto& type = testData.type;
      std::vector<SortOrder> sortOrders;
      // 'A' for each ascending column and 'D' for each descending one.
      std::string orderNames;
      for (uint32_t column = 0; column < type->size(); ++column) {
        const bool ascending =
            orders.firstAscending != (orders.alternate && column % 2 == 1);
        sortOrders.push_back(SortOrder{.ascending = ascending});
        orderNames.push_back(ascending ? 'A' : 'D');
      }
      SCOPED_TRACE(
          fmt::format("{}, orders {}", testData.debugString(), orderNames));
      auto rowStrings = strings;
      for (uint32_t i = 0; i < testData.numExtraStrings; ++i) {
        rowStrings.push_back(fmt::format("key{:03}", i));
      }
      const auto rows =
          sortedMixedRows(type, sortOrders, rowStrings, testData.numRows, rng);
      const auto input = makeMixedRows(type, rows);
      const auto expected = flatKeys(input, sortOrders);

      // Seek targets: sampled rows with one column replaced by each string,
      // or by integers present and absent.
      auto probeStrings = rowStrings;
      probeStrings.insert(
          probeStrings.end(), absentStrings.begin(), absentStrings.end());
      std::vector<MixedRow> probes;
      const auto stride = std::max<size_t>(1, rows.size() / 20);
      for (size_t row = 0; row < rows.size(); row += stride) {
        for (uint32_t column = 0; column < type->size(); ++column) {
          const auto& columnType = type->childAt(column);
          if (!columnType->isVarchar() && !columnType->isVarbinary()) {
            for (const int64_t value : {-4, 0, 2, 101}) {
              probes.push_back(rows[row]);
              probes.back().ints[column] = value;
            }
            continue;
          }
          for (const auto& probeString : probeStrings) {
            probes.push_back(rows[row]);
            probes.back().strings[column] = probeString;
          }
        }
      }
      auto probeKeys = flatKeys(makeMixedRows(type, probes), sortOrders);

      // Targets right after the keys of the rows and of the probes.
      for (size_t i = 0, numKeys = probeKeys.size(); i < numKeys; ++i) {
        probeKeys.push_back(probeKeys[i] + (i % 2 == 0 ? '\0' : '\x01'));
      }

      for (const bool cacheEncodingViews : {false, true}) {
        SCOPED_TRACE(fmt::format("cacheEncodingViews {}", cacheEncodingViews));
        cacheEncodingViews_ = cacheEncodingViews;
        const auto index = buildInput(input, sortOrders, /*readFactors=*/{});
        checkRowReads(*index, expected);
        for (const auto& probeKey : probeKeys) {
          checkSeeks(*index, expected, probeKey);
        }
      }
    }
  }
}

// A codec can keep strings as they are and find where they end in a target by
// itself. A seek lands where the bytes of the target sort among the keys: every
// prefix of a key, a key with a byte changed or with bytes after it, and random
// bytes.
TEST_F(TrieKeyReaderTest, seeksStringsThatTheCodecEnds) {
  keyCodec_ = std::make_shared<const RawStringKeyCodec>();
  std::mt19937 rng{17};
  const std::vector<char> stringBytes{'\x01', 'a', 'b', '\xff'};
  std::vector<std::string> distinctStrings;
  for (uint32_t i = 0; i < 300; ++i) {
    std::string string;
    for (uint32_t size = rng() % 20; size > 0; --size) {
      string.push_back(stringBytes[rng() % stringBytes.size()]);
    }
    distinctStrings.push_back(string + '\0');
  }
  struct TestParam {
    std::string name;
    velox::RowTypePtr type;
    uint32_t numRows;

    std::string debugString() const {
      return fmt::format("{}, {} rows", name, numRows);
    }
  };
  const std::vector<TestParam> testSettings{
      {"string", velox::ROW("s", velox::VARCHAR()), 100},
      {"string first",
       velox::ROW({{"s", velox::VARCHAR()}, {"i", velox::BIGINT()}}),
       400},
      {"string last",
       velox::ROW({{"i", velox::INTEGER()}, {"s", velox::VARBINARY()}}),
       400},
      {"string in the middle",
       velox::ROW(
           {{"i", velox::INTEGER()},
            {"s", velox::VARBINARY()},
            {"t", velox::SMALLINT()}}),
       1'000},
      {"two strings",
       velox::ROW({{"s", velox::VARCHAR()}, {"t", velox::VARCHAR()}}),
       400},
      {"strings around an integer",
       velox::ROW(
           {{"s", velox::VARCHAR()},
            {"i", velox::TINYINT()},
            {"t", velox::VARCHAR()}}),
       400},
      {"one row",
       velox::ROW({{"s", velox::VARCHAR()}, {"i", velox::BIGINT()}}),
       1},
  };
  // No integer ends in a zero byte, so no prefix of a key padded with zeros is
  // another key, which RawKeyCodec could not tell from it.
  const std::vector<int64_t> integers{-3, 1, 7, 100};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    const auto& type = testData.type;
    // Pairs of a key and its row, in the order of the keys.
    std::vector<std::pair<std::string, MixedRow>> keyedRows;
    for (uint32_t i = 0; i < testData.numRows; ++i) {
      MixedRow row{
          .ints = std::vector<int64_t>(type->size()),
          .strings = std::vector<std::string>(type->size())};
      std::vector<uint64_t> levels(type->size());
      std::vector<std::string_view> strings(type->size());
      std::vector<TrieKeyFormat::LevelType> levelTypes;
      for (uint32_t column = 0; column < type->size(); ++column) {
        const auto kind = type->childAt(column)->kind();
        levelTypes.push_back(
            TrieKeyFormat::levelTypeOf(kind, /*ascending=*/true).value());
        if (TrieKeyFormat::isStringLevel(levelTypes.back())) {
          row.strings[column] = distinctStrings[rng() % distinctStrings.size()];
          strings[column] = row.strings[column];
          continue;
        }
        row.ints[column] = integers[rng() % integers.size()];
        // Flips the sign bit of the value at the width of its column.
        const auto width = TrieKeyFormat::integerBytes(levelTypes.back());
        levels[column] = static_cast<uint64_t>(row.ints[column]) ^
            (uint64_t{1} << (8 * width - 1));
      }
      auto key = keyCodec_->encodeKey(levels, strings, levelTypes);
      keyedRows.emplace_back(std::move(key), std::move(row));
    }
    std::stable_sort(
        keyedRows.begin(),
        keyedRows.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
    std::vector<std::string> expected;
    std::vector<MixedRow> rows;
    expected.reserve(keyedRows.size());
    rows.reserve(keyedRows.size());
    for (auto& [key, row] : keyedRows) {
      expected.push_back(key);
      rows.push_back(std::move(row));
    }

    std::vector<std::string> targets{""};
    const auto stride = std::max<size_t>(1, expected.size() / 40);
    for (size_t row = 0; row < expected.size(); row += stride) {
      const auto& key = expected[row];
      for (size_t size = 0; size < key.size(); ++size) {
        targets.push_back(key.substr(0, size));
        for (const char byte : {'\0', 'a', '\xff'}) {
          auto& target = targets.emplace_back(key);
          target[size] = byte;
          targets.push_back(key.substr(0, size) + byte);
        }
      }
      for (const auto& suffix :
           {std::string(1, '\0'), std::string(1, '\xff'), key}) {
        targets.push_back(key + suffix);
      }
    }
    const std::vector<char> targetBytes{
        '\0', '\x01', 'a', 'b', '\x7f', '\x80', '\xff'};
    for (uint32_t i = 0; i < 1'000; ++i) {
      auto& target = targets.emplace_back();
      for (uint32_t size = rng() % 12; size > 0; --size) {
        target.push_back(targetBytes[rng() % targetBytes.size()]);
      }
    }

    const auto input = makeMixedRows(type, rows);
    for (const bool cacheEncodingViews : {false, true}) {
      SCOPED_TRACE(fmt::format("cacheEncodingViews {}", cacheEncodingViews));
      cacheEncodingViews_ = cacheEncodingViews;
      const auto index =
          buildInput(input, /*sortOrders=*/{}, /*readFactors=*/{});
      checkRowReads(*index, expected);
      for (const auto& target : targets) {
        SCOPED_TRACE(folly::hexlify(target));
        checkSeeks(*index, expected, target);
      }
    }
  }
}

// The size of a key, or of the keys of a batch, is the size of its allocation.
TEST_F(TrieKeyReaderTest, rejectsCodecsWithWrongKeySizes) {
  const std::vector<uint64_t> levels{0, 7};
  const std::vector<std::string_view> strings{"ab", ""};
  const std::vector<TrieKeyFormat::LevelType> levelTypes{
      TrieKeyFormat::LevelType::kAscendingString,
      TrieKeyFormat::LevelType::kUint8};
  std::string buffer;
  const KeyCursor::BufferAllocator bufferAllocator = [&](size_t size) {
    buffer.resize(size);
    return buffer.data();
  };
  std::vector<std::string_view> keys;
  keyCodec_ = std::make_shared<const RawStringKeyCodec>();
  EXPECT_EQ(keyCodec_->encodeKey(levels, strings, levelTypes), "ab\x07");
  keyCodec_->encodeKeys(levels, strings, levelTypes, bufferAllocator, keys);
  EXPECT_EQ(keys, std::vector<std::string_view>{"ab\x07"});

  keyCodec_ = std::make_shared<const WrongSizeStringKeyCodec>();
  NIMBLE_ASSERT_THROW(
      keyCodec_->encodeKey(levels, strings, levelTypes),
      "Trie key codec must write keys of the size that keySize() returns");
  NIMBLE_ASSERT_THROW(
      keyCodec_->encodeKeys(levels, strings, levelTypes, bufferAllocator, keys),
      "Trie key codec must write keys of the size that keySize() returns");

  // Two keys of 3 bytes each. The first one already ends outside of their
  // memory, so the codec writes no second one. The offsets add up to the right
  // size of both. The memory has room around it, so that the wrong positions
  // are valid pointers.
  constexpr size_t kPadding{8};
  const KeyCursor::BufferAllocator paddedAllocator = [&](size_t size) {
    buffer.resize(size + 2 * kPadding);
    return buffer.data() + kPadding;
  };
  const std::vector<uint64_t> levelsOfTwoKeys{0, 7, 0, 8};
  const std::vector<std::string_view> stringsOfTwoKeys{"ab", "", "cd", ""};
  for (const auto& offsets :
       std::vector<std::vector<int32_t>>{{-4, 4}, {4, -4}}) {
    SCOPED_TRACE(fmt::format("offset {}", offsets.front()));
    const auto codec = std::make_shared<const WrongEndStringKeyCodec>(offsets);
    keyCodec_ = codec;
    NIMBLE_ASSERT_THROW(
        keyCodec_->encodeKeys(
            levelsOfTwoKeys,
            stringsOfTwoKeys,
            levelTypes,
            paddedAllocator,
            keys),
        "Trie key codec must return the position after a key");
    EXPECT_EQ(codec->numKeys(), 1);
  }
}

// Keys without bytes need no memory.
TEST_F(TrieKeyReaderTest, encodesEmptyKeysWithoutAllocation) {
  keyCodec_ = std::make_shared<const RawStringKeyCodec>();
  const std::vector<TrieKeyFormat::LevelType> levelTypes{
      TrieKeyFormat::LevelType::kAscendingString};
  const KeyCursor::BufferAllocator bufferAllocator = [](size_t size) -> void* {
    ADD_FAILURE() << "Allocated " << size << " bytes";
    return nullptr;
  };
  std::vector<std::string_view> keys{"before"};
  keyCodec_->encodeKeys(
      std::vector<uint64_t>(2),
      std::vector<std::string_view>(2),
      levelTypes,
      bufferAllocator,
      keys);
  EXPECT_EQ(keys, (std::vector<std::string_view>{"before", "", ""}));
}

// A cursor encodes each batch of keys with one call of encodeKeys(), and the
// key encoder moves a bound past a key to the position that nextKey() gives.
TEST_F(TrieKeyReaderTest, usesTheBatchesAndTheNextKeysOfItsCodec) {
  const auto type = velox::ROW("s", velox::VARCHAR());
  const auto makeRows = [&](const std::vector<std::string>& strings) {
    std::vector<MixedRow> rows;
    rows.reserve(strings.size());
    for (const auto& string : strings) {
      rows.push_back({.ints = {0}, .strings = {string}});
    }
    return makeMixedRows(type, rows);
  };
  const std::vector<std::string> strings{"a", "b", "c", "d", "e"};

  const auto customCodec = std::make_shared<const CustomStringKeyCodec>();
  keyCodec_ = customCodec;
  const auto customIndex =
      buildInput(makeRows(strings), /*sortOrders=*/{}, /*readFactors=*/{});
  EXPECT_EQ(customCodec->numBatches(), 0);
  EXPECT_EQ(readBatches(*customIndex, /*startRow=*/0, /*maxKeys=*/2), strings);
  EXPECT_EQ(customCodec->numBatches(), 3);

  // Pairs of a codec and what its nextKey() adds to a key. The first has the
  // default nextKey().
  const std::vector<std::pair<std::shared_ptr<const TrieKeyCodec>, std::string>>
      codecs{
          {std::make_shared<const RawStringKeyCodec>(), std::string(1, '\0')},
          {customCodec, "!"},
      };
  for (const auto& [codec, suffix] : codecs) {
    keyCodec_ = codec;
    const auto index =
        buildInput(makeRows(strings), /*sortOrders=*/{}, /*readFactors=*/{});
    const TrieClusterIndexFactory factory{"test.raw_string_keys", codec};
    const auto encoder = factory.createKeyEncoder(
        type->names(), type, {SortOrder{.ascending = true}}, pool_.get());
    for (const bool lowerInclusive : {true, false}) {
      for (const bool upperInclusive : {true, false}) {
        SCOPED_TRACE(
            fmt::format(
                "suffix {}, lowerInclusive {}, upperInclusive {}",
                folly::hexlify(suffix),
                lowerInclusive,
                upperInclusive));
        velox::serializer::IndexBounds bounds;
        bounds.indexColumns = type->names();
        bounds.set(
            velox::serializer::IndexBound{makeRows({"b"}), lowerInclusive},
            velox::serializer::IndexBound{makeRows({"d"}), upperInclusive});
        const auto keys = encoder->encodeIndexBounds(bounds);
        ASSERT_EQ(keys.size(), 1);
        const auto lowerKey = keys[0].lowerKey.value();
        const auto upperKey = keys[0].upperKey.value();
        EXPECT_EQ(lowerKey, lowerInclusive ? "b" : "b" + suffix);
        EXPECT_EQ(upperKey, upperInclusive ? "d" + suffix : "d");
        // The first row of the range, and the first one after it.
        EXPECT_EQ(
            index->seek(lowerKey, /*inclusive=*/true), lowerInclusive ? 1 : 2);
        EXPECT_EQ(
            index->seek(upperKey, /*inclusive=*/true), upperInclusive ? 4 : 3);
      }
    }
  }
}

// A key encoder encodes each batch of rows alone, also after a larger one,
// whose strings it still has memory for.
TEST_F(TrieKeyReaderTest, encodesBatchesOfFewerRows) {
  const auto type = velox::ROW("s", velox::VARCHAR());
  const auto codec = std::make_shared<const CustomStringKeyCodec>();
  const TrieClusterIndexFactory factory{"test.raw_string_keys", codec};
  const auto encoder = factory.createKeyEncoder(
      type->names(), type, {SortOrder{.ascending = true}}, pool_.get());
  for (const auto& strings :
       {std::vector<std::string>{"a", "b", "c"},
        std::vector<std::string>{"d"},
        std::vector<std::string>{"e", "f"}}) {
    SCOPED_TRACE(strings.size());
    std::vector<MixedRow> rows;
    rows.reserve(strings.size());
    for (const auto& string : strings) {
      rows.push_back({.ints = {0}, .strings = {string}});
    }
    std::string buffer;
    std::vector<std::string_view> keys;
    encoder->encode(makeMixedRows(type, rows), keys, [&](size_t size) {
      buffer.resize(size);
      return buffer.data();
    });
    EXPECT_EQ(
        keys, (std::vector<std::string_view>{strings.begin(), strings.end()}));
  }
  EXPECT_EQ(codec->numBatches(), 3);
}

// The strings of a level take the smallest of Constant, Dictionary, Fsst and
// Trivial, whatever encodings the integer sequences are configured to take.
TEST_F(TrieKeyReaderTest, selectsStringLevelEncodings) {
  struct TestParam {
    std::string name;
    // Returns the string of a parent.
    std::function<std::string(int64_t)> stringOf;
    EncodingType expected;
  };
  const std::string longString(40, 's');
  for (const auto& testData : std::vector<TestParam>{
           {"one string",
            [&](auto /*parent*/) { return std::string{longString}; },
            EncodingType::Constant},
           {"strings that parents share",
            [&](auto parent) {
              return longString + std::to_string(parent % 3);
            },
            EncodingType::Dictionary},
           {"distinct strings that share substrings",
            [&](auto parent) { return longString + std::to_string(parent); },
            EncodingType::Fsst},
           {"few bytes",
            [](auto parent) { return std::to_string(parent); },
            EncodingType::Trivial},
       }) {
    SCOPED_TRACE(testData.name);
    std::vector<int64_t> parents(100);
    std::iota(parents.begin(), parents.end(), 0);
    std::vector<std::string> strings;
    strings.reserve(parents.size());
    for (const auto parent : parents) {
      strings.push_back(testData.stringOf(parent));
    }
    velox::test::VectorMaker vectorMaker{pool_.get()};
    const auto input = vectorMaker.rowVector(
        {"i", "s"},
        {vectorMaker.flatVector(parents), vectorMaker.flatVector(strings)});
    const std::vector<SortOrder> sortOrders(2, SortOrder{.ascending = true});
    const auto expected = flatKeys(input, sortOrders);
    for (const auto& readFactors :
         std::vector<std::vector<std::pair<EncodingType, float>>>{
             {}, {{EncodingType::FixedBitWidth, 1.0}}}) {
      const auto index = buildInput(input, sortOrders, readFactors);
      EXPECT_EQ(index->testingValuesEncodingType(1), testData.expected);
      checkRowReads(*index, expected);
    }
  }
}

// The chunk stores the type of each level, which tells an ascending string
// column from a descending one.
TEST_F(TrieKeyReaderTest, storesLevelTypes) {
  velox::test::VectorMaker vectorMaker{pool_.get()};
  const auto input = vectorMaker.rowVector(
      {"i", "s", "t"},
      {vectorMaker.flatVector<int64_t>({2, 1}),
       vectorMaker.flatVector<std::string>({"b", "a"}),
       vectorMaker.flatVector<std::string>({"a", "b"})});
  buildInput(
      input,
      {SortOrder{.ascending = false},
       SortOrder{.ascending = false},
       SortOrder{.ascending = true}},
      /*readFactors=*/{});
  EXPECT_EQ(
      built_.substr(TrieKeyFormat::kHeaderSize, 3),
      (std::string_view{"\x08\x80\x00", 3}));
}

TEST_F(TrieKeyReaderTest, seeksPartitionedEliasFanoSequences) {
  // Level 1 restarts below its previous value at each of three parents, so its
  // sequence is one long ascending run per parent.
  constexpr uint64_t kRowsPerParent{100};
  std::vector<std::vector<uint64_t>> columns(2);
  for (const uint64_t parent : {1, 4, 9}) {
    for (uint64_t row = 0; row < kRowsPerParent; ++row) {
      columns[0].push_back(parent);
      columns[1].push_back(parent * 7 + row * parent);
    }
  }
  const auto index = build(columns);
  ASSERT_EQ(
      index->testingValuesEncodingType(1), EncodingType::PartitionedEliasFano);
  const auto expected = packRows(columns);
  checkReads(*index, expected);
  for (const auto& probe :
       {makeKey({0, 0}),
        makeKey({1, 8}),
        makeKey({1, 1'000}),
        makeKey({4, 0}),
        makeKey({4, 30}),
        makeKey({9, 64}),
        makeKey({9, 10'000})}) {
    for (const bool inclusive : {true, false}) {
      EXPECT_EQ(
          index->seek(probe, inclusive),
          expectedSeek(expected, probe, inclusive));
    }
  }
}

TEST_F(TrieKeyReaderTest, picksPartitionedEliasFanoForLongRuns) {
  // The same number of ascending level-1 values, first in a few long runs and
  // then in many runs too short to partition.
  constexpr uint64_t kNumRows{600};
  for (const uint64_t rowsPerParent : {200, 4}) {
    SCOPED_TRACE(rowsPerParent);
    std::vector<std::vector<uint64_t>> columns(2);
    for (uint64_t row = 0; row < kNumRows; ++row) {
      columns[0].push_back(row / rowsPerParent);
      columns[1].push_back(1'000 + (row % rowsPerParent) * 37);
    }
    const auto index = build(columns);
    EXPECT_EQ(
        index->testingValuesEncodingType(1) ==
            EncodingType::PartitionedEliasFano,
        rowsPerParent == 200);
    EXPECT_EQ(index->materialize(0, kNumRows), packRows(columns));
  }
}

TEST_F(TrieKeyReaderTest, picksRleForRepeatedValuesByDefault) {
  // Each level-0 value has one child, and level 1 repeats each of its values
  // across 100 consecutive parents, as a version column below a unique key
  // does. Read factors without RLE leave the default candidates' choice.
  constexpr uint64_t kNumRows{1'000};
  std::vector<std::vector<uint64_t>> columns(2);
  for (uint64_t row = 0; row < kNumRows; ++row) {
    columns[0].push_back(row);
    columns[1].push_back(1'000'000'000'000 + row / 100);
  }
  const auto index = build(columns);
  EXPECT_EQ(index->testingValuesEncodingType(1), EncodingType::RLE);
  const auto expected = packRows(columns);
  checkReads(*index, expected);
  for (const auto& probe :
       {makeKey({0, 0}),
        makeKey({250, 1'000'000'000'002}),
        makeKey({250, 1'000'000'000'003}),
        makeKey({999, 1'000'000'000'009}),
        makeKey({1'000, 0})}) {
    for (const bool inclusive : {true, false}) {
      EXPECT_EQ(
          index->seek(probe, inclusive),
          expectedSeek(expected, probe, inclusive));
    }
  }
  EXPECT_NE(
      build(columns, {{EncodingType::FixedBitWidth, 1.0}})
          ->testingValuesEncodingType(1),
      EncodingType::RLE);
}

TEST_F(TrieKeyReaderTest, picksSequenceForArithmeticSequences) {
  // Each level-0 value has one child, so the child offsets above level 1 are
  // 0, 1, 2, ..., 100. Level 1 holds one value per parent, which grow by a
  // constant step only with 'arithmeticValues'.
  struct TestParam {
    bool arithmeticValues;

    std::string debugString() const {
      return arithmeticValues ? "arithmeticValues" : "squareValues";
    }
  };
  constexpr uint64_t kNumRows{100};
  for (const auto& testData : std::vector<TestParam>{{false}, {true}}) {
    SCOPED_TRACE(testData.debugString());
    std::vector<std::vector<uint64_t>> columns(2);
    for (uint64_t row = 0; row < kNumRows; ++row) {
      columns[0].push_back(row * row);
      columns[1].push_back(
          testData.arithmeticValues ? 5 + row * 7 : 3 * row * row + 1);
    }
    const auto index = build(columns);
    const auto encodings = builtSequenceEncodings();
    ASSERT_EQ(encodings.size(), 3);
    EXPECT_NE(encodings[0], EncodingType::Sequence);
    EXPECT_EQ(encodings[1], EncodingType::Sequence);
    EXPECT_EQ(
        encodings[2] == EncodingType::Sequence, testData.arithmeticValues);

    const auto expected = packRows(columns);
    checkReads(*index, expected);
    for (const auto& probe :
         {makeKey({0, 0}),
          makeKey({49, 0}),
          makeKey({49, 1'000}),
          makeKey({2'500, 0}),
          makeKey({9'801, 1'000'000})}) {
      for (const bool inclusive : {true, false}) {
        EXPECT_EQ(
            index->seek(probe, inclusive),
            expectedSeek(expected, probe, inclusive));
      }
    }
  }
}

TEST_F(TrieKeyReaderTest, encodesSequencesWithConfiguredReadFactors) {
  const std::vector<std::vector<uint64_t>> columns{
      {1, 1, 2, 3}, {10, 20, 30, 40}};
  for (const auto encoding :
       {EncodingType::Trivial, EncodingType::FixedBitWidth}) {
    SCOPED_TRACE(toString(encoding));
    const auto index = build(columns, {{encoding, 1.0}});
    for (uint32_t level = 0; level < 2; ++level) {
      EXPECT_EQ(index->testingValuesEncodingType(level), encoding);
    }
    EXPECT_EQ(index->materialize(0, 4), packRows(columns));
  }
}

TEST_F(TrieKeyReaderTest, configuredReadFactorsReplaceDefaults) {
  // Long ascending runs pick PartitionedEliasFano by default, which read
  // factors without it rule out.
  constexpr uint64_t kNumRows{600};
  std::vector<std::vector<uint64_t>> columns(2);
  for (uint64_t row = 0; row < kNumRows; ++row) {
    columns[0].push_back(row / 200);
    columns[1].push_back(1'000 + (row % 200) * 37);
  }
  EXPECT_EQ(
      build(columns)->testingValuesEncodingType(1),
      EncodingType::PartitionedEliasFano);
  const auto index = build(columns, {{EncodingType::FixedBitWidth, 1.0}});
  EXPECT_EQ(index->testingValuesEncodingType(1), EncodingType::FixedBitWidth);
  EXPECT_EQ(index->materialize(0, kNumRows), packRows(columns));
}

TEST_F(TrieKeyReaderTest, readFactorsOptIntoPolicyDefaults) {
  // Every parent owns the same three wide child values. The policy defaults
  // store them as a Dictionary, which the default candidates leave out.
  constexpr uint64_t kNumRows{3'000};
  std::vector<std::vector<uint64_t>> columns(2);
  for (uint64_t row = 0; row < kNumRows; ++row) {
    columns[0].push_back(row / 3);
    columns[1].push_back((row % 3 + 1) * 1'000'000'000'000);
  }
  EXPECT_NE(
      build(columns)->testingValuesEncodingType(1), EncodingType::Dictionary);
  const auto index = build(
      columns,
      ManualEncodingSelectionPolicyFactory::defaultEncodingReadFactors());
  EXPECT_EQ(index->testingValuesEncodingType(1), EncodingType::Dictionary);
  EXPECT_EQ(index->materialize(0, kNumRows), packRows(columns));
}

TEST_F(TrieKeyReaderTest, rejectsUnsupportedReadFactors) {
  NIMBLE_ASSERT_USER_THROW(
      build({{1, 2}}, {{EncodingType::Prefix, 1.0}}),
      "Trie key read factors name an encoding the selection does not support: Prefix");
}

TEST_F(TrieKeyReaderTest, cachesEncodingViewsOnRequest) {
  // A cached Varint view decodes its values from the pool, while an uncached
  // one reads them in place. Both read the same keys.
  constexpr uint32_t kNumRows{1'024};
  std::vector<std::vector<uint64_t>> columns(2);
  for (uint32_t row = 0; row < kNumRows; ++row) {
    columns[0].push_back(row / 8);
    columns[1].push_back(row % 8);
  }
  const auto expected = packRows(columns);

  cacheEncodingViews_ = false;
  const auto uncachedStart = pool_->usedBytes();
  const auto uncached = build(columns, {{EncodingType::Varint, 1.0}});
  const auto uncachedBytes = pool_->usedBytes() - uncachedStart;
  checkReads(*uncached, expected);

  cacheEncodingViews_ = true;
  const auto cachedStart = pool_->usedBytes();
  const auto cached = build(columns, {{EncodingType::Varint, 1.0}});
  const auto cachedBytes = pool_->usedBytes() - cachedStart;
  checkReads(*cached, expected);

  EXPECT_GT(cachedBytes, uncachedBytes);
}

TEST_F(TrieKeyReaderTest, rejectsMalformedInput) {
  EXPECT_THROW(build({{3, 1}}), NimbleUserError);

  std::vector<std::vector<uint64_t>> tooManyColumns(256, {1});
  NIMBLE_ASSERT_THROW(
      build(tooManyColumns), "Trie key chunks support at most 255 columns");

  const auto index = build({{1}});
  NIMBLE_ASSERT_THROW(
      index->seek("", /*inclusive=*/true),
      "TrieKeyReader requires a complete encoded key");
  auto nullKey = makeKey({1});
  nullKey.at(0) = 1;
  NIMBLE_ASSERT_THROW(
      index->seek(nullKey, /*inclusive=*/true),
      "TrieKeyReader requires non-null encoded key components");

  for (const uint8_t version : {uint8_t{0}, uint8_t{2}}) {
    SCOPED_TRACE(static_cast<uint32_t>(version));
    std::string unsupportedVersion{built_};
    unsupportedVersion.at(0) = static_cast<char>(version);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            unsupportedVersion,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "Unsupported TrieKeyReader format version");
  }
}

TEST_F(TrieKeyReaderTest, rejectsInvalidFormatMetadata) {
  build({{1, 2}, {3, 4}});
  const std::string validPayload{built_};
  constexpr size_t kLevelCountsOffset{
      TrieKeyFormat::kHeaderSize + 2 * sizeof(uint8_t)};

  {
    SCOPED_TRACE("truncated header");
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            std::string_view{validPayload}.substr(
                0, TrieKeyFormat::kHeaderSize - 1),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "Truncated TrieKeyReader metadata");
  }
  {
    SCOPED_TRACE("zero levels");
    auto malformed = validPayload;
    malformed.at(1) = 0;
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader needs a level");
  }
  {
    SCOPED_TRACE("zero rows");
    auto malformed = validPayload;
    setUint32(malformed, TrieKeyFormat::kRowCountOffset, 0);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader has no rows");
  }
  {
    SCOPED_TRACE("unsupported level type");
    auto malformed = validPayload;
    malformed.at(TrieKeyFormat::kHeaderSize) = 3;
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "Unsupported TrieKeyReader level type");
  }
  {
    SCOPED_TRACE("empty root level");
    auto malformed = validPayload;
    setUint32(malformed, kLevelCountsOffset, 0);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader root level has no values");
  }
  {
    SCOPED_TRACE("decreasing level counts");
    auto malformed = validPayload;
    setUint32(malformed, kLevelCountsOffset + sizeof(uint32_t), 1);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader level value counts must be non-decreasing");
  }
  {
    SCOPED_TRACE("trailing bytes");
    auto malformed = validPayload;
    malformed.push_back('\0');
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            malformed,
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader contains trailing data");
  }
}

// Nested encoding payload validation belongs to each encoding's tests. This
// mutates only the trie metadata that TrieKeyReader owns.
TEST_F(TrieKeyReaderChunkTest, readsAssembledChunk) {
  EXPECT_EQ(
      TrieKeyReader(
          makeChunk(3, {values0_, childOffsets_, values1_}),
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get())
          .materialize(0, 3),
      (std::vector<std::string>{
          makeKey({1, 5}), makeKey({2, 6}), makeKey({2, 7})}));
}

TEST_F(TrieKeyReaderChunkTest, readsAssembledStringChunk) {
  // The reader points into its chunk, which outlives it.
  const auto chunk =
      makeStringChunk(encodeTrivial<std::string_view>({"a", "b"}));
  const TrieKeyReader reader{
      chunk,
      /*cacheEncodingViews=*/false,
      keyCodec_,
      pool_.get()};
  EXPECT_EQ(
      reader.materialize(0, 3),
      (std::vector<std::string>{
          makeStringKey("a", 5),
          makeStringKey("b", 6),
          makeStringKey("b", 7)}));
  EXPECT_EQ(reader.testingValuesEncodingType(0), EncodingType::Trivial);
  EXPECT_EQ(reader.seek(makeStringKey("b", 7), /*inclusive=*/true), 2);
  // "ab" lies between the strings of the level.
  EXPECT_EQ(reader.seek(makeStringKey("ab", 0), /*inclusive=*/true), 1);
  EXPECT_EQ(
      reader.seek(makeStringKey("c", 0), /*inclusive=*/true), std::nullopt);
}

// The keys of strings that hold the escaped bytes 00 and 01, and of the empty
// string, are those of Velox's key encoding, which seeks take.
TEST_F(TrieKeyReaderChunkTest, readsEscapedStrings) {
  using namespace std::string_literals;
  const std::vector<std::string> strings{
      ""s, "\0"s, "\0\x01"s, "\x01"s, "a"s, "a\0b"s, "a\x01"s, "b"s};
  const auto numRows = static_cast<uint32_t>(strings.size());
  std::vector<uint32_t> childOffsets(numRows + 1);
  std::iota(childOffsets.begin(), childOffsets.end(), 0);
  // The level of a BIGINT holds its value with the sign bit flipped.
  const std::vector<uint64_t> levels(numRows, uint64_t{1} << 63 | 7);
  const auto chunk = makeChunk(
      numRows,
      {encodeTrivial(
           std::vector<std::string_view>(strings.begin(), strings.end())),
       encodeTrivial(childOffsets),
       encodeTrivial(levels)},
      {numRows, numRows},
      {LevelType::kAscendingString, LevelType::kUint64});
  const TrieKeyReader reader{
      chunk,
      /*cacheEncodingViews=*/false,
      keyCodec_,
      pool_.get()};

  const auto keysOf = [&](const std::vector<std::string>& values,
                          int64_t level) {
    velox::test::VectorMaker vectorMaker{pool_.get()};
    return flatKeys(
        vectorMaker.rowVector(
            {"s", "i"},
            {vectorMaker.flatVector(values, velox::VARBINARY()),
             vectorMaker.flatVector(
                 std::vector<int64_t>(values.size(), level))}),
        {SortOrder{.ascending = true}, SortOrder{.ascending = true}});
  };
  const auto expected = keysOf(strings, 7);
  // Pins the escapes, so that the encoder and the reader cannot drift together.
  EXPECT_EQ(
      expected[5].substr(0, 6),
      "\0"
      "a"
      "\x01\0"
      "b"
      "\0"s);

  auto absentKeys = keysOf(
      {"\0\0"s, "\0\x01\0"s, "\x01\x01"s, "a\0"s, "a\0c"s, "a\x01\0"s, "c"s},
      7);
  // The strings of the rows with another BIGINT.
  for (const int64_t level : {6, 8}) {
    const auto keys = keysOf(strings, level);
    absentKeys.insert(absentKeys.end(), keys.begin(), keys.end());
  }
  checkStringReads(reader, expected, absentKeys);
}

// A string level below another level holds a run of strings per parent, and a
// seek ends within the run of its parent. The runs of a level are not in order
// together, so a Dictionary, which numbers its strings by first occurrence,
// gives "b" of the first run a smaller index than "a" of the second. The runs
// of a descending level descend.
TEST_F(TrieKeyReaderChunkTest, readsNestedStringLevel) {
  // FSST falls back to Trivial unless it takes less, so the strings are long
  // and repeat a byte.
  const std::string prefix(100, 'p');
  for (const auto encodingType :
       {EncodingType::Trivial, EncodingType::Dictionary, EncodingType::Fsst}) {
    for (const bool ascending : {true, false}) {
      SCOPED_TRACE(
          fmt::format("{}, ascending {}", toString(encodingType), ascending));
      const auto key = [&](uint64_t level, std::string_view suffix) {
        const auto string = prefix + std::string{suffix};
        return makeKey({level}) +
            (ascending ? '\0' + string + '\0'
                       : makeDescendingStringKey(string));
      };
      // 1 owns "b", and 2 owns "a" and "c".
      const std::vector<std::string> strings = ascending
          ? std::vector<std::string>{prefix + "b", prefix + "a", prefix + "c"}
          : std::vector<std::string>{prefix + "b", prefix + "c", prefix + "a"};
      const auto chunk = makeChunk(
          3,
          {values0_,
           childOffsets_,
           encode(
               std::vector<std::string_view>(strings.begin(), strings.end()),
               encodingType)},
          {2, 3},
          {LevelType::kUint64,
           ascending ? LevelType::kAscendingString
                     : LevelType::kDescendingString});
      const TrieKeyReader reader{
          chunk, /*cacheEncodingViews=*/false, keyCodec_, pool_.get()};
      ASSERT_EQ(reader.testingValuesEncodingType(1), encodingType);
      checkStringReads(
          reader,
          ascending
              ? std::vector<std::string>{key(1, "b"), key(2, "a"), key(2, "c")}
              : std::vector<std::string>{key(1, "b"), key(2, "c"), key(2, "a")},
          {
              // Another parent owns the string.
              key(1, "a"),
              key(1, "c"),
              key(2, "b"),
              // No parent owns the string.
              key(1, ""),
              key(1, "aa"),
              key(1, "bb"),
              key(1, "d"),
              key(2, "aa"),
              key(2, "bb"),
              key(2, "d"),
              // No level 0 value matches.
              key(0, "b"),
              key(3, "a"),
          });
    }
  }
}

TEST_F(TrieKeyReaderChunkTest, readsTwoStringLevels) {
  // "a" owns "x", and "b" owns "" and "x".
  const auto chunk = makeChunk(
      3,
      {encodeTrivial<std::string_view>({"a", "b"}),
       childOffsets_,
       encodeTrivial<std::string_view>({"x", "", "x"})},
      {2, 3},
      {LevelType::kAscendingString, LevelType::kAscendingString});
  const TrieKeyReader reader{
      chunk,
      /*cacheEncodingViews=*/false,
      keyCodec_,
      pool_.get()};
  const auto key = [](std::string_view first, std::string_view second) {
    return '\0' + std::string{first} + '\0' + '\0' + std::string{second} + '\0';
  };
  checkStringReads(
      reader,
      {key("a", "x"), key("b", ""), key("b", "x")},
      {
          // Level 0 lacks "aa", whatever level 1 holds.
          key("aa", ""),
          key("aa", "x"),
          key("", "x"),
          key("c", ""),
          key("a", ""),
          key("a", "w"),
          key("a", "y"),
          key("b", "w"),
          key("b", "y"),
      });
}

TEST_F(TrieKeyReaderChunkTest, rejectsMalformedStringTargets) {
  using namespace std::string_literals;
  const auto chunk =
      makeStringChunk(encodeTrivial<std::string_view>({"a", "b"}));
  const TrieKeyReader reader{
      chunk,
      /*cacheEncodingViews=*/false,
      keyCodec_,
      pool_.get()};
  struct TestParam {
    std::string name;
    std::string target;
  };
  for (const auto& testData : std::vector<TestParam>{
           {"empty", ""},
           {"no level after the string", "\0a\0"s},
           {"truncated integral level", makeStringKey("a", 5).substr(0, 8)},
       }) {
    SCOPED_TRACE(testData.name);
    const std::string message{"TrieKeyReader requires a complete encoded key."};
    NIMBLE_ASSERT_THROW(
        reader.seek(testData.target, /*inclusive=*/true), message);
    NIMBLE_ASSERT_THROW(reader.seek(testData.target), message);
  }

  // Velox's key encoding rejects a string that it did not write.
  const auto unterminated = "\0a"s;
  VELOX_ASSERT_THROW(
      reader.seek(unterminated, /*inclusive=*/true),
      "Malformed encoded key: unexpected end of key");
  VELOX_ASSERT_THROW(
      reader.seek(unterminated),
      "Malformed encoded key: unexpected end of key");
  const auto badEscape = "\0\x01\x02\0"s + makeKey({5});
  VELOX_ASSERT_THROW(
      reader.seek(badEscape, /*inclusive=*/true),
      "Malformed encoded key: invalid escaped string byte");
  VELOX_ASSERT_THROW(
      reader.seek(badEscape),
      "Malformed encoded key: invalid escaped string byte");
}

// A codec without the string overloads throws at the first read of a key.
TEST_F(TrieKeyReaderChunkTest, rejectsCodecWithoutStringLevels) {
  const auto chunk =
      makeStringChunk(encodeTrivial<std::string_view>({"a", "b"}));
  const TrieKeyReader reader{
      chunk,
      /*cacheEncodingViews=*/false,
      std::make_shared<const RawKeyCodec>(),
      pool_.get()};
  const std::string message{"Trie key codec does not support string levels."};
  NIMBLE_ASSERT_THROW(reader.get(0), message);
  NIMBLE_ASSERT_THROW(reader.materialize(0, 1), message);
  NIMBLE_ASSERT_THROW(reader.seek(makeStringKey("a", 5)), message);
  NIMBLE_ASSERT_THROW(
      reader.seek(makeStringKey("a", 5), /*inclusive=*/true), message);
}

// The strings of a descending level descend in the chunk.
TEST_F(TrieKeyReaderChunkTest, readsAssembledDescendingStringChunk) {
  const auto chunk = makeStringChunk(
      encodeTrivial<std::string_view>({"b", "a"}),
      LevelType::kDescendingString);
  const TrieKeyReader reader{
      chunk, /*cacheEncodingViews=*/false, keyCodec_, pool_.get()};
  const auto key = [](std::string_view value, uint64_t level) {
    return makeDescendingStringKey(value) + makeKey({level});
  };
  EXPECT_EQ(
      reader.materialize(0, 3),
      (std::vector<std::string>{key("b", 5), key("a", 6), key("a", 7)}));
  EXPECT_EQ(reader.seek(key("a", 7), /*inclusive=*/true), 2);
  // "ab" lies between the strings of the level, after "b" in descending order.
  EXPECT_EQ(reader.seek(key("ab", 0), /*inclusive=*/true), 1);
  EXPECT_EQ(reader.seek(key("c", 0), /*inclusive=*/true), 0);
  EXPECT_EQ(reader.seek(key("", 0), /*inclusive=*/true), std::nullopt);
}

TEST_F(TrieKeyReaderChunkTest, rejectsInvalidStringLevels) {
  {
    SCOPED_TRACE("values of another type");
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeStringChunk(encodeTrivial<uint64_t>({1, 2})),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader child physical type does not match its level.");
  }
  {
    SCOPED_TRACE("another number of values");
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeStringChunk(encodeTrivial<std::string_view>({"a", "b", "c"})),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader child row count does not match its directory.");
  }
  {
    SCOPED_TRACE("no values");
    auto strings = encodeTrivial<std::string_view>({"a", "b"});
    setUint32(strings, EncodingPrefix::kRowCountOffset, 0);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeStringChunk(strings),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "TrieKeyReader child row count does not match its directory.");
  }
  {
    SCOPED_TRACE("no sequence");
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeStringChunk(""),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        "Truncated TrieKeyReader sequence");
  }
}

// Mutates only the trie metadata that TrieKeyReader owns: a chunk with a string
// level either reads consistently or fails with a file error.
TEST_F(TrieKeyReaderChunkTest, mutatedStringMetadataPreservesReaderContract) {
  const std::string valid{
      makeStringChunk(encodeTrivial<std::string_view>({"a", "b"}))};
  // The header, and the width and the value count of both levels.
  constexpr size_t kMetadataSize{
      TrieKeyFormat::kHeaderSize + 2 * (sizeof(uint8_t) + sizeof(uint32_t))};
  std::mt19937 random{42};
  uint32_t numAccepted{0};
  uint32_t numRejected{0};
  for (uint32_t iteration = 0; iteration < 256; ++iteration) {
    SCOPED_TRACE(iteration);
    auto mutated = valid;
    if (iteration > 0 && iteration % 4 == 0) {
      mutated.resize(random() % valid.size());
    } else if (iteration > 0) {
      auto& byte = mutated.at(random() % kMetadataSize);
      byte = static_cast<char>(
          static_cast<uint8_t>(byte) ^
          static_cast<uint8_t>(1 + random() % 255));
    }
    try {
      const TrieKeyReader reader{
          mutated,
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()};
      const auto keys = reader.materialize(0, reader.rowCount());
      std::vector<std::string> cursorKeys;
      cursorKeys.reserve(keys.size());
      for (const auto cursor = reader.cursor(0); cursor->hasNext();) {
        cursorKeys.emplace_back(cursor->next());
      }
      EXPECT_EQ(cursorKeys, keys);
      ++numAccepted;
    } catch (const NimbleException&) {
      ++numRejected;
    }
  }
  EXPECT_GT(numAccepted, 0);
  EXPECT_GT(numRejected, 0);
}

TEST_F(TrieKeyReaderChunkTest, rejectsInvalidChildOffsets) {
  for (const auto& [name, offsets, message] : {
           std::tuple{
               "nonzero start",
               std::vector<uint32_t>{1, 2, 3},
               "offsets must start at zero: child offsets."},
           std::tuple{
               "empty range",
               std::vector<uint32_t>{0, 3, 3},
               "offsets contain an empty range: child offsets."},
           std::tuple{
               "wrong end",
               std::vector<uint32_t>{0, 1, 2},
               "invalid final offset: child offsets."},
       }) {
    SCOPED_TRACE(name);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeChunk(
                3, {values0_, encodeTrivial<uint32_t>(offsets), values1_}),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        message);
  }
}

TEST_F(TrieKeyReaderChunkTest, rejectsCompactOffsetsWithHugeRowCount) {
  // A few bytes of Constant child offsets claim a billion rows. The open
  // rejects the final offset without decoding the others.
  constexpr uint32_t kNumValues{1'000'000'000};
  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          makeChunk(
              kNumValues,
              {encodeConstant<uint64_t>(1, kNumValues),
               encodeConstant<uint32_t>(0, kNumValues + 1),
               encodeConstant<uint64_t>(5, kNumValues)},
              {kNumValues, kNumValues}),
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "invalid final offset: child offsets.");
  EXPECT_LT(pool_->peakBytes(), 16 << 20);
}

TEST_F(TrieKeyReaderChunkTest, rejectsCorruptEncodedOffsetsOnRead) {
  // A level of 100 values, each with two children, has more child offsets than
  // a level keeps decoded, so the open checks only the first and the last, and
  // the reads that use an offset check it.
  constexpr uint32_t kNumParents{100};
  std::vector<uint64_t> parents(kNumParents);
  std::iota(parents.begin(), parents.end(), 0);
  std::vector<uint64_t> children(2 * kNumParents);
  for (uint32_t i = 0; i < children.size(); ++i) {
    children[i] = i % 2;
  }
  struct TestParam {
    std::string name;
    uint32_t corruptOffset;
    std::string debugString() const {
      return fmt::format("{}, offset 50 is {}", name, corruptOffset);
    }
  };
  for (const auto& testData : std::vector<TestParam>{
           {"empty range", 98}, {"decreasing", 90}, {"past the end", 201}}) {
    SCOPED_TRACE(testData.debugString());
    std::vector<uint32_t> offsets(kNumParents + 1);
    for (uint32_t i = 0; i <= kNumParents; ++i) {
      offsets[i] = 2 * i;
    }
    offsets[50] = testData.corruptOffset;
    const auto chunk = makeChunk(
        children.size(),
        {encodeTrivial<uint64_t>(parents),
         encodeTrivial<uint32_t>(offsets),
         encodeTrivial<uint64_t>(children)},
        {kNumParents, static_cast<uint32_t>(children.size())});
    const TrieKeyReader reader{
        chunk,
        /*cacheEncodingViews=*/false,
        keyCodec_,
        pool_.get()};
    // Keys away from the corrupt offset still read.
    EXPECT_EQ(reader.seek(makeKey({10, 1}), /*inclusive=*/true), 21);
    EXPECT_EQ(reader.get(21), makeKey({10, 1}));
    NIMBLE_ASSERT_FILE_THROW(
        reader.seek(
            makeKey({49, 0}),
            /*inclusive=*/true),
        "TrieKeyReader child offset");
    // A scan reads the child offsets that its rows span together.
    std::vector<std::unique_ptr<char[]>> buffers;
    std::vector<std::string_view> keys;
    NIMBLE_ASSERT_FILE_THROW(
        reader.readKeys(
            0,
            children.size(),
            keys,
            [&](size_t size) {
              return buffers.emplace_back(std::make_unique<char[]>(size)).get();
            }),
        "TrieKeyReader child offset");
  }
}

TEST_F(TrieKeyReaderChunkTest, rejectsInvalidLeafRowOffsets) {
  // Four rows over three distinct keys.
  for (const auto& [name, offsets, message] : {
           std::tuple{
               "nonzero start",
               std::vector<uint32_t>{1, 2, 3, 4},
               "offsets must start at zero: leaf row offsets."},
           std::tuple{
               "empty range",
               std::vector<uint32_t>{0, 2, 2, 4},
               "offsets contain an empty range: leaf row offsets."},
           std::tuple{
               "wrong end",
               std::vector<uint32_t>{0, 1, 2, 3},
               "invalid final offset: leaf row offsets."},
       }) {
    SCOPED_TRACE(name);
    NIMBLE_ASSERT_FILE_THROW(
        TrieKeyReader(
            makeChunk(
                4,
                {values0_,
                 childOffsets_,
                 values1_,
                 encodeTrivial<uint32_t>(offsets)}),
            /*cacheEncodingViews=*/false,
            keyCodec_,
            pool_.get()),
        message);
  }
}

TEST_F(TrieKeyReaderChunkTest, rejectsMissingLeafRowOffsets) {
  // Four rows over three distinct keys need leaf row offsets.
  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          makeChunk(4, {values0_, childOffsets_, values1_}),
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "Truncated TrieKeyReader metadata.");
}

TEST_F(TrieKeyReaderChunkTest, rejectsWrongPhysicalType) {
  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          makeChunk(
              3, {values0_, childOffsets_, encodeTrivial<uint32_t>({5, 6, 7})}),
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "TrieKeyReader child physical type does not match its level.");
}

TEST_F(TrieKeyReaderChunkTest, rejectsWrongRowCount) {
  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          makeChunk(
              3,
              {values0_, childOffsets_, encodeTrivial<uint64_t>({5, 6, 7, 8})}),
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "TrieKeyReader child row count does not match its directory.");
}

TEST_F(TrieKeyReaderTest, mutatedMetadataPreservesReaderContract) {
  std::vector<uint64_t> values(64);
  for (uint32_t row = 0; row < values.size(); ++row) {
    values[row] = row * 3;
  }
  build({values});
  const std::string validPayload{built_};
  constexpr size_t kSequenceSizeOffset{
      TrieKeyFormat::kHeaderSize + sizeof(uint8_t) + sizeof(uint32_t)};
  constexpr size_t kSequenceDataOffset{kSequenceSizeOffset + sizeof(uint32_t)};
  std::mt19937 random{42};
  uint32_t numAccepted{0};
  uint32_t numRejected{0};

  for (uint32_t iteration = 0; iteration < 64; ++iteration) {
    SCOPED_TRACE(iteration);
    auto mutated = validPayload;
    if (iteration > 0 && iteration % 4 == 0) {
      mutated.resize(random() % (kSequenceDataOffset + 1));
    } else if (iteration > 0) {
      const auto numMutations = 1 + random() % 4;
      for (uint32_t mutation = 0; mutation < numMutations; ++mutation) {
        const auto offset = TrieKeyFormat::kHeaderSize +
            random() % (kSequenceSizeOffset - TrieKeyFormat::kHeaderSize);
        const auto mask = static_cast<uint8_t>(1 + random() % 255);
        mutated.at(offset) =
            static_cast<char>(static_cast<uint8_t>(mutated.at(offset)) ^ mask);
      }
    }

    try {
      TrieKeyReader reader{
          mutated,
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()};
      const auto materialized = reader.materialize(0, reader.rowCount());
      std::vector<std::string> cursorValues;
      auto cursor = reader.cursor(0);
      while (cursor->hasNext()) {
        cursorValues.emplace_back(cursor->next());
      }
      EXPECT_EQ(cursorValues, materialized);
      ++numAccepted;
    } catch (const NimbleException&) {
      ++numRejected;
    }
  }

  EXPECT_GT(numAccepted, 0);
  EXPECT_GT(numRejected, 0);
}

TEST_F(TrieKeyReaderTest, rejectsTruncatedMetadataBeforeAllocation) {
  build({{1, 2}, {3, 4}});
  std::string malformed{built_};
  constexpr size_t kLevelCountsOffset{
      TrieKeyFormat::kHeaderSize + 2 * sizeof(uint8_t)};
  constexpr uint32_t kOversizedCount{1'000'000'000};
  std::memcpy(
      malformed.data() + TrieKeyFormat::kRowCountOffset,
      &kOversizedCount,
      sizeof(kOversizedCount));
  std::memcpy(
      malformed.data() + kLevelCountsOffset,
      &kOversizedCount,
      sizeof(kOversizedCount));
  std::memcpy(
      malformed.data() + kLevelCountsOffset + sizeof(uint32_t),
      &kOversizedCount,
      sizeof(kOversizedCount));

  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          malformed,
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "TrieKeyReader child row count does not match its directory");
}

TEST_F(TrieKeyReaderTest, rejectsEmptySequence) {
  build({{1}});
  std::string malformed{built_};
  constexpr size_t kSequenceSizeOffset{
      TrieKeyFormat::kHeaderSize + sizeof(uint8_t) + sizeof(uint32_t)};
  const uint32_t emptySequenceSize{0};
  std::memcpy(
      malformed.data() + kSequenceSizeOffset,
      &emptySequenceSize,
      sizeof(emptySequenceSize));

  NIMBLE_ASSERT_THROW(
      TrieKeyReader(
          malformed,
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "Truncated TrieKeyReader sequence");
}

TEST_F(TrieKeyReaderTest, rejectsLevelValueCountOverflow) {
  build({{1, 2}, {3, 4}});
  std::string malformed{built_};
  constexpr size_t kLevelCountsOffset{
      TrieKeyFormat::kHeaderSize + 2 * sizeof(uint8_t)};
  constexpr auto kMaxCount = std::numeric_limits<uint32_t>::max();
  setUint32(malformed, TrieKeyFormat::kRowCountOffset, kMaxCount);
  setUint32(malformed, kLevelCountsOffset + sizeof(uint32_t), kMaxCount);

  NIMBLE_ASSERT_FILE_THROW(
      TrieKeyReader(
          malformed,
          /*cacheEncodingViews=*/false,
          keyCodec_,
          pool_.get()),
      "TrieKeyReader level value count is too large.");
}

} // namespace
} // namespace facebook::nimble::index
