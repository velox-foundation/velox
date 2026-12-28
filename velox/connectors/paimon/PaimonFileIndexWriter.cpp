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
#include "velox/connectors/paimon/PaimonFileIndexWriter.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <folly/container/F14Map.h>

#include "velox/buffer/Buffer.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/XxHashInline.h"
#include "velox/connectors/paimon/PaimonBloomFilter64.h"
#include "velox/connectors/paimon/PaimonHashMap.h"
#include "velox/connectors/paimon/PaimonJava.h"
#include "velox/connectors/paimon/PaimonRoaringBitmap.h"
#include "velox/connectors/paimon/aggregate/PaimonValues.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::connector::paimon {
namespace {

using FileIndex = PaimonInsertTableHandle::WriteOptions::FileIndex;

// Row of a value that ColumnIndex::add() takes as a null. Only the rows of the
// values of a map key have it: PaimonFileIndexWriter::add() gives it to a null
// map and to a map without the key, where Paimon Java's MapFileIndexMaintainer
// writes a null.
constexpr vector_size_t kNullRow{-1};

// Returns the value that Paimon Java's file indexes take of a timestamp of
// Paimon precision 'precision': its milliseconds up to precision 3, and its
// microseconds above.
int64_t timestampValue(const Timestamp& timestamp, int32_t precision) {
  return precision <= 3 ? timestamp.toMillis() : timestamp.toMicros();
}

// Class of the values that Paimon Java's bitmap index keys bitmaps by, which
// its value mapper makes of a value of each type.
enum class JavaKind {
  kBoolean,
  kByte,
  kShort,
  kInt,
  kLong,
  kFloat,
  kDouble,
  kString,
};

JavaKind javaKind(TypeKind kind) {
  switch (kind) {
    case TypeKind::BOOLEAN:
      return JavaKind::kBoolean;
    case TypeKind::TINYINT:
      return JavaKind::kByte;
    case TypeKind::SMALLINT:
      return JavaKind::kShort;
    case TypeKind::INTEGER:
      return JavaKind::kInt;
    // Paimon Java keys timestamps by their milliseconds or microseconds.
    case TypeKind::BIGINT:
    case TypeKind::TIMESTAMP:
      return JavaKind::kLong;
    case TypeKind::REAL:
      return JavaKind::kFloat;
    case TypeKind::DOUBLE:
      return JavaKind::kDouble;
    case TypeKind::VARCHAR:
      return JavaKind::kString;
    default:
      VELOX_UNREACHABLE("Paimon bitmap indexes do not take: {}", kind);
  }
}

// Keys of a bitmap index, the distinct non-null values of its column as Java's
// boxed primitives or BinaryString in 'values', which Java keeps in a HashMap.
// Java tells none of them apart by identity, and all are Comparable.
class IndexKeys final : public PaimonHashMap::Keys {
 public:
  explicit IndexKeys(VectorPtr values) : values_(std::move(values)) {}

  bool isNull(int32_t /*key*/) const override {
    return false;
  }

  int32_t hashCode(int32_t key) const override {
    return aggregate::javaHashCode(*values_->type(), valueOf(key));
  }

  bool equals(int32_t left, int32_t right) const override {
    return aggregate::javaEquals(
        *values_->type(), valueOf(left), valueOf(right));
  }

  bool comparable() const override {
    return true;
  }

  int32_t compareTo(int32_t left, int32_t right) const override {
    return aggregate::compareValues(*values_, left, *values_, right);
  }

 private:
  aggregate::ValueRef valueOf(int32_t key) const {
    return {.vector = values_.get(), .index = key};
  }

  const VectorPtr values_;
};

} // namespace

class PaimonFileIndexWriter::BloomFilterIndex : public ColumnIndex {
 public:
  // Bloom filter of 'index' of values of 'type', of Paimon precision
  // 'timestampPrecision' for a TIMESTAMP. Paimon Java's BloomFilter64 sizes
  // the filter.
  BloomFilterIndex(
      const FileIndex& index,
      const Type& type,
      int32_t timestampPrecision,
      memory::MemoryPool* pool)
      : kind_(type.kind()),
        timestampPrecision_(timestampPrecision),
        numBits_(index.bloomFilterBits()),
        numHashFunctions_(index.bloomFilterHashFunctions()),
        bits_(
            AlignedBuffer::allocate<uint8_t>(numBits_ / 8, pool, uint8_t{0})) {
    VELOX_CHECK_GT(numBits_, 0);
  }

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    // FastHash: Thomas Wang's hash of integers, the bits of floating-point
    // numbers and timestamps, and XXH64 of strings and binaries.
    switch (kind_) {
      case TypeKind::TINYINT:
        addHashes<int8_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::SMALLINT:
        addHashes<int16_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::INTEGER:
        addHashes<int32_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::BIGINT:
        addHashes<int64_t>(values, rows, PaimonJava::longHash);
        break;
      case TypeKind::REAL:
        addHashes<float>(values, rows, [](float value) {
          return PaimonJava::longHash(PaimonJava::floatToIntBits(value));
        });
        break;
      case TypeKind::DOUBLE:
        addHashes<double>(values, rows, [](double value) {
          return PaimonJava::longHash(PaimonJava::doubleToLongBits(value));
        });
        break;
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        addHashes<StringView>(values, rows, [](StringView value) {
          return static_cast<int64_t>(XXH64(value.data(), value.size(), 0));
        });
        break;
      case TypeKind::TIMESTAMP:
        addHashes<Timestamp>(values, rows, [this](const Timestamp& value) {
          return PaimonJava::longHash(
              timestampValue(value, timestampPrecision_));
        });
        break;
      default:
        VELOX_UNREACHABLE("Paimon bloom filters do not take: {}", kind_);
    }
  }

  // The number of hash functions as a big-endian int, then the bits.
  std::string serialize() override {
    std::string bytes;
    PaimonJava::appendBigEndian(numHashFunctions_, bytes);
    bytes.append(bits_->as<char>(), numBits_ / 8);
    return bytes;
  }

 private:
  template <typename T, typename Hash>
  void addHashes(
      const DecodedVector& values,
      std::span<const vector_size_t> rows,
      const Hash& hash) {
    auto* bits = bits_->asMutable<uint8_t>();
    for (const auto row : rows) {
      if (row != kNullRow && !values.isNullAt(row)) {
        PaimonBloomFilter64::addHash(
            hash(values.valueAt<T>(row)), numHashFunctions_, numBits_, bits);
      }
    }
  }

  const TypeKind kind_;
  const int32_t timestampPrecision_;
  const int32_t numBits_;
  const int32_t numHashFunctions_;
  const BufferPtr bits_;
};

class PaimonFileIndexWriter::BitmapIndex : public ColumnIndex {
 public:
  // Bitmap index 'index', named 'name', of values of 'type', of Paimon
  // precision 'timestampPrecision' for a TIMESTAMP.
  BitmapIndex(
      const FileIndex& index,
      const Type& type,
      int32_t timestampPrecision,
      std::string name,
      memory::MemoryPool* pool)
      : version_(index.bitmapVersion),
        blockSize_(index.bitmapIndexBlockSize),
        kind_(type.kind()),
        javaKind_(javaKind(kind_)),
        timestampPrecision_(timestampPrecision),
        name_(std::move(name)),
        pool_(pool) {}

  void add(const DecodedVector& values, std::span<const vector_size_t> rows)
      override {
    if (rows.empty()) {
      return;
    }
    reserveRows(numRows_ + rows.size());
    switch (kind_) {
      case TypeKind::BOOLEAN:
        addKeys<bool>(values, rows, [](bool value) { return int64_t{value}; });
        break;
      case TypeKind::TINYINT:
        addKeys<int8_t>(
            values, rows, [](int8_t value) { return int64_t{value}; });
        break;
      case TypeKind::SMALLINT:
        addKeys<int16_t>(
            values, rows, [](int16_t value) { return int64_t{value}; });
        break;
      case TypeKind::INTEGER:
        addKeys<int32_t>(
            values, rows, [](int32_t value) { return int64_t{value}; });
        break;
      case TypeKind::BIGINT:
        addKeys<int64_t>(values, rows, [](int64_t value) { return value; });
        break;
      case TypeKind::REAL:
        addKeys<float>(values, rows, [](float value) {
          return int64_t{
              static_cast<uint32_t>(PaimonJava::floatToIntBits(value))};
        });
        break;
      case TypeKind::DOUBLE:
        addKeys<double>(values, rows, PaimonJava::doubleToLongBits);
        break;
      case TypeKind::TIMESTAMP:
        addKeys<Timestamp>(values, rows, [this](const Timestamp& value) {
          return timestampValue(value, timestampPrecision_);
        });
        break;
      case TypeKind::VARCHAR:
        // Takes the value by reference: a StringView holds a short string in
        // itself, so a view of a copy would outlive the copy.
        addKeys<StringView>(values, rows, [](const StringView& value) {
          return std::string_view(value.data(), value.size());
        });
        break;
      default:
        VELOX_UNREACHABLE("Paimon bitmap indexes do not take: {}", kind_);
    }
  }

  // BitmapFileIndex.Writer.serializedBytes: the version, the meta of the
  // version, then the bitmap of the nulls unless a meta holds its one row,
  // and the bitmaps of the values that the meta does not hold the one row of,
  // in the order of Java's HashMap of the values.
  std::string serialize() override {
    const auto numKeys = static_cast<uint32_t>(
        javaKind_ == JavaKind::kString ? stringKeys_.size()
                                       : fixedKeys_.size());
    // The rows of each value in ascending order, grouped by key with a counting
    // sort, and the rows of nulls.
    std::vector<uint32_t> keyRowOffsets(numKeys + 1, 0);
    std::vector<uint32_t> nullRows;
    const auto* rowIds = rowIds_ == nullptr ? nullptr : rowIds_->as<uint32_t>();
    for (uint32_t row = 0; row < numRows_; ++row) {
      if (rowIds[row] == kNullId) {
        nullRows.push_back(row);
      } else {
        ++keyRowOffsets[rowIds[row] + 1];
      }
    }
    // Turns the number of rows of each key into the offset of its rows in
    // 'keyRows': the rows of key k go from 'keyRowOffsets[k]' up to
    // 'keyRowOffsets[k + 1]'. The loop below then puts each row at the next
    // offset of its key, which keeps the rows of a key in ascending order.
    std::partial_sum(
        keyRowOffsets.begin(), keyRowOffsets.end(), keyRowOffsets.begin());
    std::vector<uint32_t> keyRows(keyRowOffsets.back());
    auto nextRows = keyRowOffsets;
    for (uint32_t row = 0; row < numRows_; ++row) {
      if (rowIds[row] != kNullId) {
        keyRows[nextRows[rowIds[row]]++] = row;
      }
    }
    const auto rowsOf = [&](uint32_t key) {
      return std::span<const uint32_t>(
          keyRows.data() + keyRowOffsets[key],
          keyRowOffsets[key + 1] - keyRowOffsets[key]);
    };

    const auto orderedKeys = javaOrder(numKeys);
    const auto nullBitmap = PaimonRoaringBitmap::serialize32(nullRows);
    // The offset of the bitmap of each value in the body, or -1 - its row if
    // it has one.
    std::vector<int32_t> offsets(numKeys);
    std::vector<std::string> bitmaps(numKeys);
    // The body starts with the bitmap of the nulls only if more than one row is
    // null: the meta holds the row of a single null as -1 - row, as it holds
    // the row of a value of one row, and no nulls have no bitmap.
    int32_t bodySize =
        nullRows.size() <= 1 ? 0 : static_cast<int32_t>(nullBitmap.size());
    for (const auto key : orderedKeys) {
      const auto rows = rowsOf(key);
      if (rows.size() == 1) {
        offsets[key] = -1 - static_cast<int32_t>(rows[0]);
        continue;
      }
      bitmaps[key] = PaimonRoaringBitmap::serialize32(rows);
      offsets[key] = bodySize;
      bodySize += static_cast<int32_t>(bitmaps[key].size());
    }

    std::string bytes;
    bytes.push_back(static_cast<char>(version_));
    PaimonJava::appendBigEndian(static_cast<int32_t>(numRows_), bytes);
    PaimonJava::appendBigEndian(static_cast<int32_t>(numKeys), bytes);
    bytes.push_back(nullRows.empty() ? 0 : 1);
    if (!nullRows.empty()) {
      PaimonJava::appendBigEndian(
          nullRows.size() == 1 ? -1 - static_cast<int32_t>(nullRows[0]) : 0,
          bytes);
      // Version 2 also writes the size of the bitmap of the nulls. Version 1
      // writes the bitmap too, but not its size: its readers take the size of
      // a bitmap from the offset of the next one, or read the roaring bitmap,
      // which holds its own size.
      if (version_ == 2) {
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(nullBitmap.size()), bytes);
      }
    }
    if (version_ == 1) {
      // BitmapFileIndexMeta: each value with its offset.
      for (const auto key : orderedKeys) {
        appendKey(key, bytes);
        PaimonJava::appendBigEndian(offsets[key], bytes);
      }
    } else {
      appendIndexBlocks(orderedKeys, offsets, bitmaps, bytes);
    }
    if (nullRows.size() > 1) {
      bytes += nullBitmap;
    }
    for (const auto key : orderedKeys) {
      bytes += bitmaps[key];
    }
    return bytes;
  }

 private:
  // Key of the row of a null.
  static constexpr uint32_t kNullId{std::numeric_limits<uint32_t>::max()};

  // Makes room for the keys of 'numRows' rows: sizes the buffer for them, as
  // reallocate() keeps only the bytes within the size of a buffer.
  void reserveRows(size_t numRows) {
    const auto size =
        rowIds_ == nullptr ? 0 : rowIds_->size() / sizeof(uint32_t);
    if (numRows <= size) {
      return;
    }
    const auto newSize = std::max<size_t>(numRows, 2 * size);
    if (rowIds_ == nullptr) {
      rowIds_ = AlignedBuffer::allocate<uint32_t>(newSize, pool_);
    } else {
      AlignedBuffer::reallocate<uint32_t>(&rowIds_, newSize);
    }
  }

  // Adds the key that 'toKey' makes of the value of each of 'rows', as Java's
  // HashMap.computeIfAbsent does, and records the key of each row.
  template <typename T, typename ToKey>
  void addKeys(
      const DecodedVector& values,
      std::span<const vector_size_t> rows,
      const ToKey& toKey) {
    auto* rowIds = rowIds_->asMutable<uint32_t>();
    for (const auto row : rows) {
      if (row == kNullRow || values.isNullAt(row)) {
        rowIds[numRows_++] = kNullId;
        continue;
      }
      const auto value = values.valueAt<T>(row);
      rowIds[numRows_++] = keyOf(toKey(value));
    }
  }

  uint32_t keyOf(int64_t value) {
    ++numKeyedRows_;
    const auto [it, inserted] =
        fixedIds_.try_emplace(value, static_cast<uint32_t>(fixedKeys_.size()));
    if (inserted) {
      fixedKeys_.push_back(value);
      lastNewKeyRow_ = numKeyedRows_;
    }
    return it->second;
  }

  uint32_t keyOf(std::string_view value) {
    ++numKeyedRows_;
    if (const auto it = stringIds_.find(value); it != stringIds_.end()) {
      return it->second;
    }
    const auto key = static_cast<uint32_t>(stringKeys_.size());
    const auto [it, _] = stringIds_.emplace(std::string(value), key);
    stringKeys_.push_back(&it->first);
    lastNewKeyRow_ = numKeyedRows_;
    return key;
  }

  // Returns the keys in the order of Java's HashMap of them. Java looks each
  // key of a non-null row up with computeIfAbsent, which resizes the map in a
  // call after the call that fills it.
  //
  // PaimonHashMap takes a key by its index in 'keys', which holds the Java
  // value of key i at index i, and hashes and compares the values there. So
  // computeIfAbsent(key) adds the value of 'key', and adding keys 0 to
  // 'numKeys' - 1 adds the values in the order of their first rows.
  std::vector<uint32_t> javaOrder(uint32_t numKeys) const {
    if (numKeys == 0) {
      return {};
    }
    const IndexKeys keys(javaKeys(numKeys));
    PaimonHashMap map(keys);
    for (int32_t key = 0; key < static_cast<int32_t>(numKeys); ++key) {
      map.computeIfAbsent(key);
    }
    // A non-null row after the first row of the last new key, as the last 'a'
    // of 'a, b, a', can still resize the map and change its order: Java's
    // computeIfAbsent resizes at the start of a call once the map holds more
    // keys than its threshold. For example, 13 keys stay in 16 bins unless a
    // row follows the first row of the 13th, which resizes the map to 32 bins.
    // Key 0 stands for the key of that row, which the map already has.
    if (numKeyedRows_ > lastNewKeyRow_) {
      map.computeIfAbsent(0);
    }
    std::vector<uint32_t> orderedKeys;
    orderedKeys.reserve(numKeys);
    for (const auto node : map.nodes()) {
      orderedKeys.push_back(static_cast<uint32_t>(map.keyOf(node)));
    }
    return orderedKeys;
  }

  // Returns the keys as Java's values: a vector of the type that holds them.
  VectorPtr javaKeys(uint32_t numKeys) const {
    switch (javaKind_) {
      case JavaKind::kBoolean:
        return makeKeys<bool>(BOOLEAN(), numKeys, [&](uint32_t key) {
          return fixedKeys_[key] != 0;
        });
      case JavaKind::kByte:
        return makeKeys<int8_t>(TINYINT(), numKeys, [&](uint32_t key) {
          return static_cast<int8_t>(fixedKeys_[key]);
        });
      case JavaKind::kShort:
        return makeKeys<int16_t>(SMALLINT(), numKeys, [&](uint32_t key) {
          return static_cast<int16_t>(fixedKeys_[key]);
        });
      case JavaKind::kInt:
        return makeKeys<int32_t>(INTEGER(), numKeys, [&](uint32_t key) {
          return static_cast<int32_t>(fixedKeys_[key]);
        });
      case JavaKind::kLong:
        return makeKeys<int64_t>(
            BIGINT(), numKeys, [&](uint32_t key) { return fixedKeys_[key]; });
      case JavaKind::kFloat:
        return makeKeys<float>(
            REAL(), numKeys, [&](uint32_t key) { return floatKey(key); });
      case JavaKind::kDouble:
        return makeKeys<double>(
            DOUBLE(), numKeys, [&](uint32_t key) { return doubleKey(key); });
      case JavaKind::kString:
        return makeKeys<StringView>(VARCHAR(), numKeys, [&](uint32_t key) {
          return StringView(*stringKeys_[key]);
        });
      default:
        VELOX_FAIL("Unknown JavaKind: {}", static_cast<int>(javaKind_));
    }
  }

  // Returns a vector of 'type' of the 'numKeys' values that 'toValue' makes of
  // the keys.
  template <typename T, typename ToValue>
  VectorPtr makeKeys(
      const TypePtr& type,
      uint32_t numKeys,
      const ToValue& toValue) const {
    auto keys = BaseVector::create<FlatVector<T>>(type, numKeys, pool_);
    for (uint32_t key = 0; key < numKeys; ++key) {
      keys->set(key, toValue(key));
    }
    return keys;
  }

  float floatKey(uint32_t key) const {
    return std::bit_cast<float>(static_cast<uint32_t>(fixedKeys_[key]));
  }

  double doubleKey(uint32_t key) const {
    return std::bit_cast<double>(fixedKeys_[key]);
  }

  // Returns the order of Java's comparator of the values of keys 'left' and
  // 'right'.
  int32_t compareKeys(uint32_t left, uint32_t right) const {
    switch (javaKind_) {
      case JavaKind::kString:
        return stringKeys_[left]->compare(*stringKeys_[right]);
      case JavaKind::kFloat:
        return PaimonJava::compare(floatKey(left), floatKey(right));
      case JavaKind::kDouble:
        return PaimonJava::compare(doubleKey(left), doubleKey(right));
      default:
        return PaimonJava::compare(fixedKeys_[left], fixedKeys_[right]);
    }
  }

  // Returns the number of bytes of the value of 'key' in a meta.
  int32_t keySize(uint32_t key) const {
    switch (javaKind_) {
      case JavaKind::kBoolean:
      case JavaKind::kByte:
        return 1;
      case JavaKind::kShort:
        return 2;
      case JavaKind::kInt:
      case JavaKind::kFloat:
        return 4;
      case JavaKind::kLong:
      case JavaKind::kDouble:
        return 8;
      case JavaKind::kString:
        return 4 + static_cast<int32_t>(stringKeys_[key]->size());
      default:
        VELOX_FAIL("Unknown JavaKind: {}", static_cast<int>(javaKind_));
    }
  }

  // Appends the value of 'key' as Java's DataOutput writes its class: a
  // string as its size and bytes.
  void appendKey(uint32_t key, std::string& bytes) const {
    const auto value = fixedKeys_.empty() ? 0 : fixedKeys_[key];
    switch (javaKind_) {
      case JavaKind::kBoolean:
      case JavaKind::kByte:
        bytes.push_back(static_cast<char>(value));
        break;
      case JavaKind::kShort:
        PaimonJava::appendBigEndian(static_cast<int16_t>(value), bytes);
        break;
      case JavaKind::kInt:
      case JavaKind::kFloat:
        PaimonJava::appendBigEndian(static_cast<int32_t>(value), bytes);
        break;
      case JavaKind::kLong:
      case JavaKind::kDouble:
        PaimonJava::appendBigEndian(value, bytes);
        break;
      case JavaKind::kString:
        PaimonJava::appendBigEndian(
            static_cast<int32_t>(stringKeys_[key]->size()), bytes);
        bytes += *stringKeys_[key];
        break;
      default:
        VELOX_FAIL("Unknown JavaKind: {}", static_cast<int>(javaKind_));
    }
  }

  // BitmapFileIndexMetaV2.serialize after the null bitmap: the entries of the
  // values sorted by Java's comparator, in blocks of at most 'blockSize_'
  // bytes: the number of blocks, the first value and offset of each block, the
  // size of the blocks, then each block: its number of entries and the value,
  // offset and length of each entry, with -1 as the length of a value of one
  // row.
  void appendIndexBlocks(
      const std::vector<uint32_t>& orderedKeys,
      const std::vector<int32_t>& offsets,
      const std::vector<std::string>& bitmaps,
      std::string& bytes) const {
    // The blocks list the entries sorted by value, as Java's
    // BitmapFileIndexMetaV2 does, for readers to find the block of a value by
    // the first values of the blocks. The bitmaps stay in the order of Java's
    // HashMap of the values.
    std::vector<uint32_t> sorted = orderedKeys;
    std::stable_sort(
        sorted.begin(), sorted.end(), [&](uint32_t left, uint32_t right) {
          return compareKeys(left, right) < 0;
        });
    struct Block {
      int32_t offset{0};
      // Bytes of the block: the number of entries and the entries.
      int32_t size{4};
      std::vector<uint32_t> keys{};
    };
    std::vector<Block> blocks;
    for (const auto key : sorted) {
      const auto entrySize = 8 + keySize(key);
      if (blocks.empty() || blocks.back().size + entrySize > blockSize_) {
        // Paimon Java fails the write too when an entry, such as one of a long
        // string, does not fit an empty block.
        VELOX_USER_CHECK_LE(
            4 + entrySize,
            blockSize_,
            "Paimon bitmap index must have an 'index-block-size' that fits each "
            "entry: {}",
            name_);
        const auto offset =
            blocks.empty() ? 0 : blocks.back().offset + blocks.back().size;
        blocks.push_back({.offset = offset, .size = 4, .keys = {}});
      }
      blocks.back().size += entrySize;
      blocks.back().keys.push_back(key);
    }
    PaimonJava::appendBigEndian(static_cast<int32_t>(blocks.size()), bytes);
    int32_t blocksSize{0};
    for (const auto& block : blocks) {
      appendKey(block.keys.front(), bytes);
      PaimonJava::appendBigEndian(block.offset, bytes);
      blocksSize += block.size;
    }
    PaimonJava::appendBigEndian(blocksSize, bytes);
    for (const auto& block : blocks) {
      PaimonJava::appendBigEndian(
          static_cast<int32_t>(block.keys.size()), bytes);
      for (const auto key : block.keys) {
        appendKey(key, bytes);
        PaimonJava::appendBigEndian(offsets[key], bytes);
        PaimonJava::appendBigEndian(
            offsets[key] < 0 ? -1 : static_cast<int32_t>(bitmaps[key].size()),
            bytes);
      }
    }
  }

  const int32_t version_;
  const int64_t blockSize_;
  const TypeKind kind_;
  const JavaKind javaKind_;
  const int32_t timestampPrecision_;
  const std::string name_;
  memory::MemoryPool* const pool_;

  // Key of each row, or kNullId.
  BufferPtr rowIds_;
  uint32_t numRows_{0};

  // Keys by value, numbered in the order of their first rows. Values of
  // floating-point numbers are their bits.
  folly::F14FastMap<int64_t, uint32_t> fixedIds_;
  std::vector<int64_t> fixedKeys_;
  folly::F14NodeMap<std::string, uint32_t> stringIds_;
  std::vector<const std::string*> stringKeys_;

  // Number of non-null rows, and of those up to the first row of the last
  // new key.
  int64_t numKeyedRows_{0};
  int64_t lastNewKeyRow_{0};
};

PaimonFileIndexWriter::PaimonFileIndexWriter(
    const PaimonInsertTableHandle& handle,
    memory::MemoryPool* pool) {
  VELOX_CHECK_NOT_NULL(pool);
  const auto& indexes = handle.writeOptions().fileIndexes;
  VELOX_CHECK(!indexes.empty(), "Paimon table must have file indexes");
  const auto& rowType = *handle.rowType();
  for (const auto& index : indexes) {
    const auto channel = rowType.getChildIdx(index.column);
    const auto* type = rowType.childAt(channel).get();
    auto name = index.column;
    // The handle rejects indexes of TIMESTAMP map values, so only indexes of
    // columns take a precision.
    int32_t timestampPrecision{0};
    if (index.mapKey.has_value()) {
      type = type->childAt(1).get();
      name = fmt::format("{}[{}]", index.column, *index.mapKey);
    } else if (type->kind() == TypeKind::TIMESTAMP) {
      timestampPrecision = handle.timestampPrecision(index.column);
    }
    IndexColumn indexColumn{
        .channel = channel,
        .mapKey = index.mapKey,
        .name = name,
        .type = "",
        .index = nullptr,
    };
    if (index.kind == FileIndex::Kind::kBloomFilter) {
      indexColumn.type = "bloom-filter";
      indexColumn.index = std::make_unique<BloomFilterIndex>(
          index, *type, timestampPrecision, pool);
    } else {
      indexColumn.type = "bitmap";
      indexColumn.index = std::make_unique<BitmapIndex>(
          index, *type, timestampPrecision, std::move(name), pool);
    }
    indexColumns_.emplace_back(std::move(indexColumn));
  }
}

PaimonFileIndexWriter::~PaimonFileIndexWriter() = default;

void PaimonFileIndexWriter::add(const RowVector& rows) {
  const auto numRows = rows.size();
  if (rowNumbers_.size() < static_cast<size_t>(numRows)) {
    const auto oldSize = static_cast<vector_size_t>(rowNumbers_.size());
    rowNumbers_.resize(numRows);
    std::iota(rowNumbers_.begin() + oldSize, rowNumbers_.end(), oldSize);
  }
  for (auto& indexColumn : indexColumns_) {
    decoded_.decode(*rows.childAt(indexColumn.channel));
    if (!indexColumn.mapKey.has_value()) {
      indexColumn.index->add(
          decoded_,
          std::span<const vector_size_t>(rowNumbers_.data(), numRows));
      continue;
    }
    // MapFileIndexMaintainer: the value of the key in each map, or a null for
    // a map without the key. A map that repeats the key gives its first value,
    // as subscripts read it, where Paimon Java adds a row for each value and
    // so shifts the rows after the map.
    const auto* map = decoded_.base()->asUnchecked<MapVector>();
    decodedKeys_.decode(*map->mapKeys());
    decodedValues_.decode(*map->mapValues());
    const std::string_view mapKey{*indexColumn.mapKey};
    valueRows_.clear();
    for (vector_size_t row = 0; row < numRows; ++row) {
      const auto numValueRows = valueRows_.size();
      if (!decoded_.isNullAt(row)) {
        const auto index = decoded_.index(row);
        const auto offset = map->offsetAt(index);
        const auto end = offset + map->sizeAt(index);
        for (auto element = offset; element < end; ++element) {
          if (decodedKeys_.isNullAt(element)) {
            continue;
          }
          // Paimon Java indexes only keys of maps with CHAR or VARCHAR keys,
          // and the handle rejects indexes of map keys of other types.
          const auto key = decodedKeys_.valueAt<StringView>(element);
          if (std::string_view(key.data(), key.size()) == mapKey) {
            valueRows_.push_back(element);
            break;
          }
        }
      }
      if (valueRows_.size() == numValueRows) {
        valueRows_.push_back(kNullRow);
      }
    }
    indexColumn.index->add(decodedValues_, valueRows_);
  }
}

std::string PaimonFileIndexWriter::serialize() {
  // Paimon Java's FileIndexFormat.Writer writes a head, then the body of the
  // indexes. Numbers are big endian, with their sizes in bytes below, and names
  // and types are in Java's writeUTF bytes: a 2-byte size, then modified UTF-8.
  //
  //   +-----------------------------------------------------+
  //   | magic (8) | version 1 (4) | head size (4)           |  head
  //   | number of columns (4)                               |
  //   | column name | number of indexes of the column (4)   |  each column
  //   |   index type | start (4) | size (4)                 |  each index
  //   | size of the redundant bytes, 0 (4)                  |
  //   +-----------------------------------------------------+
  //   | bytes of each index, in the order of the head       |  body
  //   +-----------------------------------------------------+
  //
  // The start of an index is its offset in the file.
  constexpr int64_t kMagic{1'493'475'289'347'502};
  // A column in the format, with its name in Java's writeUTF bytes.
  struct Column {
    std::string name{};
    // Type, in Java's writeUTF bytes, and bytes of each index of the column.
    std::vector<std::pair<std::string, std::string>> indexes{};
  };
  std::vector<Column> columns;
  // The magic, version, head size, number of columns and redundant size.
  int64_t headSize{8 + 4 + 4 + 4 + 4};
  for (const auto& indexColumn : indexColumns_) {
    auto name = PaimonJava::writeUtf(indexColumn.name);
    // A column can have indexes of several types, but only one of each, as
    // Paimon Java's FileIndexOptions keeps them. The indexes of a column are
    // next to each other, and go under one column of the format.
    if (columns.empty() || columns.back().name != name) {
      // The column name and its number of indexes.
      headSize += static_cast<int64_t>(name.size()) + 4;
      columns.push_back({.name = std::move(name), .indexes = {}});
    }
    auto& index = columns.back().indexes.emplace_back(
        PaimonJava::writeUtf(indexColumn.type), indexColumn.index->serialize());
    // The index type, start and size.
    headSize += static_cast<int64_t>(index.first.size()) + 8;
  }
  std::string bytes;
  PaimonJava::appendBigEndian(kMagic, bytes);
  PaimonJava::appendBigEndian(int32_t{1}, bytes);
  PaimonJava::appendBigEndian(static_cast<int32_t>(headSize), bytes);
  PaimonJava::appendBigEndian(static_cast<int32_t>(columns.size()), bytes);
  auto start = headSize;
  for (const auto& column : columns) {
    bytes += column.name;
    PaimonJava::appendBigEndian(
        static_cast<int32_t>(column.indexes.size()), bytes);
    for (const auto& [type, index] : column.indexes) {
      bytes += type;
      PaimonJava::appendBigEndian(static_cast<int32_t>(start), bytes);
      PaimonJava::appendBigEndian(static_cast<int32_t>(index.size()), bytes);
      start += static_cast<int64_t>(index.size());
    }
  }
  PaimonJava::appendBigEndian(int32_t{0}, bytes);
  for (const auto& column : columns) {
    for (const auto& [_, index] : column.indexes) {
      bytes += index;
    }
  }
  return bytes;
}

} // namespace facebook::velox::connector::paimon
