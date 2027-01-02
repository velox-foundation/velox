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
#include "velox/dwio/nimble/index/TrieClusterIndexFactory.h"

#include <cstddef>
#include <functional>
#include <limits>
#include <optional>

#include "folly/lang/Bits.h"
#include "velox/buffer/Buffer.h"
#include "velox/common/Casts.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/index/IndexConstants.h"
#include "velox/dwio/nimble/index/TrieClusterIndex.h"
#include "velox/dwio/nimble/index/TrieClusterIndexWriter.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"
#include "velox/serializers/KeyString.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::nimble::index {

namespace {

using velox::serializer::KeyString;

// Returns the value of the integral level of the key column value at 'row' of
// 'values', a column of the integral 'kind', which the writer of the index
// stores.
uint64_t integralLevelValueAt(
    const velox::DecodedVector& values,
    velox::vector_size_t row,
    velox::TypeKind kind,
    bool ascending) {
  // levelsOf() reads only the integral levels, the kinds below, with it.
  // NOLINTNEXTLINE(clang-diagnostic-switch-enum)
  switch (kind) {
    case velox::TypeKind::BOOLEAN:
      return TrieKeyFormat::normalizeKeyValue(
          values.valueAt<bool>(row), ascending);
    case velox::TypeKind::TINYINT:
      return TrieKeyFormat::normalizeKeyValue(
          values.valueAt<int8_t>(row), ascending);
    case velox::TypeKind::SMALLINT:
      return TrieKeyFormat::normalizeKeyValue(
          values.valueAt<int16_t>(row), ascending);
    case velox::TypeKind::INTEGER:
      return TrieKeyFormat::normalizeKeyValue(
          values.valueAt<int32_t>(row), ascending);
    case velox::TypeKind::BIGINT:
      return TrieKeyFormat::normalizeKeyValue(
          values.valueAt<int64_t>(row), ascending);
    default:
      NIMBLE_UNREACHABLE("Unsupported trie key type: {}.", kind);
  }
}

// Returns the type of each of 'columns' of 'inputType'. Throws unless each is
// a column of 'inputType' that a level of the index can hold: an integral or a
// string column.
std::vector<velox::TypePtr> trieKeyTypes(
    const std::vector<std::string>& columns,
    const velox::RowType& inputType) {
  NIMBLE_USER_CHECK(
      !columns.empty(), "Trie index key encoder requires key columns.");
  NIMBLE_USER_CHECK_LE(
      columns.size(),
      std::numeric_limits<uint8_t>::max(),
      "Trie key chunks support at most 255 columns.");
  std::vector<velox::TypePtr> types;
  types.reserve(columns.size());
  for (const auto& column : columns) {
    const auto index = inputType.getChildIdxIfExists(column);
    NIMBLE_USER_CHECK(
        index.has_value(), "Trie key column is missing: '{}'.", column);
    const auto& type = inputType.childAt(*index);
    const auto kind = type->kind();
    NIMBLE_USER_CHECK(
        TrieKeyFormat::levelTypeOf(kind, /*ascending=*/true).has_value(),
        "Trie key column must be integral or a string: '{}', type {}.",
        column,
        kind);
    types.push_back(type);
  }
  return types;
}

// Returns the type of the level of each key column of 'types', which
// trieKeyTypes() returned. 'sortOrders' holds the sort order of each.
std::vector<TrieKeyFormat::LevelType> levelTypesOf(
    const std::vector<velox::TypePtr>& types,
    const std::vector<SortOrder>& sortOrders) {
  NIMBLE_USER_CHECK_EQ(
      sortOrders.size(),
      types.size(),
      "Trie index key encoder requires a sort order for each key column.");
  std::vector<TrieKeyFormat::LevelType> levelTypes;
  levelTypes.reserve(types.size());
  for (size_t level = 0; level < types.size(); ++level) {
    levelTypes.push_back(
        TrieKeyFormat::levelTypeOf(
            types[level]->kind(), sortOrders[level].ascending)
            .value());
  }
  return levelTypes;
}

// Returns whether any of 'levelTypes' is a string level.
bool hasStringLevel(std::span<const TrieKeyFormat::LevelType> levelTypes) {
  return std::any_of(
      levelTypes.begin(), levelTypes.end(), TrieKeyFormat::isStringLevel);
}

// Returns the largest value of an integral level of 'type'.
uint64_t maxLevelValue(TrieKeyFormat::LevelType type) {
  const auto width = TrieKeyFormat::integerBytes(type);
  return width == sizeof(uint64_t) ? std::numeric_limits<uint64_t>::max()
                                   : (uint64_t{1} << (8 * width)) - 1;
}

// The key encoder of a trie cluster index, which writes its keys with
// the codec of the index. The key columns of a row give the values of the
// levels, as they give them to the writer of the index. It is not thread-safe:
// its calls reuse a buffer of the values of the levels.
class NimbleTrieIndexKeyEncoder final : public IndexKeyEncoder {
 public:
  NimbleTrieIndexKeyEncoder(
      const std::vector<std::string>& columns,
      const velox::RowType& inputType,
      const std::vector<SortOrder>& sortOrders,
      std::shared_ptr<const TrieKeyCodec> keyCodec,
      velox::memory::MemoryPool* pool)
      : keyCodec_{velox::checkedNotNull(std::move(keyCodec))},
        pool_{velox::checkedNotNull(pool)},
        columns_{columns},
        sortOrders_{sortOrders},
        keyTypes_{trieKeyTypes(columns, inputType)},
        levelTypes_{levelTypesOf(keyTypes_, sortOrders_)},
        hasStringLevels_{hasStringLevel(levelTypes_)},
        keySize_{hasStringLevels_ ? 0 : keyCodec_->keySize(levelTypes_)} {}

  void encode(
      const velox::VectorPtr& input,
      std::vector<std::string_view>& encodedKeys,
      const BufferAllocator& bufferAllocator) override {
    const auto& rows = *input->asChecked<velox::RowVector>();
    const auto levels = levelsOf(rows);
    const auto numRows = static_cast<size_t>(rows.size());
    encodedKeys.clear();
    if (hasStringLevels_) {
      keyCodec_->encodeKeys(
          levels, strings_, levelTypes_, bufferAllocator, encodedKeys);
      return;
    }
    const size_t numBytes = numRows * keySize_;
    auto* output = static_cast<char*>(bufferAllocator(numBytes));
    if (numBytes > 0) {
      NIMBLE_CHECK_NOT_NULL(output, "Trie key allocator returned null");
    }
    keyCodec_->encodeKeys(levels, levelTypes_, output);
    encodedKeys.reserve(numRows);
    for (size_t row = 0; row < numRows; ++row) {
      encodedKeys.emplace_back(output + row * keySize_, keySize_);
    }
  }

  std::vector<velox::serializer::EncodedKeyBounds> encodeIndexBounds(
      const velox::serializer::IndexBounds& indexBounds) override {
    NIMBLE_USER_CHECK(
        indexBounds.validate(),
        "Trie index key encoder requires valid index bounds.");
    std::vector<velox::serializer::EncodedKeyBounds> results(
        indexBounds.numRows());
    if (indexBounds.lowerBound.has_value()) {
      const auto& lowerBound = *indexBounds.lowerBound;
      const auto levels = levelsOf(*lowerBound.bound);
      for (size_t row = 0; row < results.size(); ++row) {
        const auto rowLevels = levelsOfRow(levels, row);
        const auto rowStrings = stringsOfRow(row);
        if (lowerBound.inclusive) {
          results[row].lowerKey = encodeKey(rowLevels, rowStrings);
          continue;
        }
        results[row].lowerKey = encodeNextKey(rowLevels, rowStrings);
        NIMBLE_USER_CHECK(
            results[row].lowerKey.has_value(),
            "Exclusive lower bound of a trie index has no next key.");
      }
    }
    if (indexBounds.upperBound.has_value()) {
      const auto& upperBound = *indexBounds.upperBound;
      const auto levels = levelsOf(*upperBound.bound);
      for (size_t row = 0; row < results.size(); ++row) {
        const auto rowLevels = levelsOfRow(levels, row);
        const auto rowStrings = stringsOfRow(row);
        // An inclusive upper bound on the last values of the levels bounds no
        // key.
        results[row].upperKey = upperBound.inclusive
            ? encodeNextKey(rowLevels, rowStrings)
            : encodeKey(rowLevels, rowStrings);
      }
    }
    return results;
  }

 private:
  // The values of the string levels of a row, one entry per level, or nullopt
  // without string levels.
  using RowStrings = std::optional<std::span<const std::string_view>>;

  // Returns the key of 'levels' and 'strings', the levels of a row.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      const RowStrings& strings) const {
    return strings.has_value()
        ? keyCodec_->encodeKey(levels, *strings, levelTypes_)
        : keyCodec_->encodeKey(levels, levelTypes_);
  }

  // Returns room for 'numValues' values of the levels. levels_ only grows, so
  // the calls reuse it.
  uint64_t* ensureLevels(size_t numValues) {
    if (levels_ == nullptr ||
        levels_->capacity() < numValues * sizeof(uint64_t)) {
      levels_ = velox::AlignedBuffer::allocate<uint64_t>(numValues, pool_);
    }
    return levels_->asMutable<uint64_t>();
  }

  // Returns the values of the levels of each row of 'rows', which holds the
  // key columns: those of each row after those of the row before. They stay in
  // levels_ until the next call. Stores the value of each string level in
  // strings_, in the same order.
  std::span<uint64_t> levelsOf(const velox::RowVector& rows) {
    const auto& rowType = rows.type()->asRow();
    const auto numLevels = columns_.size();
    const auto numValues = static_cast<size_t>(rows.size()) * numLevels;
    auto* levels = ensureLevels(numValues);
    if (hasStringLevels_) {
      strings_.resize(numValues);
    }
    for (size_t level = 0; level < numLevels; ++level) {
      const auto& column = columns_[level];
      const auto index = rowType.getChildIdxIfExists(column);
      NIMBLE_USER_CHECK(
          index.has_value(), "Trie key column is missing: '{}'.", column);
      const auto kind = keyTypes_[level]->kind();
      NIMBLE_USER_CHECK_EQ(
          rowType.childAt(*index)->kind(),
          kind,
          "Trie key column changed its type: '{}'.",
          column);
      const velox::DecodedVector values{*rows.childAt(*index)};
      if (TrieKeyFormat::isStringLevel(levelTypes_[level])) {
        // Reads each StringView in the vector that holds it, not a copy, as a
        // short string lies inline in its StringView. The strings then stay
        // valid as long as 'rows'.
        const auto* rawValues = values.data<velox::StringView>();
        for (velox::vector_size_t row = 0; row < rows.size(); ++row) {
          NIMBLE_USER_CHECK(
              !values.isNullAt(row),
              "Trie key column must not be null: '{}'.",
              column);
          const auto& value = rawValues[values.index(row)];
          strings_.at(static_cast<size_t>(row) * numLevels + level) =
              std::string_view{value.data(), value.size()};
        }
        continue;
      }
      for (velox::vector_size_t row = 0; row < rows.size(); ++row) {
        NIMBLE_USER_CHECK(
            !values.isNullAt(row),
            "Trie key column must not be null: '{}'.",
            column);
        levels[static_cast<size_t>(row) * numLevels + level] =
            integralLevelValueAt(
                values, row, kind, sortOrders_[level].ascending);
      }
    }
    return {levels, numValues};
  }

  // Returns the values of the levels of 'row' in 'levels', which levelsOf()
  // returned.
  std::span<uint64_t> levelsOfRow(std::span<uint64_t> levels, size_t row)
      const {
    const auto numLevels = columns_.size();
    return levels.subspan(row * numLevels, numLevels);
  }

  // Returns the values of the string levels of 'row' that the last levelsOf()
  // stored.
  RowStrings stringsOfRow(size_t row) const {
    if (!hasStringLevels_) {
      return std::nullopt;
    }
    const auto numLevels = columns_.size();
    return std::span<const std::string_view>{strings_}.subspan(
        row * numLevels, numLevels);
  }

  // Returns where the keys after the key of 'levels' and 'strings', the levels
  // of a row, start, or nullopt when no key follows. May move 'levels'.
  std::optional<std::string> encodeNextKey(
      std::span<uint64_t> levels,
      const RowStrings& strings) const {
    if (strings.has_value()) {
      // A descending string has no next string: "abb" followed by any number of
      // \xff bytes comes between "abc" and "abb". So this is no key of other
      // values, but the position that the codec gives after the key.
      return keyCodec_->nextKey(encodeKey(levels, strings));
    }
    if (!incrementIntegerLevels(levels)) {
      return std::nullopt;
    }
    return encodeKey(levels, strings);
  }

  // Moves 'levels', the integral levels of a row, to the next values in the
  // order of the index: the last level below the largest value of its type
  // takes its next value, and the levels after it their smallest. Returns false
  // when every level has its largest value.
  bool incrementIntegerLevels(std::span<uint64_t> levels) const {
    for (auto level = levels.size(); level-- > 0;) {
      if (levels[level] < maxLevelValue(levelTypes_[level])) {
        ++levels[level];
        return true;
      }
      levels[level] = 0;
    }
    return false;
  }

  // Writes the keys of the index.
  const std::shared_ptr<const TrieKeyCodec> keyCodec_;
  // Allocates levels_.
  velox::memory::MemoryPool* const pool_;
  // The key columns, one per level.
  const std::vector<std::string> columns_;
  // The sort order of each key column.
  const std::vector<SortOrder> sortOrders_;
  // The type of each key column.
  const std::vector<velox::TypePtr> keyTypes_;
  // The type of each level.
  const std::vector<TrieKeyFormat::LevelType> levelTypes_;
  // Whether a key column is a string, which makes the size of a key vary.
  const bool hasStringLevels_;
  // The size of each key, fixed by the types of the levels. Zero with string
  // levels.
  const size_t keySize_;

  // Holds the values of the levels of the rows that the last call encodes,
  // reused across calls.
  velox::BufferPtr levels_;
  // Holds the values of the string levels of the rows that the last call
  // encodes, laid out as levels_. They point into the vectors of the call.
  std::vector<std::string_view> strings_;
};

// Calls 'function' with the unsigned integer type of an integral level of
// 'type', and returns what it returns.
template <typename Function>
auto dispatchLevelType(TrieKeyFormat::LevelType type, Function&& function) {
  switch (type) {
    case TrieKeyFormat::LevelType::kUint8:
      return function.template operator()<uint8_t>();
    case TrieKeyFormat::LevelType::kUint16:
      return function.template operator()<uint16_t>();
    case TrieKeyFormat::LevelType::kUint32:
      return function.template operator()<uint32_t>();
    case TrieKeyFormat::LevelType::kUint64:
      return function.template operator()<uint64_t>();
    default:
      NIMBLE_UNREACHABLE("Unsupported integral trie key level type: {}", type);
  }
}

// Writes 'value', the value of an integral level of 'type', to 'key'
// big-endian, and returns the position after it.
char* writeIntegralLevel(
    uint64_t value,
    TrieKeyFormat::LevelType type,
    char* key) {
  return dispatchLevelType(type, [&]<typename T>() {
    folly::storeUnaligned<T>(key, folly::Endian::big(static_cast<T>(value)));
    return key + sizeof(T);
  });
}

// Returns the value of an integral level of 'type' from its big-endian bytes at
// 'key'.
uint64_t readIntegralLevel(const char* key, TrieKeyFormat::LevelType type) {
  return dispatchLevelType(type, [&]<typename T>() -> uint64_t {
    return folly::Endian::big(folly::loadUnaligned<T>(key));
  });
}

// Nimble's key encoding: for each level, a zero null indicator and the value
// big-endian, which sorts bytewise. A string level holds its string as
// KeyString encodes it in the order of the column. It takes only complete keys,
// and with string levels also a complete key followed by more bytes, which
// sorts right after the key.
class NimbleTrieKeyCodec final : public TrieKeyCodec {
 public:
  size_t keySize(
      std::span<const TrieKeyFormat::LevelType> levelTypes) const override {
    size_t bytes{0};
    for (const auto type : levelTypes) {
      bytes += 1 + TrieKeyFormat::integerBytes(type);
    }
    return bytes;
  }

  void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelTypes.size());
    for (size_t level = 0; level < levels.size(); ++level) {
      *key++ = '\0';
      key = writeIntegralLevel(levels[level], levelTypes[level], key);
    }
  }

  void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* keys) const override {
    const auto numLevels = levelTypes.size();
    NIMBLE_CHECK_GT(numLevels, 0);
    NIMBLE_CHECK_EQ(levels.size() % numLevels, 0);
    const auto size = keySize(levelTypes);
    // Writes a level of every key before the next level, so that the type of
    // the level is looked up once and not once per key.
    for (size_t level = 0; level < numLevels; ++level) {
      dispatchLevelType(levelTypes[level], [&]<typename T>() {
        auto* key = keys;
        for (size_t offset = level; offset < levels.size();
             offset += numLevels) {
          *key = '\0';
          folly::storeUnaligned<T>(
              key + 1, folly::Endian::big(static_cast<T>(levels[offset])));
          key += size;
        }
        keys += 1 + sizeof(T);
      });
    }
  }

  bool parseKey(
      std::string_view target,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      std::span<uint64_t> levels) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelTypes.size());
    NIMBLE_CHECK_EQ(
        target.size(),
        keySize(levelTypes),
        "TrieKeyReader requires a complete encoded key.");
    size_t offset{0};
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      NIMBLE_CHECK_EQ(
          target[offset],
          0,
          "TrieKeyReader requires non-null encoded key components.");
      const auto type = levelTypes[level];
      levels[level] = readIntegralLevel(target.data() + offset + 1, type);
      offset += 1 + TrieKeyFormat::integerBytes(type);
    }
    return false;
  }

  size_t keySize(
      std::span<const uint64_t> /*levels*/,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const override {
    NIMBLE_CHECK_EQ(strings.size(), levelTypes.size());
    size_t bytes{0};
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      const auto type = levelTypes[level];
      bytes += 1 +
          (TrieKeyFormat::isStringLevel(type)
               ? KeyString::encodedSize(strings[level])
               : TrieKeyFormat::integerBytes(type));
    }
    return bytes;
  }

  char* encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelTypes.size());
    NIMBLE_CHECK_EQ(strings.size(), levelTypes.size());
    for (size_t level = 0; level < levels.size(); ++level) {
      *key++ = '\0';
      const auto type = levelTypes[level];
      key = TrieKeyFormat::isStringLevel(type)
          ? KeyString::encode(
                strings[level],
                /*descending=*/type ==
                    TrieKeyFormat::LevelType::kDescendingString,
                key)
          : writeIntegralLevel(levels[level], type, key);
    }
    return key;
  }

  bool parseKey(
      std::string_view target,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      velox::memory::MemoryPool* pool,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      velox::BufferPtr& buffer) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelTypes.size());
    NIMBLE_CHECK_EQ(strings.size(), levelTypes.size());
    size_t offset{0};
    for (size_t level = 0; level < levelTypes.size(); ++level) {
      NIMBLE_CHECK_LT(
          offset,
          target.size(),
          "TrieKeyReader requires a complete encoded key.");
      NIMBLE_CHECK_EQ(
          target[offset],
          0,
          "TrieKeyReader requires non-null encoded key components.");
      ++offset;
      const auto type = levelTypes[level];
      if (TrieKeyFormat::isStringLevel(type)) {
        strings[level] = KeyString::decode(
            target,
            /*descending=*/type == TrieKeyFormat::LevelType::kDescendingString,
            pool,
            offset,
            buffer);
        continue;
      }
      const auto width = TrieKeyFormat::integerBytes(type);
      NIMBLE_CHECK_LE(
          offset + width,
          target.size(),
          "TrieKeyReader requires a complete encoded key.");
      levels[level] = readIntegralLevel(target.data() + offset, type);
      offset += width;
    }
    return offset < target.size();
  }
};

// Throws unless the keys that a codec wrote from 'begin' to 'end' take the
// 'numBytes' bytes that its keySize() returned for them.
void checkKeyBytes(const char* begin, const char* end, size_t numBytes) {
  // Does not subtract the positions, which is undefined for an 'end' outside of
  // the memory of the keys.
  NIMBLE_CHECK(
      end == begin + numBytes,
      "Trie key codec must write keys of the size that keySize() returns.");
}

} // namespace

const std::shared_ptr<const TrieKeyCodec>& nimbleKeyCodec() {
  static const std::shared_ptr<const TrieKeyCodec> keyCodec =
      std::make_shared<const NimbleTrieKeyCodec>();
  return keyCodec;
}

std::string TrieKeyCodec::encodeKey(
    std::span<const uint64_t> levels,
    std::span<const TrieKeyFormat::LevelType> levelTypes) const {
  std::string key(keySize(levelTypes), '\0');
  encodeKey(levels, levelTypes, key.data());
  return key;
}

void TrieKeyCodec::encodeKeys(
    std::span<const uint64_t> levels,
    std::span<const TrieKeyFormat::LevelType> levelTypes,
    char* keys) const {
  const auto numLevels = levelTypes.size();
  NIMBLE_CHECK_GT(numLevels, 0);
  NIMBLE_CHECK_EQ(levels.size() % numLevels, 0);
  const auto size = keySize(levelTypes);
  for (size_t offset = 0; offset < levels.size(); offset += numLevels) {
    encodeKey(levels.subspan(offset, numLevels), levelTypes, keys);
    keys += size;
  }
}

size_t TrieKeyCodec::keySize(
    std::span<const uint64_t> /*levels*/,
    std::span<const std::string_view> /*strings*/,
    std::span<const TrieKeyFormat::LevelType> /*levelTypes*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

char* TrieKeyCodec::encodeKey(
    std::span<const uint64_t> /*levels*/,
    std::span<const std::string_view> /*strings*/,
    std::span<const TrieKeyFormat::LevelType> /*levelTypes*/,
    char* /*key*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

std::string TrieKeyCodec::encodeKey(
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings,
    std::span<const TrieKeyFormat::LevelType> levelTypes) const {
  std::string key(keySize(levels, strings, levelTypes), '\0');
  const auto* const end = encodeKey(levels, strings, levelTypes, key.data());
  checkKeyBytes(key.data(), end, key.size());
  return key;
}

void TrieKeyCodec::encodeKeys(
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings,
    std::span<const TrieKeyFormat::LevelType> levelTypes,
    const KeyCursor::BufferAllocator& bufferAllocator,
    std::vector<std::string_view>& keys) const {
  const auto numLevels = levelTypes.size();
  NIMBLE_CHECK_GT(numLevels, 0);
  NIMBLE_CHECK_EQ(levels.size() % numLevels, 0);
  NIMBLE_CHECK_EQ(strings.size(), levels.size());
  const auto numKeys = levels.size() / numLevels;
  size_t numBytes{0};
  for (size_t offset = 0; offset < levels.size(); offset += numLevels) {
    numBytes += keySize(
        levels.subspan(offset, numLevels),
        strings.subspan(offset, numLevels),
        levelTypes);
  }
  if (numBytes == 0) {
    // Every key is empty.
    keys.resize(keys.size() + numKeys);
    return;
  }
  auto* const output = static_cast<char*>(bufferAllocator(numBytes));
  NIMBLE_CHECK_NOT_NULL(output, "Trie key allocator returned null");
  keys.reserve(keys.size() + numKeys);
  auto* key = output;
  for (size_t offset = 0; offset < levels.size(); offset += numLevels) {
    auto* const end = encodeKey(
        levels.subspan(offset, numLevels),
        strings.subspan(offset, numLevels),
        levelTypes,
        key);
    // Checks the position before it takes part in pointer arithmetic, which is
    // undefined outside of the allocation.
    constexpr std::less_equal<const char*> kIsAtOrBefore;
    NIMBLE_CHECK(
        kIsAtOrBefore(key, end),
        "Trie key codec must return the position after a key.");
    NIMBLE_CHECK(
        kIsAtOrBefore(end, output + numBytes),
        "Trie key codec must return the position after a key.");
    keys.emplace_back(key, static_cast<size_t>(end - key));
    key = end;
  }
  checkKeyBytes(output, key, numBytes);
}

std::string TrieKeyCodec::nextKey(std::string key) const {
  key.push_back('\0');
  return key;
}

bool TrieKeyCodec::parseKey(
    std::string_view /*target*/,
    std::span<const TrieKeyFormat::LevelType> /*levelTypes*/,
    velox::memory::MemoryPool* /*pool*/,
    std::span<uint64_t> /*levels*/,
    std::span<std::string_view> /*strings*/,
    velox::BufferPtr& /*buffer*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

TrieClusterIndexFactory::TrieClusterIndexFactory()
    : TrieClusterIndexFactory{
          std::string{kTrieClusterIndexName},
          nimbleKeyCodec()} {}

TrieClusterIndexFactory::TrieClusterIndexFactory(
    std::string name,
    std::shared_ptr<const TrieKeyCodec> keyCodec)
    : name_{std::move(name)},
      keyCodec_{velox::checkedNotNull(std::move(keyCodec))} {}

std::string_view TrieClusterIndexFactory::name() const {
  return name_;
}

std::unique_ptr<IndexWriter> TrieClusterIndexFactory::createWriter(
    const IndexConfig& config,
    const velox::TypePtr& inputType,
    velox::memory::MemoryPool* pool,
    const Options& options) const {
  NIMBLE_USER_CHECK_EQ(config.family, IndexFamily::Cluster);
  NIMBLE_USER_CHECK_EQ(config.name, name());
  return TrieClusterIndexWriter::create(
      config, inputType, keyCodec_, pool, options);
}

std::unique_ptr<IndexKeyEncoder> TrieClusterIndexFactory::createKeyEncoder(
    const std::vector<std::string>& columns,
    const velox::RowTypePtr& inputType,
    const std::vector<SortOrder>& sortOrders,
    velox::memory::MemoryPool* pool) const {
  NIMBLE_USER_CHECK_NOT_NULL(
      inputType, "Trie index key encoder requires an input type.");
  return std::make_unique<NimbleTrieIndexKeyEncoder>(
      columns, *inputType, sortOrders, keyCodec_, pool);
}

std::unique_ptr<ClusterIndexBase> TrieClusterIndexFactory::createReader(
    Section rootSection,
    velox::memory::MemoryPool* pool,
    const IndexLookup::Options& options) const {
  auto readerOptions = options;
  readerOptions.keyComparator = keyComparator();
  return TrieClusterIndex::create(
      std::move(rootSection), keyCodec_, pool, readerOptions);
}

const KeyComparator* TrieClusterIndexFactory::keyComparator() const {
  return keyCodec_->keyComparator();
}

const std::shared_ptr<const TrieKeyCodec>&
TrieClusterIndexFactory::testingKeyCodec() const {
  return keyCodec_;
}

} // namespace facebook::nimble::index
