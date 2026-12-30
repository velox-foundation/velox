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

#include <algorithm>
#include <limits>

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

// Returns the value of the level of the key column value at 'row' of 'values',
// a column of 'kind', which the writer of the index stores.
uint64_t levelValueAt(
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

// Returns whether a key column of 'kind' makes a string level.
bool isStringKind(velox::TypeKind kind) {
  return kind == velox::TypeKind::VARCHAR || kind == velox::TypeKind::VARBINARY;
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
        isStringKind(kind) || kind == velox::TypeKind::BOOLEAN ||
            kind == velox::TypeKind::TINYINT ||
            kind == velox::TypeKind::SMALLINT ||
            kind == velox::TypeKind::INTEGER || kind == velox::TypeKind::BIGINT,
        "Trie key column must be integral or a string: '{}', type {}.",
        column,
        kind);
    types.push_back(type);
  }
  return types;
}

// Returns the width in bytes of the level of each key column of 'types', or
// TrieKeyFormat::kStringLevelWidth for a string level.
std::vector<uint8_t> levelWidths(const std::vector<velox::TypePtr>& types) {
  std::vector<uint8_t> widths;
  widths.reserve(types.size());
  for (const auto& type : types) {
    widths.push_back(
        isStringKind(type->kind())
            ? TrieKeyFormat::kStringLevelWidth
            : static_cast<uint8_t>(type->cppSizeInBytes()));
  }
  return widths;
}

// Returns whether any of 'levelWidths' is a string level.
bool hasStringLevel(std::span<const uint8_t> levelWidths) {
  return std::any_of(
      levelWidths.begin(), levelWidths.end(), TrieKeyFormat::isStringLevel);
}

// Returns the largest value of a level 'width' bytes wide.
uint64_t maxLevelValue(uint8_t width) {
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
        levelWidths_{levelWidths(keyTypes_)},
        hasStringLevels_{hasStringLevel(levelWidths_)},
        keySize_{hasStringLevels_ ? 0 : keyCodec_->keySize(levelWidths_)} {
    NIMBLE_USER_CHECK_EQ(
        sortOrders_.size(),
        columns_.size(),
        "Trie index key encoder requires a sort order for each key column.");
  }

  void encode(
      const velox::VectorPtr& input,
      std::vector<std::string_view>& encodedKeys,
      const BufferAllocator& bufferAllocator) override {
    const auto& rows = *input->asChecked<velox::RowVector>();
    const auto levels = levelsOf(rows);
    const auto numRows = static_cast<size_t>(rows.size());
    if (hasStringLevels_) {
      encodeStringKeys(levels, numRows, encodedKeys, bufferAllocator);
      return;
    }
    const size_t numBytes = numRows * keySize_;
    auto* output = static_cast<char*>(bufferAllocator(numBytes));
    if (numBytes > 0) {
      NIMBLE_CHECK_NOT_NULL(output, "Trie key allocator returned null");
    }
    keyCodec_->encodeKeys(levels, levelWidths_, output);
    encodedKeys.clear();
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
        size_t afterLevel{0};
        const auto nextKey = increment(rowLevels, rowStrings, afterLevel);
        const bool hasNextKey = nextKey != NextKey::kNone;
        NIMBLE_USER_CHECK(
            hasNextKey,
            "Exclusive lower bound of a trie index has no next key.");
        results[row].lowerKey =
            encodeNextKey(rowLevels, rowStrings, nextKey, afterLevel);
      }
    }
    if (indexBounds.upperBound.has_value()) {
      const auto& upperBound = *indexBounds.upperBound;
      const auto levels = levelsOf(*upperBound.bound);
      for (size_t row = 0; row < results.size(); ++row) {
        const auto rowLevels = levelsOfRow(levels, row);
        const auto rowStrings = stringsOfRow(row);
        if (!upperBound.inclusive) {
          results[row].upperKey = encodeKey(rowLevels, rowStrings);
          continue;
        }
        size_t afterLevel{0};
        const auto nextKey = increment(rowLevels, rowStrings, afterLevel);
        // An inclusive upper bound on the last values of the levels bounds no
        // key.
        if (nextKey == NextKey::kNone) {
          continue;
        }
        results[row].upperKey =
            encodeNextKey(rowLevels, rowStrings, nextKey, afterLevel);
      }
    }
    return results;
  }

 private:
  // Where the next key after the levels of a row lies in the order of the
  // index, as increment() finds it.
  enum class NextKey {
    // The moved levels of the row hold the next key.
    kLevels,
    // The next key follows every key whose leading levels, up to a descending
    // string that does not end with a zero byte, are those of the row. Such a
    // string has no next string.
    kAfterLevels,
    // No key follows: every level has its largest value.
    kNone,
  };

  // Writes the keys of the 'numRows' rows whose levels levelsOf() returned in
  // 'levels' and strings_, to one allocation of 'bufferAllocator'. A string
  // level makes the size of each key vary.
  void encodeStringKeys(
      std::span<uint64_t> levels,
      size_t numRows,
      std::vector<std::string_view>& encodedKeys,
      const BufferAllocator& bufferAllocator) {
    keySizes_.resize(numRows);
    size_t numBytes{0};
    for (size_t row = 0; row < numRows; ++row) {
      keySizes_[row] = keyCodec_->keySize(
          levelsOfRow(levels, row), stringsOfRow(row), levelWidths_);
      numBytes += keySizes_[row];
    }
    auto* output = static_cast<char*>(bufferAllocator(numBytes));
    if (numBytes > 0) {
      NIMBLE_CHECK_NOT_NULL(output, "Trie key allocator returned null");
    }
    encodedKeys.clear();
    encodedKeys.reserve(numRows);
    for (size_t row = 0; row < numRows; ++row) {
      keyCodec_->encodeKey(
          levelsOfRow(levels, row),
          stringsOfRow(row),
          levelWidths_,
          sortOrders_,
          output);
      encodedKeys.emplace_back(output, keySizes_[row]);
      output += keySizes_[row];
    }
  }

  // Returns the key of 'levels' and 'strings', the levels of a row.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings) const {
    return hasStringLevels_
        ? keyCodec_->encodeKey(levels, strings, levelWidths_, sortOrders_)
        : keyCodec_->encodeKey(levels, levelWidths_);
  }

  // Returns the seek target of the next key after 'levels' and 'strings', the
  // levels of a row that increment() moved to 'nextKey', with 'afterLevel'.
  std::string encodeNextKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      NextKey nextKey,
      size_t afterLevel) const {
    switch (nextKey) {
      case NextKey::kLevels:
        return encodeKey(levels, strings);
      case NextKey::kAfterLevels: {
        const auto numLevels = afterLevel + 1;
        return keyCodec_->encodeKeyAfter(
            levels.first(numLevels),
            strings.first(numLevels),
            std::span<const uint8_t>{levelWidths_}.first(numLevels),
            std::span<const SortOrder>{sortOrders_}.first(numLevels));
      }
      case NextKey::kNone:
        break;
    }
    NIMBLE_UNREACHABLE("A row without a next key has no next key to encode.");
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
    if (hasStringLevels_ && strings_.size() < numValues) {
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
      if (TrieKeyFormat::isStringLevel(levelWidths_[level])) {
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
            levelValueAt(values, row, kind, sortOrders_[level].ascending);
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
  // stored, one entry per level, or nothing without string levels.
  std::span<std::string_view> stringsOfRow(size_t row) {
    if (!hasStringLevels_) {
      return {};
    }
    const auto numLevels = columns_.size();
    return std::span<std::string_view>{strings_}.subspan(
        row * numLevels, numLevels);
  }

  // Moves 'levels' and 'strings', the levels of a row, to the next key in
  // the order of the index, and returns where it lies: the last level below
  // the largest value of its width takes its next value, and the levels after
  // it their smallest. The next value of an ascending string is the string
  // followed by a zero byte, and of a descending string the string without
  // its last zero byte, as in Velox's key encoder. A descending string that
  // does not end with a zero byte has no next string, so the next key follows
  // every key with the levels up to it, which sets 'afterLevel' to its level.
  // So the move always stops at a string level.
  NextKey increment(
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      size_t& afterLevel) {
    for (auto level = levels.size(); level-- > 0;) {
      const auto width = levelWidths_[level];
      const bool stringLevel = TrieKeyFormat::isStringLevel(width);
      if (stringLevel && !sortOrders_[level].ascending) {
        auto& value = strings[level];
        if (!value.empty() && value.back() == '\0') {
          value.remove_suffix(1);
          return NextKey::kLevels;
        }
        afterLevel = level;
        return NextKey::kAfterLevels;
      }
      if (stringLevel) {
        nextString_.assign(strings[level]);
        nextString_.push_back('\0');
        strings[level] = nextString_;
        return NextKey::kLevels;
      }
      if (levels[level] < maxLevelValue(width)) {
        ++levels[level];
        return NextKey::kLevels;
      }
      levels[level] = 0;
    }
    return NextKey::kNone;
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
  // The width in bytes of each level, or TrieKeyFormat::kStringLevelWidth.
  const std::vector<uint8_t> levelWidths_;
  // Whether a key column is a string, which makes the size of a key vary.
  const bool hasStringLevels_;
  // The size of each key, fixed by the widths of the levels. Zero with string
  // levels.
  const size_t keySize_;

  // Holds the values of the levels of the rows that the last call encodes,
  // reused across calls.
  velox::BufferPtr levels_;
  // Holds the values of the string levels of the rows that the last call
  // encodes, laid out as levels_. They point into the vectors of the call.
  std::vector<std::string_view> strings_;
  // Holds the size of the key of each row that the last encode() of string
  // levels wrote.
  std::vector<size_t> keySizes_;
  // Holds the next value of a string level that increment() moved.
  std::string nextString_;
};

// Calls 'function' with the unsigned integer type of an integral level 'width'
// bytes wide, and returns what it returns.
template <typename Function>
auto dispatchLevelType(uint8_t width, Function&& function) {
  switch (width) {
    case sizeof(uint8_t):
      return function.template operator()<uint8_t>();
    case sizeof(uint16_t):
      return function.template operator()<uint16_t>();
    case sizeof(uint32_t):
      return function.template operator()<uint32_t>();
    case sizeof(uint64_t):
      return function.template operator()<uint64_t>();
    default:
      NIMBLE_UNREACHABLE("Unsupported trie key level width: {}", width);
  }
}

// Writes 'value', the value of an integral level 'width' bytes wide, to 'key'
// big-endian, and returns the position after it.
char* writeIntegralLevel(uint64_t value, uint8_t width, char* key) {
  dispatchLevelType(width, [&]<typename T>() {
    folly::storeUnaligned<T>(key, folly::Endian::big(static_cast<T>(value)));
  });
  return key + width;
}

// Returns the value of an integral level from the 'width' big-endian bytes at
// 'key'.
uint64_t readIntegralLevel(const char* key, uint8_t width) {
  return dispatchLevelType(width, [&]<typename T>() -> uint64_t {
    return folly::Endian::big(folly::loadUnaligned<T>(key));
  });
}

// Nimble's key encoding: for each level, a zero null indicator and the value
// big-endian, which sorts bytewise. A string level holds its string as
// KeyString encodes it in the order of the level. Without string levels it
// takes only complete keys. With them it also takes the targets of
// encodeKeyAfter(): a null indicator of 01, a null, which sorts after every
// value, or bytes after a complete key.
class NimbleTrieKeyCodec final : public TrieKeyCodec {
 public:
  size_t keySize(std::span<const uint8_t> levelWidths) const override {
    size_t bytes{0};
    for (const auto width : levelWidths) {
      bytes += 1 + width;
    }
    return bytes;
  }

  void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths,
      char* key) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelWidths.size());
    for (size_t level = 0; level < levels.size(); ++level) {
      *key++ = '\0';
      key = writeIntegralLevel(levels[level], levelWidths[level], key);
    }
  }

  void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths,
      char* keys) const override {
    const auto numLevels = levelWidths.size();
    NIMBLE_CHECK_GT(numLevels, 0);
    NIMBLE_CHECK_EQ(levels.size() % numLevels, 0);
    const auto size = keySize(levelWidths);
    // Writes a level of every key before the next level, so that the width of
    // the level is looked up once and not once per key.
    for (size_t level = 0; level < numLevels; ++level) {
      const auto width = levelWidths[level];
      dispatchLevelType(width, [&]<typename T>() {
        auto* key = keys;
        for (size_t offset = level; offset < levels.size();
             offset += numLevels) {
          *key = '\0';
          folly::storeUnaligned<T>(
              key + 1, folly::Endian::big(static_cast<T>(levels[offset])));
          key += size;
        }
      });
      keys += 1 + width;
    }
  }

  bool parseKey(
      std::string_view target,
      std::span<const uint8_t> levelWidths,
      std::span<uint64_t> levels) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelWidths.size());
    NIMBLE_CHECK_EQ(
        target.size(),
        keySize(levelWidths),
        "TrieKeyReader requires a complete encoded key.");
    size_t offset{0};
    for (size_t level = 0; level < levelWidths.size(); ++level) {
      NIMBLE_CHECK_EQ(
          target[offset],
          0,
          "TrieKeyReader requires non-null encoded key components.");
      const auto width = levelWidths[level];
      levels[level] = readIntegralLevel(target.data() + offset + 1, width);
      offset += 1 + width;
    }
    return false;
  }

  size_t keySize(
      std::span<const uint64_t> /*levels*/,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths) const override {
    NIMBLE_CHECK_EQ(strings.size(), levelWidths.size());
    size_t bytes{0};
    for (size_t level = 0; level < levelWidths.size(); ++level) {
      const auto width = levelWidths[level];
      bytes += 1 +
          (TrieKeyFormat::isStringLevel(width)
               ? KeyString::encodedSize(strings[level])
               : width);
    }
    return bytes;
  }

  void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders,
      char* key) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelWidths.size());
    NIMBLE_CHECK_EQ(strings.size(), levelWidths.size());
    NIMBLE_CHECK_EQ(sortOrders.size(), levelWidths.size());
    for (size_t level = 0; level < levels.size(); ++level) {
      *key++ = '\0';
      const auto width = levelWidths[level];
      key = TrieKeyFormat::isStringLevel(width)
          ? KeyString::encode(
                strings[level],
                /*descending=*/!sortOrders[level].ascending,
                key)
          : writeIntegralLevel(levels[level], width, key);
    }
  }

  std::string encodeKeyAfter(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders) const override {
    std::string target(keySize(levels, strings, levelWidths) + 1, '\0');
    encodeKey(levels, strings, levelWidths, sortOrders, target.data());
    target.back() = kNullIndicator;
    return target;
  }

  ParsedKey parseKey(
      std::string_view target,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders,
      velox::memory::MemoryPool* pool,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      velox::BufferPtr& buffer) const override {
    NIMBLE_CHECK_EQ(levels.size(), levelWidths.size());
    NIMBLE_CHECK_EQ(strings.size(), levelWidths.size());
    NIMBLE_CHECK_EQ(sortOrders.size(), levelWidths.size());
    size_t offset{0};
    for (size_t level = 0; level < levelWidths.size(); ++level) {
      NIMBLE_CHECK_LT(
          offset,
          target.size(),
          "TrieKeyReader requires a complete encoded key.");
      // A null sorts after every value, so the target sorts after every key
      // with the levels before it, whatever follows.
      if (target[offset] == kNullIndicator) {
        return ParsedKey{.numLevels = level, .after = true};
      }
      NIMBLE_CHECK_EQ(
          target[offset],
          0,
          "TrieKeyReader requires a null indicator of 0 or 1 in a key.");
      ++offset;
      const auto width = levelWidths[level];
      if (TrieKeyFormat::isStringLevel(width)) {
        strings[level] = KeyString::decode(
            target,
            /*descending=*/!sortOrders[level].ascending,
            pool,
            offset,
            buffer);
        continue;
      }
      NIMBLE_CHECK_LE(
          offset + width,
          target.size(),
          "TrieKeyReader requires a complete encoded key.");
      levels[level] = readIntegralLevel(target.data() + offset, width);
      offset += width;
    }
    // Bytes after a complete key sort it after the key and before the keys
    // after it, which no key starts with.
    return ParsedKey{
        .numLevels = levelWidths.size(), .after = offset < target.size()};
  }

 private:
  // The null indicator of a null in Velox's key encoding, nulls last.
  static constexpr char kNullIndicator{'\1'};
};

} // namespace

const std::shared_ptr<const TrieKeyCodec>& nimbleKeyCodec() {
  static const std::shared_ptr<const TrieKeyCodec> keyCodec =
      std::make_shared<const NimbleTrieKeyCodec>();
  return keyCodec;
}

std::string TrieKeyCodec::encodeKey(
    std::span<const uint64_t> levels,
    std::span<const uint8_t> levelWidths) const {
  std::string key(keySize(levelWidths), '\0');
  encodeKey(levels, levelWidths, key.data());
  return key;
}

void TrieKeyCodec::encodeKeys(
    std::span<const uint64_t> levels,
    std::span<const uint8_t> levelWidths,
    char* keys) const {
  const auto numLevels = levelWidths.size();
  NIMBLE_CHECK_GT(numLevels, 0);
  NIMBLE_CHECK_EQ(levels.size() % numLevels, 0);
  const auto size = keySize(levelWidths);
  for (size_t offset = 0; offset < levels.size(); offset += numLevels) {
    encodeKey(levels.subspan(offset, numLevels), levelWidths, keys);
    keys += size;
  }
}

size_t TrieKeyCodec::keySize(
    std::span<const uint64_t> /*levels*/,
    std::span<const std::string_view> /*strings*/,
    std::span<const uint8_t> /*levelWidths*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

void TrieKeyCodec::encodeKey(
    std::span<const uint64_t> /*levels*/,
    std::span<const std::string_view> /*strings*/,
    std::span<const uint8_t> /*levelWidths*/,
    std::span<const SortOrder> /*sortOrders*/,
    char* /*key*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

std::string TrieKeyCodec::encodeKey(
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings,
    std::span<const uint8_t> levelWidths,
    std::span<const SortOrder> sortOrders) const {
  std::string key(keySize(levels, strings, levelWidths), '\0');
  encodeKey(levels, strings, levelWidths, sortOrders, key.data());
  return key;
}

std::string TrieKeyCodec::encodeKeyAfter(
    std::span<const uint64_t> /*levels*/,
    std::span<const std::string_view> /*strings*/,
    std::span<const uint8_t> /*levelWidths*/,
    std::span<const SortOrder> /*sortOrders*/) const {
  NIMBLE_NOT_IMPLEMENTED("Trie key codec does not support string levels.");
}

TrieKeyCodec::ParsedKey TrieKeyCodec::parseKey(
    std::string_view /*target*/,
    std::span<const uint8_t> /*levelWidths*/,
    std::span<const SortOrder> /*sortOrders*/,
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
