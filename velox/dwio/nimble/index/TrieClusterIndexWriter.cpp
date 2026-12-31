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

#include "velox/dwio/nimble/index/TrieClusterIndexWriter.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "folly/ScopeGuard.h"
#include "folly/String.h"
#include "velox/buffer/Buffer.h"
#include "velox/common/Casts.h"
#include "velox/common/base/SimdUtil.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/FsstEncoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/index/ClusterIndexConfig.h"
#include "velox/dwio/nimble/index/KeyChunkBuilder.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::nimble::index {
namespace {

// Returns explicit sort orders, defaulting every key column to ascending.
std::vector<SortOrder> getSortOrders(const ClusterIndexConfig& config) {
  NIMBLE_USER_CHECK(
      config.sortOrders.empty() ||
          config.sortOrders.size() == config.columns.size(),
      "Cluster index columns and sort orders must have the same size");
  if (!config.sortOrders.empty()) {
    return config.sortOrders;
  }
  return std::vector<SortOrder>(
      config.columns.size(), SortOrder{.ascending = true});
}

// Candidate encodings of every key sequence. PartitionedEliasFano stores a
// level's concatenated runs, which are no longer monotone as a whole. Sequence
// stores a sequence that grows by a constant step, such as the child offsets of
// a level whose values each have one child. RLE stores a level that repeats a
// value across consecutive parents, such as the version columns below a key
// whose values each have one child.
constexpr std::array<EncodingType, 7> kLevelEncodings{
    EncodingType::Constant,
    EncodingType::EliasFano,
    EncodingType::FixedBitWidth,
    EncodingType::Trivial,
    EncodingType::PartitionedEliasFano,
    EncodingType::Sequence,
    EncodingType::RLE,
};

// Selects the encoding of the strings of a level as its base does, but tries
// Fsst only on strings with enough distinct bytes.
class StringLevelEncodingSelectionPolicy final
    : public ManualEncodingSelectionPolicy<std::string_view> {
 public:
  using ManualEncodingSelectionPolicy::ManualEncodingSelectionPolicy;

 protected:
  std::optional<EncodingSelectionResult> estimateCandidateSize(
      EncodingType encodingType,
      std::span<const std::string_view> strings,
      const Statistics<std::string_view>& statistics,
      size_t numStrings,
      const Encoding::Options& options) override {
    if (encodingType == EncodingType::Fsst &&
        statistics.uniqueCounts().value().uniqueStringBytes() < kMinFsstBytes) {
      return std::nullopt;
    }
    return ManualEncodingSelectionPolicy::estimateCandidateSize(
        encodingType, strings, statistics, numStrings, options);
  }

 private:
  // Fewer distinct bytes seldom outweigh the symbol table that Fsst stores with
  // them, and the estimate of its size, which compresses a sample, would slow
  // every write of such a chunk.
  static constexpr uint64_t kMinFsstBytes{1'024};
};

// Returns 'encodingTypes', each at read factor 1.0.
std::vector<std::pair<EncodingType, float>> equalReadFactors(
    std::span<const EncodingType> encodingTypes) {
  std::vector<std::pair<EncodingType, float>> readFactors;
  readFactors.reserve(encodingTypes.size());
  for (const auto encodingType : encodingTypes) {
    readFactors.emplace_back(encodingType, 1.0f);
  }
  return readFactors;
}

// Returns whether adjacent keys satisfy the configured duplicate policy.
bool isKeyOrdered(int32_t comparison, bool noDuplicateKey) {
  return noDuplicateKey ? comparison > 0 : comparison >= 0;
}

// Returns the configured read factors of the sequences of integers in key
// chunks, or those of kLevelEncodings when none are configured. Throws when
// they name an encoding that the selection does not support.
std::vector<std::pair<EncodingType, float>> keySequenceEncodingReadFactors(
    const ClusterIndexConfig& config) {
  const auto possibleEncodings =
      ManualEncodingSelectionPolicyFactory::possibleEncodings();
  for (const auto& [encoding, readFactor] : config.trieKeyEncodingReadFactors) {
    NIMBLE_USER_CHECK(
        std::find(
            possibleEncodings.begin(), possibleEncodings.end(), encoding) !=
            possibleEncodings.end(),
        "Trie key read factors name an encoding the selection does not support: {}",
        encoding);
  }
  return config.trieKeyEncodingReadFactors.empty()
      ? equalReadFactors(kLevelEncodings)
      : config.trieKeyEncodingReadFactors;
}

// Reports an order violation using normalized key components, formatted by
// formatKeyComponents().
[[noreturn]] void failKeyOrder(
    bool noDuplicateKey,
    size_t currIndex,
    std::string_view currKey,
    size_t prevIndex,
    std::string_view prevKey) {
  NIMBLE_USER_FAIL(
      noDuplicateKey
          ? "Encoded keys must be in strictly ascending order (duplicates are not allowed). "
            "Key at index {} (components: [{}]) is not greater than key at index {} (components: [{}])"
          : "Encoded keys must be in ascending order. "
            "Key at index {} (components: [{}]) is less than key at index {} (components: [{}])",
      currIndex,
      currKey,
      prevIndex,
      prevKey);
}

// Returns the normalized key components of a key for an order error: the value
// of each integral level in decimal, and the bytes of each string level in hex,
// as the flat key builder prints keys. 'levelWidths' marks the string levels.
std::string formatKeyComponents(
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings,
    std::span<const uint8_t> levelWidths) {
  std::vector<std::string> components;
  components.reserve(levelWidths.size());
  for (size_t level = 0; level < levelWidths.size(); ++level) {
    components.emplace_back(
        TrieKeyFormat::isStringLevel(levelWidths[level])
            ? "0x" + folly::hexlify(strings[level])
            : std::to_string(levels[level]));
  }
  return folly::join(", ", components);
}

// Holds the values of a VARCHAR or VARBINARY key column: the bytes of each row
// after those of the row before, and the end offset of each row in them.
class StringKeyColumn {
 public:
  explicit StringKeyColumn(velox::memory::MemoryPool* pool)
      : bytes_{pool}, ends_{pool} {}

  // Returns the number of rows.
  size_t size() const {
    return ends_.size();
  }

  // Returns the string of 'row', which stays valid until the next append() or
  // clear().
  std::string_view at(size_t row) const {
    NIMBLE_DCHECK_LT(row, ends_.size());
    const auto begin = row == 0 ? 0 : ends_[row - 1];
    return {bytes_.data() + begin, ends_[row] - begin};
  }

  // Makes room for 'numRows' more rows of 'numBytes' bytes in all, growing at
  // least twofold, so that appends take amortized constant time.
  void reserve(size_t numRows, size_t numBytes) {
    grow(bytes_, bytes_.size() + numBytes);
    grow(ends_, ends_.size() + numRows);
  }

  // Appends 'value' as the string of the next row.
  void append(std::string_view value) {
    const auto offset = bytes_.size();
    bytes_.resize(offset + value.size());
    std::copy(value.begin(), value.end(), bytes_.data() + offset);
    ends_.push_back(bytes_.size());
  }

  // Drops every row and keeps the memory.
  void clear() {
    bytes_.resize(0);
    ends_.resize(0);
  }

 private:
  // Grows the capacity of 'values' to at least 'size' and at least twice its
  // capacity, unless it already holds 'size'.
  template <typename T>
  static void grow(Vector<T>& values, size_t size) {
    if (size > values.capacity()) {
      values.reserve(std::max<size_t>(size, 2 * values.capacity()));
    }
  }

  Vector<char> bytes_;
  Vector<uint64_t> ends_;
};

class TrieKeyChunkBuilder final : public KeyChunkBuilder {
 public:
  TrieKeyChunkBuilder(
      std::shared_ptr<const TrieKeyCodec> keyCodec,
      const velox::RowTypePtr& inputType,
      std::span<const velox::column_index_t> keyColumnIndices,
      std::span<const SortOrder> sortOrders,
      bool enforceKeyOrder,
      bool noDuplicateKey,
      std::vector<std::pair<EncodingType, float>> levelEncodingReadFactors,
      velox::memory::MemoryPool* pool)
      : keyCodec_{velox::checkedNotNull(std::move(keyCodec))},
        keyColumnIndices_{keyColumnIndices.begin(), keyColumnIndices.end()},
        sortOrders_{sortOrders.begin(), sortOrders.end()},
        noDuplicateKey_{noDuplicateKey},
        levelEncodingReadFactors_{std::move(levelEncodingReadFactors)},
        encodingPolicyFactory_{
            levelEncodingReadFactors_,
            /*compressionOptions=*/std::nullopt},
        childBuffer_{*velox::checkedNotNull(pool)} {
    NIMBLE_CHECK_NOT_NULL(pool);
    NIMBLE_USER_CHECK(
        enforceKeyOrder, "Trie key chunks require enforceKeyOrder=true.");
    NIMBLE_CHECK_EQ(keyColumnIndices_.size(), sortOrders_.size());
    NIMBLE_USER_CHECK_LE(
        keyColumnIndices_.size(),
        std::numeric_limits<uint8_t>::max(),
        "Trie key chunks support at most 255 columns.");
    keyColumns_.reserve(keyColumnIndices_.size());
    stringColumns_.reserve(keyColumnIndices_.size());
    keyColumnKinds_.reserve(keyColumnIndices_.size());
    levelWidths_.reserve(keyColumnIndices_.size());
    for (size_t level = 0; level < keyColumnIndices_.size(); ++level) {
      const auto columnIndex = keyColumnIndices_[level];
      const auto& columnType = inputType->childAt(columnIndex);
      const auto kind = columnType->kind();
      if (kind == velox::TypeKind::VARCHAR ||
          kind == velox::TypeKind::VARBINARY) {
        NIMBLE_USER_CHECK(
            sortOrders_[level].ascending,
            "Trie key string column must be ascending: '{}'.",
            inputType->nameOf(columnIndex));
        levelWidths_.push_back(TrieKeyFormat::kStringLevelWidth);
        hasStringLevels_ = true;
      } else {
        NIMBLE_USER_CHECK(
            kind == velox::TypeKind::BOOLEAN ||
                kind == velox::TypeKind::TINYINT ||
                kind == velox::TypeKind::SMALLINT ||
                kind == velox::TypeKind::INTEGER ||
                kind == velox::TypeKind::BIGINT,
            "Trie key column must be integral or a string: '{}', type {}.",
            inputType->nameOf(columnIndex),
            kind);
        levelWidths_.push_back(
            static_cast<uint8_t>(columnType->cppSizeInBytes()));
      }
      keyColumnKinds_.push_back(kind);
      keyColumns_.emplace_back(pool);
      stringColumns_.emplace_back(pool);
    }
    index_.levels.resize(keyColumns_.size());
    fsstSymbolTableCaches_.resize(keyColumns_.size());
    encodedLevelKeySequences_.reserve(keyColumns_.size());
    encodedLevelOffsetSequences_.reserve(keyColumns_.size());
  }

  void append(const velox::VectorPtr& input) override {
    const auto* row = input->asChecked<velox::RowVector>();
    const auto newKeyStart = size();
    for (size_t level = 0; level < keyColumnIndices_.size(); ++level) {
      velox::DecodedVector decoded(*row->childAt(keyColumnIndices_.at(level)));
      if (isStringLevel(level)) {
        appendStringColumn(decoded, input->size(), stringColumns_.at(level));
        continue;
      }
      auto& keyColumn = keyColumns_.at(level);
      VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
          appendKeyColumn,
          keyColumnKinds_.at(level),
          decoded,
          sortOrders_.at(level).ascending,
          input->size(),
          keyColumn);
    }
    numRows_ += static_cast<size_t>(input->size());
    validateOrder(newKeyStart);
  }

  size_t size() const override {
    return numRows_;
  }

  std::string keyAt(size_t row) const override {
    NIMBLE_CHECK_LT(row, size());
    if (!hasStringLevels_) {
      return keyCodec_->encodeKey(keyColumnsAt(row), levelWidths_);
    }
    return keyCodec_->encodeKey(
        keyColumnsAt(row), stringsAt(row), levelWidths_);
  }

  std::string_view encode(size_t offset, uint32_t count, Buffer& buffer)
      const override {
    NIMBLE_CHECK_GT(count, 0);
    NIMBLE_CHECK_LE(offset + count, size());
    resetScratch();
    SCOPE_EXIT {
      resetScratch();
    };
    buildIndex(offset, count);
    encodeIndex();
    return serializeIndex(count, buffer);
  }

  void clear() override {
    for (auto& keyColumn : keyColumns_) {
      keyColumn.resize(0);
    }
    for (auto& stringColumn : stringColumns_) {
      stringColumn.clear();
    }
    numRows_ = 0;
    resetScratch();
  }

 private:
  // Levels are ordered from the first key column to the leaf key column.
  struct Index {
    struct Level {
      // Distinct values at this level, concatenated across parent groups.
      // Empty for a string level.
      std::vector<uint64_t> values;
      // The same for a string level, whose strings lie in its column. Empty for
      // an integral level.
      std::vector<std::string_view> strings;
      // For non-leaf levels, ranges in the next level. For the leaf level,
      // source-row ranges for each complete key.
      std::vector<uint32_t> childOffsets;

      // Returns the number of distinct values.
      size_t numValues() const {
        return values.size() + strings.size();
      }
    };

    std::vector<Level> levels;

    // Returns whether any complete key appears in multiple source rows.
    bool hasDuplicateKeys() const {
      NIMBLE_CHECK(!levels.empty());
      const auto& leaf = levels.at(levels.size() - 1);
      NIMBLE_CHECK(!leaf.childOffsets.empty());
      return leaf.numValues() !=
          leaf.childOffsets.at(leaf.childOffsets.size() - 1);
    }
  };

  // The levels of a buffered key that later keys must follow: the value of
  // each integral level and the string of each string level, one entry per
  // level.
  struct LastKey {
    std::vector<uint64_t> levels;
    std::vector<std::string> strings;
  };

  // Returns whether 'level' holds a VARCHAR or VARBINARY key column.
  bool isStringLevel(size_t level) const {
    return hasStringLevels_ &&
        TrieKeyFormat::isStringLevel(levelWidths_.at(level));
  }

  // Encodes one sequence, which holds every run of a level or the child
  // offsets into it, with the encoding that 'policy' selects.
  // 'fsstSymbolTableCache' is as in Encoding::Options.
  template <typename T>
  std::string_view encodeSequence(
      std::span<const T> values,
      std::unique_ptr<EncodingSelectionPolicy<T>> policy,
      FsstSymbolTableCache* fsstSymbolTableCache) const {
    NIMBLE_CHECK(!values.empty());
    return EncodingFactory::encode<T>(
        std::move(policy),
        values,
        childBuffer_,
        // Key chunks stay resident, so the bytes that exact bit widths save
        // over byte-rounded FixedBitWidth and PFOR are memory saved.
        Encoding::Options{
            .fsstSymbolTableCache = fsstSymbolTableCache,
            .fixedBitWidthUseExactBits = true});
  }

  // Encodes the values of an integral level, or child offsets.
  template <typename T>
  std::string_view encodeIntegers(std::span<const T> values) const {
    auto policy = encodingPolicyFactory_.createPolicy(TypeTraits<T>::dataType);
    return encodeSequence<T>(
        values,
        std::unique_ptr<EncodingSelectionPolicy<T>>(
            static_cast<EncodingSelectionPolicy<T>*>(policy.release())),
        /*fsstSymbolTableCache=*/nullptr);
  }

  // Encodes the strings of string level 'level'.
  std::string_view encodeStrings(size_t level) const {
    // Dictionary stores a string that several parents own once, and Fsst
    // compresses strings that share substrings.
    static constexpr std::array<EncodingType, 4> kStringLevelEncodings{
        EncodingType::Constant,
        EncodingType::Dictionary,
        EncodingType::Fsst,
        EncodingType::Trivial,
    };
    return encodeSequence<std::string_view>(
        index_.levels.at(level).strings,
        std::make_unique<StringLevelEncodingSelectionPolicy>(
            equalReadFactors(kStringLevelEncodings),
            /*compressionOptions=*/std::nullopt,
            /*identifier=*/std::nullopt,
            /*nestedEncodingReadFactors=*/levelEncodingReadFactors_),
        &fsstSymbolTableCaches_.at(level));
  }

  template <typename T>
  std::span<const T> physicalValues(std::span<const uint64_t> values) const {
    if constexpr (std::is_same_v<T, uint64_t>) {
      return values;
    }
    const auto bytes = values.size() * sizeof(T);
    if (physicalValuesBuffer_ == nullptr ||
        physicalValuesBuffer_->capacity() < bytes) {
      physicalValuesBuffer_ = velox::AlignedBuffer::allocate<char>(
          bytes, &childBuffer_.getMemoryPool());
    }
    physicalValuesBuffer_->setSize(bytes);
    auto* output = physicalValuesBuffer_->asMutable<T>();
    NIMBLE_CHECK_NOT_NULL(output);
    for (size_t i = 0; i < values.size(); ++i) {
      output[i] = static_cast<T>(values[i]);
    }
    return {output, values.size()};
  }

  // Encodes the child offsets into 'level', then the values of 'level'.
  template <typename T>
  void encodeIndexLevel(size_t level) const {
    if (level > 0) {
      encodedLevelOffsetSequences_.push_back(
          encodeIntegers<uint32_t>(index_.levels.at(level - 1).childOffsets));
    }
    if constexpr (std::is_same_v<T, std::string_view>) {
      encodedLevelKeySequences_.push_back(encodeStrings(level));
    } else {
      encodedLevelKeySequences_.push_back(
          encodeIntegers<T>(physicalValues<T>(index_.levels.at(level).values)));
    }
  }

  // Clears per-encode state while retaining allocated capacity for reuse.
  void resetScratch() const {
    for (auto& level : index_.levels) {
      level.values.clear();
      level.strings.clear();
      level.childOffsets.clear();
    }
    childBuffer_.reset();
    encodedLevelKeySequences_.clear();
    encodedLevelOffsetSequences_.clear();
  }

  // Returns the first key level where 'row' of the chunk, whose rows start at
  // 'offset' of the key columns, differs from the row before it, or the level
  // count when it repeats the complete key. Returns zero for the first row of
  // the chunk, as the row before it belongs to another chunk.
  uint32_t getNextLevel(size_t offset, uint32_t row) const {
    if (row == 0) {
      return 0;
    }
    const auto numLevels = static_cast<uint32_t>(keyColumns_.size());
    // This runs for each row, and checking every level for strings is slow, so
    // keys of integers only take a loop of their own.
    if (!hasStringLevels_) {
      for (uint32_t level = 0; level < numLevels; ++level) {
        const auto* values = keyColumns_[level].data() + offset;
        if (values[row] != values[row - 1]) {
          NIMBLE_USER_CHECK_GT(
              values[row],
              values[row - 1],
              "TrieKeyReader rows must be non-decreasing.");
          return level;
        }
      }
      return numLevels;
    }
    for (uint32_t level = 0; level < numLevels; ++level) {
      const auto comparison =
          compareLevel(level, offset + row, offset + row - 1);
      if (comparison != 0) {
        NIMBLE_USER_CHECK_GT(
            comparison, 0, "TrieKeyReader rows must be non-decreasing.");
        return level;
      }
    }
    return numLevels;
  }

  // Builds distinct level values and their outgoing child or row ranges for the
  // 'numRows' rows of the key columns from 'offset'.
  void buildIndex(size_t offset, uint32_t numRows) const {
    const auto numLevels = static_cast<uint32_t>(keyColumns_.size());
    for (auto& level : index_.levels) {
      level.childOffsets.push_back(0);
    }

    for (uint32_t row = 0; row < numRows; ++row) {
      // The first level whose value differs from the previous row starts a new
      // subtree, and every level below it starts a new value too. No differing
      // level means the row repeats the previous key, extending the leaf run.
      for (uint32_t level = getNextLevel(offset, row); level < numLevels;
           ++level) {
        auto& indexLevel = index_.levels.at(level);
        if (row > 0) {
          const auto childEnd = level + 1 < numLevels
              ? index_.levels.at(level + 1).numValues()
              : row;
          indexLevel.childOffsets.push_back(static_cast<uint32_t>(childEnd));
        }
        if (isStringLevel(level)) {
          indexLevel.strings.push_back(
              stringColumns_.at(level).at(offset + row));
        } else {
          indexLevel.values.push_back(keyColumns_.at(level)[offset + row]);
        }
      }
    }

    for (uint32_t level = 0; level < numLevels; ++level) {
      const auto childEnd = level + 1 < numLevels
          ? index_.levels.at(level + 1).numValues()
          : numRows;
      index_.levels.at(level).childOffsets.push_back(
          static_cast<uint32_t>(childEnd));
    }
  }

  // Encodes each level's values and the child offsets into each level as one
  // sequence apiece, in TrieKeyFormat order.
  void encodeIndex() const {
    const auto numLevels = index_.levels.size();
    NIMBLE_CHECK(encodedLevelKeySequences_.empty());
    NIMBLE_CHECK(encodedLevelOffsetSequences_.empty());
    for (size_t level = 0; level < numLevels; ++level) {
      switch (levelWidths_.at(level)) {
        case TrieKeyFormat::kStringLevelWidth:
          encodeIndexLevel<std::string_view>(level);
          break;
        case sizeof(uint8_t):
          encodeIndexLevel<uint8_t>(level);
          break;
        case sizeof(uint16_t):
          encodeIndexLevel<uint16_t>(level);
          break;
        case sizeof(uint32_t):
          encodeIndexLevel<uint32_t>(level);
          break;
        case sizeof(uint64_t):
          encodeIndexLevel<uint64_t>(level);
          break;
        default:
          NIMBLE_UNREACHABLE(
              "Unsupported trie key width: {}", levelWidths_.at(level));
      }
    }
    if (index_.hasDuplicateKeys()) {
      // Leaf offsets map each distinct complete key to its source-row range.
      // Without duplicates this mapping is identity and need not be stored.
      encodedLevelOffsetSequences_.push_back(
          encodeIntegers<uint32_t>(
              index_.levels.at(numLevels - 1).childOffsets));
    }
  }

  // Serializes the in-memory index of 'numRows' rows and encoded sequences into
  // `buffer`.
  std::string_view serializeIndex(uint32_t numRows, Buffer& buffer) const {
    const auto numLevels = static_cast<uint32_t>(index_.levels.size());
    // Serialized layout:
    // [version:u8][levels:u8][rowCount:u32]
    // [physicalWidth:u8] * levels
    // [valueCount:u32] * levels
    // [sequenceSize:u32][encodedSequenceBytes] * sequences
    uint64_t encodingBytes = TrieKeyFormat::kHeaderSize +
        numLevels * sizeof(uint8_t) + numLevels * sizeof(uint32_t);
    for (const auto sequence : encodedLevelKeySequences_) {
      encodingBytes += sizeof(uint32_t) + sequence.size();
    }
    for (const auto sequence : encodedLevelOffsetSequences_) {
      encodingBytes += sizeof(uint32_t) + sequence.size();
    }
    NIMBLE_CHECK_LE(encodingBytes, std::numeric_limits<uint32_t>::max());
    const auto encodedSize = static_cast<uint32_t>(encodingBytes);

    char* const reserved = &*velox::checkedNotNull(buffer.reserve(encodedSize));
    char* position = reserved;
    encoding::write<uint8_t>(TrieKeyFormat::kVersion, position);
    encoding::write<uint8_t>(static_cast<uint8_t>(numLevels), position);
    encoding::writeUint32(numRows, position);
    for (const auto width : levelWidths_) {
      encoding::write<uint8_t>(width, position);
    }
    for (uint32_t level = 0; level < numLevels; ++level) {
      encoding::writeUint32(
          static_cast<uint32_t>(index_.levels.at(level).numValues()), position);
    }
    const auto writeSequence = [&](std::string_view sequence) {
      NIMBLE_CHECK(!sequence.empty());
      encoding::writeString(sequence, position);
    };
    writeSequence(encodedLevelKeySequences_.at(0));
    for (uint32_t level = 1; level < numLevels; ++level) {
      writeSequence(encodedLevelOffsetSequences_.at(level - 1));
      writeSequence(encodedLevelKeySequences_.at(level));
    }
    if (index_.hasDuplicateKeys()) {
      writeSequence(encodedLevelOffsetSequences_.back());
    }
    return {reserved, encodedSize};
  }

  template <velox::TypeKind kind>
  static void appendKeyColumn(
      const velox::DecodedVector& decoded,
      bool ascending,
      velox::vector_size_t size,
      Vector<uint64_t>& output) {
    if constexpr (
        kind == velox::TypeKind::BOOLEAN || kind == velox::TypeKind::TINYINT ||
        kind == velox::TypeKind::SMALLINT || kind == velox::TypeKind::INTEGER ||
        kind == velox::TypeKind::BIGINT) {
      using T = typename velox::TypeTraits<kind>::NativeType;
      const auto outputOffset = output.size();
      output.resize(outputOffset + size);
      auto* outputValues = output.data() + outputOffset;
      if (decoded.isConstantMapping()) {
        velox::simd::simdFill(
            outputValues,
            TrieKeyFormat::normalizeKeyValue(decoded.valueAt<T>(0), ascending),
            static_cast<uint32_t>(size));
        return;
      }
      if (decoded.isIdentityMapping()) {
        if constexpr (kind == velox::TypeKind::BOOLEAN) {
          const auto* inputValues =
              velox::checkedNotNull(decoded.data<uint64_t>());
          for (velox::vector_size_t row = 0; row < size; ++row) {
            outputValues[row] = TrieKeyFormat::normalizeKeyValue(
                velox::bits::isBitSet(inputValues, row), ascending);
          }
        } else {
          const auto* inputValues = velox::checkedNotNull(decoded.data<T>());
          for (velox::vector_size_t row = 0; row < size; ++row) {
            outputValues[row] =
                TrieKeyFormat::normalizeKeyValue(inputValues[row], ascending);
          }
        }
        return;
      }
      for (velox::vector_size_t row = 0; row < size; ++row) {
        outputValues[row] = TrieKeyFormat::normalizeKeyValue(
            decoded.valueAt<T>(row), ascending);
      }
      return;
    }
    NIMBLE_UNREACHABLE("Unsupported trie key type: {}.", kind);
  }

  // Appends the 'size' strings of 'decoded' to 'output'.
  static void appendStringColumn(
      const velox::DecodedVector& decoded,
      velox::vector_size_t size,
      StringKeyColumn& output) {
    size_t numBytes{0};
    for (velox::vector_size_t row = 0; row < size; ++row) {
      numBytes += decoded.valueAt<velox::StringView>(row).size();
    }
    output.reserve(static_cast<size_t>(size), numBytes);
    for (velox::vector_size_t row = 0; row < size; ++row) {
      // A short string lies inline in its StringView, so the copy is read
      // while it lives.
      const auto value = decoded.valueAt<velox::StringView>(row);
      output.append({value.data(), value.size()});
    }
  }

  // Returns the value of each integral level of 'row', and zero for each
  // string level.
  std::vector<uint64_t> keyColumnsAt(size_t row) const {
    std::vector<uint64_t> keyComponents;
    keyComponents.reserve(keyColumns_.size());
    for (size_t level = 0; level < keyColumns_.size(); ++level) {
      if (isStringLevel(level)) {
        keyComponents.emplace_back(0);
        continue;
      }
      const auto& keyColumn = keyColumns_[level];
      NIMBLE_CHECK_LT(row, keyColumn.size());
      keyComponents.emplace_back(keyColumn[row]);
    }
    return keyComponents;
  }

  // Returns the string of each string level of 'row', and an empty string for
  // each integral level, or nothing without string levels. The strings stay
  // valid until the next append() or clear().
  std::vector<std::string_view> stringsAt(size_t row) const {
    if (!hasStringLevels_) {
      return {};
    }
    std::vector<std::string_view> strings(keyColumns_.size());
    for (size_t level = 0; level < keyColumns_.size(); ++level) {
      if (isStringLevel(level)) {
        strings[level] = stringColumns_[level].at(row);
      }
    }
    return strings;
  }

  // Returns the levels of 'row' for an order error.
  std::string formatRowKey(size_t row) const {
    return formatKeyComponents(keyColumnsAt(row), stringsAt(row), levelWidths_);
  }

  // Returns the levels of lastKey_ for an order error.
  std::string formatLastKey() const {
    NIMBLE_CHECK(lastKey_.has_value());
    const std::vector<std::string_view> strings{
        lastKey_->strings.begin(), lastKey_->strings.end()};
    return formatKeyComponents(lastKey_->levels, strings, levelWidths_);
  }

  // Returns the order of the strings or the values of 'level' of 'leftRow' and
  // 'rightRow': negative, zero or positive.
  int32_t compareLevel(size_t level, size_t leftRow, size_t rightRow) const {
    if (isStringLevel(level)) {
      const auto& column = stringColumns_.at(level);
      return column.at(leftRow).compare(column.at(rightRow));
    }
    const auto& keyColumn = keyColumns_.at(level);
    const auto leftValue = keyColumn[leftRow];
    const auto rightValue = keyColumn[rightRow];
    if (leftValue == rightValue) {
      return 0;
    }
    return leftValue < rightValue ? -1 : 1;
  }

  int32_t compareRowKeys(size_t leftRow, size_t rightRow) const {
    NIMBLE_CHECK_LT(leftRow, size());
    NIMBLE_CHECK_LT(rightRow, size());
    // Keys of integers only take a loop of their own, as in getNextLevel().
    if (!hasStringLevels_) {
      for (const auto& keyColumn : keyColumns_) {
        const auto leftValue = keyColumn[leftRow];
        const auto rightValue = keyColumn[rightRow];
        if (leftValue != rightValue) {
          return leftValue < rightValue ? -1 : 1;
        }
      }
      return 0;
    }
    for (size_t level = 0; level < keyColumns_.size(); ++level) {
      const auto comparison = compareLevel(level, leftRow, rightRow);
      if (comparison != 0) {
        return comparison;
      }
    }
    return 0;
  }

  int32_t compareRowKeys(size_t row, const LastKey& key) const {
    NIMBLE_CHECK_EQ(keyColumns_.size(), key.levels.size());
    NIMBLE_CHECK_LT(row, size());
    for (size_t level = 0; level < keyColumns_.size(); ++level) {
      if (isStringLevel(level)) {
        const auto comparison =
            stringColumns_.at(level).at(row).compare(key.strings.at(level));
        if (comparison != 0) {
          return comparison;
        }
        continue;
      }
      const auto rowValue = keyColumns_.at(level)[row];
      const auto keyValue = key.levels[level];
      if (rowValue != keyValue) {
        return rowValue < keyValue ? -1 : 1;
      }
    }
    return 0;
  }

  // Returns the levels of 'row' as lastKey_ holds them.
  LastKey lastKeyAt(size_t row) const {
    const auto strings = stringsAt(row);
    return LastKey{
        .levels = keyColumnsAt(row),
        .strings = {strings.begin(), strings.end()},
    };
  }

  void validateOrder(size_t newKeyStart) {
    if (newKeyStart == 0 && lastKey_.has_value()) {
      const auto comparison = compareRowKeys(0, lastKey_.value());
      if (!isKeyOrdered(comparison, noDuplicateKey_)) {
        failKeyOrder(noDuplicateKey_, 0, formatRowKey(0), 0, formatLastKey());
      }
    }

    for (auto row = std::max<size_t>(newKeyStart, 1); row < size(); ++row) {
      if (!isKeyOrdered(compareRowKeys(row, row - 1), noDuplicateKey_))
          [[unlikely]] {
        failKeyOrder(
            noDuplicateKey_,
            row,
            formatRowKey(row),
            row - 1,
            formatRowKey(row - 1));
      }
    }
    lastKey_ = lastKeyAt(size() - 1);
  }

  // Writes the keys that bound the partitions and the chunks from the values
  // of the levels.
  const std::shared_ptr<const TrieKeyCodec> keyCodec_;
  const std::vector<velox::column_index_t> keyColumnIndices_;
  const std::vector<SortOrder> sortOrders_;
  const bool noDuplicateKey_;
  // Candidates and read factors of the integer sequences, and of the indices
  // and the lengths that the encoding of a string level nests.
  const std::vector<std::pair<EncodingType, float>> levelEncodingReadFactors_;
  // Selects the encoding of each integer sequence.
  const ManualEncodingSelectionPolicyFactory encodingPolicyFactory_;

  std::vector<velox::TypeKind> keyColumnKinds_;
  // The byte width of each level, or TrieKeyFormat::kStringLevelWidth for a
  // string level.
  std::vector<uint8_t> levelWidths_;
  // Whether a level holds a string column.
  bool hasStringLevels_{false};
  // The number of buffered rows.
  size_t numRows_{0};
  // The normalized values of each integral level. Empty for string levels.
  std::vector<Vector<uint64_t>> keyColumns_;
  // The strings of each string level. Empty for integral levels.
  std::vector<StringKeyColumn> stringColumns_;
  mutable Index index_;
  mutable Buffer childBuffer_;
  mutable velox::BufferPtr physicalValuesBuffer_;
  // The Fsst symbol table that the chunks of each string level share, as
  // training one takes longer than compressing a chunk. Empty for integral
  // levels.
  mutable std::vector<FsstSymbolTableCache> fsstSymbolTableCaches_;
  // Encoded values of each level, one sequence per level.
  mutable std::vector<std::string_view> encodedLevelKeySequences_;
  // Encoded child offsets of levels [0, numLevels - 1), then the leaf row
  // offsets when complete keys repeat.
  mutable std::vector<std::string_view> encodedLevelOffsetSequences_;

  std::optional<LastKey> lastKey_;
};

// Creates the key-chunk builder used by the trie writer.
std::unique_ptr<KeyChunkBuilder> createTrieKeyChunkBuilder(
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    const velox::RowTypePtr& inputType,
    std::span<const velox::column_index_t> keyColumnIndices,
    std::span<const SortOrder> sortOrders,
    bool enforceKeyOrder,
    bool noDuplicateKey,
    std::vector<std::pair<EncodingType, float>> levelEncodingReadFactors,
    velox::memory::MemoryPool* pool) {
  return std::make_unique<TrieKeyChunkBuilder>(
      std::move(keyCodec),
      inputType,
      keyColumnIndices,
      sortOrders,
      enforceKeyOrder,
      noDuplicateKey,
      std::move(levelEncodingReadFactors),
      pool);
}

} // namespace

std::unique_ptr<TrieClusterIndexWriter> TrieClusterIndexWriter::create(
    const IndexConfig& config,
    const velox::TypePtr& inputType,
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    velox::memory::MemoryPool* pool,
    const ClusterIndexFactory::Options& options) {
  NIMBLE_USER_CHECK_EQ(config.family, IndexFamily::Cluster);
  NIMBLE_CHECK_NOT_NULL(pool, "memory pool must not be null");
  const auto& trieConfig = checkedIndexConfig<ClusterIndexConfig>(config);
  return std::unique_ptr<TrieClusterIndexWriter>(new TrieClusterIndexWriter(
      trieConfig,
      velox::asRowType(inputType),
      getSortOrders(trieConfig),
      std::move(keyCodec),
      pool,
      options));
}

TrieClusterIndexWriter::TrieClusterIndexWriter(
    const ClusterIndexConfig& config,
    const velox::RowTypePtr& inputType,
    std::vector<SortOrder> sortOrders,
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    velox::memory::MemoryPool* pool,
    const ClusterIndexFactory::Options& options)
    : ClusterIndexWriterBase{
          inputType,
          Options{
              .indexName = config.name,
              .columns = config.columns,
              .sortOrders = sortOrders,
              .maxRowsPerKeyChunk = config.maxRowsPerKeyChunk,
              .keyChunkCompressionType = config.keyChunkCompressionType,
              .noDuplicateKey = config.enforceKeyOrder && config.noDuplicateKey,
              .keyStreamLayout = options.keyStreamLayout,
              .keyStreamId = stripeKeyStreamId(
                  options.keyStreamLayout,
                  options.indexStreamIds),
          },
          createTrieKeyChunkBuilder(
              std::move(keyCodec),
              inputType,
              getKeyColumnIndices({config.columns}, inputType),
              sortOrders,
              config.enforceKeyOrder,
              config.noDuplicateKey,
              keySequenceEncodingReadFactors(config),
              pool),
          pool} {}

TrieClusterIndexWriter::~TrieClusterIndexWriter() = default;

} // namespace facebook::nimble::index
