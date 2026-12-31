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

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

#include "velox/common/Casts.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"
#include "velox/vector/FlatVector.h"

namespace facebook::nimble::index {
namespace {

// Returns room for 'size' values of 'values', which only grows, so the reads
// that reuse it do not allocate.
template <typename T>
std::span<T> growScratch(std::vector<T>& values, size_t size) {
  if (values.size() < size) {
    values.resize(size);
  }
  return {values.data(), size};
}

size_t remainingBytes(const char* position, const char* end) {
  return static_cast<size_t>(
      velox::checkedNotNull(end) - velox::checkedNotNull(position));
}

// Reads the number of distinct values at each of 'numLevels' levels.
std::vector<uint32_t> readLevelValueCounts(
    const char*& position,
    const char* end,
    uint32_t numLevels) {
  NIMBLE_CHECK_FILE_LE(
      numLevels,
      remainingBytes(position, end) / sizeof(uint32_t),
      "Truncated TrieKeyReader metadata.");
  std::vector<uint32_t> levelCounts(numLevels);
  encoding::readUint32s(position, std::span<uint32_t>{levelCounts});
  return levelCounts;
}

// Returns the offset range containing `position`.
uint32_t containingRange(std::span<const uint32_t> offsets, uint32_t position) {
  const auto upper = std::upper_bound(offsets.begin(), offsets.end(), position);
  NIMBLE_CHECK(upper != offsets.begin());
  return static_cast<uint32_t>(upper - offsets.begin() - 1);
}

// Returns the next size-prefixed sequence.
std::string_view readSizedSequence(const char*& position, const char* end) {
  NIMBLE_CHECK_FILE_GE(
      remainingBytes(position, end),
      sizeof(uint32_t),
      "Truncated TrieKeyReader metadata.");
  NIMBLE_CHECK_FILE_GE(
      remainingBytes(position, end) - sizeof(uint32_t),
      encoding::peek<uint32_t>(position),
      "Truncated TrieKeyReader sequence.");
  return encoding::readString(position);
}

} // namespace

namespace detail {

// Opens a view whose values have type T after checking the sequence's prefix,
// physical type and row count. With 'cacheEncodingView' the view keeps the
// lookup structures of Encoding::Options::cacheEncodingView.
template <typename T>
std::unique_ptr<TypedEncodingView<T>> createKeyView(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    uint32_t expectedRows,
    bool cacheEncodingView) {
  NIMBLE_CHECK_FILE_GE(
      data.size(),
      EncodingPrefix::kFixedPrefixSize,
      "Truncated TrieKeyReader sequence.");
  NIMBLE_CHECK_FILE_EQ(
      EncodingPrefix::dataType(data),
      TypeTraits<T>::dataType,
      "TrieKeyReader child physical type does not match its level.");
  NIMBLE_CHECK_FILE_EQ(
      EncodingPrefix::readRowCount(data, /*useVarint=*/false),
      expectedRows,
      "TrieKeyReader child row count does not match its directory.");
  return nimble::detail::createTypedEncodingView<T>(
      data, &pool, {.cacheEncodingView = cacheEncodingView});
}

// The integers of one integral level, run after run, where the integers of a
// run ascend. Type-erases their physical width, so one trie can hold levels of
// mixed widths. StringSequence has the same reads.
class IntegerSequence {
 public:
  explicit IntegerSequence(EncodingType encodingType)
      : encodingType_{encodingType} {}

  virtual ~IntegerSequence() = default;

  EncodingType encodingType() const {
    return encodingType_;
  }

  virtual uint32_t rowCount() const = 0;
  virtual uint64_t valueAt(uint32_t row) const = 0;

  // Stores in 'values' the values of as many rows from 'begin', which a scan
  // reads together rather than one by one.
  virtual void read(uint32_t begin, std::span<uint64_t> values) const = 0;

  // Returns the first row in [begin, end) whose value is at least 'value', or
  // 'end'. Stores the value of a returned row before 'end' in 'found', so a
  // caller that compares it needs no second read. The values in [begin, end)
  // must be non-decreasing.
  virtual uint32_t lowerBound(
      uint32_t begin,
      uint32_t end,
      uint64_t value,
      uint64_t& found) const = 0;

 private:
  const EncodingType encodingType_;
};

// Returns room for 'numValues' values of a level narrower than 64 bits, which a
// read widens. Each thread has its own, so the const reads of a reader that
// threads share stay thread-safe, and it only grows, so the reads do not
// allocate.
template <typename T>
std::span<T> narrowValuesScratch(size_t numValues) {
  thread_local std::vector<T> narrowValues;
  return growScratch(narrowValues, numValues);
}

template <typename T>
class TypedIntegerSequence final : public IntegerSequence {
 public:
  explicit TypedIntegerSequence(std::unique_ptr<TypedEncodingView<T>> view)
      : IntegerSequence{velox::checkedNotNull(view.get())->encodingType()},
        view_{std::move(view)},
        rowCount_{view_->rowCount()} {}

  uint32_t rowCount() const override {
    return rowCount_;
  }

  uint64_t valueAt(uint32_t row) const override {
    return view_->readAt(row);
  }

  void read(uint32_t begin, std::span<uint64_t> values) const override {
    const auto count = static_cast<uint32_t>(values.size());
    if constexpr (std::is_same_v<T, uint64_t>) {
      view_->read(begin, count, values.data());
    } else {
      // Reads the values in the width of the level, then widens them with one
      // copy.
      const auto narrowValues = narrowValuesScratch<T>(count);
      view_->read(begin, count, narrowValues.data());
      std::copy_n(narrowValues.begin(), count, values.begin());
    }
  }

  uint32_t lowerBound(
      uint32_t begin,
      uint32_t end,
      uint64_t value,
      uint64_t& found) const override {
    // A value wider than the level's type exceeds every stored value, so no
    // row is at least it.
    if (value > std::numeric_limits<T>::max()) {
      return end;
    }
    T typedFound;
    const auto row = view_->lowerBound(
        begin,
        end,
        static_cast<T>(value),
        /*descending=*/false,
        typedFound);
    if (row < end) {
      found = typedFound;
    }
    return row;
  }

 private:
  const std::unique_ptr<TypedEncodingView<T>> view_;
  const uint32_t rowCount_;
};

std::unique_ptr<IntegerSequence> createIntegerSequence(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    uint32_t expectedRows,
    TrieKeyFormat::LevelType levelType,
    bool cacheEncodingView) {
  const auto expectedDataType = [&] {
    switch (levelType) {
      case TrieKeyFormat::LevelType::kUint8:
        return DataType::Uint8;
      case TrieKeyFormat::LevelType::kUint16:
        return DataType::Uint16;
      case TrieKeyFormat::LevelType::kUint32:
        return DataType::Uint32;
      case TrieKeyFormat::LevelType::kUint64:
        return DataType::Uint64;
      default:
        NIMBLE_UNREACHABLE(
            "Unsupported integral trie key level type: {}", levelType);
    }
  }();
  if (expectedDataType == DataType::Uint8) {
    return std::make_unique<TypedIntegerSequence<uint8_t>>(
        createKeyView<uint8_t>(pool, data, expectedRows, cacheEncodingView));
  }
  if (expectedDataType == DataType::Uint16) {
    return std::make_unique<TypedIntegerSequence<uint16_t>>(
        createKeyView<uint16_t>(pool, data, expectedRows, cacheEncodingView));
  }
  if (expectedDataType == DataType::Uint32) {
    return std::make_unique<TypedIntegerSequence<uint32_t>>(
        createKeyView<uint32_t>(pool, data, expectedRows, cacheEncodingView));
  }
  NIMBLE_CHECK_EQ(expectedDataType, DataType::Uint64);
  return std::make_unique<TypedIntegerSequence<uint64_t>>(
      createKeyView<uint64_t>(pool, data, expectedRows, cacheEncodingView));
}

// The strings of one string level, run after run, where the strings of a run
// ascend bytewise, or descend for a descending column. Its view always keeps
// the lookup structures of Encoding::Options::cacheEncodingView, such as the
// offset of each string, as a seek reads several strings of a run.
class StringSequence {
 public:
  // Opens the sequence 'data', which must hold 'expectedRows' strings, whose
  // runs descend when 'descending'.
  StringSequence(
      std::string_view data,
      uint32_t expectedRows,
      bool descending,
      velox::memory::MemoryPool* pool)
      : descending_{descending},
        view_{createKeyView<std::string_view>(
            *velox::checkedNotNull(pool),
            data,
            expectedRows,
            /*cacheEncodingView=*/true)} {}

  EncodingType encodingType() const {
    return view_->encodingType();
  }

  uint32_t rowCount() const {
    return view_->rowCount();
  }

  std::string_view valueAt(uint32_t row) const {
    return view_->readAt(row);
  }

  // Stores in 'values' the strings of as many rows from 'begin'.
  void read(uint32_t begin, std::span<std::string_view> values) const {
    view_->read(begin, static_cast<uint32_t>(values.size()), values.data());
  }

  // Returns the first row in [begin, end) whose string is at or after 'value'
  // in the order of the level, or 'end'. Stores the string of a returned row
  // before 'end' in 'found', as IntegerSequence::lowerBound() does. The strings
  // in [begin, end) must be in the order of the level.
  uint32_t lowerBound(
      uint32_t begin,
      uint32_t end,
      std::string_view value,
      std::string_view& found) const {
    return view_->lowerBound(begin, end, value, descending_, found);
  }

 private:
  // Whether the strings of each run descend.
  const bool descending_;
  const std::unique_ptr<TypedEncodingView<std::string_view>> view_;
};

// Child offsets of one level: decoded values for a short sequence, the encoded
// sequence otherwise, or the identity when none are stored, as for the leaf row
// offsets of distinct keys. Opening a chunk validates decoded offsets in full,
// but checks only the first and the last encoded offset, so that a lookup does
// not decode every offset of the chunk it opens. Each read of encoded offsets
// checks the entries it returns instead: they stay within the next level, and
// the entries of a read increase.
class ChildOffsets {
 public:
  ChildOffsets() = default;

  explicit ChildOffsets(Vector<uint32_t> decoded)
      : decoded_{std::move(decoded)} {}

  ChildOffsets(
      std::unique_ptr<TypedEncodingView<uint32_t>> encoded,
      uint32_t maxEntry)
      : encoded_{std::move(encoded)}, maxEntry_{maxEntry} {}

  // Returns entry 'index': the first child of value 'index' at the next level
  // or, for leaf row offsets, its first source row.
  uint32_t at(uint32_t index) const {
    if (encoded_ != nullptr) {
      const auto entry = encoded_->readAt(index);
      NIMBLE_CHECK_FILE_LE(
          entry,
          maxEntry_,
          "TrieKeyReader child offset exceeds the next level.");
      return entry;
    }
    if (!decoded_.has_value()) {
      return index;
    }
    NIMBLE_DCHECK_LT(index, decoded_->size());
    return (*decoded_)[index];
  }

  // Stores in 'entries' the entries from 'begin', which a scan reads together
  // rather than one by one with at().
  void read(uint32_t begin, std::span<uint32_t> entries) const {
    if (encoded_ != nullptr) {
      encoded_->read(
          begin, static_cast<uint32_t>(entries.size()), entries.data());
      checkEntries(begin, entries);
      return;
    }
    if (!decoded_.has_value()) {
      std::iota(entries.begin(), entries.end(), begin);
      return;
    }
    NIMBLE_DCHECK_LE(begin + entries.size(), decoded_->size());
    std::copy_n(decoded_->data() + begin, entries.size(), entries.begin());
  }

  // Returns the offset range containing `position`.
  uint32_t containingRange(uint32_t position) const {
    if (encoded_ != nullptr) {
      // The search assumes increasing entries, which the open does not check,
      // so the range it finds is checked to contain 'position'.
      uint32_t found;
      const auto upper = encoded_->lowerBound(
          0,
          encoded_->rowCount(),
          position + 1,
          /*descending=*/false,
          found);
      NIMBLE_CHECK_FILE(
          upper > 0 && upper < encoded_->rowCount() &&
              at(upper - 1) <= position && position < found &&
              found <= maxEntry_,
          "TrieKeyReader child offsets do not increase.");
      return upper - 1;
    }
    if (!decoded_.has_value()) {
      return position;
    }
    return index::containingRange(
        {decoded_->data(), decoded_->size()}, position);
  }

 private:
  // Checks that the encoded 'entries' read from 'begin' increase, from the
  // entry before them, and stay within the next level.
  void checkEntries(uint32_t begin, std::span<const uint32_t> entries) const {
    if (entries.empty()) {
      return;
    }
    auto previous = begin == 0 ? 0 : encoded_->readAt(begin - 1);
    NIMBLE_CHECK_FILE(
        begin == 0 || previous < entries.front(),
        "TrieKeyReader child offsets do not increase.");
    for (size_t i = begin == 0 ? 1 : 0; i < entries.size(); ++i) {
      NIMBLE_CHECK_FILE_LT(
          previous, entries[i], "TrieKeyReader child offsets do not increase.");
      previous = entries[i];
    }
    NIMBLE_CHECK_FILE_LE(
        entries.back(),
        maxEntry_,
        "TrieKeyReader child offset exceeds the next level.");
  }

  std::optional<Vector<uint32_t>> decoded_;
  std::unique_ptr<TypedEncodingView<uint32_t>> encoded_;
  // The largest entry of encoded offsets: the value count of the next level,
  // or the row count for leaf row offsets.
  uint32_t maxEntry_{0};
};

// Reads and validates the encoded child offsets of 'numValues' values at one
// level.
ChildOffsets readEncodedOffsets(
    const char*& position,
    const char* end,
    uint32_t numValues,
    uint32_t expectedEnd,
    std::string_view description,
    velox::memory::MemoryPool& pool,
    bool cacheEncodingView) {
  // Keep short offset sets decoded. They sit at the upper levels, which every
  // seek reads, so reading them through a view would slow every seek for
  // little memory saved.
  // TODO: Read every offset set through its view once view reads cost no
  // more than a decoded lookup.
  constexpr size_t kMaxDecodedOffsets{64};
  auto encodedOffsets = createKeyView<uint32_t>(
      pool, readSizedSequence(position, end), numValues + 1, cacheEncodingView);
  const auto numOffsets = encodedOffsets->rowCount();
  if (numOffsets > kMaxDecodedOffsets) {
    // Reads of the offsets check the entries they return.
    NIMBLE_CHECK_FILE_EQ(
        encodedOffsets->readAt(0),
        0,
        "TrieKeyReader offsets must start at zero: {}.",
        description);
    NIMBLE_CHECK_FILE_EQ(
        encodedOffsets->readAt(numOffsets - 1),
        expectedEnd,
        "TrieKeyReader has an invalid final offset: {}.",
        description);
    return ChildOffsets{std::move(encodedOffsets), expectedEnd};
  }
  // Validates in fixed batches, so a compact sequence that claims a huge row
  // count fails without a matching allocation.
  std::array<uint32_t, 1'024> batch;
  uint32_t previous{0};
  for (uint32_t begin = 0; begin < numOffsets; begin += batch.size()) {
    const auto length =
        std::min(static_cast<uint32_t>(batch.size()), numOffsets - begin);
    encodedOffsets->read(begin, length, batch.data());
    for (uint32_t i = 0; i < length; ++i) {
      if (begin + i == 0) {
        NIMBLE_CHECK_FILE_EQ(
            batch[i],
            0,
            "TrieKeyReader offsets must start at zero: {}.",
            description);
      } else {
        NIMBLE_CHECK_FILE_LT(
            previous,
            batch[i],
            "TrieKeyReader offsets contain an empty range: {}.",
            description);
      }
      previous = batch[i];
    }
  }
  NIMBLE_CHECK_FILE_EQ(
      previous,
      expectedEnd,
      "TrieKeyReader has an invalid final offset: {}.",
      description);
  Vector<uint32_t> decodedOffsets{&pool, numOffsets};
  encodedOffsets->read(0, numOffsets, decodedOffsets.data());
  return ChildOffsets{std::move(decodedOffsets)};
}

} // namespace detail

void TrieKeyReader::readLevelTypes(const char*& position, const char* end) {
  NIMBLE_CHECK(levelTypes_.empty());
  NIMBLE_CHECK_FILE_GE(
      remainingBytes(position, end),
      numLevels_,
      "Truncated TrieKeyReader metadata.");

  levelTypes_.reserve(numLevels_);
  for (uint32_t level = 0; level < numLevels_; ++level) {
    const auto value = encoding::read<uint8_t>(position);
    const auto type = TrieKeyFormat::toLevelType(value);
    NIMBLE_CHECK_FILE(
        type.has_value(), "Unsupported TrieKeyReader level type: {}.", value);
    if (TrieKeyFormat::isStringLevel(*type)) {
      hasStringLevels_ = true;
    }
    levelTypes_.push_back(*type);
  }
}

void TrieKeyReader::readSequences(
    const char*& position,
    const char* end,
    std::span<const uint32_t> levelCounts,
    velox::memory::MemoryPool* pool,
    bool cacheEncodingViews) {
  NIMBLE_CHECK(childOffsets_.empty(), "Trie child offsets are already read.");
  NIMBLE_CHECK(
      levelIntegers_.empty(), "Trie level sequences are already read.");
  NIMBLE_CHECK_EQ(levelCounts.size(), numLevels_);
  auto& memoryPool = *velox::checkedNotNull(pool);
  childOffsets_.resize(numLevels_);
  levelIntegers_.resize(numLevels_);
  if (hasStringLevels_) {
    levelStrings_.resize(numLevels_);
  }
  for (uint32_t level = 0; level < numLevels_; ++level) {
    if (level > 0) {
      childOffsets_.at(level - 1) = detail::readEncodedOffsets(
          position,
          end,
          levelCounts[level - 1],
          levelCounts[level],
          "child offsets",
          memoryPool,
          cacheEncodingViews);
    }
    const auto sequence = readSizedSequence(position, end);
    if (isStringLevel(level)) {
      levelStrings_.at(level) = std::make_unique<detail::StringSequence>(
          sequence,
          levelCounts[level],
          /*descending=*/levelTypes_.at(level) ==
              TrieKeyFormat::LevelType::kDescendingString,
          pool);
      continue;
    }
    levelIntegers_.at(level) = detail::createIntegerSequence(
        memoryPool,
        sequence,
        levelCounts[level],
        levelTypes_.at(level),
        cacheEncodingViews);
  }
  if (rowCount_ > levelCounts.back()) {
    childOffsets_.back() = detail::readEncodedOffsets(
        position,
        end,
        levelCounts.back(),
        rowCount_,
        "leaf row offsets",
        memoryPool,
        cacheEncodingViews);
  }
}

TrieKeyReader::TrieKeyReader(
    std::string_view encodedData,
    bool cacheEncodingViews,
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    velox::memory::MemoryPool* pool)
    : keyCodec_{velox::checkedNotNull(std::move(keyCodec))},
      pool_{velox::checkedNotNull(pool)} {
  NIMBLE_CHECK_FILE_GE(
      encodedData.size(),
      TrieKeyFormat::kHeaderSize,
      "Truncated TrieKeyReader metadata.");
  const char* position = velox::checkedNotNull(encodedData.data());
  const char* const end = position + encodedData.size();
  const auto formatVersion = encoding::read<uint8_t>(position);
  NIMBLE_CHECK_FILE_EQ(
      formatVersion,
      TrieKeyFormat::kVersion,
      "Unsupported TrieKeyReader format version.");
  numLevels_ = encoding::read<uint8_t>(position);
  NIMBLE_CHECK_FILE_GT(numLevels_, 0, "TrieKeyReader needs a level.");
  rowCount_ = encoding::readUint32(position);
  NIMBLE_CHECK_FILE_GT(rowCount_, 0, "TrieKeyReader has no rows.");

  readLevelTypes(position, end);

  const auto levelCounts = readLevelValueCounts(position, end, numLevels_);
  NIMBLE_CHECK_FILE_GT(
      levelCounts.front(), 0, "TrieKeyReader root level has no values.");
  for (uint32_t level = 1; level < numLevels_; ++level) {
    NIMBLE_CHECK_FILE_GE(
        levelCounts[level],
        levelCounts[level - 1],
        "TrieKeyReader level value counts must be non-decreasing.");
  }
  // Child offsets hold one more entry than their level's value count.
  NIMBLE_CHECK_FILE_LT(
      levelCounts.back(),
      std::numeric_limits<uint32_t>::max(),
      "TrieKeyReader level value count is too large.");
  NIMBLE_CHECK_FILE_GE(
      rowCount_,
      levelCounts.back(),
      "TrieKeyReader has fewer rows than distinct keys.");

  readSequences(position, end, levelCounts, pool_, cacheEncodingViews);
  NIMBLE_CHECK_FILE_EQ(
      remainingBytes(position, end),
      0,
      "TrieKeyReader contains trailing data.");
}

EncodingType TrieKeyReader::testingValuesEncodingType(uint32_t level) const {
  NIMBLE_CHECK_LT(level, numLevels_, "Level is out of range.");
  return isStringLevel(level) ? levelStrings_[level]->encodingType()
                              : levelIntegers_[level]->encodingType();
}

bool TrieKeyReader::isStringLevel(uint32_t level) const {
  return TrieKeyFormat::isStringLevel(levelTypes_[level]);
}

uint32_t TrieKeyReader::numLevelValues(uint32_t level) const {
  return isStringLevel(level) ? levelStrings_[level]->rowCount()
                              : levelIntegers_[level]->rowCount();
}

std::pair<uint32_t, bool> TrieKeyReader::findInRun(
    uint32_t level,
    uint32_t runBegin,
    uint32_t runEnd,
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings) const {
  const auto find = [&](const auto& sequence,
                        auto value) -> std::pair<uint32_t, bool> {
    decltype(value) found{};
    const auto index = sequence.lowerBound(runBegin, runEnd, value, found);
    return {index, index < runEnd && found == value};
  };
  return isStringLevel(level) ? find(*levelStrings_[level], strings[level])
                              : find(*levelIntegers_[level], levels[level]);
}

std::pair<uint32_t, uint32_t> TrieKeyReader::seekBounds(
    std::span<const uint64_t> levels,
    std::span<const std::string_view> strings) const {
  uint32_t parentIndex{0};
  for (uint32_t level = 0; level < numLevels_; ++level) {
    const auto numValues = numLevelValues(level);
    const auto runBegin =
        level == 0 ? 0 : childOffsets_.at(level - 1).at(parentIndex);
    const auto runEnd = level == 0
        ? numValues
        : childOffsets_.at(level - 1).at(parentIndex + 1);
    NIMBLE_CHECK_FILE_LT(
        runBegin, runEnd, "TrieKeyReader child offsets do not increase.");
    NIMBLE_CHECK_FILE_LE(
        runEnd,
        numValues,
        "TrieKeyReader child offset exceeds the next level.");
    const auto [index, exact] =
        findInRun(level, runBegin, runEnd, levels, strings);
    if (!exact) {
      const auto row = startRowOfSubtree(level, index);
      return {row, row};
    }
    parentIndex = index;
  }
  // Sorted input makes duplicate keys contiguous. The leaf row offsets store
  // one start row per distinct key plus a rowCount sentinel, so adjacent
  // offsets cover the complete duplicate run. They are the identity when all
  // keys are unique.
  return {
      childOffsets_.back().at(parentIndex),
      childOffsets_.back().at(parentIndex + 1)};
}

void TrieKeyReader::levelsAt(
    uint32_t row,
    std::span<uint64_t> levels,
    std::span<std::string_view> strings) const {
  NIMBLE_CHECK_LT(row, rowCount_);
  NIMBLE_CHECK_EQ(levels.size(), numLevels_);
  auto componentIndex = row;
  for (uint32_t level = numLevels_; level-- > 0;) {
    componentIndex = childOffsets_.at(level).containingRange(componentIndex);
    if (isStringLevel(level)) {
      strings[level] = levelStrings_[level]->valueAt(componentIndex);
    } else {
      levels[level] = levelIntegers_[level]->valueAt(componentIndex);
    }
  }
}

uint32_t TrieKeyReader::startRowOfSubtree(
    uint32_t level,
    uint32_t componentIndex) const {
  for (; level < numLevels_; ++level) {
    componentIndex = childOffsets_.at(level).at(componentIndex);
  }
  return componentIndex;
}

TrieKeyReader::~TrieKeyReader() = default;

namespace {

// Returns room for the values of the levels of 'numRows' rows of 'numLevels'
// levels. Each thread has its own, so the const reads of a reader that threads
// share stay thread-safe, and it only grows, so the reads do not allocate.
std::span<uint64_t> levelScratch(uint32_t numRows, uint32_t numLevels) {
  thread_local std::vector<uint64_t> levels;
  return growScratch(levels, static_cast<size_t>(numRows) * numLevels);
}

// Returns room for the strings of the levels of 'numRows' rows of 'numLevels'
// levels, which point into the chunk, its views or a seek target, per thread
// like levelScratch().
std::span<std::string_view> stringScratch(
    uint32_t numRows,
    uint32_t numLevels) {
  thread_local std::vector<std::string_view> strings;
  return growScratch(strings, static_cast<size_t>(numRows) * numLevels);
}

// Returns room for the key sizes of 'numRows' rows, per thread like
// levelScratch().
std::span<size_t> keySizeScratch(uint32_t numRows) {
  thread_local std::vector<size_t> keySizes;
  return growScratch(keySizes, numRows);
}

// The values of one level that the rows of a batch span, from the value that
// holds the first row to the value that holds the last row, which a batch reads
// together.
struct LevelSpan {
  // Returns the index of the current value among the values of the level.
  uint32_t currentLevelIndex() const {
    return startIndex + currentIndex;
  }

  // Returns the end offset of the child range of the current value.
  uint32_t currentChildEndOffset() const {
    return childOffsets[currentIndex];
  }

  // Returns the integer that holds the current row, of an integral level.
  uint64_t currentInteger() const {
    return integers[currentIndex];
  }

  // Returns the string that holds the current row, of a string level.
  std::string_view currentString() const {
    return strings[currentIndex];
  }

  // Index of the first value of the span among the values of the level.
  uint32_t startIndex{0};
  // Index of the last value of the span among the values of the level.
  uint32_t lastIndex{0};
  // Index in the span of the value that holds the current row.
  uint32_t currentIndex{0};
  // Values of an integral level in the span, from 'startIndex' to 'lastIndex'.
  // Empty for a string level.
  std::span<uint64_t> integers;
  // Values of a string level in the span, like 'integers'. Empty for an
  // integral level.
  std::span<std::string_view> strings;
  // End offset of the child range of each value of the span: the index of the
  // first value of the next level past its children or, for the leaf, the
  // first row past its rows.
  std::span<uint32_t> childOffsets;
};

// Returns room for the spans of 'numLevels' levels, per thread like
// levelScratch().
std::span<LevelSpan> levelSpanScratch(uint32_t numLevels) {
  thread_local std::vector<LevelSpan> spans;
  return growScratch(spans, numLevels);
}

// Returns room for the integers of level spans that hold 'numValues' values,
// per thread like levelScratch().
std::span<uint64_t> integersSpanScratch(size_t numValues) {
  thread_local std::vector<uint64_t> integers;
  return growScratch(integers, numValues);
}

// Returns room for the strings of level spans that hold 'numValues' values, per
// thread like levelScratch().
std::span<std::string_view> stringsSpanScratch(size_t numValues) {
  thread_local std::vector<std::string_view> strings;
  return growScratch(strings, numValues);
}

// Returns room for the child end offsets of level spans that hold 'numValues'
// values, per thread like levelScratch().
std::span<uint32_t> childOffsetsSpanScratch(size_t numValues) {
  thread_local std::vector<uint32_t> childOffsets;
  return growScratch(childOffsets, numValues);
}

} // namespace

bool TrieKeyReader::parseKey(
    std::string_view target,
    std::span<uint64_t> levels,
    std::span<std::string_view> strings,
    velox::BufferPtr& buffer) const {
  return hasStringLevels_
      ? keyCodec_->parseKey(target, levelTypes_, pool_, levels, strings, buffer)
      : keyCodec_->parseKey(target, levelTypes_, levels);
}

std::optional<uint32_t> TrieKeyReader::seek(
    std::string_view value,
    bool inclusive) const {
  const auto levels = levelScratch(/*numRows=*/1, numLevels_);
  const auto strings = stringScratch(/*numRows=*/1, numLevels_);
  velox::BufferPtr buffer;
  const bool after = parseKey(value, levels, strings, buffer);
  const auto [lower, upper] = seekBounds(levels, strings);
  const auto row = inclusive && !after ? lower : upper;
  return row == rowCount_ ? std::nullopt : std::optional<uint32_t>{row};
}

RowRange TrieKeyReader::seek(std::string_view value) const {
  const auto levels = levelScratch(/*numRows=*/1, numLevels_);
  const auto strings = stringScratch(/*numRows=*/1, numLevels_);
  velox::BufferPtr buffer;
  const bool pastLevels = parseKey(value, levels, strings, buffer);

  // A target past the keys of 'levels' is no key, so it has no rows.
  if (pastLevels) {
    return RowRange{};
  }
  const auto [lower, upper] = seekBounds(levels, strings);
  return RowRange(lower, upper);
}

std::string TrieKeyReader::get(uint32_t row) const {
  const auto levels = levelScratch(/*numRows=*/1, numLevels_);
  const auto strings = stringScratch(/*numRows=*/1, numLevels_);
  levelsAt(row, levels, strings);
  return hasStringLevels_ ? keyCodec_->encodeKey(levels, strings, levelTypes_)
                          : keyCodec_->encodeKey(levels, levelTypes_);
}

void TrieKeyReader::levelsOf(
    uint32_t startRow,
    uint32_t numRows,
    std::span<uint64_t> levels,
    std::span<std::string_view> strings) const {
  NIMBLE_CHECK_LE(startRow, rowCount_);
  NIMBLE_CHECK_LE(numRows, rowCount_ - startRow);
  NIMBLE_CHECK_EQ(levels.size(), static_cast<size_t>(numRows) * numLevels_);
  if (hasStringLevels_) {
    NIMBLE_CHECK_EQ(strings.size(), levels.size());
  }
  if (numRows == 0) {
    return;
  }

  // Finds the span of each level from the leaf up: the values that hold the
  // first and the last row.
  const auto spans = levelSpanScratch(numLevels_);
  uint32_t startOffset{startRow};
  uint32_t lastOffset{startRow + numRows - 1};
  size_t numSpanValues{0};
  for (uint32_t level = numLevels_; level-- > 0;) {
    const auto& offsets = childOffsets_[level];
    startOffset = offsets.containingRange(startOffset);
    lastOffset =
        numRows == 1 ? startOffset : offsets.containingRange(lastOffset);
    spans[level] = {.startIndex = startOffset, .lastIndex = lastOffset};
    numSpanValues += lastOffset - startOffset + 1;
  }

  // Reads the values and the child end offsets of each span with one read
  // each, which costs less than reading them one by one where the level
  // changes, as the walk below visits every value of a span in order.
  const auto spanIntegers = integersSpanScratch(numSpanValues);
  const auto spanStrings =
      stringsSpanScratch(hasStringLevels_ ? numSpanValues : 0);
  const auto childOffsets = childOffsetsSpanScratch(numSpanValues);
  size_t offset{0};
  for (uint32_t level = 0; level < numLevels_; ++level) {
    auto& span = spans[level];
    const size_t numValues = span.lastIndex - span.startIndex + 1;
    if (isStringLevel(level)) {
      span.strings = spanStrings.subspan(offset, numValues);
      levelStrings_[level]->read(span.startIndex, span.strings);
    } else {
      span.integers = spanIntegers.subspan(offset, numValues);
      levelIntegers_[level]->read(span.startIndex, span.integers);
    }
    span.childOffsets = childOffsets.subspan(offset, numValues);
    childOffsets_[level].read(span.startIndex + 1, span.childOffsets);
    offset += numValues;
  }

  // Every value has a child, so the next row moves a level only when it moves
  // the level below past the child range of the current value. The current
  // value of each level stays in its span, which only debug builds check: the
  // rows end at the last row, which the last value of every span holds, so the
  // leaf moves at most to the value of the last row, and a level above moves
  // only to the value that holds the moved value of the level below. These hold
  // for any index that loads: the child offsets of each level start at zero and
  // end at the number of values of the next level, containingRange() checks the
  // range it returns, and read() checks that the offsets it returns increase.
  const uint32_t leaf = numLevels_ - 1;
  const bool hasStringLevels{hasStringLevels_};
  size_t index{0};
  for (uint32_t row = startRow; row < startRow + numRows; ++row) {
    if (row >= spans[leaf].currentChildEndOffset()) {
      ++spans[leaf].currentIndex;
      NIMBLE_DCHECK_LT(
          spans[leaf].currentIndex, spans[leaf].childOffsets.size());
      for (uint32_t level = leaf; level > 0 &&
           spans[level].currentLevelIndex() >=
               spans[level - 1].currentChildEndOffset();
           --level) {
        ++spans[level - 1].currentIndex;
        NIMBLE_DCHECK_LT(
            spans[level - 1].currentIndex,
            spans[level - 1].childOffsets.size());
      }
    }
    for (uint32_t level = 0; level < numLevels_; ++level, ++index) {
      if (hasStringLevels && isStringLevel(level)) {
        strings[index] = spans[level].currentString();
      } else {
        levels[index] = spans[level].currentInteger();
      }
    }
  }
}

void TrieKeyReader::readKeys(
    uint32_t startRow,
    uint32_t numRows,
    std::vector<std::string_view>& keys,
    const KeyCursor::BufferAllocator& bufferAllocator) const {
  if (numRows == 0) {
    return;
  }
  if (hasStringLevels_) {
    readStringKeys(startRow, numRows, keys, bufferAllocator);
    return;
  }
  const auto keySize = keyCodec_->keySize(levelTypes_);
  auto* const buffer = static_cast<char*>(
      bufferAllocator(static_cast<size_t>(numRows) * keySize));
  NIMBLE_CHECK_NOT_NULL(buffer);
  const auto levels = levelScratch(numRows, numLevels_);
  levelsOf(startRow, numRows, levels, /*strings=*/{});
  keyCodec_->encodeKeys(levels, levelTypes_, buffer);
  keys.reserve(keys.size() + numRows);
  for (uint32_t row = 0; row < numRows; ++row) {
    keys.emplace_back(buffer + static_cast<size_t>(row) * keySize, keySize);
  }
}

void TrieKeyReader::readStringKeys(
    uint32_t startRow,
    uint32_t numRows,
    std::vector<std::string_view>& keys,
    const KeyCursor::BufferAllocator& bufferAllocator) const {
  const auto levels = levelScratch(numRows, numLevels_);
  const auto strings = stringScratch(numRows, numLevels_);
  levelsOf(startRow, numRows, levels, strings);
  const auto keySizes = keySizeScratch(numRows);
  size_t numBytes{0};
  for (uint32_t row = 0; row < numRows; ++row) {
    const auto offset = static_cast<size_t>(row) * numLevels_;
    const auto rowLevels = levels.subspan(offset, numLevels_);
    const auto rowStrings = strings.subspan(offset, numLevels_);
    keySizes[row] = keyCodec_->keySize(rowLevels, rowStrings, levelTypes_);
    numBytes += keySizes[row];
  }
  auto* buffer = static_cast<char*>(bufferAllocator(numBytes));
  NIMBLE_CHECK_NOT_NULL(buffer);
  keys.reserve(keys.size() + numRows);
  for (uint32_t row = 0; row < numRows; ++row) {
    const auto offset = static_cast<size_t>(row) * numLevels_;
    keyCodec_->encodeKey(
        levels.subspan(offset, numLevels_),
        strings.subspan(offset, numLevels_),
        levelTypes_,
        buffer);
    keys.emplace_back(buffer, keySizes[row]);
    buffer += keySizes[row];
  }
}

namespace {

// Returns the column of the integral 'type' of the rows whose levels 'levels'
// holds, those of each row after those of the row before, 'numLevels' per row.
// The column is that of 'level' and in the order of 'ascending'.
template <typename T>
velox::VectorPtr makeIntegerColumn(
    std::span<const uint64_t> levels,
    size_t numLevels,
    size_t level,
    bool ascending,
    const velox::TypePtr& type,
    velox::memory::MemoryPool* pool) {
  const auto numRows =
      static_cast<velox::vector_size_t>(levels.size() / numLevels);
  auto column =
      velox::BaseVector::create<velox::FlatVector<T>>(type, numRows, pool);
  if constexpr (std::is_same_v<T, bool>) {
    auto* values = column->template mutableRawValues<uint64_t>();
    for (velox::vector_size_t row = 0; row < numRows; ++row) {
      velox::bits::setBit(
          values,
          row,
          TrieKeyFormat::denormalizeIntegerKeyValue<bool>(
              levels[row * numLevels + level], ascending));
    }
  } else {
    auto* values = column->mutableRawValues();
    for (velox::vector_size_t row = 0; row < numRows; ++row) {
      values[row] = TrieKeyFormat::denormalizeIntegerKeyValue<T>(
          levels[row * numLevels + level], ascending);
    }
  }
  return column;
}

// Returns whether a velox::StringView of 'string' holds its bytes itself.
bool isInline(std::string_view string) {
  return velox::StringView::isInline(static_cast<uint32_t>(string.size()));
}

// Returns the column of the string 'type' of the rows whose strings 'strings'
// holds, laid out as the levels of makeIntegerColumn(). Copies the strings into
// one buffer of the column. Consecutive rows mostly share a value of a level
// above the leaf, and then its copy.
velox::VectorPtr makeStringColumn(
    std::span<const std::string_view> strings,
    size_t numLevels,
    size_t level,
    const velox::TypePtr& type,
    velox::memory::MemoryPool* pool) {
  // Returns whether 'index' has the string of the row before it, which then
  // points to the same bytes.
  const auto repeats = [&](size_t index) {
    return index >= numLevels &&
        strings[index].data() == strings[index - numLevels].data() &&
        strings[index].size() == strings[index - numLevels].size();
  };
  size_t numBytes{0};
  for (size_t index = level; index < strings.size(); index += numLevels) {
    if (!isInline(strings[index]) && !repeats(index)) {
      numBytes += strings[index].size();
    }
  }

  const auto numRows =
      static_cast<velox::vector_size_t>(strings.size() / numLevels);
  auto column = velox::BaseVector::create<velox::FlatVector<velox::StringView>>(
      type, numRows, pool);
  auto* values = column->mutableRawValues();
  char* output{nullptr};
  if (numBytes > 0) {
    auto buffer = velox::AlignedBuffer::allocate<char>(numBytes, pool);
    output = buffer->asMutable<char>();
    column->addStringBuffer(buffer);
  }
  for (velox::vector_size_t row = 0; row < numRows; ++row) {
    const auto index = row * numLevels + level;
    const auto string = strings[index];
    if (isInline(string)) {
      values[row] = velox::StringView{string};
      continue;
    }
    if (repeats(index)) {
      values[row] = values[row - 1];
      continue;
    }
    std::memcpy(output, string.data(), string.size());
    values[row] = velox::StringView{std::string_view{output, string.size()}};
    output += string.size();
  }
  return column;
}

} // namespace

velox::RowVectorPtr TrieKeyReader::keyColumns(
    uint32_t startRow,
    uint32_t numRows,
    const velox::RowTypePtr& type,
    std::span<const SortOrder> sortOrders,
    velox::memory::MemoryPool* pool) const {
  NIMBLE_CHECK_EQ(
      type->size(),
      numLevels_,
      "Key columns must match the levels of the trie");
  NIMBLE_CHECK_EQ(sortOrders.size(), numLevels_);
  const auto levels = levelScratch(numRows, numLevels_);
  const auto strings = hasStringLevels_ ? stringScratch(numRows, numLevels_)
                                        : std::span<std::string_view>{};
  levelsOf(startRow, numRows, levels, strings);

  std::vector<velox::VectorPtr> columns;
  columns.reserve(numLevels_);
  for (uint32_t level = 0; level < numLevels_; ++level) {
    const auto& columnType = type->childAt(level);
    const bool ascending = sortOrders[level].ascending;
    const auto levelType =
        TrieKeyFormat::levelTypeOf(columnType->kind(), ascending);
    NIMBLE_CHECK(
        levelType.has_value(),
        "Unsupported trie key column type: {}",
        columnType->kind());
    NIMBLE_CHECK_EQ(
        *levelType,
        levelTypes_[level],
        "Key column does not have the type of its level: '{}'",
        type->nameOf(level));
    const auto makeColumn = [&]<typename T>() {
      return makeIntegerColumn<T>(
          levels, numLevels_, level, ascending, columnType, pool);
    };
    switch (levelTypes_[level]) {
      case TrieKeyFormat::LevelType::kAscendingString:
      case TrieKeyFormat::LevelType::kDescendingString:
        columns.push_back(
            makeStringColumn(strings, numLevels_, level, columnType, pool));
        break;
      case TrieKeyFormat::LevelType::kUint8:
        columns.push_back(
            columnType->isBoolean() ? makeColumn.template operator()<bool>()
                                    : makeColumn.template operator()<int8_t>());
        break;
      case TrieKeyFormat::LevelType::kUint16:
        columns.push_back(makeColumn.template operator()<int16_t>());
        break;
      case TrieKeyFormat::LevelType::kUint32:
        columns.push_back(makeColumn.template operator()<int32_t>());
        break;
      case TrieKeyFormat::LevelType::kUint64:
        columns.push_back(makeColumn.template operator()<int64_t>());
        break;
    }
  }
  return std::make_shared<velox::RowVector>(
      pool,
      type,
      /*nulls=*/nullptr,
      static_cast<velox::vector_size_t>(numRows),
      std::move(columns));
}

namespace {

// Walks rows, rebuilding each key from its trie components. next() for one
// key finds the components of its row on its own, so it only spares the caller
// a std::string per row. next() for a batch walks the components of
// consecutive rows together, through readKeys().
class TrieKeyReaderCursor final : public KeyCursor {
 public:
  TrieKeyReaderCursor(const TrieKeyReader& encoding, uint32_t row)
      : encoding_{encoding}, rowCount_{encoding.rowCount()}, row_{row} {}

  bool hasNext() const override {
    return row_ < rowCount_;
  }

  /// Returns a view that remains valid until the next call to next() or until
  /// this cursor is destroyed.
  std::string_view next() override {
    NIMBLE_CHECK(hasNext(), "Key cursor advanced past the last row");
    // Assigning into key_ reuses the buffer it already holds, so only the
    // first row allocates.
    key_ = encoding_.get(row_++);
    return key_;
  }

  void next(
      size_t maxKeys,
      std::vector<std::string_view>& keys,
      const BufferAllocator& bufferAllocator) override {
    const auto numRows =
        static_cast<uint32_t>(std::min<size_t>(maxKeys, rowCount_ - row_));
    encoding_.readKeys(row_, numRows, keys, bufferAllocator);
    row_ += numRows;
  }

 private:
  const TrieKeyReader& encoding_;
  const uint32_t rowCount_;
  std::string key_;
  uint32_t row_;
};

} // namespace

std::unique_ptr<KeyCursor> TrieKeyReader::cursor(uint32_t startRow) const {
  NIMBLE_CHECK_LT(startRow, rowCount_);
  return std::make_unique<TrieKeyReaderCursor>(*this, startRow);
}

std::vector<std::string> TrieKeyReader::materialize(
    uint32_t startRow,
    uint32_t count) const {
  NIMBLE_CHECK_LE(startRow, rowCount_);
  NIMBLE_CHECK_LE(count, rowCount_ - startRow);
  std::vector<std::string> keys;
  keys.reserve(count);
  for (uint32_t row = startRow; row < startRow + count; ++row) {
    keys.push_back(get(row));
  }
  return keys;
}

uint32_t TrieKeyReader::rowCount() const {
  return rowCount_;
}

uint32_t TrieKeyReader::numLevels() const {
  return numLevels_;
}

std::unique_ptr<KeyReader> createTrieKeyReader(
    std::string_view encodedKeys,
    const std::function<void*(uint32_t)>& /*stringBufferFactory*/,
    bool cacheEncodingViews,
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    velox::memory::MemoryPool* pool) {
  NIMBLE_CHECK_NOT_NULL(pool);
  return std::make_unique<TrieKeyReader>(
      encodedKeys, cacheEncodingViews, std::move(keyCodec), pool);
}

} // namespace facebook::nimble::index
