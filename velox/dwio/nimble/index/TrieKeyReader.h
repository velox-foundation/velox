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
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/index/KeyReader.h"
#include "velox/dwio/nimble/index/SortOrder.h"
#include "velox/dwio/nimble/index/TrieClusterIndexFactory.h"

namespace facebook::nimble::index {

namespace detail {
class ChildOffsets;
class KeySequence;
class StringSequence;
} // namespace detail

/// Reads one trie chunk for a sorted composite key of integral and string
/// columns.
///
/// Each column level holds one encoded sequence of the distinct values under
/// every parent value plus child offsets locating each parent's run of
/// children. A lookup descends one level at a time without rebuilding packed
/// keys for comparisons.
///
///   columns:  [7, 7, 7, 9]         [1, 1, 4, 2]
///   level 0:  [7, 9]               distinct values of column 0
///   level 1:  [1, 4] and [2]       children of 7, then of 9
///   offsets:  [0, 2, 3]            child runs of the level-0 values
///   runs:     [0, 2, 3, 4]         rows covered by each leaf value
///
/// A level of a string column holds its strings the same way, in the sort order
/// of the column in the metadata of the index, and a lookup compares strings
/// there.
///
/// Reads speak the keys of the reader's codec: by default the packed key
/// format that the rest of the index uses, one zero flag byte followed by the
/// native-width big-endian value bytes for each column, or the escaped bytes
/// of a string and a terminator. `get()` rebuilds a key and `seek()` accepts
/// one.
class TrieKeyReader final : public KeyReader {
 public:
  /// Opens a serialized index without materializing its keys. With
  /// 'cacheEncodingViews', every sequence's view keeps the lookup structures
  /// of Encoding::Options::cacheEncodingView, which suits a chunk that stays
  /// resident and serves many lookups. 'keyCodec' defines the keys that reads
  /// take and return for the values of the levels. 'sortOrders' holds the sort
  /// order of each level from the metadata of the index, which gives the order
  /// of the string levels.
  TrieKeyReader(
      std::string_view data,
      bool cacheEncodingViews,
      std::shared_ptr<const TrieKeyCodec> keyCodec,
      std::span<const SortOrder> sortOrders,
      velox::memory::MemoryPool* pool);

  ~TrieKeyReader() override;

  /// Returns the first row at or after 'value' when inclusive, or the first
  /// row past it otherwise. Repeated keys form one run, so the two forms
  /// bracket that run.
  std::optional<uint32_t> seek(std::string_view value, bool inclusive)
      const override;

  /// Returns the run of 'value' from the one search that seek(value, inclusive)
  /// makes, which finds both ends of the run.
  RowRange seek(std::string_view value) const override;

  std::string get(uint32_t row) const override;

  /// Appends the keys of the 'numRows' rows from 'startRow' to 'keys', and
  /// writes their bytes to one allocation of 'bufferAllocator'. Walks the
  /// levels of consecutive rows together rather than finding those of each
  /// row, so a scan pays for a value of a level once per change of the value.
  void readKeys(
      uint32_t startRow,
      uint32_t numRows,
      std::vector<std::string_view>& keys,
      const KeyCursor::BufferAllocator& bufferAllocator) const;

  /// Passes the levels of the 'numRows' rows from 'startRow' to 'consumer' in
  /// one call, or in none for no rows, as KeyCursor::nextLevels() describes.
  /// Walks the levels as readKeys() does, and encodes no key.
  void readLevels(
      uint32_t startRow,
      uint32_t numRows,
      const KeyCursor::LevelsConsumer& consumer) const;

  std::vector<std::string> materialize(uint32_t startRow, uint32_t count)
      const override;

  std::unique_ptr<KeyCursor> cursor(uint32_t startRow) const override;

  uint32_t rowCount() const override;

  /// Reuses the views of the previous chunk for the levels that keep their
  /// width and encoding.
  bool rebind(std::string_view encodedKeys) override;

  /// Returns the number of key columns.
  uint32_t numLevels() const;

  /// Returns the encoding of the values sequence at `level`. Test-only.
  EncodingType testingValuesEncodingType(uint32_t level) const;

 private:
  // Opens the chunk 'encodedData' over the state of the previous chunk, if any.
  // 'reusable' keeps the views that only the next bind() needs, which a reader
  // that stays on its chunk should not hold.
  void bind(std::string_view encodedData, bool reusable);

  // Reads the byte width of each level.
  void readLevelWidths(const char*& position, const char* end);

  // Reads the sequences in serialized order: level-0 values, then per level
  // the child offsets above it and its values, then leaf row offsets when keys
  // repeat.
  void readSequences(
      const char*& position,
      const char* end,
      std::span<const uint32_t> levelCounts,
      bool reusable);

  // Returns the first source row covered by a component subtree.
  // 'componentIndex' may be one past the level's last value, which returns
  // rowCount_.
  uint32_t startRowOfSubtree(uint32_t level, uint32_t componentIndex) const;

  // Returns whether 'level' holds strings.
  bool isStringLevel(uint32_t level) const;

  // Returns the number of values of 'level', over all of its runs.
  uint32_t numLevelValues(uint32_t level) const;

  // Returns the index of the first value of the run [runBegin, runEnd) of
  // 'level' that is at or after the value of a key, or 'runEnd', and whether it
  // is that value. 'levels' and 'strings' hold the levels of the key.
  std::pair<uint32_t, bool> findInRun(
      uint32_t level,
      uint32_t runBegin,
      uint32_t runEnd,
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings) const;

  // Returns the rows [startRow, endRow) of the keys whose first
  // 'numTargetLevels' levels are those of 'levels', and of 'strings' for string
  // levels. Returns [insertionRow, insertionRow) when no key has them.
  std::pair<uint32_t, uint32_t> seekBounds(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      size_t numTargetLevels) const;

  // Stores the levels of 'target', the key of a seek, in 'levels', and those of
  // its string levels in 'strings', which can point into 'buffer'. Returns the
  // number of leading levels that it holds, and whether the seek starts past
  // the keys with them.
  TrieKeyCodec::ParsedKey parseKey(
      std::string_view target,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      velox::BufferPtr& buffer) const;

  // Returns the levels of the 'numRows' rows from 'startRow', those of each row
  // after those of the row before, and the strings of their string levels in
  // the same order, which are empty without string levels. Both live in the
  // scratch of the thread, which the next read of any trie chunk reuses.
  std::pair<std::span<const uint64_t>, std::span<const std::string_view>>
  levelsAndStringsOf(uint32_t startRow, uint32_t numRows) const;

  // Does readKeys() for a chunk with string levels, whose keys vary in size.
  void readStringKeys(
      uint32_t startRow,
      uint32_t numRows,
      std::vector<std::string_view>& keys,
      const KeyCursor::BufferAllocator& bufferAllocator) const;

  // Stores the levels of a source row in 'levels', and those of its string
  // levels in 'strings'. Each holds numLevels() entries.
  void levelsAt(
      uint32_t row,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings) const;

  // Stores in 'levels' the values of the levels of the 'numRows' rows from
  // 'startRow', those of each row after those of the row before, and in
  // 'strings' the strings of their string levels, laid out alike. 'strings' is
  // not used without string levels. Reads the values that the rows span at each
  // level, and their child offsets, together rather than one by one where the
  // level changes.
  void levelsOf(
      uint32_t startRow,
      uint32_t numRows,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings) const;

  // Defines the keys that reads take and return for the values of the levels.
  const std::shared_ptr<const TrieKeyCodec> keyCodec_;
  // Whether the views keep the structures of
  // Encoding::Options::cacheEncodingView.
  const bool cacheEncodingViews_;
  // Allocates the views, and the strings of a seek target that do not point
  // into the target.
  velox::memory::MemoryPool* const pool_;
  // The sort order of each level from the metadata of the index.
  const std::vector<SortOrder> sortOrders_;

  // Total source rows represented by the leaf values.
  uint32_t rowCount_{0};
  // Number of key columns and trie levels.
  uint32_t numLevels_{0};
  // The byte width of each level, or TrieKeyFormat::kStringLevelWidth for a
  // string level.
  std::vector<uint8_t> levelWidths_;
  // Whether a level holds strings, which makes the size of a key vary.
  bool hasStringLevels_{false};
  // Maps each value to its child range. The leaf level maps complete keys to
  // their source-row ranges and is the identity when every key is distinct.
  std::vector<detail::ChildOffsets> childOffsets_;
  // Holds the values sequence of each integral level. The entry of a string
  // level is not used.
  std::vector<std::unique_ptr<detail::KeySequence>> levelSequences_;
  // Holds the strings of each string level. The entry of an integral level is
  // not used. Empty without string levels.
  std::vector<std::unique_ptr<detail::StringSequence>> levelStrings_;
};

/// Creates a TrieKeyReader; 'cacheEncodingViews', 'keyCodec' and
/// 'sortOrders' are forwarded to it.
std::unique_ptr<KeyReader> createTrieKeyReader(
    std::string_view encodedKeys,
    const std::function<void*(uint32_t)>& stringBufferFactory,
    bool cacheEncodingViews,
    std::shared_ptr<const TrieKeyCodec> keyCodec,
    std::span<const SortOrder> sortOrders,
    velox::memory::MemoryPool* pool);

} // namespace facebook::nimble::index
