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
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "velox/buffer/Buffer.h"
#include "velox/common/memory/MemoryPool.h"
#include "velox/dwio/nimble/index/ClusterIndexFactory.h"
#include "velox/dwio/nimble/index/SortOrder.h"

namespace facebook::nimble::index {

/// Defines the keys of a trie cluster index: the key that the values of
/// the levels of a row make, where a seek to a key starts, and the order of the
/// keys. The writer of the index bounds its partitions and chunks with these
/// keys, and its readers and key encoder take and return them. The built-in
/// index uses Nimble's key encoding: for each level, a zero null indicator and
/// the value big-endian, which sorts bytewise. An index over the keys of
/// another store, such as RocksDB internal keys, gives its factory a codec of
/// that format.
///
/// For the levels [7, 1] of widths [4, 1], Nimble's key is 00 00000007 00 01.
/// Nimble's key of a string level is a zero null indicator and then the string
/// as Velox's key encoding stores it, which velox::serializer::KeyString
/// defines: the bytes of the string with each 00 and 01 byte escaped as 01
/// followed by the byte, and a 00 terminator. For the levels [7, "a"], it is
/// 00 00000007 00 61 00. The string of a descending column has the bytes after
/// its null indicator inverted, the escapes and the terminator included: for
/// [7, "a"] with "a" descending, 00 00000007 00 9E FF.
class TrieKeyCodec {
 public:
  /// The levels of a seek target that parseKey() with 'strings' returns.
  struct ParsedKey {
    /// Number of leading levels of the target, whose values parseKey()
    /// stores. Fewer than the levels of a key when the target sorts after
    /// every key with these leading levels, as encodeKeyAfter() returns.
    size_t numLevels{0};
    /// Whether a seek starts past the keys with the parsed levels, as
    /// parseKey() without 'strings' returns. Always true when 'numLevels' is
    /// fewer than the levels of a key.
    bool after{false};
  };

  virtual ~TrieKeyCodec() = default;

  /// Returns the size of a key whose levels are 'levelWidths' bytes wide.
  virtual size_t keySize(std::span<const uint8_t> levelWidths) const = 0;

  /// Writes the key of 'levels', the values of the levels of a row, whose
  /// widths are 'levelWidths', to the keySize(levelWidths) bytes at 'key'.
  virtual void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths,
      char* key) const = 0;

  /// Returns the key of 'levels', whose widths are 'levelWidths'.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths) const;

  /// Writes the keys of a batch of rows. 'levels' holds the values of the
  /// levels of each row after those of the row before, and each key takes
  /// keySize(levelWidths) bytes of 'keys' after the key before. A codec
  /// overrides it to write a batch without a call per row.
  virtual void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const uint8_t> levelWidths,
      char* keys) const;

  /// Stores in 'levels' the levels of 'target', the key of a seek, among keys
  /// whose levels are 'levelWidths' bytes wide, and returns whether the seek
  /// starts past the keys with those levels:
  ///   - false when 'target' is a key of the index, with its own levels. An
  ///     inclusive seek starts at the first key equal to it, and an exclusive
  ///     seek at the first key after it.
  ///   - false when 'target' is no key of the index and sorts right before the
  ///     keys of 'levels', such as a prefix of a key before its padding with
  ///     zeros. A seek starts at the first key at or after 'levels'. An
  ///     exclusive seek starts after the keys equal to 'levels', so 'levels'
  ///     must be the levels of no key.
  ///   - true when 'target' is no key of the index and sorts right after the
  ///     keys of 'levels', such as a target longer than the keys after the keys
  ///     of its leading bytes. A seek starts at the first key after 'levels',
  ///     inclusive or not.
  ///
  /// For keys of the big-endian bytes of levels 4 and 1 bytes wide, the target
  /// 00000007 01 is the key of levels [7, 1] and returns false. Its prefix
  /// 00000007 takes the levels [7, 0] of its padding and returns false, and
  /// 00000007 01 05 takes the levels [7, 1] of its leading bytes and returns
  /// true.
  virtual bool parseKey(
      std::string_view target,
      std::span<const uint8_t> levelWidths,
      std::span<uint64_t> levels) const = 0;

  /// Returns the size of the key of 'levels' and 'strings', whose widths are
  /// 'levelWidths'. A level of width TrieKeyFormat::kStringLevelWidth is a
  /// string level, the level of a VARCHAR or VARBINARY key column, whose value
  /// is a string rather than an integer. 'strings' holds one entry per level:
  /// the value of each string level, and nothing that is read at an integral
  /// level, whose value is in 'levels'.
  ///
  /// Keys with string levels go through this overload and those below with
  /// 'strings'. A codec that does not override them throws for such keys.
  virtual size_t keySize(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths) const;

  /// Writes the key of 'levels' and 'strings', as for keySize() above, whose
  /// levels sort in 'sortOrders', to the keySize(levels, strings, levelWidths)
  /// bytes at 'key'.
  virtual void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders,
      char* key) const;

  /// Returns the key of 'levels' and 'strings', as for encodeKey() above.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders) const;

  /// Returns a seek target that sorts after every key whose leading levels are
  /// 'levels' and 'strings', of widths 'levelWidths' and orders 'sortOrders',
  /// and before every key after them. The leading levels can be fewer than the
  /// levels of a key, as for the next key after a descending string, which
  /// has no next string. A codec that supports string levels implements it.
  ///
  /// For Nimble's keys it is the key of the leading levels followed by 01, the
  /// null indicator of a null, which sorts after every value.
  virtual std::string encodeKeyAfter(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders) const;

  /// Stores in 'levels' and 'strings' the levels of 'target', the key of a
  /// seek, among keys whose levels are 'levelWidths' bytes wide and sort in
  /// 'sortOrders'. Stores the value of each string level in 'strings', which
  /// holds one entry per level, and leaves the entries of integral levels and
  /// the 'levels' of string levels unspecified. The strings point into
  /// 'target', or into 'buffer' when 'target' does not hold their bytes as they
  /// are. 'buffer' is allocated from 'pool' when a string needs it and it is
  /// null or too small. Returns the number of leading levels that 'target'
  /// holds, and whether the seek starts past the keys with those levels, as
  /// parseKey() without 'strings' returns. A target of encodeKeyAfter() holds
  /// its leading levels and starts past them.
  virtual ParsedKey parseKey(
      std::string_view target,
      std::span<const uint8_t> levelWidths,
      std::span<const SortOrder> sortOrders,
      velox::memory::MemoryPool* pool,
      std::span<uint64_t> levels,
      std::span<std::string_view> strings,
      velox::BufferPtr& buffer) const;

  /// Returns the order of the keys, or null when they sort bytewise. The
  /// comparator lives as long as the codec.
  virtual const KeyComparator* keyComparator() const {
    return nullptr;
  }
};

/// Returns the codec of Nimble's key encoding, which every factory of the
/// built-in index shares. An index that nests the built-in trie cluster
/// index, such as a weighted cluster index, reads and writes its keys with it.
const std::shared_ptr<const TrieKeyCodec>& nimbleKeyCodec();

/// Creates the writers, readers and key encoders of a trie cluster
/// index, whose keys its codec defines. An index over keys of another format
/// registers a factory of its codec under its own name.
class TrieClusterIndexFactory : public ClusterIndexFactory {
 public:
  /// Creates the factory of the built-in index, kTrieClusterIndexName,
  /// whose codec is Nimble's key encoding. It takes only complete keys.
  TrieClusterIndexFactory();

  /// Creates the factory of the index named 'name', whose keys 'keyCodec'
  /// defines.
  explicit TrieClusterIndexFactory(
      std::string name,
      std::shared_ptr<const TrieKeyCodec> keyCodec);

  std::string_view name() const override;

  std::unique_ptr<IndexWriter> createWriter(
      const IndexConfig& config,
      const velox::TypePtr& inputType,
      velox::memory::MemoryPool* pool,
      const Options& options) const override;

  /// Returns a key encoder that turns the values of the key columns of a row
  /// into the values of the levels, as the writer of the index does, and writes
  /// their key with the codec. Like the Velox key encoder, it encodes lookup
  /// bounds as an inclusive lower key and an exclusive upper key: an exclusive
  /// lower bound and an inclusive upper bound move to the next values of the
  /// levels, in the order of the index. An inclusive upper bound with no next
  /// values has no upper key.
  ///
  /// For a BIGINT key column, ascending, the values 5 and 6 are the levels
  /// 5 ^ 2^63 and 6 ^ 2^63, and an exclusive lower bound of 5 is the key of 6.
  /// The next value of a string of a VARCHAR or VARBINARY column is the string
  /// followed by a zero byte, or for a descending column the string without its
  /// last zero byte, so a carry into the levels before stops there. A
  /// descending string that does not end with a zero byte has no next string,
  /// so the key moves past every key with the levels up to the string, with
  /// TrieKeyCodec::encodeKeyAfter(). Velox's key encoder fails on that bound.
  std::unique_ptr<IndexKeyEncoder> createKeyEncoder(
      const std::vector<std::string>& columns,
      const velox::RowTypePtr& inputType,
      const std::vector<SortOrder>& sortOrders,
      velox::memory::MemoryPool* pool) const override;

  std::unique_ptr<ClusterIndexBase> createReader(
      Section rootSection,
      velox::memory::MemoryPool* pool,
      const IndexLookup::Options& options) const override;

  /// Returns the order of the keys of the codec.
  const KeyComparator* keyComparator() const override;

  /// Returns the codec of the index. Test-only.
  const std::shared_ptr<const TrieKeyCodec>& testingKeyCodec() const;

 private:
  // Names the index in the registry and in the index descriptors of files.
  const std::string name_;
  // Defines the keys that the writer, the readers and the key encoder of the
  // index take and return.
  const std::shared_ptr<const TrieKeyCodec> keyCodec_;
};

} // namespace facebook::nimble::index
