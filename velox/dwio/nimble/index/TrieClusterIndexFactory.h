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
#include "velox/dwio/nimble/index/KeyCursor.h"
#include "velox/dwio/nimble/index/TrieKeyFormat.h"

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
/// For the levels [7, 1] of types [kUint32, kUint8], Nimble's key is
/// 00 00000007 00 01. Nimble's key of a string level is a zero null indicator
/// and then the string as Velox's key encoding stores it, which
/// velox::serializer::KeyString defines: the bytes of the string with each 00
/// and 01 byte escaped as 01 followed by the byte, and a 00 terminator. For the
/// levels [7, "a"], it is 00 00000007 00 61 00. A kDescendingString level has
/// these bytes of its string inverted, the escapes and the terminator included:
/// 00 00000007 00 9E FF.
class TrieKeyCodec {
 public:
  virtual ~TrieKeyCodec() = default;

  /// Returns the size of a key whose levels have the types 'levelTypes', all
  /// integral.
  virtual size_t keySize(
      std::span<const TrieKeyFormat::LevelType> levelTypes) const = 0;

  /// Writes the key of 'levels', the values of the levels of a row, whose types
  /// are 'levelTypes', to the keySize(levelTypes) bytes at 'key'.
  virtual void encodeKey(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const = 0;

  /// Returns the key of 'levels', whose types are 'levelTypes'.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const;

  /// Writes the keys of a batch of rows. 'levels' holds the values of the
  /// levels of each row after those of the row before, and each key takes
  /// keySize(levelTypes) bytes of 'keys' after the key before. A codec
  /// overrides it to write a batch without a call per row.
  virtual void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* keys) const;

  /// Stores in 'levels' the levels of 'target', the key of a seek, among keys
  /// whose levels have the types 'levelTypes', and returns whether the seek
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
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      std::span<uint64_t> levels) const = 0;

  /// Returns the size of the key of 'levels' and 'strings', whose types are
  /// 'levelTypes'. The value of a string level, the level of a VARCHAR or
  /// VARBINARY key column, is a string rather than an integer. 'strings' holds
  /// one entry per level: the value of each string level, and nothing that is
  /// read at an integral level, whose value is in 'levels'.
  ///
  /// Keys with string levels go through this overload and those below with
  /// 'strings'. A codec that does not override them throws for such keys.
  ///
  /// A codec can keep the bytes of a string as they are in a key. Then no
  /// string of a level may start with another one, which the writer does not
  /// check: after the key of "a" and 0x62, 6162, the key of "ab" would sort by
  /// its next level.
  virtual size_t keySize(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const;

  /// Writes the key of 'levels' and 'strings', as for keySize() above, to the
  /// keySize(levels, strings, levelTypes) bytes at 'key', and returns the
  /// position after it.
  virtual char* encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      char* key) const;

  /// Returns the key of 'levels' and 'strings', as for keySize() above.
  std::string encodeKey(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes) const;

  /// Appends the keys of a batch of rows with string levels to 'keys', and
  /// writes their bytes to one allocation of 'bufferAllocator'. 'levels' and
  /// 'strings' hold the levels of each row after those of the row before. A
  /// codec overrides it to write a batch without calls per row.
  virtual void encodeKeys(
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
      const KeyCursor::BufferAllocator& bufferAllocator,
      std::vector<std::string_view>& keys) const;

  /// Returns a key that sorts right after 'key', the key of a row with string
  /// levels, and at or before every later key of an index. The default is 'key'
  /// followed by a zero byte, for keys that sort bytewise and none of which
  /// starts with another. A codec of other keys overrides it.
  virtual std::string nextKey(std::string key) const;

  /// Stores in 'levels' and 'strings' the levels of 'target', the key of a
  /// seek, among keys whose levels have the types 'levelTypes', and returns
  /// what parseKey() without 'strings' returns. Stores the value of each
  /// string level in 'strings', which holds one entry per level, and leaves
  /// the entries of integral levels and the 'levels' of string levels
  /// unspecified. The strings point into 'target', or into 'buffer' when
  /// 'target' does not hold their bytes as they are. 'buffer' is allocated from
  /// 'pool' when a string needs it and it is null or too small.
  ///
  /// The codec finds where each string of 'target' ends. Nimble's codec looks
  /// for its terminator. A codec that keeps strings as they are knows the
  /// format of the strings. When the files of an index have different formats,
  /// its factory records the format of each file as its
  /// ClusterIndexConfig::keyFormat, and createReader() opens the file with
  /// a codec of that format.
  ///
  /// When 'target' ends within an ascending string, the string is the rest of
  /// its bytes, which no key of the index has at this level, and the levels
  /// after it do not matter. A codec must reject a target that ends within a
  /// descending string, as Nimble's does: it sorts right before the keys whose
  /// strings start with the rest of its bytes, where no string sorts.
  ///
  /// A key followed by more bytes sorts right after the key, so it returns the
  /// levels of the key and true.
  virtual bool parseKey(
      std::string_view target,
      std::span<const TrieKeyFormat::LevelType> levelTypes,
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
  ///
  /// With a VARCHAR or VARBINARY key column, such a bound moves to the position
  /// right after its key that the codec's nextKey() returns, by default the key
  /// followed by a zero byte. A string has a next string only in ascending
  /// order, so Velox's key encoder fails to move a bound past most strings of a
  /// descending column.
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
