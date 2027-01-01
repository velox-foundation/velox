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

#include <memory>
#include <optional>
#include <string>

#include <folly/container/F14Map.h>

#include "velox/dwio/common/SelectiveColumnReader.h"
#include "velox/dwio/nimble/encodings/KeyPackCodecProvider.h"
#include "velox/dwio/nimble/selective/NimbleData.h"

namespace facebook::nimble {

/// Decodes the KeyPack codec streams of one stripe, each at most once.
///
/// An KeyPack column stores each stripe's present rows as one codec
/// container (see encodings/KeyPackCodecProvider.h). The container of a
/// flat map key coded as a follower is predicted from its leader key, so
/// decoding it needs the leader decoded first, even when the query does not
/// project the leader. The keys of one flat map share a cache: projected keys
/// register their enqueued codec streams, and a leader nobody projects is read
/// right away when a follower first needs it.
///
/// For example, with keys 7 (leader) and 9 (follower of 7) and a query that
/// projects only key 9, decoding key 9 reads and decodes key 7's codec stream
/// once, then decodes key 9 against it.
class KeyPackStripeCache {
 public:
  /// 'flatMapType' is the flat map whose keys are KeyPack values, or null
  /// for a top-level KeyPack column, which has no leader to resolve.
  KeyPackStripeCache(
      std::shared_ptr<const Type> flatMapType,
      StripeStreams& streams,
      velox::TypePtr keyPackType,
      velox::memory::MemoryPool& pool);

  /// Registers the enqueued codec stream of 'key'. A key is registered at most
  /// once.
  void addKey(const std::string& key, std::unique_ptr<StreamLoader> codec);

  /// Returns the decoded rows of 'key', decoding them and any leader they
  /// depend on on first use.
  const keypack::DecodedKeyPack& decode(const std::string& key);

 private:
  // A key's codec stream and, once decoded, its rows.
  struct Entry {
    std::unique_ptr<StreamLoader> codec;
    std::optional<keypack::DecodedKeyPack> decoded;
    // Set while the key is being decoded, to detect leader cycles.
    bool decoding{false};
  };

  // Reads the codec stream of a flat map key that no reader registered.
  std::unique_ptr<StreamLoader> readUnregisteredKey(
      const std::string& key) const;

  const std::shared_ptr<const Type> flatMapType_;
  StripeStreams* const streams_;
  const velox::TypePtr keyPackType_;
  velox::memory::MemoryPool* const pool_;
  // Decodes the containers. Set at construction, so a build without codecs
  // refuses KeyPack columns before reading.
  const keypack::KeyPackCodecProvider* const codecProvider_;
  // Node map: decode() returns references that must survive later inserts.
  folly::F14NodeMap<std::string, Entry> entries_;
};

/// Reads an KeyPack column: ARRAY(ARRAY(BIGINT)) rows, or ARRAY(BIGINT) id
/// lists, whose present rows are coded one stripe at a time as an key pack
/// codec container. Decodes
/// the stripe's container once, on the first values read, and returns
/// dictionary vectors over the decoded rows, so batches share the decoded
/// events without copying them. Supports only IS NULL and IS NOT NULL filters.
class KeyPackColumnReader : public velox::dwio::common::SelectiveColumnReader {
 public:
  KeyPackColumnReader(
      const velox::TypePtr& requestedType,
      const std::shared_ptr<const velox::dwio::common::TypeWithId>& fileType,
      NimbleParams& params,
      velox::common::ScanSpec& scanSpec);

  uint64_t skip(uint64_t numValues) override;

  void read(
      int64_t offset,
      const velox::RowSet& rows,
      const uint64_t* incomingNulls) override;

  void getValues(const velox::RowSet& rows, velox::VectorPtr* result) override;

  bool estimateMaterializedSize(size_t& byteSize, size_t& rowCount)
      const override;

 private:
  // Applies the IS NULL or IS NOT NULL filter, if any, and returns the passing
  // rows.
  velox::RowSet applyFilter(const velox::RowSet& rows);

  // Returns true when 'rows' map to consecutive decoded rows, none of them
  // null, so the result can share the decoded vector's buffers.
  bool decodedRowsAreConsecutive(const velox::RowSet& rows) const;

  // Shared with the other keys of a flat map; owned alone otherwise.
  std::shared_ptr<KeyPackStripeCache> cache_;
  // The key of this column in 'cache_'.
  std::string key_;
  // Present rows before the next row to read: the decoded row of the next
  // present row.
  int64_t numPresentRowsRead_{0};
  // Decoded row of each row of the last read range, or -1 for a null row.
  velox::raw_vector<velox::vector_size_t> decodedRows_;
};

} // namespace facebook::nimble
