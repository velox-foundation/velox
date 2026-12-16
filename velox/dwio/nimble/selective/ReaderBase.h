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

#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "folly/Function.h"
#include "folly/container/F14Map.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/Options.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/index/ChunkStatsGroup.h"
#include "velox/dwio/nimble/index/ClusterIndex.h"
#include "velox/dwio/nimble/stats/VectorizedStatistics.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/DataInput.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletReaderCache.h"

namespace facebook::nimble {

class SharedDictionaryAlphabet;

/// Loads a shared dictionary alphabet when its first encoded chunk is read.
using DictionaryAlphabetLoader =
    folly::Function<std::shared_ptr<const SharedDictionaryAlphabet>()>;

class ReaderBase {
 public:
  static std::shared_ptr<ReaderBase> create(
      std::unique_ptr<velox::dwio::common::BufferedInput> input,
      const velox::dwio::common::ReaderOptions& options);

  /// Creates a ReaderBase sharing a cached TabletReader and pre-loaded
  /// schemas. The tablet's metadata (footer, stripes, ClusterIndex) is shared
  /// across all ReaderBase instances using the same tablet. Each ReaderBase
  /// still owns its own BufferedInput for data IO.
  ///
  /// Takes the entry by shared_ptr and retains it: the returned ReaderBase
  /// aliases its tablet pointer onto the entry, so the entry cannot retire
  /// while this reader is still reading through it. There is one
  /// CachedTabletReader per file, shared by every consumer, so moving members
  /// out of it would empty it for everyone else.
  static std::shared_ptr<ReaderBase> create(
      std::unique_ptr<velox::dwio::common::BufferedInput> input,
      const std::shared_ptr<CachedTabletReader>& cachedTablet,
      const velox::dwio::common::ReaderOptions& options);

  velox::dwio::common::BufferedInput& input() {
    return *input_;
  }

  const TabletReader& tablet() const {
    return *tablet_;
  }

  velox::memory::MemoryPool* pool() const {
    return pool_;
  }

  const std::shared_ptr<velox::random::RandomSkipTracker>& randomSkip() const {
    return randomSkip_;
  }

  /// Returns the Nimble-native schema representation stored in the file.
  /// This is the internal schema format read from the file footer, containing
  /// Nimble-specific type information like stream descriptors, FlatMap
  /// structure, and encoding metadata. Used for low-level stream access and
  /// decoding.
  ///
  /// Column names in nimbleSchema() match those in fileSchema() since both are
  /// derived from the same file footer.
  const std::shared_ptr<const Type>& nimbleSchema() const {
    return nimbleSchema_;
  }

  /// Returns the Velox-compatible schema representation stored in the file.
  /// Converted from nimbleSchema() to Velox RowType. Column names come from
  /// the file footer and may differ from the table schema (from metastore) due
  /// to schema evolution (e.g., column renames).
  ///
  /// Note: When reading, column matching between file schema and table schema
  /// is done by column ID (position), not by name. The scanSpec_ uses table
  /// schema column names for query processing. Use Reader::updateColumnNames()
  /// to align file schema column names with table schema when needed.
  const velox::RowTypePtr& fileSchema() const {
    return fileSchema_;
  }

  /// Returns the file schema with node IDs for column projection.
  /// This is a TypeWithId wrapper around fileSchema() that assigns unique node
  /// IDs to each schema node (columns, nested fields). These IDs are used by
  /// column readers to map schema nodes to Nimble stream offsets during
  /// reading.
  ///
  /// When scanSpec_ is provided, the TypeWithId is created with scan spec
  /// context. The scanSpec_ uses table schema column names (from metastore),
  /// while fileSchema_ has file column names. Column matching is done by
  /// column ID (position), not by name.
  ///
  /// Lazily initialized on first access and cached for subsequent calls.
  const std::shared_ptr<const velox::dwio::common::TypeWithId>&
  fileSchemaWithId() const {
    if (!fileSchemaWithId_) {
      fileSchemaWithId_ = scanSpec_
          ? velox::dwio::common::TypeWithId::create(fileSchema_, *scanSpec_)
          : velox::dwio::common::TypeWithId::create(fileSchema_);
    }
    return fileSchemaWithId_;
  }

  /// Returns the ScanSpec from ReaderOptions, shared by row and index readers.
  const std::shared_ptr<velox::common::ScanSpec>& scanSpec() const {
    return scanSpec_;
  }

  /// Returns whether the file has a vectorized stats section.
  bool hasFileColumnStatistics() const;

  /// Returns the file-level statistics of a schema node, or null if the file
  /// has none for it. In lazy mode, builds the node's statistics on first
  /// call.
  const ColumnStatistics* fileColumnStatistics(uint32_t nodeId) const;

  /// Returns the logical size from the node's file-level statistics, or
  /// std::nullopt if the file has none for it. In lazy mode, reads only the
  /// logical size stream.
  std::optional<uint64_t> fileColumnLogicalSize(uint32_t nodeId) const;

 private:
  // 'sharedTablet' is true when other readers may use 'tablet', so this reader
  // leaves the tablet's preloaded stats section for them instead of taking it.
  ReaderBase(
      std::unique_ptr<velox::dwio::common::BufferedInput> input,
      std::shared_ptr<TabletReader> tablet,
      bool sharedTablet,
      const std::shared_ptr<velox::random::RandomSkipTracker>& randomSkip,
      const std::shared_ptr<velox::common::ScanSpec>& scanSpec,
      std::shared_ptr<const Type> nimbleSchema,
      velox::RowTypePtr fileSchema,
      bool lazyFileStats,
      velox::memory::MemoryPool* pool);

  const std::unique_ptr<velox::dwio::common::BufferedInput> input_;
  const std::shared_ptr<TabletReader> tablet_;
  velox::memory::MemoryPool* const pool_;
  const std::shared_ptr<velox::random::RandomSkipTracker> randomSkip_;
  const std::shared_ptr<velox::common::ScanSpec> scanSpec_;
  const std::shared_ptr<const Type> nimbleSchema_;
  const velox::RowTypePtr fileSchema_;
  // Empty in lazy mode.
  // TODO: Delete once the lazy path is fully rolled out.
  const std::vector<std::unique_ptr<ColumnStatistics>> fileColumnStats_;
  // Null in eager mode, or if the file has no stats section. Holds the
  // section, and its cache pin when cached.
  const std::unique_ptr<VectorizedFileStats> lazyStats_;
  mutable std::shared_ptr<const velox::dwio::common::TypeWithId>
      fileSchemaWithId_;
};

/// Physical file location of a stream within a stripe. Used to plan IO
/// without immediately enqueueing reads, enabling callers to collect regions
/// across multiple stripes for a single coalesced load.
struct StreamLocation {
  uint32_t streamId{};
  velox::common::Region region;
};

/// Cloned BufferedInput for lazy I/O columns, loaded on first lazy access.
/// All lazy columns in a stripe share a single LazyInput so their
/// streams are coalesced into one WS read instead of N separate reads.
///
/// NOTE: this object is not thread-safe.
class LazyInput {
 public:
  explicit LazyInput(std::unique_ptr<velox::dwio::common::BufferedInput> input)
      : input_(std::move(input)) {}

  /// Triggers WS I/O to load all enqueued lazy streams. Idempotent —
  /// only the first call fetches data; subsequent calls are no-ops.
  void load();

  /// Returns the underlying BufferedInput for stream routing.
  velox::dwio::common::BufferedInput* bufferedInput() const {
    return input_.get();
  }

 private:
  std::unique_ptr<velox::dwio::common::BufferedInput> input_;
  bool loaded_{false};
};

/// Streams of the stripes of an index lookup, loaded before the lookup reads
/// its first stripe. A lookup reads the same streams from each of its stripes,
/// so loading them as one DataInput batch, one group per stripe, lets a remote
/// store serve the lookup in one round of coalesced reads instead of one read
/// per stripe.
class PreloadedStreams {
 public:
  /// Loads streams `streamIds` of each stripe in `stripes` of `tablet` through
  /// `dataInput`, which it clears first. `stripes` and `streamIds` must be
  /// strictly ascending. A cached `dataInput` caches each stripe whole. The
  /// bytes of a stripe stay valid until the stripe is released or `dataInput`
  /// is cleared.
  PreloadedStreams(
      const TabletReader& tablet,
      std::span<const uint32_t> stripes,
      std::span<const uint32_t> streamIds,
      DataInput& dataInput);

  /// Returns the position of stripe `stripe` among the preloaded stripes, or
  /// std::nullopt if it was not preloaded.
  std::optional<size_t> stripePosition(uint32_t stripe) const;

  /// Returns the bytes of stream `streamId` of the stripe at `stripePosition`
  /// among the preloaded stripes, or std::nullopt if the stream was not
  /// preloaded. An empty stream has no bytes. Fails if the stripe is released.
  std::optional<std::string_view> bytes(
      size_t stripePosition,
      uint32_t streamId) const;

  /// Frees the bytes of the stripe at `stripePosition`, which the caller reads
  /// no more.
  void release(size_t stripePosition);

 private:
  // Marks a stream with no bytes in 'enqueueIndices_'.
  static constexpr uint32_t kEmptyStream{std::numeric_limits<uint32_t>::max()};

  // Marks a stream ID that was not preloaded in 'streamPositions_'.
  static constexpr uint32_t kNotPreloaded{std::numeric_limits<uint32_t>::max()};

  // The preloaded stripes, in ascending order.
  const std::vector<uint32_t> stripes_;
  // Number of stream IDs given to the constructor.
  const size_t numStreams_;
  // Position of each preloaded stream among the stream IDs given to the
  // constructor, by stream ID. Looked up for every stream of every stripe, so
  // indexed rather than hashed.
  std::vector<uint32_t> streamPositions_;
  // Index in 'bufferRefs_' of each preloaded stream of each stripe, by stripe
  // position and then stream position.
  std::vector<uint32_t> enqueueIndices_;
  // Bytes of each enqueued stream, held by the DataInput.
  std::span<const DataInput::BufferRef> bufferRefs_;
  // Keeps the loaded bytes of each stripe alive, by stripe position. Empty for
  // a stripe without bytes or once released.
  std::vector<DataInput::Handle> stripeHandles_;
};

class StripeStreams {
 public:
  explicit StripeStreams(const std::shared_ptr<ReaderBase>& readerBase)
      : readerBase_(readerBase) {}

  /// Serves the streams that `preloadedStreams` holds from memory. Pass
  /// nullptr to read every stream through the input again. The caller keeps
  /// `preloadedStreams` alive while the streams of a stripe are in use.
  void setPreloadedStreams(const PreloadedStreams* preloadedStreams) {
    preloadedStreams_ = preloadedStreams;
    updatePreloadedStripePosition();
  }

  void setStripe(int stripe) {
    stripe_ = stripe;
    updatePreloadedStripePosition();
    lazyInput_.reset();
    dictionaryInputs_.clear();
    // Keep previous stripe's shared_ptrs (StripeGroup, ChunkStatsGroup)
    // alive while loading the new stripe. This prevents the weak-pointer
    // cache entries from expiring when consecutive stripes share the same
    // group index, avoiding redundant metadata re-reads and re-parses.
    auto prevHolder = std::move(stripeIdentifier_);
    stripeIdentifier_ = readerBase_->tablet().stripeIdentifier(stripe_);
  }

  /// Returns true if stream `streamId` of the current stripe has bytes.
  bool hasStream(int streamId) const;

  /// Enqueue a stream for loading. When lazyColumnIo is true, routes to the
  /// lazy input clone; otherwise to the main (eager) input.
  std::unique_ptr<velox::dwio::common::SeekableInputStream> enqueue(
      int streamId,
      bool lazyColumnIo = false);

  /// Returns the physical file location of each requested stream in the
  /// current stripe. Streams that do not exist or have zero size return
  /// nullopt at the corresponding index. Does not enqueue IO.
  std::vector<std::optional<StreamLocation>> locateStreams(
      std::span<const uint32_t> streamIds) const;

  void load() {
    readerBase_->input().load(velox::dwio::common::LogType::STREAM_BUNDLE);
  }

  /// Create a lazy input clone for lazy column I/O. Ownership is held
  /// by StripeStreams; the clone is valid until the next setStripe() call.
  LazyInput* createLazyInput();

  /// Loads the lazy input clone, if one exists. Idempotent.
  void loadLazyInput() {
    if (lazyInput_) {
      lazyInput_->load();
    }
  }

  int32_t stripeIndex() const {
    return stripe_;
  }

  const index::ClusterIndexBase* clusterIndex() const {
    return readerBase_->tablet().clusterIndex();
  }

  std::shared_ptr<index::StreamIndex> streamIndex(int streamId) const;

  /// Returns a lazy alphabet loader for a value stream, or nullptr if it has
  /// no dictionary binding in the current stripe.
  DictionaryAlphabetLoader dictionaryAlphabetLoader(uint32_t valueStreamId);

 private:
  // A stream of the current stripe, enqueued on the input or served from the
  // preloaded streams.
  struct EnqueuedStream {
    // Null if the stream has no bytes in the current stripe.
    std::unique_ptr<velox::dwio::common::SeekableInputStream> input;
    // Serialized byte length of the stream.
    uint64_t size{};
  };

  std::optional<velox::common::Region> streamRegion(int streamId) const;

  // Sets 'preloadedStripePosition_' for the current stripe.
  void updatePreloadedStripePosition();

  // Returns the bytes of stream `streamId` of the current stripe, or
  // std::nullopt if it was not preloaded.
  std::optional<std::string_view> preloadedBytes(int streamId) const;

  // Returns stream `streamId` of the current stripe from the preloaded streams,
  // or else enqueues it on `input`. Looks a preloaded stream up only in the
  // preloaded streams, since the location of each stream of each FlatMap key is
  // a cache miss in the stripe metadata.
  EnqueuedStream enqueueStream(
      velox::dwio::common::BufferedInput& input,
      int streamId);

  const std::shared_ptr<ReaderBase> readerBase_;

  const PreloadedStreams* preloadedStreams_{nullptr};
  // Position of the current stripe among the preloaded stripes, or
  // std::nullopt if it was not preloaded. Set with the stripe, since every
  // stream of the stripe looks it up.
  std::optional<size_t> preloadedStripePosition_;
  int stripe_{};
  // Owns the lazy input clone for the current stripe. Reset on
  // setStripe(). StructColumnReader holds a raw LazyInput* pointer,
  // guarded by the numReads_ version check.
  std::unique_ptr<LazyInput> lazyInput_;
  std::optional<StripeIdentifier> stripeIdentifier_;
  // Inputs awaiting alphabet creation, keyed by projected value stream ID.
  folly::F14FastMap<uint32_t, EnqueuedStream> dictionaryInputs_;
};

} // namespace facebook::nimble
