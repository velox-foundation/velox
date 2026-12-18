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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <folly/Executor.h>
#include <folly/coro/Task.h>
#include <folly/io/IOBufQueue.h>

#include "velox/buffer/BufferPool.h"
#include "velox/dwio/nimble/common/RowRange.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/index/KeyCursor.h"
#include "velox/dwio/nimble/index/NimbleIterator.h"
#include "velox/dwio/nimble/index/StripeStreams.h"
#include "velox/serializers/KeyEncoder.h"

namespace facebook::nimble {

class Type;

namespace detail {

class ScanPrefetcher;

/// Owns an index scan and its bounded stripe-stream prefetch for one iterator.
/// Is not thread-safe. The owning iterator must serialize cursor calls.
/// Resets and joins prefetch before using mutable projector APIs on the caller.
class IndexScanCursor final {
 public:
  using ProjectorPtr = std::shared_ptr<NimbleIndexProjector>;

  /// Turns the streams of a loaded stripe into the entries that the iterator
  /// serves. The iterator that serves entries implements it.
  class StripeMaterializer {
   public:
    /// The entries of a materialized stripe: the key and the value of each
    /// entry, in key order, and the storage that they view.
    struct Entries {
      /// Allocates the storage of the entries with 'iobufFactory' while the
      /// entry decoder fills them. The materializer then detaches the factory,
      /// which the entries can outlive.
      explicit Entries(folly::IOBufFactory& iobufFactory);

      /// Hold the bytes of the keys and of the values that the entries view.
      folly::IOBufQueue keyStorage{folly::IOBufQueue::cacheChainLength()};
      folly::IOBufQueue valueStorage{folly::IOBufQueue::cacheChainLength()};
      /// The key and the value of each entry.
      std::vector<std::string_view> keys;
      std::vector<std::string_view> values;
      /// The rows of the file that the entries came from.
      velox::vector_size_t numRows{0};
    };

    virtual ~StripeMaterializer() = default;

    /// Decodes the selected rows of a stripe and turns them into the entries
    /// that the iterator serves. The selection of the stripe holds the
    /// selected rows. The stripe holds the streams that the cursor loaded, or
    /// no streams when the materializer keeps the stripe from an earlier
    /// call, as loadedStripe() reports. 'keyCursor' reads the keys of the
    /// selected rows from the cluster index of the file, in row order, and
    /// the entries can take their keys from it. It reads on from the key
    /// cursor of the scan, which decodes the keys of the stripe from its key
    /// chunk when the stripe came with one, and then skips the keys of the
    /// stripe that the materializer left unread. Runs on the caller of
    /// co_nextStripe(), including when prefetch is enabled.
    virtual folly::coro::Task<std::unique_ptr<Entries>> materialize(
        ProjectedStripe stripe,
        index::KeyCursor& keyCursor) = 0;

    /// Optional overload allowing progressive first-stripe decoding to retain
    /// the bound stripe across slices. Defaults to the 2-argument form.
    virtual folly::coro::Task<std::unique_ptr<Entries>> materialize(
        ProjectedStripe stripe,
        bool /*retainStripe*/,
        index::KeyCursor& keyCursor) {
      co_return co_await materialize(std::move(stripe), keyCursor);
    }

    /// Returns the stripe 'stripeIndex' when the materializer keeps it from
    /// an earlier call, with its streams and its key chunk, so that the
    /// cursor does not load the stripe again. Returns null otherwise.
    virtual const ProjectedStripe* loadedStripe(uint32_t stripeIndex) const = 0;

    /// Releases any stripe retained by the materializer (e.g., an unfinished
    /// progressive seek reset before reaching the final slice).
    virtual void releaseStripe() {}
  };

  /// Creates a cursor that owns `projector` and materializes loaded stripes
  /// with `materializer`. Neither may be null. When configured, prefetch loads
  /// encoded streams ahead; materialization stays on the caller of
  /// co_nextStripe().
  static std::shared_ptr<IndexScanCursor> create(
      std::unique_ptr<NimbleIndexProjector> projector,
      std::shared_ptr<StripeMaterializer> materializer,
      const NimbleIterator::Options& options);

  /// Returns the decoding options of the files of 'projector', with the
  /// caller's scratch-buffer pool. See NimbleIterator::Options for
  /// 'cacheEncodingView'.
  static Encoding::Options encodingOptions(
      const NimbleIndexProjector& projector,
      bool cacheEncodingView,
      velox::BufferPool* bufferPool);

  /// Requests cancellation and defers producer cleanup until its tasks stop.
  /// Joins synchronously if asynchronous cleanup cannot start.
  ~IndexScanCursor();

  IndexScanCursor(const IndexScanCursor&) = delete;
  IndexScanCursor& operator=(const IndexScanCursor&) = delete;
  IndexScanCursor(IndexScanCursor&&) = delete;
  IndexScanCursor& operator=(IndexScanCursor&&) = delete;

  /// Resolves the encoded key bounds and starts stripe loading. Returns the
  /// selected file-row bounds for the iterator to navigate, or nullopt on a
  /// miss. Blocks until the prefetch of the previous scan stops.
  std::optional<RowRange> seek(
      const velox::serializer::EncodedKeyBounds& bounds);

  /// Resolves the encoded key bounds and starts loading the selected stripes
  /// in reverse. Returns the selected file-row bounds, or nullopt on a miss.
  /// Blocks until the prefetch of the previous scan stops.
  std::optional<RowRange> seekForPrev(
      const velox::serializer::EncodedKeyBounds& bounds);

  /// Starts a scan at the first file row. Blocks until the prefetch of the
  /// previous scan stops.
  std::optional<RowRange> seekToFirst();

  /// Starts a reverse scan and returns the range of its last file row, or
  /// nullopt for an empty file. Blocks until the prefetch of the previous scan
  /// stops.
  std::optional<RowRange> seekToLast();

  /// Starts a scan over the file rows 'rows', in descending order when
  /// 'reverse' is true. Returns the selected file-row bounds, or nullopt when
  /// no rows are selected. Blocks until the prefetch of the previous scan
  /// stops.
  std::optional<RowRange> seekRows(RowRange rows, bool reverse);

  /// Clears the active scan and its outstanding prefetch, and releases its key
  /// cursor. Blocks until the prefetch stops.
  void reset();

  /// Turns the verification of stream checksums on or off for the next scans.
  /// Must be called without an active scan, such as after reset().
  void setVerifyStreamChecksums(bool verifyStreamChecksums);

  /// Switches point-lookup mode on or off between scans when a cached iterator
  /// is reused for both point lookups and range scans. Must be called after
  /// reset(). Enabling point-lookup mode clears progressive decoding.
  void setForGet(bool forGet);

  /// Enables or disables progressive first-stripe slicing for unbounded non-get
  /// seeks. Must be called after reset(), and enabling requires `!forGet`.
  void setProgressiveDecode(bool progressiveDecode);

  /// Loads the next selected stripe, or waits for its prefetched streams, then
  /// materializes it on the caller with a key cursor over its selected rows.
  /// Its selected rows start at the iterator's file-level 'row', and the call
  /// returns its entries. The iterator reads the stripes in scan order and
  /// supplies the first selected row of each stripe (see nextStripeRows()), or
  /// of each slice of a progressive seek. The cursor does not load a stripe
  /// whose streams the materializer keeps.
  ///
  /// The first stripe of a forward seek reads its keys from the key cursor of
  /// the seek, which starts with the key chunk that the seek found its first
  /// row in. A later stripe that came with its key chunk reads its keys from a
  /// new key cursor over its selected rows, which decodes them from that chunk,
  /// and a stripe without one reads on from the key cursor of the stripe before
  /// it. The cursor releases the key cursor after the last stripe.
  ///
  /// A reverse scan reads each stripe's keys in row order with its own key
  /// cursor, because a key cursor reads forward only.
  ///
  /// With prefetch enabled, later calls rethrow a load failure until the next
  /// seek. A stripe that fails after its streams load stays the next stripe, so
  /// without prefetch a call with the same 'row' retries it. A prefetched
  /// stripe has left the prefetch queue, so reset or seek before reading again
  /// after it fails. Calls fail until then.
  folly::coro::Task<std::unique_ptr<StripeMaterializer::Entries>> co_nextStripe(
      uint32_t row);

  /// Returns the selected file rows of the next stripe of the scan, or nullopt
  /// when no stripe remains.
  std::optional<RowRange> nextStripeRows() const;

  /// Returns the number of rows of the file.
  uint32_t numRows() const;

  /// Returns approximate cumulative projector and cursor statistics.
  /// Counters can reflect different points of an active prefetch load.
  NimbleIterator::Stats stats() const;

 private:
  // Initializes projector access and the configured scan limits.
  IndexScanCursor(
      std::unique_ptr<NimbleIndexProjector> projector,
      std::shared_ptr<StripeMaterializer> materializer,
      const NimbleIterator::Options& options);

  // Resolves 'bounds' for seek() when the projector co-loads key streams. The
  // stripe that the first selected row can lie in comes with its key stream:
  // from the materializer when it holds the stripe, and otherwise from a load.
  // The lookup resolves the lower bound in that key chunk instead of reading
  // the index. The scan reads a loaded stripe first, and a seek that selects
  // no row counts it as skipped.
  std::vector<StripeSelection> coLoadLookup(
      const velox::serializer::EncodedKeyBounds& bounds);

  // Positions the cursor at the start of the resolved stripe selections.
  void setStripeSelections(
      std::vector<StripeSelection> selections,
      bool reverse);

  // Returns the selection of the next stripe, and checks that its selected rows
  // start at 'row'.
  const StripeSelection& selectStripe(uint32_t row) const;

  // Returns the key cursor of the active scan, at the first selected row of
  // 'selection'. The first stripe of a seek reads from the key cursor of the
  // seek, which starts with the key chunk that the seek found its first row
  // in, and a later stripe reads on from the key cursor before it. A stripe
  // gets a new key cursor instead in three cases:
  // 1. It is not the first stripe of the scan and came with 'keyChunk'. The
  //    key cursor covers its selected rows and decodes their keys from the
  //    chunk.
  // 2. It is a stripe of a reverse scan. The key cursor covers its selected
  //    rows.
  // 3. The scan has no key cursor, because seekRows() started the scan, as
  //    seekToFirst() and a turn do, or because a stripe failed. The key cursor
  //    covers the selected rows of a stripe that came with 'keyChunk', and
  //    otherwise the rows from the stripe to the end of the scan.
  index::KeyCursor* ensureKeyCursor(
      const StripeSelection& selection,
      const std::optional<index::ClusterIndexBase::KeyChunk>& keyChunk);

  // Starts bounded stripe prefetch for the active scan, when configured.
  void startPrefetch();

  // Enables progressive first-stripe slicing when the cursor is configured for
  // it and the current unbounded non-get seek does not prefetch.
  void maybeSetProgressiveSeek(
      const velox::serializer::EncodedKeyBounds& bounds);

  // Creates owned cancellation work before clearing the producer.
  folly::coro::Task<void> co_resetPrefetch();

  // Shares the projector with its background prefetch task.
  const ProjectorPtr projector_;
  // Executor used to load encoded stripe streams ahead of the consumer.
  const folly::Executor::KeepAlive<> prefetchExecutor_;
  // Maximum number of prefetched stripes queued ahead of the consumer.
  const uint32_t maxPrefetchStripes_;
  // Number of batches that 'maxPrefetchStripes_' is split into, each loaded in
  // one read.
  const uint32_t numPrefetchBatches_;
  // Materializes stripes on the iterator caller.
  const std::shared_ptr<StripeMaterializer> stripeMaterializer_;
  // Contiguous file-row range selected by the active key bounds.
  std::optional<RowRange> range_;
  // Selects contiguous stripes in scan order. Empty means the scan has no
  // selected rows and cannot prefetch.
  std::vector<StripeSelection> stripeSelections_;
  // Whether the scan reads the selected stripes in descending order.
  bool reverse_{false};
  // Whether the next read decodes only the last row of a multi-row stripe, so
  // that seekToLast() decodes one row instead of the whole last stripe. The
  // last stripe is then decoded in two parts, as a split last stripe. For
  // example, when the last stripe holds file rows 8 to 11:
  // 1. seekToLast() selects only the last row, file row 11.
  // 2. The first read decodes that row and keeps the streams of the stripe in
  //    'loadedStripe_'. It then selects rows 0 to 2 inside the stripe, which
  //    are file rows 8 to 10. These rows start at row 0 of the stripe, because
  //    seekToLast() selects whole stripes.
  // 3. The next read decodes those rows from the kept streams.
  // When the materializer holds the stripe at the end of the first read, as a
  // get iterator does, that read drops its copy of the streams, because the
  // next read takes the held stripe, which requires an empty 'loadedStripe_'.
  // seekForPrev() decodes all the selected rows of its first stripe at once,
  // because it starts a scan over a key range, while a caller of seekToLast()
  // often reads only the last entry, such as to find the largest key.
  bool lastRowOnly_{false};
  // Reads the keys of the active scan from the first row of the next stripe,
  // holding only the key chunks that it reads. A seek starts it with the chunk
  // of its first row, which other readers of the index can otherwise evict
  // from the index's cache before the scan reads its keys. A later stripe that
  // came with its key chunk replaces it with a key cursor over the stripe's
  // selected rows that decodes their keys from the chunk, and a stripe without
  // one reads its keys on from it, through the index. Null after the last
  // stripe, after a stripe that failed, and when seekRows() or seekForPrev()
  // starts a scan, so that the next stripe creates one (see
  // ensureKeyCursor()). A reverse scan
  // drops it after each stripe, because the next stripe of the scan comes
  // before the rows that the key cursor read.
  std::unique_ptr<index::KeyCursor> keyCursor_;
  // The first selected stripe, which the seek loaded with the key stream that
  // resolved it, until the iterator reads it. After the first read of a split
  // last stripe (see 'lastRowOnly_'), the streams of that stripe, unless the
  // materializer holds it.
  std::optional<ProjectedStripe> loadedStripe_;
  // First selected stripe not yet returned to the iterator.
  size_t stripeOffset_{0};
  // Whether this cursor serves point lookups rather than range scans.
  bool forGet_{false};
  // Whether opt-in progressive first-stripe slicing is enabled for unbounded
  // non-get seeks.
  bool progressiveDecode_{false};
  // Whether the first stripe of an index seek is decoded progressively in small
  // slices (1 -> 1 -> 14 -> 48 -> remainder) so short prefix/LIMIT seeks avoid
  // decoding the entire stripe while full scans still decode vectorized.
  bool progressiveSeek_{false};
  // Number of rows already materialized from stripeSelections_[0] during a
  // progressive seek.
  uint32_t progressiveRowOffset_{0};
  // Rows made available to the iterator from loaded stripe selections.
  uint64_t numOutputRows_{0};
  // Stripes that seeks loaded with their key streams and then skipped, because
  // no selected row came from them, as when a key is missing.
  uint32_t numSkippedStripes_{0};
  // Owns the bounded queue and task that load later stripe streams.
  std::shared_ptr<ScanPrefetcher> scanPrefetcher_;
};

} // namespace detail
} // namespace facebook::nimble
