/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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
#include <string_view>
#include <vector>

#include "velox/experimental/fb_dpp/SequenceBlob.h"
#include "velox/experimental/fb_dpp/SequenceMergeKernels.h"
#include "velox/experimental/wave/vector/WaveVector.h"

namespace facebook::velox::fb_dpp {

/// What to merge: the traits of several sequences. The logged events are the
/// fields of a ROW of arrays, the result has the same fields.
struct SequenceMergeConfig {
  /// The storage events a row keeps relative to its query time, as the DataFM
  /// index source cuts them per row: the timestamps in [queryTime - lookback,
  /// queryTime - mutable window], both ends included. The fields are those of
  /// UserSequenceConfig. Timestamps and query times are in seconds.
  struct HistoryWindow {
    int32_t lookbackDays{0};
    int32_t mutableDays{2};
    /// Replaces 'mutableDays' when set. A row with a query time <= 0, or
    /// whose window ends at or before 0, then keeps no storage events.
    std::optional<int32_t> mutableWindowMinutes;
  };

  /// One sequence, e.g. one Sequence Storage use case.
  struct Sequence {
    /// Field of the windows ROW with this sequence's windows.
    int32_t windowsField{0};
    /// Subfields of the server's projection, in its order, e.g.
    /// long_traits["7"].
    std::vector<std::string> projected;
    /// The timestamp trait. Its values ascend within a window.
    std::string timestamp;
    /// Field of the logged ROW with the logged timestamps, which ascend.
    int32_t loggedTimestamp{0};
    /// Maximum number of events of a merged row.
    int32_t cap{0};
    /// The merged traits: the logged and result field and the trait.
    std::vector<std::pair<int32_t, std::string>> traits;
    /// Cuts the storage events of each row to its window. Without it, all
    /// storage events are kept.
    std::optional<HistoryWindow> window;
  };

  /// Type of a Sequence Storage value: a ROW of flat map columns of arrays.
  RowTypePtr valueType;
  std::vector<Sequence> sequences;
  /// Keeps merged event values in device-only memory for a GPU consumer.
  /// Otherwise values are in unified memory. Array metadata is always unified.
  bool deviceResult{false};

  /// Returns true if a sequence has a HistoryWindow, which needs the query
  /// time of each row.
  bool needsQueryTime() const;

  /// Parses a JSON object with the keys "columns" (flat map column name to
  /// element type, INTEGER or BIGINT; default int_traits INTEGER and
  /// long_traits BIGINT) and "sequences", a list of objects with the keys
  /// "windows" (a field of 'windowsType'), "projected", "timestamp",
  /// "logged_timestamp" (a field of 'loggedType'), "cap", "traits" (an
  /// object from a field of 'loggedType' to a trait) and optionally
  /// "lookback_days", which adds a HistoryWindow, with "mutable_days" and
  /// "mutable_window_minutes". A field of 'loggedType' that is in no sequence
  /// is passed through. The optional top level key "device_result" sets
  /// 'deviceResult'.
  static SequenceMergeConfig parse(
      std::string_view json,
      const RowType& windowsType,
      const RowType& loggedType);
};

/// Merges the histories of sequences from Sequence Storage with the recent
/// events logged in the training rows, on the GPU, for all traits of all
/// sequences at once. The history of a row is a list of windows, Nimble
/// serializer batches with the events of a time range in ascending time,
/// given newest first. The logged events are device arrays in ascending time.
/// The storage events of a row are those of its windows in ascending time,
/// cut to the row's HistoryWindow if the sequence has one. The result of a
/// row is, in ascending time,
///   [newest storage events][logged events after the newest storage event]
/// with the logged events first in priority and 'cap' events at most:
///   boundary    = the newest storage timestamp, 0 without storage events
///   loggedKept  = min(logged events with timestamp > boundary, cap)
///   storageKept = min(storage events, cap - loggedKept)
/// This is the selection of the DataFM index source followed by
/// datafm_sequence_merge_encoded. A null logged row has empty results and a
/// null logged array has no events. All windows go to the device in one copy.
/// One launch decodes the storage timestamps that the cut reads and one kernel
/// cuts the storage and logged events of every row and sequence. After one
/// sync for the sizes, one launch decodes the kept storage events of every
/// trait and one kernel adds the logged ones.
class SequenceMerger {
 public:
  /// 'loggedType' is the ROW of logged arrays and of the result.
  SequenceMerger(SequenceMergeConfig config, RowTypePtr loggedType);

  struct Input {
    int32_t numRows{0};
    /// The windows of each sequence and row, newest first. The views stay
    /// valid during merge().
    std::vector<std::vector<std::vector<std::string_view>>> windows;
    /// Each field of the logged ROW.
    std::vector<DeviceArray> logged;
    /// Null flags of the logged rows, nullptr if none is null.
    const uint8_t* loggedNulls{nullptr};
    /// The query time of each row, needed if a sequence has a HistoryWindow.
    /// A row with a null query time keeps no storage events.
    DeviceColumn queryTimes;
  };

  /// Returns the merged arrays, one per field of the logged ROW, nullptr for
  /// a field that is passed through. Allocates elements in 'resultArena' and
  /// offsets and sizes in 'metadataArena', which must be accessible to both
  /// the host and device. Returns after device work on 'stream' is done.
  std::vector<std::unique_ptr<wave::WaveVector>> merge(
      const Input& input,
      wave::GpuArena& resultArena,
      wave::GpuArena& metadataArena,
      wave::Stream& stream,
      memory::MemoryPool& pool) const;

 private:
  // A sequence with its streams.
  struct SequencePlan {
    SequenceBlobSchema schema;
    SequenceBlobSchema::TraitStreams timestamps;
    // The streams of each merged trait, parallel to Sequence::traits.
    std::vector<SequenceBlobSchema::TraitStreams> traits;
  };

  const SequenceMergeConfig config_;
  const RowTypePtr loggedType_;
  std::vector<SequencePlan> plans_;
};

} // namespace facebook::velox::fb_dpp
