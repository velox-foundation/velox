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

#include <cstdint>

#include "velox/experimental/wave/common/Cuda.h"

namespace facebook::velox::fb_dpp {

/// An array argument in device memory: the elements of row r are elements
/// [offsets[i], offsets[i] + sizes[i]) with i = rows ? rows[r] : r.
struct DeviceArray {
  const int32_t* offsets{nullptr};
  const int32_t* sizes{nullptr};
  const char* elements{nullptr};
  /// Row of each top level row in 'offsets' and 'sizes', nullptr for the
  /// identity.
  const int32_t* rows{nullptr};
  /// 4 or 8.
  int32_t elementBytes{8};
  /// Null flags, wave::kNull or kNotNull, indexed like 'offsets'. nullptr if
  /// no array is null. A null array has no elements.
  const uint8_t* nulls{nullptr};
};

/// A BIGINT argument in device memory: the value of row r is values[i] with
/// i = rows ? rows[r] : r, null if nulls && nulls[i] == wave::kNull.
struct DeviceColumn {
  const int64_t* values{nullptr};
  const int32_t* rows{nullptr};
  const uint8_t* nulls{nullptr};
};

/// The cut of the storage and logged events of one sequence. The storage
/// timestamps of row r are storageTimes[storageStarts[r] + i] for i in
/// [0, storageSizes[r]), ascending. With 'hasWindow', the storage events are
/// cut to the row's window, see SequenceMergeConfig::HistoryWindow. Without
/// it, only the newest storage timestamp is read. Writes for each row the
/// logged events to keep, after the newest kept storage event and at most
/// 'cap', the storage events to keep, at most cap - loggedKept[r], and the end
/// of the kept storage events in the ascending storage events.
struct CutTask {
  DeviceArray timestamps;
  /// Null flags of the logged rows or nullptr. A null row keeps nothing.
  const uint8_t* loggedNulls{nullptr};
  const int64_t* storageTimes{nullptr};
  const int64_t* storageStarts{nullptr};
  const int32_t* storageSizes{nullptr};
  DeviceColumn queryTimes;
  int64_t lookbackSeconds{0};
  int64_t mutableSeconds{0};
  bool minuteOverride{false};
  bool hasWindow{false};
  int32_t cap{0};
  int32_t* loggedKept{nullptr};
  int32_t* storageKept{nullptr};
  int32_t* storageEnd{nullptr};
};

/// Runs 'numTasks' cuts of 'numRows' rows each. 'tasks' is in device memory.
void launchSequenceCuts(
    const CutTask* tasks,
    int32_t numTasks,
    int32_t numRows,
    wave::Stream& stream);

/// The result of one merged trait. A row of the result starts at
/// offsets[row] and has sizes[row] elements: the storage part, then
/// loggedKept[row] logged values.
struct MergeOutput {
  /// The logged values of the trait.
  DeviceArray logged;
  const int32_t* offsets;
  const int32_t* sizes;
  const int32_t* loggedKept;
  /// The elements of the result.
  char* elements;
  /// The storage part as 32 bit values at the same positions as in
  /// 'elements', to be widened to 64 bits. nullptr if the storage part is
  /// decoded into 'elements' directly.
  const int32_t* narrowStorage;
  /// 4 or 8.
  int32_t elementBytes;
};

/// Fills the logged part of each row of each output with the newest
/// loggedKept[row] logged values, or zeros if the logged array of the trait
/// has fewer values or is null, and widens 'narrowStorage'. 'outputs' is in
/// device memory.
void launchMergeOutputs(
    const MergeOutput* outputs,
    int32_t numOutputs,
    int32_t numRows,
    wave::Stream& stream);

/// A range of result elements to set to zero.
struct ZeroRange {
  char* elements;
  int32_t numElements;
  int32_t elementBytes;
};

/// Zeroes 'numRanges' ranges in device memory.
void launchZeroRanges(
    const ZeroRange* ranges,
    int32_t numRanges,
    wave::Stream& stream);

} // namespace facebook::velox::fb_dpp
