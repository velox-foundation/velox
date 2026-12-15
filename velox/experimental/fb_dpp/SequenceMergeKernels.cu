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

#include "velox/experimental/fb_dpp/SequenceMergeKernels.h"

#include <cstdint>

#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/vector/Operand.h"

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;

namespace {

constexpr int32_t kThreads = 256;
constexpr int64_t kMinTime = INT64_MIN;

__device__ int32_t arrayRow(const DeviceArray& array, int32_t row) {
  return array.rows ? array.rows[row] : row;
}

__device__ bool isNull(const uint8_t* nulls, int32_t index) {
  return nulls != nullptr && nulls[index] == kNull;
}

// The number of elements of the array at 'arrayIdx', 0 if it is null.
__device__ int32_t arraySize(const DeviceArray& array, int32_t arrayIdx) {
  return isNull(array.nulls, arrayIdx) ? 0 : array.sizes[arrayIdx];
}

__device__ int64_t
elementAt(const char* elements, int32_t elementBytes, int64_t index) {
  return elementBytes == 4 ? reinterpret_cast<const int32_t*>(elements)[index]
                           : reinterpret_cast<const int64_t*>(elements)[index];
}

__device__ void
setElement(char* elements, int32_t elementBytes, int64_t index, int64_t value) {
  if (elementBytes == 4) {
    reinterpret_cast<int32_t*>(elements)[index] = static_cast<int32_t>(value);
  } else {
    reinterpret_cast<int64_t*>(elements)[index] = value;
  }
}

// Returns the first index in [low, high) of the ascending 'values' whose
// value is >= 'value' if 'orEqual', else > 'value'.
__device__ int32_t searchTimes(
    const char* values,
    int32_t elementBytes,
    int64_t base,
    int32_t low,
    int32_t high,
    int64_t value,
    bool orEqual) {
  while (low < high) {
    const int32_t middle = (low + high) / 2;
    const int64_t time = elementAt(values, elementBytes, base + middle);
    if (orEqual ? time < value : time <= value) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

// Sets [startTs, endTs] of the storage events that 'row' keeps, as the row
// window of the DataFM index source does. Returns false if the row keeps no
// storage events.
__device__ bool
rowWindow(const CutTask& task, int32_t row, int64_t& startTs, int64_t& endTs) {
  const auto& queryTimes = task.queryTimes;
  const int32_t index = queryTimes.rows ? queryTimes.rows[row] : row;
  if (isNull(queryTimes.nulls, index)) {
    return false;
  }
  const int64_t queryTime = queryTimes.values[index];
  if (task.minuteOverride) {
    if (queryTime <= 0) {
      return false;
    }
    endTs = queryTime < kMinTime + task.mutableSeconds
        ? kMinTime
        : queryTime - task.mutableSeconds;
    if (endTs <= 0) {
      return false;
    }
  } else {
    endTs = queryTime - task.mutableSeconds;
  }
  startTs = queryTime - task.lookbackSeconds;
  return startTs < endTs;
}

// One thread per row of the task blockIdx.y.
__global__ void sequenceCuts(const CutTask* tasks, int32_t numRows) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= numRows) {
    return;
  }
  const auto& task = tasks[blockIdx.y];
  if (isNull(task.loggedNulls, row)) {
    task.loggedKept[row] = 0;
    task.storageKept[row] = 0;
    task.storageEnd[row] = 0;
    return;
  }
  // The kept storage events are [storageBegin, storageEnd) of the row's
  // ascending storage events.
  const auto* storage = reinterpret_cast<const char*>(task.storageTimes);
  const int64_t storageBase = task.storageStarts[row];
  int32_t storageBegin = 0;
  int32_t storageEnd = task.storageSizes[row];
  if (task.hasWindow) {
    int64_t startTs;
    int64_t endTs;
    if (!rowWindow(task, row, startTs, endTs)) {
      storageEnd = 0;
    } else {
      storageBegin =
          searchTimes(storage, 8, storageBase, 0, storageEnd, startTs, true);
      storageEnd = searchTimes(
          storage, 8, storageBase, storageBegin, storageEnd, endTs, false);
    }
  }
  const int64_t boundary = storageEnd > storageBegin
      ? task.storageTimes[storageBase + storageEnd - 1]
      : 0;
  // The logged events after the boundary.
  const auto& timestamps = task.timestamps;
  const int32_t arrayIdx = arrayRow(timestamps, row);
  const int32_t size = arraySize(timestamps, arrayIdx);
  const int32_t firstAfter = searchTimes(
      timestamps.elements,
      timestamps.elementBytes,
      size > 0 ? timestamps.offsets[arrayIdx] : 0,
      0,
      size,
      boundary,
      false);
  const int32_t loggedKept = min(size - firstAfter, task.cap);
  task.loggedKept[row] = loggedKept;
  task.storageKept[row] = min(storageEnd - storageBegin, task.cap - loggedKept);
  task.storageEnd[row] = storageEnd;
}

// One TB per (row, output).
__global__ void mergeOutputs(const MergeOutput* outputs) {
  const auto row = blockIdx.x;
  const auto& output = outputs[blockIdx.y];
  const int32_t numKept = output.loggedKept[row];
  const int64_t start = output.offsets[row];
  const int32_t numStorage = output.sizes[row] - numKept;
  if (output.narrowStorage) {
    for (auto i = threadIdx.x; i < numStorage; i += blockDim.x) {
      setElement(
          output.elements,
          output.elementBytes,
          start + i,
          output.narrowStorage[start + i]);
    }
  }
  const int32_t arrayIdx = arrayRow(output.logged, row);
  const int32_t size = arraySize(output.logged, arrayIdx);
  const int64_t source =
      output.logged.offsets[arrayIdx] + static_cast<int64_t>(size) - numKept;
  for (auto i = threadIdx.x; i < numKept; i += blockDim.x) {
    const int64_t value = size >= numKept
        ? elementAt(
              output.logged.elements, output.logged.elementBytes, source + i)
        : 0;
    setElement(
        output.elements, output.elementBytes, start + numStorage + i, value);
  }
}

__global__ void zeroRanges(const ZeroRange* ranges) {
  const auto& range = ranges[blockIdx.x];
  const int64_t numBytes =
      static_cast<int64_t>(range.numElements) * range.elementBytes;
  for (int64_t i = threadIdx.x; i < numBytes; i += blockDim.x) {
    range.elements[i] = 0;
  }
}

} // namespace

void launchSequenceCuts(
    const CutTask* tasks,
    int32_t numTasks,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0 || numTasks == 0) {
    return;
  }
  const dim3 grid((numRows + kThreads - 1) / kThreads, numTasks);
  sequenceCuts<<<grid, kThreads, 0, stream.stream()->stream>>>(tasks, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void launchMergeOutputs(
    const MergeOutput* outputs,
    int32_t numOutputs,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0 || numOutputs == 0) {
    return;
  }
  const dim3 grid(numRows, numOutputs);
  mergeOutputs<<<grid, kThreads, 0, stream.stream()->stream>>>(outputs);
  CUDA_CHECK(cudaGetLastError());
}

void launchZeroRanges(
    const ZeroRange* ranges,
    int32_t numRanges,
    Stream& stream) {
  if (numRanges == 0) {
    return;
  }
  zeroRanges<<<numRanges, kThreads, 0, stream.stream()->stream>>>(ranges);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace facebook::velox::fb_dpp
