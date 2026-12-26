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

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/exec/ToVeloxKernel.h"

namespace facebook::velox::wave {
namespace {

constexpr uint32_t kFullMask = 0xffffffff;

// Layout of a Velox and Wave StringView.
struct StringHead {
  uint32_t size;
  char prefix[4];
  const char* data;
};

constexpr uint32_t kInlineStringSize = 12;

__device__ int32_t laneId() {
  return threadIdx.x & 31;
}

__device__ int64_t warpSum(int64_t value) {
  for (int32_t offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullMask, value, offset);
  }
  return __shfl_sync(kFullMask, value, 0);
}

// Returns the sum of 'value' over the lower lanes and sets 'total' to the sum
// over all lanes.
__device__ int64_t warpExclusiveSum(int64_t value, int64_t& total) {
  int64_t sum = value;
  for (int32_t offset = 1; offset < 32; offset *= 2) {
    const int64_t lower = __shfl_up_sync(kFullMask, sum, offset);
    if (laneId() >= offset) {
      sum += lower;
    }
  }
  total = __shfl_sync(kFullMask, sum, 31);
  return sum - value;
}

__device__ bool isNullAt(const Operand* operand, int32_t row) {
  return operand->nulls != nullptr && operand->nulls[row] == kNull;
}

__device__ const Operand* elementsOf(const Operand* operand, int32_t row) {
  if (operand->childOverride != nullptr &&
      operand->childOverride[row] != nullptr) {
    return operand->childOverride[row];
  }
  return operand->children;
}

__device__ uint32_t nonInlineBytes(const Operand* operand, int32_t row) {
  const uint32_t size = static_cast<const StringHead*>(operand->base)[row].size;
  return size > kInlineStringSize ? size : 0;
}

__device__ const TransferColumn& columnOfBlock(const TransferParams& params) {
  int32_t low = 0;
  int32_t high = params.numColumns - 1;
  while (low < high) {
    const int32_t middle = (low + high + 1) / 2;
    if (params.columns[middle].firstGridBlock <=
        static_cast<int32_t>(blockIdx.x)) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return params.columns[low];
}

// Row of the column's vector for row 'rowInBlock' of 'block'.
__device__ int32_t
sourceRow(const TransferColumn& column, int32_t block, int32_t rowInBlock) {
  int32_t row = block * kBlockSize + rowInBlock;
  if (column.indices != nullptr && column.indices[block] != nullptr) {
    row = column.indices[block][rowInBlock];
  }
  return row & column.operand->indexMask;
}

__device__ int64_t* warpCountAt(
    const TransferColumn& column,
    int32_t counter,
    int32_t block,
    int32_t warp) {
  return column.warpCounts +
      (static_cast<int64_t>(counter) * column.numBlocks + block) *
      kTransferWarps +
      warp;
}

// Per warp counters of the sizing kernel. Lane 0 updates them with values
// that are the same in all lanes.
struct Counting {
  const TransferNode* nodes;
  int64_t* counts;

  __device__ void add(int32_t counter, int64_t value) const {
    if (laneId() == 0) {
      counts[counter] += value;
    }
  }
};

// Counts for one item per lane. A lane with 'present' false has no item.
// The items of the lanes are of the same node, so that all lanes make the
// same calls.
__device__ void countFlat(
    const Counting& state,
    int32_t nodeIndex,
    const Operand* operand,
    int32_t row,
    bool present,
    bool parentNull) {
  const auto& node = state.nodes[nodeIndex];
  const bool isNull = present && (parentNull || isNullAt(operand, row));
  const bool hasValue = present && !isNull;
  state.add(node.nullCounter, __popc(__ballot_sync(kFullMask, isNull)));
  if (node.bytesCounter >= 0) {
    state.add(
        node.bytesCounter,
        warpSum(hasValue ? nonInlineBytes(operand, row) : 0));
  }
  for (int32_t i = 0; i < node.numChildren; ++i) {
    countFlat(
        state,
        node.firstChild + i,
        hasValue ? &operand->children[i] : nullptr,
        row,
        present,
        !hasValue);
  }
}

__device__ void countElements(
    const Counting& state,
    int32_t nodeIndex,
    const Operand* elements,
    int32_t offset,
    int32_t size);

// Counts for one item that is the same in all lanes.
__device__ void countItem(
    const Counting& state,
    int32_t nodeIndex,
    const Operand* operand,
    int32_t row,
    bool parentNull) {
  const auto& node = state.nodes[nodeIndex];
  if (node.flat) {
    countFlat(state, nodeIndex, operand, row, laneId() == 0, parentNull);
    return;
  }
  const bool isNull = parentNull || isNullAt(operand, row);
  if (isNull) {
    state.add(node.nullCounter, 1);
  }
  if (node.kind == static_cast<int32_t>(WaveTypeKind::ROW)) {
    for (int32_t i = 0; i < node.numChildren; ++i) {
      countItem(
          state,
          node.firstChild + i,
          isNull ? nullptr : &operand->children[i],
          row,
          isNull);
    }
    return;
  }
  if (isNull) {
    return;
  }
  const Operand* elements = elementsOf(operand, row);
  const int32_t offset = static_cast<const int32_t*>(operand->base)[row];
  const int32_t size = operand->sizes[row];
  state.add(node.elementCounter, size);
  for (int32_t i = 0; i < node.numChildren; ++i) {
    countElements(state, node.firstChild + i, elements + i, offset, size);
  }
}

__device__ void countElements(
    const Counting& state,
    int32_t nodeIndex,
    const Operand* elements,
    int32_t offset,
    int32_t size) {
  if (state.nodes[nodeIndex].flat) {
    for (int32_t first = 0; first < size; first += 32) {
      const int32_t element = first + laneId();
      countFlat(
          state, nodeIndex, elements, offset + element, element < size, false);
    }
    return;
  }
  for (int32_t element = 0; element < size; ++element) {
    countItem(state, nodeIndex, elements, offset + element, false);
  }
}

// Writes the output of the sizing kernel and the gather kernel. 'cursors' are
// the next positions of each counter of the warp.
struct Gathering {
  const TransferNode* nodes;
  int64_t* cursors;
  char* staging;
  char* host;

  // Returns the position of 'counter' and advances it by 'amount', which is
  // the same in all lanes.
  __device__ int64_t take(int32_t counter, int64_t amount) const {
    const int64_t start = cursors[counter];
    __syncwarp();
    if (laneId() == 0) {
      cursors[counter] = start + amount;
    }
    __syncwarp();
    return start;
  }

  __device__ void setBit(int64_t region, int64_t index) const {
    atomicOr(
        reinterpret_cast<uint32_t*>(staging + region) + (index >> 5),
        1u << (index & 31));
  }
};

__device__ void copyValue(
    const TransferNode& node,
    const Operand* operand,
    int32_t row,
    char* staging,
    int64_t position) {
  char* destination = staging + node.values + position * node.width;
  switch (node.width) {
    case 1:
      *destination = static_cast<const char*>(operand->base)[row];
      break;
    case 2:
      *reinterpret_cast<int16_t*>(destination) =
          static_cast<const int16_t*>(operand->base)[row];
      break;
    case 4:
      *reinterpret_cast<int32_t*>(destination) =
          static_cast<const int32_t*>(operand->base)[row];
      break;
    case 8:
      *reinterpret_cast<int64_t*>(destination) =
          static_cast<const int64_t*>(operand->base)[row];
      break;
    default: {
      const auto* source = static_cast<const int64_t*>(operand->base) +
          static_cast<int64_t>(row) * (node.width / 8);
      for (int32_t i = 0; i < node.width / 8; ++i) {
        reinterpret_cast<int64_t*>(destination)[i] = source[i];
      }
    }
  }
}

// Writes a StringView per lane with a value. Non-inline strings are copied
// to the bytes region and point to its host address.
__device__ void gatherString(
    const Gathering& state,
    const TransferNode& node,
    const Operand* operand,
    int32_t row,
    bool hasValue,
    int64_t position) {
  StringHead head{};
  uint32_t bytes = 0;
  if (hasValue) {
    head = static_cast<const StringHead*>(operand->base)[row];
    bytes = head.size > kInlineStringSize ? head.size : 0;
  }
  int64_t total;
  const int64_t offset = warpExclusiveSum(bytes, total);
  const int64_t start = state.take(node.bytesCounter, total);
  if (!hasValue) {
    return;
  }
  if (bytes > 0) {
    const int64_t at = node.bytes + start + offset;
    for (uint32_t i = 0; i < bytes; ++i) {
      state.staging[at + i] = head.data[i];
    }
    head.data = state.host + at;
  }
  *reinterpret_cast<StringHead*>(
      state.staging + node.values + position * sizeof(StringHead)) = head;
}

// Writes one item per lane at 'position', see countFlat().
__device__ void gatherFlat(
    const Gathering& state,
    int32_t nodeIndex,
    const Operand* operand,
    int32_t row,
    bool present,
    bool parentNull,
    int64_t position) {
  const auto& node = state.nodes[nodeIndex];
  const bool isNull = present && (parentNull || isNullAt(operand, row));
  const bool hasValue = present && !isNull;
  if (hasValue && node.nulls >= 0) {
    state.setBit(node.nulls, position);
  }
  if (node.bytesCounter >= 0) {
    gatherString(state, node, operand, row, hasValue, position);
  } else if (node.kind == static_cast<int32_t>(WaveTypeKind::BOOLEAN)) {
    if (hasValue && static_cast<const uint8_t*>(operand->base)[row] != 0) {
      state.setBit(node.values, position);
    }
  } else if (hasValue && node.width > 0) {
    copyValue(node, operand, row, state.staging, position);
  }
  for (int32_t i = 0; i < node.numChildren; ++i) {
    gatherFlat(
        state,
        node.firstChild + i,
        hasValue ? &operand->children[i] : nullptr,
        row,
        present,
        !hasValue,
        position);
  }
}

__device__ void gatherElements(
    const Gathering& state,
    int32_t nodeIndex,
    const Operand* elements,
    int32_t offset,
    int32_t size,
    int64_t start);

// Writes one item that is the same in all lanes, see countItem().
__device__ void gatherItem(
    const Gathering& state,
    int32_t nodeIndex,
    const Operand* operand,
    int32_t row,
    bool parentNull,
    int64_t position) {
  const auto& node = state.nodes[nodeIndex];
  if (node.flat) {
    gatherFlat(
        state, nodeIndex, operand, row, laneId() == 0, parentNull, position);
    return;
  }
  const bool isNull = parentNull || isNullAt(operand, row);
  if (!isNull && node.nulls >= 0 && laneId() == 0) {
    state.setBit(node.nulls, position);
  }
  if (node.kind == static_cast<int32_t>(WaveTypeKind::ROW)) {
    for (int32_t i = 0; i < node.numChildren; ++i) {
      gatherItem(
          state,
          node.firstChild + i,
          isNull ? nullptr : &operand->children[i],
          row,
          isNull,
          position);
    }
    return;
  }
  const int32_t size = isNull ? 0 : operand->sizes[row];
  const int64_t start = state.take(node.elementCounter, size);
  if (laneId() == 0) {
    reinterpret_cast<int32_t*>(state.staging + node.values)[position] =
        static_cast<int32_t>(start);
    reinterpret_cast<int32_t*>(state.staging + node.sizes)[position] = size;
  }
  if (isNull) {
    return;
  }
  const Operand* elements = elementsOf(operand, row);
  const int32_t offset = static_cast<const int32_t*>(operand->base)[row];
  for (int32_t i = 0; i < node.numChildren; ++i) {
    gatherElements(
        state, node.firstChild + i, elements + i, offset, size, start);
  }
}

__device__ void gatherElements(
    const Gathering& state,
    int32_t nodeIndex,
    const Operand* elements,
    int32_t offset,
    int32_t size,
    int64_t start) {
  if (state.nodes[nodeIndex].flat) {
    for (int32_t first = 0; first < size; first += 32) {
      const int32_t element = first + laneId();
      gatherFlat(
          state,
          nodeIndex,
          elements,
          offset + element,
          element < size,
          false,
          start + element);
    }
    return;
  }
  for (int32_t element = 0; element < size; ++element) {
    gatherItem(
        state, nodeIndex, elements, offset + element, false, start + element);
  }
}

// The rows of a warp. Lanes past the rows of the block have no row.
struct WarpRows {
  int32_t block;
  int32_t warp;
  bool present;
  int32_t row;
};

__device__ WarpRows warpRows(const TransferColumn& column) {
  WarpRows rows;
  rows.block = blockIdx.x - column.firstGridBlock;
  rows.warp = threadIdx.x / 32;
  const auto rowInBlock = threadIdx.x;
  rows.present = rowInBlock < column.blockRows[rows.block];
  rows.row = rows.present ? sourceRow(column, rows.block, rowInBlock) : 0;
  return rows;
}

__global__ void transferSizingKernel(const TransferParams* params) {
  __shared__ int64_t counters[kTransferWarps][kMaxTransferCounters];
  const auto& column = columnOfBlock(*params);
  const auto rows = warpRows(column);
  int64_t* counts = counters[rows.warp];
  for (int32_t i = laneId(); i < column.numCounters; i += 32) {
    counts[i] = 0;
  }
  __syncwarp();
  const Counting state{params->nodes + column.firstNode, counts};
  if (state.nodes[0].flat) {
    countFlat(state, 0, column.operand, rows.row, rows.present, false);
  } else {
    for (int32_t lane = 0; lane < 32; ++lane) {
      if (!__shfl_sync(kFullMask, rows.present, lane)) {
        break;
      }
      countItem(
          state,
          0,
          column.operand,
          __shfl_sync(kFullMask, rows.row, lane),
          false);
    }
  }
  __syncwarp();
  for (int32_t i = laneId(); i < column.numCounters; i += 32) {
    *warpCountAt(column, i, rows.block, rows.warp) = counts[i];
  }
  __syncthreads();
  if (threadIdx.x < column.numCounters) {
    int64_t sum = 0;
    for (int32_t warp = 0; warp < kTransferWarps; ++warp) {
      sum += counters[warp][threadIdx.x];
    }
    column.blockCounts
        [static_cast<int64_t>(threadIdx.x) * column.numBlocks + rows.block] =
        sum;
  }
}

__global__ void transferGatherKernel(const TransferParams* params) {
  __shared__ int64_t counters[kTransferWarps][kMaxTransferCounters];
  const auto& column = columnOfBlock(*params);
  const auto rows = warpRows(column);
  int64_t* cursors = counters[rows.warp];
  for (int32_t i = laneId(); i < column.numCounters; i += 32) {
    int64_t start =
        column.blockStart
            [static_cast<int64_t>(i) * column.numBlocks + rows.block];
    for (int32_t warp = 0; warp < rows.warp; ++warp) {
      start += *warpCountAt(column, i, rows.block, warp);
    }
    cursors[i] = start;
  }
  __syncwarp();
  const Gathering state{
      params->nodes + column.firstNode, cursors, params->staging, params->host};
  const int64_t firstPosition =
      column.blockFirstRow[rows.block] + rows.warp * 32;
  if (state.nodes[0].flat) {
    gatherFlat(
        state,
        0,
        column.operand,
        rows.row,
        rows.present,
        false,
        firstPosition + laneId());
    return;
  }
  for (int32_t lane = 0; lane < 32; ++lane) {
    if (!__shfl_sync(kFullMask, rows.present, lane)) {
      break;
    }
    gatherItem(
        state,
        0,
        column.operand,
        __shfl_sync(kFullMask, rows.row, lane),
        false,
        firstPosition + lane);
  }
}

} // namespace

void launchTransferSizing(
    const TransferParams* params,
    int32_t numGridBlocks,
    Stream& stream) {
  transferSizingKernel<<<
      numGridBlocks,
      kBlockSize,
      0,
      stream.stream()->stream>>>(params);
  CUDA_CHECK(cudaGetLastError());
}

void launchTransferGather(
    const TransferParams* params,
    int32_t numGridBlocks,
    Stream& stream) {
  transferGatherKernel<<<
      numGridBlocks,
      kBlockSize,
      0,
      stream.stream()->stream>>>(params);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace facebook::velox::wave
