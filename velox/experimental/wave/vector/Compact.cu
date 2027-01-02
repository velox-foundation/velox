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

#include "velox/experimental/wave/vector/Compact.h"

#include <fmt/format.h>
#include <cub/device/device_scan.cuh>

#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/common/Exception.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/common/StringView.h"

namespace facebook::velox::wave {

namespace {

constexpr int32_t kThreads = 256;

int32_t gridSize(int32_t numRows) {
  return std::min<int32_t>((numRows + kThreads - 1) / kThreads, 1'024);
}

struct alignas(16) Bytes16 {
  uint64_t low;
  uint64_t high;
};

__device__ inline bool isNullRow(const DeviceRow& row) {
  return row.operand == nullptr ||
      (row.operand->nulls != nullptr && row.operand->nulls[row.row] == kNull);
}

#define FOR_ROWS(row)                                                   \
  for (auto row = blockIdx.x * blockDim.x + threadIdx.x; row < numRows; \
       row += gridDim.x * blockDim.x)

template <typename T>
__global__ void
valuesKernel(T* result, const DeviceRow* rows, int32_t numRows) {
  FOR_ROWS(i) {
    const auto& row = rows[i];
    result[i] = row.operand == nullptr
        ? T{}
        : reinterpret_cast<const T*>(row.operand->base)[row.row];
  }
}

__global__ void
sizesKernel(int32_t* sizes, const DeviceRow* rows, int32_t numRows) {
  FOR_ROWS(i) {
    const auto& row = rows[i];
    sizes[i] = isNullRow(row) ? 0 : row.operand->sizes[row.row];
  }
}

__global__ void elementsKernel(
    DeviceRow* elements,
    int32_t numChildren,
    int32_t numElements,
    const DeviceRow* rows,
    const int32_t* offsets,
    const int32_t* sizes,
    int32_t numRows) {
  FOR_ROWS(i) {
    const auto size = sizes[i];
    if (size == 0) {
      continue;
    }
    const auto& row = rows[i];
    const auto* op = row.operand;
    const Operand* children = op->children;
    if (op->childOverride != nullptr && op->childOverride[row.row] != nullptr) {
      children = op->childOverride[row.row];
    }
    const auto first = reinterpret_cast<const int32_t*>(op->base)[row.row];
    const auto to = offsets[i];
    for (auto j = 0; j < size; ++j) {
      for (auto child = 0; child < numChildren; ++child) {
        elements[child * numElements + to + j] = {children + child, first + j};
      }
    }
  }
}

__global__ void fieldsKernel(
    DeviceRow* fields,
    int32_t numFields,
    const DeviceRow* rows,
    int32_t numRows) {
  FOR_ROWS(i) {
    const auto& row = rows[i];
    const bool isNull = isNullRow(row);
    for (auto field = 0; field < numFields; ++field) {
      fields[field * numRows + i] = isNull
          ? DeviceRow{nullptr, 0}
          : DeviceRow{row.operand->children + field, row.row};
    }
  }
}

__global__ void selectRowsKernel(
    DeviceRow* rows,
    const Operand* operand,
    bool isConstant,
    const int32_t* indices,
    int32_t numRows) {
  FOR_ROWS(i) {
    // The last row is row 0 of the operand.
    const int32_t row = i == numRows - 1 ? 0
        : indices != nullptr             ? indices[i]
                                         : static_cast<int32_t>(i);
    rows[i] = {operand, isConstant ? 0 : row};
  }
}

__global__ void
stringSizesKernel(int64_t* sizes, const DeviceRow* rows, int32_t numRows) {
  FOR_ROWS(i) {
    const auto& row = rows[i];
    int64_t size = 0;
    if (!isNullRow(row)) {
      const auto& view =
          reinterpret_cast<const StringView*>(row.operand->base)[row.row];
      size = view.isInline() ? 0 : (static_cast<int64_t>(view.size()) + 7) & ~7;
    }
    sizes[i] = size;
  }
}

__global__ void stringBytesKernel(
    char* target,
    const int64_t* offsets,
    const int64_t* sizes,
    const StringView* views,
    const DeviceRow* rows,
    int32_t numRows) {
  FOR_ROWS(i) {
    if (sizes[i] == 0) {
      continue;
    }
    auto view = views[i];
    char* copy = target + offsets[i];
    memcpy(copy, view.data(), view.size());
    view.setData(copy);
    const auto& row = rows[i];
    reinterpret_cast<StringView*>(row.operand->base)[row.row] = view;
  }
}

template <typename T>
void exclusiveSum(
    T* offsets,
    const T* sizes,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  size_t bytes = 0;
  CUDA_CHECK(
      cub::DeviceScan::ExclusiveSum(
          nullptr, bytes, sizes, offsets, numRows, stream.stream()->stream));
  auto buffer = arena.allocateBytes(std::max<size_t>(bytes, 8));
  CUDA_CHECK(
      cub::DeviceScan::ExclusiveSum(
          buffer->as<void>(),
          bytes,
          sizes,
          offsets,
          numRows,
          stream.stream()->stream));
  temporary.push_back(std::move(buffer));
}

#undef FOR_ROWS

template <typename T>
void launchValues(
    void* result,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream) {
  valuesKernel<T><<<gridSize(numRows), kThreads, 0, stream.stream()->stream>>>(
      static_cast<T*>(result), rows, numRows);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace

void compactValues(
    void* result,
    const DeviceRow* rows,
    int32_t numRows,
    int32_t width,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  switch (width) {
    case 1:
      launchValues<uint8_t>(result, rows, numRows, stream);
      return;
    case 2:
      launchValues<uint16_t>(result, rows, numRows, stream);
      return;
    case 4:
      launchValues<uint32_t>(result, rows, numRows, stream);
      return;
    case 8:
      launchValues<uint64_t>(result, rows, numRows, stream);
      return;
    case 16:
      launchValues<Bytes16>(result, rows, numRows, stream);
      return;
    default:
      waveError(fmt::format("Bad value width for compactValues: {}", width));
  }
}

void compactSizes(
    int32_t* sizes,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  sizesKernel<<<gridSize(numRows), kThreads, 0, stream.stream()->stream>>>(
      sizes, rows, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void compactOffsets(
    int32_t* offsets,
    const int32_t* sizes,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream) {
  exclusiveSum(offsets, sizes, numRows, arena, temporary, stream);
}

void compactOffsets(
    int64_t* offsets,
    const int64_t* sizes,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream) {
  exclusiveSum(offsets, sizes, numRows, arena, temporary, stream);
}

void compactElements(
    DeviceRow* elements,
    int32_t numChildren,
    int32_t numElements,
    const DeviceRow* rows,
    const int32_t* offsets,
    const int32_t* sizes,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0 || numElements == 0) {
    return;
  }
  elementsKernel<<<gridSize(numRows), kThreads, 0, stream.stream()->stream>>>(
      elements, numChildren, numElements, rows, offsets, sizes, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void compactFields(
    DeviceRow* fields,
    int32_t numFields,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0 || numFields == 0) {
    return;
  }
  fieldsKernel<<<gridSize(numRows), kThreads, 0, stream.stream()->stream>>>(
      fields, numFields, rows, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void selectTopRows(
    DeviceRow* rows,
    const Operand* operand,
    bool isConstant,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream) {
  selectRowsKernel<<<
      gridSize(numRows + 1),
      kThreads,
      0,
      stream.stream()->stream>>>(
      rows, operand, isConstant, indices, numRows + 1);
  CUDA_CHECK(cudaGetLastError());
}

void stringCopySizes(
    int64_t* sizes,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  stringSizesKernel<<<
      gridSize(numRows),
      kThreads,
      0,
      stream.stream()->stream>>>(sizes, rows, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void copyStringBytes(
    char* target,
    const int64_t* offsets,
    const int64_t* sizes,
    const void* views,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  stringBytesKernel<<<
      gridSize(numRows),
      kThreads,
      0,
      stream.stream()->stream>>>(
      target,
      offsets,
      sizes,
      static_cast<const StringView*>(views),
      rows,
      numRows);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace facebook::velox::wave
