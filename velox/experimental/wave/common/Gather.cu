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

#include "velox/experimental/wave/common/Gather.h"

#include <fmt/format.h>

#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/common/Exception.h"

namespace facebook::velox::wave {

namespace {

struct alignas(16) Bytes16 {
  uint64_t low;
  uint64_t high;
};

template <typename T>
__global__ void gatherKernel(
    T* result,
    const T* base,
    const int32_t* indices,
    int32_t numRows) {
  for (auto row = blockIdx.x * blockDim.x + threadIdx.x; row < numRows;
       row += gridDim.x * blockDim.x) {
    const auto index = indices[row];
    if (index >= 0) {
      result[row] = base[index];
    } else if (index == kGatherZero) {
      result[row] = T{};
    }
  }
}

__global__ void fillFlagsKernel(
    uint8_t* flags,
    uint8_t value,
    const int32_t* indices,
    int32_t numRows) {
  for (auto row = blockIdx.x * blockDim.x + threadIdx.x; row < numRows;
       row += gridDim.x * blockDim.x) {
    const auto index = indices[row];
    if (index >= 0) {
      flags[row] = value;
    } else if (index == kGatherZero) {
      flags[row] = 0;
    }
  }
}

__global__ void gatherPointersKernel(
    void** result,
    void* const* sources,
    void* fallback,
    const int32_t* indices,
    int32_t numRows) {
  for (auto row = blockIdx.x * blockDim.x + threadIdx.x; row < numRows;
       row += gridDim.x * blockDim.x) {
    const auto index = indices[row];
    if (index >= 0) {
      void* source = sources != nullptr ? sources[index] : nullptr;
      result[row] = source != nullptr ? source : fallback;
    } else if (index == kGatherZero) {
      result[row] = nullptr;
    }
  }
}

int32_t numGatherBlocks(int32_t numRows) {
  return std::min<int32_t>((numRows + 255) / 256, 1'024);
}

template <typename T>
void launchGather(
    void* result,
    const void* base,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream) {
  gatherKernel<T>
      <<<numGatherBlocks(numRows), 256, 0, stream.stream()->stream>>>(
          static_cast<T*>(result),
          static_cast<const T*>(base),
          indices,
          numRows);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace

void fillGatheredFlags(
    uint8_t* flags,
    uint8_t value,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  fillFlagsKernel<<<
      numGatherBlocks(numRows),
      256,
      0,
      stream.stream()->stream>>>(flags, value, indices, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void gatherPointers(
    void** result,
    void* const* sources,
    void* fallback,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  gatherPointersKernel<<<
      numGatherBlocks(numRows),
      256,
      0,
      stream.stream()->stream>>>(result, sources, fallback, indices, numRows);
  CUDA_CHECK(cudaGetLastError());
}

void gatherRows(
    void* result,
    const void* base,
    const int32_t* indices,
    int32_t numRows,
    int32_t width,
    Stream& stream) {
  if (numRows == 0) {
    return;
  }
  switch (width) {
    case 1:
      launchGather<uint8_t>(result, base, indices, numRows, stream);
      return;
    case 2:
      launchGather<uint16_t>(result, base, indices, numRows, stream);
      return;
    case 4:
      launchGather<uint32_t>(result, base, indices, numRows, stream);
      return;
    case 8:
      launchGather<uint64_t>(result, base, indices, numRows, stream);
      return;
    case 16:
      launchGather<Bytes16>(result, base, indices, numRows, stream);
      return;
    default:
      waveError(fmt::format("gatherRows does not support width {}", width));
  }
}

} // namespace facebook::velox::wave
