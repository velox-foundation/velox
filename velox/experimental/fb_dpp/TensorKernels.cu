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

#include "velox/experimental/fb_dpp/TensorKernels.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace facebook::velox::fb_dpp {
namespace {

constexpr int32_t kThreads = 256;
constexpr int64_t kMaxBlocks = 4096;

int32_t numBlocks(int64_t numItems) {
  return static_cast<int32_t>(
      std::clamp<int64_t>((numItems + kThreads - 1) / kThreads, 1, kMaxBlocks));
}

void checkLaunch() {
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) {
    throw std::runtime_error(
        std::string("Kernel launch failed: ") + cudaGetErrorString(error));
  }
}

#define FOR_EACH_ITEM(index, numItems)                                  \
  for (int64_t index =                                                  \
           blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; \
       index < (numItems);                                              \
       index += static_cast<int64_t>(gridDim.x) * blockDim.x)

__device__ inline bool isNullAt(const DeviceNulls& nulls, int64_t row) {
  return nulls.flags != nullptr && nulls.flags[row] == 0;
}

__device__ inline int64_t resolve(const DeviceNulls& nulls, int64_t row) {
  return row < 0 || isNullAt(nulls, row) ? -1 : row;
}

__device__ inline bool keeps(const DeviceSkipFilter& skip, int64_t row) {
  for (int32_t i = 0; i < skip.numNulls; ++i) {
    if (isNullAt(skip.nulls[i], row)) {
      return false;
    }
  }
  return true;
}

__global__ void resolveKernel(
    int64_t numPositions,
    const int64_t* rawPositions,
    DeviceNulls nulls,
    int64_t* positions) {
  FOR_EACH_ITEM(i, numPositions) {
    positions[i] =
        resolve(nulls, rawPositions != nullptr ? rawPositions[i] : i);
  }
}

__global__ void lengthsKernel(
    int64_t numPositions,
    const int64_t* positions,
    DeviceArrayBase base,
    DeviceSkipFilter skip,
    int64_t* lengths) {
  FOR_EACH_ITEM(i, numPositions) {
    const auto position = positions[i];
    if (position < 0) {
      lengths[i] = 0;
      continue;
    }
    const int64_t size = base.sizes[position];
    if (skip.numNulls == 0) {
      lengths[i] = size;
      continue;
    }
    const int64_t offset = base.offsets[position];
    int64_t count{0};
    for (int64_t j = 0; j < size; ++j) {
      count += keeps(skip, offset + j) ? 1 : 0;
    }
    lengths[i] = count;
  }
}

__global__ void expandKernel(
    int64_t numPositions,
    const int64_t* positions,
    DeviceArrayBase base,
    DeviceSkipFilter skip,
    const int64_t* starts,
    int64_t* elementPositions) {
  FOR_EACH_ITEM(i, numPositions) {
    const auto position = positions[i];
    if (position < 0) {
      continue;
    }
    const int64_t offset = base.offsets[position];
    const int64_t size = base.sizes[position];
    auto* out = elementPositions + starts[i];
    for (int64_t j = 0; j < size; ++j) {
      if (keeps(skip, offset + j)) {
        *out++ = offset + j;
      }
    }
  }
}

template <typename T>
__global__ void gatherKernel(
    int64_t numPositions,
    const int64_t* positions,
    const T* values,
    T* result,
    bool* mask) {
  FOR_EACH_ITEM(i, numPositions) {
    const auto position = positions[i];
    const bool valid = position >= 0;
    result[i] = valid ? values[position] : T{};
    if (mask != nullptr) {
      mask[i] = valid;
    }
  }
}

template <typename T>
void launchGather(
    int64_t numPositions,
    const int64_t* positions,
    const void* values,
    void* result,
    bool* mask,
    cudaStream_t stream) {
  gatherKernel<T><<<numBlocks(numPositions), kThreads, 0, stream>>>(
      numPositions,
      positions,
      static_cast<const T*>(values),
      static_cast<T*>(result),
      mask);
}

__global__ void batchedCopyKernel(const CopyPiece* pieces) {
  const CopyPiece piece = pieces[blockIdx.x];
  if (piece.addend != 0) {
    const auto* source = reinterpret_cast<const int64_t*>(piece.source);
    auto* destination = reinterpret_cast<int64_t*>(piece.destination);
    const auto numValues =
        piece.numBytes / static_cast<int64_t>(sizeof(int64_t));
    for (int64_t i = threadIdx.x; i < numValues; i += blockDim.x) {
      destination[i] = source[i] + piece.addend;
    }
    return;
  }
  const bool aligned =
      ((reinterpret_cast<uintptr_t>(piece.source) |
        reinterpret_cast<uintptr_t>(piece.destination) | piece.numBytes) &
       7) == 0;
  if (aligned) {
    const auto* source = reinterpret_cast<const int64_t*>(piece.source);
    auto* destination = reinterpret_cast<int64_t*>(piece.destination);
    for (int64_t i = threadIdx.x; i < piece.numBytes / 8; i += blockDim.x) {
      destination[i] = source[i];
    }
    return;
  }
  for (int64_t i = threadIdx.x; i < piece.numBytes; i += blockDim.x) {
    piece.destination[i] = piece.source[i];
  }
}

} // namespace

void resolvePositions(
    int64_t numPositions,
    const int64_t* rawPositions,
    const DeviceNulls& nulls,
    int64_t* positions,
    cudaStream_t stream) {
  if (numPositions == 0) {
    return;
  }
  resolveKernel<<<numBlocks(numPositions), kThreads, 0, stream>>>(
      numPositions, rawPositions, nulls, positions);
  checkLaunch();
}

void arrayLengths(
    int64_t numPositions,
    const int64_t* positions,
    const DeviceArrayBase& base,
    const DeviceSkipFilter& skip,
    int64_t* lengths,
    cudaStream_t stream) {
  if (numPositions == 0) {
    return;
  }
  lengthsKernel<<<numBlocks(numPositions), kThreads, 0, stream>>>(
      numPositions, positions, base, skip, lengths);
  checkLaunch();
}

void expandArrays(
    int64_t numPositions,
    const int64_t* positions,
    const DeviceArrayBase& base,
    const DeviceSkipFilter& skip,
    const int64_t* starts,
    int64_t* elementPositions,
    cudaStream_t stream) {
  if (numPositions == 0) {
    return;
  }
  expandKernel<<<numBlocks(numPositions), kThreads, 0, stream>>>(
      numPositions, positions, base, skip, starts, elementPositions);
  checkLaunch();
}

void gatherValues(
    int64_t numPositions,
    const int64_t* positions,
    const void* values,
    int32_t width,
    void* result,
    bool* mask,
    cudaStream_t stream) {
  if (numPositions == 0) {
    return;
  }
  switch (width) {
    case 1:
      launchGather<uint8_t>(
          numPositions, positions, values, result, mask, stream);
      break;
    case 2:
      launchGather<uint16_t>(
          numPositions, positions, values, result, mask, stream);
      break;
    case 4:
      launchGather<uint32_t>(
          numPositions, positions, values, result, mask, stream);
      break;
    case 8:
      launchGather<uint64_t>(
          numPositions, positions, values, result, mask, stream);
      break;
    default:
      throw std::invalid_argument(
          "Unsupported value width: " + std::to_string(width));
  }
  checkLaunch();
}

void batchedCopy(
    const CopyPiece* pieces,
    int32_t numPieces,
    cudaStream_t stream) {
  if (numPieces == 0) {
    return;
  }
  batchedCopyKernel<<<numPieces, kThreads, 0, stream>>>(pieces);
  checkLaunch();
}

} // namespace facebook::velox::fb_dpp
