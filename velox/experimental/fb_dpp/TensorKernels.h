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

#include <cuda_runtime.h> // @manual
#include <cstdint>

/// Device kernels behind NaturalBatchEncoder and PreprocRebatcher. Pointers
/// are device-accessible. A position is a row number in a Wave vector; -1
/// stands for a null.
namespace facebook::velox::fb_dpp {

/// The null flags of a Wave vector, one byte per row. Row r is null if
/// 'flags'[r] is 0 (wave::kNull). No flags means no nulls.
struct DeviceNulls {
  const uint8_t* flags{nullptr};
};

/// The offsets and sizes of the rows of an array or map Wave vector.
struct DeviceArrayBase {
  const int32_t* offsets{nullptr};
  const int32_t* sizes{nullptr};
};

/// Drops an element of an array when it is null in any of 'nulls'. A map
/// entry is dropped when its key or its value is null.
struct DeviceSkipFilter {
  static constexpr int32_t kMaxNulls = 2;

  int32_t numNulls{0};
  DeviceNulls nulls[kMaxNulls];
};

/// Sets 'positions'[i] to 'rawPositions'[i] (i if 'rawPositions' is null), or
/// to -1 if the raw position is -1 or null in 'nulls'.
void resolvePositions(
    int64_t numPositions,
    const int64_t* rawPositions,
    const DeviceNulls& nulls,
    int64_t* positions,
    cudaStream_t stream);

/// Sets 'lengths'[i] to the number of elements of array 'positions'[i] of
/// 'base' that 'skip' keeps, 0 for a null array.
void arrayLengths(
    int64_t numPositions,
    const int64_t* positions,
    const DeviceArrayBase& base,
    const DeviceSkipFilter& skip,
    int64_t* lengths,
    cudaStream_t stream);

/// Writes the element positions of each array that 'skip' keeps to
/// 'elementPositions', starting at 'starts'[i] for array i.
void expandArrays(
    int64_t numPositions,
    const int64_t* positions,
    const DeviceArrayBase& base,
    const DeviceSkipFilter& skip,
    const int64_t* starts,
    int64_t* elementPositions,
    cudaStream_t stream);

/// Copies element 'positions'[i] of 'values', 'width' bytes each, to 'result'
/// [i]. A position of -1 writes zeros. Sets 'mask'[i] to whether the position
/// is not null if 'mask' is not null.
void gatherValues(
    int64_t numPositions,
    const int64_t* positions,
    const void* values,
    int32_t width,
    void* result,
    bool* mask,
    cudaStream_t stream);

/// A contiguous copy in a batched copy. If 'addend' is not 0, the bytes are
/// int64 values and 'addend' is added to each.
struct CopyPiece {
  const char* source{nullptr};
  char* destination{nullptr};
  int64_t numBytes{0};
  int64_t addend{0};
};

/// Runs all 'pieces' in one kernel. 'pieces' is in device memory.
void batchedCopy(
    const CopyPiece* pieces,
    int32_t numPieces,
    cudaStream_t stream);

} // namespace facebook::velox::fb_dpp
