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

#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include <cudf/utilities/bit.hpp>

#include <cuda/std/limits>

#include <cstddef>
#include <cstdint>

namespace facebook::velox::cudf_velox::connector::hive::iceberg {
// Preserve prior deletions and apply bitmap membership by absolute row index.
struct IsDeletedRow {
  const cudf::bitmask_type* bitmask;
  const size_t* rowIndex;
  std::size_t startRow;
  std::size_t numRows;

  __device__ bool operator()(cudf::size_type index, bool wasDeleted)
      const noexcept {
    const auto row = rowIndex[index];
    if (row < startRow) {
      return wasDeleted;
    }
    const auto bitmapIndex = row - startRow;
    return wasDeleted or
        (bitmapIndex < numRows and
         cudf::bit_is_set(bitmask, static_cast<cudf::size_type>(bitmapIndex)));
  }
};

// Apply DV matches whose row index fits uint32_t.
struct Scatter32BitDVMatches {
  const uint64_t* rowIndex;
  const bool* dvMatches;

  __device__ bool operator()(cudf::size_type index, bool wasDeleted)
      const noexcept {
    return wasDeleted or
        (dvMatches[index] and
         rowIndex[index] <= cuda::std::numeric_limits<uint32_t>::max());
  }
};

template <typename Predicate>
struct DeleteContext {
  Predicate predicate;
  bool* mask;
};
template <typename Predicate>
__device__ inline void applyDeleteRow(
    DeleteContext<Predicate> const& context,
    int32_t row) {
  context.mask[row] = context.predicate(row, context.mask[row]);
}
} // namespace facebook::velox::cudf_velox::connector::hive::iceberg
