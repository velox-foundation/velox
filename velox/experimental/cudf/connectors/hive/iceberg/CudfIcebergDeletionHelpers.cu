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

#include "velox/experimental/cudf/connectors/hive/iceberg/CudfIcebergDeletionHelpers.h"
#include "velox/experimental/cudf/jit/Fragments.h"
#include "velox/experimental/cudf/jit/Iceberg.cuh"

#include <cudf/null_mask.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <thrust/count.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>

namespace facebook::velox::cudf_velox::connector::hive::iceberg {

void applyBitmapToMask(
    cudf::device_span<const cudf::bitmask_type> bitmap,
    std::size_t startRow,
    std::size_t numRows,
    cudf::column_view const& rowIndex,
    cudf::mutable_column_view const& deleteMask,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref temp_mr) {
  jit::runRows(
      jit::getUdf<"iceberg">("velox_apply_bitmap"),
      DeleteContext<IsDeletedRow>{
          {bitmap.data(), rowIndex.begin<size_t>(), startRow, numRows},
          deleteMask.begin<bool>()},
      deleteMask.size(),
      stream,
      cudf::memory_resources{temp_mr, temp_mr});
}

cudf::size_type countDeletedRows(
    cudf::column_view const& deleteMask,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref temp_mr) {
  return static_cast<cudf::size_type>(thrust::count(
      rmm::exec_policy_nosync(stream, temp_mr),
      deleteMask.begin<bool>(),
      deleteMask.end<bool>(),
      true));
}

void scatterDeletesToMask(
    cudf::mutable_column_view const& deleteMask,
    cudf::device_span<const cudf::size_type> indices,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref temp_mr) {
  // Alternate: Use `cudf::scatter` but it produces a new column.
  auto iter = cuda::constant_iterator<bool>(true);
  thrust::scatter(
      rmm::exec_policy_nosync(stream, temp_mr),
      iter,
      iter + indices.size(),
      indices.begin(),
      deleteMask.begin<bool>());
}

void scatter32BitDVMatchesToMask(
    cudf::column_view const& rowIndex,
    cudf::column_view const& dvMatches,
    cudf::mutable_column_view const& deleteMask,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref temp_mr) {
  jit::runRows(
      jit::getUdf<"iceberg">("velox_scatter_dv_matches"),
      DeleteContext<Scatter32BitDVMatches>{
          {rowIndex.begin<uint64_t>(), dvMatches.begin<bool>()},
          deleteMask.begin<bool>()},
      rowIndex.size(),
      stream,
      cudf::memory_resources{temp_mr, temp_mr});
}

template <typename ValueType>
void fillSequence(
    cudf::mutable_column_view const& rowIndices,
    ValueType startRow,
    int64_t numRows,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref temp_mr) {
  auto rowIndexIter = rowIndices.begin<ValueType>();
  thrust::sequence(
      rmm::exec_policy_nosync(stream, temp_mr),
      rowIndexIter,
      rowIndexIter + numRows,
      static_cast<ValueType>(startRow));
}

template void fillSequence<uint32_t>(
    cudf::mutable_column_view const&,
    uint32_t,
    int64_t,
    cuda::stream_ref,
    cuda::mr::device_resource_ref);

template void fillSequence<uint64_t>(
    cudf::mutable_column_view const&,
    uint64_t,
    int64_t,
    cuda::stream_ref,
    cuda::mr::device_resource_ref);

} // namespace facebook::velox::cudf_velox::connector::hive::iceberg
