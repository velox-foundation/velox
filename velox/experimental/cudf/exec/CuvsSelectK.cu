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
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/CuvsSelectK.h"

#include <cudf/copying.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>

#include <rmm/device_uvector.hpp>

#include <cuvs/selection/select_k.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <vector>

namespace facebook::velox::cudf_velox {
namespace {

using Size = cudf::size_type;
constexpr int kThreads = 128;
constexpr int64_t kMaxPaddedRowsPerInputRow = 8;

__global__ void packCandidates(
    const Size* groupOffsets,
    const Size* sortedRows,
    const float* scores,
    Size width,
    float padding,
    float* packedScores,
    Size* packedRows,
    int* nonFinite) {
  const auto group = blockIdx.x;
  const auto begin = groupOffsets[group];
  const auto length = groupOffsets[group + 1] - begin;
  const auto base = int64_t{group} * width;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x) {
    const auto row = i < length ? sortedRows[begin + i] : -1;
    const auto score = row >= 0 ? scores[row] : padding;
    if (row >= 0 && !isfinite(score)) {
      atomicExch(nonFinite, 1);
    }
    packedScores[base + i] = score;
    packedRows[base + i] = row;
  }
}

__global__ void compactCandidates(
    const Size* outputOffsets,
    const Size* selectedRows,
    Size k,
    Size* winners) {
  const auto group = blockIdx.x;
  const auto begin = outputOffsets[group];
  const auto end = outputOffsets[group + 1];
  for (int64_t i = threadIdx.x; i < end - begin; i += blockDim.x) {
    winners[begin + i] = selectedRows[int64_t{group} * k + i];
  }
}

} // namespace

std::unique_ptr<cudf::table> trySelectK(
    cudf::table_view input,
    Size partitionKey,
    Size scoreKey,
    Size k,
    bool selectMin,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  const auto partition = input.column(partitionKey);
  const auto scores = input.column(scoreKey);
  if (input.num_rows() == 0 || k <= 0 ||
      partition.type().id() != cudf::type_id::INT64 ||
      scores.type().id() != cudf::type_id::FLOAT32 ||
      partition.null_count() != 0 || scores.null_count() != 0) {
    return nullptr;
  }
  const cudf::table_view keys{{partition}};
  const auto resources = withTempMr(mr);
  const auto sortedRows =
      cudf::stable_sorted_order(keys, {}, {}, stream, resources);
  const auto sortedKeys = cudf::gather(
      keys,
      sortedRows->view(),
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      resources);
  // The merge expects increasing partition keys. Use the existing sorted
  // groups so cuDF returns offsets in partition order.
  cudf::groupby::groupby byKey(
      sortedKeys->view(), cudf::null_policy::INCLUDE, cudf::sorted::YES);
  const auto groups = byKey.get_groups({}, stream, resources);
  const auto groupCount = static_cast<Size>(groups.offsets.size() - 1);

  std::vector<Size> outputOffsets(groups.offsets.size(), 0);
  Size width = 0;
  for (Size group = 0; group < groupCount; ++group) {
    const auto length = groups.offsets[group + 1] - groups.offsets[group];
    width = std::max(width, length);
    outputOffsets[group + 1] = outputOffsets[group] + std::min(length, k);
  }
  const auto paddedRows = int64_t{groupCount} * width;
  if (paddedRows > int64_t{input.num_rows()} * kMaxPaddedRowsPerInputRow ||
      paddedRows > std::numeric_limits<Size>::max()) {
    return nullptr;
  }

  const auto temporaryMr = resources.get_temporary_mr();
  const auto groupOffsets = cudf::detail::make_device_uvector_async(
      groups.offsets, stream, temporaryMr);
  const auto deviceOutputOffsets = cudf::detail::make_device_uvector_async(
      outputOffsets, stream, temporaryMr);
  rmm::device_uvector<float> packedScores(paddedRows, stream, temporaryMr);
  rmm::device_uvector<Size> packedRows(paddedRows, stream, temporaryMr);
  rmm::device_uvector<int> nonFinite(1, stream, temporaryMr);
  nonFinite.set_element_to_zero_async(0, stream);
  // Padding must sort after every real score. Let cuDF handle NaNs and
  // infinities using its normal ordering.
  const auto infinity = std::numeric_limits<float>::infinity();
  const auto padding = selectMin ? infinity : -infinity;
  packCandidates<<<groupCount, kThreads, 0, stream.get()>>>(
      groupOffsets.data(),
      sortedRows->view().data<Size>(),
      scores.data<float>(),
      width,
      padding,
      packedScores.data(),
      packedRows.data(),
      nonFinite.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (nonFinite.element(0, stream)) {
    return nullptr;
  }

  k = std::min(k, width);
  rmm::device_uvector<float> selectedScores(
      int64_t{groupCount} * k, stream, temporaryMr);
  rmm::device_uvector<Size> selectedRows(
      selectedScores.size(), stream, temporaryMr);
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream);
  raft::resource::set_workspace_resource(handle, temporaryMr);
  // ROW_NUMBER may choose any order among rows with the same score.
  cuvs::selection::select_k(
      handle,
      raft::make_device_matrix_view<const float, int64_t>(
          packedScores.data(), groupCount, width),
      std::optional{raft::make_device_matrix_view<const Size, int64_t>(
          packedRows.data(), groupCount, width)},
      raft::make_device_matrix_view<float, int64_t>(
          selectedScores.data(), groupCount, k),
      raft::make_device_matrix_view<Size, int64_t>(
          selectedRows.data(), groupCount, k),
      selectMin,
      true);

  rmm::device_uvector<Size> winners(outputOffsets.back(), stream, temporaryMr);
  compactCandidates<<<groupCount, kThreads, 0, stream.get()>>>(
      deviceOutputOffsets.data(), selectedRows.data(), k, winners.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return cudf::gather(
      input,
      cudf::column_view{
          cudf::data_type{cudf::type_id::INT32},
          outputOffsets.back(),
          winners.data(),
          nullptr,
          0},
      cudf::out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      resources);
}

} // namespace facebook::velox::cudf_velox
