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

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace facebook::velox::cudf_velox::detail {

// Size in bytes of each row's packed decimal SUM intermediate state in the
// strings payload (count, overflow placeholder, and 128-bit sum split into
// words).
constexpr size_t kDecimalSumStateSize = 32;

/**
 * Reduces a DECIMAL64 column directly into one DECIMAL128 sum and one INT64
 * non-null count without materializing a DECIMAL128 input column. Each input
 * value is rescaled to the sum output's scale before accumulation, matching
 * cast-before-sum semantics. The sum and count output views are preallocated;
 * mr allocates only temporary CUB scratch storage.
 */
void reduceDecimal64SumCount(
    cudf::column_view input,
    cudf::mutable_column_view sum,
    cudf::mutable_column_view count,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr);

/**
 * Writes strings-style prefix offsets: offset[i] == i * kDecimalSumStateSize.
 *
 * @param offsetType INT32 or INT64; selects offset storage width via
 *        cudf::type_dispatcher.
 * @param offsetsView output offsets column of numRows + 1 elements.
 * @param numRows number of payload rows.
 * @param stream CUDA stream for the launch.
 */
void fillOffsetsForDecimalSumState(
    cudf::type_id offsetType,
    cudf::mutable_column_view offsetsView,
    cudf::size_type numRows,
    cuda::stream_ref stream);

/**
 * Encodes each row's partial sum and count into the fixed-width device layout
 * used for VARBINARY interchange.
 *
 * @param sumType DECIMAL64 or DECIMAL128; selects sum storage width.
 * @param offsetType INT32 or INT64; selects offset storage width. sumType and
 *        offsetType are dispatched via cudf::double_type_dispatcher.
 * @param sumCol per-row sums.
 * @param countCol per-row INT64 counts and validity.
 * @param offsetsView per-row byte offsets into chars.
 * @param chars output payload buffer.
 * @param numRows number of rows.
 * @param stream CUDA stream for the launch.
 */
std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type>
packDecimalSumState(
    cudf::type_id sumType,
    cudf::type_id offsetType,
    cudf::column_view sumCol,
    cudf::column_view countCol,
    cudf::column_view offsetsView,
    uint8_t* chars,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr);

/**
 * Decodes each non-null row of a serialized decimal SUM state STRING column.
 *
 * @param stateCol logical STRING view of packed states. Sliced views are
 *        supported; their row offset is applied to payload and null-mask
 *        access by cudf::column_device_view.
 * @param sumView output per-row DECIMAL128 sums, sized to stateCol.
 * @param countView output per-row counts, sized to stateCol.
 * @param stream CUDA stream for the launch.
 * @return true if every non-null row contains a valid serialized state.
 */
bool unpackDecimalSumState(
    cudf::column_view stateCol,
    cudf::mutable_column_view sumView,
    cudf::mutable_column_view countView,
    cuda::stream_ref stream);

/**
 * Per-row half-up integer divide of sum by count; count == 0 writes zero
 * (validity is returned by the same transform).
 *
 * @param sumType DECIMAL64 or DECIMAL128; selects sum storage width via
 *        cudf::type_dispatcher<cudf::dispatch_storage_type>.
 * @param sumCol per-row sums.
 * @param countCol per-row counts and validity.
 * @param outView output per-row averages.
 * @param numRows number of rows.
 * @param stream CUDA stream for the launch.
 */
std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type>
averageRoundDecimalSum(
    cudf::type_id sumType,
    cudf::column_view sumCol,
    cudf::column_view countCol,
    cudf::mutable_column_view outView,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr);

} // namespace facebook::velox::cudf_velox::detail
