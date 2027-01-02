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

#include <cstdint>
#include <vector>

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/vector/Operand.h"

/// Device kernels that visit the values of a Wave vector level by level. Each
/// level is described by one DeviceRow per row: the operand and row a value
/// comes from. All pointers are device or unified memory.
namespace facebook::velox::wave {

/// A row of an operand. A null 'operand' is a null row.
struct DeviceRow {
  const Operand* operand;
  int32_t row;
};

/// Queues the copy of the 'width' byte value of each of 'rows' to 'result'.
/// Null rows get zero bytes. 'width' is 1, 2, 4, 8 or 16.
void compactValues(
    void* result,
    const DeviceRow* rows,
    int32_t numRows,
    int32_t width,
    Stream& stream);

/// Queues setting sizes[i] to the number of elements of array or map rows[i],
/// 0 if the row is null.
void compactSizes(
    int32_t* sizes,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream);

/// Queues setting 'offsets' to the exclusive prefix sum of 'sizes'. Temporary
/// memory is allocated from 'arena' and must stay until the stream is done.
void compactOffsets(
    int32_t* offsets,
    const int32_t* sizes,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream);

/// Queues setting the element rows of the array or map 'rows' whose element
/// counts are 'sizes' and their prefix sums 'offsets'. Element j of row i is
/// elements[offsets[i] + j], for a map the key, with the value at
/// elements[numElements + offsets[i] + j]. 'numChildren' is 1 for an array, 2
/// for a map.
void compactElements(
    DeviceRow* elements,
    int32_t numChildren,
    int32_t numElements,
    const DeviceRow* rows,
    const int32_t* offsets,
    const int32_t* sizes,
    int32_t numRows,
    Stream& stream);

/// Queues setting fields[f * numRows + i] to field f of struct rows[i]. The
/// fields of a null row are null.
void compactFields(
    DeviceRow* fields,
    int32_t numFields,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream);

/// Queues setting rows[i] to row indices[i] of 'operand', row i if 'indices' is
/// nullptr, row 0 if 'isConstant'. rows['numRows'], one more, is row 0.
void selectTopRows(
    DeviceRow* rows,
    const Operand* operand,
    bool isConstant,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream);

/// Queues setting sizes[i] to the bytes that a copy of the string rows[i]
/// takes, a multiple of 8. 0 if it is null or inline.
void stringCopySizes(
    int64_t* sizes,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream);

/// As compactOffsets() above for 64 bit sizes.
void compactOffsets(
    int64_t* offsets,
    const int64_t* sizes,
    int32_t numRows,
    GpuArena& arena,
    std::vector<WaveBufferPtr>& temporary,
    Stream& stream);

/// Queues copying the bytes of each string rows[i] with a non-zero sizes[i] to
/// target + offsets[i] and setting the StringView in the operand to the copy.
/// 'views' has a copy of the StringViews of 'rows': a row may occur more than
/// once.
void copyStringBytes(
    char* target,
    const int64_t* offsets,
    const int64_t* sizes,
    const void* views,
    const DeviceRow* rows,
    int32_t numRows,
    Stream& stream);

} // namespace facebook::velox::wave
