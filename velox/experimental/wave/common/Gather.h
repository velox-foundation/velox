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

#include <cstdint>

#include "velox/experimental/wave/common/Cuda.h"

namespace facebook::velox::wave {

/// Index of a row that gatherRows() sets to zero bytes, e.g. a null row.
inline constexpr int32_t kGatherZero = -1;

/// Index of a row that gatherRows() leaves as it is. Used when the rows of a
/// result come from several bases, one gather per base.
inline constexpr int32_t kGatherSkip = -2;

/// Queues on 'stream' the copy of 'width' bytes of row indices[i] of 'base'
/// to row i of 'result' for 'numRows' rows. kGatherZero writes zero bytes,
/// kGatherSkip leaves the row. 'width' is 1, 2, 4, 8 or 16. All pointers are
/// device or unified memory.
void gatherRows(
    void* result,
    const void* base,
    const int32_t* indices,
    int32_t numRows,
    int32_t width,
    Stream& stream);

/// Queues on 'stream' setting result[i] to sources[indices[i]] if 'sources'
/// is not nullptr and that is not nullptr, else to 'fallback', for rows with
/// an index >= 0; nullptr for kGatherZero; kGatherSkip rows are left. Used for
/// the per row child pointers of arrays and maps gathered from several bases.
void gatherPointers(
    void** result,
    void* const* sources,
    void* fallback,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream);

/// Queues on 'stream' setting 'flags[i]' to 'value' for rows with an index
/// >= 0, to 0 for kGatherZero, and leaving kGatherSkip rows. Used for the
/// null flags of rows from a base without nulls.
void fillGatheredFlags(
    uint8_t* flags,
    uint8_t value,
    const int32_t* indices,
    int32_t numRows,
    Stream& stream);

} // namespace facebook::velox::wave
