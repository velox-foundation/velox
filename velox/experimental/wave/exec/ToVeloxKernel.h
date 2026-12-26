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

#include "velox/experimental/wave/vector/Operand.h"

/// Device side description of a transfer of Wave vectors to host memory laid
/// out as Velox buffers. Included by host and device code, independent of
/// Velox headers.
namespace facebook::velox::wave {

class Stream;

/// Warps per thread block of the transfer kernels. Each warp handles 32
/// consecutive rows of a kBlockSize row block of a column.
constexpr int32_t kTransferWarps = kBlockSize / 32;

/// Maximum number of counters of one column.
constexpr int32_t kMaxTransferCounters = 64;

/// Maximum depth of calls in the transfer kernels for one column. They recurse
/// over the type with two calls per ARRAY or MAP and one per other type. The
/// default device stack of 1KB overflows between 9 and 12 calls.
constexpr int32_t kMaxTransferDepth = 8;

/// A type node of a transferred column. Nodes of a column are in preorder,
/// the children of a node are consecutive.
struct TransferNode {
  // WaveTypeKind.
  int32_t kind;
  // Bytes per value of a fixed width type. 0 for BOOLEAN and nested types.
  int32_t width;
  int32_t firstChild;
  int32_t numChildren;
  // 1 if the subtree of the node has no ARRAY or MAP.
  int32_t flat;
  // Counter of the elements of an ARRAY or MAP, -1 otherwise. Keys and values
  // of a map share it.
  int32_t elementCounter;
  // Counter of the bytes of non-inline strings of a VARCHAR or VARBINARY, -1
  // otherwise.
  int32_t bytesCounter;
  // Counter of null values.
  int32_t nullCounter;
  // Offsets of the output regions in the staging buffer, set after sizing.
  // -1 if the region is absent.
  int64_t nulls;
  // Values, StringViews or ARRAY/MAP offsets.
  int64_t values;
  // ARRAY/MAP sizes.
  int64_t sizes;
  // Bytes of non-inline strings.
  int64_t bytes;
};

/// A column of a transfer.
struct TransferColumn {
  // Device readable Operand of the column. Only 'indices' of the producing
  // instruction come from elsewhere.
  const Operand* operand;
  // Row numbers of the rows of each block if the column is wrapped. nullptr
  // or a nullptr entry means the rows of a block are its first rows.
  int32_t* const* indices;
  // Number of rows of each block.
  const int32_t* blockRows;
  // Output row of the first row of each block.
  const int32_t* blockFirstRow;
  int32_t numBlocks;
  // First grid block of the column.
  int32_t firstGridBlock;
  int32_t firstNode;
  int32_t numCounters;
  // Device scratch: count of each counter for each warp,
  // [counter][block * kTransferWarps + warp].
  int64_t* warpCounts;
  // Device scratch: count of each counter for each block, [counter][block].
  // Copied to host after sizing.
  int64_t* blockCounts;
  // Start of each counter for each block, [counter][block]. Set after
  // sizing.
  int64_t* blockStart;
};

struct TransferParams {
  TransferColumn* columns;
  int32_t numColumns;
  // Total grid blocks.
  int32_t numGridBlocks;
  TransferNode* nodes;
  // Staging buffer in device memory, laid out as the destination.
  char* staging;
  // Destination in pinned host memory. Pointers in StringViews point here.
  char* host;
};

/// Enqueues the kernel that counts elements, string bytes and nulls on
/// 'stream'. 'params' is in device memory.
void launchTransferSizing(
    const TransferParams* params,
    int32_t numGridBlocks,
    Stream& stream);

/// Enqueues the kernel that writes the Velox buffers into
/// 'params->staging'.
void launchTransferGather(
    const TransferParams* params,
    int32_t numGridBlocks,
    Stream& stream);

} // namespace facebook::velox::wave
