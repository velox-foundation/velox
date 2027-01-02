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

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/dwio/decode/DecodeOp.h"
#include "velox/experimental/wave/dwio/nimble/NimbleHeaderParser.cuh"

namespace facebook::velox::wave::blob {

/// A decode of rows [first, first + count) of a staged stream into 'result'
/// with the decode op template 'templateIdx'.
struct RangeDesc {
  /// Position in ExpandParams::streams.
  int32_t stream;
  /// First row to decode.
  int32_t first;
  /// Number of rows to decode.
  int32_t count;
  /// Position in ExpandParams::templates.
  int32_t templateIdx;
  /// Device memory for 'count' values.
  void* result;
};

/// Where a staged stream is in the decoder's device buffers, and its prepare
/// ops in the PrepareRef array.
struct StreamDesc {
  /// Offset of the bytes of the stream in ExpandParams::data.
  int64_t dataOffset;
  /// Offset of the ChunkDesc and nodes in ExpandParams::data.
  int64_t descriptorOffset;
  /// Offset of the results of the prepare ops in ExpandParams::aux.
  int64_t auxOffset;
  /// Position of the first prepare op in ExpandParams::prepares.
  int32_t firstPrepare;
  /// Number of prepare ops.
  int32_t numPrepare;
};

/// A prepare op of a stream: its node and op template.
struct PrepareRef {
  int32_t node;
  int32_t templateIdx;
};

struct ExpandParams {
  const RangeDesc* ranges{nullptr};
  // The first op of each range in 'ops'.
  const int32_t* opStarts{nullptr};
  int32_t numRanges{0};
  const StreamDesc* streams{nullptr};
  const PrepareRef* prepares{nullptr};
  const GpuDecode* templates{nullptr};
  GpuDecode* ops{nullptr};
  // The staged streams and descriptors, and the aux area of the prepare ops.
  char* data{nullptr};
  char* aux{nullptr};
  // 'tempSize' bytes of temp per range.
  char* temp{nullptr};
  int32_t tempSize{0};
};

/// Where the bytes of a staged stream are in the decoder's data buffer and
/// where its parsed chunk and nodes go.
struct ParseSlot {
  int64_t dataOffset;
  int64_t descriptorOffset;
  int64_t size;
};

struct ParseParams {
  const ParseSlot* slots{nullptr};
  int32_t numStreams{0};
  char* data{nullptr};
  // One per stream.
  nimble_header::ParsedHeader* results{nullptr};
};

/// Bytes of the chunk and nodes of a stream parsed on the device.
constexpr int64_t kParsedDescriptorBytes =
    sizeof(ChunkDesc) + nimble_header::kMaxNodes * sizeof(EncodingNode);

/// Queues on 'stream' parsing the encoding headers of each staged stream on
/// the device into its chunk and nodes, and its result.
void parseHeaders(const ParseParams& params, Stream& stream);

/// Queues on 'stream' writing the ops of each range to 'ops': the prepare ops
/// of its stream, then the decode op, each a copy of its template with the
/// addresses, rows and result of the range.
void expandDecodeOps(const ExpandParams& params, Stream& stream);

} // namespace facebook::velox::wave::blob
