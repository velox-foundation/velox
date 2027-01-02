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

#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoderKernels.h"

#include "velox/experimental/wave/common/CudaUtil.cuh"
#include "velox/experimental/wave/vector/Operand.h"

namespace facebook::velox::wave::blob {
namespace {

__global__ void expandDecodeOpsKernel(ExpandParams params) {
  const auto r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= params.numRanges) {
    return;
  }
  const auto& range = params.ranges[r];
  const auto& stream = params.streams[range.stream];
  char* base = params.data + stream.dataOffset;
  const auto* chunks =
      reinterpret_cast<const ChunkDesc*>(params.data + stream.descriptorOffset);
  const auto* nodes = reinterpret_cast<const EncodingNode*>(
      params.data + stream.descriptorOffset + sizeof(ChunkDesc));
  char* aux = params.aux + stream.auxOffset;
  auto* temp = reinterpret_cast<int32_t*>(
      params.temp + static_cast<int64_t>(r) * params.tempSize);
  GpuDecode* out = params.ops + params.opStarts[r];
  auto patch = [&](GpuDecode& op) {
    auto& encoded = op.data.encoded;
    encoded.column.base = base;
    encoded.column.chunks = chunks;
    encoded.column.aux = aux;
    encoded.nodes = nodes;
    op.temp = temp;
  };
  for (auto i = 0; i < stream.numPrepare; ++i) {
    const auto& prepare = params.prepares[stream.firstPrepare + i];
    GpuDecode op = params.templates[prepare.templateIdx];
    patch(op);
    op.data.encoded.node = prepare.node;
    out[i] = op;
  }
  GpuDecode op = params.templates[range.templateIdx];
  patch(op);
  op.data.encoded.node = 0;
  op.baseRow = range.first;
  op.maxRow = range.first + range.count;
  op.numRowsPerThread =
      static_cast<uint16_t>((range.count + kBlockSize - 1) / kBlockSize);
  op.gridNumRowsPerThread = op.numRowsPerThread;
  op.result = range.result;
  out[stream.numPrepare] = op;
}

__global__ void parseHeadersKernel(ParseParams params) {
  const auto i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= params.numStreams) {
    return;
  }
  const auto& slot = params.slots[i];
  char* descriptor = params.data + slot.descriptorOffset;
  nimble_header::HeaderParser parser(
      reinterpret_cast<const uint8_t*>(params.data + slot.dataOffset),
      slot.size,
      reinterpret_cast<EncodingNode*>(descriptor + sizeof(ChunkDesc)));
  const auto result = parser.parseStream();
  if (result.status == nimble_header::kOk) {
    *reinterpret_cast<ChunkDesc*>(descriptor) =
        ChunkDesc{.firstRow = 0, .root = result.root, .shape = 0, .padding = 0};
  }
  params.results[i] = result;
}

} // namespace

void parseHeaders(const ParseParams& params, Stream& stream) {
  if (params.numStreams == 0) {
    return;
  }
  constexpr int32_t kThreads = 128;
  parseHeadersKernel<<<
      (params.numStreams + kThreads - 1) / kThreads,
      kThreads,
      0,
      stream.stream()->stream>>>(params);
  CUDA_CHECK(cudaGetLastError());
}

void expandDecodeOps(const ExpandParams& params, Stream& stream) {
  if (params.numRanges == 0) {
    return;
  }
  constexpr int32_t kThreads = 128;
  expandDecodeOpsKernel<<<
      (params.numRanges + kThreads - 1) / kThreads,
      kThreads,
      0,
      stream.stream()->stream>>>(params);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace facebook::velox::wave::blob
