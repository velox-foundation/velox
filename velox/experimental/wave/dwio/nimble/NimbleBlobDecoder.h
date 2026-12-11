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

#include <memory>
#include <string_view>
#include <vector>

#include "velox/common/memory/MemoryPool.h"
#include "velox/experimental/wave/common/Buffer.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/dwio/nimble/NimbleStream.h"
#include "velox/type/Type.h"

namespace facebook::nimble::serde {
class StreamDataParser;
} // namespace facebook::nimble::serde

namespace facebook::velox::wave {

struct DecodePrograms;
struct LaunchParams;

/// Sets 'streams' to the bytes of each stream of the Nimble serializer batch
/// 'batch' by stream offset. A stream the batch does not have is empty or past
/// the end of 'streams'. Returns the number of rows of the batch.
/// The views borrow from 'batch' or 'parser'. Keep the batch and parser alive,
/// and do not reset the parser, until all views have been consumed. When
/// passing the views to stage(), keep both alive until toDevice() returns.
uint32_t splitSerializedStreams(
    std::string_view batch,
    nimble::serde::StreamDataParser& parser,
    std::vector<std::string_view>& streams);

/// Returns the value of the one row of 'stream', a serialized encoding of
/// unsigned integers, e.g. the array lengths of a batch of one row. Returns 0
/// for an empty stream.
int64_t decodeSingleValue(std::string_view stream, memory::MemoryPool& pool);

/// Decodes row ranges of many serialized Nimble streams, e.g. the streams of
/// serializer batches looked up from a key value store, on the GPU. The
/// streams are staged on the host, go to the device in one copy and are
/// decoded by launches of many ranges at once, one thread block per range.
/// Usage: stage() all streams, toDevice(), then add() ranges and launch(), as
/// often as needed. The streams must not have nulls and must be INTEGER or
/// BIGINT.
class NimbleBlobDecoder {
 public:
  /// Device and pinned host memory come from 'deviceArena' and 'pinnedArena'.
  NimbleBlobDecoder(
      memory::MemoryPool& pool,
      GpuArena& deviceArena,
      GpuArena& pinnedArena);

  ~NimbleBlobDecoder();

  /// Parses the encodings of 'data', the bytes of one stream, and returns its
  /// index. 'data' must stay valid until toDevice().
  int32_t stage(std::string_view data);

  /// Returns the number of rows of staged stream 'index'.
  int32_t numRows(int32_t index) const {
    return staged_[index].parsed.numRows;
  }

  /// Copies the staged streams and their descriptors to the device in one
  /// copy, through pinned memory filled by parallel copies. Asynchronous on
  /// 'stream'.
  void toDevice(Stream& stream);

  /// Adds a decode of rows [first, first + count) of staged stream 'index' to
  /// 'result', a device array of 'kind', INTEGER or BIGINT. Call after
  /// toDevice().
  void
  add(int32_t index, int32_t first, int32_t count, TypeKind kind, void* result);

  /// Launches the decodes added since the last launch on 'stream'. The
  /// results are ready when 'stream' is.
  void launch(Stream& stream);

 private:
  // One staged stream.
  struct StagedStream {
    std::string_view data;
    NimbleStream parsed;
    // Offset of the stream bytes, followed by its decompressed payloads.
    int64_t dataOffset{0};
    // Offset of the chunk, followed by the nodes.
    int64_t descriptorOffset{0};
    // Offset of the aux data of the prepare ops in the aux buffer.
    int64_t auxOffset{0};
    int32_t accessorsId{0};
  };

  std::unique_ptr<GpuDecode> makeOp(const StagedStream& staged) const;

  void copyStream(const StagedStream& staged, char* destination) const;

  // Copies the stream bytes to 'destination' in shards of about
  // FLAGS_staging_bytes_per_thread bytes on the copy executor.
  void copyStreams(char* destination) const;

  memory::MemoryPool& pool_;
  GpuArena& deviceArena_;
  GpuArena& pinnedArena_;
  std::vector<StagedStream> staged_;
  // Read by the copy to the device until it is done.
  WaveBufferPtr pinned_;
  WaveBufferPtr data_;
  WaveBufferPtr aux_;
  std::unique_ptr<DecodePrograms> programs_;
  // Live until the launches are done.
  std::vector<WaveBufferPtr> temps_;
  std::vector<std::unique_ptr<LaunchParams>> launchParams_;
};

} // namespace facebook::velox::wave
