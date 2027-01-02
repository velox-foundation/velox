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

#include <folly/container/F14Map.h>

#include "velox/common/memory/MemoryPool.h"
#include "velox/experimental/wave/common/Buffer.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/dwio/decode/DecodeOp.h"
#include "velox/experimental/wave/dwio/nimble/NimbleStream.h"
#include "velox/type/Type.h"

namespace facebook::nimble::serde {
class StreamDataParser;
} // namespace facebook::nimble::serde

namespace facebook::velox::wave {

struct DecodeSignature;
namespace blob {
struct RangeDesc;
struct StreamDesc;
struct PrepareRef;
struct ParseSlot;
} // namespace blob
namespace nimble_header {
struct ParsedHeader;
} // namespace nimble_header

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
/// integers, e.g. the array lengths of a batch of one row. Returns 0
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

  /// Waits for the copies and decodes that use the buffers of 'this'.
  ~NimbleBlobDecoder();

  NimbleBlobDecoder(const NimbleBlobDecoder&) = delete;
  NimbleBlobDecoder& operator=(const NimbleBlobDecoder&) = delete;
  NimbleBlobDecoder(NimbleBlobDecoder&&) = delete;
  NimbleBlobDecoder& operator=(NimbleBlobDecoder&&) = delete;

  /// Makes space for 'numStreams' calls of stage().
  void reserveStreams(int64_t numStreams) {
    staged_.reserve(numStreams);
  }

  /// Adds 'data', the bytes of one stream, and returns its index. 'data' must
  /// stay valid until toDevice(). Call before toDevice().
  int32_t stage(std::string_view data);

  /// Returns the number of rows of staged stream 'index'. Valid after
  /// toDevice().
  int32_t numRows(int32_t index) const {
    return staged_[index].numRows;
  }

  /// Copies the staged streams to the device in one copy, through pinned
  /// memory filled by parallel copies, and parses their encoding headers there
  /// (--blob_device_parse). Waits for the parse. If a stream has an encoding
  /// that the device does not parse, all streams are parsed on the host and
  /// copied with their descriptors. Call only once.
  void toDevice(Stream& stream);

  /// Adds a decode of rows [first, first + count) of staged stream 'index' to
  /// 'result', a device array of 'kind', INTEGER or BIGINT. Call after
  /// toDevice().
  void
  add(int32_t index, int32_t first, int32_t count, TypeKind kind, void* result);

  /// Launches the decodes added since the last launch on 'stream'. The
  /// results are ready when 'stream' is. The ops are made on the device from
  /// a template per distinct encoding, so the host work is per range and
  /// stream, not per op. The decode kernel covers the signatures in
  /// 'signatures' if given, else all signatures launched in the process, and
  /// sets 'signatures' to its own. Decoders that launch the same mix of
  /// encodings in parallel pass the same signatures to get the same kernel.
  void launch(
      Stream& stream,
      std::vector<DecodeSignature>* signatures = nullptr);

  /// Adds the signatures of the ops of the next launch to 'signatures'.
  void addSignatures(std::vector<DecodeSignature>& signatures) const;

  /// The signatures of all launches in the process, and adding to them.
  static std::vector<DecodeSignature> knownSignatures();
  static void recordSignatures(const std::vector<DecodeSignature>& signatures);

  /// Totals of all decoders in the process.
  struct Stats {
    int64_t stagedStreams{0};
    int64_t ranges{0};
    int64_t prepareOps{0};
    int64_t launches{0};
    int64_t ops{0};
    // Distinct accessor lists of the decode and prepare ops.
    int64_t distinctAccessors{0};
    // Encoding nodes of the staged streams, prepare function texts made and
    // bytes staged in pinned memory for the device.
    int64_t nodes{0};
    int64_t prepareFunctions{0};
    int64_t stagedBytes{0};
    // Host nanoseconds in stage(), toDevice(), add() and launch().
    int64_t stageNanos{0};
    int64_t toDeviceNanos{0};
    int64_t addNanos{0};
    int64_t launchNanos{0};
    // Streams parsed on the device, streams parsed on the host because their
    // shape was new or for a fallback, toDevice() calls that fell back to the
    // host parse, and distinct shapes.
    int64_t deviceParsedStreams{0};
    int64_t hostParsedStreams{0};
    int64_t deviceParseFallbacks{0};
    int64_t shapes{0};
  };

  static Stats stats();

 private:
  // One staged stream.
  struct StagedStream {
    // The serialized stream given to stage().
    std::string_view data;
    int32_t numRows{0};
    // Offset of the stream bytes, followed by its decompressed payloads.
    int64_t dataOffset{0};
    // Offset of the chunk, followed by the nodes.
    int64_t descriptorOffset{0};
    // Offset of the aux data of the prepare ops in the aux buffer.
    int64_t auxOffset{0};
    // Id of the accessors of the encodings in 'programs_'.
    int32_t accessorsId{0};
  };

  // Makes the destructor wait for the work enqueued on 'stream' so far.
  void recordEnqueued(Stream& stream);

  // The decode op accessors of a shape of encoding tree and its prepare ops in
  // 'prepares_'.
  struct DecoderShape {
    int32_t accessorsId;
    int32_t firstPrepare;
    int32_t numPrepare;
  };

  // Returns the index of the op template of 'step' for an encoding with the
  // accessor list 'accessorsId'.
  int32_t templateFor(DecodeStep step, int32_t accessorsId);

  // Copies the streams to the device and parses them there. Returns false
  // without setting up the streams if a stream is not supported.
  bool toDeviceParsed(Stream& stream);

  // Parses the streams on the host and copies them and their descriptors to
  // the device.
  void toDeviceHostParsed(Stream& stream);

  // Returns the shape of the stream 'index', parsed on the device with
  // 'header', for this decoder.
  const DecoderShape& shapeOf(
      int32_t index,
      const nimble_header::ParsedHeader& header);

  // Copies the stream descriptors and prepare refs to the device.
  void uploadStreams(Stream& stream);

  // Checks the nodes parsed on the device against a host parse of each
  // stream.
  void checkDeviceParse(
      const std::vector<blob::ParseSlot>& slots,
      Stream& stream) const;

  // Copies the bytes of staged stream 'index', and its payloads if the host
  // decompressed them, to its place in 'destination'
  // and zeros the padding.
  void copyStream(int32_t index, char* destination) const;

  // Copies the stream bytes to 'destination' in shards of about
  // FLAGS_staging_bytes_per_thread bytes on the copy executor.
  void copyStreams(char* destination) const;

  // For parsing on the host.
  memory::MemoryPool& pool_;
  // The arenas of the device and pinned buffers below. They outlive 'this'.
  GpuArena& deviceArena_;
  GpuArena& pinnedArena_;
  // The streams added with stage(), by index.
  std::vector<StagedStream> staged_;
  // The streams parsed on the host, 1:1 to 'staged_'. Empty if the device
  // parsed them.
  std::vector<EncodedStream> hostParsed_;
  // Read by the copy to the device until it is done.
  WaveBufferPtr pinned_;
  // The streams and their descriptors on the device.
  WaveBufferPtr data_;
  // The aux data that the prepare ops write on the device.
  WaveBufferPtr aux_;
  // Op templates, with the addresses and rows of a range left to the device.
  std::vector<GpuDecode> templates_;
  folly::F14FastMap<int64_t, int32_t> templateIds_;
  // The descriptors of the staged streams and their prepare ops, on the host
  // and the device.
  std::vector<blob::StreamDesc> streams_;
  folly::F14FastMap<uint64_t, DecoderShape> shapes_;
  std::vector<blob::PrepareRef> prepares_;
  WaveBufferPtr deviceStreams_;
  WaveBufferPtr devicePrepares_;
  // The ranges added since the last launch.
  std::vector<blob::RangeDesc> ranges_;
  // Live until the launches are done.
  std::vector<WaveBufferPtr> launchBuffers_;
  // Recorded after each copy and launch that uses the buffers above.
  std::vector<std::unique_ptr<Event>> enqueued_;
};

} // namespace facebook::velox::wave
