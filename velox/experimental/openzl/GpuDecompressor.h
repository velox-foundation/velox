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

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>

// OpenZL's decompression context, ZL_DCtx.
struct ZL_DCtx_s;

namespace facebook::velox::openzl {

/// One compressed OpenZL frame and the place of its output.
struct GpuFrame {
  /// The frame in device memory.
  const void* src_d{nullptr};
  /// A host copy of the frame, or null. Frames that the GPU path does not
  /// decode are decoded on the CPU, from this copy or else from a copy of
  /// src_d.
  const void* src_h{nullptr};
  size_t srcSize{0};
  /// Device memory for the decompressed bytes.
  void* dst_d{nullptr};
  size_t dstCapacity{0};
};

/// Device memory for the temporary buffers of a GpuDecompressor. Both calls
/// are in the order of @p stream: memory that is freed may be reused by
/// work that comes later on the stream.
class GpuDecompressorMemory {
 public:
  virtual ~GpuDecompressorMemory() = default;

  virtual void* allocate(size_t bytes, cudaStream_t stream) = 0;

  virtual void free(void* ptr, size_t bytes, cudaStream_t stream) = 0;
};

/// Counts over the life of a GpuDecompressor.
struct GpuDecompressorStats {
  uint64_t calls{0};
  /// Frames decoded on the GPU.
  uint64_t gpuFrames{0};
  /// Frames decoded on the CPU, because the GPU path does not decode their
  /// codecs or graph.
  uint64_t cpuFrames{0};
  /// Distinct frame shapes (codec graphs) seen, and those the GPU path
  /// decodes.
  uint64_t shapes{0};
  uint64_t gpuShapes{0};
  /// Calls that ran the setup kernels twice because they met new shapes.
  uint64_t setupRetries{0};

  /// Frames decoded on the CPU, by the reason the GPU path does not take
  /// them.
  std::map<std::string, uint64_t> cpuFramesByReason;
};

/// Decodes batches of OpenZL frames on the GPU.
///
/// The GPU path takes frames with one chunk and one output whose codecs are
/// zstd, field_lz, fse and huffman (deprecated and v2), fse_ncount,
/// flatpack, splitn, quantize, transpose_split, delta_int, tokenize,
/// bitpack, range_pack, constant and the little-endian conversions. That
/// covers the frames that Nimble writes with OpenZL. Other frames are
/// decoded with OpenZL on the CPU and copied to their destination.
///
/// A frame's shape is its codec graph. The host builds a decode program for
/// each new shape from the frame header and keeps it for later calls; the
/// frames of a call are parsed, sized and placed by kernels. Once shapes are
/// cached, setup takes one host round trip. Batches that use GPU zstd also wait
/// for its decode statuses.
///
/// Not thread safe: use one per thread, or serialize the calls.
class GpuDecompressor {
 public:
  struct Options {
    /// Provides the temporary device buffers; null uses cudaMallocAsync.
    std::shared_ptr<GpuDecompressorMemory> memory;

    /// Prepares the OpenZL context of the CPU path once, for example to
    /// register custom codecs. Null leaves it as created.
    std::function<void(ZL_DCtx_s*)> configureCpuContext;
  };

  explicit GpuDecompressor(Options options = {});

  ~GpuDecompressor();

  GpuDecompressor(const GpuDecompressor&) = delete;
  GpuDecompressor& operator=(const GpuDecompressor&) = delete;
  GpuDecompressor(GpuDecompressor&&) = delete;
  GpuDecompressor& operator=(GpuDecompressor&&) = delete;

  /// Enqueues the decode of @p frames on @p stream and returns the size of
  /// each frame's output in @p sizes, which has one entry per frame. The
  /// outputs are complete when @p stream reaches the end of the work. Waits
  /// for setup and for the GPU zstd decode when used. Throws if a frame is
  /// corrupt or its output does not fit its destination.
  void decompress(
      std::span<const GpuFrame> frames,
      std::span<size_t> sizes,
      cudaStream_t stream);

  const GpuDecompressorStats& stats() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace facebook::velox::openzl
