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

#include <chrono>
#include <cstdint>
#include <vector>

#include <cuda_runtime_api.h>

#include "velox/experimental/openzl/BatchCopy.h"
#include "velox/experimental/openzl/GpuDecompressor.h"
#include "velox/experimental/openzl/ZstdFrame.h"
#include "velox/experimental/wave/common/GpuArena.h"

/// Host side of preparing the data of a stripe on the device: the copy to the
/// device, the kernels that find the compressed parts, their decompression and
/// the copies that place the other bytes. The Nimble and Parquet readers share
/// it.
namespace facebook::velox::wave {

/// What happens to the copy of the stripe on the device after its compressed
/// parts are decompressed.
enum class DeviceStripePolicy {
  /// Nothing is compressed. The streams are read from the copy.
  kUncompressed,
  /// The compressed parts are a small fraction of the stripe. The copy is
  /// kept and the decompressed parts are in another buffer.
  kKeepCopy,
  /// The compressed parts are a large fraction of the stripe. The bytes
  /// outside them are copied to a smaller buffer and the copy is freed.
  kCompact,
};

/// Throws if 'error' is not cudaSuccess. 'what' names the call.
void checkCuda(cudaError_t error, const char* what);

/// Microseconds from 'start' to now.
int64_t microsSince(std::chrono::steady_clock::time_point start);

/// Device memory for stripes copied to the device and their decompressed
/// parts.
GpuArena& deviceStripeArena();

/// Pinned host memory that the device addresses, so that kernels read their
/// arguments and write their results for the host without a copy.
class MappedBuffer {
 public:
  MappedBuffer() = default;

  MappedBuffer(const MappedBuffer&) = delete;
  MappedBuffer& operator=(const MappedBuffer&) = delete;

  ~MappedBuffer();

  /// Makes the buffer at least 'size' bytes. Discards the contents.
  void ensure(size_t size);

  template <typename T = char>
  T* host(size_t offset) const {
    return reinterpret_cast<T*>(host_ + offset);
  }

  template <typename T = char>
  T* device(size_t offset) const {
    return reinterpret_cast<T*>(device_ + offset);
  }

 private:
  char* host_{nullptr};
  char* device_{nullptr};
  size_t capacity_{0};
};

/// The CUDA stream, the OpenZL decompressor and the mapped buffers of a thread
/// that prepares stripes on the device.
struct DeviceThreadContext {
  DeviceThreadContext();

  ~DeviceThreadContext();

  cudaStream_t stream{};
  /// Mark the start and end of the copy to the device and the end of the
  /// walk.
  cudaEvent_t started{};
  cudaEvent_t copied{};
  cudaEvent_t walked{};
  openzl::GpuDecompressor decompressor;
  /// The arguments and results of the walk of a stripe.
  MappedBuffer walk;
  /// The zstd frames, their statuses and the copies.
  MappedBuffer descriptors;
  /// The arguments and results of the kernels that run after decompression,
  /// e.g. the checks of Parquet pages.
  MappedBuffer checks;
};

/// Returns the DeviceThreadContext of the calling thread.
DeviceThreadContext& deviceThreadContext();

/// Bytes of 'numFrames' zstd frames and their statuses at the start of
/// DeviceThreadContext::descriptors.
size_t zstdDescriptorBytes(size_t numFrames);

/// Enqueues the decode of 'frames', whose descriptors go to the start of the
/// descriptor buffer, which has zstdDescriptorBytes(). Returns the statuses,
/// in mapped memory, valid after the stream is synchronized. 'temporaries'
/// gets the scratch memory, which must stay allocated until then.
const openzl::ZstdFrameStatus* decodeZstd(
    DeviceThreadContext& context,
    const std::vector<openzl::ZstdFrame>& frames,
    std::vector<WaveBufferPtr>& temporaries);

/// Enqueues the copies of 'pieces'. Puts them in the descriptor buffer from
/// 'offset', after the zstd frames.
void batchCopy(
    DeviceThreadContext& context,
    const std::vector<openzl::BatchCopyPiece>& pieces,
    size_t offset);

/// Adds the copy of 'size' bytes to 'pieces', split at kBatchCopyPieceBytes.
void addCopy(
    char* destination,
    const char* source,
    int64_t size,
    std::vector<openzl::BatchCopyPiece>& pieces);

} // namespace facebook::velox::wave
