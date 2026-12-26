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

#include "velox/experimental/wave/dwio/DeviceDecompression.h"

#include <algorithm>
#include <cstring>
#include <memory>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/experimental/openzl/ZstdDecode.h"
#include "velox/experimental/wave/common/Cuda.h"

namespace facebook::velox::wave {

void checkCuda(cudaError_t error, const char* what) {
  VELOX_CHECK_EQ(
      static_cast<int32_t>(error),
      static_cast<int32_t>(cudaSuccess),
      "CUDA error in {}: {}",
      what,
      cudaGetErrorString(error));
}

int64_t microsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - start)
      .count();
}

GpuArena& deviceStripeArena() {
  static std::unique_ptr<GpuArena> arena = std::make_unique<GpuArena>(
      1UL << 30, getAllocator(getDevice()), 2UL << 30);
  return *arena;
}

MappedBuffer::~MappedBuffer() {
  if (host_ != nullptr) {
    freeHostMapped(host_);
  }
}

void MappedBuffer::ensure(size_t size) {
  if (size <= capacity_) {
    return;
  }
  if (host_ != nullptr) {
    freeHostMapped(host_);
  }
  capacity_ = std::max(size, 2 * capacity_);
  void* device = nullptr;
  host_ = static_cast<char*>(allocateHostMapped(capacity_, &device));
  device_ = static_cast<char*>(device);
}

DeviceThreadContext::DeviceThreadContext() {
  setDevice(getDevice());
  checkCuda(
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
      "cudaStreamCreateWithFlags");
  checkCuda(cudaEventCreate(&started), "cudaEventCreate");
  checkCuda(cudaEventCreate(&copied), "cudaEventCreate");
  checkCuda(cudaEventCreate(&walked), "cudaEventCreate");
}

DeviceThreadContext::~DeviceThreadContext() {
  cudaEventDestroy(started);
  cudaEventDestroy(copied);
  cudaEventDestroy(walked);
  cudaStreamDestroy(stream);
}

DeviceThreadContext& deviceThreadContext() {
  thread_local std::unique_ptr<DeviceThreadContext> context =
      std::make_unique<DeviceThreadContext>();
  return *context;
}

size_t zstdDescriptorBytes(size_t numFrames) {
  return numFrames == 0
      ? 0
      : bits::roundUp(
            bits::roundUp(
                sizeof(openzl::ZstdFrame) * numFrames, sizeof(int64_t)) +
                sizeof(openzl::ZstdFrameStatus) * numFrames,
            sizeof(int64_t));
}

const openzl::ZstdFrameStatus* decodeZstd(
    DeviceThreadContext& context,
    const std::vector<openzl::ZstdFrame>& frames,
    std::vector<WaveBufferPtr>& temporaries) {
  if (frames.empty()) {
    return nullptr;
  }
  size_t maxSize = 0;
  size_t totalSize = 0;
  for (const auto& frame : frames) {
    maxSize = std::max(maxSize, frame.dstSize);
    totalSize += frame.dstSize;
  }
  const size_t framesBytes = sizeof(openzl::ZstdFrame) * frames.size();
  const size_t statusesOffset = bits::roundUp(framesBytes, sizeof(int64_t));
  memcpy(context.descriptors.host(0), frames.data(), framesBytes);
  const size_t scratchBytes =
      openzl::zstdDecodeScratchBytes(frames.size(), totalSize);
  auto scratch = deviceStripeArena().allocate<char>(
      scratchBytes + openzl::kZstdScratchAlignment);
  auto* aligned = reinterpret_cast<char*>(bits::roundUp(
      reinterpret_cast<uintptr_t>(scratch->as<char>()),
      openzl::kZstdScratchAlignment));
  temporaries.push_back(std::move(scratch));
  checkCuda(
      openzl::decodeZstdFrames(
          context.descriptors.device<openzl::ZstdFrame>(0),
          frames.size(),
          maxSize,
          totalSize,
          context.descriptors.device<openzl::ZstdFrameStatus>(statusesOffset),
          aligned,
          scratchBytes,
          context.stream),
      "decodeZstdFrames");
  return context.descriptors.host<openzl::ZstdFrameStatus>(statusesOffset);
}

void batchCopy(
    DeviceThreadContext& context,
    const std::vector<openzl::BatchCopyPiece>& pieces,
    size_t offset) {
  if (pieces.empty()) {
    return;
  }
  memcpy(
      context.descriptors.host(offset),
      pieces.data(),
      sizeof(openzl::BatchCopyPiece) * pieces.size());
  checkCuda(
      openzl::launchBatchCopy(
          context.descriptors.device<openzl::BatchCopyPiece>(offset),
          pieces.size(),
          context.stream),
      "launchBatchCopy");
}

void addCopy(
    char* destination,
    const char* source,
    int64_t size,
    std::vector<openzl::BatchCopyPiece>& pieces) {
  for (int64_t done = 0; done < size; done += openzl::kBatchCopyPieceBytes) {
    pieces.push_back(
        {reinterpret_cast<std::byte*>(destination + done),
         reinterpret_cast<const std::byte*>(source + done),
         static_cast<uint64_t>(
             std::min<int64_t>(openzl::kBatchCopyPieceBytes, size - done))});
  }
}

} // namespace facebook::velox::wave
