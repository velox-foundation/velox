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

#include "velox/experimental/wave/common/GpuArena.h"
#include <cuda_runtime.h> // @manual
#include <folly/Random.h>
#include <gflags/gflags.h>
#include <gtest/gtest.h>
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/experimental/wave/common/ResultStaging.h"

DECLARE_int32(wave_random_fill);

using namespace facebook::velox;
using namespace facebook::velox::wave;

class TestingGpuAllocator : public GpuAllocator {
 public:
  void* allocate(size_t bytes) override {
    return malloc(bytes);
  }

  void free(void* ptr, size_t /*size*/) override {
    ::free(ptr);
  }
};

class GpuArenaTest : public testing::Test {
 public:
  // 32 MB arena space
  static constexpr uint64_t kArenaCapacityBytes = 1l << 25;

 protected:
  void SetUp() override {
    rng_.seed(1);
    allocator_ = std::make_unique<TestingGpuAllocator>();
  }

  void* allocateAndPad(GpuSlab* arena, uint64_t bytes) {
    void* buffer = arena->allocate(bytes);
    memset(buffer, 0xff, bytes);
    return buffer;
  }

  void unpadAndFree(GpuSlab* arena, void* buffer, uint64_t bytes) {
    memset(buffer, 0x00, bytes);
    arena->free(buffer, bytes);
  }

  uint64_t randomPowTwo(uint64_t lowerBound, uint64_t upperBound) {
    lowerBound = bits::nextPowerOfTwo(lowerBound);
    auto attemptedUpperBound = bits::nextPowerOfTwo(upperBound);
    upperBound = attemptedUpperBound == upperBound ? upperBound
                                                   : attemptedUpperBound / 2;
    uint64_t moveSteps;
    if (lowerBound == 0) {
      uint64_t one = 1;
      moveSteps =
          (folly::Random::rand64(
               bits::countLeadingZeros(one) + 1 -
                   bits::countLeadingZeros(upperBound),
               rng_) +
           1);
      return moveSteps == 0 ? 0 : (1l << (moveSteps - 1));
    }
    moveSteps =
        (folly::Random::rand64(
             bits::countLeadingZeros(lowerBound) -
                 bits::countLeadingZeros(upperBound),
             rng_) +
         1);
    return lowerBound << moveSteps;
  }

  folly::Random::DefaultGenerator rng_;
  std::unique_ptr<TestingGpuAllocator> allocator_;
};

TEST_F(GpuArenaTest, slab) {
  // 0 Byte lower bound for revealing edge cases.
  const uint64_t kAllocLowerBound = 0;

  // 1 KB upper bound
  const uint64_t kAllocUpperBound = 1l << 10;
  std::unique_ptr<GpuSlab> arena = std::make_unique<GpuSlab>(
      allocator_->allocate(kArenaCapacityBytes),
      kArenaCapacityBytes,
      allocator_.get());
  memset(arena->address(), 0x00, kArenaCapacityBytes);

  std::unordered_map<uint64_t, uint64_t> allocations;

  // First phase allocate only
  for (size_t i = 0; i < 1000; i++) {
    auto bytes = randomPowTwo(kAllocLowerBound, kAllocUpperBound);
    allocations.emplace(
        reinterpret_cast<uint64_t>(allocateAndPad(arena.get(), bytes)), bytes);
  }
  EXPECT_TRUE(arena->checkConsistency());

  // Second phase alloc and free called in an interleaving way
  for (size_t i = 0; i < 10000; i++) {
    auto bytes = randomPowTwo(kAllocLowerBound, kAllocUpperBound);
    allocations.emplace(
        reinterpret_cast<uint64_t>(allocateAndPad(arena.get(), bytes)), bytes);

    auto itrToFree = allocations.begin();
    auto bytesFree = itrToFree->second;
    unpadAndFree(
        arena.get(), reinterpret_cast<void*>(itrToFree->first), bytesFree);
    allocations.erase(itrToFree);
  }
  EXPECT_TRUE(arena->checkConsistency());

  // Third phase free only
  auto itr = allocations.begin();
  while (itr != allocations.end()) {
    auto bytes = itr->second;
    unpadAndFree(arena.get(), reinterpret_cast<void*>(itr->first), bytes);
    itr++;
  }
  EXPECT_TRUE(arena->checkConsistency());
}

TEST_F(GpuArenaTest, slabMergesFreeBlocks) {
  constexpr int64_t kBytes = 1024;
  GpuSlab slab(
      allocator_->allocate(kArenaCapacityBytes),
      kArenaCapacityBytes,
      allocator_.get());
  // Repeated, so that the free blocks also use the nodes of removed ones.
  for (auto i = 0; i < 3; ++i) {
    std::vector<void*> blocks;
    blocks.reserve(6);
    for (auto j = 0; j < 6; ++j) {
      blocks.push_back(slab.allocate(kBytes));
    }
    EXPECT_EQ(slab.freeList().size(), 1);
    // No free neighbor.
    slab.free(blocks[1], kBytes);
    slab.free(blocks[3], kBytes);
    EXPECT_EQ(slab.freeList().size(), 3);
    EXPECT_TRUE(slab.checkConsistency());
    VELOX_ASSERT_THROW(slab.free(blocks[1], kBytes), "already freed");
    // The next one is free.
    slab.free(blocks[0], kBytes);
    EXPECT_EQ(slab.freeList().size(), 3);
    EXPECT_EQ(slab.freeLookup().begin()->first, kBytes);
    // Both are free.
    slab.free(blocks[2], kBytes);
    EXPECT_EQ(slab.freeList().size(), 2);
    EXPECT_EQ(slab.freeLookup().begin()->first, 4 * kBytes);
    EXPECT_TRUE(slab.checkConsistency());
    // The smallest block that fits is split.
    EXPECT_EQ(slab.allocate(2 * kBytes), blocks[0]);
    slab.free(blocks[0], 2 * kBytes);
    // The previous one is free, then both.
    slab.free(blocks[4], kBytes);
    EXPECT_EQ(slab.freeList().size(), 2);
    slab.free(blocks[5], kBytes);
    EXPECT_EQ(slab.freeList().size(), 1);
    EXPECT_TRUE(slab.checkConsistency());
    EXPECT_TRUE(slab.empty());
  }
}

TEST_F(GpuArenaTest, buffers) {
  auto arena = std::make_unique<GpuArena>(1 << 20, allocator_.get());
  std::vector<WaveBufferPtr> buffers;
  for (auto i = 0; i < 5000; ++i) {
    buffers.push_back(arena->allocate<char>(1024));
  }
  EXPECT_EQ(5, arena->slabs().size());
  // We clear some of the first allocated buffers.
  buffers.erase(buffers.begin(), buffers.begin() + 2300);
  EXPECT_EQ(3, arena->slabs().size());
  // Allocate some more. Check that slabs  with unuused capacity get used before
  // making new ones.
  for (auto i = 0; i < 100; ++i) {
    buffers.push_back(arena->allocate<char>(1024));
  }
  EXPECT_EQ(3, arena->slabs().size());
  for (auto i = 0; i < 500; ++i) {
    buffers.push_back(arena->allocate<char>(1024));
  }
  EXPECT_EQ(4, arena->slabs().size());

  // We clear all and expect one arena to be left at the end.
  buffers.clear();
  EXPECT_EQ(1, arena->slabs().size());
}

// A request larger than the nominal slab size gets a slab sized to it. That
// slab stays the current one after its buffer goes, so later allocations are
// served from it, and the ones past the nominal size have to be freeable.
TEST_F(GpuArenaTest, oversizedSlabServesLaterAllocations) {
  constexpr uint64_t kNominal = 1 << 20;
  auto arena = std::make_unique<GpuArena>(kNominal, allocator_.get());

  auto oversized = arena->allocate<char>(4 * kNominal);
  EXPECT_EQ(2, arena->slabs().size());
  oversized = nullptr;

  // Both land in the oversized slab; only the second starts past kNominal.
  auto first = arena->allocate<char>(kNominal);
  auto second = arena->allocate<char>(kNominal);
  EXPECT_EQ(2, arena->slabs().size());

  second = nullptr;
  first = nullptr;
}

// Overwriting a small device buffer must not leave a CUDA error for the next
// launch to report.
TEST_F(GpuArenaTest, randomFillOfSmallBuffers) {
  gflags::FlagSaver saver;
  FLAGS_wave_random_fill = 1;
  GpuArena arena(1 << 20, getDeviceAllocator(getDevice()));
  for (const auto bytes : {1, 8, 100, 256, 10'000}) {
    auto buffer = arena.allocateBytes(bytes);
    EXPECT_NE(buffer, nullptr);
    buffer = nullptr;
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << bytes;
  }
}

TEST_F(GpuArenaTest, cachingAllocator) {
  // Counts the bytes that are allocated from a caching allocator.
  class CachingAllocator : public GpuAllocator {
   public:
    explicit CachingAllocator(GpuAllocator* base) : base_(base) {}

    void* allocate(size_t bytes) override {
      allocated += bytes;
      return base_->allocate(bytes);
    }

    void free(void* ptr, size_t bytes) override {
      allocated -= bytes;
      base_->free(ptr, bytes);
    }

    bool isDevice() const override {
      return true;
    }

    bool isCaching() const override {
      return true;
    }

    size_t allocated{0};

   private:
    GpuAllocator* const base_;
  };

  auto* const original = getDeviceAllocator(getDevice());
  CachingAllocator allocator(original);
  setDeviceAllocator(&allocator);
  EXPECT_EQ(getDeviceAllocator(getDevice()), &allocator);
  setDeviceAllocator(nullptr);
  EXPECT_EQ(getDeviceAllocator(getDevice()), original);
  {
    // Each buffer is an allocation of its own, the arena keeps nothing.
    GpuArena arena(1 << 20, &allocator, 10 << 20);
    EXPECT_EQ(allocator.allocated, 0);
    std::vector<WaveBufferPtr> buffers;
    size_t live = 0;
    for (const size_t bytes : {0, 100, 40'000, 1 << 20, 3 << 20}) {
      buffers.push_back(arena.allocateBytes(bytes));
      ASSERT_NE(buffers.back()->as<char>(), nullptr);
      EXPECT_EQ(buffers.back()->capacity(), bytes);
      live += std::max<size_t>(bytes, 16);
      EXPECT_LE(live, allocator.allocated);
      EXPECT_LE(allocator.allocated, live + 8 * buffers.size());
      EXPECT_EQ(arena.retainedSize(), allocator.allocated);
    }
    EXPECT_TRUE(arena.slabs().empty());
    EXPECT_EQ(arena.numAllocations(), 5);
    EXPECT_EQ(arena.checkBuffers().numBuffers, 5);
    const auto max = arena.retainedSize();
    // A buffer that uses less than its capacity is freed whole.
    buffers.back()->setSize(10);
    buffers.pop_back();
    EXPECT_LE(allocator.allocated, live - (3 << 20) + 8 * buffers.size());
    EXPECT_EQ(arena.retainedSize(), allocator.allocated);
    EXPECT_EQ(arena.maxCapacity(), max);
    buffers.clear();
    EXPECT_EQ(arena.retainedSize(), 0);
    EXPECT_EQ(allocator.allocated, 0);
  }
  EXPECT_EQ(allocator.allocated, 0);
}

// The host buffer of launch parameters is larger than asked for. Only the bytes
// asked for go to the device buffer, which may have no room for more.
TEST_F(GpuArenaTest, launchParamsTransfer) {
  class ExactAllocator : public GpuAllocator {
   public:
    void* allocate(size_t bytes) override {
      return getDeviceAllocator(getDevice())->allocate(bytes);
    }

    void free(void* ptr, size_t bytes) override {
      getDeviceAllocator(getDevice())->free(ptr, bytes);
    }

    bool isDevice() const override {
      return true;
    }

    bool isCaching() const override {
      return true;
    }
  };

  constexpr int32_t kBytes = 1'640;
  constexpr int32_t kAfter = 1'000;
  ExactAllocator allocator;
  GpuArena arena(1 << 20, &allocator);
  LaunchParams params(arena);
  auto [host, device] = params.setup(kBytes);
  memset(host, 1, params.host->size());
  // The device buffer is replaced by one with memory of another use after it.
  auto memory = arena.allocate<char>(kBytes + kAfter);
  Stream stream;
  stream.memset(memory->as<char>(), 2, kBytes + kAfter);
  params.device = WaveBufferView<WaveBufferPtr>::create(
      memory->as<uint8_t>(), kBytes, memory);
  params.transfer(stream);
  std::string result(kBytes + kAfter, 0);
  stream.deviceToHostAsync(result.data(), memory->as<char>(), kBytes + kAfter);
  stream.wait();
  EXPECT_TRUE(result == std::string(kBytes, 1) + std::string(kAfter, 2));
}

TEST_F(GpuArenaTest, views) {
  auto arena = std::make_unique<GpuArena>(1 << 20, allocator_.get());
  WaveBufferPtr buffer = arena->allocate<char>(1024);
  EXPECT_EQ(1, buffer->refCount());
  WaveBufferPtr view = WaveBufferView<WaveBufferPtr>::create(
      buffer->as<uint8_t>() + 10, 10, buffer);
  EXPECT_EQ(2, buffer->refCount());
  EXPECT_EQ(1, view->refCount());
  auto view2 = view;
  EXPECT_EQ(2, buffer->refCount());
  EXPECT_EQ(2, view->refCount());
  auto raw = buffer.get();
  buffer = nullptr;
  EXPECT_EQ(1, raw->refCount());
  view = nullptr;
  view2 = nullptr;
  // This is reference to freed but the header is still in the arena.
  EXPECT_EQ(0, raw->refCount());
}
