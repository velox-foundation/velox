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

#if VELOX_WAVE_ALLOC_SITES
#include <execinfo.h>
#include <folly/Demangle.h>
#include <folly/debugging/symbolizer/Symbolizer.h>
#endif
#include <map>
#include <sstream>
#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/SuccinctPrinter.h"
#include "velox/experimental/wave/common/Exception.h"

DEFINE_bool(
    wave_buffer_end_guard,
    false,
    "Use buffer  end guard to detect overruns");

DEFINE_int32(
    wave_random_fill,
    0,
    "If non-0 initialize allocated and freed from this seed");

namespace facebook::velox::wave {

uint64_t GpuSlab::roundBytes(uint64_t bytes) {
  if (FLAGS_wave_buffer_end_guard) {
    bytes += sizeof(int64_t);
  }
  if (bytes > 32 << 10) {
    return bits::roundUp(bytes, 32 << 10);
  } else {
    return bits::nextPowerOfTwo(std::max<int64_t>(16, bytes));
  }
}

GpuSlab::GpuSlab(void* ptr, size_t capacityBytes, GpuAllocator* allocator)
    : address_(reinterpret_cast<uint8_t*>(ptr)),
      byteSize_(capacityBytes),
      allocator_(allocator) {
  addFreeBlock(reinterpret_cast<uint64_t>(address_), byteSize_);
  freeBytes_ = byteSize_;
}

GpuSlab::~GpuSlab() {
  allocator_->free(address_, byteSize_);
}

void* GpuSlab::allocate(uint64_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  bytes = roundBytes(bytes);

  // The smallest free block that can give this many bytes.
  auto lookupItr = freeLookup_.lower_bound({bytes, 0});
  if (lookupItr == freeLookup_.end()) {
    VELOX_WAVE_LOG_EVERY_MS(WARNING, 1000)
        << "Cannot find a free block that is large enough to allocate " << bytes
        << " bytes. Current arena freeBytes " << freeBytes_ << " & lookup table"
        << freeLookupStr();
    return nullptr;
  }

  freeBytes_ -= bytes;
  const auto [curFreeBytes, address] = *lookupItr;
  auto block = freeList_.find(address);
  if (curFreeBytes == bytes) {
    removeFreeBlock(block);
  } else {
    changeFreeBlock(block, address + bytes, curFreeBytes - bytes);
  }
  return reinterpret_cast<void*>(address); // NOLINT(performance-no-int-to-ptr)
}

void GpuSlab::free(void* address, uint64_t bytes) {
  if (address == nullptr || bytes == 0) {
    return;
  }
  bytes = roundBytes(bytes);

  const auto curAddr = reinterpret_cast<uint64_t>(address);
  const auto next = freeList_.lower_bound(curAddr);
  bool mergeNext = false;
  if (next != freeList_.end()) {
    VELOX_CHECK_NE(
        next->first,
        curAddr,
        "Trying to free a memory space that is already freed. Already in free list address {} size {}. Attempted to free address {} size {}",
        next->first,
        next->second,
        curAddr,
        bytes);
    VELOX_CHECK_LE(
        curAddr + bytes,
        next->first,
        "New free node (addr:{} size:{}) overlaps with next free node (addr:{} size:{}) in free list",
        curAddr,
        bytes,
        next->first,
        next->second);
    mergeNext = curAddr + bytes == next->first;
  }
  auto prev = freeList_.end();
  bool mergePrev = false;
  if (next != freeList_.begin()) {
    prev = std::prev(next);
    VELOX_CHECK_LE(
        prev->first + prev->second,
        curAddr,
        "New free node (addr:{} size:{}) overlaps with previous free node (addr:{} size:{}) in free list",
        curAddr,
        bytes,
        prev->first,
        prev->second);
    mergePrev = prev->first + prev->second == curAddr;
  }

  freeBytes_ += bytes;
  if (mergePrev) {
    auto newFreeSize = prev->second + bytes;
    if (mergeNext) {
      newFreeSize += next->second;
      removeFreeBlock(next);
    }
    changeFreeBlock(prev, prev->first, newFreeSize);
  } else if (mergeNext) {
    changeFreeBlock(next, curAddr, bytes + next->second);
  } else {
    addFreeBlock(curAddr, bytes);
  }
}

void GpuSlab::addFreeBlock(uint64_t address, uint64_t bytes) {
  if (spareNodes_.empty()) {
    freeList_.emplace(address, bytes);
    freeLookup_.emplace(bytes, address);
    return;
  }
  auto [listNode, lookupNode] = std::move(spareNodes_.back());
  spareNodes_.pop_back();
  listNode.key() = address;
  listNode.mapped() = bytes;
  freeList_.insert(std::move(listNode));
  lookupNode.value() = {bytes, address};
  freeLookup_.insert(std::move(lookupNode));
}

void GpuSlab::removeFreeBlock(FreeList::iterator block) {
  auto lookupNode = freeLookup_.extract({block->second, block->first});
  auto listNode = freeList_.extract(block);
  if (spareNodes_.size() < kMaxSpareNodes) {
    spareNodes_.emplace_back(std::move(listNode), std::move(lookupNode));
  }
}

void GpuSlab::changeFreeBlock(
    FreeList::iterator block,
    uint64_t address,
    uint64_t bytes) {
  auto lookupNode = freeLookup_.extract({block->second, block->first});
  lookupNode.value() = {bytes, address};
  freeLookup_.insert(std::move(lookupNode));
  if (address == block->first) {
    block->second = bytes;
    return;
  }
  const auto next = std::next(block);
  auto listNode = freeList_.extract(block);
  listNode.key() = address;
  listNode.mapped() = bytes;
  freeList_.insert(next, std::move(listNode));
}

bool GpuSlab::checkConsistency() const {
  uint64_t numErrors = 0;
  auto arenaEndAddress = reinterpret_cast<uint64_t>(address_) + byteSize_;
  auto iter = freeList_.begin();
  auto end = freeList_.end();
  int64_t freeListTotalBytes = 0;
  while (iter != end) {
    // Lookup list should contain the address
    if (freeLookup_.count({iter->second, iter->first}) == 0) {
      LOG(WARNING)
          << "GpuSlab::checkConsistency(): freeLookup_ out of sync: Not "
             "containing item from freeList_ {addr:"
          << iter->first << ", size:" << iter->second << "}";
      numErrors++;
    }

    // Verify current free block end
    auto blockEndAddress = iter->first + iter->second;
    if (blockEndAddress > arenaEndAddress) {
      LOG(WARNING)
          << "GpuSlab::checkConsistency(): freeList_ out of sync: Block "
             "extruding arena boundary {addr:"
          << iter->first << ", size:" << iter->second << "}";
      numErrors++;
    }

    // Verify next free block not overlapping
    auto next = std::next(iter);
    if (next != end && blockEndAddress > next->first) {
      LOG(ERROR)
          << "GpuSlab::checkConsistency(): freeList_ out of sync: Overlapping"
             " blocks {addr:"
          << iter->first << ", size:" << iter->second
          << "} {addr:" << next->first << ", size:" << next->second << "}";
      numErrors++;
    }

    freeListTotalBytes += iter->second;
    iter++;
  }

  // Check consistency of lookup list
  int64_t freeLookupTotalBytes = 0;
  for (const auto& [bytes, address] : freeLookup_) {
    freeLookupTotalBytes += static_cast<int64_t>(bytes);
  }

  // Check consistency of freeList_ and freeLookup_ in terms of bytes
  if (freeListTotalBytes != freeLookupTotalBytes ||
      freeListTotalBytes != freeBytes_) {
    LOG(WARNING)
        << "GpuSlab::checkConsistency(): free bytes out of sync: freeListTotalBytes "
        << freeListTotalBytes << " freeLookupTotalBytes "
        << freeLookupTotalBytes << " freeBytes_ " << freeBytes_;
    numErrors++;
  }

  if (numErrors) {
    LOG(ERROR) << "GpuSlab::checkConsistency(): " << numErrors << " errors";
  }
  return numErrors == 0;
}

std::string GpuSlab::freeLookupStr() {
  std::stringstream lookupStr;
  for (auto itr = freeLookup_.begin(); itr != freeLookup_.end();) {
    const auto bytes = itr->first;
    lookupStr << "\n{" << bytes << "->[";
    for (; itr != freeLookup_.end() && itr->first == bytes; ++itr) {
      lookupStr << itr->second << ", ";
    }
    lookupStr << "]}\n";
  }
  return lookupStr.str();
}

std::string GpuSlab::toString() const {
  return fmt::format(
      "GpuSlab[byteSize[{}] address[{}] freeBytes[{}] freeList[{}]]]",
      succinctBytes(byteSize_),
      reinterpret_cast<uint64_t>(address_),
      succinctBytes(freeBytes_),
      freeList_.size());
}

GpuArena::Buffers::Buffers() {
  for (auto i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
    new (&buffers[i]) Buffer();
  }
}

GpuArena::GpuArena(
    uint64_t singleArenaCapacity,
    GpuAllocator* allocator,
    uint64_t standbyCapacity)
    : singleArenaCapacity_(singleArenaCapacity),
      standbyCapacity_(standbyCapacity),
      allocator_(allocator) {
  if (allocator_->isCaching()) {
    return;
  }
  auto arena = std::make_shared<GpuSlab>(
      allocator_->allocate(singleArenaCapacity),
      singleArenaCapacity,
      allocator_);
  capacity_ += arena->byteSize();
  arenas_.emplace(reinterpret_cast<uint64_t>(arena->address()), arena);
  currentArena_ = arena;
}

WaveBufferPtr GpuArena::getBuffer(void* ptr, size_t capacity, size_t size) {
  auto result = firstFreeBuffer_;
  if (!result) {
    allBuffers_.push_back(std::make_unique<Buffers>());
    auto* buffers = allBuffers_.back().get();
    for (int32_t i = (sizeof(*buffers) / sizeof(Buffer)) - 1; i >= 0; --i) {
      buffers->buffers[i].ptr_ = firstFreeBuffer_;
      firstFreeBuffer_ = &buffers->buffers[i];
    }
    result = firstFreeBuffer_;
  }
  firstFreeBuffer_ = reinterpret_cast<Buffer*>(result->ptr_);
  new (result) Buffer();
  result->arena_ = this;
  result->ptr_ = ptr;
  result->size_ = size;
  result->capacity_ = capacity;
  if (FLAGS_wave_random_fill) {
    fillMemory(
        result->as<uint64_t>(),
        result->size() / sizeof(uint64_t),
        FLAGS_wave_random_fill,
        allocator_->isDevice());
  }
  result->setMagic();
#if VELOX_WAVE_ALLOC_SITES
  // Skips this function and allocateBytes().
  constexpr int32_t kSkip = 2;
  std::array<void*, Buffer::kSiteFrames + kSkip> frames{};
  const auto numFrames = backtrace(frames.data(), frames.size());
  for (int32_t i = kSkip; i < numFrames; ++i) {
    result->allocSite[i - kSkip] = frames[i];
  }
#endif
  return result;
}

namespace {

// The size of the allocation for a buffer of 'bytes' from a caching allocator.
uint64_t singleBufferBytes(uint64_t bytes) {
  if (FLAGS_wave_buffer_end_guard) {
    bytes += sizeof(int64_t);
  }
  return bits::roundUp(std::max<uint64_t>(bytes, 16), sizeof(int64_t));
}

} // namespace

WaveBufferPtr GpuArena::allocateSingle(uint64_t bytes) {
  const auto allocationBytes = singleBufferBytes(bytes);
  auto* ptr = allocator_->allocate(allocationBytes);
  std::lock_guard<std::mutex> l(mutex_);
  totalAllocated_ += allocationBytes;
  ++numAllocations_;
  capacity_ += allocationBytes;
  maxCapacity_ = std::max(maxCapacity_, capacity_);
  return getBuffer(ptr, bytes, allocationBytes);
}

WaveBufferPtr GpuArena::allocateBytes(uint64_t bytes) {
  if (allocator_->isCaching()) {
    return allocateSingle(bytes);
  }
  auto roundedBytes = GpuSlab::roundBytes(bytes);
  std::lock_guard<std::mutex> l(mutex_);
  totalAllocated_ += roundedBytes;
  ++numAllocations_;
  auto* result = currentArena_->allocate(roundedBytes);
  if (result != nullptr) {
    return getBuffer(result, bytes, roundedBytes);
  }
  for (auto pair : arenas_) {
    if (pair.second == currentArena_ ||
        pair.second->freeBytes() < roundedBytes) {
      continue;
    }
    result = pair.second->allocate(bytes);
    if (result) {
      currentArena_ = pair.second;
      return getBuffer(result, bytes, roundedBytes);
    }
  }

  // If first allocation fails we create a new GpuSlab for another attempt. If
  // it ever fails again then it means requested bytes is larger than a single
  // GpuSlab's capacity. No further attempts will happen.
  auto arenaBytes = std::max<uint64_t>(singleArenaCapacity_, roundedBytes);
  auto newArena = std::make_shared<GpuSlab>(
      allocator_->allocate(arenaBytes), arenaBytes, allocator_);
  arenas_.emplace(reinterpret_cast<uint64_t>(newArena->address()), newArena);
  capacity_ += newArena->byteSize();
  if (capacity_ > maxCapacity_) {
    maxCapacity_ = capacity_;
  }
  currentArena_ = newArena;
  result = currentArena_->allocate(bytes);
  if (result) {
    return getBuffer(result, bytes, roundedBytes);
  }
  VELOX_FAIL("Failed to allocate {} bytes of universal address space", bytes);
}

void GpuArena::free(Buffer* buffer) {
  const uint64_t addressU64 = reinterpret_cast<uint64_t>(buffer->ptr_);
  VELOX_CHECK_EQ(0, buffer->referenceCount_);
  VELOX_CHECK_EQ(0, buffer->pinCount_);
  if (FLAGS_wave_random_fill) {
    fillMemory(
        buffer->as<uint64_t>(),
        buffer->size() / sizeof(uint64_t),
        FLAGS_wave_random_fill + 0xdd,
        allocator_->isDevice());
  }
  if (allocator_->isCaching()) {
    const auto allocationBytes = singleBufferBytes(buffer->capacity_);
    allocator_->free(buffer->ptr_, allocationBytes);
    std::lock_guard<std::mutex> l(mutex_);
    capacity_ -= allocationBytes;
    recycleBuffer(buffer);
    return;
  }
  std::lock_guard<std::mutex> l(mutex_);
  VELOX_CHECK(!arenas_.empty());

  auto iter = arenas_.lower_bound(addressU64);
  if (iter == arenas_.end() || iter->first != addressU64) {
    VELOX_CHECK(iter != arenas_.begin());
    --iter;
    // A request larger than singleArenaCapacity_ gets a slab sized to it, and
    // that slab then serves later allocations too, so the bound is the slab's
    // own size, not the nominal one.
    VELOX_CHECK_GE(
        iter->first + iter->second->byteSize(), addressU64 + buffer->size_);
  }
  iter->second->free(buffer->ptr_, buffer->size_);
  if (iter->second->empty() && iter->second != currentArena_ &&
      capacity_ - iter->second->byteSize() >= standbyCapacity_) {
    capacity_ -= iter->second->byteSize();
    arenas_.erase(iter);
  }
  recycleBuffer(buffer);
}

void GpuArena::recycleBuffer(Buffer* buffer) {
  buffer->ptr_ = firstFreeBuffer_;
  buffer->size_ = 0;
  buffer->capacity_ = 0;
  firstFreeBuffer_ = buffer;
}

std::string GpuArena::usage() {
  std::lock_guard<std::mutex> l(mutex_);
  uint64_t free = 0;
  uint64_t largestFree = 0;
  for (const auto& [address, slab] : arenas_) {
    free += slab->freeBytes();
    if (!slab->freeLookup().empty()) {
      largestFree = std::max(largestFree, slab->freeLookup().rbegin()->first);
    }
  }
  return fmt::format(
      "slabs {} retained {} MB live {} MB largest free {} MB allocations {}",
      arenas_.size(),
      capacity_ >> 20,
      (capacity_ - free) >> 20,
      largestFree >> 20,
      numAllocations_);
}

std::string GpuArena::liveSites(int32_t top) {
#if VELOX_WAVE_ALLOC_SITES
  struct Site {
    int64_t bytes{0};
    int64_t buffers{0};
  };
  std::map<std::array<void*, Buffer::kSiteFrames>, Site> sites;
  {
    std::lock_guard<std::mutex> l(mutex_);
    for (auto& buffers : allBuffers_) {
      for (auto& buffer : buffers->buffers) {
        if (buffer.referenceCount_ > 0) {
          auto& site = sites[buffer.allocSite];
          site.bytes += buffer.capacity_;
          ++site.buffers;
        }
      }
    }
  }
  std::vector<std::pair<std::array<void*, Buffer::kSiteFrames>, Site>> ranked(
      sites.begin(), sites.end());
  std::sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.second.bytes > rhs.second.bytes;
  });
  folly::symbolizer::Symbolizer symbolizer;
  std::string result;
  for (int32_t i = 0; i < std::min<int32_t>(top, ranked.size()); ++i) {
    const auto& [frames, site] = ranked[i];
    result +=
        fmt::format("  {} MB in {} buffers:\n", site.bytes >> 20, site.buffers);
    std::array<uintptr_t, Buffer::kSiteFrames> addresses{};
    int32_t numFrames = 0;
    while (numFrames < Buffer::kSiteFrames && frames[numFrames] != nullptr) {
      addresses[numFrames] = reinterpret_cast<uintptr_t>(frames[numFrames]);
      ++numFrames;
    }
    std::array<folly::symbolizer::SymbolizedFrame, Buffer::kSiteFrames>
        symbolized;
    symbolizer.symbolize(addresses.data(), symbolized.data(), numFrames);
    for (int32_t frame = 0; frame < numFrames; ++frame) {
      const char* name = symbolized[frame].name;
      result += fmt::format(
          "    {}\n",
          name == nullptr ? "?"
                          : folly::demangle(name).toStdString().substr(0, 160));
    }
  }
  return result;
#else
  (void)top;
  return "";
#endif
}

ArenaStatus GpuArena::checkBuffers() {
  ArenaStatus status;
  std::lock_guard<std::mutex> l(mutex_);
  std::vector<Buffer*> usedBuffers;
  for (auto& buffers : allBuffers_) {
    for (auto& buffer : buffers->buffers) {
      if (buffer.referenceCount_) {
        ++status.numBuffers;
        status.capacity += buffer.capacity_;
        status.allocatedBytes += buffer.size_;
        buffer.check();
        usedBuffers.push_back(&buffer);
      }
    }
  }
  std::sort(
      usedBuffers.begin(),
      usedBuffers.end(),
      [](Buffer*& left, Buffer*& right) {
        return (uintptr_t)left->ptr_ < (uintptr_t)right->ptr_;
      });
  for (auto i = 0; i + 1 < usedBuffers.size(); ++i) {
    void* end =
        reinterpret_cast<char*>(usedBuffers[i]->ptr_) + usedBuffers[i]->size_;
    if (end > usedBuffers[i + 1]->ptr_) {
      VELOX_FAIL("Overlapping buffers in GpuArena");
    }
  }
  return status;
}

std::string GpuArena::toString() const {
  std::stringstream out;
  for (auto& pair : arenas_) {
    out << pair.second->toString() << std::endl;
  }
  return out.str();
}

} // namespace facebook::velox::wave
