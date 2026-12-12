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

#include "velox/common/memory/CustomMemoryResource.h"

#include <utility>

#include <fmt/format.h>
#include <glog/logging.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/MemoryAllocator.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/memory/MemoryPool.h"

namespace facebook::velox::memory {
namespace {

// Allocator of a resource built without one. Memory of such a resource is
// allocated outside Velox and charged with reportExternalAllocation(), so
// every allocate call fails. The calls fail by returning nullptr or false
// rather than by throwing: the calling pool reserves before it allocates and
// releases the reservation only on a failed return.
class AccountingOnlyAllocator final : public MemoryAllocator {
 public:
  explicit AccountingOnlyAllocator(std::string tag) : tag_(std::move(tag)) {}

  // Kind has no value for an allocator that never allocates. The kind is only
  // reported, never acted on.
  Kind kind() const override {
    return Kind::kMalloc;
  }

  void registerCache(const std::shared_ptr<Cache>& /*cache*/) override {
    VELOX_UNSUPPORTED(
        "Accounting-only CustomMemoryResource does not support a cache: {}",
        tag_);
  }

  Cache* cache() const override {
    return nullptr;
  }

  size_t capacity() const override {
    return 0;
  }

  // The free calls are unreachable because no allocation ever succeeds.
  int64_t freeNonContiguous(Allocation& /*allocation*/) override {
    VELOX_UNREACHABLE();
  }

  void freeContiguous(ContiguousAllocation& /*allocation*/) override {
    VELOX_UNREACHABLE();
  }

  void freeBytes(void* /*p*/, uint64_t /*size*/) noexcept override {
    LOG(DFATAL) << "Accounting-only CustomMemoryResource freed bytes it never "
                << "allocated: " << tag_;
  }

  MachinePageCount unmap(MachinePageCount /*targetPages*/) override {
    return 0;
  }

  bool checkConsistency() const override {
    return true;
  }

  size_t totalUsedBytes() const override {
    return 0;
  }

  MachinePageCount numAllocated() const override {
    return 0;
  }

  MachinePageCount numMapped() const override {
    return 0;
  }

  MachinePageCount numExternalMapped() const override {
    return 0;
  }

  std::string toString() const override {
    return fmt::format("AccountingOnlyAllocator[{}]", tag_);
  }

 private:
  bool allocateNonContiguousWithoutRetry(
      const SizeMix& /*sizeMix*/,
      Allocation& /*out*/) override {
    setNoAllocatorFailureMessage();
    return false;
  }

  bool allocateContiguousWithoutRetry(
      MachinePageCount /*numPages*/,
      Allocation* /*collateral*/,
      ContiguousAllocation& /*allocation*/,
      MachinePageCount /*maxPages*/) override {
    setNoAllocatorFailureMessage();
    return false;
  }

  void* allocateBytesWithoutRetry(uint64_t /*bytes*/, uint16_t /*alignment*/)
      override {
    setNoAllocatorFailureMessage();
    return nullptr;
  }

  bool growContiguousWithoutRetry(
      MachinePageCount /*increment*/,
      ContiguousAllocation& /*allocation*/) override {
    setNoAllocatorFailureMessage();
    return false;
  }

  void setNoAllocatorFailureMessage() {
    setAllocatorFailureMessage(
        fmt::format(
            "CustomMemoryResource has no allocator (accounting-only): {}",
            tag_));
  }

  const std::string tag_;
};

std::shared_ptr<MemoryAllocator> allocatorOrStandIn(
    std::shared_ptr<MemoryAllocator> allocator,
    const std::string& tag) {
  if (allocator != nullptr) {
    return allocator;
  }
  return std::make_shared<AccountingOnlyAllocator>(tag);
}

// The no-op arbitrator grants each pool its max capacity when the pool is
// added and fails any later growth.
std::shared_ptr<MemoryArbitrator> arbitratorOrStandIn(
    std::shared_ptr<MemoryArbitrator> arbitrator) {
  if (arbitrator != nullptr) {
    return arbitrator;
  }
  return MemoryArbitrator::create({.capacity = kMaxMemory});
}

} // namespace

CustomMemoryResource::CustomMemoryResource(Options options)
    : tag_(std::move(options.tag)),
      maxCapacity_(options.maxCapacity),
      hasAllocator_(options.allocator != nullptr),
      hasArbitrator_(options.arbitrator != nullptr),
      allocator_(allocatorOrStandIn(std::move(options.allocator), tag_)),
      arbitrator_(arbitratorOrStandIn(std::move(options.arbitrator))),
      reclaimerFactory_(std::move(options.reclaimerFactory)) {
  VELOX_USER_CHECK(!tag_.empty(), "CustomMemoryResource tag is empty");
}

CustomMemoryResource::CustomMemoryResource(
    std::string tag,
    std::shared_ptr<MemoryAllocator> allocator,
    std::shared_ptr<MemoryArbitrator> arbitrator,
    ReclaimerFactory reclaimerFactory,
    int64_t maxCapacity)
    : CustomMemoryResource(
          Options{
              .tag = std::move(tag),
              .maxCapacity = maxCapacity,
              .allocator = std::move(allocator),
              .arbitrator = std::move(arbitrator),
              .reclaimerFactory = std::move(reclaimerFactory),
          }) {
  VELOX_USER_CHECK(
      hasAllocator_,
      "CustomMemoryResource allocator is null for tag: {}",
      tag_);
  VELOX_USER_CHECK(
      hasArbitrator_,
      "CustomMemoryResource arbitrator is null for tag: {}",
      tag_);
  VELOX_USER_CHECK(
      hasReclaimerFactory(),
      "CustomMemoryResource reclaimerFactory is null for tag: {}",
      tag_);
}

std::unique_ptr<MemoryReclaimer> CustomMemoryResource::newReclaimer() const {
  if (reclaimerFactory_ == nullptr) {
    return nullptr;
  }
  return reclaimerFactory_();
}

} // namespace facebook::velox::memory
