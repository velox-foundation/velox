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

#include "velox/common/base/Exceptions.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/memory/MemoryPool.h"

namespace facebook::velox::memory {
namespace {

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
      hasArbitrator_(options.arbitrator != nullptr),
      allocator_(std::move(options.allocator)),
      arbitrator_(arbitratorOrStandIn(options.arbitrator)),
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
      hasAllocator(),
      "CustomMemoryResource allocator is null for tag: {}",
      tag_);
  VELOX_USER_CHECK(
      hasArbitrator(),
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
