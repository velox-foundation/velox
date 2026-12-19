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

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>

namespace facebook::velox::memory {

class MemoryAllocator;
class MemoryArbitrator;
class MemoryReclaimer;

/// Describes an externally-provided memory resource (e.g. a GPU or tiered
/// memory backend) registered with the memory subsystem and referenced by
/// 'tag' when building per-query memory pools. Only the tag is required. A
/// resource without an allocator is accounting-only: its pools have no
/// allocator. A missing arbitrator is replaced by a stand-in the resource
/// owns. Pools of the resource never fall back to the MemoryManager's default
/// allocator or arbitrator. Once constructed, the resource is immutable.
class CustomMemoryResource {
 public:
  using ReclaimerFactory = std::function<std::unique_ptr<MemoryReclaimer>()>;

  struct Options {
    /// Unique identifier for the resource. Must not be empty.
    std::string tag;

    /// Capacity of each root pool created from the resource.
    int64_t maxCapacity{std::numeric_limits<int64_t>::max()};

    /// Allocator backing pools of the resource. If null, the resource is
    /// accounting-only: memory is allocated outside Velox and charged with
    /// MemoryPool::reportExternalAllocation(). Its pools have no allocator,
    /// and allocate and free calls on them are not supported.
    std::shared_ptr<MemoryAllocator> allocator{nullptr};

    /// Arbitrator for pools of the resource. If null, each root pool is
    /// granted 'maxCapacity' when it is created and can never grow.
    std::shared_ptr<MemoryArbitrator> arbitrator{nullptr};

    /// Builds the reclaimer of each pool of the resource. If null, the pools
    /// have no reclaimer and nothing is ever reclaimed from them.
    ReclaimerFactory reclaimerFactory{nullptr};
  };

  explicit CustomMemoryResource(Options options);

  /// Requires a non-empty tag and non-null allocator, arbitrator and
  /// reclaimerFactory.
  CustomMemoryResource(
      std::string tag,
      std::shared_ptr<MemoryAllocator> allocator,
      std::shared_ptr<MemoryArbitrator> arbitrator,
      ReclaimerFactory reclaimerFactory,
      int64_t maxCapacity = std::numeric_limits<int64_t>::max());

  /// Unique identifier for this resource.
  const std::string& tag() const {
    return tag_;
  }

  /// Capacity of the per-query root pool created from this resource.
  int64_t maxCapacity() const {
    return maxCapacity_;
  }

  /// False if the resource was built without an allocator and is
  /// accounting-only.
  bool hasAllocator() const {
    return allocator_ != nullptr;
  }

  /// False if the resource was built without an arbitrator.
  bool hasArbitrator() const {
    return hasArbitrator_;
  }

  /// False if the resource was built without a reclaimer factory.
  bool hasReclaimerFactory() const {
    return reclaimerFactory_ != nullptr;
  }

  /// Allocator backing pools tagged with this resource, or nullptr if the
  /// resource is accounting-only.
  MemoryAllocator* allocator() const {
    return allocator_.get();
  }

  /// Arbitrator routing capacity decisions for pools tagged with this
  /// resource. Never null: if the resource was built without one, returns a
  /// no-op arbitrator owned by the resource that grants each root pool its
  /// full capacity up front.
  MemoryArbitrator* arbitrator() const {
    return arbitrator_.get();
  }

  /// Returns a fresh reclaimer for a new pool by invoking the factory
  /// supplied at construction, or nullptr if the resource has no factory.
  std::unique_ptr<MemoryReclaimer> newReclaimer() const;

 private:
  const std::string tag_;
  const int64_t maxCapacity_;

  // False if 'arbitrator_' holds a stand-in created by the resource rather
  // than an arbitrator supplied by the caller.
  const bool hasArbitrator_;

  const std::shared_ptr<MemoryAllocator> allocator_;
  const std::shared_ptr<MemoryArbitrator> arbitrator_;
  const ReclaimerFactory reclaimerFactory_;
};

} // namespace facebook::velox::memory
