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

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <functional>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/CustomMemoryResource.h"
#include "velox/common/memory/CustomMemoryResourceRegistry.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/memory/SharedArbitrator.h"
#include "velox/core/QueryCtx.h"

namespace facebook::velox::memory::test {
namespace {

std::shared_ptr<CustomMemoryResource> makeResource(
    const std::string& tag,
    int64_t maxCapacity = 1L << 30) {
  MemoryAllocator::Options allocatorOptions;
  allocatorOptions.capacity = maxCapacity;
  return std::make_shared<CustomMemoryResource>(
      tag,
      std::make_shared<MallocAllocator>(allocatorOptions),
      MemoryArbitrator::create({}),
      []() { return MemoryReclaimer::create(0); },
      maxCapacity);
}

} // namespace

// Each test gets a fresh MemoryManager and its own isolated registry so
// concurrent tests cannot collide on tag registration in the global scope.
class CustomMemoryPoolTest : public testing::Test {
 protected:
  void SetUp() override {
    MemoryManager::testingSetInstance(MemoryManager::Options{});
    registry_ = CustomMemoryResourceRegistry::createRegistry(nullptr);
  }

  static constexpr int64_t kAccountingCapacity = 16L << 20;

  // Pools of an accounting-only resource. Members are destroyed in reverse
  // order: the leaf first, the resource last.
  struct AccountingOnlyPools {
    std::shared_ptr<CustomMemoryResource> resource;
    std::shared_ptr<MemoryPool> root;
    std::shared_ptr<MemoryPool> leaf;
  };

  // Builds a resource without an allocator, a root pool of
  // 'kAccountingCapacity' named 'rootName' on 'manager', and a leaf under it.
  static AccountingOnlyPools makeAccountingOnlyPools(
      MemoryManager& manager,
      const std::string& rootName) {
    AccountingOnlyPools pools;
    pools.resource =
        std::make_shared<CustomMemoryResource>(CustomMemoryResource::Options{
            .tag = "gpu", .maxCapacity = kAccountingCapacity});
    pools.root = manager.addCustomRootPool(rootName, pools.resource);
    pools.leaf = pools.root->addLeafChild("leaf");
    return pools;
  }

  // Expects 'call' to fail because the pool it uses is accounting-only.
  static void expectAccountingOnlyError(
      const std::function<void()>& call,
      const std::string& operation) {
    VELOX_ASSERT_RUNTIME_THROW_CODE(
        call(),
        error_code::kInvalidState,
        fmt::format(
            "{} is not supported by an accounting-only memory pool",
            operation));
  }

  // Expects 'call' on 'pools.leaf' to fail for 'operation' without changing
  // the leaf's usage, reservation or counters, or the root's reservation.
  static void expectNotSupported(
      const AccountingOnlyPools& pools,
      const std::string& operation,
      const std::function<void()>& call) {
    SCOPED_TRACE(operation);
    const auto statsBefore = pools.leaf->stats();
    expectAccountingOnlyError(call, operation);
    const auto statsAfter = pools.leaf->stats();
    EXPECT_EQ(statsAfter.numAllocs, statsBefore.numAllocs);
    EXPECT_EQ(statsAfter.numFrees, statsBefore.numFrees);
    EXPECT_EQ(pools.leaf->usedBytes(), 0);
    EXPECT_EQ(pools.leaf->reservedBytes(), 0);
    EXPECT_EQ(pools.root->reservedBytes(), 0);
  }

  std::shared_ptr<CustomMemoryResourceRegistry::Registry> registry_;
};

TEST_F(CustomMemoryPoolTest, customPoolCreation) {
  auto* manager = memoryManager();
  registry_->insert("gpu", makeResource("gpu", /*maxCapacity=*/1L << 28));
  auto resource = registry_->find("gpu");
  ASSERT_NE(resource, nullptr);

  auto pool = manager->addCustomRootPool("query.q0.gpu", resource);
  auto queryCtx =
      core::QueryCtx::Builder().customPool("gpu", pool).queryId("q0").build();

  auto looked = queryCtx->customPool("gpu");
  ASSERT_NE(looked, nullptr);
  EXPECT_EQ(looked.get(), pool.get());
  EXPECT_EQ(looked->name(), "query.q0.gpu");
  EXPECT_EQ(looked->maxCapacity(), 1L << 28);

  EXPECT_EQ(queryCtx->customPool("missing"), nullptr);
  EXPECT_EQ(queryCtx->customPools().size(), 1);
}

TEST_F(CustomMemoryPoolTest, customPoolsKeyedByTag) {
  auto* manager = memoryManager();
  for (const auto* tag : {"a", "b", "c"}) {
    registry_->insert(tag, makeResource(tag));
  }

  auto builder = core::QueryCtx::Builder().queryId("q-keyed");
  for (const auto* tag : {"a", "b", "c"}) {
    auto resource = registry_->find(tag);
    ASSERT_NE(resource, nullptr);
    builder.customPool(
        tag,
        manager->addCustomRootPool(fmt::format("q-keyed.{}", tag), resource));
  }
  auto queryCtx = builder.build();

  ASSERT_EQ(queryCtx->customPools().size(), 3);
  EXPECT_NE(queryCtx->customPool("a"), nullptr);
  EXPECT_NE(queryCtx->customPool("b"), nullptr);
  EXPECT_NE(queryCtx->customPool("c"), nullptr);
}

// A custom-resource root pool and its children must allocate through the
// resource's allocator, not the MemoryManager default.
TEST_F(CustomMemoryPoolTest, customPoolDispatchesToResourceAllocator) {
  auto* manager = memoryManager();
  registry_->insert("gpu", makeResource("gpu"));
  auto resource = registry_->find("gpu");
  ASSERT_NE(resource, nullptr);
  auto* expectedAllocator = resource->allocator();

  auto pool = manager->addCustomRootPool("q-dispatch.gpu", resource);
  auto queryCtx = core::QueryCtx::Builder()
                      .customPool("gpu", pool)
                      .queryId("q-dispatch")
                      .build();
  auto root = queryCtx->customPool("gpu");
  ASSERT_NE(root, nullptr);
  EXPECT_EQ(
      static_cast<MemoryPoolImpl*>(root.get())->testingAllocator(),
      expectedAllocator);

  auto aggregate = root->addAggregateChild("agg");
  auto leaf = aggregate->addLeafChild("leaf");
  EXPECT_EQ(
      static_cast<MemoryPoolImpl*>(aggregate.get())->testingAllocator(),
      expectedAllocator);
  EXPECT_EQ(
      static_cast<MemoryPoolImpl*>(leaf.get())->testingAllocator(),
      expectedAllocator);
}

// A resource without an allocator gives pools with no allocator, inherited by
// every child.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolHasNoAllocator) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-none.gpu");
  EXPECT_EQ(pools.root->capacity(), kAccountingCapacity);
  auto aggregate = pools.root->addAggregateChild("aggregate");
  auto grandchild = aggregate->addLeafChild("grandchild");
  for (const auto* pool :
       {pools.root.get(),
        pools.leaf.get(),
        aggregate.get(),
        grandchild.get()}) {
    SCOPED_TRACE(pool->name());
    EXPECT_EQ(
        static_cast<const MemoryPoolImpl*>(pool)->testingAllocator(), nullptr);
  }
  expectAccountingOnlyError([&]() { grandchild->allocate(64); }, "allocate");
}

// The pool's description names no allocator kind.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolToString) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-string.gpu");
  EXPECT_NE(pools.leaf->toString().find("NONE"), std::string::npos);
  EXPECT_EQ(pools.leaf->toString().find("MALLOC"), std::string::npos);
}

TEST_F(CustomMemoryPoolTest, accountingOnlyPoolReserves) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-reserve.gpu");
  ASSERT_TRUE(pools.leaf->maybeReserve(1024));
  EXPECT_GT(pools.root->reservedBytes(), 0);
  pools.leaf->release();
  EXPECT_EQ(pools.root->reservedBytes(), 0);
}

TEST_F(CustomMemoryPoolTest, accountingOnlyPoolAccountsExternalMemory) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-external.gpu");
  pools.leaf->reportExternalAllocation(1024);
  EXPECT_EQ(pools.leaf->usedBytes(), 1024);
  EXPECT_GT(pools.root->reservedBytes(), 0);
  pools.leaf->reportExternalFree(1024);
  EXPECT_EQ(pools.leaf->usedBytes(), 0);
  EXPECT_EQ(pools.root->reservedBytes(), 0);
}

// Every call that needs an allocator fails up front.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolRejectsAllocatorCalls) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-reject.gpu");
  auto& leaf = *pools.leaf;
  // Passed to the free calls, which fail before they use it.
  char buffer[64];
  Allocation allocation;
  ContiguousAllocation contiguousAllocation;
  expectNotSupported(pools, "allocate", [&]() { leaf.allocate(64); });
  expectNotSupported(
      pools, "allocateZeroFilled", [&]() { leaf.allocateZeroFilled(1, 64); });
  expectNotSupported(
      pools, "reallocate", [&]() { leaf.reallocate(nullptr, 0, 64); });
  expectNotSupported(
      pools, "allocateAligned", [&]() { leaf.allocateAligned(64, 64); });
  expectNotSupported(pools, "allocateNonContiguous", [&]() {
    leaf.allocateNonContiguous(1, allocation);
  });
  expectNotSupported(pools, "allocateContiguous", [&]() {
    leaf.allocateContiguous(1, contiguousAllocation);
  });
  expectNotSupported(pools, "growContiguous", [&]() {
    leaf.growContiguous(1, contiguousAllocation);
  });
  expectNotSupported(pools, "free", [&]() { leaf.free(buffer, 64); });
  expectNotSupported(
      pools, "freeAligned", [&]() { leaf.freeAligned(buffer, 64, 64); });
  expectNotSupported(pools, "sizeClasses", [&]() { leaf.sizeClasses(); });
  expectNotSupported(
      pools, "largestSizeClass", [&]() { leaf.largestSizeClass(); });
}

// Freeing pages that an ordinary pool allocated fails and leaves them with
// their owner.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolRejectsFreeOfAllocation) {
  auto owner = memoryManager()->addLeafPool("owner");
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-free.gpu");
  Allocation allocation;
  owner->allocateNonContiguous(1, allocation);
  expectNotSupported(pools, "freeNonContiguous", [&]() {
    pools.leaf->freeNonContiguous(allocation);
  });
  EXPECT_FALSE(allocation.empty());
  owner->freeNonContiguous(allocation);

  ContiguousAllocation contiguousAllocation;
  owner->allocateContiguous(1, contiguousAllocation);
  expectNotSupported(pools, "freeContiguous", [&]() {
    pools.leaf->freeContiguous(contiguousAllocation);
  });
  EXPECT_FALSE(contiguousAllocation.empty());
  owner->freeContiguous(contiguousAllocation);
}

// An accounting-only pool never holds pages, so freeing an empty allocation is
// a no-op.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolIgnoresFreeOfEmptyAllocation) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-empty.gpu");
  const auto numFrees = pools.leaf->stats().numFrees;
  Allocation allocation;
  ContiguousAllocation contiguousAllocation;
  pools.leaf->freeNonContiguous(allocation);
  pools.leaf->freeContiguous(contiguousAllocation);
  EXPECT_EQ(pools.leaf->stats().numFrees, numFrees);
}

TEST_F(CustomMemoryPoolTest, accountingOnlyPoolRefusesTransfer) {
  auto pools = makeAccountingOnlyPools(*memoryManager(), "q-transfer.gpu");
  auto otherLeaf = pools.root->addLeafChild("otherLeaf");
  // Not used: the transfer is refused first.
  char buffer[64];
  EXPECT_FALSE(pools.leaf->transferTo(otherLeaf.get(), buffer, 64));
}

// With coreOnAllocationFailureEnabled set, a stray allocate on an
// accounting-only pool still throws instead of dumping core.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolWithCoreOnAllocationFailure) {
  MemoryManager::Options options;
  options.coreOnAllocationFailureEnabled = true;
  MemoryManager manager{options};
  auto pools = makeAccountingOnlyPools(manager, "q-core.gpu");
  expectAccountingOnlyError([&]() { pools.leaf->allocate(64); }, "allocate");
}

// An accounting-only pool has no allocator, so options that also name a custom
// allocator are rejected.
TEST_F(CustomMemoryPoolTest, accountingOnlyPoolRejectsCustomAllocator) {
  auto* manager = memoryManager();
  VELOX_ASSERT_THROW(
      std::make_shared<MemoryPoolImpl>(
          manager,
          "accounting-only-with-allocator",
          MemoryPool::Kind::kAggregate,
          nullptr,
          nullptr,
          MemoryPool::Options{
              .customAllocator = manager->allocator(), .accountingOnly = true}),
      "An accounting-only memory pool cannot have a custom allocator");
}

// A resource without an arbitrator grants each root pool its full capacity up
// front, and the pool can never grow beyond it.
TEST_F(CustomMemoryPoolTest, noArbitratorCapacityIsFixed) {
  constexpr int64_t kCapacity = 16L << 20;
  MemoryAllocator::Options allocatorOptions;
  allocatorOptions.capacity = kCapacity;
  auto resource =
      std::make_shared<CustomMemoryResource>(CustomMemoryResource::Options{
          .tag = "host",
          .maxCapacity = kCapacity,
          .allocator = std::make_shared<MallocAllocator>(allocatorOptions),
      });
  auto* manager = memoryManager();
  auto defaultRoot = manager->addRootPool("q-fixed.default");
  const auto defaultCapacity = defaultRoot->capacity();

  auto root = manager->addCustomRootPool("q-fixed.host", resource);
  EXPECT_EQ(root->capacity(), kCapacity);
  auto leaf = root->addLeafChild("leaf");

  void* buffer = leaf->allocate(1L << 20);
  EXPECT_EQ(leaf->usedBytes(), 1L << 20);
  leaf->free(buffer, 1L << 20);

  VELOX_ASSERT_RUNTIME_THROW_CODE(
      leaf->allocate(2 * kCapacity),
      error_code::kMemCapExceeded,
      "Exceeded memory pool capacity");
  EXPECT_EQ(leaf->usedBytes(), 0);
  EXPECT_EQ(leaf->reservedBytes(), 0);
  EXPECT_EQ(root->capacity(), kCapacity);
  EXPECT_EQ(defaultRoot->capacity(), defaultCapacity);
}

TEST_F(CustomMemoryPoolTest, builderRejectsBadInputs) {
  auto* manager = memoryManager();
  registry_->insert("gpu", makeResource("gpu"));
  auto resource = registry_->find("gpu");
  ASSERT_NE(resource, nullptr);
  auto pool = manager->addCustomRootPool("q-bad.gpu", resource);

  auto builder = core::QueryCtx::Builder().queryId("q-bad");
  builder.customPool("gpu", pool);
  EXPECT_THROW(builder.customPool("gpu", pool), VeloxRuntimeError);
  EXPECT_THROW(builder.customPool("other", nullptr), VeloxRuntimeError);
  EXPECT_THROW(builder.customPool("", pool), VeloxRuntimeError);
}

// QueryCtx::addCustomPool is part of the public surface so a query can
// attach a custom pool after the Builder has already produced the QueryCtx.
// Verifies the same validation as Builder::customPool applies.
TEST_F(CustomMemoryPoolTest, addCustomPoolDirectly) {
  auto* manager = memoryManager();
  registry_->insert("gpu", makeResource("gpu"));
  auto resource = registry_->find("gpu");
  ASSERT_NE(resource, nullptr);

  auto queryCtx = core::QueryCtx::Builder().queryId("q-direct").build();
  ASSERT_EQ(queryCtx->customPools().size(), 0);

  auto pool = manager->addCustomRootPool("q-direct.gpu", resource);
  queryCtx->addCustomPool("gpu", pool);
  EXPECT_EQ(queryCtx->customPool("gpu").get(), pool.get());
  EXPECT_EQ(queryCtx->customPools().size(), 1);

  EXPECT_THROW(queryCtx->addCustomPool("gpu", pool), VeloxRuntimeError);
  EXPECT_THROW(queryCtx->addCustomPool("other", nullptr), VeloxRuntimeError);
  EXPECT_THROW(queryCtx->addCustomPool("", pool), VeloxRuntimeError);
}

TEST_F(CustomMemoryPoolTest, addCustomRootPoolRejectsNullResource) {
  auto* manager = memoryManager();
  EXPECT_THROW(manager->addCustomRootPool("q.null", nullptr), VeloxUserError);
}

TEST_F(CustomMemoryPoolTest, noReclaimerFactory) {
  MemoryAllocator::Options allocatorOptions;
  allocatorOptions.capacity = 1L << 30;
  auto resource =
      std::make_shared<CustomMemoryResource>(CustomMemoryResource::Options{
          .tag = "device",
          .allocator = std::make_shared<MallocAllocator>(allocatorOptions),
          .arbitrator = MemoryArbitrator::create({}),
      });
  auto root =
      memoryManager()->addCustomRootPool("q-no-reclaimer.device", resource);
  EXPECT_EQ(root->reclaimer(), nullptr);
  auto aggregate = root->addAggregateChild("agg", resource->newReclaimer());
  EXPECT_EQ(aggregate->reclaimer(), nullptr);

  MemoryReclaimer::Stats stats;
  EXPECT_EQ(root->reclaim(1L << 20, 0, stats), 0);
}

namespace {

// Test reclaimer that "spills" by allocating from a sibling resource's pool.
// Models the chained-reclaimer pattern (e.g. device-memory pool spills into a
// pinned-host pool). The sibling pool is captured via shared_ptr.
class SpillToSiblingReclaimer : public MemoryReclaimer {
 public:
  static std::unique_ptr<MemoryReclaimer> create(
      std::shared_ptr<MemoryPool> sibling) {
    return std::unique_ptr<MemoryReclaimer>(
        new SpillToSiblingReclaimer(std::move(sibling)));
  }

  ~SpillToSiblingReclaimer() override {
    // Release any buffers acquired during reclaim before the leaf pools
    // they came from get destroyed; otherwise the leaf destructor aborts
    // on outstanding usage.
    for (auto& spill : spills_) {
      spill.leaf->free(spill.buffer, static_cast<int64_t>(spill.bytes));
    }
  }

  uint64_t reclaim(
      MemoryPool* /*pool*/,
      uint64_t targetBytes,
      uint64_t /*maxWaitMs*/,
      Stats& /*stats*/) override {
    ++numReclaimCalls_;
    auto leaf =
        sibling_->addLeafChild(fmt::format("spill-{}", numReclaimCalls_));
    void* buffer = leaf->allocate(static_cast<int64_t>(targetBytes));
    spills_.push_back({std::move(leaf), buffer, targetBytes});
    return targetBytes;
  }

  int numReclaimCalls() const {
    return numReclaimCalls_;
  }

 private:
  explicit SpillToSiblingReclaimer(std::shared_ptr<MemoryPool> sibling)
      : MemoryReclaimer(0), sibling_(std::move(sibling)) {}

  struct Spill {
    std::shared_ptr<MemoryPool> leaf;
    void* buffer;
    uint64_t bytes;
  };

  std::shared_ptr<MemoryPool> sibling_;
  int numReclaimCalls_{0};
  std::vector<Spill> spills_;
};

} // namespace

// The device resource's reclaimerFactory closes over the previously-built
// host pool, so reclaim on the device pool routes allocations into the host.
TEST_F(CustomMemoryPoolTest, deviceReclaimerSpillsToHostSibling) {
  auto* manager = memoryManager();

  registry_->insert("host", makeResource("host"));
  auto hostResource = registry_->find("host");
  ASSERT_NE(hostResource, nullptr);
  auto hostPool = manager->addCustomRootPool("q-spill.host", hostResource);

  MemoryAllocator::Options deviceAllocatorOptions;
  deviceAllocatorOptions.capacity = 1L << 30;
  auto deviceResource = std::make_shared<CustomMemoryResource>(
      "device",
      std::make_shared<MallocAllocator>(deviceAllocatorOptions),
      MemoryArbitrator::create({}),
      [hostPool]() { return SpillToSiblingReclaimer::create(hostPool); });

  auto devicePool =
      manager->addCustomRootPool("q-spill.device", deviceResource);
  auto* mockReclaimer =
      static_cast<SpillToSiblingReclaimer*>(devicePool->reclaimer());
  ASSERT_NE(mockReclaimer, nullptr);

  auto queryCtx = core::QueryCtx::Builder()
                      .customPool("host", hostPool)
                      .customPool("device", devicePool)
                      .queryId("q-spill")
                      .build();
  ASSERT_EQ(queryCtx->customPool("host").get(), hostPool.get());
  ASSERT_EQ(queryCtx->customPool("device").get(), devicePool.get());

  const uint64_t target = 4 * 1024;
  MemoryReclaimer::Stats stats;
  const auto reclaimed = devicePool->reclaim(target, 0, stats);

  EXPECT_EQ(mockReclaimer->numReclaimCalls(), 1);
  EXPECT_EQ(reclaimed, target);
  EXPECT_GE(hostPool->usedBytes(), static_cast<int64_t>(target));
}

// A custom root's pool arbitrates through the root's own arbitrator, not its
// manager's: testing arbitration on one of its leaves shrinks the root's
// unused capacity under the custom SHARED arbitrator while the manager's
// arbitrator is NOOP.
TEST_F(CustomMemoryPoolTest, testingArbitrationUsesThePoolsArbitrator) {
  SharedArbitrator::registerFactory();
  MemoryAllocator::Options allocatorOptions;
  allocatorOptions.capacity = 1L << 30;
  auto resource = std::make_shared<CustomMemoryResource>(
      "shared",
      std::make_shared<MallocAllocator>(allocatorOptions),
      MemoryArbitrator::create({.kind = "SHARED", .capacity = 1L << 30}),
      []() { return MemoryReclaimer::create(0); },
      /*maxCapacity=*/1L << 28);
  ASSERT_EQ(memoryManager()->arbitrator()->kind(), "NOOP");
  auto root = memoryManager()->addCustomRootPool("q-shrink.shared", resource);
  auto leaf = root->addLeafChild("leaf");
  void* buffer = leaf->allocate(1 << 20);
  const auto before = root->capacity();
  ASSERT_GT(before, 2 << 20);

  testingRunArbitration(leaf.get());

  EXPECT_LT(root->capacity(), before);
  EXPECT_GE(root->capacity(), leaf->usedBytes());
  leaf->free(buffer, 1 << 20);
}

} // namespace facebook::velox::memory::test
