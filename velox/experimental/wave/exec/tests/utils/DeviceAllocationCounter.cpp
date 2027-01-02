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

#include "velox/experimental/wave/exec/tests/utils/DeviceAllocationCounter.h"

#include <atomic>

namespace facebook::velox::wave::test {
namespace {

class CountingAllocator : public GpuAllocator {
 public:
  explicit CountingAllocator(GpuAllocator* base) : base_(base) {}

  void* allocate(size_t bytes) override {
    ++numAllocations_;
    return base_->allocate(bytes);
  }

  void free(void* ptr, size_t bytes) override {
    base_->free(ptr, bytes);
  }

  bool isDevice() const override {
    return true;
  }

  bool isCaching() const override {
    return true;
  }

  int64_t numAllocations() const {
    return numAllocations_;
  }

 private:
  GpuAllocator* const base_;
  std::atomic<int64_t> numAllocations_{0};
};

// Not freed: arenas of the process may keep it.
CountingAllocator& countingAllocator() {
  static auto* allocator =
      new CountingAllocator(getDeviceAllocator(getDevice()));
  return *allocator;
}

} // namespace

DeviceAllocationCounter::DeviceAllocationCounter()
    : numAtStart_(countingAllocator().numAllocations()) {
  setDeviceAllocator(&countingAllocator());
}

DeviceAllocationCounter::~DeviceAllocationCounter() {
  setDeviceAllocator(nullptr);
}

int64_t DeviceAllocationCounter::numAllocations() const {
  return countingAllocator().numAllocations() - numAtStart_;
}

} // namespace facebook::velox::wave::test
