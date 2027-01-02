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

#include "velox/experimental/wave/common/Cuda.h"

namespace facebook::velox::wave::test {

/// Counts the device buffers that Wave allocates while it exists. Arenas that
/// are made in this time allocate each buffer by itself, see
/// GpuAllocator::isCaching().
class DeviceAllocationCounter {
 public:
  DeviceAllocationCounter();

  ~DeviceAllocationCounter();

  DeviceAllocationCounter(const DeviceAllocationCounter&) = delete;
  DeviceAllocationCounter& operator=(const DeviceAllocationCounter&) = delete;

  int64_t numAllocations() const;

 private:
  int64_t numAtStart_;
};

} // namespace facebook::velox::wave::test
