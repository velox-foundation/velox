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

#include "velox/functions/lib/aggregates/SingleStringAccumulator.h"

#include <cstring>

namespace facebook::velox::functions::aggregate {

void SingleStringAccumulator::write(
    StringView newValue,
    HashStringAllocator* allocator) {
  if (newValue.isInline()) {
    destroy(allocator);
    value_ = newValue;
    return;
  }

  const size_t newSize = newValue.size();
  if (newSize > HashStringAllocator::Header::kSizeMask) {
    if (!value_.isInline() && value_.size() == newSize) {
      auto* data = const_cast<char*>(value_.data());
      std::memcpy(data, newValue.data(), newSize);
      value_ = StringView(data, static_cast<int32_t>(newSize));
      return;
    }
    auto* data = static_cast<char*>(allocator->allocateFromPool(newSize));
    std::memcpy(data, newValue.data(), newSize);
    destroy(allocator);
    value_ = StringView(data, static_cast<int32_t>(newSize));
    return;
  }

  const auto size = static_cast<int32_t>(newSize);
  if (!value_.isInline() &&
      value_.size() <= HashStringAllocator::Header::kSizeMask) {
    auto* header = HashStringAllocator::headerOf(value_.data());
    const int32_t capacity = header->size();
    // Keep at least a fourfold gap between growing and shrinking a large
    // buffer to avoid reallocating on small changes in string length.
    if (size <= capacity &&
        !(capacity > HashStringAllocator::kMaxAlloc && size <= capacity / 4)) {
      std::memcpy(header->begin(), newValue.data(), size);
      value_ = StringView(header->begin(), size);
      return;
    }
  }

  auto* newHeader = allocator->allocate(size);
  std::memcpy(newHeader->begin(), newValue.data(), size);
  destroy(allocator);
  value_ = StringView(newHeader->begin(), size);
}

void SingleStringAccumulator::destroy(HashStringAllocator* allocator) {
  if (!value_.isInline()) {
    if (value_.size() > HashStringAllocator::Header::kSizeMask) {
      allocator->freeToPool(const_cast<char*>(value_.data()), value_.size());
    } else {
      allocator->free(HashStringAllocator::headerOf(value_.data()));
    }
    value_ = StringView();
  }
}

} // namespace facebook::velox::functions::aggregate
