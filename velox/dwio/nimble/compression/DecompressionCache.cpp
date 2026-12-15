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
#include "velox/dwio/nimble/compression/DecompressionCache.h"

namespace facebook::nimble {
namespace {
thread_local DecompressionCacheScope* currentScope{nullptr};

class LookupOnlyCache final : public DecompressionCache {
 public:
  explicit LookupOnlyCache(std::shared_ptr<DecompressionCache> cache)
      : cache_{std::move(cache)} {}

  velox::BufferPtr lookup(
      const Key& key,
      const std::shared_ptr<DecompressionCacheCounters>& counters = {})
      override {
    return cache_->lookup(key, counters);
  }

  bool insert(const Key&, std::string_view) override {
    return false;
  }

  std::shared_ptr<const DecompressionCacheCounters> counters() const override {
    return cache_->counters();
  }

  std::optional<uint64_t> retainedBytes(
      const velox::Buffer& buffer) const override {
    return cache_->retainedBytes(buffer);
  }

 private:
  const std::shared_ptr<DecompressionCache> cache_;
};
} // namespace

DecompressionCacheScope::DecompressionCacheScope(
    DecompressionCache& cache,
    uint32_t stripe,
    uint32_t stream,
    uint64_t chunkOffset,
    std::string_view chunk,
    std::shared_ptr<DecompressionCacheCounters> counters)
    : cache_{cache},
      stripe_{stripe},
      stream_{stream},
      chunkOffset_{chunkOffset},
      chunk_{chunk},
      counters_{std::move(counters)},
      previous_{currentScope} {
  currentScope = this;
}

DecompressionCacheScope::~DecompressionCacheScope() {
  currentScope = previous_;
}

DecompressionCacheScope* DecompressionCacheScope::current() {
  return currentScope;
}

std::optional<DecompressionCache::Key> DecompressionCacheScope::keyOf(
    CompressionType compressionType,
    DataType dataType,
    std::string_view data) const {
  if (data.empty() || chunk_.empty()) {
    return std::nullopt;
  }
  const auto begin = reinterpret_cast<uintptr_t>(chunk_.data());
  const auto address = reinterpret_cast<uintptr_t>(data.data());
  if (address < begin) {
    return std::nullopt;
  }
  const uint64_t offset = address - begin;
  if (offset > chunk_.size() || data.size() > chunk_.size() - offset) {
    return std::nullopt;
  }
  return DecompressionCache::Key{
      .stripe = stripe_,
      .stream = stream_,
      .chunkOffset = chunkOffset_,
      .offset = offset,
      .length = data.size(),
      .compressionType = compressionType,
      .dataType = dataType,
      .encodingType = static_cast<uint8_t>(chunk_.front())};
}

std::shared_ptr<DecompressionCache> lookupOnlyDecompressionCache(
    std::shared_ptr<DecompressionCache> cache) {
  return cache == nullptr ? nullptr
                          : std::make_shared<LookupOnlyCache>(std::move(cache));
}

} // namespace facebook::nimble
