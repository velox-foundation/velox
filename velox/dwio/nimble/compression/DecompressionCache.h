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
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include "velox/buffer/Buffer.h"
#include "velox/dwio/nimble/common/Types.h"

namespace facebook::nimble {

/// Per-reader/query counters. Live pin bytes count handles (two handles of the
/// same entry count twice here); the adapter's shared pin budget counts
/// payloads once plus conservative per-handle metadata and is reported by
/// counters().
struct DecompressionCacheCounters {
  std::atomic<uint64_t> hits{0};
  std::atomic<uint64_t> misses{0};
  std::atomic<uint64_t> insertions{0};
  std::atomic<uint64_t> declined{0};
  std::atomic<uint64_t> duplicateAdmissions{0};
  std::atomic<uint64_t> collisionDeclines{0};
  std::atomic<uint64_t> memoryDeclines{0};
  std::atomic<uint64_t> bypasses{0};
  std::atomic<uint64_t> decompressions{0};
  std::atomic<uint64_t> decompressedBytes{0};
  std::atomic<uint64_t> livePinBytes{0};
  std::atomic<uint64_t> peakPinBytes{0};
};

/// One immutable file's decompressed regions. The implementation must isolate
/// file identities, be safe for concurrent readers, own its payloads, and
/// return read-only buffers pinning them independently of the file and cache
/// eviction. Shared cache payloads are charged to the cache, not each query's
/// memory pool.
class DecompressionCache {
 public:
  struct Key {
    uint32_t stripe;
    uint32_t stream;
    uint64_t chunkOffset;
    uint64_t offset;
    uint64_t length;
    CompressionType compressionType;
    DataType dataType;
    uint8_t encodingType;
  };

  virtual ~DecompressionCache() = default;

  /// Returns a pinned read-only payload, or null on a miss. An implementation
  /// must not return a query-pool allocation whose pool can expire first.
  virtual velox::BufferPtr lookup(
      const Key& key,
      const std::shared_ptr<DecompressionCacheCounters>& counters = {}) = 0;

  /// Admission is optional. Copies payload before returning if retained.
  /// Returns false when admission is declined.
  virtual bool insert(const Key& key, std::string_view payload) = 0;

  /// Adapter-wide counters, including unique bytes pinned in the shared cache.
  virtual std::shared_ptr<const DecompressionCacheCounters> counters() const {
    return nullptr;
  }

  /// For a buffer this cache's lookup() returned, the bytes the cache keeps
  /// for it while it lives: its payload, the payload's padding and entry
  /// metadata, and its pin. Null for any other buffer, or when unknown.
  virtual std::optional<uint64_t> retainedBytes(
      const velox::Buffer& /*buffer*/) const {
    return std::nullopt;
  }
};

/// Synchronous, thread-local context for the compressed regions visited while
/// constructing one chunk's encoding. Nested scopes restore their predecessor;
/// no context is inherited by asynchronous work.
class DecompressionCacheScope {
 public:
  DecompressionCacheScope(
      DecompressionCache& cache,
      uint32_t stripe,
      uint32_t stream,
      uint64_t chunkOffset,
      std::string_view chunk,
      std::shared_ptr<DecompressionCacheCounters> counters = {});
  ~DecompressionCacheScope();

  DecompressionCacheScope(const DecompressionCacheScope&) = delete;
  DecompressionCacheScope& operator=(const DecompressionCacheScope&) = delete;
  DecompressionCacheScope(DecompressionCacheScope&&) = delete;
  DecompressionCacheScope& operator=(DecompressionCacheScope&&) = delete;

  static DecompressionCacheScope* current();

  DecompressionCache& cache() const {
    return cache_;
  }

  const std::shared_ptr<DecompressionCacheCounters>& counters() const {
    return counters_;
  }

  std::optional<DecompressionCache::Key> keyOf(
      CompressionType compressionType,
      DataType dataType,
      std::string_view data) const;

 private:
  DecompressionCache& cache_;
  const uint32_t stripe_;
  const uint32_t stream_;
  const uint64_t chunkOffset_;
  const std::string_view chunk_;
  const std::shared_ptr<DecompressionCacheCounters> counters_;
  DecompressionCacheScope* const previous_;
};

/// Wraps a file cache for readers with cache admission disabled.
std::shared_ptr<DecompressionCache> lookupOnlyDecompressionCache(
    std::shared_ptr<DecompressionCache> cache);

} // namespace facebook::nimble
