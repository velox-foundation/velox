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

#include "velox/dwio/nimble/tablet/StripeDictionaryCache.h"

#include <limits>

#include "folly/container/F14Map.h"
#include "velox/common/caching/CachedFactory.h"
#include "velox/common/caching/SimpleLRUCache.h"
#include "velox/dwio/nimble/common/Exceptions.h"

namespace facebook::nimble {
namespace detail {
namespace {

using AlphabetPtr = std::shared_ptr<const SharedDictionaryAlphabet>;

// Builds the alphabet of one dictionary stream from the generator registered
// for it. One generator object serves every key, so it looks the key up.
struct AlphabetBuilder {
  StripeDictionaryFactory* factory;

  std::unique_ptr<AlphabetPtr> operator()(
      const uint32_t& dictionaryStreamId,
      const void* /*properties*/,
      void* /*stats*/) const;
};

} // namespace

// The generators registered for one stripe, and the CachedFactory that runs
// each of them once. The cache is unbounded: a stripe holds few dictionary
// streams and is dropped as a whole.
struct StripeDictionaryFactory {
  StripeDictionaryFactory()
      : cachedFactory{
            std::make_unique<velox::SimpleLRUCache<uint32_t, AlphabetPtr>>(
                std::numeric_limits<size_t>::max()),
            std::make_unique<AlphabetBuilder>(AlphabetBuilder{this})} {}

  // Filled single-threaded while the stripe's streams are set up and never
  // erased, so concurrent builds of different streams touch only their own
  // entry.
  folly::F14FastMap<uint32_t, StripeDictionaryCache::AlphabetGenerator>
      generators;
  velox::CachedFactory<uint32_t, AlphabetPtr, AlphabetBuilder> cachedFactory;
};

namespace {

std::unique_ptr<AlphabetPtr> AlphabetBuilder::operator()(
    const uint32_t& dictionaryStreamId,
    const void* /*properties*/,
    void* /*stats*/) const {
  auto it = factory->generators.find(dictionaryStreamId);
  NIMBLE_CHECK(
      it != factory->generators.end(),
      "Stripe dictionary stream {} is not registered.",
      dictionaryStreamId);
  // CachedFactory runs the generator again for waiting callers when a build
  // throws, while the first attempt may have consumed the input.
  NIMBLE_CHECK(
      it->second != nullptr,
      "Stripe dictionary stream {} failed to load earlier.",
      dictionaryStreamId);
  auto generator = std::move(it->second);
  it->second = nullptr;
  return std::make_unique<AlphabetPtr>(generator());
}

} // namespace
} // namespace detail

StripeDictionaryCache::Entry::Entry(
    std::shared_ptr<detail::StripeDictionaryFactory> factory,
    uint32_t dictionaryStreamId)
    : factory_{std::move(factory)}, dictionaryStreamId_{dictionaryStreamId} {}

std::shared_ptr<const SharedDictionaryAlphabet>
StripeDictionaryCache::Entry::alphabet() {
  // generate() opens a process::TraceContext on every call, hits included,
  // which costs more than the lookup. get() looks up without one, so only a
  // build pays for the trace.
  auto& cachedFactory = factory_->cachedFactory;
  if (auto cached = cachedFactory.get(dictionaryStreamId_);
      cached.get() != nullptr) {
    return *cached;
  }
  return *cachedFactory.generate(dictionaryStreamId_);
}

std::shared_ptr<StripeDictionaryCache::Entry> StripeDictionaryCache::find(
    uint32_t dictionaryStreamId) const {
  const auto it = entries_.find(dictionaryStreamId);
  return it != entries_.end() ? it->second : nullptr;
}

bool StripeDictionaryCache::contains(uint32_t dictionaryStreamId) const {
  return entries_.contains(dictionaryStreamId);
}

std::shared_ptr<StripeDictionaryCache::Entry>
StripeDictionaryCache::registerDictionary(
    uint32_t dictionaryStreamId,
    AlphabetGenerator generator) {
  if (factory_ == nullptr) {
    factory_ = std::make_shared<detail::StripeDictionaryFactory>();
  }
  const bool inserted =
      factory_->generators.emplace(dictionaryStreamId, std::move(generator))
          .second;
  NIMBLE_CHECK(
      inserted,
      "Stripe dictionary stream {} is already registered.",
      dictionaryStreamId);
  auto entry = std::make_shared<Entry>(factory_, dictionaryStreamId);
  entries_.emplace(dictionaryStreamId, entry);
  return entry;
}

void StripeDictionaryCache::clear() {
  entries_.clear();
  factory_.reset();
}

} // namespace facebook::nimble
