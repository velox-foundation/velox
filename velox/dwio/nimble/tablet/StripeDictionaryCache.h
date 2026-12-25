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

#include <memory>

#include "folly/Function.h"
#include "folly/container/F14Map.h"
#include "folly/synchronization/CallOnce.h"

namespace facebook::nimble {

class SharedDictionaryAlphabet;

namespace detail {
struct StripeDictionaryFactory;
} // namespace detail

/// The shared dictionary alphabets of one stripe, one per stripe dictionary
/// stream. Each dictionary stream is registered once with a generator, and its
/// alphabet is built on the first request. The value streams bound to one
/// dictionary stream, such as the keys of a flat map sharing one dictionary,
/// therefore build one alphabet between them.
///
/// Registration and lookup are not thread-safe and happen while the stripe's
/// streams are set up. Entry::alphabet() is thread-safe, since value streams
/// decode on different threads. A velox::CachedFactory keyed by dictionary
/// stream ID builds each alphabet once.
class StripeDictionaryCache {
 public:
  using AlphabetGenerator =
      folly::Function<std::shared_ptr<const SharedDictionaryAlphabet>()>;

  /// One registered dictionary stream. Value streams hold it until they decode
  /// their first chunk, so it outlives the cache.
  class Entry {
   public:
    Entry(
        std::shared_ptr<detail::StripeDictionaryFactory> factory,
        uint32_t dictionaryStreamId);

    /// Returns the alphabet, building it on the first call. If the build
    /// throws, that call throws its error and later calls throw that the
    /// stream failed to load earlier: the generator may have consumed its
    /// input, so it is not run again.
    std::shared_ptr<const SharedDictionaryAlphabet> alphabet();

   private:
    const std::shared_ptr<detail::StripeDictionaryFactory> factory_;
    const uint32_t dictionaryStreamId_;
    // The alphabet once built. Every value stream bound to the dictionary
    // stream holds this entry, so the factory runs once per dictionary.
    std::shared_ptr<const SharedDictionaryAlphabet> alphabet_;
    folly::once_flag onceFlag_;
  };

  /// Returns the entry of |dictionaryStreamId|, or nullptr when it is not
  /// registered.
  std::shared_ptr<Entry> find(uint32_t dictionaryStreamId) const;

  /// Returns whether |dictionaryStreamId| is registered.
  bool contains(uint32_t dictionaryStreamId) const;

  /// Registers |dictionaryStreamId|, whose alphabet |generator| builds, and
  /// returns its entry. The stream must not be registered yet.
  std::shared_ptr<Entry> registerDictionary(
      uint32_t dictionaryStreamId,
      AlphabetGenerator generator);

  /// Drops every entry, such as when the reader moves to the next stripe.
  void clear();

 private:
  // Created on the first registration. Entries share it, so they outlive the
  // cache.
  std::shared_ptr<detail::StripeDictionaryFactory> factory_;
  // One entry per registered dictionary stream, which find() hands to every
  // value stream bound to it.
  folly::F14FastMap<uint32_t, std::shared_ptr<Entry>> entries_;
};

} // namespace facebook::nimble
