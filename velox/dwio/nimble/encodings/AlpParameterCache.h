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

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "velox/dwio/nimble/encodings/AlpParameterSearch.h"

namespace facebook::nimble {

/// State that AlpParameterSearch::select() keeps for one floating-point
/// stream, in two independent parts.
///
/// Searches: the pairs selected for the last kCapacity samples. Encoding one
/// stream searches the same sample several times. For example, when RLE wins
/// for a stream of 100 floats with 60 runs, the 60 run values are searched to
/// estimate RLE's size, again to select the encoding of the run values, and
/// again when ALP encodes them. A search's result depends only on its sample
/// and on the estimated bits of one exception, which together form the key, so
/// a remembered pair is the pair the search would select. Encoded bytes do not
/// change.
///
/// Candidates: when 'maxCandidateReuses' is positive, the candidate pairs of
/// the stream's last full search, which up to that many later searches
/// compare instead of searching every pair, as the ALP paper does across the
/// vectors of a row group. A writer that keeps one cache per stream across
/// stripes then searches each stream fully about once every
/// 'maxCandidateReuses' searches. Reused candidates can select a different
/// pair than a full search would.
///
/// Not thread-safe: one stream encode uses it at a time.
class AlpParameterCache {
 public:
  /// The pairs a full search compared on its whole sample, and the estimated
  /// bits per sampled value of the pair it selected.
  struct Candidates {
    std::vector<AlpParameters> pairs;
    double bitsPerValue{0};
  };

  /// Creates a cache that reuses the candidates of a full search up to
  /// 'maxCandidateReuses' times. 0 keeps no candidates.
  explicit AlpParameterCache(uint32_t maxCandidateReuses);

  /// Returns the pair selected for 'sample', the bytes of the sampled values,
  /// with 'exceptionBits' per exception, if remembered.
  std::optional<AlpParameters> find(
      std::span<const std::byte> sample,
      uint64_t exceptionBits) const;

  /// Remembers that 'parameters' were selected for 'sample' with
  /// 'exceptionBits', replacing the oldest search when full.
  void add(
      std::span<const std::byte> sample,
      uint64_t exceptionBits,
      AlpParameters parameters);

  /// Forgets every search. Keeps the candidates.
  void clearSearches();

  /// Returns the candidates a search may compare instead of searching every
  /// pair, counting one reuse. Returns nullptr when there are none, or when
  /// they were reused 'maxCandidateReuses' times since they were set.
  const Candidates* reuseCandidates();

  /// Keeps the candidates of a full search, replacing earlier ones. Does
  /// nothing when 'maxCandidateReuses' is 0.
  void setCandidates(Candidates candidates);

 private:
  // One remembered search.
  struct Search {
    // Estimated bits of one exception.
    uint64_t exceptionBits{0};
    // Bytes of the sampled values.
    std::string sample;
    // Selected pair.
    AlpParameters parameters;
  };

  // Searches remembered. A stream encode searches a handful of distinct
  // samples: the values, the dictionary alphabet and the run values, and
  // those of their children.
  static constexpr size_t kCapacity{8};

  // Reuses of one set of candidates before a full search replaces them.
  uint32_t maxCandidateReuses_;

  std::vector<Search> searches_;
  // Slot add() replaces next once 'searches_' is full.
  size_t nextSlot_{0};

  std::optional<Candidates> candidates_;
  // Times reuseCandidates() returned 'candidates_'.
  uint32_t numCandidateReuses_{0};
};

} // namespace facebook::nimble
