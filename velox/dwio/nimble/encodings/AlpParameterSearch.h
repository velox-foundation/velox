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
#include <limits>
#include <span>
#include <vector>

#include "velox/dwio/nimble/encodings/common/Encoding.h"

namespace facebook::nimble {

class AlpParameterCache;

/// The exponent and factor determine the decimal scale (exponent - factor).
/// Pairs at the same scale can differ in how many values round-trip exactly
/// because the floating-point transform depends on both parameters.
struct AlpParameters {
  uint8_t exponent{0};
  uint8_t factor{0};

  bool operator==(const AlpParameters& other) const = default;
};

/// An ALP pair and the estimated bits it encodes a sample in.
struct AlpParameterCost {
  AlpParameters parameters;
  uint64_t numBits{std::numeric_limits<uint64_t>::max()};
};

/// Selects the ALP (exponent, factor) pair for one sample of float or double
/// values: the pair with the fewest estimated encoded bits. Each value costs
/// the bit width of the pair's integer range, and each value the pair cannot
/// restore exactly costs the bits of an exception.
///
/// select() is the entry point. Without a cache it is search(), which tries
/// every pair the way the ALP paper does: every pair on a small subset of the
/// sample, then the best pairs of the few best scales on the whole sample.
/// With an AlpParameterCache, it first returns a pair remembered for the same
/// sample, then compares the candidates the cache lets it reuse, and searches
/// every pair only when neither applies.
///
/// Holds a view of the sample: it must outlive the search.
template <typename T>
class AlpParameterSearch {
 public:
  /// Result of search().
  struct Result {
    /// Pairs compared on the whole sample: the best pair of each of the few
    /// scales with the fewest bits on the search subset, fewest bits first.
    std::vector<AlpParameters> candidates;
    /// The candidate with the fewest bits on the whole sample.
    AlpParameterCost selected;
  };

  /// Searches 'sample', logical values, pricing each exception at
  /// 'exceptionBits' (see exceptionBits()). The caller must keep the sample
  /// alive for the lifetime of the search.
  AlpParameterSearch(std::span<const T> sample, uint64_t exceptionBits);

  /// Returns the estimated bits of one exception of a stream of 'rowCount'
  /// values: its raw value, and its position as FixedBitWidth over 'rowCount'
  /// rows, rounded up to a byte unless 'options' asks for exact bits.
  static uint64_t exceptionBits(
      uint32_t rowCount,
      const Encoding::Options& options);

  /// Selects the pair, through 'cache' when it is not null. Without a cache,
  /// or with one that keeps no candidates, it is the pair search() selects.
  AlpParameters select(AlpParameterCache* cache) const;

  /// Ranks eligible pairs on a subset, then scores the finalists on the full
  /// sample. A scale that round-trips every value in the subset prunes
  /// remaining pairs at that scale or higher.
  Result search() const;

  /// Returns the pair of 'pairs' with the fewest estimated bits on the whole
  /// sample. Equal bits keep the smaller exponent, then the smaller factor.
  AlpParameterCost selectAmong(std::span<const AlpParameters> pairs) const;

 private:
  // Selects among the candidates 'cache' lets this search reuse, unless they
  // cost clearly more than when found, else by search(), keeping its
  // candidates in 'cache'.
  AlpParameters selectWithCandidates(AlpParameterCache& cache) const;

  std::span<const T> sample_;
  uint64_t exceptionBits_;
};

} // namespace facebook::nimble
