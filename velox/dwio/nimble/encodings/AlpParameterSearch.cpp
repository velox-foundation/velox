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

#include "velox/dwio/nimble/encodings/AlpParameterSearch.h"

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <tuple>

#include "velox/common/base/BitUtil.h"
#include "velox/dwio/nimble/encodings/ALPEncoding.h"
#include "velox/dwio/nimble/encodings/AlpParameterCache.h"

namespace facebook::nimble {

namespace {

// Size of the subset of the sample search() tries every pair on. Trying every
// pair on the whole sample costs about as much as encoding a stripe.
constexpr uint32_t kSearchSubsetSize{64};

// Scales whose best pair search() compares on the whole sample.
constexpr size_t kNumCandidates{5};

// Estimated bits per value by which the pair selected among reused candidates
// may exceed the full search that found them. Beyond it the data has changed,
// and a full search replaces the candidates.
constexpr double kReusedCandidatesSlackBitsPerValue{1.0};

// Describes how a sample encodes under one (exponent, factor) pair.
struct EncodedSampleStats {
  // Values the pair cannot represent exactly.
  uint32_t exceptionCount{0};
  // Smallest ZigZag integer of a representable value.
  uint64_t minZigZag{std::numeric_limits<uint64_t>::max()};
  // Largest ZigZag integer of a representable value.
  uint64_t maxZigZag{0};
};

// Estimates the encoded bits of 'numValues' values from their stats under one
// pair. Each value costs the bit width of the integer range, and each
// exception costs 'exceptionBits'.
uint64_t estimateBits(
    const EncodedSampleStats& stats,
    uint32_t numValues,
    uint64_t exceptionBits) {
  // Exceptions encode as zero, which widens the integer range.
  const uint64_t minEncoded = stats.exceptionCount == 0 ? stats.minZigZag : 0;
  const uint64_t bitWidth = 64 - std::countl_zero(stats.maxZigZag - minEncoded);
  return bitWidth * numValues + stats.exceptionCount * exceptionBits;
}

// Estimated bits at which search() abandons a pair, with the terms
// estimateBits() prices it by.
struct AbandonBound {
  // Values the estimate prices: the size of the search subset.
  uint32_t numValues;
  // Estimated bits of one exception.
  uint64_t exceptionBits;
  // Estimated bits of the best pair of the same scale so far.
  uint64_t abandonAtBits;
};

// Returns the stats of 'logicalValues' under (exponent, factor), from the
// vectorized transform with a scalar tail.
//
// With a 'bound', returns nullopt once the values transformed so far include
// an exception and estimateBits() of them reaches 'bound->abandonAtBits'.
// Later values only widen the integer range and add exceptions, so the
// estimate over all values is at least as large: the pair cannot beat the
// bound, and with an exception it does not represent every value either.
template <typename T>
std::optional<EncodedSampleStats> exponentFactorStats(
    std::span<const T> logicalValues,
    const typename ALPEncoding<T>::physicalType* physicalValues,
    AlpParameters parameters,
    const AbandonBound* bound) {
  using Alp = ALPEncoding<T>;
  const double exponentMultiplier = Alp::kPow10Double[parameters.exponent];
  const double factorMultiplier = Alp::kPow10Double[parameters.factor];
  EncodedSampleStats stats;
  const auto add = [&](bool representable, uint64_t zigZag) {
    if (!representable) {
      ++stats.exceptionCount;
      return;
    }
    stats.minZigZag = std::min(stats.minZigZag, zigZag);
    stats.maxZigZag = std::max(stats.maxZigZag, zigZag);
  };
  const auto reachedBound = [&]() {
    return bound != nullptr && stats.exceptionCount > 0 &&
        estimateBits(stats, bound->numValues, bound->exceptionBits) >=
        bound->abandonAtBits;
  };
  alignas(64) uint64_t zigZagLanes[Alp::kBatchSize];
  alignas(64) bool okLanes[Alp::kBatchSize];
  size_t i{0};
  for (; i + Alp::kBatchSize <= logicalValues.size(); i += Alp::kBatchSize) {
    Alp::batchTransform(
        logicalValues.data() + i,
        physicalValues + i,
        exponentMultiplier,
        factorMultiplier,
        zigZagLanes,
        okLanes);
    for (size_t lane = 0; lane < Alp::kBatchSize; ++lane) {
      add(okLanes[lane], zigZagLanes[lane]);
    }
    if (reachedBound()) {
      return std::nullopt;
    }
  }
  for (; i < logicalValues.size(); ++i) {
    uint64_t zigZag{0};
    const bool representable = Alp::scalarTransformOne(
        logicalValues[i],
        physicalValues[i],
        exponentMultiplier,
        factorMultiplier,
        zigZag);
    add(representable, zigZag);
  }
  return stats;
}

template <typename T>
const typename ALPEncoding<T>::physicalType* physicalValues(
    std::span<const T> logicalValues) {
  return EncodingPhysicalType<T>::asEncodingPhysicalTypeSpan(logicalValues)
      .data();
}

// Returns 'numValues' evenly spaced values of 'sample', or 'sample' itself
// when it has no more values.
template <typename T>
std::vector<T> evenlySpacedSubset(
    std::span<const T> sample,
    uint32_t numValues) {
  const auto sampleSize = static_cast<uint32_t>(sample.size());
  std::vector<T> subset;
  subset.reserve(std::min(sampleSize, numValues));
  if (sampleSize <= numValues) {
    subset.assign(sample.begin(), sample.end());
    return subset;
  }
  for (uint32_t i = 0; i < numValues; ++i) {
    subset.push_back(sample[uint64_t{i} * sampleSize / numValues]);
  }
  return subset;
}

} // namespace

template <typename T>
AlpParameterSearch<T>::AlpParameterSearch(
    std::span<const T> sample,
    uint64_t exceptionBits)
    : sample_{sample}, exceptionBits_{exceptionBits} {
  NIMBLE_CHECK(!sample_.empty(), "ALP parameter search requires values.");
}

template <typename T>
uint64_t AlpParameterSearch<T>::exceptionBits(
    uint32_t rowCount,
    const Encoding::Options& options) {
  NIMBLE_CHECK_GT(
      rowCount, 0, "ALP prices the exceptions of a non-empty stream");
  int positionBits = velox::bits::bitsRequired(rowCount - 1);
  if (!options.fixedBitWidthUseExactBits) {
    positionBits = velox::bits::roundUp(positionBits, 8);
  }
  return sizeof(typename ALPEncoding<T>::physicalType) * 8 + positionBits;
}

template <typename T>
AlpParameters AlpParameterSearch<T>::select(AlpParameterCache* cache) const {
  if (cache == nullptr) {
    return search().selected.parameters;
  }
  const auto sampleBytes = std::as_bytes(sample_);
  if (const auto remembered = cache->find(sampleBytes, exceptionBits_)) {
    return *remembered;
  }
  const auto selected = selectWithCandidates(*cache);
  cache->add(sampleBytes, exceptionBits_, selected);
  return selected;
}

template <typename T>
AlpParameters AlpParameterSearch<T>::selectWithCandidates(
    AlpParameterCache& cache) const {
  if (const auto* reused = cache.reuseCandidates()) {
    const auto selected = selectAmong(reused->pairs);
    if (selected.numBits <=
        (reused->bitsPerValue + kReusedCandidatesSlackBitsPerValue) *
            sample_.size()) {
      return selected.parameters;
    }
  }
  auto result = search();
  cache.setCandidates({
      .pairs = std::move(result.candidates),
      .bitsPerValue =
          static_cast<double>(result.selected.numBits) / sample_.size(),
  });
  return result.selected.parameters;
}

template <typename T>
typename AlpParameterSearch<T>::Result AlpParameterSearch<T>::search() const {
  using Alp = ALPEncoding<T>;
  const auto subset = evenlySpacedSubset(sample_, kSearchSubsetSize);
  const auto subsetSize = static_cast<uint32_t>(subset.size());
  const std::span<const T> subsetValues{subset};
  const auto* subsetPhysicalValues = physicalValues(subsetValues);

  // Keep one candidate per decimal scale for the full-sample comparison.
  // Within a scale, equal costs keep the first pair visited.
  std::array<std::optional<AlpParameterCost>, Alp::kMaxExponent + 1>
      bestPerScale;
  // Smallest scale that represents every value of the subset. A scale at
  // least as large makes integers at least as large and has no fewer
  // exceptions, so it cannot encode smaller.
  int fullyRepresentedScale{Alp::kMaxExponent + 1};
  for (int exponent = 0; exponent <= Alp::kMaxExponent; ++exponent) {
    for (int factor = 0; factor <= std::min(exponent, Alp::kMaxFactor);
         ++factor) {
      const int scale = exponent - factor;
      if (scale >= fullyRepresentedScale) {
        continue;
      }
      auto& best = bestPerScale[scale];
      const AbandonBound bound{
          .numValues = subsetSize,
          .exceptionBits = exceptionBits_,
          .abandonAtBits = best.has_value()
              ? best->numBits
              : std::numeric_limits<uint64_t>::max(),
      };
      const AlpParameters parameters{
          .exponent = static_cast<uint8_t>(exponent),
          .factor = static_cast<uint8_t>(factor),
      };
      const auto stats = exponentFactorStats<T>(
          subsetValues, subsetPhysicalValues, parameters, &bound);
      if (!stats.has_value()) {
        continue;
      }
      const uint64_t numBits = estimateBits(*stats, subsetSize, exceptionBits_);
      if (!best.has_value() || numBits < best->numBits) {
        best = AlpParameterCost{.parameters = parameters, .numBits = numBits};
      }
      if (stats->exceptionCount == 0) {
        fullyRepresentedScale = std::min(fullyRepresentedScale, scale);
      }
    }
  }

  std::vector<AlpParameterCost> scaleBests;
  scaleBests.reserve(bestPerScale.size());
  for (const auto& best : bestPerScale) {
    if (best.has_value()) {
      scaleBests.push_back(*best);
    }
  }
  const auto numCandidates = std::min(scaleBests.size(), kNumCandidates);
  std::partial_sort(
      scaleBests.begin(),
      scaleBests.begin() + numCandidates,
      scaleBests.end(),
      [](const AlpParameterCost& lhs, const AlpParameterCost& rhs) {
        return std::tie(
                   lhs.numBits,
                   lhs.parameters.exponent,
                   lhs.parameters.factor) <
            std::tie(
                   rhs.numBits, rhs.parameters.exponent, rhs.parameters.factor);
      });

  Result result;
  result.candidates.reserve(numCandidates);
  for (size_t i = 0; i < numCandidates; ++i) {
    result.candidates.push_back(scaleBests[i].parameters);
  }
  result.selected = selectAmong(result.candidates);
  return result;
}

template <typename T>
AlpParameterCost AlpParameterSearch<T>::selectAmong(
    std::span<const AlpParameters> pairs) const {
  const auto* samplePhysicalValues = physicalValues(sample_);
  const auto numValues = static_cast<uint32_t>(sample_.size());
  AlpParameterCost best;
  for (const auto& pair : pairs) {
    const auto stats = exponentFactorStats<T>(
        sample_, samplePhysicalValues, pair, /*bound=*/nullptr);
    const uint64_t numBits = estimateBits(*stats, numValues, exceptionBits_);
    if (std::tie(numBits, pair.exponent, pair.factor) <
        std::tie(
            best.numBits, best.parameters.exponent, best.parameters.factor)) {
      best = {.parameters = pair, .numBits = numBits};
    }
  }
  return best;
}

template class AlpParameterSearch<float>;
template class AlpParameterSearch<double>;

} // namespace facebook::nimble
