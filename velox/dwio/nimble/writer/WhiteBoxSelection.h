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

#include <utility>
#include <vector>

#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"

namespace facebook::nimble {

/// How the streams of a white-box column choose among their candidate
/// encodings: the selection component of a white-box column config.
///
/// Selection is the manual policy's: per stream, the candidate with the
/// lowest stored bytes times read factor wins. Under a general-purpose
/// compressor, a Trivial read factor below the others (production uses
/// Trivial=0.5, FixedBitWidth=0.8) stands in for the compression Trivial
/// payloads get. White-box columns have no such compressor, so their
/// selection gives Trivial and FixedBitWidth read factor 1.0 and compares the
/// bytes each encoding stores.
struct WhiteBoxSelection {
  /// Returns 'readFactors' with Trivial and FixedBitWidth at 1.0, so that both
  /// are sized by the bytes they store.
  static std::vector<std::pair<EncodingType, float>> storedBytesReadFactors(
      std::vector<std::pair<EncodingType, float>> readFactors);

  /// Returns the creator of the selection policies of the column's streams:
  /// manual policies without compression that select among
  /// storedBytesReadFactors() of 'readFactors', the column's resolved
  /// candidates.
  EncodingSelectionPolicyCreator policyCreator(
      std::vector<std::pair<EncodingType, float>> readFactors) const;

  bool operator==(const WhiteBoxSelection& other) const = default;
};

} // namespace facebook::nimble
