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
#include "velox/dwio/nimble/writer/WhiteBoxCandidates.h"
#include "velox/dwio/nimble/writer/WhiteBoxSelection.h"

namespace facebook::nimble {

/// Configuration of one white-box column: a top-level column written without
/// a general-purpose compressor (Zstd, MetaInternal, OpenZL, ...), whose
/// streams, including the in-map and value streams of flat map keys met while
/// writing, store lightweight encodings chosen by stored bytes.
///
/// Composes independent components:
/// - 'candidates': the encodings the column's streams select from.
/// - 'selection': how streams choose among the candidates.
///
/// For example, a float column that selects from the table's read factors plus
/// ALP and Dictionary:
///
///   WhiteBoxColumnConfig{
///       .candidates = {.extraEncodings = {EncodingType::ALP,
///                                         EncodingType::Dictionary}},
///   }
struct WhiteBoxColumnConfig {
  /// Returns the creator of the selection policies of the column's streams,
  /// with 'tableReadFactors' standing for unset candidates.readFactors.
  EncodingSelectionPolicyCreator streamPolicyCreator(
      const std::vector<std::pair<EncodingType, float>>& tableReadFactors)
      const;

  bool operator==(const WhiteBoxColumnConfig& other) const = default;

  WhiteBoxCandidates candidates{};
  WhiteBoxSelection selection{};
};

} // namespace facebook::nimble
