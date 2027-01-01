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

#include <optional>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/Types.h"

namespace facebook::nimble {

/// Encodings the streams of a white-box column select from: the candidate
/// encodings component of a white-box column config.
///
/// The candidates are read factors, each an encoding with the weight its
/// decode cost puts on its stored bytes, followed by extra lightweight
/// encodings at read factor 1.0, which compete on stored bytes alone. None of
/// them needs a general-purpose compressor.
struct WhiteBoxCandidates {
  /// Returns the lightweight encodings white-box streams select besides the
  /// read factors' by default: Dictionary, MainlyConstant, Varint, ALP, ALPRD,
  /// BlockBitPacking and BlockBitPackingV2.
  static std::vector<EncodingType> defaultExtraEncodings();

  /// Returns the read factors the streams select from: 'readFactors', or
  /// 'tableReadFactors' when unset, followed by each of 'extraEncodings' they
  /// do not list, at 1.0. For example, Trivial=0.5;RLE=0.9 with extra
  /// encodings {RLE, ALP} gives Trivial=0.5;RLE=0.9;ALP=1.0.
  std::vector<std::pair<EncodingType, float>> resolve(
      const std::vector<std::pair<EncodingType, float>>& tableReadFactors)
      const;

  bool operator==(const WhiteBoxCandidates& other) const = default;

  /// Read factors of the column. Unset: the table's, i.e. those of the
  /// writer's encoding selection.
  std::optional<std::vector<std::pair<EncodingType, float>>> readFactors{};

  /// Encodings selected besides those of the read factors, at read factor
  /// 1.0.
  std::vector<EncodingType> extraEncodings{defaultExtraEncodings()};
};

} // namespace facebook::nimble
