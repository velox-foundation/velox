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
#include "velox/dwio/nimble/writer/WhiteBoxCandidates.h"

#include <algorithm>

namespace facebook::nimble {

std::vector<EncodingType> WhiteBoxCandidates::defaultExtraEncodings() {
  return {
      EncodingType::Dictionary,
      EncodingType::MainlyConstant,
      EncodingType::Varint,
      EncodingType::ALP,
      EncodingType::ALPRD,
      EncodingType::BlockBitPacking,
      EncodingType::BlockBitPackingV2,
  };
}

std::vector<std::pair<EncodingType, float>> WhiteBoxCandidates::resolve(
    const std::vector<std::pair<EncodingType, float>>& tableReadFactors) const {
  auto resolved = readFactors.value_or(tableReadFactors);
  for (const auto encoding : extraEncodings) {
    const bool listed = std::any_of(
        resolved.begin(), resolved.end(), [&](const auto& readFactor) {
          return readFactor.first == encoding;
        });
    if (!listed) {
      resolved.emplace_back(encoding, 1.0f);
    }
  }
  return resolved;
}

} // namespace facebook::nimble
