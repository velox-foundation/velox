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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace facebook::nimble {
namespace {

using ReadFactors = std::vector<std::pair<EncodingType, float>>;

const ReadFactors kTableReadFactors{
    {EncodingType::Trivial, 0.5f},
    {EncodingType::RLE, 0.9f},
};

TEST(WhiteBoxCandidatesTest, defaultsToTableReadFactorsAndLightweightSet) {
  const WhiteBoxCandidates candidates;
  EXPECT_FALSE(candidates.readFactors.has_value());
  EXPECT_THAT(
      candidates.extraEncodings,
      testing::ElementsAre(
          EncodingType::Dictionary,
          EncodingType::MainlyConstant,
          EncodingType::Varint,
          EncodingType::ALP,
          EncodingType::ALPRD,
          EncodingType::BlockBitPacking,
          EncodingType::BlockBitPackingV2));
}

// Extra encodings follow the read factors at 1.0, once each.
TEST(WhiteBoxCandidatesTest, appendsExtraEncodingsNotListed) {
  const WhiteBoxCandidates candidates{
      .extraEncodings = {EncodingType::RLE, EncodingType::ALP},
  };
  const ReadFactors expected{
      {EncodingType::Trivial, 0.5f},
      {EncodingType::RLE, 0.9f},
      {EncodingType::ALP, 1.0f},
  };
  EXPECT_EQ(candidates.resolve(kTableReadFactors), expected);
}

TEST(WhiteBoxCandidatesTest, ownReadFactorsReplaceTableReadFactors) {
  const WhiteBoxCandidates candidates{
      .readFactors = ReadFactors{{EncodingType::Trivial, 1.0f}},
      .extraEncodings = {EncodingType::Varint},
  };
  const ReadFactors expected{
      {EncodingType::Trivial, 1.0f},
      {EncodingType::Varint, 1.0f},
  };
  EXPECT_EQ(candidates.resolve(kTableReadFactors), expected);
}

TEST(WhiteBoxCandidatesTest, noExtraEncodingsKeepsReadFactors) {
  const WhiteBoxCandidates candidates{.extraEncodings = {}};
  EXPECT_EQ(candidates.resolve(kTableReadFactors), kTableReadFactors);
}

} // namespace
} // namespace facebook::nimble
