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
#include "velox/dwio/nimble/writer/WhiteBoxColumnConfig.h"

#include <gtest/gtest.h>

namespace facebook::nimble {
namespace {

using ReadFactors = std::vector<std::pair<EncodingType, float>>;

TEST(WhiteBoxColumnConfigTest, streamsSelectFromResolvedCandidates) {
  const ReadFactors tableReadFactors{
      {EncodingType::Trivial, 0.5f},
      {EncodingType::RLE, 0.9f},
  };
  const WhiteBoxColumnConfig config{
      .candidates = {.extraEncodings = {EncodingType::Varint}},
  };
  const ReadFactors expected{
      {EncodingType::Trivial, 1.0f},
      {EncodingType::RLE, 0.9f},
      {EncodingType::Varint, 1.0f},
  };
  const auto policy =
      config.streamPolicyCreator(tableReadFactors)(DataType::Int64);
  EXPECT_EQ(
      dynamic_cast<const ManualEncodingSelectionPolicy<int64_t>&>(*policy)
          .candidateEncodingReadFactors(),
      expected);
}

} // namespace
} // namespace facebook::nimble
