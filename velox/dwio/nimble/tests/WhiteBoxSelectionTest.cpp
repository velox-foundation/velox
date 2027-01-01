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
#include "velox/dwio/nimble/writer/WhiteBoxSelection.h"

#include <gtest/gtest.h>

namespace facebook::nimble {
namespace {

using ReadFactors = std::vector<std::pair<EncodingType, float>>;

const ReadFactors kReadFactors{
    {EncodingType::Constant, 1.0f},
    {EncodingType::Trivial, 0.5f},
    {EncodingType::FixedBitWidth, 0.8f},
    {EncodingType::RLE, 0.9f},
};

const ReadFactors kStoredBytesReadFactors{
    {EncodingType::Constant, 1.0f},
    {EncodingType::Trivial, 1.0f},
    {EncodingType::FixedBitWidth, 1.0f},
    {EncodingType::RLE, 0.9f},
};

TEST(WhiteBoxSelectionTest, storedBytesReadFactors) {
  EXPECT_EQ(
      WhiteBoxSelection::storedBytesReadFactors(kReadFactors),
      kStoredBytesReadFactors);
}

TEST(WhiteBoxSelectionTest, policiesCompareStoredBytes) {
  const auto policy =
      WhiteBoxSelection{}.policyCreator(kReadFactors)(DataType::Int32);
  const auto* manual =
      dynamic_cast<const ManualEncodingSelectionPolicy<int32_t>*>(policy.get());
  ASSERT_NE(manual, nullptr);
  EXPECT_EQ(manual->candidateEncodingReadFactors(), kStoredBytesReadFactors);
}

} // namespace
} // namespace facebook::nimble
