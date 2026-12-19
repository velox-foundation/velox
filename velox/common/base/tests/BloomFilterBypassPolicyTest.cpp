/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include "velox/common/base/BloomFilterBypassPolicy.h"

#include <limits>

#include <gtest/gtest.h>

namespace facebook::velox {
namespace {

using Decision = BloomFilterBypassPolicy::Decision;

TEST(BloomFilterBypassPolicyTest, bypassAtThreshold) {
  BloomFilterBypassPolicy filter(4, 50);
  filter.observe(0, 0);
  EXPECT_EQ(filter.decision(), Decision::kSampling);
  EXPECT_EQ(filter.observe(2, 1), Decision::kSampling);
  EXPECT_EQ(filter.observe(2, 1), Decision::kBypass);
  filter.observe(4, 0);
  EXPECT_EQ(filter.decision(), Decision::kBypass);
}

TEST(BloomFilterBypassPolicyTest, keepBelowThreshold) {
  BloomFilterBypassPolicy filter(4, 50);
  filter.observe(2, 1);
  EXPECT_EQ(filter.observe(2, 0), Decision::kKeep);
  EXPECT_EQ(filter.observe(4, 4), Decision::kKeep);
}

TEST(BloomFilterBypassPolicyTest, crossingBatchUsesWideCounts) {
  constexpr auto kMaxRows = std::numeric_limits<uint64_t>::max();
  BloomFilterBypassPolicy filter(kMaxRows, 100);
  filter.observe(kMaxRows - 1, kMaxRows - 1);
  EXPECT_EQ(filter.decision(), Decision::kSampling);
  filter.observe(3, 2);
  EXPECT_EQ(filter.decision(), Decision::kKeep);

  BloomFilterBypassPolicy allAccepted(kMaxRows, 100);
  allAccepted.observe(kMaxRows - 1, kMaxRows - 1);
  EXPECT_EQ(allAccepted.decision(), Decision::kSampling);
  allAccepted.observe(3, 3);
  EXPECT_EQ(allAccepted.decision(), Decision::kBypass);

  BloomFilterBypassPolicy belowHalf(kMaxRows, 50);
  belowHalf.observe(kMaxRows - 1, (kMaxRows - 1) / 2);
  belowHalf.observe(3, 0);
  EXPECT_EQ(belowHalf.decision(), Decision::kKeep);
}

} // namespace
} // namespace facebook::velox
