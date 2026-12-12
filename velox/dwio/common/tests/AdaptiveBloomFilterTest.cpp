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

#include "velox/dwio/common/AdaptiveBloomFilter.h"

#include <limits>

#include <gtest/gtest.h>

namespace facebook::velox::dwio::common {
namespace {

using Decision = AdaptiveBloomFilter::Decision;

TEST(AdaptiveBloomFilterTest, bypassAtThreshold) {
  AdaptiveBloomFilter filter(4, 50);
  filter.observe(0, 0);
  EXPECT_EQ(filter.decision(), Decision::kSampling);
  filter.observe(2, 1);
  EXPECT_EQ(filter.decision(), Decision::kSampling);
  filter.observe(2, 1);
  EXPECT_EQ(filter.decision(), Decision::kBypass);
  filter.observe(4, 0);
  EXPECT_EQ(filter.decision(), Decision::kBypass);
}

TEST(AdaptiveBloomFilterTest, keepBelowThreshold) {
  AdaptiveBloomFilter filter(4, 50);
  filter.observe(2, 1);
  filter.observe(2, 0);
  EXPECT_EQ(filter.decision(), Decision::kKeep);
  filter.observe(4, 4);
  EXPECT_EQ(filter.decision(), Decision::kKeep);
}

TEST(AdaptiveBloomFilterTest, crossingBatchUsesWideCounts) {
  constexpr auto kMaxRows = std::numeric_limits<uint64_t>::max();
  AdaptiveBloomFilter filter(kMaxRows, 100);
  filter.observe(kMaxRows - 1, kMaxRows - 1);
  EXPECT_EQ(filter.decision(), Decision::kSampling);
  filter.observe(3, 2);
  EXPECT_EQ(filter.decision(), Decision::kKeep);

  AdaptiveBloomFilter allAccepted(kMaxRows, 100);
  allAccepted.observe(kMaxRows - 1, kMaxRows - 1);
  EXPECT_EQ(allAccepted.decision(), Decision::kSampling);
  allAccepted.observe(3, 3);
  EXPECT_EQ(allAccepted.decision(), Decision::kBypass);

  AdaptiveBloomFilter belowHalf(kMaxRows, 50);
  belowHalf.observe(kMaxRows - 1, (kMaxRows - 1) / 2);
  belowHalf.observe(3, 0);
  EXPECT_EQ(belowHalf.decision(), Decision::kKeep);
}

} // namespace
} // namespace facebook::velox::dwio::common
