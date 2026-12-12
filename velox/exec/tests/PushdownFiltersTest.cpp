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

#include <gtest/gtest.h>

#include "velox/exec/Driver.h"
#include "velox/type/Filter.h"

namespace facebook::velox::exec {
namespace {

TEST(PushdownFiltersTest, onlyUnmergedBindingIsAdvisory) {
  PushdownFilters target;
  const auto advisory = std::make_shared<common::BigintRange>(1, 5, false);
  target.mergeFilter(0, advisory, true);
  EXPECT_TRUE(target.isAdvisory(0));
  EXPECT_EQ(target.filters.at(0), advisory);

  const auto mandatory = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(1, mandatory);
  EXPECT_TRUE(target.isAdvisory(0));
  EXPECT_FALSE(target.isAdvisory(1));

  target.mergeFilter(0, mandatory);
  EXPECT_FALSE(target.isAdvisory(0));
  EXPECT_FALSE(target.filters.at(0)->testInt64(1));
  EXPECT_TRUE(target.filters.at(0)->testInt64(4));
  EXPECT_FALSE(target.filters.at(0)->testInt64(7));
}

TEST(PushdownFiltersTest, mergedBindingCannotBecomeAdvisory) {
  PushdownFilters target;
  const auto first = std::make_shared<common::BigintRange>(1, 5, false);
  const auto second = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(0, first);
  target.mergeFilter(0, second, true);
  EXPECT_FALSE(target.isAdvisory(0));
  EXPECT_FALSE(target.filters.at(0)->testInt64(1));
  EXPECT_TRUE(target.filters.at(0)->testInt64(4));
  EXPECT_FALSE(target.filters.at(0)->testInt64(7));

  target.mergeFilter(1, first, true);
  target.mergeFilter(1, second, true);
  EXPECT_FALSE(target.isAdvisory(1));
  EXPECT_FALSE(target.filters.at(1)->testInt64(1));
  EXPECT_TRUE(target.filters.at(1)->testInt64(4));
  EXPECT_FALSE(target.filters.at(1)->testInt64(7));
}

} // namespace
} // namespace facebook::velox::exec
