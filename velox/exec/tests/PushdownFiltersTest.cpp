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

#include <map>

#include "velox/exec/Driver.h"
#include "velox/type/Filter.h"

namespace facebook::velox::exec {
namespace {

TEST(PushdownFiltersTest, versionTracksLastMergeOnEachChannel) {
  PushdownFilters target;
  const auto first = std::make_shared<common::BigintRange>(1, 5, false);
  const auto second = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(0, first, true);
  const auto initial = target.version;
  EXPECT_GT(initial, 0);
  EXPECT_EQ(target.binding(0).version, initial);

  target.mergeFilter(1, second);
  const auto other = target.version;
  EXPECT_GT(other, initial);
  EXPECT_EQ(target.binding(0).version, initial);
  EXPECT_EQ(target.binding(1).version, other);

  target.mergeFilter(0, second);
  EXPECT_GT(target.version, other);
  EXPECT_EQ(target.binding(0).version, target.version);
  EXPECT_EQ(target.binding(1).version, other);
  EXPECT_FALSE(target.binding(0).advisory);
}

TEST(PushdownFiltersTest, onlyUnmergedBindingIsAdvisory) {
  PushdownFilters target;
  const auto advisory = std::make_shared<common::BigintRange>(1, 5, false);
  target.mergeFilter(0, advisory, true);
  EXPECT_TRUE(target.binding(0).advisory);
  EXPECT_EQ(target.binding(0).filter, advisory);

  const auto mandatory = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(1, mandatory);
  EXPECT_TRUE(target.binding(0).advisory);
  EXPECT_FALSE(target.binding(1).advisory);

  target.mergeFilter(0, mandatory);
  EXPECT_FALSE(target.binding(0).advisory);
  EXPECT_FALSE(target.binding(0).filter->testInt64(1));
  EXPECT_TRUE(target.binding(0).filter->testInt64(4));
  EXPECT_FALSE(target.binding(0).filter->testInt64(7));
}

TEST(PushdownFiltersTest, mergedBindingCannotBecomeAdvisory) {
  PushdownFilters target;
  const auto first = std::make_shared<common::BigintRange>(1, 5, false);
  const auto second = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(0, first);
  target.mergeFilter(0, second, true);
  EXPECT_FALSE(target.binding(0).advisory);
  EXPECT_FALSE(target.binding(0).filter->testInt64(1));
  EXPECT_TRUE(target.binding(0).filter->testInt64(4));
  EXPECT_FALSE(target.binding(0).filter->testInt64(7));

  target.mergeFilter(1, first, true);
  target.mergeFilter(1, second, true);
  EXPECT_FALSE(target.binding(1).advisory);
  EXPECT_FALSE(target.binding(1).filter->testInt64(1));
  EXPECT_TRUE(target.binding(1).filter->testInt64(4));
  EXPECT_FALSE(target.binding(1).filter->testInt64(7));
}

TEST(PushdownFiltersTest, driversDeliverOnlyChangedDynamicBindings) {
  PushdownFilters target;
  PushdownFilters::Cursor first;
  PushdownFilters::Cursor peer;
  using Deliveries = std::map<column_index_t, bool>;
  auto poll = [&](PushdownFilters::Cursor& cursor, bool preloaded = false) {
    Deliveries changes;
    cursor.forEachChanged(
        target,
        !preloaded,
        [&](column_index_t channel,
            const common::FilterPtr& filter,
            bool advisory) {
          EXPECT_EQ(filter, target.binding(channel).filter);
          EXPECT_TRUE(changes.emplace(channel, advisory).second);
        });
    return changes;
  };

  const auto bloom = std::make_shared<common::BigintRange>(1, 5, false);
  const auto required = std::make_shared<common::BigintRange>(3, 7, false);
  target.mergeFilter(0, bloom, true);
  target.dynamicFilteredColumns.insert(0);
  // Static filters are never delivered independently.
  target.mergeFilter(2, required);
  EXPECT_EQ(poll(first), (Deliveries{{0, true}}));
  EXPECT_TRUE(poll(first).empty());

  target.mergeFilter(1, required);
  target.dynamicFilteredColumns.insert(1);
  EXPECT_EQ(poll(first), (Deliveries{{1, false}}));
  EXPECT_EQ(poll(peer), (Deliveries{{0, true}, {1, false}}));

  // Adopting a preloaded data source requires a fresh ordinary install.
  first = {};
  EXPECT_EQ(poll(first, true), (Deliveries{{0, false}, {1, false}}));
  EXPECT_TRUE(poll(first, true).empty());
  // The next regular split restores advisory delivery even at the same version.
  EXPECT_EQ(poll(first), (Deliveries{{0, true}}));

  // A merge by either driver makes the filter mandatory for both.
  target.mergeFilter(0, required);
  EXPECT_EQ(poll(peer), (Deliveries{{0, false}}));
  EXPECT_EQ(poll(first), (Deliveries{{0, false}}));
  EXPECT_TRUE(poll(first).empty());
}

} // namespace
} // namespace facebook::velox::exec
