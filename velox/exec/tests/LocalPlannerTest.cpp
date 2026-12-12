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

#include "velox/exec/LocalPlanner.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

namespace facebook::velox::exec {
namespace {

class LocalPlannerTest : public testing::Test,
                         public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

// A node shares its pipeline with its first source only. LocalPartition,
// LocalMerge and MixedUnion start new pipelines for all of their sources.
TEST_F(LocalPlannerTest, mustStartNewPipeline) {
  auto data = makeRowVector({"a"}, {makeFlatVector<int64_t>({1, 2, 3})});
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto values = [&]() {
    return test::PlanBuilder(planNodeIdGenerator).values({data}).planNode();
  };

  {
    auto plan = test::PlanBuilder(planNodeIdGenerator)
                    .values({data})
                    .limit(0, 10, false)
                    .planNode();
    EXPECT_FALSE(LocalPlanner::mustStartNewPipeline(plan, 0));
  }

  {
    auto build =
        test::PlanBuilder(planNodeIdGenerator)
            .values({makeRowVector({"b"}, {makeFlatVector<int64_t>({1, 2})})})
            .planNode();
    auto plan = test::PlanBuilder(planNodeIdGenerator)
                    .values({data})
                    .hashJoin({"a"}, {"b"}, build, "", {"a", "b"})
                    .planNode();
    EXPECT_FALSE(LocalPlanner::mustStartNewPipeline(plan, 0));
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 1));
  }

  {
    auto plan = test::PlanBuilder(planNodeIdGenerator)
                    .localPartition({"a"}, {values(), values()})
                    .planNode();
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 0));
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 1));
  }

  {
    auto plan = test::PlanBuilder(planNodeIdGenerator)
                    .localMerge({"a"}, {values()})
                    .planNode();
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 0));
  }

  {
    auto plan = test::PlanBuilder(planNodeIdGenerator)
                    .mixedUnion({values(), values()})
                    .planNode();
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 0));
    EXPECT_TRUE(LocalPlanner::mustStartNewPipeline(plan, 1));
  }
}

} // namespace
} // namespace facebook::velox::exec
