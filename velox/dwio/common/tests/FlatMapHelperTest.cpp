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

#include "velox/dwio/common/FlatMapHelper.h"

#include <gtest/gtest.h>

#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::dwio::common::flatmap {
namespace {

class FlatMapHelperTest : public testing::Test,
                          public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance({});
  }
};

TEST_F(FlatMapHelperTest, nullRows) {
  const auto source = makeRowVector(
      {
          makeArrayVectorFromJson<int64_t>({"[10]", "[20, 21]", "[]", "[30]"}),
          makeMapVectorFromJson<int64_t, int64_t>(
              {R"({"1": 10})", R"({"2": 20})", "{}", R"({"3": 30})"}),
          makeRowVector({makeMapVectorFromJson<int64_t, int64_t>(
              {R"({"4": 40})", R"({"5": 50})", "{}", R"({"6": 60})"})}),
      },
      [](auto row) { return row == 1 || row == 2; });
  const auto& type = source->type();

  for (bool singleRow : {false, true}) {
    SCOPED_TRACE(singleRow ? "copyOne" : "copy");
    VectorPtr result;
    initializeVector(result, type, *pool(), {source.get()});

    for (vector_size_t row = 0; row < source->size();) {
      const vector_size_t count = !singleRow && row == 1 ? 2 : 1;
      if (singleRow) {
        copyOne(type, *result, row, *source, row);
      } else {
        copy(type, *result, row, *source, row, count);
      }
      row += count;

      // Check child lengths before the next append reads their offsets.
      for (const auto& child : result->as<RowVector>()->children()) {
        ASSERT_EQ(child->size(), row);
      }
    }

    velox::test::assertEqualVectors(source, result);
    result->validate();
  }
}

} // namespace
} // namespace facebook::velox::dwio::common::flatmap
