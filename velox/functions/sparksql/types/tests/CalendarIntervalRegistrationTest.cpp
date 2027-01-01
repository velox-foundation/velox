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

#include "velox/functions/sparksql/types/CalendarInterval.h"
#include "velox/functions/sparksql/types/CalendarIntervalRegistration.h"
#include "velox/row/UnsafeRowFast.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox {
namespace {

class CalendarIntervalRegistrationTest : public testing::Test,
                                         public test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(CalendarIntervalRegistrationTest, explicitRegistration) {
  EXPECT_FALSE(customTypeExists("INTERVAL"));
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(1, 2, 1'000'000).pack(), std::nullopt},
      CALENDAR_INTERVAL());
  auto input = makeRowVector({values});
  ASSERT_EQ(row::UnsafeRowFast::fixedRowSize(asRowType(input->type())), 32);
  row::UnsafeRowFast serializer(input);
  std::vector<std::vector<char>> bytes(2, std::vector<char>(32, 0));
  std::vector<char*> rows;
  for (vector_size_t i = 0; i < input->size(); ++i) {
    EXPECT_EQ(serializer.serialize(i, bytes[i].data()), bytes[i].size());
    rows.push_back(bytes[i].data());
  }
  test::assertEqualVectors(
      input,
      row::UnsafeRowFast::deserialize(rows, asRowType(input->type()), pool()));

  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);

  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);
}

} // namespace
} // namespace facebook::velox
