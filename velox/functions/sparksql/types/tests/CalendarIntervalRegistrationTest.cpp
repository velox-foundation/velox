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

#include "velox/common/base/tests/GTestUtils.h"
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
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(1, 2, 1'000'000).pack()}, CALENDAR_INTERVAL());
  auto input = makeRowVector({values});
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast::fixedRowSize(asRowType(input->type())),
      "No UnsafeRow codec registered for INTERVAL");
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast{input}, "No UnsafeRow codec registered for INTERVAL");
  VELOX_ASSERT_THROW(
      (row::UnsafeRowFast{makeRowVector({makeArrayVector({0}, values)})}),
      "No UnsafeRow codec registered for INTERVAL");
  std::vector<char> bytes(32, 0);
  std::vector<char*> rows{bytes.data()};
  VELOX_ASSERT_THROW(
      row::UnsafeRowFast::deserialize(rows, asRowType(input->type()), pool()),
      "No UnsafeRow codec registered for INTERVAL");

  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);

  registerCalendarIntervalType();
  EXPECT_EQ(getCustomType("INTERVAL", {}), CALENDAR_INTERVAL());
  EXPECT_NE(getCustomTypeCastOperator("INTERVAL"), nullptr);
}

} // namespace
} // namespace facebook::velox
