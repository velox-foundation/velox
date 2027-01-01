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

#include "velox/common/testutil/ScopedTimeZone.h"

#include <cstdint>
#include <cstdlib>
#include <ctime>

#include <gtest/gtest.h>

namespace facebook::velox::common::testutil {
namespace {

// Returns the offset in hours of the local time zone from UTC.
int64_t localOffsetHours() {
  const std::time_t time{0};
  std::tm localTime{};
  localtime_r(&time, &localTime);
  return localTime.tm_gmtoff / 3'600;
}

TEST(ScopedTimeZoneTest, restoresTimeZone) {
  const ScopedTimeZone pacific("PST8");
  EXPECT_EQ(localOffsetHours(), -8);
  {
    const ScopedTimeZone centralEurope("CET-1");
    EXPECT_EQ(localOffsetHours(), 1);
  }
  EXPECT_EQ(localOffsetHours(), -8);
}

TEST(ScopedTimeZoneTest, restoresUnsetTimeZone) {
  // Restores the time zone that this test unsets.
  const ScopedTimeZone pacific("PST8");
  ASSERT_EQ(unsetenv("TZ"), 0);
  {
    const ScopedTimeZone centralEurope("CET-1");
    EXPECT_EQ(localOffsetHours(), 1);
  }
  EXPECT_EQ(std::getenv("TZ"), nullptr);
}

} // namespace
} // namespace facebook::velox::common::testutil
