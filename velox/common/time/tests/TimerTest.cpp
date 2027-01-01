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
#include "velox/common/time/Timer.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/testutil/ScopedTimeZone.h"

namespace facebook::velox {
namespace {

using common::testutil::ScopedTimeZone;
using std::chrono::milliseconds;

constexpr int64_t kHourMs{3'600'000};

TEST(TimerTest, localTimeNow) {
  struct TestParam {
    // Gives the time to add to the local time to get UTC.
    std::string timeZone;
    // Time to add to UTC to get the local time.
    int64_t offsetMs;
  };
  const std::vector<TestParam> testSettings{
      {"UTC0", 0},
      {"PST8", -8 * kHourMs},
      {"IST-5:30", 5 * kHourMs + kHourMs / 2},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.timeZone);
    const ScopedTimeZone timeZone(testData.timeZone);

    const auto startMs = static_cast<int64_t>(EpochTime::now<milliseconds>()) +
        testData.offsetMs;
    const auto localTimeMs = LocalTime::now<milliseconds>();
    const auto hour = LocalTime::hour();
    const auto endMs = static_cast<int64_t>(EpochTime::now<milliseconds>()) +
        testData.offsetMs;

    EXPECT_GE(localTimeMs, startMs);
    EXPECT_LE(localTimeMs, endMs);
    // The hour may change while the test runs.
    EXPECT_THAT(
        hour, testing::AnyOf(startMs / kHourMs % 24, endMs / kHourMs % 24));
  }
}

// The offset from UTC is the one at the local time, whatever it is now.
TEST(TimerTest, localTimeToEpoch) {
  const std::string kPacific{"PST8PDT,M3.2.0,M11.1.0"};
  const std::string kCentralEurope{"CET-1CEST,M3.5.0,M10.5.0/3"};

  struct TestParam {
    std::string timeZone;
    int64_t epochSeconds;
    // Time to add to UTC to get the local time then.
    int64_t offsetHours;
  };
  // Times just before and after daylight saving time starts and ends.
  const std::vector<TestParam> testSettings{
      // 2026-03-08 01:30 PST and 03:30 PDT.
      {kPacific, 1'772'962'200, -8},
      {kPacific, 1'772'965'800, -7},
      // 2026-11-01 00:30 PDT and 02:30 PST.
      {kPacific, 1'793'518'200, -7},
      {kPacific, 1'793'529'000, -8},
      // 2026-03-29 01:30 CET and 03:30 CEST.
      {kCentralEurope, 1'774'744'200, 1},
      {kCentralEurope, 1'774'747'800, 2},
      // 2026-10-25 01:30 CEST and 03:30 CET.
      {kCentralEurope, 1'792'884'600, 2},
      {kCentralEurope, 1'792'895'400, 1},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.epochSeconds);
    const ScopedTimeZone timeZone(testData.timeZone);
    const auto epochMs = testData.epochSeconds * 1'000 + 789;
    EXPECT_EQ(
        LocalTime::toEpochMs(epochMs + testData.offsetHours * kHourMs),
        epochMs);
  }
}

} // namespace
} // namespace facebook::velox
