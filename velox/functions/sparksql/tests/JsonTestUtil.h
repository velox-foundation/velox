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
#pragma once

#include <gtest/gtest.h>
#include <optional>

#include "velox/core/Expressions.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"
#include "velox/type/TimestampConversion.h"
#include "velox/type/tz/TimeZoneMap.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::functions::sparksql::test {

constexpr float kNaNFloat = std::numeric_limits<float>::quiet_NaN();
constexpr float kInfFloat = std::numeric_limits<float>::infinity();
constexpr double kNaNDouble = std::numeric_limits<double>::quiet_NaN();
constexpr double kInfDouble = std::numeric_limits<double>::infinity();

inline core::CallTypedExprPtr createFromJson(const TypePtr& outputType) {
  std::vector<core::TypedExprPtr> inputs = {
      std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0")};

  return std::make_shared<const core::CallTypedExpr>(
      outputType, std::move(inputs), "from_json");
}

inline core::CallTypedExprPtr createToJson(
    const TypePtr& inputType,
    const std::optional<std::string>& timezone = std::nullopt) {
  auto input = std::make_shared<core::FieldAccessTypedExpr>(inputType, "c0");
  std::vector<core::TypedExprPtr> inputs = {input};
  if (timezone) {
    auto tz = std::make_shared<core::ConstantTypedExpr>(VARCHAR(), *timezone);
    inputs.emplace_back(tz);
  }
  return std::make_shared<const core::CallTypedExpr>(
      VARCHAR(), std::move(inputs), "to_json");
}

/// Expected UTC instant and unchanged TIMESTAMP_UTC fields for a local time.
struct TimestampTimeZoneTestCase {
  std::string input;
  std::string timeZone;
  Timestamp expectedTimestamp;
  Timestamp expectedTimestampUtc;
};

/// Shared CAST/from_json cases with fixed expectations for gaps and overlaps.
inline const std::vector<TimestampTimeZoneTestCase>
    kTimestampTimeZoneTestCases = {
        // Before, within, and after the one-hour Los Angeles spring gap.
        {"2021-03-14T01:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'714'200, 0),
         Timestamp(1'615'685'400, 0)},
        {"2021-03-14T02:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 0),
         Timestamp(1'615'689'000, 0)},
        {"2021-03-14T03:30:00",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 0),
         Timestamp(1'615'692'600, 0)},
        // The overlap uses PDT (UTC-07:00), the earlier of the two instants.
        {"2021-11-07T01:30:00",
         "America/Los_Angeles",
         Timestamp(1'636'273'800, 0),
         Timestamp(1'636'248'600, 0)},
        // Lord Howe's thirty-minute gap shifts 02:15 to 02:45 (UTC+11:00).
        {"2021-10-03T02:15:00",
         "Australia/Lord_Howe",
         Timestamp(1'633'189'500, 0),
         Timestamp(1'633'227'300, 0)},
        // Preserve fractional microseconds while correcting a gap.
        {"2021-03-14T02:30:00.123456789",
         "America/Los_Angeles",
         Timestamp(1'615'717'800, 123'456'000),
         Timestamp(1'615'689'000, 123'456'000)},
        {"2021-03-14T02:30:00",
         "-07:00",
         Timestamp(1'615'714'200, 0),
         Timestamp(1'615'689'000, 0)},
};

/// Expected epoch seconds for 1970-01-01T00:00:00 in an explicit timezone.
struct TimestampOffsetTestCase {
  std::string timeZone;
  int64_t expectedSeconds;
};

/// Valid fixed offsets, including Etc/GMT names whose signs are inverted.
inline const std::vector<TimestampOffsetTestCase> kTimestampOffsetTestCases = {
    {"GMT+05:30", -19'800},
    {"GMT-00:30", 1'800},
    {"UTC-0530", 19'800},
    {"UT+053045", -19'845},
    {"GMT+5:30:45", -19'845},
    {"GMT+05:3", -18'180},
    {"GMT+1:2", -3'720},
    {"GMT+1:02:03", -3'723},
    {"UTC-0:0", 0},
    {"UT+00:00:01", -1},
    {"GMT+18:0", -64'800},
    {"UTC-18:00:00", 64'800},
    {"Etc/GMT+5", 18'000},
    {"Etc/GMT-14", -50'400},
};

/// Malformed offsets, out-of-range fields, trailing text, and incorrect casing.
inline const std::vector<std::string> kInvalidTimestampOffsetZones = {
    "GMT+05oops",   "GMT+05:99",     "GMT+00garbage", "GMT+05:30junk",
    "GMT+18:00:01", "GMT+19",        "GMT+5:3:45",    "GMT+5:30:4",
    "GMT+18:0:00",  "GMT+18:00:0",   "GMT+05:30:000", "GMT+005",
    "GMT+00530",    "gmt+05:30",     "EtcGMT+05",     "Etc/GMT+05",
    "Etc/GMT+5:30", "Etc/GMT+5junk", "Etc/GMT+13",    "Etc/GMT-15",
};

/// Local time and effective zone; offsetSeconds covers zones outside the table.
struct TimeOnlyTimestampTestCase {
  std::string input;
  std::string effectiveZone;
  int64_t secondsOfDay;
  std::optional<int32_t> offsetSeconds = std::nullopt;
};

/// Time-only cases shared by CAST and from_json.
inline const std::vector<TimeOnlyTimestampTestCase>
    kTimeOnlyTimestampTestCases = {
        {"10:20:30", "America/Los_Angeles", 37'230},
        {"T01", "America/Los_Angeles", 3'600},
        {"10:20", "America/Los_Angeles", 37'200},
        {"10:20:30 Asia/Tokyo", "Asia/Tokyo", 37'230},
        {"10:20:30+14:00", "+14:00", 37'230},
        {"10:20:30-12:00", "-12:00", 37'230},
        {"T10:20:30 GMT+18", "GMT+18", 37'230, 64'800},
        {"T10:20:30 UTC-18", "UTC-18", 37'230, -64'800},
        {"T10:20:30 GMT+05:30:45", "GMT+05:30:45", 37'230, 19'845},
        {"T10:20:30 ", "America/Los_Angeles", 37'230},
        {"T01\t", "America/Los_Angeles", 3'600},
        {" 10:20:30", "America/Los_Angeles", 37'230},
        {"\t10:20:30\t", "America/Los_Angeles", 37'230},
};

/// Spark rejects whitespace before a time-only 'T' prefix.
inline const std::vector<std::string> kInvalidTimeOnlyTimestampInputs = {
    " T10:20:30",
    "\tT01",
    "\nT10:20:30",
    "\rT01",
    "\fT01",
    "\vT01",
    "\tT10:20:30Z",
    " T10:20:30 GMT+01:00",
};

/// Checks the effective timezone's current date, allowing a midnight crossing.
template <typename Evaluate>
void assertTimeOnlyTimestamp(
    const TimeOnlyTimestampTestCase& testCase,
    Evaluate&& evaluate) {
  SCOPED_TRACE(testCase.input);
  const auto* zone = testCase.offsetSeconds.has_value()
      ? nullptr
      : tz::locateZone(testCase.effectiveZone);
  const auto currentDay = [&]() -> int64_t {
    const auto now = Timestamp::now();
    if (testCase.offsetSeconds.has_value()) {
      const auto localSeconds = now.getSeconds() + *testCase.offsetSeconds;
      // Floor division also handles dates before the epoch.
      return localSeconds / 86'400 - (localSeconds % 86'400 < 0);
    }
    return util::toDate(now, zone);
  };
  const auto before = currentDay();
  const auto result = evaluate();
  const auto after = currentDay();
  DecodedVector decoded(*result);
  ASSERT_FALSE(decoded.isNullAt(0));
  const auto actual = decoded.valueAt<Timestamp>(0);
  const auto expected = [&](int64_t day) {
    if (testCase.offsetSeconds.has_value()) {
      return Timestamp(
          day * 86'400 + testCase.secondsOfDay - *testCase.offsetSeconds, 0);
    }
    Timestamp timestamp(day * 86'400 + testCase.secondsOfDay, 0);
    timestamp.toGMT(*zone);
    return timestamp;
  };
  // Permit evaluation to cross midnight in the effective timezone.
  EXPECT_TRUE(actual == expected(before) || actual == expected(after))
      << actual.toString();
}

} // namespace facebook::velox::functions::sparksql::test
