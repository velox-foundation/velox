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

#include "velox/dwio/parquet/common/RebaseDateTime.h"

#include <gtest/gtest.h>
#include <limits>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"

namespace facebook::velox::parquet {
namespace {

// Expected values below were produced by Spark's own RebaseDateTime.
struct DaySample {
  int32_t days;
  int32_t toJulian;
  int32_t toGregorian;
};

struct MicrosSample {
  const char* zone;
  int64_t micros;
  int64_t toJulian;
  int64_t toGregorian;
};

const DaySample kDaySamples[] = {
#include "velox/dwio/parquet/tests/common/RebaseDaysSamples.inc"
};

const MicrosSample kMicrosSamples[] = {
#include "velox/dwio/parquet/tests/common/RebaseDateTimeSamples.inc"
};

TEST(RebaseDateTimeTest, days) {
  for (const auto& sample : kDaySamples) {
    EXPECT_EQ(rebaseGregorianToJulianDays(sample.days), sample.toJulian)
        << sample.days;
    EXPECT_EQ(rebaseJulianToGregorianDays(sample.days), sample.toGregorian)
        << sample.days;
  }
}

TEST(RebaseDateTimeTest, daysAfterSwitchAreIdentity) {
  for (int32_t day = kLastSwitchGregorianDay;
       day < kLastSwitchGregorianDay + 5'000;
       ++day) {
    EXPECT_EQ(rebaseGregorianToJulianDays(day), day);
    EXPECT_EQ(rebaseJulianToGregorianDays(day), day);
  }
  EXPECT_EQ(
      rebaseGregorianToJulianDays(std::numeric_limits<int32_t>::max()),
      std::numeric_limits<int32_t>::max());
  EXPECT_EQ(
      rebaseJulianToGregorianDays(std::numeric_limits<int32_t>::max()),
      std::numeric_limits<int32_t>::max());
}

TEST(RebaseDateTimeTest, daysBoundaryAndOverflow) {
  // Gregorian 1582-10-05..1582-10-14 collapse to 1582-10-15.
  for (int32_t day = kLastSwitchGregorianDay - 10;
       day <= kLastSwitchGregorianDay;
       ++day) {
    EXPECT_EQ(rebaseGregorianToJulianDays(day), kLastSwitchGregorianDay);
  }
  // INT32_MIN would underflow int32 in Gregorian->Julian and must throw.
  VELOX_ASSERT_THROW(
      rebaseGregorianToJulianDays(std::numeric_limits<int32_t>::min()),
      "out of int32 range");
  // Julian->Gregorian is monotonically non-decreasing across all days.
  int32_t prev = rebaseJulianToGregorianDays(-4'500'000);
  for (int32_t day = -4'499'999; day <= kLastSwitchJulianDay + 10; day += 97) {
    const int32_t curr = rebaseJulianToGregorianDays(day);
    EXPECT_GE(curr, prev) << day;
    prev = curr;
  }
}

TEST(RebaseDateTimeTest, daysRoundTripAroundYearTwo) {
  for (int32_t day = -719'162; day < -718'000; ++day) {
    EXPECT_EQ(
        rebaseJulianToGregorianDays(rebaseGregorianToJulianDays(day)), day)
        << day;
  }
}

TEST(RebaseDateTimeTest, micros) {
  for (const auto& sample : kMicrosSamples) {
    auto toJulian = MicrosRebaser::create(
        MicrosRebaser::Direction::kGregorianToJulian, sample.zone);
    auto toGregorian = MicrosRebaser::create(
        MicrosRebaser::Direction::kJulianToGregorian, sample.zone);
    EXPECT_EQ(toJulian(sample.micros), sample.toJulian)
        << sample.zone << " " << sample.micros;
    EXPECT_EQ(toGregorian(sample.micros), sample.toGregorian)
        << sample.zone << " " << sample.micros;
  }
}

TEST(RebaseDateTimeTest, customGmtFormatsAndBce) {
  // All Java custom GMT formats representing +08:00 must agree.
  const int64_t sampleMicros = -12'243'196'800'000'000LL;
  auto canonical = MicrosRebaser::create(
      MicrosRebaser::Direction::kGregorianToJulian, "GMT+08:00");
  for (const auto* alias :
       {"GMT+8", "GMT+08", "GMT+8:00", "GMT+800", "GMT+0800", "GMT+08:00:00"}) {
    EXPECT_TRUE(MicrosRebaser::isSupportedTimeZone(alias)) << alias;
    auto rebaser = MicrosRebaser::create(
        MicrosRebaser::Direction::kGregorianToJulian, alias);
    EXPECT_EQ(rebaser(sampleMicros), canonical(sampleMicros)) << alias;
  }
  // Sub-minute offset GMT+08:00:30.
  EXPECT_TRUE(MicrosRebaser::isSupportedTimeZone("GMT+08:00:30"));
  // Non-region IDs that java.util.TimeZone resolves to GMT match UTC.
  auto utc = MicrosRebaser::create(
      MicrosRebaser::Direction::kGregorianToJulian, "UTC");
  for (const auto* gmtFallback : {"+08:00", "-05:00", "Z", "UTC+08:00"}) {
    EXPECT_TRUE(MicrosRebaser::isSupportedTimeZone(gmtFallback)) << gmtFallback;
    auto rebaser = MicrosRebaser::create(
        MicrosRebaser::Direction::kGregorianToJulian, gmtFallback);
    EXPECT_EQ(rebaser(sampleMicros), utc(sampleMicros)) << gmtFallback;
  }
  // BCE timestamps work in fixed-offset zones and fail in regional zones.
  const int64_t bceMicros = -70'000'000'000'000'000LL;
  EXPECT_NO_THROW(utc(bceMicros));
  EXPECT_NO_THROW(canonical(bceMicros));
  auto losAngeles = MicrosRebaser::create(
      MicrosRebaser::Direction::kJulianToGregorian, "America/Los_Angeles");
  VELOX_ASSERT_THROW(losAngeles(bceMicros), "before year 1");
}

TEST(RebaseDateTimeTest, modeNames) {
  EXPECT_EQ(parseRebaseMode("LEGACY"), RebaseMode::kLegacy);
  EXPECT_EQ(parseRebaseMode("legacy"), RebaseMode::kLegacy);
  EXPECT_EQ(parseRebaseMode("CORRECTED"), RebaseMode::kCorrected);
  EXPECT_EQ(parseRebaseMode("EXCEPTION"), RebaseMode::kException);
  EXPECT_EQ(rebaseModeName(RebaseMode::kLegacy), "LEGACY");
  VELOX_ASSERT_THROW(parseRebaseMode("bogus"), "Invalid rebase mode");
}

TEST(RebaseDateTimeTest, timeZoneSupportMatchesCreate) {
  for (const auto* supported : {
           "UTC",
           "America/Los_Angeles",
           "Pacific/Kiritimati",
           "GMT+05:30",
           "GMT+800",
           "GMT+08:00:30",
           "+08:00",
           "Z",
           "Etc/GMT-14",
       }) {
    EXPECT_TRUE(MicrosRebaser::isSupportedTimeZone(supported)) << supported;
    EXPECT_NO_THROW(
        MicrosRebaser::create(
            MicrosRebaser::Direction::kJulianToGregorian, supported))
        << supported;
  }
  for (const auto* unsupported : {
           "Not/AZone",
           "America/Ciudad_Juarez",
           "PST",
           "EST",
           "CST",
           "MST",
           "HST",
           "JST",
           "IST",
       }) {
    EXPECT_FALSE(MicrosRebaser::isSupportedTimeZone(unsupported))
        << unsupported;
    VELOX_ASSERT_THROW(
        MicrosRebaser::create(
            MicrosRebaser::Direction::kJulianToGregorian, unsupported),
        "not supported for rebasing timestamps");
  }
}

TEST(RebaseDateTimeTest, timestampHelpersPreserveNanosAndHandleExtremes) {
  const std::optional<MicrosRebaser> toJulian = MicrosRebaser::create(
      MicrosRebaser::Direction::kGregorianToJulian, "UTC");
  const std::optional<MicrosRebaser> toGregorian = MicrosRebaser::create(
      MicrosRebaser::Direction::kJulianToGregorian, "UTC");

  // Modern timestamp keeps sub-microsecond nanoseconds untouched.
  const Timestamp modern(1'700'000'000, 123'456'789);
  EXPECT_EQ(
      rebaseTimestampInWrite(modern, RebaseMode::kLegacy, toJulian, false),
      modern);
  EXPECT_EQ(
      rebaseTimestampInRead(modern, RebaseMode::kLegacy, toGregorian, false),
      modern);

  // Ancient timestamp keeps sub-microsecond nanoseconds through round-trip.
  const Timestamp ancient(-14'831'769'600, 987'654'321);
  const Timestamp julian =
      rebaseTimestampInWrite(ancient, RebaseMode::kLegacy, toJulian, false);
  EXPECT_EQ(julian.getNanos() % 1'000, 321);
  EXPECT_EQ(
      rebaseTimestampInRead(julian, RebaseMode::kLegacy, toGregorian, false),
      ancient);

  // Extreme timestamps do not trigger signed integer overflow UB.
  EXPECT_EQ(
      rebaseTimestampInWrite(
          Timestamp::max(), RebaseMode::kException, std::nullopt, true),
      Timestamp::max());
  VELOX_ASSERT_THROW(
      rebaseTimestampInWrite(
          Timestamp::min(), RebaseMode::kException, std::nullopt, true),
      "WRITE_ANCIENT_DATETIME");
  VELOX_ASSERT_THROW(
      rebaseTimestampInRead(
          Timestamp::min(), RebaseMode::kException, std::nullopt, true),
      "READ_ANCIENT_DATETIME");
  // Out-of-range in LEGACY mode must throw out-of-range, not
  // READ_ANCIENT_DATETIME.
  VELOX_ASSERT_THROW(
      rebaseTimestampInRead(
          Timestamp::min(), RebaseMode::kLegacy, toGregorian, true),
      "out of range for rebasing");
}

} // namespace
} // namespace facebook::velox::parquet
