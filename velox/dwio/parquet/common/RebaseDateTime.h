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

#include <cstdint>
#include <optional>
#include <string_view>

#include "velox/type/Timestamp.h"

namespace facebook::velox::parquet {

/// Policy for dates and timestamps that differ between the hybrid
/// Julian/Gregorian calendar of Spark 2.4 and earlier and the proleptic
/// Gregorian calendar of Velox. Mirrors Spark's LegacyBehaviorPolicy.
enum class RebaseMode : uint8_t {
  /// Fail when a value before the calendar agreement cutoff is encountered.
  kException,
  /// Rebase values between the hybrid Julian/Gregorian and proleptic Gregorian
  /// calendars.
  kLegacy,
  /// Leave values unchanged.
  kCorrected,
};

/// Returns the canonical uppercase name of 'mode'.
std::string_view rebaseModeName(RebaseMode mode);

/// Parses "EXCEPTION", "LEGACY", or "CORRECTED" (case-insensitive). Throws
/// VeloxUserError on any other input.
RebaseMode parseRebaseMode(std::string_view name);

/// Days since the Unix epoch of 1582-10-15, the first day on which the
/// proleptic Gregorian and hybrid Julian/Gregorian calendars agree. Mirrors
/// Spark's RebaseDateTime.lastSwitchGregorianDay / lastSwitchJulianDay.
constexpr int32_t kLastSwitchGregorianDay = -141'427;
constexpr int32_t kLastSwitchJulianDay = -141'427;

/// Microseconds since the Unix epoch of 1900-01-01T00:00:00Z, the first instant
/// from which all time zones agree between the two calendars. Mirrors Spark's
/// RebaseDateTime.lastSwitchGregorianTs / lastSwitchJulianTs.
constexpr int64_t kLastSwitchGregorianMicros = -2'208'988'800'000'000LL;
constexpr int64_t kLastSwitchJulianMicros = -2'208'988'800'000'000LL;

/// Rebases days since epoch from the proleptic Gregorian calendar to the hybrid
/// Julian/Gregorian calendar, matching Spark's
/// RebaseDateTime.rebaseGregorianToJulianDays.
int32_t rebaseGregorianToJulianDays(int32_t days);

/// Rebases days since epoch from the hybrid Julian/Gregorian calendar to the
/// proleptic Gregorian calendar, matching Spark's
/// RebaseDateTime.rebaseJulianToGregorianDays.
int32_t rebaseJulianToGregorianDays(int32_t days);

/// Rebases microsecond timestamps in one time zone, matching Spark's
/// RebaseDateTime.rebaseGregorianToJulianMicros and
/// rebaseJulianToGregorianMicros.
///
/// Supported time zone IDs:
///  - Any zone in Spark's frozen rebase tables (602 IANA / alias zones),
///  - Custom fixed-offset IDs accepted by java.util.TimeZone
///    ("GMT[+-]h[h][:mm[:ss]]" and "GMT[+-]h[h]mm"),
///  - Non-region IDs that java.util.TimeZone resolves to GMT (e.g. "+08:00",
///    "Z", "UTC+08:00"), excluding the 28 legacy 3-letter Java zone IDs
///    ("PST", "EST", "JST", "IST", ...).
///
/// Instants before 0001-01-01 local time are supported for fixed-offset zones
/// (GMT, UTC, Etc/..., custom GMT) and throw VeloxUserError for regional zones,
/// whose BCE local mean time depends on runtime JVM tzdata.
class MicrosRebaser {
 public:
  enum class Direction : uint8_t {
    kGregorianToJulian,
    kJulianToGregorian,
  };

  /// Creates a rebaser for 'direction' and 'timeZone'. Throws VeloxUserError
  /// if isSupportedTimeZone(timeZone) is false.
  static MicrosRebaser create(Direction direction, std::string_view timeZone);

  /// Returns true if and only if create() accepts 'timeZone'.
  static bool isSupportedTimeZone(std::string_view timeZone);

  /// Rebases 'micros' (microseconds since the Unix epoch).
  int64_t operator()(int64_t micros) const;

 private:
  MicrosRebaser(
      Direction direction,
      int32_t timeOffsetSeconds,
      int32_t calendarOffsetSeconds,
      uint16_t post1582Offset,
      uint8_t post1582Count,
      bool rebasesBeforeYearOne);

  int64_t rebaseBeforeCutover(int64_t micros) const;

  Direction direction_;
  // Zone offset used before the Gregorian cutover in the source and target
  // calendars (microseconds).
  int64_t fromOffsetMicros_;
  int64_t toOffsetMicros_;
  // Instant of 1582-10-15T00:00:00 in the source calendar's local time.
  int64_t cutoverMicros_;
  // Instant of 0001-01-01T00:00:00 in the source calendar's local time.
  int64_t yearOneMicros_;
  // Base difference (seconds) applied in [cutoverMicros_, first post-1582
  // transition).
  int32_t defaultPost1582DiffSeconds_;
  uint16_t post1582Offset_;
  uint8_t post1582Count_;
  bool rebasesBeforeYearOne_;
};

/// Throws Spark's INCONSISTENT_BEHAVIOR_CROSS_VERSION.READ_ANCIENT_DATETIME
/// error message.
[[noreturn]] void throwAncientDatetimeInRead(bool int96);

/// Throws Spark's INCONSISTENT_BEHAVIOR_CROSS_VERSION.WRITE_ANCIENT_DATETIME
/// error message.
[[noreturn]] void throwAncientDatetimeInWrite(bool int96);

/// Rebases or validates 'timestamp' during Parquet read, preserving any
/// sub-microsecond nanoseconds.
Timestamp rebaseTimestampInRead(
    const Timestamp& timestamp,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser,
    bool int96);

/// Rebases or validates 'timestamp' during Parquet write, preserving any
/// sub-microsecond nanoseconds.
Timestamp rebaseTimestampInWrite(
    const Timestamp& timestamp,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser,
    bool int96);

} // namespace facebook::velox::parquet
