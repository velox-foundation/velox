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

#include <algorithm>
#include <array>
#include <cctype>
#include <limits>
#include <string>

#include "velox/common/base/Exceptions.h"
#include "velox/dwio/parquet/common/RebaseDateTimeTables.h"

namespace facebook::velox::parquet {

namespace {

constexpr int64_t kSecondsPerDay = 86'400LL;
constexpr int64_t kMicrosPerSecond = 1'000'000LL;
constexpr int64_t kMicrosPerDay = kSecondsPerDay * kMicrosPerSecond;
constexpr int64_t kCutoverSeconds =
    static_cast<int64_t>(kLastSwitchGregorianDay) * kSecondsPerDay;
constexpr int64_t kGregorianYearOneSeconds = -719'162LL * kSecondsPerDay;
constexpr int64_t kJulianYearOneSeconds = -719'164LL * kSecondsPerDay;

// Floor division a / b for b > 0.
constexpr int64_t floorDiv(int64_t numerator, int64_t denominator) {
  return numerator >= 0 ? numerator / denominator
                        : (numerator - denominator + 1) / denominator;
}

struct YearMonthDay {
  int64_t year;
  int32_t month;
  int32_t day;
};

// Converts days since 1970-01-01 in the proleptic Gregorian calendar to
// astronomical (year, month, day), using Howard Hinnant's civil-from-days.
constexpr YearMonthDay gregorianFromDays(int64_t days) {
  const int64_t shifted = days + 719'468;
  const int64_t era = floorDiv(shifted, 146'097);
  const int64_t dayOfEra = shifted - era * 146'097;
  const int64_t yearOfEra =
      (dayOfEra - dayOfEra / 1'460 + dayOfEra / 36'524 - dayOfEra / 146'096) /
      365;
  const int64_t dayOfYear =
      dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100);
  const int64_t marchMonth = (5 * dayOfYear + 2) / 153;
  const int32_t day =
      static_cast<int32_t>(dayOfYear - (153 * marchMonth + 2) / 5 + 1);
  const int32_t month =
      static_cast<int32_t>(marchMonth < 10 ? marchMonth + 3 : marchMonth - 9);
  const int64_t year = yearOfEra + era * 400 + (month <= 2 ? 1 : 0);
  return {year, month, day};
}

// Converts astronomical (year, month, day) to days since 1970-01-01 in the
// proleptic Gregorian calendar. Non-existent Feb 29 in non-leap century years
// naturally rolls forward to Mar 1, matching Spark's LocalDate behavior.
constexpr int64_t daysFromGregorian(YearMonthDay ymd) {
  const int64_t year = ymd.year - (ymd.month <= 2 ? 1 : 0);
  const int64_t era = floorDiv(year, 400);
  const int64_t yearOfEra = year - era * 400;
  const int64_t dayOfYear =
      (153 * (ymd.month + (ymd.month > 2 ? -3 : 9)) + 2) / 5 + ymd.day - 1;
  const int64_t dayOfEra =
      yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
  return era * 146'097 + dayOfEra - 719'468;
}

// Converts days since 1970-01-01 in the proleptic Julian calendar to
// astronomical (year, month, day). 0000-03-01 Julian is day -719'470.
constexpr YearMonthDay julianFromDays(int64_t days) {
  const int64_t shifted = days + 719'470;
  const int64_t era = floorDiv(shifted, 1'461);
  const int64_t dayOfEra = shifted - era * 1'461;
  const int64_t yearOfEra = (dayOfEra - dayOfEra / 1'460) / 365;
  const int64_t dayOfYear = dayOfEra - 365 * yearOfEra;
  const int64_t marchMonth = (5 * dayOfYear + 2) / 153;
  const int32_t day =
      static_cast<int32_t>(dayOfYear - (153 * marchMonth + 2) / 5 + 1);
  const int32_t month =
      static_cast<int32_t>(marchMonth < 10 ? marchMonth + 3 : marchMonth - 9);
  const int64_t year = yearOfEra + era * 4 + (month <= 2 ? 1 : 0);
  return {year, month, day};
}

// Converts astronomical (year, month, day) to days since 1970-01-01 in the
// proleptic Julian calendar.
constexpr int64_t daysFromJulian(YearMonthDay ymd) {
  const int64_t year = ymd.year - (ymd.month <= 2 ? 1 : 0);
  const int64_t era = floorDiv(year, 4);
  const int64_t yearOfEra = year - era * 4;
  const int64_t dayOfYear =
      (153 * (ymd.month + (ymd.month > 2 ? -3 : 9)) + 2) / 5 + ymd.day - 1;
  const int64_t dayOfEra = yearOfEra * 365 + dayOfYear;
  return era * 1'461 + dayOfEra - 719'470;
}

bool isDigit(char ch) {
  return ch >= '0' && ch <= '9';
}

// Parses a custom time zone ID accepted by java.util.TimeZone:
// GMT[+-]h, GMT[+-]hh, GMT[+-]h:mm, GMT[+-]hh:mm, GMT[+-]h:mm:ss,
// GMT[+-]hh:mm:ss, GMT[+-]hmm, GMT[+-]hhmm. Returns the offset in seconds.
std::optional<int32_t> parseCustomGmtOffset(std::string_view id) {
  if (id.size() < 5 || id.substr(0, 3) != "GMT" ||
      (id[3] != '+' && id[3] != '-')) {
    return std::nullopt;
  }
  const int32_t sign = id[3] == '-' ? -1 : 1;
  const std::string_view rest = id.substr(4);
  if (rest.empty() || !isDigit(rest[0])) {
    return std::nullopt;
  }

  int32_t hours = 0;
  int32_t minutes = 0;
  int32_t seconds = 0;
  const auto colonPos = rest.find(':');
  if (colonPos != std::string_view::npos) {
    // Format: h:mm, hh:mm, h:mm:ss, or hh:mm:ss.
    if (colonPos != 1 && colonPos != 2) {
      return std::nullopt;
    }
    for (size_t i = 0; i < colonPos; ++i) {
      if (!isDigit(rest[i])) {
        return std::nullopt;
      }
      hours = hours * 10 + (rest[i] - '0');
    }
    const std::string_view afterHour = rest.substr(colonPos + 1);
    if (afterHour.size() == 2) {
      if (!isDigit(afterHour[0]) || !isDigit(afterHour[1])) {
        return std::nullopt;
      }
      minutes = (afterHour[0] - '0') * 10 + (afterHour[1] - '0');
    } else if (afterHour.size() == 5 && afterHour[2] == ':') {
      if (!isDigit(afterHour[0]) || !isDigit(afterHour[1]) ||
          !isDigit(afterHour[3]) || !isDigit(afterHour[4])) {
        return std::nullopt;
      }
      minutes = (afterHour[0] - '0') * 10 + (afterHour[1] - '0');
      seconds = (afterHour[3] - '0') * 10 + (afterHour[4] - '0');
    } else {
      return std::nullopt;
    }
  } else {
    // Format: h, hh, hmm, or hhmm.
    if (rest.size() < 1 || rest.size() > 4) {
      return std::nullopt;
    }
    for (char ch : rest) {
      if (!isDigit(ch)) {
        return std::nullopt;
      }
    }
    if (rest.size() <= 2) {
      for (char ch : rest) {
        hours = hours * 10 + (ch - '0');
      }
    } else {
      const size_t hourDigits = rest.size() - 2;
      for (size_t i = 0; i < hourDigits; ++i) {
        hours = hours * 10 + (rest[i] - '0');
      }
      minutes = (rest[hourDigits] - '0') * 10 + (rest[hourDigits + 1] - '0');
    }
  }

  if (hours > 23 || minutes > 59 || seconds > 59) {
    return std::nullopt;
  }
  return sign * (hours * 3'600 + minutes * 60 + seconds);
}

// Legacy 3-letter IDs recognized by java.util.TimeZone with non-GMT offsets
// that are absent from Spark's frozen JSON rebase tables. Sorted for binary
// search.
constexpr std::array<std::string_view, 28> kJavaShortTimeZoneIds = {
    "ACT", "AET", "AGT", "ART", "AST", "BET", "BST", "CAT", "CNT", "CST",
    "CTT", "EAT", "ECT", "EST", "HST", "IET", "IST", "JST", "MIT", "MST",
    "NET", "NST", "PLT", "PNT", "PRT", "PST", "SST", "VST",
};

bool isJavaShortTimeZoneId(std::string_view id) {
  return std::binary_search(
      kJavaShortTimeZoneIds.begin(), kJavaShortTimeZoneIds.end(), id);
}

// Returns true for zones in kZoneTable that have a single fixed offset for all
// time (so BCE timestamps do not depend on runtime JVM tzdata).
bool hasOneOffsetForAllTime(std::string_view id) {
  static constexpr std::array<std::string_view, 7> kFixedNames = {
      "GMT", "GMT0", "Greenwich", "UCT", "UTC", "Universal", "Zulu"};
  if (std::find(kFixedNames.begin(), kFixedNames.end(), id) !=
      kFixedNames.end()) {
    return true;
  }
  return id.substr(0, 4) == "Etc/";
}

const rebase_tables::ZoneRebaseEntry* findZone(std::string_view zone) {
  using namespace rebase_tables;
  const auto* end = kZoneTable + kZoneCount;
  const auto* it = std::lower_bound(
      kZoneTable,
      end,
      zone,
      [](const ZoneRebaseEntry& entry, std::string_view target) {
        return std::string_view(entry.zone) < target;
      });
  if (it != end && std::string_view(it->zone) == zone) {
    return it;
  }
  return nullptr;
}

Timestamp rebaseTimestamp(
    const Timestamp& timestamp,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser,
    bool int96,
    bool isWrite) {
  if (mode == RebaseMode::kCorrected) {
    return timestamp;
  }
  constexpr int64_t kMaxMicrosSeconds =
      std::numeric_limits<int64_t>::max() / kMicrosPerSecond - 1;
  constexpr int64_t kMinMicrosSeconds =
      std::numeric_limits<int64_t>::min() / kMicrosPerSecond + 1;
  const int64_t seconds = timestamp.getSeconds();
  if (seconds > kMaxMicrosSeconds) {
    return timestamp;
  }
  if (seconds < kMinMicrosSeconds) {
    if (mode == RebaseMode::kException) {
      if (isWrite) {
        throwAncientDatetimeInWrite(int96);
      }
      throwAncientDatetimeInRead(int96);
    }
    VELOX_USER_FAIL(
        "Timestamp ({}s, {}ns) is out of range for rebasing.",
        seconds,
        timestamp.getNanos());
  }
  const int64_t micros = timestamp.toMicros();
  static_assert(kLastSwitchGregorianMicros == kLastSwitchJulianMicros);
  if (micros >= kLastSwitchGregorianMicros) {
    return timestamp;
  }
  if (mode == RebaseMode::kException) {
    if (isWrite) {
      throwAncientDatetimeInWrite(int96);
    }
    throwAncientDatetimeInRead(int96);
  }
  VELOX_CHECK(rebaser.has_value());
  const int64_t rebasedMicros = (*rebaser)(micros);
  if (rebasedMicros == micros) {
    return timestamp;
  }
  const auto rebased = Timestamp::fromMicros(rebasedMicros);
  return Timestamp(
      rebased.getSeconds(), rebased.getNanos() + timestamp.getNanos() % 1'000);
}

} // namespace

std::string_view rebaseModeName(RebaseMode mode) {
  switch (mode) {
    case RebaseMode::kException:
      return "EXCEPTION";
    case RebaseMode::kLegacy:
      return "LEGACY";
    case RebaseMode::kCorrected:
      return "CORRECTED";
  }
  VELOX_UNREACHABLE();
}

RebaseMode parseRebaseMode(std::string_view name) {
  std::string upper(name);
  std::transform(
      upper.begin(), upper.end(), upper.begin(), [](unsigned char ch) {
        return static_cast<char>(std::toupper(ch));
      });
  if (upper == "EXCEPTION") {
    return RebaseMode::kException;
  }
  if (upper == "LEGACY") {
    return RebaseMode::kLegacy;
  }
  if (upper == "CORRECTED") {
    return RebaseMode::kCorrected;
  }
  VELOX_USER_FAIL(
      "Invalid rebase mode '{}', expected EXCEPTION, LEGACY, or CORRECTED.",
      name);
}

int32_t rebaseGregorianToJulianDays(int32_t days) {
  if (days >= kLastSwitchGregorianDay) {
    return days;
  }
  // Proleptic Gregorian 1582-10-05..1582-10-14 do not exist in the hybrid
  // calendar; Java GregorianCalendar rolls them forward to 1582-10-15.
  if (days >= kLastSwitchGregorianDay - 10) {
    return kLastSwitchGregorianDay;
  }
  const int64_t result = daysFromJulian(gregorianFromDays(days));
  VELOX_USER_CHECK(
      result >= std::numeric_limits<int32_t>::min() &&
          result <= std::numeric_limits<int32_t>::max(),
      "Rebased date day is out of int32 range: {}",
      days);
  return static_cast<int32_t>(result);
}

int32_t rebaseJulianToGregorianDays(int32_t days) {
  if (days >= kLastSwitchJulianDay) {
    return days;
  }
  return static_cast<int32_t>(daysFromGregorian(julianFromDays(days)));
}

MicrosRebaser::MicrosRebaser(
    Direction direction,
    int32_t timeOffsetSeconds,
    int32_t calendarOffsetSeconds,
    uint16_t post1582Offset,
    uint8_t post1582Count,
    bool rebasesBeforeYearOne)
    : direction_(direction),
      fromOffsetMicros_(
          static_cast<int64_t>(
              direction == Direction::kGregorianToJulian
                  ? timeOffsetSeconds
                  : calendarOffsetSeconds) *
          kMicrosPerSecond),
      toOffsetMicros_(
          static_cast<int64_t>(
              direction == Direction::kGregorianToJulian ? calendarOffsetSeconds
                                                         : timeOffsetSeconds) *
          kMicrosPerSecond),
      cutoverMicros_(
          (kCutoverSeconds -
           (direction == Direction::kGregorianToJulian
                ? timeOffsetSeconds
                : calendarOffsetSeconds)) *
          kMicrosPerSecond),
      yearOneMicros_(
          ((direction == Direction::kGregorianToJulian
                ? kGregorianYearOneSeconds
                : kJulianYearOneSeconds) -
           (direction == Direction::kGregorianToJulian
                ? timeOffsetSeconds
                : calendarOffsetSeconds)) *
          kMicrosPerSecond),
      defaultPost1582DiffSeconds_(
          direction == Direction::kGregorianToJulian
              ? timeOffsetSeconds - calendarOffsetSeconds
              : calendarOffsetSeconds - timeOffsetSeconds),
      post1582Offset_(post1582Offset),
      post1582Count_(post1582Count),
      rebasesBeforeYearOne_(rebasesBeforeYearOne) {}

bool MicrosRebaser::isSupportedTimeZone(std::string_view timeZone) {
  if (findZone(timeZone) != nullptr ||
      parseCustomGmtOffset(timeZone).has_value()) {
    return true;
  }
  return timeZone.find('/') == std::string_view::npos &&
      !isJavaShortTimeZoneId(timeZone);
}

MicrosRebaser MicrosRebaser::create(
    Direction direction,
    std::string_view timeZone) {
  if (const auto* entry = findZone(timeZone)) {
    return MicrosRebaser(
        direction,
        entry->timeOffsetSeconds,
        entry->calendarOffsetSeconds,
        entry->post1582Offset,
        entry->post1582Count,
        hasOneOffsetForAllTime(timeZone));
  }
  if (const auto offset = parseCustomGmtOffset(timeZone)) {
    return MicrosRebaser(direction, *offset, *offset, 0, 0, true);
  }
  // Spark passes IDs absent from its tables to java.util.TimeZone.getTimeZone,
  // which falls back to GMT for non-region IDs except the 28 legacy 3-letter
  // IDs (PST, EST, JST, IST, etc.).
  if (timeZone.find('/') == std::string_view::npos &&
      !isJavaShortTimeZoneId(timeZone)) {
    return MicrosRebaser(direction, 0, 0, 0, 0, true);
  }
  VELOX_USER_FAIL(
      "Time zone is not supported for rebasing timestamps: {}", timeZone);
}

int64_t MicrosRebaser::operator()(int64_t micros) const {
  static_assert(kLastSwitchGregorianMicros == kLastSwitchJulianMicros);
  if (micros >= kLastSwitchGregorianMicros) {
    return micros;
  }
  if (micros < cutoverMicros_) {
    return rebaseBeforeCutover(micros);
  }
  int32_t diffSeconds = defaultPost1582DiffSeconds_;
  const auto* switches = rebase_tables::kPost1582Switches + post1582Offset_;
  if (direction_ == Direction::kGregorianToJulian) {
    for (uint8_t i = 0; i < post1582Count_; ++i) {
      if (micros >= switches[i].switchSeconds * kMicrosPerSecond) {
        diffSeconds = switches[i].diffSeconds;
      } else {
        break;
      }
    }
  } else {
    for (uint8_t i = 0; i < post1582Count_; ++i) {
      const int64_t jgSwitchSeconds =
          switches[i].switchSeconds + switches[i].diffSeconds;
      if (micros >= jgSwitchSeconds * kMicrosPerSecond) {
        diffSeconds = -switches[i].diffSeconds;
      } else {
        break;
      }
    }
  }
  return micros + static_cast<int64_t>(diffSeconds) * kMicrosPerSecond;
}

int64_t MicrosRebaser::rebaseBeforeCutover(int64_t micros) const {
  VELOX_USER_CHECK(
      rebasesBeforeYearOne_ || micros >= yearOneMicros_,
      "Rebasing timestamp before year 1 of the time zone is not supported: {} microseconds",
      micros);
  int64_t localMicros = 0;
  VELOX_USER_CHECK(
      !__builtin_add_overflow(micros, fromOffsetMicros_, &localMicros),
      "Timestamp is out of range for rebasing: {}",
      micros);
  int64_t day = localMicros / kMicrosPerDay;
  int64_t timeOfDay = localMicros % kMicrosPerDay;
  if (timeOfDay < 0) {
    day -= 1;
    timeOfDay += kMicrosPerDay;
  }
  VELOX_USER_CHECK(
      day >= std::numeric_limits<int32_t>::min() &&
          day <= std::numeric_limits<int32_t>::max(),
      "Timestamp is out of range for rebasing: {}",
      micros);
  const int64_t rebasedDay = direction_ == Direction::kGregorianToJulian
      ? rebaseGregorianToJulianDays(static_cast<int32_t>(day))
      : rebaseJulianToGregorianDays(static_cast<int32_t>(day));
  int64_t result = 0;
  VELOX_USER_CHECK(
      !__builtin_mul_overflow(rebasedDay, kMicrosPerDay, &result) &&
          !__builtin_add_overflow(result, timeOfDay, &result) &&
          !__builtin_sub_overflow(result, toOffsetMicros_, &result),
      "Timestamp is out of range for rebasing: {}",
      micros);
  return result;
}

void throwAncientDatetimeInRead(bool int96) {
  const auto* config = int96 ? "spark.sql.parquet.int96RebaseModeInRead"
                             : "spark.sql.parquet.datetimeRebaseModeInRead";
  const auto* option = int96 ? "int96RebaseMode" : "datetimeRebaseMode";
  VELOX_USER_FAIL(
      "[INCONSISTENT_BEHAVIOR_CROSS_VERSION.READ_ANCIENT_DATETIME] You may get a different result due to the upgrading "
      "to Spark >= 3.0: reading dates before 1582-10-15 or timestamps before 1900-01-01T00:00:00Z from {} files can be "
      "ambiguous, as the files may be written by Spark 2.x or legacy versions of Hive, which uses a legacy hybrid "
      "calendar that is different from Spark 3.0+'s Proleptic Gregorian calendar. See more details in SPARK-31404. You "
      "can set the SQL config \"{}\" or the datasource option \"{}\" to \"LEGACY\" to rebase the datetime values "
      "w.r.t. the calendar difference during reading. To read the datetime values as it is, set the SQL config or the "
      "datasource option to \"CORRECTED\".",
      int96 ? "Parquet INT96" : "Parquet",
      config,
      option);
}

void throwAncientDatetimeInWrite(bool int96) {
  VELOX_USER_FAIL(
      "[INCONSISTENT_BEHAVIOR_CROSS_VERSION.WRITE_ANCIENT_DATETIME] You may get a different result due to the upgrading "
      "to Spark >= 3.0: writing dates before 1582-10-15 or timestamps before 1900-01-01T00:00:00Z into {} files can be "
      "dangerous, as the files may be read by Spark 2.x or legacy versions of Hive later, which uses a legacy hybrid "
      "calendar that is different from Spark 3.0+'s Proleptic Gregorian calendar. See more details in SPARK-31404. You "
      "can set \"{}\" to \"LEGACY\" to rebase the datetime values w.r.t. the calendar difference during writing, to get "
      "maximum interoperability. Or set the config to \"CORRECTED\" to write the datetime values as it is, if you are "
      "sure that the written files will only be read by Spark 3.0+ or other systems that use Proleptic Gregorian "
      "calendar.",
      int96 ? "Parquet INT96" : "Parquet",
      int96 ? "spark.sql.parquet.int96RebaseModeInWrite"
            : "spark.sql.parquet.datetimeRebaseModeInWrite");
}

Timestamp rebaseTimestampInRead(
    const Timestamp& timestamp,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser,
    bool int96) {
  return rebaseTimestamp(timestamp, mode, rebaser, int96, /*isWrite=*/false);
}

Timestamp rebaseTimestampInWrite(
    const Timestamp& timestamp,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser,
    bool int96) {
  return rebaseTimestamp(timestamp, mode, rebaser, int96, /*isWrite=*/true);
}

} // namespace facebook::velox::parquet
