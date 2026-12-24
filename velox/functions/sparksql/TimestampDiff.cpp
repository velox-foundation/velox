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
#include "velox/functions/sparksql/TimestampDiff.h"

#include <ctime>
#include <limits>

#include "velox/functions/lib/TimeUtilsCore.h"
#include "velox/type/HugeInt.h"

namespace facebook::velox::functions::sparksql {

namespace {

constexpr int64_t kMicrosInDay{
    kSecondsInDay * Timestamp::kMicrosecondsInSecond};

// Returns the microseconds since the epoch of 'timestamp', which may be out of
// the BIGINT range.
int128_t microsSinceEpoch(const Timestamp& timestamp) {
  return static_cast<int128_t>(timestamp.getSeconds()) *
      Timestamp::kMicrosecondsInSecond +
      timestamp.getNanos() / Timestamp::kNanosecondsInMicrosecond;
}

int64_t microsInUnit(DateTimeUnit unit) {
  switch (unit) {
    case DateTimeUnit::kMicrosecond:
      return 1;
    case DateTimeUnit::kMillisecond:
      return Timestamp::kMicrosecondsInMillisecond;
    case DateTimeUnit::kSecond:
      return Timestamp::kMicrosecondsInSecond;
    case DateTimeUnit::kMinute:
      return kSecondsInMinute * Timestamp::kMicrosecondsInSecond;
    case DateTimeUnit::kHour:
      return kSecondsInHour * Timestamp::kMicrosecondsInSecond;
    case DateTimeUnit::kDay:
      return kMicrosInDay;
    case DateTimeUnit::kWeek:
      return kDaysInWeek * kMicrosInDay;
    default:
      VELOX_UNREACHABLE();
  }
}

// Returns the days since the epoch of the date of 'micros', microseconds since
// the epoch.
int64_t floorDays(int128_t micros) {
  int128_t days{micros / kMicrosInDay};
  if (micros % kMicrosInDay < 0) {
    --days;
  }
  return static_cast<int64_t>(days);
}

// Packs the months since year 0 and the day of the month of the date 'days'
// since the epoch as 32 * months + day. Since the days of the month differ by
// less than 32, dividing the difference of two packed dates by 32 gives the
// difference of the months, moved one toward zero if that of the days of the
// month has the opposite sign.
int64_t packMonthAndDay(int64_t days) {
  const std::tm date{getDateTimeUtc(days * kSecondsInDay)};
  return (static_cast<int64_t>(getYear(date)) * 12 + date.tm_mon) * 32 +
      date.tm_mday;
}

// Returns the months from local date-time 'start' to 'end', both microseconds
// since the epoch. If 'end' is on a later date than 'start' at an earlier time
// of day, or on an earlier date at a later time of day, its date first moves a
// day toward that of 'start'.
int64_t diffMonths(int128_t start, int128_t end) {
  const int64_t startDays{floorDays(start)};
  int64_t endDays{floorDays(end)};
  const int128_t startTime{
      start - static_cast<int128_t>(startDays) * kMicrosInDay};
  const int128_t endTime{end - static_cast<int128_t>(endDays) * kMicrosInDay};
  if (endDays > startDays && endTime < startTime) {
    --endDays;
  } else if (endDays < startDays && endTime > startTime) {
    ++endDays;
  }
  return (packMonthAndDay(endDays) - packMonthAndDay(startDays)) / 32;
}

} // namespace

std::optional<int64_t> timestampDiff(
    DateTimeUnit unit,
    const Timestamp& start,
    const Timestamp& end,
    const tz::TimeZone* timeZone) {
  Timestamp localStart{start};
  Timestamp localEnd{end};
  if (timeZone != nullptr) {
    localStart.toTimezone(*timeZone);
    localEnd.toTimezone(*timeZone);
  }
  const auto startMicros = microsSinceEpoch(localStart);
  const auto endMicros = microsSinceEpoch(localEnd);
  int128_t diff{0};
  switch (unit) {
    case DateTimeUnit::kMonth:
      diff = diffMonths(startMicros, endMicros);
      break;
    case DateTimeUnit::kQuarter:
      diff = diffMonths(startMicros, endMicros) / 3;
      break;
    case DateTimeUnit::kYear:
      diff = diffMonths(startMicros, endMicros) / 12;
      break;
    default:
      diff = (endMicros - startMicros) / microsInUnit(unit);
  }
  if (diff < std::numeric_limits<int64_t>::min() ||
      diff > std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  return static_cast<int64_t>(diff);
}

} // namespace facebook::velox::functions::sparksql
