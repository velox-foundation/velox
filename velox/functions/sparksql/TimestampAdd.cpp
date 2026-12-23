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
#include "velox/functions/sparksql/TimestampAdd.h"

#include <chrono>
#include <limits>

#include "velox/functions/lib/DateTimeUtil.h"
#include "velox/functions/lib/TimeUtilsCore.h"
#include "velox/functions/sparksql/TimestampUtils.h"
#include "velox/type/HugeInt.h"

namespace facebook::velox::functions::sparksql {

namespace {

// Returns whether 'timestamp' converts to a BIGINT number of microseconds.
bool inMicrosRange(const Timestamp& timestamp) {
  const auto micros = static_cast<int128_t>(timestamp.getSeconds()) *
          Timestamp::kMicrosecondsInSecond +
      timestamp.getNanos() / Timestamp::kNanosecondsInMicrosecond;
  return micros >= std::numeric_limits<int64_t>::min() &&
      micros <= std::numeric_limits<int64_t>::max();
}

// Adds 'quantity' units shorter than a day to 'timestamp', which is in the
// BIGINT microsecond range, and keeps its nanoseconds below a microsecond.
// Returns std::nullopt if the microseconds to add or the result are out of
// that range.
std::optional<Timestamp>
addMicros(DateTimeUnit unit, int64_t quantity, const Timestamp& timestamp) {
  int64_t microsInUnit{1};
  switch (unit) {
    case DateTimeUnit::kMicrosecond:
      break;
    case DateTimeUnit::kMillisecond:
      microsInUnit = Timestamp::kMicrosecondsInMillisecond;
      break;
    case DateTimeUnit::kSecond:
      microsInUnit = Timestamp::kMicrosecondsInSecond;
      break;
    case DateTimeUnit::kMinute:
      microsInUnit = kSecondsInMinute * Timestamp::kMicrosecondsInSecond;
      break;
    case DateTimeUnit::kHour:
      microsInUnit = kSecondsInHour * Timestamp::kMicrosecondsInSecond;
      break;
    default:
      VELOX_UNREACHABLE();
  }
  int64_t micros{0};
  int64_t resultMicros{0};
  if (__builtin_mul_overflow(quantity, microsInUnit, &micros) ||
      __builtin_add_overflow(timestamp.toMicros(), micros, &resultMicros)) {
    return std::nullopt;
  }
  const auto result = Timestamp::fromMicros(resultMicros);
  return Timestamp(
      result.getSeconds(),
      result.getNanos() +
          timestamp.getNanos() % Timestamp::kNanosecondsInMicrosecond);
}

// Returns whether 'quantity' units of at least a day convert to an INTEGER
// number of days or months.
bool fitsInInteger(DateTimeUnit unit, int64_t quantity) {
  int32_t factor{1};
  switch (unit) {
    case DateTimeUnit::kWeek:
      factor = kDaysInWeek;
      break;
    case DateTimeUnit::kQuarter:
      factor = 3;
      break;
    case DateTimeUnit::kYear:
      factor = 12;
      break;
    default:
      break;
  }
  int32_t amount{0};
  return quantity >= std::numeric_limits<int32_t>::min() &&
      quantity <= std::numeric_limits<int32_t>::max() &&
      !__builtin_mul_overflow(static_cast<int32_t>(quantity), factor, &amount);
}

// Converts local 'time' in 'zone' to GMT. A nonexistent 'time' (DST gap)
// moves forward by the length of the gap. An ambiguous 'time' (DST overlap)
// keeps 'preferredOffset', an offset from GMT in seconds, if it is one of its
// two offsets, or else takes the earlier instant.
Timestamp toGMTWithPreferredOffset(
    const Timestamp& time,
    const tz::TimeZone& zone,
    int64_t preferredOffset) {
  // An offset is valid for 'time' if its instant maps back to 'time', which no
  // instant does for a nonexistent 'time'.
  const std::chrono::seconds preferred{time.getSeconds() - preferredOffset};
  if (zone.toLocalChecked(preferred).count() == time.getSeconds()) {
    return Timestamp(preferred.count(), time.getNanos());
  }
  Timestamp result{time};
  toGMTWithGapCorrection(result, zone);
  return result;
}

} // namespace

std::optional<Timestamp> timestampAdd(
    DateTimeUnit unit,
    int64_t quantity,
    const Timestamp& timestamp,
    const tz::TimeZone* timeZone) {
  if (!inMicrosRange(timestamp)) {
    return std::nullopt;
  }
  if (isTimeUnit(unit)) {
    return addMicros(unit, quantity, timestamp);
  }
  if (!fitsInInteger(unit, quantity)) {
    return std::nullopt;
  }
  Timestamp local{timestamp};
  if (timeZone != nullptr) {
    local.toTimezone(*timeZone);
  }
  Timestamp result{addToTimestamp(local, unit, static_cast<int32_t>(quantity))};
  // Days or months that fit in INTEGER keep 'result' within the range that
  // time zone conversion supports.
  if (timeZone != nullptr) {
    result = toGMTWithPreferredOffset(
        result, *timeZone, local.getSeconds() - timestamp.getSeconds());
  }
  if (!inMicrosRange(result)) {
    return std::nullopt;
  }
  return result;
}

} // namespace facebook::velox::functions::sparksql
