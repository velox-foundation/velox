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

#include "velox/functions/lib/DateTimeUnit.h"
#include "velox/type/Timestamp.h"
#include "velox/type/tz/TimeZoneMap.h"

namespace facebook::velox::functions::sparksql {

/// Returns the units from 'start' to 'end', rounded toward zero. Compares the
/// local date-times of 'start' and 'end' in 'timeZone', or in GMT if 'timeZone'
/// is null, at microsecond precision. For months, quarters and years, if 'end'
/// is on a later date than 'start' at an earlier time of day, or on an earlier
/// date at a later time of day, its date first moves a day toward that of
/// 'start'. Then counts the months between the dates, one fewer if that date is
/// in a later month on an earlier day of the month, or one more if it is in an
/// earlier month on a later day of the month. Returns std::nullopt if the
/// result does not fit in BIGINT.
std::optional<int64_t> timestampDiff(
    DateTimeUnit unit,
    const Timestamp& start,
    const Timestamp& end,
    const tz::TimeZone* timeZone);

} // namespace facebook::velox::functions::sparksql
