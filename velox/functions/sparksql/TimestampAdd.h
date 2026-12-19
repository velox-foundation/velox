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

/// Adds 'quantity' units to 'timestamp'. A unit shorter than a day adds a
/// fixed number of microseconds. A longer unit adds days or months to the
/// local date-time of 'timestamp' in 'timeZone', or in GMT if 'timeZone' is
/// null. A local result in a DST gap moves forward by the length of the gap,
/// and one in a DST overlap keeps the offset of 'timestamp' if valid, or else
/// takes the earlier instant. Returns std::nullopt if 'timestamp', the
/// microseconds to add or the result are out of the BIGINT microsecond range,
/// or if the days or months do not fit in INTEGER.
std::optional<Timestamp> timestampAdd(
    DateTimeUnit unit,
    int64_t quantity,
    const Timestamp& timestamp,
    const tz::TimeZone* timeZone);

} // namespace facebook::velox::functions::sparksql
