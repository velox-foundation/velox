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

#include <cstddef>
#include <cstdint>

namespace facebook::velox::parquet::rebase_tables {

/// One post-1582 local mean time transition in Gregorian-to-Julian order.
/// Every zone's Julian-to-Gregorian post-1582 transition is the exact inverse
/// `(switchSeconds + diffSeconds, -diffSeconds)`.
struct Post1582Switch {
  int64_t switchSeconds;
  int32_t diffSeconds;
};

/// Frozen Spark 2.4 / 3.x time zone rebase metadata for one zone ID.
/// Before 1582-10-15 local time, every zone follows closed-form
/// Julian/Gregorian day rebasing shifted by `(timeOffsetSeconds,
/// calendarOffsetSeconds)`. Between 1582-10-15 and 1900-01-01T00:00:00Z, the
/// base difference is `timeOffsetSeconds - calendarOffsetSeconds`
/// (Gregorian->Julian), optionally refined by `post1582Count` entries starting
/// at `post1582Offset` in `kPost1582Switches`.
struct ZoneRebaseEntry {
  const char* zone;
  int32_t timeOffsetSeconds;
  int32_t calendarOffsetSeconds;
  uint16_t post1582Offset;
  uint8_t post1582Count;
};

/// Deduplicated pool of post-1582 LMT switches across all zones.
extern const Post1582Switch kPost1582Switches[];
extern const size_t kPost1582SwitchCount;

/// Sorted table of Spark time zone IDs and their rebase parameters.
extern const ZoneRebaseEntry kZoneTable[];
extern const size_t kZoneCount;

} // namespace facebook::velox::parquet::rebase_tables
