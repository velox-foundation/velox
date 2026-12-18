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

#include <string>

#include "velox/common/base/Macros.h"
#include "velox/core/QueryConfig.h"
#include "velox/functions/lib/TimeUtils.h"
#include "velox/functions/prestosql/types/TimestampWithTimeZoneType.h"

namespace facebook::velox {

/// Selects the zone used to render a packed TIMESTAMP WITH TIME ZONE.
class TimestampWithTimeZoneRenderZone {
 public:
  /// Controls when the configured session zone is validated and resolved.
  enum class SessionZoneResolution { kEager, kOnDemand };

  /// Captures the query's render-zone policy.
  explicit TimestampWithTimeZoneRenderZone(const core::QueryConfig& config)
      : TimestampWithTimeZoneRenderZone(config, SessionZoneResolution::kEager) {
  }

  /// Captures the policy with configurable session-zone resolution.
  TimestampWithTimeZoneRenderZone(
      const core::QueryConfig& config,
      SessionZoneResolution resolution)
      : ignoreTimeZoneLabel_(config.ignoreTimeZoneLabel()),
        sessionTimeZoneName_(config.sessionTimezone()),
        fixedZone_(
            ignoreTimeZoneLabel_ && resolution == SessionZoneResolution::kEager
                ? functions::getSessionTimeZone(sessionTimeZoneName_)
                : nullptr) {}

  /// Renders every value in 'zone', the constant zone argument of a function,
  /// whatever the query's policy.
  explicit TimestampWithTimeZoneRenderZone(const tz::TimeZone* zone)
      : ignoreTimeZoneLabel_(true), fixedZone_(zone) {
    VELOX_CHECK_NOT_NULL(zone);
  }

  /// Returns the zone argument if given, the session zone when the stored label
  /// is ignored, and the value's stored zone otherwise.
  VELOX_GPU_COMPATIBLE const tz::TimeZone* get(
      int64_t timestampWithTimeZone) const {
    if (!ignoreTimeZoneLabel_) {
      return tz::locateZone(unpackZoneKeyId(timestampWithTimeZone));
    }
    if (fixedZone_ == nullptr) {
      fixedZone_ = functions::getSessionTimeZone(sessionTimeZoneName_);
    }
    return fixedZone_;
  }

 private:
  // True when the stored zone is ignored: under the query's
  // ignore_time_zone_label, or when a zone argument fixes the render zone.
  const bool ignoreTimeZoneLabel_;
  // Retains the configured name for on-demand resolution.
  const std::string sessionTimeZoneName_;
  // Renders every value when the label is ignored: the zone argument, or the
  // session zone once resolved.
  mutable const tz::TimeZone* fixedZone_;
};

} // namespace facebook::velox
