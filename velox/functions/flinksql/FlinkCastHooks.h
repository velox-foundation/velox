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

#include "velox/core/QueryConfig.h"
#include "velox/expression/CastHooks.h"

namespace facebook::velox::functions::flinksql {

/// Provides cast hooks following Flink semantics. A fraction is cut toward
/// zero, not rounded, when casting a DECIMAL, REAL or DOUBLE to an integer
/// type (CAST(2.5 AS INT) is 2), and a string is read as a decimal number
/// whose fraction is cut (CAST('2.5' AS INT) is 2).
class FlinkCastHooks : public exec::CastHooks {
 public:
  explicit FlinkCastHooks(const core::QueryConfig& config);

  Expected<Timestamp> castStringToTimestamp(
      const StringView& view,
      bool adjustTimezone) const override;

  Expected<Timestamp> castIntToTimestamp(int64_t seconds) const override;

  Expected<Timestamp> castBooleanToTimestamp(bool seconds) const override;

  Expected<int64_t> castTimestampToBigint(Timestamp timestamp) const override;

  Expected<std::optional<Timestamp>> castDoubleToTimestamp(
      double seconds) const override;

  Expected<int32_t> castStringToDate(
      const StringView& dateString) const override;

  Expected<int64_t> castStringToTime(
      StringView timeString,
      const tz::TimeZone* timeZone,
      int64_t sessionStartTimeMs) const override;

  /// Allows 'NaN', 'Infinity' and '-Infinity', but not 'Inf' or these strings
  /// with different letter cases unless the
  /// cast_string_to_floating_point_lenient_inf_nan query config is set.
  Expected<float> castStringToReal(const StringView& data) const override;

  /// Same as castStringToReal, for DOUBLE.
  Expected<double> castStringToDouble(const StringView& data) const override;

  /// Trims only the space character (U+0020) from both ends of a string
  /// before it is cast to a number: CAST(' 12 ' AS INT) is 12, while a tab,
  /// a newline or U+00A0 is an error.
  StringView removeWhiteSpaces(const StringView& view) const override;

  const TimestampToStringOptions& timestampToStringOptions() const override {
    return options_;
  }

  TimestampToStringOptions timestampUtcToStringOptions() const override;

  /// Cuts the fraction of a DECIMAL toward zero when casting to an integer
  /// type.
  bool truncateDecimalToIntegral() const override {
    return true;
  }

  bool applyTryCastRecursively() const override {
    return false;
  }

  exec::PolicyType getPolicy() const override {
    return exec::PolicyType::FlinkCastPolicy;
  }

  bool supportsTimestampUtc() const override {
    return false;
  }

  bool isScientific() const override {
    return false;
  }

 private:
  // See QueryConfig::kCastStringToFloatingPointLenientInfNan.
  const bool lenientInfNan_;
  TimestampToStringOptions options_{
      .precision = TimestampToStringOptions::Precision::kMilliseconds};
};

} // namespace facebook::velox::functions::flinksql
