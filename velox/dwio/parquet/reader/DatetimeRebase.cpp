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

#include "velox/dwio/parquet/reader/DatetimeRebase.h"

#include "velox/type/Timestamp.h"

namespace facebook::velox::parquet {

namespace {

constexpr std::string_view kSparkVersionKey = "org.apache.spark.version";
constexpr std::string_view kSparkLegacyDatetimeKey =
    "org.apache.spark.legacyDateTime";
constexpr std::string_view kSparkLegacyInt96Key =
    "org.apache.spark.legacyINT96";
constexpr std::string_view kSparkTimeZoneKey = "org.apache.spark.timeZone";

ColumnRebase decideColumnRebase(
    const FileMetaDataPtr& metadata,
    RebaseMode modeByConfig,
    std::string_view minVersion,
    std::string_view markerKey,
    const std::string& defaultTimeZone) {
  RebaseMode mode = modeByConfig;
  if (const auto version = metadata.keyValueMetadataFind(kSparkVersionKey)) {
    // Matches Spark's DataSourceUtils.getRebaseSpec, which compares version
    // strings lexicographically.
    mode = (*version < minVersion ||
            metadata.keyValueMetadataFind(markerKey).has_value())
        ? RebaseMode::kLegacy
        : RebaseMode::kCorrected;
  }
  ColumnRebase result;
  result.mode = mode;
  if (mode == RebaseMode::kLegacy) {
    const auto timeZone = metadata.keyValueMetadataFind(kSparkTimeZoneKey);
    result.timeZone = timeZone.has_value() ? *timeZone : defaultTimeZone;
  }
  return result;
}

} // namespace

FileRebaseSpec FileRebaseSpec::create(
    const FileMetaDataPtr& metadata,
    std::optional<RebaseMode> datetimeMode,
    std::optional<RebaseMode> int96Mode,
    const std::string& defaultTimeZone) {
  FileRebaseSpec spec;
  if (datetimeMode.has_value()) {
    spec.datetime = decideColumnRebase(
        metadata,
        *datetimeMode,
        "3.0.0",
        kSparkLegacyDatetimeKey,
        defaultTimeZone);
  }
  if (int96Mode.has_value()) {
    spec.int96 = decideColumnRebase(
        metadata, *int96Mode, "3.1.0", kSparkLegacyInt96Key, defaultTimeZone);
  }
  return spec;
}

bool isRebasedTimestamp(const ParquetTypeWithId& fileType) {
  if (const auto& logicalType = fileType.logicalType_; logicalType &&
      logicalType->getType() == thrift::LogicalType::Type::TIMESTAMP) {
    return *logicalType->TIMESTAMP().as_const()->isAdjustedToUTC();
  }
  return true;
}

std::unique_ptr<dwio::common::ColumnStatistics> adjustColumnStatisticsForRebase(
    std::unique_ptr<dwio::common::ColumnStatistics> stats,
    const ParquetTypeWithId& fileType,
    const FileRebaseSpec& rebase) {
  if (stats == nullptr || !rebase.active()) {
    return stats;
  }

  if (fileType.type()->isDate()) {
    if (rebase.datetime.mode != RebaseMode::kLegacy) {
      return stats;
    }
    const auto* intStats =
        dynamic_cast<const dwio::common::IntegerColumnStatistics*>(stats.get());
    if (intStats == nullptr) {
      return stats;
    }
    auto minVal = intStats->getMinimum();
    auto maxVal = intStats->getMaximum();
    if ((!minVal.has_value() || *minVal >= kLastSwitchJulianDay) &&
        (!maxVal.has_value() || *maxVal >= kLastSwitchJulianDay)) {
      return stats;
    }
    // rebaseJulianToGregorianDays is monotonically non-decreasing across all
    // int32 values, so rebasing [min, max] preserves exact bounds.
    if (minVal.has_value()) {
      minVal = rebaseJulianToGregorianDays(static_cast<int32_t>(*minVal));
    }
    if (maxVal.has_value()) {
      maxVal = rebaseJulianToGregorianDays(static_cast<int32_t>(*maxVal));
    }
    return std::make_unique<dwio::common::IntegerColumnStatistics>(
        intStats->getNumberOfValues(),
        intStats->hasNull(),
        intStats->getRawSize(),
        intStats->getSize(),
        minVal,
        maxVal,
        std::nullopt);
  }

  if (fileType.type()->kind() == TypeKind::TIMESTAMP &&
      isRebasedTimestamp(fileType)) {
    const bool isInt96 = fileType.parquetType_.has_value() &&
        fileType.parquetType_.value() == thrift::Type::INT96;
    const auto& columnRebase = isInt96 ? rebase.int96 : rebase.datetime;
    if (columnRebase.mode != RebaseMode::kLegacy) {
      return stats;
    }
    const auto* tsStats =
        dynamic_cast<const dwio::common::TimestampColumnStatistics*>(
            stats.get());
    if (tsStats == nullptr) {
      return stats;
    }
    // Timestamps >= 1900-01-01T00:00:00Z are untouched in every time zone.
    const auto cutoff = Timestamp::fromMicros(kLastSwitchJulianMicros);
    if (tsStats->getMinimum().has_value() && *tsStats->getMinimum() >= cutoff) {
      return stats;
    }
    // Timestamp rebasing is non-monotonic across LMT transitions and can cross
    // 1900-01-01 by > 24h (e.g., Pacific/Kiritimati). Drop min/max while
    // retaining null/value counts for IS NULL / IS NOT NULL pruning.
    return std::make_unique<dwio::common::TimestampColumnStatistics>(
        tsStats->getNumberOfValues(),
        tsStats->hasNull(),
        tsStats->getRawSize(),
        tsStats->getSize(),
        std::nullopt,
        std::nullopt);
  }

  return stats;
}

} // namespace facebook::velox::parquet
