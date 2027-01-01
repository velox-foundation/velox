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

#include <memory>
#include <optional>
#include <string>

#include "velox/dwio/common/Statistics.h"
#include "velox/dwio/parquet/common/RebaseDateTime.h"
#include "velox/dwio/parquet/reader/Metadata.h"
#include "velox/dwio/parquet/reader/ParquetTypeWithId.h"

namespace facebook::velox::parquet {

/// Rebase decision for one category of datetime columns (DATE/INT64 TIMESTAMP
/// or INT96 TIMESTAMP) in a Parquet file, mirroring Spark's
/// DataSourceUtils.RebaseSpec.
struct ColumnRebase {
  /// Rebase policy for this file's values.
  RebaseMode mode{RebaseMode::kCorrected};

  /// Time zone ID used to rebase timestamps when 'mode' is kLegacy: the file
  /// footer's time zone if present, otherwise the configured default.
  std::string timeZone;

  bool active() const {
    return mode != RebaseMode::kCorrected;
  }
};

/// Per-file rebase decisions for DATE and TIMESTAMP columns.
struct FileRebaseSpec {
  /// Policy for DATE and INT64 TIMESTAMP columns.
  ColumnRebase datetime;

  /// Policy for INT96 TIMESTAMP columns.
  ColumnRebase int96;

  bool active() const {
    return datetime.active() || int96.active();
  }

  /// Resolves per-file rebase modes from the Parquet footer metadata and
  /// session fallback modes, matching Spark's
  /// DataSourceUtils.datetimeRebaseSpec and int96RebaseSpec. Unset modes leave
  /// the corresponding columns untouched.
  static FileRebaseSpec create(
      const FileMetaDataPtr& metadata,
      std::optional<RebaseMode> datetimeMode,
      std::optional<RebaseMode> int96Mode,
      const std::string& defaultTimeZone);
};

/// Returns true if Spark rebases the given TIMESTAMP file column: all TIMESTAMP
/// columns except INT64 with isAdjustedToUTC == false (Spark's TimestampNTZ).
bool isRebasedTimestamp(const ParquetTypeWithId& fileType);

/// Adjusts column statistics for a Parquet column chunk when LEGACY rebasing
/// applies, so min/max pruning reflects rebased values:
///  - DATE: rebases min/max directly (rebaseJulianToGregorianDays is
///  monotonic).
///  - TIMESTAMP: keeps min/max when min >= 1900-01-01T00:00:00Z (identity);
///    otherwise clears min/max while preserving valueCount and hasNull.
std::unique_ptr<dwio::common::ColumnStatistics> adjustColumnStatisticsForRebase(
    std::unique_ptr<dwio::common::ColumnStatistics> stats,
    const ParquetTypeWithId& fileType,
    const FileRebaseSpec& rebase);

} // namespace facebook::velox::parquet
