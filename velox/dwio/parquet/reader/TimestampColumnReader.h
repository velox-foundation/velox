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

#include "velox/dwio/parquet/reader/DatetimeRebase.h"
#include "velox/dwio/parquet/reader/IntegerColumnReader.h"
#include "velox/dwio/parquet/reader/ParquetColumnReader.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"

namespace facebook::velox::parquet {
namespace {

// Check the microsecond range regardless of the requested read precision.
Timestamp toDateTimestamp(int32_t value) {
  return Timestamp::fromMicros(Timestamp::fromDate(value).toMicros());
}

Timestamp toInt64Timestamp(int64_t value, TimestampPrecision filePrecision) {
  switch (filePrecision) {
    case TimestampPrecision::kMilliseconds:
      return Timestamp::fromMillis(value);
    case TimestampPrecision::kMicroseconds:
      return Timestamp::fromMicros(value);
    case TimestampPrecision::kNanoseconds:
      return Timestamp::fromNanos(value);
    default:
      VELOX_UNREACHABLE();
  }
}

Timestamp toInt96Timestamp(const int128_t& value) {
  // Convert int128_t to Int96 Timestamp by extracting days and nanos.
  const int32_t days = static_cast<int32_t>(value >> 64);
  const uint64_t nanos = value & ((((1ULL << 63) - 1ULL) << 1) + 1);
  return Timestamp::fromDaysAndNanos(days, nanos);
}

template <typename T>
Timestamp decodeAndRebaseTimestamp(
    const int128_t& encoded,
    TimestampPrecision filePrecision,
    TimestampPrecision requestedPrecision,
    bool needsConversion,
    RebaseMode mode,
    const std::optional<MicrosRebaser>& rebaser) {
  if constexpr (std::is_same_v<T, int32_t>) {
    auto days = static_cast<int32_t>(encoded);
    if (mode == RebaseMode::kLegacy) {
      days = rebaseJulianToGregorianDays(days);
    } else if (mode == RebaseMode::kException && days < kLastSwitchJulianDay) {
      throwAncientDatetimeInRead(/*int96=*/false);
    }
    return toDateTimestamp(days);
  } else {
    Timestamp ts;
    if constexpr (std::is_same_v<T, int64_t>) {
      ts = toInt64Timestamp(static_cast<int64_t>(encoded), filePrecision);
      if (needsConversion) {
        ts = ts.toPrecision(requestedPrecision);
      }
    } else {
      ts = toInt96Timestamp(encoded).toPrecision(requestedPrecision);
    }
    if (mode != RebaseMode::kCorrected) {
      ts =
          rebaseTimestampInRead(ts, mode, rebaser, std::is_same_v<T, int128_t>);
    }
    return ts;
  }
}

// Range filter for Parquet Timestamp (non-rebased path).
template <typename T>
class ParquetTimestampRange final : public common::TimestampRange {
 public:
  // Use int32_t for DATE and int128_t for INT96.
  static_assert(
      std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> ||
      std::is_same_v<T, int128_t>);

  ParquetTimestampRange(
      const Timestamp& lower,
      const Timestamp& upper,
      bool nullAllowed,
      TimestampPrecision filePrecision)
      : TimestampRange(lower, upper, nullAllowed),
        filePrecision_(filePrecision) {}

  bool testInt128(const int128_t& value) const final {
    Timestamp ts;
    if constexpr (std::is_same_v<T, int32_t>) {
      ts = toDateTimestamp(static_cast<int32_t>(value));
    } else if constexpr (std::is_same_v<T, int64_t>) {
      ts = toInt64Timestamp(static_cast<int64_t>(value), filePrecision_);
    } else if constexpr (std::is_same_v<T, int128_t>) {
      ts = toInt96Timestamp(value);
    }
    return ts >= this->lower() && ts <= this->upper();
  }

 private:
  // Only used when T is int64_t.
  const TimestampPrecision filePrecision_;
};

// Wraps any Timestamp filter so decoded values are rebased (kLegacy) or
// checked (kException) before testing the inner filter.
template <typename T>
class RebasedTimestampFilter final : public common::Filter {
 public:
  static_assert(
      std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> ||
      std::is_same_v<T, int128_t>);

  RebasedTimestampFilter(
      const common::Filter& inner,
      TimestampPrecision filePrecision,
      TimestampPrecision requestedPrecision,
      bool needsConversion,
      RebaseMode mode,
      const std::optional<MicrosRebaser>& rebaser)
      : Filter(inner.isDeterministic(), inner.nullAllowed(), inner.kind()),
        inner_(inner),
        filePrecision_(filePrecision),
        requestedPrecision_(requestedPrecision),
        needsConversion_(needsConversion),
        mode_(mode),
        rebaser_(rebaser) {}

  std::unique_ptr<Filter> clone(
      std::optional<bool> /*nullAllowed*/) const final {
    VELOX_UNREACHABLE();
  }

  bool testingEquals(const Filter& /*other*/) const final {
    VELOX_UNREACHABLE();
  }

  folly::dynamic serialize() const final {
    VELOX_UNREACHABLE();
  }

  bool testInt128(const int128_t& value) const final {
    const auto ts = decodeAndRebaseTimestamp<T>(
        value,
        filePrecision_,
        requestedPrecision_,
        needsConversion_,
        mode_,
        rebaser_);
    if (inner_.kind() == common::FilterKind::kIsNotNull) {
      return true;
    }
    return inner_.testTimestamp(ts);
  }

 private:
  const common::Filter& inner_;
  const TimestampPrecision filePrecision_;
  const TimestampPrecision requestedPrecision_;
  const bool needsConversion_;
  const RebaseMode mode_;
  const std::optional<MicrosRebaser>& rebaser_;
};

} // namespace

template <typename T>
class TimestampColumnReader : public IntegerColumnReader {
 public:
  // Use int32_t for DATE and int128_t for INT96.
  static_assert(
      std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> ||
      std::is_same_v<T, int128_t>);

  TimestampColumnReader(
      const TypePtr& requestedType,
      std::shared_ptr<const dwio::common::TypeWithId> fileType,
      ParquetParams& params,
      common::ScanSpec& scanSpec)
      : IntegerColumnReader(requestedType, fileType, params, scanSpec),
        requestedPrecision_(params.timestampPrecision()) {
    const auto& rebase = std::is_same_v<T, int128_t> ? params.rebase().int96
                                                     : params.rebase().datetime;
    if constexpr (std::is_same_v<T, int32_t>) {
      rebaseMode_ = rebase.mode;
    } else {
      rebaseMode_ =
          isRebasedTimestamp(static_cast<const ParquetTypeWithId&>(*fileType_))
          ? rebase.mode
          : RebaseMode::kCorrected;
      if (rebaseMode_ == RebaseMode::kLegacy) {
        rebaser_.emplace(
            MicrosRebaser::create(
                MicrosRebaser::Direction::kJulianToGregorian, rebase.timeZone));
      }
    }
    if constexpr (std::is_same_v<T, int64_t>) {
      const auto typeWithId =
          std::static_pointer_cast<const ParquetTypeWithId>(fileType_);
      if (auto logicalType = typeWithId->logicalType_) {
        VELOX_CHECK(
            logicalType->getType() == thrift::LogicalType::Type::TIMESTAMP);
        auto unit = logicalType->TIMESTAMP().as_const()->unit();
        const auto unitType = unit->getType();
        if (unitType == thrift::TimeUnit::Type::MILLIS) {
          filePrecision_ = TimestampPrecision::kMilliseconds;
        } else if (unitType == thrift::TimeUnit::Type::MICROS) {
          filePrecision_ = TimestampPrecision::kMicroseconds;
        } else if (unitType == thrift::TimeUnit::Type::NANOS) {
          filePrecision_ = TimestampPrecision::kNanoseconds;
        } else {
          VELOX_UNREACHABLE();
        }
      } else if (auto convertedType = typeWithId->convertedType_) {
        if (convertedType == thrift::ConvertedType::TIMESTAMP_MILLIS) {
          filePrecision_ = TimestampPrecision::kMilliseconds;
        } else if (convertedType == thrift::ConvertedType::TIMESTAMP_MICROS) {
          filePrecision_ = TimestampPrecision::kMicroseconds;
        } else {
          VELOX_UNREACHABLE();
        }
      } else {
        VELOX_NYI("Logical type and converted type are not provided.");
      }
      if (filePrecision_ != requestedPrecision_) {
        needsConversion_ = true;
      }
    }
  }

  bool hasBulkPath() const override {
    return false;
  }

  bool readsNullsOnly() const override {
    if (needsRebasedFilter(scanSpec_->filter())) {
      return false;
    }
    return IntegerColumnReader::readsNullsOnly();
  }

  bool supportsValueHook() const override {
    return rebaseMode_ == RebaseMode::kCorrected;
  }

  void getValues(const RowSet& rows, VectorPtr* result) override {
    getFlatValues<Timestamp, Timestamp>(rows, result, requestedType_);
    if (allNull_) {
      return;
    }

    // Adjust timestamp nanos to the requested precision.
    VectorPtr resultVector = *result;
    auto rawValues =
        resultVector->asUnchecked<FlatVector<Timestamp>>()->mutableRawValues();
    for (auto i = 0; i < numValues_; ++i) {
      if (resultVector->isNullAt(i)) {
        continue;
      }

      const int128_t encoded = reinterpret_cast<int128_t&>(rawValues[i]);
      rawValues[i] = decodeAndRebaseTimestamp<T>(
          encoded,
          filePrecision_,
          requestedPrecision_,
          needsConversion_,
          rebaseMode_,
          rebaser_);
    }
  }

  template <
      typename Reader,
      typename TFilter,
      bool isDense,
      typename ExtractValues>
  void readHelper(
      const velox::common::Filter* filter,
      const RowSet& rows,
      ExtractValues extractValues) {
    if (auto* range = dynamic_cast<const common::TimestampRange*>(filter)) {
      ParquetTimestampRange<T> newRange{
          range->lower(), range->upper(), range->nullAllowed(), filePrecision_};
      this->readWithVisitor(
          rows,
          dwio::common::ColumnVisitor<
              int128_t,
              common::TimestampRange,
              ExtractValues,
              isDense>(newRange, this, rows, extractValues));
    } else if (
        auto* multiRange = dynamic_cast<const common::MultiRange*>(filter)) {
      std::vector<std::unique_ptr<common::Filter>> filters;
      filters.reserve(multiRange->filters().size());
      for (const auto& subFilter : multiRange->filters()) {
        if (auto* range =
                dynamic_cast<common::TimestampRange*>(subFilter.get())) {
          filters.emplace_back(
              std::make_unique<ParquetTimestampRange<T>>(
                  range->lower(),
                  range->upper(),
                  range->nullAllowed(),
                  filePrecision_));
        } else {
          filters.emplace_back(subFilter->clone(subFilter->nullAllowed()));
        }
      }
      auto newMultiRange =
          common::MultiRange(std::move(filters), multiRange->nullAllowed());
      this->readWithVisitor(
          rows,
          dwio::common::ColumnVisitor<
              int128_t,
              common::MultiRange,
              ExtractValues,
              isDense>(newMultiRange, this, rows, extractValues));
    } else {
      this->readWithVisitor(
          rows,
          dwio::common::
              ColumnVisitor<int128_t, TFilter, ExtractValues, isDense>(
                  *static_cast<const TFilter*>(filter),
                  this,
                  rows,
                  extractValues));
    }
  }

  void read(
      int64_t offset,
      const RowSet& rows,
      const uint64_t* /*incomingNulls*/) override {
    // Use int128_t as a workaround. Timestamp in Velox is of 16-byte length.
    prepareRead<int128_t>(offset, rows, nullptr);
    const auto* filter = scanSpec_->filter();
    if (needsRebasedFilter(filter)) {
      VELOX_CHECK_NULL(
          scanSpec_->valueHook(),
          "ValueHook pushdown is not supported on rebased Parquet TIMESTAMP columns");
      const bool isDense = rows.back() == rows.size() - 1;
      RebasedTimestampFilter<T> wrapped(
          *filter,
          filePrecision_,
          requestedPrecision_,
          needsConversion_,
          rebaseMode_,
          rebaser_);
      if (scanSpec_->keepValues()) {
        if (isDense) {
          this->readWithVisitor(
              rows,
              dwio::common::ColumnVisitor<
                  int128_t,
                  common::Filter,
                  dwio::common::ExtractToReader,
                  true>(
                  wrapped, this, rows, dwio::common::ExtractToReader(this)));
        } else {
          this->readWithVisitor(
              rows,
              dwio::common::ColumnVisitor<
                  int128_t,
                  common::Filter,
                  dwio::common::ExtractToReader,
                  false>(
                  wrapped, this, rows, dwio::common::ExtractToReader(this)));
        }
      } else {
        if (isDense) {
          this->readWithVisitor(
              rows,
              dwio::common::ColumnVisitor<
                  int128_t,
                  common::Filter,
                  dwio::common::DropValues,
                  true>(wrapped, this, rows, dwio::common::DropValues()));
        } else {
          this->readWithVisitor(
              rows,
              dwio::common::ColumnVisitor<
                  int128_t,
                  common::Filter,
                  dwio::common::DropValues,
                  false>(wrapped, this, rows, dwio::common::DropValues()));
        }
      }
    } else {
      readCommon<TimestampColumnReader, true>(rows);
    }
    readOffset_ += rows.back() + 1;
  }

 private:
  bool needsRebasedFilter(const common::Filter* filter) const {
    if (rebaseMode_ == RebaseMode::kCorrected || filter == nullptr) {
      return false;
    }
    switch (filter->kind()) {
      case common::FilterKind::kAlwaysTrue:
      case common::FilterKind::kAlwaysFalse:
      case common::FilterKind::kIsNull:
        return false;
      case common::FilterKind::kIsNotNull:
        // In kException mode on a filter-only column, getValues() is never
        // called, so non-null values must be checked during read().
        return rebaseMode_ == RebaseMode::kException &&
            !scanSpec_->keepValues();
      default:
        return true;
    }
  }

  // The requested precision can be specified from HiveConfig to read timestamp
  // from Parquet.
  const TimestampPrecision requestedPrecision_;

  // The precision of int64_t timestamp in Parquet. Only used when T is int64_t.
  TimestampPrecision filePrecision_{TimestampPrecision::kNanoseconds};

  // Whether Int64 Timestamp needs to be converted to the requested precision.
  bool needsConversion_{false};

  // Rebase policy for values stored in the hybrid Julian/Gregorian calendar.
  RebaseMode rebaseMode_{RebaseMode::kCorrected};
  std::optional<MicrosRebaser> rebaser_;
};

} // namespace facebook::velox::parquet
