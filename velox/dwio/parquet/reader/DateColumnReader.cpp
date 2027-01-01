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

#include "velox/dwio/parquet/reader/DateColumnReader.h"

#include "velox/type/Filter.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::parquet {

namespace {

// Wraps an integer/date filter so values read from a Parquet DATE column are
// rebased (kLegacy) or validated (kException) before testing the filter.
class RebasedDateFilter final : public common::Filter {
 public:
  RebasedDateFilter(const common::Filter& inner, RebaseMode mode)
      : Filter(inner.isDeterministic(), inner.nullAllowed(), inner.kind()),
        inner_(inner),
        mode_(mode) {}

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

  bool testInt64(int64_t value) const final {
    const auto days = static_cast<int32_t>(value);
    if (mode_ == RebaseMode::kException) {
      if (days < kLastSwitchJulianDay) {
        throwAncientDatetimeInRead(/*int96=*/false);
      }
      return inner_.testInt64(days);
    }
    return inner_.testInt64(rebaseJulianToGregorianDays(days));
  }

 private:
  const common::Filter& inner_;
  const RebaseMode mode_;
};

} // namespace

DateColumnReader::DateColumnReader(
    const TypePtr& requestedType,
    std::shared_ptr<const dwio::common::TypeWithId> fileType,
    ParquetParams& params,
    common::ScanSpec& scanSpec)
    : IntegerColumnReader(requestedType, std::move(fileType), params, scanSpec),
      mode_(params.rebase().datetime.mode) {
  VELOX_CHECK(mode_ != RebaseMode::kCorrected);
}

bool DateColumnReader::needsRebasedFilter(const common::Filter* filter) const {
  if (filter == nullptr) {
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
      return mode_ == RebaseMode::kException && !scanSpec_->keepValues();
    default:
      return true;
  }
}

bool DateColumnReader::hasBulkPath() const {
  if (needsRebasedFilter(scanSpec_->filter())) {
    return false;
  }
  return IntegerColumnReader::hasBulkPath();
}

bool DateColumnReader::readsNullsOnly() const {
  if (needsRebasedFilter(scanSpec_->filter())) {
    return false;
  }
  return IntegerColumnReader::readsNullsOnly();
}

void DateColumnReader::read(
    int64_t offset,
    const RowSet& rows,
    const uint64_t* /*incomingNulls*/) {
  VELOX_CHECK_NULL(
      scanSpec_->valueHook(),
      "ValueHook pushdown is not supported on rebased Parquet DATE columns");
  prepareRead<int32_t>(offset, rows, nullptr);
  const auto* filter = scanSpec_->filter();
  if (needsRebasedFilter(filter)) {
    const bool isDense = rows.back() == rows.size() - 1;
    RebasedDateFilter wrapped(*filter, mode_);
    if (scanSpec_->keepValues()) {
      if (isDense) {
        readHelper<DateColumnReader, common::Filter, true>(
            &wrapped, rows, dwio::common::ExtractToReader(this));
      } else {
        readHelper<DateColumnReader, common::Filter, false>(
            &wrapped, rows, dwio::common::ExtractToReader(this));
      }
    } else {
      if (isDense) {
        readHelper<DateColumnReader, common::Filter, true>(
            &wrapped, rows, dwio::common::DropValues());
      } else {
        readHelper<DateColumnReader, common::Filter, false>(
            &wrapped, rows, dwio::common::DropValues());
      }
    }
  } else {
    readCommon<DateColumnReader, true>(rows);
  }
  readOffset_ += rows.back() + 1;
}

void DateColumnReader::getValues(const RowSet& rows, VectorPtr* result) {
  IntegerColumnReader::getValues(rows, result);
  if (allNull_ || !requestedType_->isDate()) {
    return;
  }
  auto* flat = (*result)->asFlatVector<int32_t>();
  VELOX_CHECK_NOT_NULL(flat);
  const auto* rawValues = flat->rawValues();
  const auto* nulls = flat->rawNulls();
  const auto size = flat->size();

  // Scan read-only first so kException and modern kLegacy batches avoid
  // copying the shared values buffer via mutableRawValues().
  vector_size_t firstAncient = size;
  for (vector_size_t i = 0; i < size; ++i) {
    if ((nulls == nullptr || !bits::isBitNull(nulls, i)) &&
        rawValues[i] < kLastSwitchJulianDay) {
      if (mode_ == RebaseMode::kException) {
        throwAncientDatetimeInRead(/*int96=*/false);
      }
      firstAncient = i;
      break;
    }
  }
  if (firstAncient == size) {
    return;
  }

  auto* mutableValues = flat->mutableRawValues();
  for (vector_size_t i = firstAncient; i < size; ++i) {
    if ((nulls == nullptr || !bits::isBitNull(nulls, i)) &&
        mutableValues[i] < kLastSwitchJulianDay) {
      mutableValues[i] = rebaseJulianToGregorianDays(mutableValues[i]);
    }
  }
}

} // namespace facebook::velox::parquet
