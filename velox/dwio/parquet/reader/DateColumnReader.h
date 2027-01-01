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

#include "velox/dwio/parquet/common/RebaseDateTime.h"
#include "velox/dwio/parquet/reader/IntegerColumnReader.h"

namespace facebook::velox::parquet {

/// Reads a Parquet DATE column whose values are rebased from the hybrid
/// Julian/Gregorian calendar to the proleptic Gregorian calendar (kLegacy) or
/// checked for ancient dates (kException). Evaluates pushed-down filters on
/// rebased values directly so scans need no connector-level filter workarounds.
class DateColumnReader : public IntegerColumnReader {
 public:
  DateColumnReader(
      const TypePtr& requestedType,
      std::shared_ptr<const dwio::common::TypeWithId> fileType,
      ParquetParams& params,
      common::ScanSpec& scanSpec);

  bool hasBulkPath() const override;

  bool readsNullsOnly() const override;

  bool supportsValueHook() const override {
    return false;
  }

  void read(int64_t offset, const RowSet& rows, const uint64_t* incomingNulls)
      override;

  void getValues(const RowSet& rows, VectorPtr* result) override;

 private:
  // Returns true if 'filter' must be wrapped to evaluate against rebased
  // values (or to validate non-null values in kException mode).
  bool needsRebasedFilter(const common::Filter* filter) const;

  const RebaseMode mode_;
};

} // namespace facebook::velox::parquet
