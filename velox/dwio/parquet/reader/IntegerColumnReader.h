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

#include "velox/dwio/common/SelectiveIntegerColumnReader.h"
#include "velox/dwio/parquet/reader/ParquetColumnReader.h"
#include "velox/dwio/parquet/reader/ParquetData.h"
#include "velox/dwio/parquet/reader/ParquetTypeWithId.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/type/DecimalUtil.h"

namespace facebook::velox::parquet {

class IntegerColumnReader : public dwio::common::SelectiveIntegerColumnReader {
 public:
  IntegerColumnReader(
      const TypePtr& requestedType,
      std::shared_ptr<const dwio::common::TypeWithId> fileType,
      ParquetParams& params,
      common::ScanSpec& scanSpec)
      : SelectiveIntegerColumnReader(
            requestedType,
            params,
            scanSpec,
            std::move(fileType)),
        narrowedKind_(
            static_cast<const ParquetTypeWithId&>(this->fileType())
                .narrowedIntKind(requestedType->kind())) {}

  void filterRowGroups(
      uint64_t rowGroupSize,
      const dwio::common::StatsContext& context,
      dwio::common::FormatData::FilterRowGroupsResult& result) const override {
    if (!narrowedKind_) {
      SelectiveIntegerColumnReader::filterRowGroups(
          rowGroupSize, context, result);
    }
  }

  bool hasBulkPath() const override {
    if (formatData_->as<ParquetData>().isDeltaBinaryPacked()) {
      return false;
    }
    if (this->fileType().type()->isLongDecimal()) {
      return false;
    }
    if (this->fileType().type()->isShortDecimal()) {
      // Dictionary-encoded: always has bulk path (indices are integers).
      if (formatData_->as<ParquetData>().hasDictionary()) {
        return true;
      }
      // PLAIN INT64: data is 8-byte little-endian, directly bulk-readable.
      auto& parquetFileType =
          static_cast<const ParquetTypeWithId&>(this->fileType());
      return parquetFileType.parquetType_ == thrift::Type::INT64;
    }
    return true;
  }

  void seekToRowGroup(int64_t index) override {
    SelectiveIntegerColumnReader::seekToRowGroup(index);
    scanState().clear();
    readOffset_ = 0;
    formatData_->as<ParquetData>().seekToRowGroup(index);
  }

  uint64_t skip(uint64_t numValues) override {
    formatData_->as<ParquetData>().skip(numValues);
    return numValues;
  }

  void getValues(const RowSet& rows, VectorPtr* result) override {
    auto& fileType = static_cast<const ParquetTypeWithId&>(*fileType_);
    const auto& logicalType = fileType.logicalType_;
    if (logicalType &&
        logicalType->getType() == thrift::LogicalType::Type::INTEGER &&
        !*logicalType->INTEGER()->isSigned()) {
      getUnsignedIntValues(rows, requestedType_, result);
    } else {
      getIntValues(rows, requestedType_, result);
      if (requestedType_->isDecimal() && !allNull_) {
        rescaleDecimalValues(fileType, *result);
      }
    }
  }

  void read(
      int64_t offset,
      const RowSet& rows,
      const uint64_t* /*incomingNulls*/) override {
    VELOX_WIDTH_DISPATCH(
        parquetSizeOfIntKind(fileType_->type()->kind()),
        prepareRead,
        offset,
        rows,
        nullptr);
    readCommon<IntegerColumnReader, true>(rows);
    readOffset_ += rows.back() + 1;
  }

  template <typename Visitor>
  void readWithVisitor(const RowSet& rows, Visitor visitor) {
    auto& data = formatData_->as<ParquetData>();
    if constexpr (
        Visitor::kHasFilter &&
        std::is_same_v<typename Visitor::DataType, int32_t>) {
      if (narrowedKind_) {
        const NarrowingFilter<common::Filter> filter{
            visitor.filter(), *narrowedKind_};
        using FilteredVisitor = dwio::common::ColumnVisitor<
            int32_t,
            NarrowingFilter<common::Filter>,
            typename Visitor::Extract,
            Visitor::dense>;
        data.readWithVisitor(
            FilteredVisitor(filter, this, rows, visitor.extractValues()));
        return;
      }
    }
    data.readWithVisitor(visitor);
  }

 private:
  // Keep the decoder and dictionary at physical width. Only the predicate
  // sees the same signed low bits as the projected TINYINT or SMALLINT.
  template <typename TFilter>
  struct NarrowingFilter {
    const TFilter& filter;
    const TypeKind target;
    static constexpr bool deterministic = TFilter::deterministic;

    bool testInt64(int64_t value) const {
      return filter.testInt64(
          target == TypeKind::TINYINT ? static_cast<int8_t>(value)
                                      : static_cast<int16_t>(value));
    }

    xsimd::batch_bool<int32_t> testValues(xsimd::batch<int32_t> values) const {
      const int shift = target == TypeKind::TINYINT ? 24 : 16;
      return filter.testValues((values << shift) >> shift);
    }

    bool testNull() const {
      return filter.testNull();
    }

    int getPrecedingPositionsToFail() const {
      return filter.getPrecedingPositionsToFail();
    }

    int getSucceedingPositionsToFail() const {
      return filter.getSucceedingPositionsToFail();
    }
  };

  const std::optional<TypeKind> narrowedKind_;

  // Rescales integer or decimal values to match the requested decimal type.
  // For INT->Decimal, fileScale is 0; for Decimal->Decimal, fileScale comes
  // from the file's decimal type.
  void rescaleDecimalValues(
      const ParquetTypeWithId& fileType,
      VectorPtr& result) {
    int32_t requestedScale = getDecimalPrecisionScale(*requestedType_).second;
    int32_t fileScale = fileType.type()->isDecimal()
        ? getDecimalPrecisionScale(*fileType.type()).second
        : 0;
    int32_t scaleAdjust = requestedScale - fileScale;
    VELOX_USER_CHECK_GE(
        scaleAdjust,
        0,
        "Parquet does not support scale narrowing: {}",
        scaleAdjust);
    VELOX_USER_CHECK_LE(
        scaleAdjust,
        LongDecimalType::kMaxPrecision,
        "Scale adjustment exceeds max decimal precision: {}",
        scaleAdjust);

    if (scaleAdjust > 0) {
      if (requestedType_->isShortDecimal()) {
        // Safe to cast: kPowersOfTen[scaleAdjust] fits in int64_t because
        // scaleAdjust <= maxPrecision(18) and 10^18 < 2^63.
        applyDecimalScaleMultiplier<int64_t>(
            result,
            static_cast<int64_t>(DecimalUtil::kPowersOfTen[scaleAdjust]));
      } else {
        applyDecimalScaleMultiplier<int128_t>(
            result, DecimalUtil::kPowersOfTen[scaleAdjust]);
      }
    }
  }

  /// Multiplies all non-null values in result by multiplier.
  /// Overflow is impossible because convertType validates precInc >= scaleInc,
  /// guaranteeing that originalValue * 10^scaleAdjust fits within the target
  /// precision.
  template <typename T>
  void applyDecimalScaleMultiplier(const VectorPtr& result, T multiplier)
      const {
    auto* flat = result->asUnchecked<FlatVector<T>>();
    auto* rawValues = flat->mutableRawValues();
    const auto* rawNulls = flat->rawNulls();
    const auto size = flat->size();
    if (!rawNulls) {
      for (vector_size_t i = 0; i < size; ++i) {
        rawValues[i] *= multiplier;
      }
    } else {
      for (vector_size_t i = 0; i < size; ++i) {
        if (bits::isBitSet(rawNulls, i)) {
          rawValues[i] *= multiplier;
        }
      }
    }
  }
};

} // namespace facebook::velox::parquet
