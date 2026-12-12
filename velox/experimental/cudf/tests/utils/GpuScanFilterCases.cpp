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

#include "velox/experimental/cudf/tests/utils/GpuScanFilterCases.h"

#include "velox/type/DecimalUtil.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"

namespace facebook::velox::cudf_velox::test {

using velox::common::FilterKind;

namespace {

// Whether 'type' is one of 'types'. Compares types, not kinds: DATE has the
// kind of INTEGER, and a short DECIMAL the kind of BIGINT.
bool isOneOf(const Type& type, std::initializer_list<TypePtr> types) {
  return std::ranges::any_of(
      types, [&](const TypePtr& other) { return type == *other; });
}

} // namespace

std::vector<TypePtr> GpuScanFilterCases::types() {
  return {
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      TIMESTAMP(),
      DATE(),
      DECIMAL(10, 2),
      DECIMAL(18, 4),
      DECIMAL(38, 6),
      VARBINARY(),
      INTERVAL_DAY_TIME(),
      ARRAY(BIGINT()),
  };
}

bool GpuScanFilterCases::allowed(const FilterCase& filterCase) {
  const auto& type = *filterCase.type;
  const bool integer = type.isShortDecimal() ||
      isOneOf(type, {TINYINT(), SMALLINT(), INTEGER(), BIGINT(), DATE()});
  switch (filterCase.kind) {
    case FilterKind::kIsNull:
    case FilterKind::kIsNotNull:
      return type.isDecimal() ||
          isOneOf(
                 type,
                 {BOOLEAN(),
                  TINYINT(),
                  SMALLINT(),
                  INTEGER(),
                  BIGINT(),
                  REAL(),
                  DOUBLE(),
                  VARCHAR(),
                  TIMESTAMP(),
                  DATE()});
    case FilterKind::kBoolValue:
      return isOneOf(type, {BOOLEAN()});
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintMultiRange:
    case FilterKind::kBigintValuesUsingBitmask:
      return integer;
    case FilterKind::kBigintValuesUsingHashTable:
      // The AST compares the column with BIGINT literals.
      return type.isShortDecimal() || isOneOf(type, {BIGINT()});
    case FilterKind::kHugeintRange:
    case FilterKind::kHugeintValuesUsingHashTable:
      return type.isLongDecimal();
    case FilterKind::kDoubleRange:
    case FilterKind::kFloatRange:
    case FilterKind::kMultiRange:
      if (isOneOf(type, {REAL(), DOUBLE()})) {
        // Velox keeps NaN in a range with no upper bound, and the AST drops
        // it.
        return filterCase.upper != FilterBound::kUnbounded;
      }
      return filterCase.kind == FilterKind::kMultiRange &&
          isOneOf(type, {VARCHAR(), TIMESTAMP()});
    case FilterKind::kBytesRange:
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
      return isOneOf(type, {VARCHAR()});
    case FilterKind::kTimestampRange:
      return isOneOf(type, {TIMESTAMP()});
    default:
      return false;
  }
}

RowVectorPtr GpuScanFilterCases::edgeValues(
    const TypePtr& type,
    memory::MemoryPool* pool) {
  velox::test::VectorMaker maker(pool);
  const auto column = [&]() -> VectorPtr {
    constexpr auto kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr auto kInfinity = std::numeric_limits<double>::infinity();
    const std::vector<std::optional<double>> doubles{
        kNaN,
        -kInfinity,
        std::numeric_limits<double>::lowest(),
        -1,
        -0.0,
        0,
        1,
        7,
        std::numeric_limits<double>::max(),
        kInfinity,
        std::nullopt,
    };
    switch (type->kind()) {
      case TypeKind::BOOLEAN:
        return maker.flatVectorNullable<bool>({true, false, std::nullopt});
      case TypeKind::TINYINT:
        return maker.flatVectorNullable<int8_t>(
            {INT8_MIN, -1, 0, 1, 7, INT8_MAX, std::nullopt});
      case TypeKind::SMALLINT:
        return maker.flatVectorNullable<int16_t>(
            {INT16_MIN, -100, -1, 0, 1, 7, 100, INT16_MAX, std::nullopt});
      case TypeKind::INTEGER:
        return maker.flatVectorNullable<int32_t>(
            {INT32_MIN, -100, -1, 0, 1, 7, 100, INT32_MAX, std::nullopt}, type);
      case TypeKind::BIGINT: {
        // The extremes of the short DECIMAL, or of BIGINT.
        const int64_t max = type->isShortDecimal()
            ? DecimalUtil::kPowersOfTen[type->asShortDecimal().precision()] - 1
            : INT64_MAX;
        return maker.flatVectorNullable<int64_t>(
            {-max, -100, -1, 0, 1, 7, 100, max, std::nullopt}, type);
      }
      case TypeKind::HUGEINT: {
        const auto max =
            DecimalUtil::kPowersOfTen[type->asLongDecimal().precision()] - 1;
        return maker.flatVectorNullable<int128_t>(
            {-max, -100, -1, 0, 1, 7, 100, max, std::nullopt}, type);
      }
      case TypeKind::REAL: {
        std::vector<std::optional<float>> reals;
        for (const auto& value : doubles) {
          reals.push_back(
              value.has_value() ? std::optional(static_cast<float>(*value))
                                : std::nullopt);
        }
        return maker.flatVectorNullable<float>(reals);
      }
      case TypeKind::DOUBLE:
        return maker.flatVectorNullable<double>(doubles);
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        return maker.flatVectorNullable<std::string>(
            {"", "a", "b", "c", "é", "日本", "zzz", std::nullopt}, type);
      case TypeKind::TIMESTAMP:
        return maker.flatVectorNullable<Timestamp>(
            {Timestamp(-1, 999'000'000),
             Timestamp(0, 0),
             Timestamp(7'258'118'400, 0),
             std::nullopt});
      case TypeKind::ARRAY:
        return maker.arrayVectorNullable<int64_t>(
            {std::vector<std::optional<int64_t>>{1, 2},
             std::nullopt,
             std::vector<std::optional<int64_t>>{}});
      default:
        VELOX_UNREACHABLE("Unexpected type: {}", type->toString());
    }
  }();
  return maker.rowVector({"c0"}, {column});
}

namespace {

template <TypeKind Kind>
bool testValue(
    const velox::common::Filter& filter,
    const DecodedVector& decoded,
    vector_size_t row) {
  using T = typename TypeTraits<Kind>::NativeType;
  return velox::common::applyFilter(filter, decoded.valueAt<T>(row));
}

} // namespace

GpuScanFilterCases::CaseFilter GpuScanFilterCases::makeFilter(
    const FilterCase& filterCase,
    const RowVectorPtr& data,
    float startPct,
    float selectPct) {
  const auto& column = *data->childAt(0);
  CaseFilter caseFilter{
      .filter =
          FilterCases::makeFilter(filterCase, column, startPct, selectPct)};
  const auto& filter = *caseFilter.filter;
  // A filter that takes no values passes all non-null values or none, and
  // need not test values of every type.
  const bool valueless =
      FilterCases::makeValuelessFilter(filterCase) != nullptr;
  DecodedVector decoded(column);
  for (vector_size_t row = 0; row < column.size(); ++row) {
    bool passes;
    if (decoded.isNullAt(row)) {
      passes = filter.testNull();
    } else if (valueless) {
      passes = filter.testNonNull();
    } else {
      passes = VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
          testValue, column.typeKind(), filter, decoded, row);
    }
    if (passes) {
      caseFilter.passingRows.push_back(row);
    }
  }
  return caseFilter;
}

} // namespace facebook::velox::cudf_velox::test
