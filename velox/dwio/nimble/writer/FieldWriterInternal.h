/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <cstdint>
#include <span>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/OrderedRanges.h"
#include "velox/dwio/nimble/common/SchemaTypes.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/stats/ColumnStatistics.h"
#include "velox/type/Type.h"

// Helpers shared by the field writers of FieldWriter.cpp,
// KeyPackFieldWriter.cpp.
namespace facebook::nimble::detail {

// Maps a Velox type kind to the Nimble scalar kind its values are written as.
template <velox::TypeKind KIND>
struct NimbleTypeTraits {};

template <>
struct NimbleTypeTraits<velox::TypeKind::BOOLEAN> {
  static constexpr ScalarKind scalarKind = ScalarKind::Bool;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::TINYINT> {
  static constexpr ScalarKind scalarKind = ScalarKind::Int8;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::SMALLINT> {
  static constexpr ScalarKind scalarKind = ScalarKind::Int16;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::INTEGER> {
  static constexpr ScalarKind scalarKind = ScalarKind::Int32;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::BIGINT> {
  static constexpr ScalarKind scalarKind = ScalarKind::Int64;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::REAL> {
  static constexpr ScalarKind scalarKind = ScalarKind::Float;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::DOUBLE> {
  static constexpr ScalarKind scalarKind = ScalarKind::Double;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::VARCHAR> {
  static constexpr ScalarKind scalarKind = ScalarKind::String;
};

template <>
struct NimbleTypeTraits<velox::TypeKind::VARBINARY> {
  static constexpr ScalarKind scalarKind = ScalarKind::Binary;
};

// Calls 'consumer' with 'indexOp' of each non-null row of 'vector' in
// 'ranges', and returns the number of non-null rows. Appends whether each row
// is non-null to 'nonNulls' when 'addNulls' is true and 'vector' has nulls.
template <bool addNulls, typename Vector, typename Consumer, typename IndexOp>
uint64_t iterateNonNulls(
    const OrderedRanges& ranges,
    nimble::Vector<bool>& nonNulls,
    const Vector& vector,
    const Consumer& consumer,
    const IndexOp& indexOp) {
  uint64_t nonNullCount{0};
  if (vector.hasNulls()) {
    ranges.applyEach([&](auto offset) {
      const auto notNull = !vector.isNullAt(offset);
      if constexpr (addNulls) {
        nonNulls.push_back(notNull);
      }
      if (notNull) {
        ++nonNullCount;
        consumer(indexOp(offset));
      }
    });
  } else {
    ranges.applyEach([&](auto offset) { consumer(indexOp(offset)); });
    nonNullCount = ranges.size();
  }
  return nonNullCount;
}

// Calls 'op' with the base vector index of each non-null row of 'vector' in
// 'ranges', as iterateNonNulls does.
template <bool addNulls, typename Vector, typename Op>
uint64_t iterateNonNullIndices(
    const OrderedRanges& ranges,
    nimble::Vector<bool>& nonNulls,
    const Vector& vector,
    const Op& op) {
  return iterateNonNulls<addNulls>(
      ranges, nonNulls, vector, op, [&](auto offset) {
        return vector.index(offset);
      });
}

// Calls 'op' with the value of each non-null row of 'vector' in 'ranges', and
// appends whether each row is non-null to 'nonNulls', as iterateNonNulls does.
template <typename Vector, typename Op>
uint64_t iterateNonNullValues(
    const OrderedRanges& ranges,
    nimble::Vector<bool>& nonNulls,
    const Vector& vector,
    const Op& op) {
  return iterateNonNulls<true>(ranges, nonNulls, vector, op, [&](auto offset) {
    return vector.valueAt(offset);
  });
}

// Adds the non-null 'values' of a column of Velox type kind 'K' to the
// statistics of 'statsBuilder'. Strings use collectStringTypeStats instead.
template <velox::TypeKind K>
void collectScalarTypeStats(
    StatisticsCollector* statsBuilder,
    std::span<typename velox::TypeTraits<K>::NativeType> values) {
  auto intStatsBuilder = statsBuilder->as<IntegralStatisticsCollector>();
  NIMBLE_CHECK_NOT_NULL(intStatsBuilder);
  intStatsBuilder->addValues(values);
}

template <>
inline void collectScalarTypeStats<velox::TypeKind::BOOLEAN>(
    StatisticsCollector* statsBuilder,
    std::span<bool> values) {
  statsBuilder->addValues(values);
}

template <>
inline void collectScalarTypeStats<velox::TypeKind::REAL>(
    StatisticsCollector* statsBuilder,
    std::span<float> values) {
  auto floatStatsBuilder = statsBuilder->as<FloatingPointStatisticsCollector>();
  NIMBLE_CHECK_NOT_NULL(floatStatsBuilder);
  floatStatsBuilder->addValues(values);
}

template <>
inline void collectScalarTypeStats<velox::TypeKind::DOUBLE>(
    StatisticsCollector* statsBuilder,
    std::span<double> values) {
  auto floatStatsBuilder = statsBuilder->as<FloatingPointStatisticsCollector>();
  NIMBLE_CHECK_NOT_NULL(floatStatsBuilder);
  floatStatsBuilder->addValues(values);
}

template <>
inline void collectScalarTypeStats<velox::TypeKind::VARCHAR>(
    StatisticsCollector* statsBuilder,
    std::span<velox::StringView> values) {
  NIMBLE_UNREACHABLE(
      "Wrong call site for string stats collection. Use collectStringTypeStats instead");
}

template <>
inline void collectScalarTypeStats<velox::TypeKind::VARBINARY>(
    StatisticsCollector* statsBuilder,
    std::span<velox::StringView> values) {
  NIMBLE_UNREACHABLE(
      "Wrong call site for string stats collection. Use collectStringTypeStats instead");
}

} // namespace facebook::nimble::detail
