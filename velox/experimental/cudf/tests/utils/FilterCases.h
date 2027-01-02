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

#include "velox/type/Filter.h"
#include "velox/type/Type.h"
#include "velox/vector/BaseVector.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace facebook::velox::cudf_velox::test {

/// How one end of a range filter is bounded.
enum class FilterBound {
  kUnbounded,
  kInclusive,
  kExclusive,
};

/// A filter kind on a column type, with the parameters that code reading
/// filters treats differently, such as how a range is bounded. Two filters of
/// one case differ only in their values. A parameter that does not apply to
/// the kind is left unset.
struct FilterCase {
  velox::common::FilterKind kind;
  TypePtr type;
  bool nullAllowed{false};
  /// How the ends of a range kind are bounded. For a MultiRange of REAL or
  /// DOUBLE, 'upper' is the upper bound of its highest range. For a MultiRange
  /// of TIMESTAMP, they are the outer bounds of its lowest and highest ranges.
  std::optional<FilterBound> lower{};
  std::optional<FilterBound> upper{};
  /// Whether a range kind has equal inclusive ends.
  bool singleValue{false};
  /// Whether every bound or value of an integer kind lies beyond the values of
  /// the column's type, which a type narrower than the filter's values, such
  /// as TINYINT or DECIMAL(10, 2), allows.
  bool beyondType{false};
  /// The value a BoolValue passes.
  std::optional<bool> boolValue{};
  /// The kind of the second filter of a MultiRange of VARCHAR or VARBINARY,
  /// kTimestampRange for a MultiRange of TIMESTAMP ranges, or kIsNull for a
  /// MultiRange of IsNull filters.
  std::optional<velox::common::FilterKind> childKind{};
  /// Whether a MultiRange of TIMESTAMP passes every value but one, as
  /// 'c0 <> value' makes it.
  bool allButOneValue{false};

  bool operator==(const FilterCase& other) const;

  std::string toString() const;
};

/// Lists every case of a filter on a column, and finds the case of a filter.
/// makeFilter() makes a filter of any listed case, so a test that asks for
/// every case reaches every way a filter on the column can differ.
class FilterCases {
 public:
  /// The last FilterKind. Kinds are consecutive from kAlwaysFalse.
  static constexpr auto kLastKind =
      velox::common::FilterKind::kBigintValuesUsingBloomFilter;

  /// Returns every case of a filter on a column of 'type': each FilterKind
  /// that applies to the type, with each combination of its parameters.
  static std::vector<FilterCase> forType(const TypePtr& type);

  /// Returns whether a filter of 'kind' applies to a column of 'type'.
  static bool applies(velox::common::FilterKind kind, const Type& type);

  /// Returns the case of 'filter' on a column of 'type'.
  static FilterCase of(
      const velox::common::Filter& filter,
      const TypePtr& type);

  /// Makes a filter of 'filterCase' with values from 'sample', the sorted
  /// values of a column of the case's type, which has native type T. Takes
  /// them from between the percentiles 'startPct' and 'startPct + selectPct'
  /// of the sample, and makes up the values the sample lacks, so that a
  /// column of any values, or of nulls only, can have a filter of each case.
  template <typename T>
  static std::unique_ptr<velox::common::Filter> makeFilter(
      const FilterCase& filterCase,
      const std::vector<T>& sample,
      float startPct,
      float selectPct);

  /// Makes a filter of 'filterCase' with values from 'column', a column of
  /// the case's type, with the column's distinct non-null values as the
  /// sample.
  static std::unique_ptr<velox::common::Filter> makeFilter(
      const FilterCase& filterCase,
      const BaseVector& column,
      float startPct,
      float selectPct);

  /// Makes a filter of 'filterCase', whose kind takes no values: AlwaysFalse,
  /// AlwaysTrue, IsNull or IsNotNull. Returns nullptr for other kinds.
  static std::unique_ptr<velox::common::Filter> makeValuelessFilter(
      const FilterCase& filterCase);
};

} // namespace facebook::velox::cudf_velox::test
