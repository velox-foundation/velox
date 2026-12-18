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

#include "velox/experimental/cudf/tests/utils/FilterCases.h"

#include "velox/common/base/Exceptions.h"
#include "velox/type/DecimalUtil.h"
#include "velox/vector/DecodedVector.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace facebook::velox::cudf_velox::test {

using velox::common::FilterKind;

namespace {

std::string_view boundName(FilterBound bound) {
  switch (bound) {
    case FilterBound::kUnbounded:
      return "unbounded";
    case FilterBound::kInclusive:
      return "inclusive";
    case FilterBound::kExclusive:
      return "exclusive";
  }
  VELOX_UNREACHABLE();
}

// The bounds of a range kind. Bigint, hugeint and timestamp ranges are
// inclusive, so an end is bounded or not. Floating point and bytes ranges can
// also exclude their ends, and need at least one bound.
std::vector<std::pair<FilterBound, FilterBound>> rangeBounds(bool exclusive) {
  std::vector<FilterBound> ends{
      FilterBound::kUnbounded, FilterBound::kInclusive};
  if (exclusive) {
    ends.push_back(FilterBound::kExclusive);
  }
  std::vector<std::pair<FilterBound, FilterBound>> bounds;
  for (auto lower : ends) {
    for (auto upper : ends) {
      if (exclusive && lower == FilterBound::kUnbounded &&
          upper == FilterBound::kUnbounded) {
        continue;
      }
      bounds.emplace_back(lower, upper);
    }
  }
  return bounds;
}

// Returns the smallest and largest values of 'type' when the filters on it
// can hold values beyond them: a TINYINT, SMALLINT or INTEGER column, whose
// filters hold int64_t values, and a DECIMAL column, whose filters hold its
// unscaled values. Returns std::nullopt for a type whose filters hold only its
// values.
std::optional<std::pair<int128_t, int128_t>> narrowRange(const Type& type) {
  if (type.isDecimal()) {
    const auto [precision, scale] = getDecimalPrecisionScale(type);
    const auto max = DecimalUtil::kPowersOfTen[precision] - 1;
    return std::pair<int128_t, int128_t>{-max, max};
  }
  switch (type.kind()) {
    case TypeKind::TINYINT:
      return std::pair<int128_t, int128_t>{INT8_MIN, INT8_MAX};
    case TypeKind::SMALLINT:
      return std::pair<int128_t, int128_t>{INT16_MIN, INT16_MAX};
    case TypeKind::INTEGER:
      return std::pair<int128_t, int128_t>{INT32_MIN, INT32_MAX};
    default:
      return std::nullopt;
  }
}

// Appends the cases of 'kind' on 'type' with each value of nullAllowed.
void addCases(
    FilterKind kind,
    const TypePtr& type,
    std::vector<FilterCase>& cases) {
  const auto add = [&](const FilterCase& filterCase) {
    for (bool nullAllowed : {false, true}) {
      cases.push_back(filterCase);
      cases.back().nullAllowed = nullAllowed;
    }
  };
  const FilterCase base{.kind = kind, .type = type};
  switch (kind) {
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNotNull:
      cases.push_back(base);
      return;
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNull:
      cases.push_back(base);
      cases.back().nullAllowed = true;
      return;
    case FilterKind::kBoolValue:
      for (bool value : {false, true}) {
        auto filterCase = base;
        filterCase.boolValue = value;
        add(filterCase);
      }
      return;
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kHugeintRange:
    case FilterKind::kTimestampRange:
    case FilterKind::kDoubleRange:
    case FilterKind::kFloatRange:
    case FilterKind::kBytesRange:
    case FilterKind::kNegatedBytesRange: {
      const bool exclusive = kind == FilterKind::kDoubleRange ||
          kind == FilterKind::kFloatRange || kind == FilterKind::kBytesRange ||
          kind == FilterKind::kNegatedBytesRange;
      for (const auto& [lower, upper] : rangeBounds(exclusive)) {
        auto filterCase = base;
        filterCase.lower = lower;
        filterCase.upper = upper;
        add(filterCase);
      }
      // Floating point ranges do not single out equal ends.
      if (kind != FilterKind::kDoubleRange && kind != FilterKind::kFloatRange) {
        auto filterCase = base;
        filterCase.lower = FilterBound::kInclusive;
        filterCase.upper = FilterBound::kInclusive;
        filterCase.singleValue = true;
        add(filterCase);
      }
      const bool integer = kind == FilterKind::kBigintRange ||
          kind == FilterKind::kNegatedBigintRange ||
          kind == FilterKind::kHugeintRange;
      if (integer && narrowRange(*type).has_value()) {
        // Above the type from a lower bound, or below it from an upper bound.
        for (const auto& [lower, upper, singleValue] :
             {std::tuple{
                  FilterBound::kInclusive, FilterBound::kInclusive, false},
              std::tuple{
                  FilterBound::kInclusive, FilterBound::kUnbounded, false},
              std::tuple{
                  FilterBound::kInclusive, FilterBound::kInclusive, true},
              std::tuple{
                  FilterBound::kUnbounded, FilterBound::kInclusive, false}}) {
          auto filterCase = base;
          filterCase.lower = lower;
          filterCase.upper = upper;
          filterCase.singleValue = singleValue;
          filterCase.beyondType = true;
          add(filterCase);
        }
      }
      return;
    }
    case FilterKind::kMultiRange: {
      if (type->kind() == TypeKind::REAL || type->kind() == TypeKind::DOUBLE) {
        for (auto upper : {FilterBound::kInclusive, FilterBound::kUnbounded}) {
          auto filterCase = base;
          filterCase.upper = upper;
          add(filterCase);
        }
      } else if (type->kind() == TypeKind::TIMESTAMP) {
        // Ranges with bounded outer ends, ranges around a gap as
        // 'c0 NOT BETWEEN a AND b' makes, and ranges around one value as
        // 'c0 <> value' makes.
        for (auto [bound, allButOneValue] :
             {std::pair{FilterBound::kInclusive, false},
              std::pair{FilterBound::kUnbounded, false},
              std::pair{FilterBound::kUnbounded, true}}) {
          auto filterCase = base;
          filterCase.lower = bound;
          filterCase.upper = bound;
          filterCase.childKind = FilterKind::kTimestampRange;
          filterCase.allButOneValue = allButOneValue;
          add(filterCase);
        }
      } else {
        for (auto childKind :
             {FilterKind::kBytesRange, FilterKind::kBytesValues}) {
          auto filterCase = base;
          filterCase.childKind = childKind;
          add(filterCase);
        }
      }
      // A MultiRange of IsNull filters passes no value.
      auto filterCase = base;
      filterCase.childKind = FilterKind::kIsNull;
      add(filterCase);
      return;
    }
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kBigintMultiRange:
    case FilterKind::kHugeintValuesUsingHashTable:
      add(base);
      if (narrowRange(*type).has_value()) {
        auto filterCase = base;
        filterCase.beyondType = true;
        add(filterCase);
      }
      return;
    case FilterKind::kBigintValuesUsingBloomFilter:
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
      add(base);
      return;
  }
  VELOX_UNREACHABLE("Unknown filter kind: {}", kind);
}

template <typename T>
FilterBound lowerBound(const velox::common::FloatingPointRange<T>& range) {
  if (range.lowerUnbounded()) {
    return FilterBound::kUnbounded;
  }
  return range.lowerExclusive() ? FilterBound::kExclusive
                                : FilterBound::kInclusive;
}

template <typename T>
FilterBound upperBound(const velox::common::FloatingPointRange<T>& range) {
  if (range.upperUnbounded()) {
    return FilterBound::kUnbounded;
  }
  return range.upperExclusive() ? FilterBound::kExclusive
                                : FilterBound::kInclusive;
}

FilterBound inclusiveBound(bool unbounded) {
  return unbounded ? FilterBound::kUnbounded : FilterBound::kInclusive;
}

FilterBound bytesBound(bool unbounded, bool exclusive) {
  if (unbounded) {
    return FilterBound::kUnbounded;
  }
  return exclusive ? FilterBound::kExclusive : FilterBound::kInclusive;
}

// Sets the bounds of an inclusive range from its ends and the values that
// stand for unbounded ends.
template <typename T>
void setInclusiveBounds(
    FilterCase& filterCase,
    T lower,
    T upper,
    T min,
    T max) {
  filterCase.lower = inclusiveBound(lower == min);
  filterCase.upper = inclusiveBound(upper == max);
  filterCase.singleValue = lower != min && lower == upper;
  if (const auto range = narrowRange(*filterCase.type)) {
    if constexpr (std::is_integral_v<T> || std::is_same_v<T, int128_t>) {
      filterCase.beyondType =
          (lower != min && static_cast<int128_t>(lower) > range->second) ||
          (upper != max && static_cast<int128_t>(upper) < range->first);
    }
  }
}

// Returns whether every one of 'values' lies beyond the values of 'type'.
template <typename Values>
bool allBeyondType(const Values& values, const Type& type) {
  const auto range = narrowRange(type);
  return range.has_value() && !values.empty() &&
      std::ranges::all_of(values, [&](const auto& value) {
           return static_cast<int128_t>(value) < range->first ||
               static_cast<int128_t>(value) > range->second;
         });
}

} // namespace

bool FilterCase::operator==(const FilterCase& other) const {
  return kind == other.kind && *type == *other.type &&
      nullAllowed == other.nullAllowed && lower == other.lower &&
      upper == other.upper && singleValue == other.singleValue &&
      beyondType == other.beyondType && boolValue == other.boolValue &&
      childKind == other.childKind && allButOneValue == other.allButOneValue;
}

std::string FilterCase::toString() const {
  auto result = fmt::format("{} {}", kind, type->toString());
  if (nullAllowed) {
    result += " null allowed";
  }
  if (lower.has_value()) {
    result += fmt::format(" lower {}", boundName(*lower));
  }
  if (upper.has_value()) {
    result += fmt::format(" upper {}", boundName(*upper));
  }
  if (singleValue) {
    result += " single value";
  }
  if (beyondType) {
    result += " beyond type";
  }
  if (boolValue.has_value()) {
    result += fmt::format(" passes {}", *boolValue);
  }
  if (childKind.has_value()) {
    result += fmt::format(" child {}", *childKind);
  }
  if (allButOneValue) {
    result += " all but one value";
  }
  return result;
}

bool FilterCases::applies(FilterKind kind, const Type& type) {
  switch (kind) {
    case FilterKind::kIsNull:
    case FilterKind::kIsNotNull:
      return true;
    case FilterKind::kAlwaysFalse:
    case FilterKind::kAlwaysTrue:
      // Readers test only nulls of a complex column.
      return type.isPrimitiveType();
    case FilterKind::kBoolValue:
      return type.kind() == TypeKind::BOOLEAN;
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange:
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingBitmask:
    case FilterKind::kBigintValuesUsingBloomFilter:
    case FilterKind::kBigintMultiRange:
      return type.kind() == TypeKind::TINYINT ||
          type.kind() == TypeKind::SMALLINT ||
          type.kind() == TypeKind::INTEGER || type.kind() == TypeKind::BIGINT;
    case FilterKind::kDoubleRange:
      return type.kind() == TypeKind::DOUBLE;
    case FilterKind::kFloatRange:
      return type.kind() == TypeKind::REAL;
    case FilterKind::kBytesRange:
    case FilterKind::kNegatedBytesRange:
    case FilterKind::kBytesValues:
    case FilterKind::kNegatedBytesValues:
      return type.kind() == TypeKind::VARCHAR ||
          type.kind() == TypeKind::VARBINARY;
    case FilterKind::kMultiRange:
      return type.kind() == TypeKind::REAL || type.kind() == TypeKind::DOUBLE ||
          type.kind() == TypeKind::VARCHAR ||
          type.kind() == TypeKind::VARBINARY ||
          type.kind() == TypeKind::TIMESTAMP;
    case FilterKind::kHugeintRange:
    case FilterKind::kHugeintValuesUsingHashTable:
      return type.kind() == TypeKind::HUGEINT;
    case FilterKind::kTimestampRange:
      return type.kind() == TypeKind::TIMESTAMP;
  }
  VELOX_UNREACHABLE("Unknown filter kind: {}", kind);
}

std::vector<FilterCase> FilterCases::forType(const TypePtr& type) {
  std::vector<FilterCase> cases;
  for (int i = 0; i <= static_cast<int>(kLastKind); ++i) {
    const auto kind = static_cast<FilterKind>(i);
    if (applies(kind, *type)) {
      addCases(kind, type, cases);
    }
  }
  return cases;
}

namespace {

int128_t timestampNanos(const Timestamp& timestamp) {
  return int128_t{timestamp.getSeconds()} * Timestamp::kNanosInSecond +
      timestamp.getNanos();
}

// Sets the bounds of 'filterCase' from 'filters', the children of a MultiRange
// of TIMESTAMP, which are TimestampRange filters unless 'childKind' says
// otherwise.
void setTimestampMultiRangeCase(
    FilterCase& filterCase,
    const std::vector<std::unique_ptr<velox::common::Filter>>& filters) {
  using velox::common::TimestampRange;
  filterCase.childKind = FilterKind::kTimestampRange;
  std::vector<const TimestampRange*> ranges;
  for (const auto& child : filters) {
    if (child->kind() == FilterKind::kTimestampRange) {
      ranges.push_back(static_cast<const TimestampRange*>(child.get()));
    } else {
      filterCase.childKind = child->kind();
    }
  }
  if (ranges.empty()) {
    return;
  }
  std::ranges::sort(ranges, {}, &TimestampRange::lower);
  const auto min = std::numeric_limits<Timestamp>::min();
  const auto max = std::numeric_limits<Timestamp>::max();
  filterCase.lower = inclusiveBound(ranges.front()->lower() == min);
  filterCase.upper = inclusiveBound(ranges.back()->upper() == max);
  filterCase.allButOneValue = ranges.size() == 2 &&
      ranges.front()->lower() == min && ranges.back()->upper() == max &&
      timestampNanos(ranges.back()->lower()) -
              timestampNanos(ranges.front()->upper()) ==
          2;
}

} // namespace

FilterCase FilterCases::of(
    const velox::common::Filter& filter,
    const TypePtr& type) {
  using namespace velox::common;
  FilterCase filterCase{
      .kind = filter.kind(), .type = type, .nullAllowed = filter.testNull()};
  switch (filter.kind()) {
    case FilterKind::kBoolValue:
      filterCase.boolValue = filter.testBool(true);
      break;
    case FilterKind::kBigintRange: {
      const auto& range = static_cast<const BigintRange&>(filter);
      setInclusiveBounds<int64_t>(
          filterCase,
          range.lower(),
          range.upper(),
          std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max());
      break;
    }
    case FilterKind::kNegatedBigintRange: {
      const auto& range = static_cast<const NegatedBigintRange&>(filter);
      setInclusiveBounds<int64_t>(
          filterCase,
          range.lower(),
          range.upper(),
          std::numeric_limits<int64_t>::min(),
          std::numeric_limits<int64_t>::max());
      break;
    }
    case FilterKind::kHugeintRange: {
      const auto& range = static_cast<const HugeintRange&>(filter);
      setInclusiveBounds<int128_t>(
          filterCase,
          range.lower(),
          range.upper(),
          std::numeric_limits<int128_t>::min(),
          std::numeric_limits<int128_t>::max());
      break;
    }
    case FilterKind::kTimestampRange: {
      const auto& range = static_cast<const TimestampRange&>(filter);
      setInclusiveBounds<Timestamp>(
          filterCase,
          range.lower(),
          range.upper(),
          std::numeric_limits<Timestamp>::min(),
          std::numeric_limits<Timestamp>::max());
      break;
    }
    case FilterKind::kDoubleRange: {
      const auto& range = static_cast<const DoubleRange&>(filter);
      filterCase.lower = lowerBound(range);
      filterCase.upper = upperBound(range);
      break;
    }
    case FilterKind::kFloatRange: {
      const auto& range = static_cast<const FloatRange&>(filter);
      filterCase.lower = lowerBound(range);
      filterCase.upper = upperBound(range);
      break;
    }
    case FilterKind::kBytesRange: {
      const auto& range = static_cast<const BytesRange&>(filter);
      filterCase.lower =
          bytesBound(range.lowerUnbounded(), range.lowerExclusive());
      filterCase.upper =
          bytesBound(range.upperUnbounded(), range.upperExclusive());
      filterCase.singleValue = range.isSingleValue();
      break;
    }
    case FilterKind::kNegatedBytesRange: {
      const auto& range = static_cast<const NegatedBytesRange&>(filter);
      filterCase.lower =
          bytesBound(range.isLowerUnbounded(), range.isLowerExclusive());
      filterCase.upper =
          bytesBound(range.isUpperUnbounded(), range.isUpperExclusive());
      filterCase.singleValue = range.isSingleValue();
      break;
    }
    case FilterKind::kBigintValuesUsingHashTable:
      filterCase.beyondType = allBeyondType(
          static_cast<const BigintValuesUsingHashTable&>(filter).values(),
          *type);
      break;
    case FilterKind::kBigintValuesUsingBitmask:
      filterCase.beyondType = allBeyondType(
          static_cast<const BigintValuesUsingBitmask&>(filter).values(), *type);
      break;
    case FilterKind::kNegatedBigintValuesUsingHashTable:
      filterCase.beyondType = allBeyondType(
          static_cast<const NegatedBigintValuesUsingHashTable&>(filter)
              .values(),
          *type);
      break;
    case FilterKind::kNegatedBigintValuesUsingBitmask:
      filterCase.beyondType = allBeyondType(
          static_cast<const NegatedBigintValuesUsingBitmask&>(filter).values(),
          *type);
      break;
    case FilterKind::kHugeintValuesUsingHashTable:
      filterCase.beyondType = allBeyondType(
          static_cast<const HugeintValuesUsingHashTable&>(filter).values(),
          *type);
      break;
    case FilterKind::kBigintMultiRange: {
      // Beyond the type when each range lies above or below it.
      std::vector<int64_t> ends;
      for (const auto& range :
           static_cast<const BigintMultiRange&>(filter).ranges()) {
        ends.push_back(range->lower());
        ends.push_back(range->upper());
      }
      filterCase.beyondType = allBeyondType(ends, *type);
      break;
    }
    case FilterKind::kMultiRange: {
      const auto& filters = static_cast<const MultiRange&>(filter).filters();
      if (std::ranges::all_of(filters, [](const auto& child) {
            return child->kind() == FilterKind::kIsNull;
          })) {
        filterCase.childKind = FilterKind::kIsNull;
      } else if (
          type->kind() == TypeKind::REAL || type->kind() == TypeKind::DOUBLE) {
        const bool unbounded =
            std::ranges::any_of(filters, [](const auto& child) {
              const auto* range =
                  dynamic_cast<const AbstractRange*>(child.get());
              return range != nullptr && range->upperUnbounded();
            });
        filterCase.upper = inclusiveBound(unbounded);
      } else if (type->kind() == TypeKind::TIMESTAMP) {
        setTimestampMultiRangeCase(filterCase, filters);
      } else {
        filterCase.childKind = FilterKind::kBytesRange;
        for (const auto& child : filters) {
          if (child->kind() != FilterKind::kBytesRange) {
            filterCase.childKind = child->kind();
          }
        }
      }
      break;
    }
    default:
      break;
  }
  return filterCase;
}

namespace {

// Returns 'count' distinct ascending values: the values of 'sample' that
// 'isValue' accepts, from between its percentiles 'startPct' and
// 'startPct + selectPct' and spread over that range, then values made up by
// 'next' after the largest one, or by 'previous' before the smallest one
// where 'next' returns std::nullopt at the end of the type's values.
template <typename V, typename IsValue, typename Next, typename Previous>
std::vector<V> pickValues(
    std::vector<V> sample,
    float startPct,
    float selectPct,
    size_t count,
    IsValue isValue,
    const V& firstMadeUp,
    Next next,
    Previous previous) {
  std::erase_if(sample, [&](const V& value) { return !isValue(value); });
  std::sort(sample.begin(), sample.end());
  sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
  std::vector<V> values;
  if (!sample.empty()) {
    const auto last = sample.size() - 1;
    const auto indexAt = [&](float pct) {
      return std::min(last, static_cast<size_t>(pct / 100 * last));
    };
    const auto lowerIndex = indexAt(startPct);
    const auto upperIndex = std::max(lowerIndex, indexAt(startPct + selectPct));
    const auto numSelected = upperIndex - lowerIndex + 1;
    if (numSelected <= count) {
      values.assign(
          sample.begin() + lowerIndex, sample.begin() + upperIndex + 1);
    } else {
      for (size_t i = 0; i < count; ++i) {
        const auto index = count == 1
            ? lowerIndex
            : lowerIndex + i * (numSelected - 1) / (count - 1);
        values.push_back(sample[index]);
      }
    }
  }
  if (values.empty()) {
    values.push_back(firstMadeUp);
  }
  while (values.size() < count) {
    if (auto after = next(values.back())) {
      values.push_back(*after);
    } else {
      auto before = previous(values.front());
      VELOX_CHECK(before.has_value(), "The type has too few values");
      values.insert(values.begin(), *before);
    }
  }
  return values;
}

// Returns 'count' distinct ascending values of the integer type T. 'min' and
// 'max' stand for unbounded range ends, so no value equals them.
template <typename T>
std::vector<T> pickIntegers(
    const std::vector<T>& sample,
    float startPct,
    float selectPct,
    size_t count,
    T min,
    T max) {
  return pickValues<T>(
      sample,
      startPct,
      selectPct,
      count,
      [&](T value) { return min < value && value < max; },
      T{0},
      [&](T value) -> std::optional<T> {
        return value + 1 < max ? std::optional<T>(value + 1) : std::nullopt;
      },
      [&](T value) -> std::optional<T> {
        return min < value - 1 ? std::optional<T>(value - 1) : std::nullopt;
      });
}

// The ends of the values of the integer type T in a filter, which widens
// them to 'Wide': INT64_MIN and INT64_MAX stand for unbounded bigint range
// ends, so a BIGINT column's values lie strictly between them.
template <typename T, typename Wide>
std::pair<Wide, Wide> integerEnds() {
  if constexpr (std::is_same_v<T, Wide>) {
    return {std::numeric_limits<T>::min(), std::numeric_limits<T>::max()};
  } else {
    return {
        static_cast<Wide>(std::numeric_limits<T>::min()) - 1,
        static_cast<Wide>(std::numeric_limits<T>::max()) + 1};
  }
}

template <typename T>
std::unique_ptr<velox::common::Filter> makeBigintFilter(
    const FilterCase& filterCase,
    const std::vector<T>& sample,
    float startPct,
    float selectPct) {
  using namespace velox::common;
  constexpr auto kMin = std::numeric_limits<int64_t>::min();
  constexpr auto kMax = std::numeric_limits<int64_t>::max();
  // Values of the column's native type, which the filter widens to int64_t.
  const auto [min, max] = integerEnds<T, int64_t>();
  const auto typeRange = narrowRange(*filterCase.type);
  const auto pick = [&](size_t count) {
    if (filterCase.beyondType) {
      // Values above the column type's values.
      std::vector<int64_t> values;
      for (size_t i = 1; i <= count; ++i) {
        values.push_back(static_cast<int64_t>(typeRange.value().second) + i);
      }
      return values;
    }
    return pickIntegers<int64_t>(
        std::vector<int64_t>(sample.begin(), sample.end()),
        startPct,
        selectPct,
        count,
        min,
        max);
  };
  const bool nullAllowed = filterCase.nullAllowed;
  switch (filterCase.kind) {
    case FilterKind::kBigintRange:
    case FilterKind::kNegatedBigintRange: {
      const auto values = pick(2);
      const int64_t lower =
          filterCase.lower == FilterBound::kUnbounded ? kMin : values[0];
      int64_t upper = filterCase.upper == FilterBound::kUnbounded
          ? kMax
          : (filterCase.singleValue ? values[0] : values[1]);
      if (filterCase.beyondType &&
          filterCase.lower == FilterBound::kUnbounded) {
        // Below the column type's values.
        upper = static_cast<int64_t>(typeRange.value().first) - 1;
      }
      if (filterCase.kind == FilterKind::kBigintRange) {
        return std::make_unique<BigintRange>(lower, upper, nullAllowed);
      }
      return std::make_unique<NegatedBigintRange>(lower, upper, nullAllowed);
    }
    case FilterKind::kBigintValuesUsingHashTable:
    case FilterKind::kNegatedBigintValuesUsingHashTable: {
      const auto values = pick(3);
      if (filterCase.kind == FilterKind::kBigintValuesUsingHashTable) {
        return std::make_unique<BigintValuesUsingHashTable>(
            values.front(), values.back(), values, nullAllowed);
      }
      return std::make_unique<NegatedBigintValuesUsingHashTable>(
          values.front(), values.back(), values, nullAllowed);
    }
    case FilterKind::kBigintValuesUsingBitmask:
    case FilterKind::kNegatedBigintValuesUsingBitmask: {
      // A bitmask spans the values, so they are a sampled value and its
      // neighbors.
      const auto values = filterCase.beyondType
          ? pick(3)
          : pickIntegers<int64_t>(pick(1), 0, 0, 3, min, max);
      if (filterCase.kind == FilterKind::kBigintValuesUsingBitmask) {
        return std::make_unique<BigintValuesUsingBitmask>(
            values.front(), values.back(), values, nullAllowed);
      }
      return std::make_unique<NegatedBigintValuesUsingBitmask>(
          values.front(), values.back(), values, nullAllowed);
    }
    case FilterKind::kBigintValuesUsingBloomFilter: {
      const auto values = pick(3);
      auto filter = std::make_unique<BigintValuesUsingBloomFilter>(
          values.size(), nullAllowed);
      for (auto value : values) {
        filter->insert(value);
      }
      return filter;
    }
    case FilterKind::kBigintMultiRange: {
      const auto values = pick(4);
      std::vector<std::unique_ptr<BigintRange>> ranges;
      ranges.push_back(
          std::make_unique<BigintRange>(values[0], values[1], false));
      ranges.push_back(
          std::make_unique<BigintRange>(values[2], values[3], false));
      return std::make_unique<BigintMultiRange>(std::move(ranges), nullAllowed);
    }
    default:
      VELOX_FAIL(
          "Filter case does not apply to integers: {}", filterCase.toString());
  }
}

std::unique_ptr<velox::common::Filter> makeHugeintFilter(
    const FilterCase& filterCase,
    const std::vector<int128_t>& sample,
    float startPct,
    float selectPct) {
  using namespace velox::common;
  constexpr auto kMin = std::numeric_limits<int128_t>::min();
  constexpr auto kMax = std::numeric_limits<int128_t>::max();
  const auto typeRange = narrowRange(*filterCase.type);
  const auto pick = [&](size_t count) {
    if (filterCase.beyondType) {
      // Values above the column type's values.
      std::vector<int128_t> values;
      for (size_t i = 1; i <= count; ++i) {
        values.push_back(typeRange.value().second + i);
      }
      return values;
    }
    return pickIntegers<int128_t>(
        sample, startPct, selectPct, count, kMin, kMax);
  };
  switch (filterCase.kind) {
    case FilterKind::kHugeintRange: {
      const auto values = pick(2);
      const auto lower =
          filterCase.lower == FilterBound::kUnbounded ? kMin : values[0];
      auto upper = filterCase.upper == FilterBound::kUnbounded
          ? kMax
          : (filterCase.singleValue ? values[0] : values[1]);
      if (filterCase.beyondType &&
          filterCase.lower == FilterBound::kUnbounded) {
        // Below the column type's values.
        upper = typeRange.value().first - 1;
      }
      return std::make_unique<HugeintRange>(
          lower, upper, filterCase.nullAllowed);
    }
    case FilterKind::kHugeintValuesUsingHashTable: {
      const auto values = pick(3);
      return std::make_unique<HugeintValuesUsingHashTable>(
          values.front(), values.back(), values, filterCase.nullAllowed);
    }
    default:
      VELOX_FAIL(
          "Filter case does not apply to hugeints: {}", filterCase.toString());
  }
}

// Makes a MultiRange of IsNull filters, which passes no value.
std::unique_ptr<velox::common::Filter> makeIsNullMultiRange(bool nullAllowed) {
  std::vector<std::unique_ptr<velox::common::Filter>> filters;
  filters.push_back(std::make_unique<velox::common::IsNull>());
  filters.push_back(std::make_unique<velox::common::IsNull>());
  return std::make_unique<velox::common::MultiRange>(
      std::move(filters), nullAllowed);
}

template <typename T>
std::unique_ptr<velox::common::Filter> makeFloatingPointRange(
    T lower,
    FilterBound lowerBound,
    T upper,
    FilterBound upperBound,
    bool nullAllowed) {
  return std::make_unique<velox::common::FloatingPointRange<T>>(
      lower,
      lowerBound == FilterBound::kUnbounded,
      lowerBound == FilterBound::kExclusive,
      upper,
      upperBound == FilterBound::kUnbounded,
      upperBound == FilterBound::kExclusive,
      nullAllowed);
}

template <typename T>
std::unique_ptr<velox::common::Filter> makeFloatingPointFilter(
    const FilterCase& filterCase,
    const std::vector<T>& sample,
    float startPct,
    float selectPct) {
  using namespace velox::common;
  // NaN is not a range bound.
  const auto pick = [&](size_t count) {
    return pickValues<T>(
        sample,
        startPct,
        selectPct,
        count,
        [](T value) { return !std::isnan(value); },
        T{0},
        [](T value) -> std::optional<T> {
          constexpr auto kInfinity = std::numeric_limits<T>::infinity();
          return value < kInfinity
              ? std::optional<T>(std::nextafter(value, kInfinity))
              : std::nullopt;
        },
        [](T value) -> std::optional<T> {
          constexpr auto kInfinity = std::numeric_limits<T>::infinity();
          return -kInfinity < value
              ? std::optional<T>(std::nextafter(value, -kInfinity))
              : std::nullopt;
        });
  };
  switch (filterCase.kind) {
    case FilterKind::kDoubleRange:
    case FilterKind::kFloatRange: {
      const auto values = pick(2);
      return makeFloatingPointRange<T>(
          values[0],
          *filterCase.lower,
          values[1],
          *filterCase.upper,
          filterCase.nullAllowed);
    }
    case FilterKind::kMultiRange: {
      if (filterCase.childKind == FilterKind::kIsNull) {
        return makeIsNullMultiRange(filterCase.nullAllowed);
      }
      const auto values = pick(4);
      std::vector<std::unique_ptr<Filter>> ranges;
      ranges.push_back(
          makeFloatingPointRange<T>(
              values[0],
              FilterBound::kInclusive,
              values[1],
              FilterBound::kInclusive,
              false));
      ranges.push_back(
          makeFloatingPointRange<T>(
              values[2],
              FilterBound::kInclusive,
              values[3],
              *filterCase.upper,
              false));
      return std::make_unique<MultiRange>(
          std::move(ranges), filterCase.nullAllowed);
    }
    default:
      VELOX_FAIL(
          "Filter case does not apply to floating point numbers: {}",
          filterCase.toString());
  }
}

std::unique_ptr<velox::common::Filter> makeBytesRange(
    const std::string& lower,
    FilterBound lowerBound,
    const std::string& upper,
    FilterBound upperBound,
    bool nullAllowed) {
  return std::make_unique<velox::common::BytesRange>(
      lower,
      lowerBound == FilterBound::kUnbounded,
      lowerBound == FilterBound::kExclusive,
      upper,
      upperBound == FilterBound::kUnbounded,
      upperBound == FilterBound::kExclusive,
      nullAllowed);
}

std::unique_ptr<velox::common::Filter> makeBytesFilter(
    const FilterCase& filterCase,
    const std::vector<StringView>& sample,
    float startPct,
    float selectPct) {
  using namespace velox::common;
  const std::vector<std::string> strings(sample.begin(), sample.end());
  const auto pick = [&](size_t count) {
    return pickValues<std::string>(
        strings,
        startPct,
        selectPct,
        count,
        [](const std::string&) { return true; },
        std::string("a"),
        [](const std::string& value) -> std::optional<std::string> {
          return value + "a";
        },
        [](const std::string&) -> std::optional<std::string> {
          return std::nullopt;
        });
  };
  const bool nullAllowed = filterCase.nullAllowed;
  switch (filterCase.kind) {
    case FilterKind::kBytesRange:
    case FilterKind::kNegatedBytesRange: {
      const auto values = pick(2);
      const auto& upper = filterCase.singleValue ? values[0] : values[1];
      if (filterCase.kind == FilterKind::kBytesRange) {
        return makeBytesRange(
            values[0],
            *filterCase.lower,
            upper,
            *filterCase.upper,
            nullAllowed);
      }
      return std::make_unique<NegatedBytesRange>(
          values[0],
          filterCase.lower == FilterBound::kUnbounded,
          filterCase.lower == FilterBound::kExclusive,
          upper,
          filterCase.upper == FilterBound::kUnbounded,
          filterCase.upper == FilterBound::kExclusive,
          nullAllowed);
    }
    case FilterKind::kBytesValues:
      return std::make_unique<BytesValues>(pick(3), nullAllowed);
    case FilterKind::kNegatedBytesValues:
      return std::make_unique<NegatedBytesValues>(pick(3), nullAllowed);
    case FilterKind::kMultiRange: {
      if (filterCase.childKind == FilterKind::kIsNull) {
        return makeIsNullMultiRange(filterCase.nullAllowed);
      }
      const auto values = pick(4);
      std::vector<std::unique_ptr<Filter>> filters;
      filters.push_back(makeBytesRange(
          values[0],
          FilterBound::kInclusive,
          values[1],
          FilterBound::kInclusive,
          false));
      if (filterCase.childKind == FilterKind::kBytesValues) {
        filters.push_back(
            std::make_unique<BytesValues>(
                std::vector<std::string>{values[2], values[3]}, false));
      } else {
        filters.push_back(makeBytesRange(
            values[2],
            FilterBound::kInclusive,
            values[3],
            FilterBound::kInclusive,
            false));
      }
      return std::make_unique<MultiRange>(std::move(filters), nullAllowed);
    }
    default:
      VELOX_FAIL(
          "Filter case does not apply to strings: {}", filterCase.toString());
  }
}

std::unique_ptr<velox::common::Filter> makeTimestampFilter(
    const FilterCase& filterCase,
    const std::vector<Timestamp>& sample,
    float startPct,
    float selectPct) {
  using namespace velox::common;
  const auto min = std::numeric_limits<Timestamp>::min();
  const auto max = std::numeric_limits<Timestamp>::max();
  const auto pick = [&](size_t count) {
    return pickValues<Timestamp>(
        sample,
        startPct,
        selectPct,
        count,
        [&](const Timestamp& value) { return min < value && value < max; },
        Timestamp(0, 0),
        [&](const Timestamp& value) -> std::optional<Timestamp> {
          const Timestamp after(value.getSeconds() + 1, value.getNanos());
          return after < max ? std::optional(after) : std::nullopt;
        },
        [&](const Timestamp& value) -> std::optional<Timestamp> {
          const Timestamp before(value.getSeconds() - 1, value.getNanos());
          return min < before ? std::optional(before) : std::nullopt;
        });
  };
  switch (filterCase.kind) {
    case FilterKind::kTimestampRange: {
      const auto values = pick(2);
      const auto lower =
          filterCase.lower == FilterBound::kUnbounded ? min : values[0];
      const auto upper = filterCase.upper == FilterBound::kUnbounded
          ? max
          : (filterCase.singleValue ? values[0] : values[1]);
      return std::make_unique<TimestampRange>(
          lower, upper, filterCase.nullAllowed);
    }
    case FilterKind::kMultiRange: {
      if (filterCase.childKind == FilterKind::kIsNull) {
        return makeIsNullMultiRange(filterCase.nullAllowed);
      }
      std::vector<std::unique_ptr<Filter>> ranges;
      if (filterCase.allButOneValue) {
        const auto value = pick(1)[0];
        ranges.push_back(Filter::lessThan(value));
        ranges.push_back(Filter::greaterThan(value));
      } else if (filterCase.lower == FilterBound::kUnbounded) {
        // The gap holds at least 3 values, so that the ranges do not pass
        // every value but one.
        const auto values = pick(3);
        ranges.push_back(Filter::lessThan(values[0]));
        ranges.push_back(Filter::greaterThan(values[2]));
      } else {
        const auto values = pick(4);
        ranges.push_back(Filter::between(values[0], values[1]));
        ranges.push_back(Filter::between(values[2], values[3]));
      }
      return std::make_unique<MultiRange>(
          std::move(ranges), filterCase.nullAllowed);
    }
    default:
      VELOX_FAIL(
          "Filter case does not apply to timestamps: {}",
          filterCase.toString());
  }
}

} // namespace

std::unique_ptr<velox::common::Filter> FilterCases::makeValuelessFilter(
    const FilterCase& filterCase) {
  using namespace velox::common;
  switch (filterCase.kind) {
    case FilterKind::kAlwaysFalse:
      return std::make_unique<AlwaysFalse>();
    case FilterKind::kAlwaysTrue:
      return std::make_unique<AlwaysTrue>();
    case FilterKind::kIsNull:
      return std::make_unique<IsNull>();
    case FilterKind::kIsNotNull:
      return std::make_unique<IsNotNull>();
    default:
      return nullptr;
  }
}

template <typename T>
std::unique_ptr<velox::common::Filter> FilterCases::makeFilter(
    const FilterCase& filterCase,
    const std::vector<T>& sample,
    float startPct,
    float selectPct) {
  if (auto filter = makeValuelessFilter(filterCase)) {
    return filter;
  }
  if constexpr (std::is_same_v<T, bool>) {
    VELOX_CHECK_EQ(filterCase.kind, velox::common::FilterKind::kBoolValue);
    return std::make_unique<velox::common::BoolValue>(
        filterCase.boolValue.value(), filterCase.nullAllowed);
  } else if constexpr (std::is_same_v<T, int128_t>) {
    return makeHugeintFilter(filterCase, sample, startPct, selectPct);
  } else if constexpr (
      std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
      std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>) {
    return makeBigintFilter<T>(filterCase, sample, startPct, selectPct);
  } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return makeFloatingPointFilter<T>(filterCase, sample, startPct, selectPct);
  } else if constexpr (std::is_same_v<T, StringView>) {
    return makeBytesFilter(filterCase, sample, startPct, selectPct);
  } else if constexpr (std::is_same_v<T, Timestamp>) {
    return makeTimestampFilter(filterCase, sample, startPct, selectPct);
  } else {
    VELOX_FAIL(
        "Filter case needs values of an unsupported type: {}",
        filterCase.toString());
  }
}

template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<bool>(
    const FilterCase&,
    const std::vector<bool>&,
    float,
    float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<int8_t>(
    const FilterCase&,
    const std::vector<int8_t>&,
    float,
    float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<
    int16_t>(const FilterCase&, const std::vector<int16_t>&, float, float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<
    int32_t>(const FilterCase&, const std::vector<int32_t>&, float, float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<
    int64_t>(const FilterCase&, const std::vector<int64_t>&, float, float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<
    int128_t>(const FilterCase&, const std::vector<int128_t>&, float, float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<float>(
    const FilterCase&,
    const std::vector<float>&,
    float,
    float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<double>(
    const FilterCase&,
    const std::vector<double>&,
    float,
    float);
template std::unique_ptr<velox::common::Filter>
FilterCases::makeFilter<StringView>(
    const FilterCase&,
    const std::vector<StringView>&,
    float,
    float);
template std::unique_ptr<velox::common::Filter> FilterCases::makeFilter<
    Timestamp>(const FilterCase&, const std::vector<Timestamp>&, float, float);

namespace {

// Orders NaN above every other value, as Velox does. Sorting needs a strict
// weak order, which '<' is not with NaN.
template <typename T>
bool lessThan(const T& left, const T& right) {
  if constexpr (std::is_floating_point_v<T>) {
    if (std::isnan(left)) {
      return false;
    }
    if (std::isnan(right)) {
      return true;
    }
  }
  return left < right;
}

template <TypeKind Kind>
std::unique_ptr<velox::common::Filter> makeColumnFilter(
    const FilterCase& filterCase,
    const BaseVector& column,
    float startPct,
    float selectPct) {
  using T = typename TypeTraits<Kind>::NativeType;
  DecodedVector decoded(column);
  std::vector<T> sample;
  for (vector_size_t row = 0; row < column.size(); ++row) {
    if (!decoded.isNullAt(row)) {
      sample.push_back(decoded.valueAt<T>(row));
    }
  }
  std::sort(sample.begin(), sample.end(), lessThan<T>);
  const auto equal = [](const T& left, const T& right) {
    return !lessThan(left, right) && !lessThan(right, left);
  };
  sample.erase(std::unique(sample.begin(), sample.end(), equal), sample.end());
  return FilterCases::makeFilter<T>(filterCase, sample, startPct, selectPct);
}

} // namespace

std::unique_ptr<velox::common::Filter> FilterCases::makeFilter(
    const FilterCase& filterCase,
    const BaseVector& column,
    float startPct,
    float selectPct) {
  if (auto filter = makeValuelessFilter(filterCase)) {
    return filter;
  }
  return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH(
      makeColumnFilter,
      column.typeKind(),
      filterCase,
      column,
      startPct,
      selectPct);
}

} // namespace facebook::velox::cudf_velox::test
