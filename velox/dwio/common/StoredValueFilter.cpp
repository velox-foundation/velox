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

#include "velox/dwio/common/StoredValueFilter.h"

#include "velox/type/DecimalUtil.h"

namespace facebook::velox::dwio::common {
namespace {

using velox::common::Filter;
using velox::common::FilterKind;
namespace filters = velox::common;

// Maps filter constants on read values to stored values, where a read
// value is a stored value times 'multiplier_'.
class StoredValueMapper {
 public:
  StoredValueMapper(int128_t multiplier, bool storedIsHugeint)
      : multiplier_(multiplier),
        storedIsHugeint_(storedIsHugeint),
        storedMin_(
            storedIsHugeint ? std::numeric_limits<int128_t>::min()
                            : std::numeric_limits<int64_t>::min()),
        storedMax_(
            storedIsHugeint ? std::numeric_limits<int128_t>::max()
                            : std::numeric_limits<int64_t>::max()) {}

  // Returns the stored value that reads as 'value', or std::nullopt if there
  // is none.
  std::optional<int128_t> value(int128_t value) const {
    if (value % multiplier_ != 0) {
      return std::nullopt;
    }
    const int128_t stored = value / multiplier_;
    if (stored < storedMin_ || stored > storedMax_) {
      return std::nullopt;
    }
    return stored;
  }

  // Returns the stored values that read as a value in the inclusive range
  // ['lower', 'upper'], or std::nullopt if there are none.
  std::optional<std::pair<int128_t, int128_t>> range(
      int128_t lower,
      int128_t upper) const {
    // Division truncates toward zero: round 'lower' up and 'upper' down.
    int128_t storedLower = lower / multiplier_;
    if (lower % multiplier_ > 0) {
      ++storedLower;
    }
    int128_t storedUpper = upper / multiplier_;
    if (upper % multiplier_ < 0) {
      --storedUpper;
    }
    storedLower = std::max(storedLower, storedMin_);
    storedUpper = std::min(storedUpper, storedMax_);
    if (storedLower > storedUpper) {
      return std::nullopt;
    }
    return std::make_pair(storedLower, storedUpper);
  }

  bool storedIsHugeint() const {
    return storedIsHugeint_;
  }

  std::unique_ptr<Filter>
  makeRange(int128_t lower, int128_t upper, bool nullAllowed) const {
    if (storedIsHugeint_) {
      return std::make_unique<filters::HugeintRange>(lower, upper, nullAllowed);
    }
    return std::make_unique<filters::BigintRange>(
        static_cast<int64_t>(lower), static_cast<int64_t>(upper), nullAllowed);
  }

  // Passes no value. A range keeps the kind of a value filter: the decoder
  // handles IsNull, IsNotNull, AlwaysTrue and AlwaysFalse filters
  // differently, and sets up the read for the filter of the scan spec.
  std::unique_ptr<Filter> makeNone(bool nullAllowed) const {
    return makeRange(1, 0, nullAllowed);
  }

  std::unique_ptr<Filter> makeAll(bool nullAllowed) const {
    return makeRange(storedMin_, storedMax_, nullAllowed);
  }

  std::unique_ptr<Filter> makeValues(
      const std::vector<int128_t>& values,
      bool nullAllowed) const {
    if (values.empty()) {
      return makeNone(nullAllowed);
    }
    if (storedIsHugeint_) {
      return filters::createHugeintValues(values, nullAllowed);
    }
    return filters::createBigintValues(toInt64(values), nullAllowed);
  }

  std::unique_ptr<Filter> makeNegatedValues(
      const std::vector<int128_t>& values,
      bool nullAllowed) const {
    // A negated filter on int64 constants reads a short decimal, which is
    // stored as int64.
    VELOX_CHECK(!storedIsHugeint_);
    if (values.empty()) {
      return makeAll(nullAllowed);
    }
    return filters::createNegatedBigintValues(toInt64(values), nullAllowed);
  }

 private:
  static std::vector<int64_t> toInt64(const std::vector<int128_t>& values) {
    return {values.begin(), values.end()};
  }

  const int128_t multiplier_;
  const bool storedIsHugeint_;
  const int128_t storedMin_;
  const int128_t storedMax_;
};

std::unique_ptr<Filter> mapFilter(
    const StoredValueMapper& mapper,
    const Filter& filter);

std::unique_ptr<Filter> mapRange(
    const StoredValueMapper& mapper,
    int128_t lower,
    int128_t upper,
    bool nullAllowed) {
  const auto range = mapper.range(lower, upper);
  if (!range.has_value()) {
    return mapper.makeNone(nullAllowed);
  }
  return mapper.makeRange(range->first, range->second, nullAllowed);
}

template <typename Values>
std::vector<int128_t> mapValues(
    const StoredValueMapper& mapper,
    const Values& values) {
  std::vector<int128_t> storedValues;
  for (const auto value : values) {
    if (const auto stored = mapper.value(value)) {
      storedValues.push_back(*stored);
    }
  }
  // The values filters take values that fill a range as that range, which
  // needs distinct values.
  std::sort(storedValues.begin(), storedValues.end());
  storedValues.erase(
      std::unique(storedValues.begin(), storedValues.end()),
      storedValues.end());
  return storedValues;
}

// Returns 'filter' with 'nullAllowed' as a value filter. The null filters
// ignore 'nullAllowed' of clone(), and the decoder reads the column for the
// filter of the scan spec, a value filter.
std::unique_ptr<Filter> toValueFilter(
    const StoredValueMapper& mapper,
    const Filter& filter,
    bool nullAllowed) {
  switch (filter.kind()) {
    case FilterKind::kAlwaysFalse:
    case FilterKind::kIsNull:
      return mapper.makeNone(nullAllowed);
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNotNull:
      return mapper.makeAll(nullAllowed);
    default:
      return filter.clone(nullAllowed);
  }
}

// Returns true if 'filter', a value filter, passes no value.
bool passesNoValue(const Filter& filter) {
  switch (filter.kind()) {
    case FilterKind::kBigintRange: {
      const auto& range = static_cast<const filters::BigintRange&>(filter);
      return range.lower() > range.upper();
    }
    case FilterKind::kHugeintRange: {
      const auto& range = static_cast<const filters::HugeintRange&>(filter);
      return range.lower() > range.upper();
    }
    default:
      return false;
  }
}

// Returns the OR of 'children' on stored values, or nullptr if there is no
// such filter.
std::unique_ptr<Filter> mapMultiRange(
    const StoredValueMapper& mapper,
    const std::vector<std::unique_ptr<Filter>>& children,
    bool nullAllowed) {
  std::vector<std::unique_ptr<Filter>> storedFilters;
  for (const auto& filter : children) {
    std::optional<std::pair<int128_t, int128_t>> range;
    if (filter->kind() == FilterKind::kBigintRange) {
      const auto& bigintRange =
          static_cast<const filters::BigintRange&>(*filter);
      range = mapper.range(bigintRange.lower(), bigintRange.upper());
    } else if (filter->kind() == FilterKind::kHugeintRange) {
      const auto& hugeintRange =
          static_cast<const filters::HugeintRange&>(*filter);
      range = mapper.range(hugeintRange.lower(), hugeintRange.upper());
    } else {
      const auto storedFilter = mapFilter(mapper, *filter);
      if (storedFilter == nullptr) {
        return nullptr;
      }
      // A filter that passes no stored value is left out: a BigintMultiRange
      // tests only the lower bound of each range.
      auto valueFilter = toValueFilter(mapper, *storedFilter, false);
      if (!passesNoValue(*valueFilter)) {
        storedFilters.push_back(std::move(valueFilter));
      }
      continue;
    }
    if (range.has_value()) {
      storedFilters.push_back(
          mapper.makeRange(range->first, range->second, false));
    }
  }
  if (storedFilters.empty()) {
    return mapper.makeNone(nullAllowed);
  }
  if (storedFilters.size() == 1) {
    return storedFilters.front()->clone(nullAllowed);
  }
  if (mapper.storedIsHugeint()) {
    return std::make_unique<filters::MultiRange>(
        std::move(storedFilters), nullAllowed);
  }
  // MultiRange does not test int64 values. A BigintMultiRange needs sorted,
  // disjoint ranges.
  std::vector<std::unique_ptr<filters::BigintRange>> ranges;
  for (auto& storedFilter : storedFilters) {
    if (storedFilter->kind() != FilterKind::kBigintRange) {
      return nullptr;
    }
    ranges.emplace_back(
        static_cast<filters::BigintRange*>(storedFilter.release()));
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    return a->lower() < b->lower();
  });
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i]->lower() <= ranges[i - 1]->upper()) {
      return nullptr;
    }
  }
  return std::make_unique<filters::BigintMultiRange>(
      std::move(ranges), nullAllowed);
}

std::unique_ptr<Filter> mapFilter(
    const StoredValueMapper& mapper,
    const Filter& filter) {
  const bool nullAllowed = filter.nullAllowed();
  switch (filter.kind()) {
    case FilterKind::kAlwaysFalse:
    case FilterKind::kAlwaysTrue:
    case FilterKind::kIsNull:
    case FilterKind::kIsNotNull:
      return filter.clone();
    case FilterKind::kBigintRange: {
      const auto& range = static_cast<const filters::BigintRange&>(filter);
      return mapRange(mapper, range.lower(), range.upper(), nullAllowed);
    }
    case FilterKind::kHugeintRange: {
      const auto& range = static_cast<const filters::HugeintRange&>(filter);
      return mapRange(mapper, range.lower(), range.upper(), nullAllowed);
    }
    case FilterKind::kNegatedBigintRange: {
      const auto& negated =
          static_cast<const filters::NegatedBigintRange&>(filter);
      const auto range = mapper.range(negated.lower(), negated.upper());
      if (!range.has_value()) {
        return mapper.makeAll(nullAllowed);
      }
      return std::make_unique<filters::NegatedBigintRange>(
          static_cast<int64_t>(range->first),
          static_cast<int64_t>(range->second),
          nullAllowed);
    }
    case FilterKind::kBigintMultiRange: {
      std::vector<std::unique_ptr<filters::BigintRange>> ranges;
      for (const auto& range :
           static_cast<const filters::BigintMultiRange&>(filter).ranges()) {
        if (const auto stored = mapper.range(range->lower(), range->upper())) {
          ranges.push_back(
              std::make_unique<filters::BigintRange>(
                  static_cast<int64_t>(stored->first),
                  static_cast<int64_t>(stored->second),
                  nullAllowed));
        }
      }
      if (ranges.empty()) {
        return mapper.makeNone(nullAllowed);
      }
      if (ranges.size() == 1) {
        return std::move(ranges.front());
      }
      return std::make_unique<filters::BigintMultiRange>(
          std::move(ranges), nullAllowed);
    }
    case FilterKind::kBigintValuesUsingHashTable:
      return mapper.makeValues(
          mapValues(
              mapper,
              static_cast<const filters::BigintValuesUsingHashTable&>(filter)
                  .values()),
          nullAllowed);
    case FilterKind::kBigintValuesUsingBitmask:
      return mapper.makeValues(
          mapValues(
              mapper,
              static_cast<const filters::BigintValuesUsingBitmask&>(filter)
                  .values()),
          nullAllowed);
    case FilterKind::kHugeintValuesUsingHashTable:
      return mapper.makeValues(
          mapValues(
              mapper,
              static_cast<const filters::HugeintValuesUsingHashTable&>(filter)
                  .values()),
          nullAllowed);
    case FilterKind::kNegatedBigintValuesUsingHashTable:
      return mapper.makeNegatedValues(
          mapValues(
              mapper,
              static_cast<const filters::NegatedBigintValuesUsingHashTable&>(
                  filter)
                  .values()),
          nullAllowed);
    case FilterKind::kNegatedBigintValuesUsingBitmask:
      return mapper.makeNegatedValues(
          mapValues(
              mapper,
              static_cast<const filters::NegatedBigintValuesUsingBitmask&>(
                  filter)
                  .values()),
          nullAllowed);
    case FilterKind::kBoolValue:
      // Tests whether a value is not 0, which v * 10^k is if and only if v is.
      return filter.clone();
    case FilterKind::kMultiRange:
      return mapMultiRange(
          mapper,
          static_cast<const filters::MultiRange&>(filter).filters(),
          nullAllowed);
    default:
      return nullptr;
  }
}

} // namespace

StoredValueTranslation storedValueTranslation(
    const Type& fileType,
    const Type& readType) {
  if (!readType.isDecimal() ||
      !(fileType.isDecimal() || fileType.isBigint() || fileType.isInteger() ||
        fileType.isSmallint() || fileType.isTinyint())) {
    return StoredValueTranslation::kNotNeeded;
  }
  const int32_t fileScale =
      fileType.isDecimal() ? getDecimalPrecisionScale(fileType).second : 0;
  const int32_t readScale = getDecimalPrecisionScale(readType).second;
  if (readScale < fileScale ||
      (fileType.isLongDecimal() && readType.isShortDecimal())) {
    return StoredValueTranslation::kNotPossible;
  }
  if (readScale > fileScale ||
      (readType.isLongDecimal() && !fileType.isLongDecimal())) {
    return StoredValueTranslation::kNeeded;
  }
  return StoredValueTranslation::kNotNeeded;
}

std::unique_ptr<filters::Filter> toStoredValueFilter(
    const filters::Filter& filter,
    const Type& fileType,
    const Type& readType) {
  VELOX_CHECK(
      storedValueTranslation(fileType, readType) ==
      StoredValueTranslation::kNeeded);
  const int32_t fileScale =
      fileType.isDecimal() ? getDecimalPrecisionScale(fileType).second : 0;
  const int32_t scaleIncrease =
      getDecimalPrecisionScale(readType).second - fileScale;
  VELOX_CHECK_LE(scaleIncrease, LongDecimalType::kMaxPrecision);
  return mapFilter(
      StoredValueMapper(
          DecimalUtil::kPowersOfTen[scaleIncrease], fileType.isLongDecimal()),
      filter);
}

} // namespace facebook::velox::dwio::common
