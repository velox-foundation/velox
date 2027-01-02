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

namespace facebook::velox::dwio::common {

/// Whether a filter on the values read of a column must be translated to
/// apply to the stored values, see storedValueTranslation().
enum class StoredValueTranslation {
  /// The values read are the stored values, so the filter applies to them.
  kNotNeeded,
  /// The values read are wider than the stored values. toStoredValueFilter()
  /// translates the filter.
  kNeeded,
  /// The values read are narrower than the stored values, e.g. a smaller scale
  /// that a reader such as ORC rescales per value. No filter on the stored
  /// values is equivalent, so a statistics check must skip the filter.
  kNotPossible,
};

/// A reader returns a stored integer v of a column of 'fileType' read as the
/// decimal 'readType' as v * 10^k, where k is the scale of 'readType' minus the
/// scale of 'fileType' (0 for integers). Returns kNeeded if k > 0 or a short
/// decimal or an integer is read as a long decimal, and kNotPossible if k < 0
/// or a long decimal is read as a short decimal.
StoredValueTranslation storedValueTranslation(
    const Type& fileType,
    const Type& readType);

/// Returns a filter on the stored values of a column of 'fileType' that passes
/// the same rows as 'filter' passes on these values read as 'readType'.
/// Requires storedValueTranslation(fileType, readType) to be kNeeded.
///
/// Returns nullptr if 'filter' has no equivalent on the stored values, e.g. a
/// DoubleRange or a bloom filter.
std::unique_ptr<velox::common::Filter> toStoredValueFilter(
    const velox::common::Filter& filter,
    const Type& fileType,
    const Type& readType);

} // namespace facebook::velox::dwio::common
