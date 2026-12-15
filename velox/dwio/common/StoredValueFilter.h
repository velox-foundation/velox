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

/// A reader returns a stored integer v of a column of 'fileType' read as the
/// decimal 'readType' as v * 10^k, where k is the scale of 'readType' minus the
/// scale of 'fileType' (0 for integers). Returns true if a filter on the values
/// read must be translated to apply to the stored values, i.e. if k > 0 or the
/// read values are wider than the stored values. Returns false if k < 0: a
/// reader that reads a smaller scale rescales each value, and a filter on the
/// values read has no equivalent on the stored values.
bool needsStoredValueFilter(const Type& fileType, const Type& readType);

/// Returns a filter on the stored values of a column of 'fileType' that passes
/// the same rows as 'filter' passes on these values read as 'readType'.
/// Requires needsStoredValueFilter(fileType, readType).
///
/// Returns nullptr if 'filter' has no equivalent on the stored values, e.g. a
/// DoubleRange or a bloom filter.
std::unique_ptr<velox::common::Filter> toStoredValueFilter(
    const velox::common::Filter& filter,
    const Type& fileType,
    const Type& readType);

} // namespace facebook::velox::dwio::common
