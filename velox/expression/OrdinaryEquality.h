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

#include "velox/common/base/CompareFlags.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox::exec::detail {

/// Simple CASE and NULLIF match only when ordinary equality is TRUE.
/// The mode controls nested nulls. Top-level nulls never match.
/// TODO: Supply the dialect's mode to both forms when compiling expressions.
inline bool ordinaryEqualityIsTrue(
    const BaseVector& left,
    const BaseVector& right,
    vector_size_t row,
    CompareFlags::NullHandlingMode nestedNullMode =
        CompareFlags::NullHandlingMode::kNullAsIndeterminate) {
  // The indeterminate mode already returns unknown for top-level nulls.
  if (nestedNullMode == CompareFlags::NullHandlingMode::kNullAsValue &&
      (left.isNullAt(row) || right.isNullAt(row))) {
    return false;
  }
  return left.equalValueAt(&right, row, row, nestedNullMode).value_or(false);
}

} // namespace facebook::velox::exec::detail
