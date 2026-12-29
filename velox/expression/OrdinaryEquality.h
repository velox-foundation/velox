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
#include "velox/common/base/Exceptions.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox::exec::detail {

// Binding failures invalidate the expression before evaluation. Keep them
// distinct from row errors that an optimizer can defer until execution.
inline constexpr char kOrdinaryEqualityBindingMismatch[] =
    "ORDINARY_EQUALITY_BINDING_MISMATCH";

#define VELOX_CHECK_ORDINARY_EQUALITY_BINDING(condition, message)        \
  _VELOX_CHECK_AND_THROW_IMPL(                                           \
      condition,                                                         \
      #condition,                                                        \
      ::facebook::velox::VeloxUserError,                                 \
      ::facebook::velox::error_source::kErrorSourceUser.c_str(),         \
      ::facebook::velox::exec::detail::kOrdinaryEqualityBindingMismatch, \
      false,                                                             \
      message)

/// Simple CASE and NULLIF match only when ordinary equality is TRUE.
/// The mode controls nested nulls. Top-level nulls never match.
inline bool ordinaryEqualityIsTrue(
    const BaseVector& left,
    const BaseVector& right,
    vector_size_t row,
    CompareFlags::NullHandlingMode nestedNullMode) {
  // The indeterminate mode already returns unknown for top-level nulls.
  if (nestedNullMode == CompareFlags::NullHandlingMode::kNullAsValue &&
      (left.isNullAt(row) || right.isNullAt(row))) {
    return false;
  }
  return left.equalValueAt(&right, row, row, nestedNullMode).value_or(false);
}

} // namespace facebook::velox::exec::detail
