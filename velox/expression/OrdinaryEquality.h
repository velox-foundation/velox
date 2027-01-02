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

namespace facebook::velox::core {
class QueryCtx;
}

namespace facebook::velox::exec::detail {

/// Bind once on a fresh, privately owned query before any compilation.
/// The caller must prevent registry overwrites for the lifetime of the query.
/// A nested compilation (e.g. for constant folding) reads the binding again.
void bindOrdinaryEquality(
    core::QueryCtx& query,
    CompareFlags::NullHandlingMode mode);

/// For integrations receiving an existing context. Validate before folding,
/// even when all the expressions in a plan are already constants.
void requireOrdinaryEquality(
    const core::QueryCtx& query,
    CompareFlags::NullHandlingMode expected);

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
