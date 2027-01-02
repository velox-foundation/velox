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

#include "velox/common/memory/HashStringAllocator.h"
#include "velox/type/StringView.h"

namespace facebook::velox::functions::aggregate {

/// Holds a single VARCHAR or VARBINARY value for an aggregate group.
///
/// Values up to StringView::kInlineSize bytes live inline in the row without
/// allocating from HashStringAllocator. Longer values are copied into
/// HashStringAllocator, reusing the existing allocation in place when a new
/// value fits. Sizes above HashStringAllocator::Header::kSizeMask use
/// allocateFromPool() and freeToPool().
struct SingleStringAccumulator {
  /// Returns the stored string. Meaningful only when the group is non-null.
  StringView value() const {
    return value_;
  }

  /// Stores 'newValue', allocating from 'allocator' when 'newValue' is longer
  /// than StringView::kInlineSize and releasing any prior allocation that is no
  /// longer needed.
  void write(StringView newValue, HashStringAllocator* allocator);

  /// Releases any out-of-line allocation held by this accumulator.
  void destroy(HashStringAllocator* allocator);

 private:
  // Stored string, inline when size <= StringView::kInlineSize or pointing
  // into memory owned by the group's HashStringAllocator.
  StringView value_;
};

} // namespace facebook::velox::functions::aggregate
