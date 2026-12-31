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

#include <cstddef>
#include <functional>
#include <string_view>
#include <vector>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/type/Type.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::nimble::index {

/// Forward cursor over encoded keys in row order.
///
/// The cursor is not thread-safe. Its source must outlive it.
class KeyCursor {
 public:
  /// Returns stable, non-null memory of the given size for a batch of keys.
  using BufferAllocator = std::function<void*(size_t)>;

  virtual ~KeyCursor() = default;

  /// Returns whether next() has another key to return.
  virtual bool hasNext() const = 0;

  /// Returns the current encoded key and advances by one row. The returned
  /// view remains valid until the next next() or skip() call or cursor
  /// destruction.
  virtual std::string_view next() = 0;

  /// Appends up to 'maxKeys' keys from the current row to 'keys' and advances
  /// past them, which costs less per key than next() for a scan. Writes the
  /// bytes of the keys to memory from 'bufferAllocator', which the caller
  /// owns, so the views remain valid as long as that memory does. A call may
  /// allocate more than once, and each allocation must stay valid. Appends
  /// fewer keys only at the end of the cursor, and none past it.
  virtual void next(
      size_t maxKeys,
      std::vector<std::string_view>& keys,
      const BufferAllocator& bufferAllocator) = 0;

  /// Returns the key columns of up to 'maxKeys' keys from the current row, and
  /// advances past them. A caller that needs the columns of the keys then takes
  /// them without the cursor encoding each key and the caller parsing it back.
  /// Throws when the index holds its keys only encoded, as a flat index does.
  ///
  /// The rows are of 'type', which must have a child for each column of the
  /// index, in the order of the index and of the type of the column. Each child
  /// is a flat vector of the values that were written, which owns its memory,
  /// allocated from 'pool', so the rows stay valid whatever the cursor does.
  ///
  /// Returns fewer keys than 'maxKeys' at the end of the cursor, and where one
  /// key chunk ends and the next starts, but at least one. 'maxKeys' must be
  /// positive, and the cursor must have a next key.
  virtual velox::RowVectorPtr next(
      size_t /*maxKeys*/,
      const velox::RowTypePtr& /*type*/,
      velox::memory::MemoryPool* /*pool*/) {
    NIMBLE_UNSUPPORTED("Key cursor does not support reading key columns.");
  }

  /// Advances past up to 'numKeys' keys without returning them, and stops at
  /// the end of the cursor. The default reads the keys and drops them. A
  /// cursor that can move to a row without reading the keys before it
  /// overrides it.
  virtual void skip(size_t numKeys) {
    while (numKeys > 0 && hasNext()) {
      next();
      --numKeys;
    }
  }
};

} // namespace facebook::nimble::index
