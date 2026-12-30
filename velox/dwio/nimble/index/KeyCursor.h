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
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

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

  /// Takes the levels of 'numKeys' consecutive keys, those of each key after
  /// those of the key before, as TrieKeyCodec::parseKey() returns them for the
  /// keys: 'levels' holds the value of each integral level, and 'strings' the
  /// string of each string level. The entries of string levels in 'levels' and
  /// of integral levels in 'strings' are unspecified, and 'strings' is empty
  /// when no level holds strings. The spans and the strings are valid only
  /// during the call, which must not read trie keys itself.
  using LevelsConsumer = std::function<void(
      size_t numKeys,
      std::span<const uint64_t> levels,
      std::span<const std::string_view> strings)>;

  /// Passes the levels of up to 'maxKeys' keys from the current row to
  /// 'consumer', advances past them, and returns true. A caller that needs the
  /// parts of the keys then takes them without next() encoding each key and the
  /// caller parsing it back. May call 'consumer' more than once, and passes
  /// fewer keys only at the end of the cursor. Returns false, passes nothing
  /// and stays at its row when its keys have no levels, as those of a flat
  /// index, which only next() returns. Whether the keys have levels does not
  /// change as the cursor advances. A call with no key to pass, because
  /// 'maxKeys' is zero or the cursor is at its end, can return true for any
  /// keys, as it reads none of them.
  virtual bool nextLevels(
      size_t /*maxKeys*/,
      const LevelsConsumer& /*consumer*/) {
    return false;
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
