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

#include <cstddef>
#include <string_view>

#include "velox/buffer/Buffer.h"
#include "velox/common/memory/MemoryPool.h"

namespace facebook::velox::serializer {

/// Writes and reads the strings of byte-comparable keys: the VARCHAR and
/// VARBINARY values of KeyEncoder and KeyDecoder, and of any other key format
/// that stores strings the same way.
///
/// A key holds the bytes of a string, with an escape byte 01 before each 00
/// and 01 byte, and then a terminator 00. The terminator sorts before every
/// byte of a string, so a string sorts before the longer strings that start
/// with it, whatever follows it in the key. A descending string has all of
/// these bytes inverted.
///
/// For the bytes 61 00 62, a key holds 61 01 00 62 00, or 9e fe ff 9d ff when
/// the string is descending.
class KeyString {
 public:
  /// Returns the size of 'value' in a key, ascending or descending.
  static size_t encodedSize(std::string_view value);

  /// Writes 'value' to the encodedSize(value) bytes at 'output', and returns
  /// the position after them.
  static char* encode(std::string_view value, bool descending, char* output);

  /// Returns the string that encode() wrote at 'offset' of 'key', and moves
  /// 'offset' past its terminator. The string points into 'key' when the key
  /// holds its bytes as they are, and otherwise into 'buffer', which is then
  /// allocated from 'pool' if it is null or too small for the key. The strings
  /// of one key can share 'buffer', as each takes its own place there. Decoding
  /// another key with it invalidates them. Throws if 'key' ends within the
  /// string or escapes a byte that takes no escape.
  static std::string_view decode(
      std::string_view key,
      bool descending,
      memory::MemoryPool* pool,
      size_t& offset,
      BufferPtr& buffer);
};

} // namespace facebook::velox::serializer
