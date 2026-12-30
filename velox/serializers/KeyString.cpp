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

#include "velox/serializers/KeyString.h"

#include <algorithm>
#include <bit>
#include <cstdint>

#include <folly/CPortability.h>
#include <folly/lang/Bits.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/SimdUtil.h"

namespace facebook::velox::serializer {
namespace {

// Follows the bytes of a string in a key.
constexpr uint8_t kTerminator{0};

// Precedes each byte of a string in a key that is a terminator or an escape
// byte itself.
constexpr uint8_t kEscape{1};

// Returns the mask that every byte of a string in a key is combined with by
// XOR, including its escape bytes and its terminator. It inverts the bytes of a
// descending string, so that they sort in reverse, and keeps the others.
uint8_t orderMask(bool descending) {
  return descending ? 0xff : 0x00;
}

// Returns whether 'byte' of a string takes an escape byte in a key.
bool needsEscape(uint8_t byte) {
  return byte <= kEscape;
}

// 8 bytes of a string.
class Word {
 public:
  static constexpr size_t kNumBytes{sizeof(uint64_t)};

  // The number of bits of escapes() per byte.
  static constexpr size_t kBitsPerByte{8};

  explicit Word(const char* data)
      : Word{folly::loadUnaligned<uint64_t>(data)} {}

  // Returns the word with each byte combined with 'mask' by XOR.
  Word masked(uint8_t mask) const {
    return Word{bytes_ ^ (mask * kEachByte)};
  }

  // Returns a mask with a bit set for each byte that takes an escape byte.
  uint64_t escapes() const {
    // Clearing the low bit of each byte leaves zero for 00 and 01 only. The
    // addition then sets the high bit of every other byte, without a carry
    // into the next one.
    constexpr uint64_t kLowBits{0x7f * kEachByte};
    const uint64_t cleared = bytes_ & ~kEachByte;
    return ~(((cleared & kLowBits) + kLowBits) | cleared | kLowBits);
  }

  void store(char* output) const {
    folly::storeUnaligned<uint64_t>(output, bytes_);
  }

 private:
  static constexpr uint64_t kEachByte{0x0101010101010101};

  explicit Word(uint64_t bytes) : bytes_{bytes} {}

  const uint64_t bytes_;
};

// A SIMD batch of the bytes of a string.
class Batch {
 public:
  static constexpr size_t kNumBytes{xsimd::batch<uint8_t>::size};

  // The number of bits of escapes() per byte.
  static constexpr size_t kBitsPerByte{1};

  explicit Batch(const char* data)
      : Batch{xsimd::batch<uint8_t>::load_unaligned(
            reinterpret_cast<const uint8_t*>(data))} {}

  // Returns the batch with each byte combined with 'mask' by XOR.
  Batch masked(uint8_t mask) const {
    return Batch{bytes_ ^ xsimd::batch<uint8_t>::broadcast(mask)};
  }

  // Returns a mask with a bit set for each byte that takes an escape byte.
  uint32_t escapes() const {
    return static_cast<uint32_t>(
        simd::toBitMask(bytes_ <= xsimd::batch<uint8_t>::broadcast(kEscape)));
  }

  void store(char* output) const {
    bytes_.store_unaligned(reinterpret_cast<uint8_t*>(output));
  }

 private:
  explicit Batch(xsimd::batch<uint8_t> bytes) : bytes_{bytes} {}

  const xsimd::batch<uint8_t> bytes_;
};

// Returns the number of bytes of 'value' that take an escape byte. 'value' is
// at least one Chunk long.
template <typename Chunk>
size_t countEscapes(std::string_view value) {
  size_t numEscapes{0};
  size_t offset{0};
  for (; offset + Chunk::kNumBytes <= value.size();
       offset += Chunk::kNumBytes) {
    numEscapes += std::popcount(Chunk{value.data() + offset}.escapes());
  }
  if (offset == value.size()) {
    return numEscapes;
  }

  // The last chunk ends with the string, so it starts with counted bytes.
  const auto start = value.size() - Chunk::kNumBytes;
  const auto escapes = Chunk{value.data() + start}.escapes();
  return numEscapes +
      std::popcount(escapes >> ((offset - start) * Chunk::kBitsPerByte));
}

// Writes the bytes of 'value' before the first one that takes an escape byte to
// 'output', and returns their number. 'value' is at least one Chunk long. Can
// leave any bytes in the rest of the value.size() bytes at 'output'.
template <typename Chunk>
FOLLY_ALWAYS_INLINE size_t
copyChunks(std::string_view value, uint8_t mask, char* output) {
  // The last chunk ends with the string, so it can start with bytes of the
  // chunk before it, which it writes again to the same place.
  const auto lastOffset = value.size() - Chunk::kNumBytes;
  size_t offset{0};
  while (true) {
    const Chunk chunk{value.data() + offset};
    chunk.masked(mask).store(output + offset);
    const auto escapes = chunk.escapes();
    if (escapes != 0) [[unlikely]] {
      return offset + std::countr_zero(escapes) / Chunk::kBitsPerByte;
    }
    if (offset == lastOffset) {
      return value.size();
    }
    offset = std::min(offset + Chunk::kNumBytes, lastOffset);
  }
}

// Does what copyChunks() does for a 'value' of any length.
FOLLY_ALWAYS_INLINE size_t
copyUntilEscape(std::string_view value, uint8_t mask, char* output) {
  if (value.size() >= Batch::kNumBytes) {
    return copyChunks<Batch>(value, mask, output);
  }
  if (value.size() >= Word::kNumBytes) {
    return copyChunks<Word>(value, mask, output);
  }
  size_t offset{0};
  for (; offset < value.size(); ++offset) {
    const auto byte = static_cast<uint8_t>(value[offset]);
    if (needsEscape(byte)) {
      break;
    }
    output[offset] = static_cast<char>(byte ^ mask);
  }
  return offset;
}

// Moves 'offset' to the next escape byte of 'key' from there on, or to the
// terminator if that comes first, and returns true. Returns false if no whole
// Chunk that is left in 'key' has either, with 'offset' past these chunks.
template <typename Chunk>
bool skipToEscape(std::string_view key, uint8_t mask, size_t& offset) {
  for (; offset + Chunk::kNumBytes <= key.size(); offset += Chunk::kNumBytes) {
    const auto escapes = Chunk{key.data() + offset}.masked(mask).escapes();
    if (escapes != 0) {
      offset += std::countr_zero(escapes) / Chunk::kBitsPerByte;
      return true;
    }
  }
  return false;
}

// Returns the offset of the next escape byte of 'key' from 'offset' on, or of
// the terminator if that comes first.
FOLLY_ALWAYS_INLINE size_t
findEscape(std::string_view key, uint8_t mask, size_t offset) {
  if (skipToEscape<Batch>(key, mask, offset) ||
      skipToEscape<Word>(key, mask, offset)) {
    return offset;
  }
  while (offset < key.size() &&
         !needsEscape(static_cast<uint8_t>(key[offset]) ^ mask)) {
    ++offset;
  }
  VELOX_CHECK_LT(
      offset,
      key.size(),
      "Malformed encoded key: unexpected end of key at offset {}",
      offset);
  return offset;
}

// Decodes the string at 'offset' of 'key' into 'buffer', as KeyString::decode()
// describes. 'escapeOffset' is what findEscape() returns for 'offset'.
std::string_view decodeToBuffer(
    std::string_view key,
    bool descending,
    size_t escapeOffset,
    memory::MemoryPool* pool,
    size_t& offset,
    BufferPtr& buffer) {
  if (buffer == nullptr || buffer->capacity() < key.size()) {
    buffer = AlignedBuffer::allocate<char>(key.size(), pool);
  }
  const auto mask = orderMask(descending);
  // A string is no longer than the bytes that hold it, so it fits in the
  // buffer at its own offset.
  auto* const value = buffer->asMutable<char>() + offset;
  auto* output = value;
  while (true) {
    // The bytes before the escape byte or the terminator are bytes of the
    // string.
    output = std::copy(key.data() + offset, key.data() + escapeOffset, output);
    offset = escapeOffset + 1;
    if ((static_cast<uint8_t>(key[escapeOffset]) ^ mask) == kTerminator) {
      break;
    }

    // The byte after an escape byte is a byte of the string too.
    VELOX_CHECK_LT(
        offset,
        key.size(),
        "Malformed encoded key: unexpected end of key at offset {}",
        offset);
    const uint8_t escaped = static_cast<uint8_t>(key[offset]) ^ mask;
    VELOX_CHECK(
        needsEscape(escaped),
        "Malformed encoded key: invalid escaped string byte {} at offset {}",
        static_cast<uint32_t>(escaped),
        offset);
    *output++ = key[offset++];
    escapeOffset = findEscape(key, mask, offset);
  }
  if (descending) {
    std::transform(value, output, value, [](char byte) {
      return static_cast<char>(~byte);
    });
  }
  return {value, static_cast<size_t>(output - value)};
}

} // namespace

// static
size_t KeyString::encodedSize(std::string_view value) {
  size_t numEscapes;
  if (value.size() >= Batch::kNumBytes) {
    numEscapes = countEscapes<Batch>(value);
  } else if (value.size() >= Word::kNumBytes) {
    numEscapes = countEscapes<Word>(value);
  } else {
    numEscapes = std::count_if(value.begin(), value.end(), needsEscape);
  }
  return value.size() + numEscapes + sizeof(kTerminator);
}

// static
char* KeyString::encode(std::string_view value, bool descending, char* output) {
  const auto mask = orderMask(descending);
  while (true) {
    auto offset = copyUntilEscape(value, mask, output);
    output += offset;
    if (offset == value.size()) {
      break;
    }
    do {
      *output++ = static_cast<char>(kEscape ^ mask);
      *output++ = static_cast<char>(value[offset++] ^ mask);
    } while (offset < value.size() &&
             needsEscape(static_cast<uint8_t>(value[offset])));
    value.remove_prefix(offset);
  }
  *output++ = static_cast<char>(kTerminator ^ mask);
  return output;
}

// static
std::string_view KeyString::decode(
    std::string_view key,
    bool descending,
    memory::MemoryPool* pool,
    size_t& offset,
    BufferPtr& buffer) {
  const auto escapeOffset = findEscape(key, orderMask(descending), offset);
  if (descending || key[escapeOffset] != kTerminator) {
    return decodeToBuffer(key, descending, escapeOffset, pool, offset, buffer);
  }
  const auto value = key.substr(offset, escapeOffset - offset);
  offset = escapeOffset + 1;
  return value;
}

} // namespace facebook::velox::serializer
