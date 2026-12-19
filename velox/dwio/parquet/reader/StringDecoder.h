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

#include <cstdint>
#include <string_view>

#include <folly/lang/Bits.h>

#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Nulls.h"
#include "velox/dwio/parquet/reader/BigEndianDecimal.h"

namespace facebook::velox::parquet {

/// Reads a PLAIN BYTE_ARRAY value and advances the cursor after checking
/// that its little-endian length and payload fit within the page.
FOLLY_ALWAYS_INLINE std::string_view readPlainByteArray(
    const char*& cursor,
    const char* end) {
  constexpr int32_t kLengthSize = sizeof(int32_t);
  const auto remaining = end - cursor;
  VELOX_CHECK_GE(remaining, kLengthSize, "Missing BYTE_ARRAY value length");
  const auto length =
      folly::Endian::little(folly::loadUnaligned<int32_t>(cursor));
  // Casting the signed length to uint64_t places negative lengths beyond
  // any valid pointer difference.
  if (FOLLY_UNLIKELY(
          static_cast<uint64_t>(length) >
          static_cast<uint64_t>(remaining - kLengthSize))) {
    VELOX_CHECK_GE(length, 0, "BYTE_ARRAY value length is negative");
    VELOX_FAIL("BYTE_ARRAY value extends past the end of the page");
  }
  const auto* value = cursor + kLengthSize;
  cursor = value + length;
  return {value, static_cast<size_t>(length)};
}

class StringDecoder {
 public:
  StringDecoder(const char* start, const char* end, int fixedLength = -1)
      : bufferStart_(start), bufferEnd_(end), fixedLength_(fixedLength) {}

  /// Reset to decode from a new page buffer without reallocating.
  void reset(const char* start, const char* end, int fixedLength = -1) {
    bufferStart_ = start;
    bufferEnd_ = end;
    fixedLength_ = fixedLength;
  }

  void skip(uint64_t numValues) {
    skip<false>(numValues, 0, nullptr);
  }

  template <bool hasNulls>
  inline void skip(int32_t numValues, int32_t current, const uint64_t* nulls) {
    if (hasNulls) {
      numValues = bits::countNonNulls(nulls, current, current + numValues);
    }
    if (fixedLength_ > 0) {
      // FIXED_LEN_BYTE_ARRAY values carry no length prefix, so the byte
      // offset is a constant multiple of the fixed width. This is both an
      // O(1) skip and a correctness fix: the variable-length branch below
      // would read the value bytes as a bogus 4-byte length.
      advanceFixedLength(static_cast<int64_t>(numValues) * fixedLength_);
    } else {
      for (auto i = 0; i < numValues; ++i) {
        readPlainByteArray(bufferStart_, bufferEnd_);
      }
    }
  }

  template <bool hasNulls, typename Visitor>
  void readWithVisitor(const uint64_t* nulls, Visitor visitor) {
    int32_t current = visitor.start();
    int32_t numValues = 0;
    skip<hasNulls>(current, 0, nulls);
    int32_t toSkip;
    bool atEnd = false;
    const bool allowNulls = hasNulls && visitor.allowNulls();
    for (;;) {
      if (hasNulls && allowNulls && bits::isBitNull(nulls, current)) {
        toSkip = visitor.processNull(atEnd);
      } else {
        if (hasNulls && !allowNulls) {
          toSkip = visitor.checkAndSkipNulls(nulls, current, atEnd);
          if (!Visitor::dense) {
            skip<false>(toSkip, current, nullptr);
          }
          if (atEnd) {
            if constexpr (Visitor::kHasHook) {
              visitor.setNumValues(
                  Visitor::kHasFilter ? numValues : visitor.numRows());
            }
            return;
          }
        }

        // We are at a non-null value on a row to visit.
        const auto value = fixedLength_ > 0
            ? readFixedString()
            : readPlainByteArray(bufferStart_, bufferEnd_);
        using T = typename Visitor::DataType;
        if constexpr (kIsDecimalValueType<T>) {
          toSkip = visitor.process(decimalFromBigEndian<T>(value), atEnd);
        } else {
          toSkip = visitor.process(value, atEnd);
        }
      }
      ++current;
      ++numValues;
      if (toSkip) {
        skip<hasNulls>(toSkip, current, nulls);
        current += toSkip;
      }
      if (atEnd) {
        if constexpr (Visitor::kHasHook) {
          visitor.setNumValues(
              Visitor::kHasFilter ? numValues : visitor.numRows());
        }
        return;
      }
    }
  }

 private:
  // Advances past 'numBytes' bytes of FIXED_LEN_BYTE_ARRAY values and returns
  // their start. Throws if a corrupt page ends before them.
  const char* advanceFixedLength(int64_t numBytes) {
    VELOX_CHECK_LE(
        numBytes,
        bufferEnd_ - bufferStart_,
        "FIXED_LEN_BYTE_ARRAY values must not extend past the end of the page");
    const char* start = bufferStart_;
    bufferStart_ += numBytes;
    return start;
  }

  std::string_view readFixedString() {
    return std::string_view(advanceFixedLength(fixedLength_), fixedLength_);
  }

  const char* bufferStart_;
  // End of the page data.
  const char* bufferEnd_;
  int fixedLength_;
};

} // namespace facebook::velox::parquet
