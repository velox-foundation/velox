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

#include <limits>

#include <optional>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Nulls.h"
#include "velox/dwio/parquet/reader/BigEndianDecimal.h"
#include "velox/dwio/parquet/reader/DeltaBpDecoder.h"

namespace facebook::velox::parquet {
namespace detail {

// Traverses logical rows while consuming only non-null encoded values.
template <bool hasNulls, typename Decoder, typename Visitor>
void readDeltaByteArrayWithVisitor(
    Decoder& decoder,
    const uint64_t* nulls,
    Visitor& visitor) {
  int32_t current = visitor.start();
  decoder.template skip<hasNulls>(current, 0, nulls);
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
          decoder.template skip<false>(toSkip, current, nullptr);
        }
        if (atEnd) {
          return;
        }
      }

      // We are at a non-null value on a row to visit.
      using T = typename Visitor::DataType;
      if constexpr (kIsDecimalValueType<T>) {
        toSkip = visitor.process(
            decimalFromBigEndian<T>(decoder.readString()), atEnd);
      } else {
        toSkip = visitor.process(decoder.readString(), atEnd);
      }
    }
    ++current;
    if (toSkip) {
      decoder.template skip<hasNulls>(toSkip, current, nulls);
      current += toSkip;
    }
    if (atEnd) {
      return;
    }
  }
}

} // namespace detail

// DeltaLengthByteArrayDecoder is adapted from Apache Arrow:
// https://github.com/apache/arrow/blob/apache-arrow-15.0.0/cpp/src/parquet/encoding.cc#L2758-L2889
class DeltaLengthByteArrayDecoder {
 public:
  DeltaLengthByteArrayDecoder() = default;

  /// Decodes the length stream before the payloads in the current page.
  void reset(const char* start, const char* end, int32_t maxValues) {
    DeltaBpDecoder lengthDecoder(start, end, maxValues);
    const auto numLengths =
        static_cast<int32_t>(lengthDecoder.validValuesCount());
    bufferedLengths_.resize(numLengths);
    lengthDecoder.readValues(bufferedLengths_.data(), numLengths);
    lengthIndex_ = 0;
    bufferStart_ = lengthDecoder.bufferStart();
    bufferEnd_ = end;
  }

  FOLLY_ALWAYS_INLINE std::string_view readString() {
    VELOX_CHECK_LT(
        lengthIndex_,
        bufferedLengths_.size(),
        "Missing delta byte array value length");
    const auto length = bufferedLengths_[lengthIndex_];
    VELOX_CHECK_GE(length, 0, "Delta byte array value length is negative");
    VELOX_CHECK_LE(
        length,
        bufferEnd_ - bufferStart_,
        "Delta byte array lengths exceed the end of the page");
    ++lengthIndex_;
    const auto* value = bufferStart_;
    bufferStart_ += length;
    return {value, static_cast<size_t>(length)};
  }

  size_t numValues() const {
    return bufferedLengths_.size();
  }

  void skip(uint64_t numValues) {
    skip<false>(numValues, 0, nullptr);
  }

  template <bool hasNulls>
  FOLLY_ALWAYS_INLINE void
  skip(int32_t numValues, int32_t current, const uint64_t* nulls) {
    if (hasNulls) {
      numValues = bits::countNonNulls(nulls, current, current + numValues);
    }
    for (int32_t i = 0; i < numValues; ++i) {
      readString();
    }
  }

  template <bool hasNulls, typename Visitor>
  void readWithVisitor(const uint64_t* nulls, Visitor visitor) {
    detail::readDeltaByteArrayWithVisitor<hasNulls>(*this, nulls, visitor);
  }

 private:
  // Bounds the unread payload bytes in the enclosing page.
  const char* bufferStart_;
  const char* bufferEnd_;
  // Tracks the next value across read and skip calls.
  size_t lengthIndex_{0};
  // Holds the lengths decoded from the bit-packed stream.
  std::vector<int32_t> bufferedLengths_;
};

// DeltaByteArrayDecoder is adapted from Apache Arrow:
// https://github.com/apache/arrow/blob/apache-arrow-15.0.0/cpp/src/parquet/encoding.cc#L3301-L3545
class DeltaByteArrayDecoder {
 public:
  /// Default-constructed instance is uninitialized; call reset() first.
  DeltaByteArrayDecoder() = default;

  /// Starts decoding the page at 'start'. 'fixedLength' is the type length of
  /// a FIXED_LEN_BYTE_ARRAY column, which every value must match, or
  /// std::nullopt for a BYTE_ARRAY column.
  void reset(
      const char* start,
      const char* end,
      int32_t maxValues,
      std::optional<int32_t> fixedLength) {
    fixedLength_ = fixedLength;
    DeltaBpDecoder prefixDecoder(start, end, maxValues);
    const auto numPrefixes =
        static_cast<int32_t>(prefixDecoder.validValuesCount());
    bufferedPrefixLengths_.resize(numPrefixes);
    prefixDecoder.readValues(bufferedPrefixLengths_.data(), numPrefixes);
    prefixLengthIndex_ = 0;
    lastValueLen_ = 0;

    suffixDecoder_.reset(prefixDecoder.bufferStart(), end, maxValues);
    VELOX_CHECK_EQ(
        bufferedPrefixLengths_.size(),
        suffixDecoder_.numValues(),
        "Delta byte array prefix and suffix counts must match");
  }

  FOLLY_ALWAYS_INLINE std::string_view readString() {
    const auto suffix = suffixDecoder_.readString();
    // Reset verified that the prefix and suffix counts match.
    const auto prefixLength = bufferedPrefixLengths_[prefixLengthIndex_++];
    VELOX_CHECK_GE(
        prefixLength, 0, "negative prefix length in DELTA_BYTE_ARRAY");
    VELOX_CHECK_LE(
        prefixLength,
        lastValueLen_,
        "prefix length too large in DELTA_BYTE_ARRAY");

    const size_t length = prefixLength + suffix.size();
    if (fixedLength_.has_value()) {
      VELOX_CHECK_EQ(
          length,
          *fixedLength_,
          "DELTA_BYTE_ARRAY value length must equal the FIXED_LEN_BYTE_ARRAY type length");
    } else {
      VELOX_CHECK_LE(
          length,
          std::numeric_limits<int32_t>::max(),
          "DELTA_BYTE_ARRAY value is too long");
    }

    if (length > lastValueBuf_.size()) {
      lastValueBuf_.resize(length);
    }
    if (!suffix.empty()) {
      memcpy(lastValueBuf_.data() + prefixLength, suffix.data(), suffix.size());
    }
    lastValueLen_ = static_cast<int32_t>(length);
    return {lastValueBuf_.data(), length};
  }

  void skip(uint64_t numValues) {
    skip<false>(numValues, 0, nullptr);
  }

  template <bool hasNulls>
  FOLLY_ALWAYS_INLINE void
  skip(int32_t numValues, int32_t current, const uint64_t* nulls) {
    if (hasNulls) {
      numValues = bits::countNonNulls(nulls, current, current + numValues);
    }
    // Reconstruct skipped values because the next prefix may refer to them.
    for (int32_t i = 0; i < numValues; ++i) {
      readString();
    }
  }

  template <bool hasNulls, typename Visitor>
  void readWithVisitor(const uint64_t* nulls, Visitor visitor) {
    detail::readDeltaByteArrayWithVisitor<hasNulls>(*this, nulls, visitor);
  }

 private:
  // Supplies the suffix payload appended to each prefix.
  DeltaLengthByteArrayDecoder suffixDecoder_;
  // Requires every reconstructed value to use the column's fixed width.
  std::optional<int32_t> fixedLength_;

  // The string_view returned by readString() aliases this buffer.
  std::vector<char> lastValueBuf_;
  // Bounds the prefix shared with the previous reconstructed value.
  int32_t lastValueLen_{0};
  // Tracks the next prefix across read and skip calls.
  size_t prefixLengthIndex_{0};
  // Holds prefix lengths decoded from the first bit-packed stream.
  std::vector<int32_t> bufferedPrefixLengths_;
};

} // namespace facebook::velox::parquet
