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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string_view>
#include <type_traits>

#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/common/EncodingType.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelection.h"
#include "velox/dwio/nimble/encodings/selection/Statistics.h"

namespace facebook::nimble {

/// Stores 32- and 64-bit numeric data in varint encoding with optional payload
/// compression.
///
/// Data layout after the standard EncodingPrefix:
///   1 byte:        CompressionType of the varint payload
///   1 byte:        flags (reserved; must be 0 in this version)
///   sizeof(T) B:   baseline value added to each decoded varint
///   X bytes:       varint-encoded payload (raw if Uncompressed, else
///                  compressed via Compression::compress as
///                  DataType::Undefined)
template <typename T>
class VarintV2Encoding final
    : public TypedEncoding<T, typename TypeTraits<T>::physicalType> {
 public:
  using cppDataType = T;
  using physicalType = typename TypeTraits<T>::physicalType;

  /// All flag bits understood by this reader version.
  static constexpr uint8_t kKnownFlags = 0;

  /// Header bytes between the standard EncodingPrefix and the varint payload.
  static constexpr uint32_t kHeaderSize =
      sizeof(uint8_t) + sizeof(uint8_t) + sizeof(physicalType);

  /// Decoded VarintV2 header fields and trailing payload slice.
  struct Header {
    CompressionType compressionType{CompressionType::Uncompressed};
    uint8_t flags{0};
    physicalType baseValue{0};
    std::string_view payload;
  };

  /// Parses and validates the VarintV2 header starting at headerOffset.
  static Header parseHeader(std::string_view data, uint32_t headerOffset);

  /// Validates that an uncompressed VarintV2 payload holds at least rowCount
  /// complete varints so subsequent unchecked bulk and scalar reads cannot
  /// over-read the payload buffer.
  static void validatePayload(std::string_view payload, uint32_t rowCount);

  /// Decodes count varints starting at position into output and advances
  /// position past the decoded bytes. remainingRows is the number of unread
  /// rows available from position to the end of the stream.
  static void decodeRange(
      const char*& position,
      const char* payloadEnd,
      uint32_t remainingRows,
      uint32_t count,
      physicalType baseValue,
      physicalType* output);

  /// Constructs a VarintV2 decoder bound to data.
  VarintV2Encoding(
      velox::memory::MemoryPool& pool,
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory,
      const Encoding::Options& options = {});

  ~VarintV2Encoding() override {
    this->releaseBuffer(uncompressed_);
  }

  VarintV2Encoding(const VarintV2Encoding&) = delete;
  VarintV2Encoding& operator=(const VarintV2Encoding&) = delete;
  VarintV2Encoding(VarintV2Encoding&&) = delete;
  VarintV2Encoding& operator=(VarintV2Encoding&&) = delete;

  /// Resets the read cursor to row 0.
  void reset() final;

  /// Advances the read cursor by rowCount rows without decoding values.
  void skip(uint32_t rowCount) final;

  /// Decodes the next rowCount values into buffer.
  void materialize(uint32_t rowCount, void* buffer) final;

  /// Reads rows selectively through visitor using the slow visitor path.
  template <typename DecoderVisitor>
  void readWithVisitor(DecoderVisitor& visitor, ReadWithVisitorParams& params);

  /// Encodes values in VarintV2 format, optionally compressing the varint
  /// payload according to selection.compressionPolicy().
  static std::string_view encode(
      EncodingSelection<physicalType>& selection,
      std::span<const physicalType> values,
      Buffer& buffer,
      const Encoding::Options& options = {});

  /// Estimates the uncompressed VarintV2 size using stream statistics.
  static uint64_t estimateSize(const Statistics<physicalType>& statistics) {
    return EncodingPrefix::kFixedPrefixSize + kHeaderSize +
        unsignedPayloadSize(statistics);
  }

 protected:
  bool rebindImpl(
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory) final;

 private:
  // Computes the uncompressed varint payload bytes for (value - min).
  static uint64_t unsignedPayloadSize(
      const Statistics<physicalType>& statistics) {
    size_t byteWidth{0};
    return std::accumulate(
        statistics.bucketCounts().cbegin(),
        statistics.bucketCounts().cend(),
        uint64_t{0},
        [&byteWidth](uint64_t sum, uint64_t bucketSize) {
          return sum + bucketSize * (++byteWidth);
        });
  }

  // Converts a decoded physical bit pattern into the visitor OutputType.
  // Same-size outputs reinterpret the bit pattern directly (preserving IEEE-754
  // bits for nested uint32/uint64 streams holding float/double). Widening
  // outputs convert via T so signed integers sign-extend and floats widen by
  // value.
  template <typename OutputType>
  static OutputType convertPhysicalValue(physicalType physical) {
    if constexpr (sizeof(OutputType) == sizeof(physicalType)) {
      return detail::castFromPhysicalType<OutputType>(physical);
    } else {
      return static_cast<OutputType>(detail::castFromPhysicalType<T>(physical));
    }
  }

  // Decodes the single varint at the current cursor position and advances the
  // cursor by one row.
  physicalType readSingleValue() {
    NIMBLE_CHECK_LT(
        row_, this->rowCount(), "Requested row exceeds VarintV2 row count.");
    NIMBLE_CHECK_FILE(
        currentPosition_ < payloadEnd_, "VarintV2 payload is truncated.");
    physicalType value;
    if constexpr (isFourByteIntegralType<physicalType>()) {
      value = varint::readVarint32(&currentPosition_);
    } else {
      static_assert(sizeof(T) == 8);
      value = varint::readVarint64(&currentPosition_);
    }
    ++row_;
    return baseValue_ + value;
  }

  // Parses the stream header, decompresses the payload if needed, validates
  // that rowCount complete varints exist, and resets the cursor.
  void bind(std::string_view data);

  // Baseline added to each decoded varint.
  physicalType baseValue_{0};

  // Current row index within the bound encoding.
  uint32_t row_{0};

  // Start of the uncompressed varint payload.
  const char* payloadStart_{nullptr};

  // One-past-the-end pointer for the uncompressed varint payload.
  const char* payloadEnd_{nullptr};

  // Current byte position within [payloadStart_, payloadEnd_].
  const char* currentPosition_{nullptr};

  // Owns the decompressed payload when the wire payload is compressed.
  velox::BufferPtr uncompressed_;
};

//
// End of class declaration. Implementations follow.
//

template <typename T>
typename VarintV2Encoding<T>::Header VarintV2Encoding<T>::parseHeader(
    std::string_view data,
    uint32_t headerOffset) {
  NIMBLE_CHECK_FILE_GE(
      data.size(), headerOffset + kHeaderSize, "VarintV2 header is truncated.");
  const char* headerPosition = data.data() + headerOffset;
  const auto compressionType =
      static_cast<CompressionType>(encoding::readChar(headerPosition));
  const auto flags = encoding::read<uint8_t>(headerPosition);
  NIMBLE_CHECK_FILE_EQ(
      flags & ~kKnownFlags,
      0,
      "Unsupported VarintV2 flags: {}.",
      static_cast<uint32_t>(flags));
  const auto baseValue = encoding::read<physicalType>(headerPosition);
  const auto payloadOffset = headerOffset + kHeaderSize;
  return Header{
      .compressionType = compressionType,
      .flags = flags,
      .baseValue = baseValue,
      .payload = data.substr(payloadOffset)};
}

template <typename T>
void VarintV2Encoding<T>::validatePayload(
    std::string_view payload,
    uint32_t rowCount) {
  if (rowCount == 0) {
    return;
  }
  NIMBLE_CHECK_FILE_GE(
      payload.size(), rowCount, "VarintV2 payload is truncated.");
  NIMBLE_CHECK_FILE_EQ(
      static_cast<uint8_t>(payload.back()) & 0x80,
      0,
      "VarintV2 payload is truncated.");
  varint::bulkVarintSkip(
      rowCount, payload.data(), payload.data() + payload.size());
}

template <typename T>
void VarintV2Encoding<T>::decodeRange(
    const char*& position,
    const char* payloadEnd,
    uint32_t remainingRows,
    uint32_t count,
    physicalType baseValue,
    physicalType* output) {
  static_assert(
      sizeof(T) == 4 || sizeof(T) == 8,
      "VarintV2 encoding requires 4- or 8-byte data types.");
  if (count == 0) {
    return;
  }
  NIMBLE_CHECK_LE(
      count,
      remainingRows,
      "Requested row count exceeds remaining VarintV2 rows.");

  // bulkVarintDecode may read 8-byte words ahead for up to 4 remaining values.
  // Keep at least 8 unread varints (>= 8 bytes) past the bulk call so exact-
  // sized (including decompressed) buffers are never read past payloadEnd.
  const uint32_t remainingAfter = remainingRows - count;
  const uint32_t safeTail =
      remainingAfter >= 8 ? 0 : std::min<uint32_t>(count, 8 - remainingAfter);
  const uint32_t bulkCount = count - safeTail;

  if (bulkCount > 0) {
    if constexpr (isFourByteIntegralType<physicalType>()) {
      position = varint::bulkVarintDecode32(bulkCount, position, output);
    } else {
      position = varint::bulkVarintDecode64(bulkCount, position, output);
    }
  }
  for (uint32_t i = bulkCount; i < count; ++i) {
    NIMBLE_CHECK_FILE(position < payloadEnd, "VarintV2 payload is truncated.");
    if constexpr (isFourByteIntegralType<physicalType>()) {
      output[i] = varint::readVarint32(&position);
    } else {
      output[i] = varint::readVarint64(&position);
    }
  }

  if (baseValue != 0) {
    for (uint32_t i = 0; i < count; ++i) {
      output[i] += baseValue;
    }
  }
}

template <typename T>
VarintV2Encoding<T>::VarintV2Encoding(
    velox::memory::MemoryPool& pool,
    std::string_view data,
    const std::function<void*(uint32_t)>& /* stringBufferFactory */,
    const Encoding::Options& options)
    : TypedEncoding<T, physicalType>(pool, data, options) {
  static_assert(
      sizeof(T) == 4 || sizeof(T) == 8,
      "VarintV2 encoding requires 4- or 8-byte data types.");
  bind(data);
}

template <typename T>
void VarintV2Encoding<T>::bind(std::string_view data) {
  const auto header = parseHeader(data, this->dataOffset());
  baseValue_ = header.baseValue;

  this->releaseBuffer(uncompressed_);
  if (header.compressionType != CompressionType::Uncompressed) {
    uncompressed_ = Compression::uncompress(
        *this->pool_,
        header.compressionType,
        DataType::Undefined,
        header.payload,
        this->options_.decompressCounter(),
        this->options_.bufferPool);
    payloadStart_ = uncompressed_->as<char>();
    payloadEnd_ = payloadStart_ + uncompressed_->size();
  } else {
    payloadStart_ = header.payload.data();
    payloadEnd_ = header.payload.data() + header.payload.size();
  }

  validatePayload(
      {payloadStart_, static_cast<size_t>(payloadEnd_ - payloadStart_)},
      this->rowCount());
  reset();
}

template <typename T>
void VarintV2Encoding<T>::reset() {
  row_ = 0;
  currentPosition_ = payloadStart_;
}

template <typename T>
bool VarintV2Encoding<T>::rebindImpl(
    std::string_view data,
    const std::function<void*(uint32_t)>& /* stringBufferFactory */) {
  bind(data);
  return true;
}

template <typename T>
void VarintV2Encoding<T>::skip(uint32_t rowCount) {
  if (rowCount == 0) {
    return;
  }
  const uint32_t remainingRows = this->rowCount() - row_;
  NIMBLE_CHECK_LE(
      rowCount,
      remainingRows,
      "Requested skip count exceeds remaining VarintV2 rows.");
  currentPosition_ =
      varint::bulkVarintSkip(rowCount, currentPosition_, payloadEnd_);
  row_ += rowCount;
}

template <typename T>
void VarintV2Encoding<T>::materialize(uint32_t rowCount, void* buffer) {
  if (rowCount == 0) {
    return;
  }
  const uint32_t remainingRows = this->rowCount() - row_;
  NIMBLE_CHECK_LE(
      rowCount,
      remainingRows,
      "Requested row count exceeds remaining VarintV2 rows.");
  decodeRange(
      currentPosition_,
      payloadEnd_,
      remainingRows,
      rowCount,
      baseValue_,
      reinterpret_cast<physicalType*>(buffer));
  row_ += rowCount;
}

template <typename T>
template <typename DecoderVisitor>
void VarintV2Encoding<T>::readWithVisitor(
    DecoderVisitor& visitor,
    ReadWithVisitorParams& params) {
  using OutputType = detail::ValueType<typename DecoderVisitor::DataType>;
  detail::readWithVisitorSlow(
      visitor,
      params,
      [&](auto toSkip) { skip(toSkip); },
      [&] { return readSingleValue(); },
      [&](physicalType physical, bool& atEnd) {
        visitor.process(convertPhysicalValue<OutputType>(physical), atEnd);
      });
}

template <typename T>
std::string_view VarintV2Encoding<T>::encode(
    EncodingSelection<physicalType>& selection,
    std::span<const physicalType> values,
    Buffer& buffer,
    const Encoding::Options& options) {
  static_assert(
      std::is_same_v<
          typename std::make_unsigned<physicalType>::type,
          physicalType>,
      "Physical type must be unsigned.");
  static_assert(
      sizeof(T) == 4 || sizeof(T) == 8,
      "VarintV2 encoding requires 4- or 8-byte data types.");

  NIMBLE_CHECK_LE(
      values.size(),
      std::numeric_limits<uint32_t>::max(),
      "VarintV2 encoding supports at most uint32_t::max() values.");
  const uint32_t valueCount = static_cast<uint32_t>(values.size());
  constexpr uint8_t kFlags{0};
  const physicalType baseValue =
      values.empty() ? physicalType{0} : selection.statistics().min();
  const uint64_t payloadSize = values.empty()
      ? uint64_t{0}
      : unsignedPayloadSize(selection.statistics());

  auto dataCompressionPolicy = selection.compressionPolicy();
  Vector<char> rawPayload{&buffer.getMemoryPool()};
  CompressionEncoder<T> compressionEncoder{
      buffer.getMemoryPool(),
      *dataCompressionPolicy,
      DataType::Undefined,
      /*bitWidth=*/0,
      payloadSize,
      [&]() {
        rawPayload.resize(payloadSize);
        return std::span<char>{rawPayload};
      },
      [&](char*& position) {
        char* const start = position;
        for (const auto value : values) {
          varint::writeVarint(value - baseValue, &position);
        }
        NIMBLE_CHECK_EQ(
            static_cast<uint64_t>(position - start),
            payloadSize,
            "VarintV2 payload size mismatch.");
      }};

  const uint64_t encodingSize =
      EncodingPrefix::serializedSize(valueCount, options.useVarintRowCount) +
      kHeaderSize + compressionEncoder.getSize();
  char* reserved = buffer.reserve(encodingSize);
  char* position = reserved;
  EncodingPrefix::serialize(
      EncodingType::VarintV2,
      TypeTraits<T>::dataType,
      valueCount,
      options.useVarintRowCount,
      position);
  encoding::writeChar(
      static_cast<char>(compressionEncoder.compressionType()), position);
  encoding::write(kFlags, position);
  encoding::write(baseValue, position);
  compressionEncoder.write(position);
  NIMBLE_CHECK_EQ(
      static_cast<uint64_t>(position - reserved),
      encodingSize,
      "VarintV2 encoding size mismatch.");
  return {reserved, encodingSize};
}

} // namespace facebook::nimble
