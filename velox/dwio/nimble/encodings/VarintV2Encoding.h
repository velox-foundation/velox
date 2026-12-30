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
#include <type_traits>

#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/Zigzag.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/common/EncodingType.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelection.h"
#include "velox/dwio/nimble/encodings/selection/Statistics.h"

namespace facebook::nimble {

/// Stores 32- and 64-bit numeric data in varint encoding with optional payload
/// compression and optional ZigZag transform.
///
/// Data layout after the standard EncodingPrefix:
///   1 byte:        CompressionType of the varint payload
///   1 byte:        flags (bit 0 = kFlagZigZag; unknown bits are rejected)
///   sizeof(T) B:   baseline value (unsigned min when !kFlagZigZag; 0 when
///                  kFlagZigZag is set by the encoder, added after un-ZigZag)
///   X bytes:       varint-encoded payload (raw if Uncompressed, else
///                  compressed via Compression::compress as
///                  DataType::Undefined)
template <typename T>
class VarintV2Encoding final
    : public TypedEncoding<T, typename TypeTraits<T>::physicalType> {
 public:
  using cppDataType = T;
  using physicalType = typename TypeTraits<T>::physicalType;

  /// Flag bit indicating values are ZigZag-encoded before varint coding.
  static constexpr uint8_t kFlagZigZag = 1u << 0;

  /// All flag bits understood by this reader version.
  static constexpr uint8_t kKnownFlags = kFlagZigZag;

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
      bool useZigZag,
      physicalType* output);

  /// Constructs a VarintV2 decoder bound to data.
  VarintV2Encoding(
      velox::memory::MemoryPool& pool,
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory,
      const Encoding::Options& options = {});

  ~VarintV2Encoding() override {
    this->releaseVectorBuffer(decodeBuffer_);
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

  /// Reads rows selectively through visitor, taking the bulkScan fast path
  /// when the visitor and output type are eligible.
  template <typename DecoderVisitor>
  void readWithVisitor(DecoderVisitor& visitor, ReadWithVisitorParams& params);

  /// Decodes selected rows in bulk and applies visitor filtering, scattering,
  /// or hook delivery. Invoked by detail::readWithVisitorFast.
  template <bool kScatter, typename V>
  void bulkScan(
      V& visitor,
      vector_size_t currentRow,
      const vector_size_t* selectedRows,
      vector_size_t numSelected,
      const vector_size_t* scatterRows);

  /// Encodes values in VarintV2 format, optionally applying ZigZag coding and
  /// compressing the varint payload according to selection.compressionPolicy().
  static std::string_view encode(
      EncodingSelection<physicalType>& selection,
      std::span<const physicalType> values,
      Buffer& buffer,
      const Encoding::Options& options = {});

  /// Slices rows [offset, offset + length) by copying their varint bytes.
  /// Decompresses the source payload if compressed, preserves flags and
  /// baseline, and writes an uncompressed VarintV2 slice.
  static std::string_view slice(
      std::string_view encoded,
      uint32_t offset,
      uint32_t length,
      Buffer& buffer,
      const Encoding::Options& options);

  /// Estimates the uncompressed VarintV2 size using stream statistics.
  static uint64_t estimateSize(const Statistics<physicalType>& statistics) {
    return EncodingPrefix::kFixedPrefixSize + kHeaderSize +
        unsignedPayloadSize(statistics);
  }

  /// Estimates the uncompressed VarintV2 size from values and statistics,
  /// picking the smaller of unsigned-baseline varint and ZigZag varint for
  /// mixed-sign signed integers.
  static uint64_t estimateSize(
      std::span<const physicalType> values,
      const Statistics<physicalType>& statistics) {
    return EncodingPrefix::kFixedPrefixSize + kHeaderSize +
        selectEncodingPlan(values, statistics).payloadSize;
  }

 protected:
  bool rebindImpl(
      std::string_view data,
      const std::function<void*(uint32_t)>& stringBufferFactory) final;

 private:
  // Maximum non-negative two's-complement value represented in physicalType.
  static constexpr physicalType kSignedMaxAsUnsigned =
      static_cast<physicalType>(
          std::numeric_limits<std::make_signed_t<physicalType>>::max());

  // Encapsulates the chosen varint coding mode and uncompressed payload size.
  struct EncodingPlan {
    // True when values are ZigZag-encoded before varint coding.
    bool useZigZag{false};
    // Baseline subtracted before varint coding (0 when useZigZag is true).
    physicalType baseValue{0};
    // Exact byte size of the uncompressed varint payload.
    uint64_t payloadSize{0};
  };

  // Applies 32- or 64-bit ZigZag encoding to a two's-complement bit pattern.
  static constexpr physicalType zigzagEncode(physicalType physical) noexcept {
    if constexpr (sizeof(physicalType) == 4) {
      return zigzag::zigzagEncode32(static_cast<int32_t>(physical));
    } else {
      return zigzag::zigzagEncode64(static_cast<int64_t>(physical));
    }
  }

  // Reverses 32- or 64-bit ZigZag encoding back to a two's-complement bit
  // pattern.
  static constexpr physicalType zigzagDecode(physicalType encoded) noexcept {
    if constexpr (sizeof(physicalType) == 4) {
      return static_cast<uint32_t>(zigzag::zigzagDecode32(encoded));
    } else {
      return static_cast<uint64_t>(zigzag::zigzagDecode64(encoded));
    }
  }

  // Returns true when statistics span both non-negative and negative two's
  // complement values (unsigned values <= signed max and > signed max).
  static bool hasMixedSigns(const Statistics<physicalType>& statistics) {
    return statistics.min() <= kSignedMaxAsUnsigned &&
        statistics.max() > kSignedMaxAsUnsigned;
  }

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

  // Computes the uncompressed varint payload bytes after ZigZag coding.
  static uint64_t zigZagPayloadSize(std::span<const physicalType> values) {
    uint64_t size{0};
    for (const auto value : values) {
      size += varint::varintSize(zigzagEncode(value));
    }
    return size;
  }

  // Chooses between unsigned-baseline and ZigZag varint coding for values.
  static EncodingPlan selectEncodingPlan(
      std::span<const physicalType> values,
      const Statistics<physicalType>& statistics) {
    if (values.empty()) {
      return {};
    }
    const uint64_t unsignedBytes = unsignedPayloadSize(statistics);

    // Do not require std::is_signed_v<T>: Nullable, Dictionary, MainlyConstant,
    // and RLE forward nested integer streams as physical uint32_t/uint64_t even
    // when the logical column is signed int32_t/int64_t.
    if constexpr (isIntegralType<T>()) {
      if (hasMixedSigns(statistics)) {
        const uint64_t zigZagBytes = zigZagPayloadSize(values);
        if (zigZagBytes < unsignedBytes) {
          return EncodingPlan{
              .useZigZag = true, .baseValue = 0, .payloadSize = zigZagBytes};
        }
      }
    }
    return EncodingPlan{
        .useZigZag = false,
        .baseValue = statistics.min(),
        .payloadSize = unsignedBytes};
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
    if (useZigZag_) {
      value = zigzagDecode(value);
    }
    return baseValue_ + value;
  }

  // Lazily acquires decodeBuffer_ from the pool and resizes it to size.
  void prepareDecodeBuffer(size_t size) {
    if (decodeBuffer_.capacity() == 0) {
      decodeBuffer_ = this->template getVectorBuffer<physicalType>();
    }
    decodeBuffer_.resize(size);
  }

  // Parses the stream header, decompresses the payload if needed, validates
  // that rowCount complete varints exist, and resets the cursor.
  void bind(std::string_view data);

  // Baseline added to each decoded varint (after un-ZigZag if useZigZag_).
  physicalType baseValue_{0};

  // Whether decoded varints must be un-ZigZagged before adding baseValue_.
  bool useZigZag_{false};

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

  // Reusable staging buffer for bulkScan sparse gather and widening casts.
  Vector<physicalType> decodeBuffer_;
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
    bool useZigZag,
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

  if (useZigZag) {
    for (uint32_t i = 0; i < count; ++i) {
      output[i] = zigzagDecode(output[i]);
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
    : TypedEncoding<T, physicalType>(pool, data, options),
      decodeBuffer_{&pool} {
  static_assert(
      sizeof(T) == 4 || sizeof(T) == 8,
      "VarintV2 encoding requires 4- or 8-byte data types.");
  bind(data);
}

template <typename T>
void VarintV2Encoding<T>::bind(std::string_view data) {
  const auto header = parseHeader(data, this->dataOffset());
  useZigZag_ = (header.flags & kFlagZigZag) != 0;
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
      useZigZag_,
      reinterpret_cast<physicalType*>(buffer));
  row_ += rowCount;
}

template <typename T>
template <typename DecoderVisitor>
void VarintV2Encoding<T>::readWithVisitor(
    DecoderVisitor& visitor,
    ReadWithVisitorParams& params) {
  using OutputType = detail::ValueType<typename DecoderVisitor::DataType>;

  // Same-size reads include nested physical uint32/uint64 streams carrying
  // signed integers or IEEE-754 floats/doubles (e.g. Nullable<float>).
  constexpr bool kIsSameSizeCompatible =
      sizeof(OutputType) == sizeof(physicalType) &&
      ((std::is_integral_v<OutputType> && std::is_signed_v<OutputType>) ||
       std::is_floating_point_v<OutputType>);
  constexpr bool kIsWideningIntegral =
      sizeof(OutputType) > sizeof(physicalType) && std::is_integral_v<T> &&
      std::is_integral_v<OutputType> && std::is_signed_v<OutputType>;
  constexpr bool kIsWideningFloat = sizeof(OutputType) > sizeof(physicalType) &&
      std::is_floating_point_v<T> && std::is_floating_point_v<OutputType>;
  if constexpr (
      kIsSameSizeCompatible || kIsWideningIntegral || kIsWideningFloat) {
    auto* nulls = visitor.reader().rawNullsInReadRange();
    if ((detail::bulkFastPathByDefault<DecoderVisitor>() ||
         params.scanFastPath) &&
        velox::dwio::common::useFastPath(visitor, nulls)) {
      detail::readWithVisitorFast(*this, visitor, params, nulls);
      return;
    }
  }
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
template <bool kScatter, typename V>
void VarintV2Encoding<T>::bulkScan(
    V& visitor,
    vector_size_t currentRow,
    const vector_size_t* selectedRows,
    vector_size_t numSelected,
    const vector_size_t* scatterRows) {
  using OutputType = detail::ValueType<typename V::DataType>;
  if (numSelected == 0) {
    return;
  }

  NIMBLE_DCHECK_GE(selectedRows[0], currentRow);
  const auto numRows = visitor.numRows() - visitor.rowIndex();
  auto* values = detail::mutableValues<OutputType>(visitor, numRows);

  constexpr bool kSameSize = sizeof(physicalType) == sizeof(OutputType);

  if constexpr (V::dense) {
    const auto initialSkip =
        static_cast<uint32_t>(selectedRows[0] - currentRow);
    if (initialSkip > 0) {
      skip(initialSkip);
    }
    if constexpr (kSameSize) {
      // Same-size types share the physical bit pattern, so decode straight
      // into the visitor output buffer without a staging copy.
      materialize(static_cast<uint32_t>(numSelected), values);
    } else {
      prepareDecodeBuffer(static_cast<size_t>(numSelected));
      materialize(static_cast<uint32_t>(numSelected), decodeBuffer_.data());
      for (vector_size_t i = 0; i < numSelected; ++i) {
        values[i] = convertPhysicalValue<OutputType>(decodeBuffer_[i]);
      }
    }
  } else {
    const auto spanStart = selectedRows[0];
    const auto spanEnd = selectedRows[numSelected - 1];
    const auto spanLength = static_cast<uint32_t>(spanEnd - spanStart + 1);

    // Use bulk SIMD/BMI2 decode over the span when the span is large enough
    // for bulk decode and at least 25% of rows in the span are selected.
    // Otherwise skip gaps with SWAR bulkVarintSkip and decode selected rows.
    constexpr uint32_t kMinBulkDecodeSpan = 8;
    constexpr uint32_t kBulkDecodeInverseSelectivity = 4;
    if (spanLength >= kMinBulkDecodeSpan &&
        static_cast<uint64_t>(numSelected) * kBulkDecodeInverseSelectivity >=
            spanLength) {
      const auto initialSkip = static_cast<uint32_t>(spanStart - currentRow);
      if (initialSkip > 0) {
        skip(initialSkip);
      }
      prepareDecodeBuffer(spanLength);
      materialize(spanLength, decodeBuffer_.data());
      for (vector_size_t i = 0; i < numSelected; ++i) {
        values[i] = convertPhysicalValue<OutputType>(
            decodeBuffer_[selectedRows[i] - spanStart]);
      }
    } else {
      vector_size_t previousRow = currentRow;
      for (vector_size_t i = 0; i < numSelected; ++i) {
        const auto targetRow = selectedRows[i];
        const auto gap = static_cast<uint32_t>(targetRow - previousRow);
        if (gap > 0) {
          skip(gap);
        }
        values[i] = convertPhysicalValue<OutputType>(readSingleValue());
        previousRow = targetRow + 1;
      }
    }
  }

  // Values are already in place when there is no scatter, filter, or hook.
  if constexpr (!kScatter && !V::kHasFilter && !V::kHasHook) {
    visitor.addNumValues(numRows);
    visitor.setRowIndex(visitor.numRows());
    return;
  }

  detail::applyFixedWidthRun<kScatter>(
      visitor, selectedRows, numSelected, scatterRows, values, numRows);
  visitor.setRowIndex(visitor.numRows());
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
  const auto plan = selectEncodingPlan(values, selection.statistics());
  const uint8_t flags = plan.useZigZag ? kFlagZigZag : 0;

  auto dataCompressionPolicy = selection.compressionPolicy();
  Vector<char> rawPayload{&buffer.getMemoryPool()};
  CompressionEncoder<T> compressionEncoder{
      buffer.getMemoryPool(),
      *dataCompressionPolicy,
      DataType::Undefined,
      /*bitWidth=*/0,
      plan.payloadSize,
      [&]() {
        rawPayload.resize(plan.payloadSize);
        return std::span<char>{rawPayload};
      },
      [&](char*& position) {
        char* const start = position;
        if (plan.useZigZag) {
          for (const auto value : values) {
            varint::writeVarint(zigzagEncode(value), &position);
          }
        } else {
          for (const auto value : values) {
            varint::writeVarint(value - plan.baseValue, &position);
          }
        }
        NIMBLE_CHECK_EQ(
            static_cast<uint64_t>(position - start),
            plan.payloadSize,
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
  encoding::write(flags, position);
  encoding::write(plan.baseValue, position);
  compressionEncoder.write(position);
  NIMBLE_CHECK_EQ(
      static_cast<uint64_t>(position - reserved),
      encodingSize,
      "VarintV2 encoding size mismatch.");
  return {reserved, encodingSize};
}

template <typename T>
std::string_view VarintV2Encoding<T>::slice(
    std::string_view encoded,
    uint32_t offset,
    uint32_t length,
    Buffer& buffer,
    const Encoding::Options& options) {
  auto data = encoded;
  const auto prefix = EncodingPrefix::consume(data, options.useVarintRowCount);
  const auto rowCount =
      EncodingPrefix::readRowCount(prefix, options.useVarintRowCount);
  EncodingPrefix::checkSliceRange(rowCount, offset, length);

  const auto header = parseHeader(data, /*headerOffset=*/0);
  velox::BufferPtr uncompressed;
  const char* payloadStart = header.payload.data();
  const char* payloadEnd = header.payload.data() + header.payload.size();
  if (header.compressionType != CompressionType::Uncompressed) {
    uncompressed = Compression::uncompress(
        buffer.getMemoryPool(),
        header.compressionType,
        DataType::Undefined,
        header.payload,
        options.decompressCounter(),
        options.bufferPool);
    payloadStart = uncompressed->template as<char>();
    payloadEnd = payloadStart + uncompressed->size();
  }

  NIMBLE_CHECK_FILE_LE(
      static_cast<size_t>(offset) + length,
      static_cast<size_t>(payloadEnd - payloadStart),
      "VarintV2 slice range exceeds the encoded data.");

  const char* sliceBegin =
      varint::bulkVarintSkip(offset, payloadStart, payloadEnd);
  const char* sliceEnd = varint::bulkVarintSkip(length, sliceBegin, payloadEnd);
  const std::string_view slicedPayload{
      sliceBegin, static_cast<size_t>(sliceEnd - sliceBegin)};

  const auto encodingSize =
      EncodingPrefix::serializedSize(length, options.useVarintRowCount) +
      kHeaderSize + slicedPayload.size();
  char* reserved = buffer.reserve(encodingSize);
  char* position = reserved;
  EncodingPrefix::serialize(
      EncodingType::VarintV2,
      TypeTraits<T>::dataType,
      length,
      options.useVarintRowCount,
      position);
  encoding::writeChar(
      static_cast<char>(CompressionType::Uncompressed), position);
  encoding::write(header.flags, position);
  encoding::write(header.baseValue, position);
  encoding::writeBytes(slicedPayload, position);
  if (options.bufferPool != nullptr && uncompressed != nullptr) {
    options.bufferPool->release(std::move(uncompressed));
  }
  NIMBLE_CHECK_EQ(
      static_cast<size_t>(position - reserved),
      encodingSize,
      "VarintV2 slice size mismatch.");
  return {reserved, encodingSize};
}

} // namespace facebook::nimble
