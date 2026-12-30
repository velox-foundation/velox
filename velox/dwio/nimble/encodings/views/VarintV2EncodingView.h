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
#include <numeric>
#include <span>

#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/VarintV2Encoding.h"
#include "velox/dwio/nimble/encodings/views/EncodingView.h"

namespace facebook::nimble {

/// Reads a VarintV2 stream for random-access and range queries. Decompresses
/// and validates the varint payload once at bind time. With
/// Encoding::Options::cacheEncodingView, decodes every value eagerly.
/// Otherwise each read scans and decodes from the retained uncompressed
/// payload up to the requested row.
template <typename T>
class VarintV2EncodingView final : public TypedEncodingView<T> {
 public:
  using physicalType = typename TypedEncodingView<T>::physicalType;

  VarintV2EncodingView(const VarintV2EncodingView&) = delete;
  VarintV2EncodingView& operator=(const VarintV2EncodingView&) = delete;
  VarintV2EncodingView(VarintV2EncodingView&&) = delete;
  VarintV2EncodingView& operator=(VarintV2EncodingView&&) = delete;

  /// Constructs a VarintV2 view bound to data.
  VarintV2EncodingView(
      std::string_view data,
      velox::memory::MemoryPool* pool,
      const Encoding::Options& options)
      : TypedEncodingView<T>{data, pool, options},
        values_{this->template getVectorBuffer<physicalType>()} {
    NIMBLE_CHECK_EQ(this->encodingType_, EncodingType::VarintV2);
    bind(data);
  }

  ~VarintV2EncodingView() override {
    this->releaseVectorBuffer(values_);
  }

 private:
  bool rebindImpl(std::string_view data) final {
    bind(data);
    return true;
  }

  // Parses the header, decompresses and validates the payload once, and decodes
  // all values eagerly when cacheEncodingView is enabled.
  void bind(std::string_view data) {
    const auto header =
        VarintV2Encoding<T>::parseHeader(data, this->dataOffset_);
    useZigZag_ = (header.flags & VarintV2Encoding<T>::kFlagZigZag) != 0;
    baseValue_ = header.baseValue;
    payload_ = this->decompressPayload(
        header.compressionType, DataType::Undefined, header.payload);
    VarintV2Encoding<T>::validatePayload(payload_, this->rowCount_);
    if (!this->options_.cacheEncodingView) {
      values_.clear();
      return;
    }
    values_.resize(this->rowCount_);
    if (this->rowCount_ > 0) {
      const char* position = payload_.data();
      VarintV2Encoding<T>::decodeRange(
          position,
          payload_.data() + payload_.size(),
          this->rowCount_,
          this->rowCount_,
          baseValue_,
          useZigZag_,
          values_.data());
    }
  }

  T readTypedAt(uint32_t index) const final {
    NIMBLE_CHECK_LT(index, this->rowCount_);
    if (this->options_.cacheEncodingView) {
      return detail::castFromPhysicalType<T>(values_[index]);
    }
    physicalType value;
    readPhysical(index, 1, &value);
    return detail::castFromPhysicalType<T>(value);
  }

  void readPhysical(uint32_t offset, uint32_t length, physicalType* output)
      const final {
    this->checkReadRange(offset, length);
    if (length == 0) {
      return;
    }
    if (this->options_.cacheEncodingView) {
      std::copy(
          values_.data() + offset, values_.data() + offset + length, output);
      return;
    }
    const char* payloadEnd = payload_.data() + payload_.size();
    const char* position = offset > 0
        ? varint::bulkVarintSkip(offset, payload_.data(), payloadEnd)
        : payload_.data();
    VarintV2Encoding<T>::decodeRange(
        position,
        payloadEnd,
        this->rowCount_ - offset,
        length,
        baseValue_,
        useZigZag_,
        output);
  }

  // Without cacheEncodingView, bulk-decodes [minIndex, maxIndex] when dense
  // and bounded, or skips gaps with SWAR bulkVarintSkip in a single sorted
  // forward pass when sparse so wide scatter reads (e.g. {0, 999'999}) use
  // O(indices.size()) scratch memory instead of allocating the full span.
  void readPhysicalAt(std::span<const uint32_t> indices, physicalType* output)
      const final {
    if (indices.empty()) {
      return;
    }
    const auto maxIndex = this->checkReadIndices(indices);
    if (this->options_.cacheEncodingView) {
      for (size_t i{0}; i < indices.size(); ++i) {
        output[i] = values_[indices[i]];
      }
      return;
    }
    if (indices.size() == 1) {
      readPhysical(maxIndex, 1, output);
      return;
    }
    uint32_t minIndex{maxIndex};
    for (const auto index : indices) {
      minIndex = std::min(minIndex, index);
    }
    const uint32_t span = maxIndex - minIndex + 1;
    constexpr uint32_t kBulkDecodeInverseSelectivity = 4;
    constexpr uint32_t kMaxBulkDecodeSpan = 65'536;
    if (span <= kMaxBulkDecodeSpan &&
        static_cast<uint64_t>(indices.size()) * kBulkDecodeInverseSelectivity >=
            span) {
      ScopedVector<physicalType> decoded{
          span, this->pool_, this->options_.bufferPool};
      readPhysical(minIndex, span, decoded.data());
      for (size_t i{0}; i < indices.size(); ++i) {
        output[i] = decoded[indices[i] - minIndex];
      }
      return;
    }

    readPhysicalAtSparse(indices, output);
  }

  // Decodes sparse scatter indices in a single sorted forward pass using SWAR
  // bulkVarintSkip and O(indices.size()) scratch memory.
  void readPhysicalAtSparse(
      std::span<const uint32_t> indices,
      physicalType* output) const {
    ScopedVector<uint32_t> order{
        indices.size(), this->pool_, this->options_.bufferPool};
    std::iota(order.data(), order.data() + indices.size(), uint32_t{0});
    std::sort(
        order.data(),
        order.data() + indices.size(),
        [indices](uint32_t left, uint32_t right) {
          return indices[left] < indices[right];
        });

    const char* payloadEnd = payload_.data() + payload_.size();
    const char* position = payload_.data();
    uint32_t currentRow{0};
    for (size_t i{0}; i < indices.size(); ++i) {
      const uint32_t outputPosition = order[i];
      const uint32_t targetIndex = indices[outputPosition];
      if (i > 0 && targetIndex == indices[order[i - 1]]) {
        output[outputPosition] = output[order[i - 1]];
        continue;
      }
      const uint32_t gap = targetIndex - currentRow;
      if (gap > 0) {
        position = varint::bulkVarintSkip(gap, position, payloadEnd);
        currentRow = targetIndex;
      }
      VarintV2Encoding<T>::decodeRange(
          position,
          payloadEnd,
          this->rowCount_ - currentRow,
          /*count=*/1,
          baseValue_,
          useZigZag_,
          &output[outputPosition]);
      ++currentRow;
    }
  }

  // Uncompressed varint payload bytes owned by data_ or
  // EncodingView::decompressedPayload_.
  std::string_view payload_;

  // Baseline added to each decoded varint.
  physicalType baseValue_{0};

  // True when varints are ZigZag-encoded before adding baseValue_.
  bool useZigZag_{false};

  // Holds every decoded value. Empty without cacheEncodingView.
  Vector<physicalType> values_;
};

} // namespace facebook::nimble
