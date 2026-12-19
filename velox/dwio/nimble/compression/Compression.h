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

#include "folly/io/IOBuf.h"
#include "velox/buffer/Buffer.h"
#include "velox/buffer/BufferPool.h"
#include "velox/common/base/IoCounter.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/compression/CompressionPolicy.h"
#include "velox/dwio/nimble/compression/Compressor.h"
#include "velox/dwio/nimble/compression/EncodingStats.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"

#include <type_traits>

namespace facebook::nimble {

class Compression {
 public:
  /// Compresses 'data' as 'compressionPolicy' configures. With 'levelOverride'
  /// set, MetaInternal compresses with that level instead of the policy's;
  /// nothing else changes.
  static CompressionResult compress(
      velox::memory::MemoryPool& pool,
      std::string_view data,
      DataType dataType,
      int bitWidth,
      const CompressionPolicy& compressionPolicy,
      std::optional<int32_t> levelOverride = std::nullopt);

  static velox::BufferPtr uncompress(
      velox::memory::MemoryPool& pool,
      CompressionType compressionType,
      DataType dataType,
      std::string_view data,
      velox::io::IoCounter* decompressCounter,
      velox::BufferPool* bufferPool = nullptr);

  static std::optional<size_t> uncompressedSize(
      CompressionType compressionType,
      std::string_view data);

  static void registerCompressor(std::unique_ptr<ICompressor>&& compressor);
};

// Encodings using compression repeat the same pattern, which involves trying to
// compress the data, and throwing it away if compression policy decides to
// throw it away. This class tries to extract this common logic into one place.
// Note: There are actually two sub-patterns, therefore, there are two CTors in
// this class. More on this below.
template <typename T>
class CompressionEncoder {
 public:
  // This CTor handles the sub-pattern where the source data is already encoded
  // correctly, so no extra encoding is needed.
  // Both CTors take an optional 'levelOverride', passed to
  // Compression::compress().
  CompressionEncoder(
      velox::memory::MemoryPool& pool,
      const CompressionPolicy& compressionPolicy,
      DataType dataType,
      std::string_view uncompressedBuffer,
      int bitWidth = 0,
      std::optional<int32_t> levelOverride = std::nullopt)
      : dataSize_{uncompressedBuffer.size()},
        compressionType_{CompressionType::Uncompressed} {
    if (dataSize_ == 0 ||
        dataSize_ < compressionPolicy.config().minCompressionSize ||
        compressionPolicy.config().compressionType ==
            CompressionType::Uncompressed) {
      // No compression, just use the original buffer.
      data_ = uncompressedBuffer;
      return;
    }

    auto compressionResult = Compression::compress(
        pool,
        uncompressedBuffer,
        dataType,
        bitWidth,
        compressionPolicy,
        levelOverride);

    if (compressionResult.compressionType == CompressionType::Uncompressed) {
      // Compression declined. Use the original buffer.
      data_ = uncompressedBuffer;
      return;
    }

    // Compression accepted. Use the compressed buffer.
    compressed_ = std::move(compressionResult.buffer);
    data_ = {compressed_->data(), compressed_->size()};
    dataSize_ = compressed_->size();
    compressionType_ = compressionResult.compressionType;
  }

  // This CTor handles the sub-pattern where the source data requires special
  // encoding before it is compressed/written.
  // Note that in this case, the target buffer for the newly encoded data is
  // different if compression is applied (it is written to a temp buffer), or if
  // compression is skipped (written directly to the stream buffer).
  // 'statsContext', when given, counts the payload in the writer's encoding
  // counters.
  CompressionEncoder(
      velox::memory::MemoryPool& pool,
      const CompressionPolicy& compressionPolicy,
      DataType dataType,
      int bitWidth,
      size_t uncompressedSize,
      const std::function<std::span<char>()>& allocateUncompressedBuffer,
      std::function<void(char*&)> encoder,
      std::optional<int32_t> levelOverride = std::nullopt,
      const PayloadStatsContext* statsContext = nullptr)
      : encoder_{std::move(encoder)},
        dataSize_{uncompressedSize},
        compressionType_{CompressionType::Uncompressed} {
    const CompressionConfig config = compressionPolicy.config();
    if (uncompressedSize == 0 || uncompressedSize < config.minCompressionSize ||
        config.compressionType == CompressionType::Uncompressed) {
      // No compression. Do not encode the data yet. It will be encoded later
      // (in write()) directly into the output buffer.
      countPayload(
          statsContext,
          levelOverride,
          /*attemptedConfig=*/nullptr,
          dataType,
          uncompressedSize);
      return;
    }

    // Compression is attempted. Encode the data before compressing it, into a
    // temp buffer.
    auto uncompressed = allocateUncompressedBuffer();
    char* pos = uncompressed.data();
    encoder_(pos);
    auto compressionResult = Compression::compress(
        pool,
        {uncompressed.data(), uncompressed.size()},
        dataType,
        bitWidth,
        compressionPolicy,
        levelOverride);

    if (compressionResult.compressionType == CompressionType::Uncompressed) {
      // Compression declined. Since we already encoded the data, remember the
      // temp buffer for later.
      // Note: data size is still the same uncompressed size.
      data_ = uncompressed;
      countPayload(
          statsContext, levelOverride, &config, dataType, uncompressedSize);
      return;
    }

    // Compression accepted. Use the compressed buffer.
    compressed_ = std::move(compressionResult.buffer);
    data_ = {compressed_->data(), compressed_->size()};
    dataSize_ = compressed_->size();
    compressionType_ = compressionResult.compressionType;
    countPayload(
        statsContext, levelOverride, &config, dataType, uncompressedSize);
  }

  size_t getSize() {
    return dataSize_;
  }

  void write(char*& pos) {
    if (!data_.has_value()) {
      // If we are here, it means we handle uncompressed data that needs to be
      // encoded directly into the target buffer.
      encoder_(pos);
      return;
    }

    if (data_->data() == nullptr) {
      return;
    }

    std::copy(data_->begin(), data_->end(), pos);
    pos += data_->size();
  }

  CompressionType compressionType() {
    return compressionType_;
  }

  // The payload as counted, when 'statsContext' counted it.
  const std::optional<EncodingStats::Payload>& countedPayload() const {
    return countedPayload_;
  }

 private:
  // Counts this payload in 'statsContext', if it has stats. 'attemptedConfig'
  // is the configuration compression was attempted with; null when it wasn't.
  void countPayload(
      const PayloadStatsContext* statsContext,
      std::optional<int32_t> levelOverride,
      const CompressionConfig* attemptedConfig,
      DataType dataType,
      size_t uncompressedSize) {
    if (statsContext == nullptr || statsContext->stats == nullptr) {
      return;
    }
    const bool metaInternal = attemptedConfig != nullptr &&
        attemptedConfig->compressionType == CompressionType::MetaInternal;
    countedPayload_ = EncodingStats::Payload{
        .encodingType = statsContext->encodingType,
        .dataType = dataType,
        .compressionType = compressionType_,
        .level = metaInternal
            ? levelOverride.value_or(
                  attemptedConfig->parameters.metaInternal.compressionLevel)
            : 0,
        .fullWidth = std::is_arithmetic_v<T> &&
            dataType != DataType::Undefined &&
            decodedValueWidth(dataType) == sizeof(T),
        .levelOverridden = metaInternal && levelOverride.has_value()};
    statsContext->add(*countedPayload_, uncompressedSize, dataSize_);
  }

  const std::function<void(char*&)> encoder_;

  size_t dataSize_;
  std::optional<std::span<const char>> data_;
  std::optional<Vector<char>> compressed_;
  CompressionType compressionType_;
  std::optional<EncodingStats::Payload> countedPayload_;
};

} // namespace facebook::nimble
