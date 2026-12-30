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

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Types.h"
#include "velox/dwio/nimble/common/Varint.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/compression/CompressionPolicy.h"
#include "velox/dwio/nimble/encodings/VarintV2Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingLayout.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/dwio/nimble/encodings/tests/TestUtils.h"
#include "velox/dwio/nimble/tools/EncodingUtilities.h"

namespace facebook::nimble::test {
namespace {

template <typename T>
auto asBits(T value) {
  using PhysicalType = typename TypeTraits<T>::physicalType;
  PhysicalType bits{};
  std::memcpy(&bits, &value, sizeof(PhysicalType));
  return bits;
}

class VarintV2EncodingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    pool_ = velox::memory::deprecatedAddDefaultLeafMemoryPool();
    buffer_ = std::make_unique<Buffer>(*pool_);
  }

  static std::vector<CompressionType> testCompressionTypes() {
    return {
        CompressionType::Uncompressed,
        CompressionType::Zstd,
#ifndef DISABLE_META_INTERNAL_COMPRESSOR
        CompressionType::MetaInternal,
#endif
    };
  }

  static std::vector<CompressionType> testCompressedTypes() {
    return {
        CompressionType::Zstd,
#ifndef DISABLE_META_INTERNAL_COMPRESSOR
        CompressionType::MetaInternal,
#endif
    };
  }

  // Encodes values through EncodingFactory using a VarintV2-only manual policy.
  template <typename T>
  std::string_view encodeVarintV2(
      std::span<const T> values,
      std::optional<CompressionOptions> compressionOptions,
      const Encoding::Options& options = {}) {
    auto policy = std::make_unique<ManualEncodingSelectionPolicy<T>>(
        std::vector<std::pair<EncodingType, float>>{
            {EncodingType::VarintV2, 1.0f}},
        std::move(compressionOptions),
        std::nullopt);
    return EncodingFactory::encode<T>(
        std::move(policy), values, *buffer_, options);
  }

  // Serializes a raw VarintV2 wire stream directly so decoder tests do not
  // depend on the encoder.
  template <typename T>
  std::string buildWireVarintV2(
      std::span<const T> values,
      CompressionType compression,
      uint8_t flags = 0,
      const Encoding::Options& options = {}) {
    using PhysicalType = typename TypeTraits<T>::physicalType;
    PhysicalType baseValue{0};
    if (!values.empty()) {
      baseValue = asBits(values[0]);
      for (const auto& value : values) {
        baseValue = std::min(baseValue, asBits(value));
      }
    }

    std::string rawPayload;
    rawPayload.resize(values.size() * 10);
    char* payloadPosition = rawPayload.data();
    for (const auto& value : values) {
      const auto delta = static_cast<PhysicalType>(asBits(value) - baseValue);
      varint::writeVarint(delta, &payloadPosition);
    }
    rawPayload.resize(static_cast<size_t>(payloadPosition - rawPayload.data()));

    CompressionType actualCompression = CompressionType::Uncompressed;
    std::string_view wirePayload = rawPayload;
    std::optional<CompressionResult> compressed;
    if (compression != CompressionType::Uncompressed && !rawPayload.empty()) {
      class AlwaysAcceptPolicy final : public CompressionPolicy {
       public:
        explicit AlwaysAcceptPolicy(CompressionType type) : type_{type} {}

        CompressionConfig config() const override {
          CompressionConfig compressionConfig{.compressionType = type_};
          if (type_ == CompressionType::Zstd) {
            compressionConfig.parameters.zstd.compressionLevel = 3;
#ifndef DISABLE_META_INTERNAL_COMPRESSOR
          } else if (type_ == CompressionType::MetaInternal) {
            compressionConfig.parameters.metaInternal.compressionLevel = 9;
            compressionConfig.parameters.metaInternal.decompressionLevel = 2;
#endif
          }
          return compressionConfig;
        }

        bool shouldAccept(CompressionType, uint64_t, uint64_t) const override {
          return true;
        }

       private:
        CompressionType type_;
      };
      AlwaysAcceptPolicy policy{compression};
      compressed = Compression::compress(
          *pool_, rawPayload, DataType::Undefined, /*bitWidth=*/0, policy);
      if (compressed->buffer.has_value()) {
        actualCompression = compression;
        wirePayload = {compressed->buffer->data(), compressed->buffer->size()};
      }
    }

    const auto count = static_cast<uint32_t>(values.size());
    const auto prefixBytes =
        EncodingPrefix::serializedSize(count, options.useVarintRowCount);
    const auto totalBytes =
        prefixBytes + VarintV2Encoding<T>::kHeaderSize + wirePayload.size();
    std::string encoded(totalBytes, '\0');
    char* position = encoded.data();
    EncodingPrefix::serialize(
        EncodingType::VarintV2,
        TypeTraits<T>::dataType,
        count,
        options.useVarintRowCount,
        position);
    encoding::writeChar(static_cast<char>(actualCompression), position);
    encoding::write(flags, position);
    encoding::write(baseValue, position);
    encoding::writeBytes(wirePayload, position);
    return encoded;
  }

  template <typename T>
  void expectDecode(
      std::span<const T> values,
      std::string_view encoded,
      const Encoding::Options& options = {}) {
    auto encoding = EncodingFactory{options}.create(
        *pool_, encoded, [](uint32_t) -> void* { return nullptr; });
    ASSERT_EQ(encoding->encodingType(), EncodingType::VarintV2);
    ASSERT_EQ(encoding->dataType(), TypeTraits<T>::dataType);
    ASSERT_EQ(encoding->rowCount(), values.size());

    Vector<T> output{pool_.get(), values.size()};
    encoding->materialize(static_cast<uint32_t>(values.size()), output.data());
    for (size_t i = 0; i < values.size(); ++i) {
      ASSERT_EQ(asBits(output[i]), asBits(values[i])) << "full row=" << i;
    }

    // Reset + interleaved skip/materialize across bulk and tail boundaries.
    encoding->reset();
    size_t rowOffset = 0;
    size_t step = 1;
    while (rowOffset < values.size()) {
      const auto toSkip = std::min<size_t>(step, values.size() - rowOffset);
      encoding->skip(static_cast<uint32_t>(toSkip));
      rowOffset += toSkip;
      if (rowOffset >= values.size()) {
        break;
      }
      const auto toRead = std::min<size_t>(step + 3, values.size() - rowOffset);
      Vector<T> chunk{pool_.get(), toRead};
      encoding->materialize(static_cast<uint32_t>(toRead), chunk.data());
      for (size_t j = 0; j < toRead; ++j) {
        ASSERT_EQ(asBits(chunk[j]), asBits(values[rowOffset + j]))
            << "partial row=" << (rowOffset + j);
      }
      rowOffset += toRead;
      step = (step * 3) % 17 + 1;
    }
  }

  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::unique_ptr<Buffer> buffer_;
};

TEST_F(VarintV2EncodingTest, decodesAllSupportedNumericTypes) {
  auto runAll = [&](auto tag, std::vector<decltype(tag)> values) {
    using T = decltype(tag);
    SCOPED_TRACE(toString(TypeTraits<T>::dataType));
    for (const bool useVarint : {false, true}) {
      const Encoding::Options options{.useVarintRowCount = useVarint};
      for (const auto compression : testCompressionTypes()) {
        SCOPED_TRACE(toString(compression));
        const auto wire =
            buildWireVarintV2<T>(values, compression, /*flags=*/0, options);
        expectDecode<T>(values, wire, options);
      }
    }
  };

  runAll(
      int32_t{},
      {0,
       -1,
       1,
       -128,
       127,
       -10'000,
       10'000,
       std::numeric_limits<int32_t>::min(),
       std::numeric_limits<int32_t>::max(),
       -42,
       42,
       0,
       -1,
       100,
       -100,
       500});
  runAll(
      uint32_t{},
      {0U,
       1U,
       127U,
       128U,
       65'535U,
       1'000'000U,
       std::numeric_limits<uint32_t>::max(),
       42U,
       42U,
       42U,
       100U,
       200U});
  runAll(
      int64_t{},
      {0,
       -1,
       1,
       -127'951,
       51'433,
       -6'644'531,
       std::numeric_limits<int64_t>::min(),
       std::numeric_limits<int64_t>::max(),
       (int64_t{1} << 60) + 7,
       -2,
       2,
       -3,
       3});
  runAll(
      uint64_t{},
      {0ULL,
       1ULL,
       127ULL,
       128ULL,
       1'000'000'000ULL,
       std::numeric_limits<uint64_t>::max(),
       7ULL,
       8ULL,
       9ULL,
       10ULL});
  runAll(
      float{},
      {0.0f, -0.0f, 1.0f, -1.0f, 3.14159f, -1e10f, 1e10f, 0.0f, -0.0f, 2.5f});
  runAll(
      double{},
      {0.0, -0.0, 1.0, -1.0, 3.14159265358979, -1e100, 1e100, 0.0, -0.0});
}

TEST_F(VarintV2EncodingTest, smallRowCountsAcrossBulkAndTailBoundaries) {
  for (uint32_t count = 0; count <= 20; ++count) {
    SCOPED_TRACE(count);
    std::vector<int64_t> values;
    values.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      values.push_back(
          i % 2 == 0 ? static_cast<int64_t>(i * 100)
                     : -static_cast<int64_t>(i * 100 + 1));
    }
    const auto wire =
        buildWireVarintV2<int64_t>(values, CompressionType::Uncompressed);
    expectDecode<int64_t>(values, wire);
  }
}

TEST_F(VarintV2EncodingTest, capturesLayoutAndPropertiesAcrossCompressions) {
  std::vector<uint64_t> values(5'000);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = 1'000 + (i % 64);
  }
  for (const auto compression : testCompressionTypes()) {
    SCOPED_TRACE(toString(compression));
    const auto wire = buildWireVarintV2<uint64_t>(values, compression);
    expectDecode<uint64_t>(values, wire);

    const auto layout =
        EncodingLayoutCapture::capture(wire, Encoding::Options{});
    EXPECT_EQ(layout.encodingType(), EncodingType::VarintV2);
    EXPECT_EQ(layout.compressionType(), compression);
    EXPECT_EQ(layout.childrenCount(), 0);

    std::string observedCompression;
    tools::traverseEncodings(
        wire,
        [&](EncodingType type,
            DataType,
            uint32_t,
            uint32_t,
            const std::string&,
            const std::unordered_map<
                tools::EncodingPropertyType,
                tools::EncodingProperty>& properties) {
          EXPECT_EQ(type, EncodingType::VarintV2);
          observedCompression =
              properties.at(tools::EncodingPropertyType::Compression).value;
          return true;
        });
    EXPECT_EQ(observedCompression, toString(compression));
  }
}

TEST_F(VarintV2EncodingTest, rebindSwitchesCompressionModes) {
  std::vector<int64_t> first(5'000);
  for (size_t i = 0; i < first.size(); ++i) {
    first[i] = static_cast<int64_t>(i % 500);
  }
  std::vector<int64_t> second(100);
  for (size_t i = 0; i < second.size(); ++i) {
    second[i] = 10'000 + static_cast<int64_t>(i);
  }

  const auto compressedWire =
      buildWireVarintV2<int64_t>(first, CompressionType::Zstd);
  const auto uncompressedWire =
      buildWireVarintV2<int64_t>(second, CompressionType::Uncompressed);

  auto encoding = EncodingFactory().create(
      *pool_, compressedWire, [](uint32_t) -> void* { return nullptr; });
  Vector<int64_t> output{pool_.get(), first.size()};
  encoding->materialize(static_cast<uint32_t>(first.size()), output.data());
  EXPECT_THAT(output, ::testing::ElementsAreArray(first));

  ASSERT_TRUE(encoding->rebind(
      uncompressedWire, [](uint32_t) -> void* { return nullptr; }));
  EXPECT_EQ(encoding->rowCount(), second.size());
  output.resize(second.size());
  encoding->materialize(static_cast<uint32_t>(second.size()), output.data());
  EXPECT_THAT(output, ::testing::ElementsAreArray(second));

  ASSERT_TRUE(encoding->rebind(
      compressedWire, [](uint32_t) -> void* { return nullptr; }));
  EXPECT_EQ(encoding->rowCount(), first.size());
  output.resize(first.size());
  encoding->materialize(static_cast<uint32_t>(first.size()), output.data());
  EXPECT_THAT(output, ::testing::ElementsAreArray(first));
}

TEST_F(VarintV2EncodingTest, rejectsCorruptHeadersAndUnknownFlags) {
  const std::vector<int64_t> values{1, 2, 3, 4, 5};
  const auto wire =
      buildWireVarintV2<int64_t>(values, CompressionType::Uncompressed);
  const auto prefixSize = EncodingPrefix::prefixSize(wire, /*useVarint=*/false);

  // Truncated header.
  {
    const auto truncated = std::string_view{wire}.substr(0, prefixSize + 2);
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory().create(
            *pool_, truncated, [](uint32_t) -> void* { return nullptr; }),
        "VarintV2 header is truncated.");
  }

  // Any unknown flag bit outside kKnownFlags is rejected.
  {
    std::string badFlags{wire};
    badFlags[prefixSize + 1] = static_cast<char>(0x01);
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory().create(
            *pool_, badFlags, [](uint32_t) -> void* { return nullptr; }),
        "Unsupported VarintV2 flags");
  }

  // Truncated payload (trailing continuation bit set).
  {
    std::string badPayload{wire};
    badPayload.back() = static_cast<char>(0x80);
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory().create(
            *pool_, badPayload, [](uint32_t) -> void* { return nullptr; }),
        "VarintV2 payload is truncated.");
  }

  // Payload has enough bytes and a terminating last byte, but fewer than
  // rowCount complete varints due to interior continuation bytes.
  {
    std::string underTerminated{wire};
    const size_t payloadOffset =
        prefixSize + VarintV2Encoding<int64_t>::kHeaderSize;
    for (size_t i = payloadOffset; i + 1 < underTerminated.size(); ++i) {
      underTerminated[i] = static_cast<char>(0x80);
    }
    underTerminated.back() = static_cast<char>(0x01);
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory().create(
            *pool_, underTerminated, [](uint32_t) -> void* { return nullptr; }),
        "Varint skip runs past the end of the encoding.");
  }
}

TEST_F(VarintV2EncodingTest, rejectsOutOfBoundsMaterializeAndSkip) {
  const std::vector<int64_t> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  for (const auto compression :
       {CompressionType::Uncompressed, CompressionType::Zstd}) {
    const auto wire = buildWireVarintV2<int64_t>(values, compression);
    auto encoding = EncodingFactory().create(
        *pool_, wire, [](uint32_t) -> void* { return nullptr; });

    // Requesting far more rows than exist must throw instead of bulk-reading
    // past payloadEnd.
    Vector<int64_t> output{pool_.get(), 100};
    NIMBLE_ASSERT_THROW(
        encoding->materialize(100, output.data()),
        "Requested row count exceeds remaining VarintV2 rows.");

    // Advance partially, then request one row too many via materialize and
    // skip.
    encoding->reset();
    encoding->skip(6);
    NIMBLE_ASSERT_THROW(
        encoding->materialize(5, output.data()),
        "Requested row count exceeds remaining VarintV2 rows.");
    NIMBLE_ASSERT_THROW(
        encoding->skip(5),
        "Requested skip count exceeds remaining VarintV2 rows.");

    // Exact remaining rows still succeed cleanly.
    output.resize(4);
    encoding->materialize(4, output.data());
    EXPECT_THAT(
        output, ::testing::ElementsAreArray(values.begin() + 6, values.end()));
  }
}

TEST_F(VarintV2EncodingTest, encodesAndCompressesAllSupportedTypes) {
  auto runAll = [&](auto tag, std::vector<decltype(tag)> values) {
    using T = decltype(tag);
    SCOPED_TRACE(toString(TypeTraits<T>::dataType));
    for (const bool useVarint : {false, true}) {
      const Encoding::Options options{.useVarintRowCount = useVarint};
      for (const auto compression : testCompressionTypes()) {
        SCOPED_TRACE(toString(compression));
        CompressionOptions compressionOptions{.compressionType = compression};
        if (compression == CompressionType::Zstd) {
          compressionOptions.zstdMinCompressionSize = 0;
#ifndef DISABLE_META_INTERNAL_COMPRESSOR
        } else if (compression == CompressionType::MetaInternal) {
          compressionOptions.internalMinCompressionSize = 0;
#endif
        }
        const auto encoded =
            encodeVarintV2<T>(values, compressionOptions, options);
        expectDecode<T>(values, encoded, options);
      }
    }
  };

  runAll(int32_t{}, {0, -1, 1, -10'000, 10'000, 42, -42, 100, -100});
  runAll(uint32_t{}, {0U, 1U, 127U, 128U, 65'535U, 1'000'000U, 42U});
  runAll(
      int64_t{}, {0, -1, 1, -127'951, 51'433, (int64_t{1} << 60) + 7, -2, 2});
  runAll(
      uint64_t{},
      {0ULL, 1ULL, 127ULL, 128ULL, 1'000'000'000ULL, 7ULL, 8ULL, 9ULL});
  runAll(float{}, {0.0f, -0.0f, 1.0f, -1.0f, 3.14159f, -1e10f, 1e10f});
  runAll(double{}, {0.0, -0.0, 1.0, -1.0, 3.14159265358979, -1e100, 1e100});

  // Empty stream encoded directly via VarintV2Encoding.
  const Vector<int64_t> empty{pool_.get()};
  const auto encodedEmpty = Encoder<VarintV2Encoding<int64_t>>::encode(
      *buffer_, empty, CompressionType::Uncompressed);
  expectDecode<int64_t>(empty, encodedEmpty);
}

TEST_F(VarintV2EncodingTest, compressionShrinksAndReplaysLayout) {
  std::vector<uint64_t> values(20'000);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = 1'000'000 + ((i / 4) % 2'000);
  }

  const auto encodedUncompressed = encodeVarintV2<uint64_t>(
      values,
      CompressionOptions{.compressionType = CompressionType::Uncompressed});
  expectDecode<uint64_t>(values, encodedUncompressed);

  for (const auto compression : testCompressedTypes()) {
    SCOPED_TRACE(toString(compression));
    const auto encodedCompressed = encodeVarintV2<uint64_t>(
        values, CompressionOptions{.compressionType = compression});
    EXPECT_LT(encodedCompressed.size(), encodedUncompressed.size());
    expectDecode<uint64_t>(values, encodedCompressed);

    const auto layout =
        EncodingLayoutCapture::capture(encodedCompressed, Encoding::Options{});
    EXPECT_EQ(layout.encodingType(), EncodingType::VarintV2);
    EXPECT_EQ(layout.compressionType(), compression);

    auto replayPolicy =
        std::make_unique<ReplayedEncodingSelectionPolicy<uint64_t>>(
            layout,
            CompressionOptions{.compressionType = compression},
            [](DataType dataType) {
              return ManualEncodingSelectionPolicyFactory{}.createPolicy(
                  dataType);
            });
    const auto replayed = EncodingFactory::encode<uint64_t>(
        std::move(replayPolicy), values, *buffer_);
    EXPECT_EQ(EncodingPrefix::encodingType(replayed), EncodingType::VarintV2);
    EXPECT_EQ(
        EncodingLayoutCapture::capture(replayed, Encoding::Options{})
            .compressionType(),
        compression);
    expectDecode<uint64_t>(values, replayed);
  }
}

} // namespace
} // namespace facebook::nimble::test
