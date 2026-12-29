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
#include "velox/dwio/nimble/common/Zigzag.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/compression/Compression.h"
#include "velox/dwio/nimble/compression/CompressionPolicy.h"
#include "velox/dwio/nimble/encodings/VarintEncoding.h"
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
    const bool useZigZag = (flags & VarintV2Encoding<T>::kFlagZigZag) != 0;
    PhysicalType baseValue{0};
    if (!useZigZag && !values.empty()) {
      baseValue = asBits(values[0]);
      for (const auto& value : values) {
        baseValue = std::min(baseValue, asBits(value));
      }
    }

    std::string rawPayload;
    rawPayload.resize(values.size() * 10);
    char* payloadPosition = rawPayload.data();
    for (const auto& value : values) {
      PhysicalType encodedValue;
      if (useZigZag) {
        if constexpr (sizeof(PhysicalType) == 4) {
          encodedValue =
              zigzag::zigzagEncode32(static_cast<int32_t>(asBits(value)));
        } else {
          encodedValue =
              zigzag::zigzagEncode64(static_cast<int64_t>(asBits(value)));
        }
      } else {
        encodedValue = static_cast<PhysicalType>(asBits(value) - baseValue);
      }
      varint::writeVarint(encodedValue, &payloadPosition);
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
        for (const uint8_t flags :
             {uint8_t{0}, VarintV2Encoding<T>::kFlagZigZag}) {
          SCOPED_TRACE(static_cast<uint32_t>(flags));
          const auto wire =
              buildWireVarintV2<T>(values, compression, flags, options);
          expectDecode<T>(values, wire, options);
        }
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
    badFlags[prefixSize + 1] = static_cast<char>(0x02);
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory().create(
            *pool_, badFlags, [](uint32_t) -> void* { return nullptr; }),
        "Unsupported VarintV2 flags");
    NIMBLE_ASSERT_FILE_THROW(
        EncodingFactory::slice(badFlags, 0, 2, *buffer_),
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

TEST_F(VarintV2EncodingTest, zigzagSelectionAndCompressionOnMixedSignedStream) {
  constexpr size_t kRows = 20'000;
  std::vector<int64_t> values;
  values.reserve(kRows);
  for (size_t i = 0; i < kRows; ++i) {
    const int64_t repeatId = static_cast<int64_t>((i / 4) % 4'000);
    const size_t bucket = i % 10;
    if (bucket < 2) {
      values.push_back(-(10'000 + repeatId));
    } else if (bucket == 9) {
      values.push_back((int64_t{1} << 60) + repeatId);
    } else {
      values.push_back(repeatId);
    }
  }

  const auto encodedV1 = Encoder<VarintEncoding<int64_t>>::encode(
      *buffer_, Vector<int64_t>{pool_.get(), values.begin(), values.end()});
  const auto encodedV2Uncompressed = encodeVarintV2<int64_t>(
      values,
      CompressionOptions{.compressionType = CompressionType::Uncompressed});
  const auto prefixSize =
      EncodingPrefix::prefixSize(encodedV2Uncompressed, /*useVarint=*/false);
  EXPECT_EQ(
      static_cast<uint8_t>(encodedV2Uncompressed[prefixSize + 1]),
      VarintV2Encoding<int64_t>::kFlagZigZag);
  EXPECT_LT(encodedV2Uncompressed.size(), encodedV1.size());
  expectDecode<int64_t>(values, encodedV2Uncompressed);

  for (const auto compression : testCompressedTypes()) {
    const auto encodedV2Compressed = encodeVarintV2<int64_t>(
        values, CompressionOptions{.compressionType = compression});
    EXPECT_LT(encodedV2Compressed.size(), encodedV2Uncompressed.size());
    expectDecode<int64_t>(values, encodedV2Compressed);
  }
}

TEST_F(VarintV2EncodingTest, zigzagSelectionOnNestedPhysicalUnsignedStreams) {
  // Nullable, Dictionary, MainlyConstant, and RLE forward signed columns as
  // physical uint32_t/uint64_t streams. Verify ZigZag activates on them too.
  std::vector<uint32_t> mixed32(1'000);
  std::vector<uint64_t> mixed64(1'000);
  for (size_t i = 0; i < mixed32.size(); ++i) {
    const int32_t signed32 = (i % 3 == 0) ? -static_cast<int32_t>(i % 200)
                                          : static_cast<int32_t>(i % 200);
    const int64_t signed64 = (i % 3 == 0) ? -static_cast<int64_t>(i % 200)
                                          : static_cast<int64_t>(i % 200);
    mixed32[i] = static_cast<uint32_t>(signed32);
    mixed64[i] = static_cast<uint64_t>(signed64);
  }

  const auto encoded32 = encodeVarintV2<uint32_t>(
      mixed32,
      CompressionOptions{.compressionType = CompressionType::Uncompressed});
  const auto prefix32 = EncodingPrefix::prefixSize(encoded32, false);
  EXPECT_EQ(
      static_cast<uint8_t>(encoded32[prefix32 + 1]),
      VarintV2Encoding<uint32_t>::kFlagZigZag);
  expectDecode<uint32_t>(mixed32, encoded32);

  const auto encoded64 = encodeVarintV2<uint64_t>(
      mixed64,
      CompressionOptions{.compressionType = CompressionType::Uncompressed});
  const auto prefix64 = EncodingPrefix::prefixSize(encoded64, false);
  EXPECT_EQ(
      static_cast<uint8_t>(encoded64[prefix64 + 1]),
      VarintV2Encoding<uint64_t>::kFlagZigZag);
  expectDecode<uint64_t>(mixed64, encoded64);
}

TEST_F(VarintV2EncodingTest, nonNegativeAndAllNegativeSkipZigZag) {
  std::vector<int64_t> positive(200);
  for (size_t i = 0; i < positive.size(); ++i) {
    positive[i] = 1'000'000'000 + static_cast<int64_t>(i % 50);
  }
  const auto encodedPositive = encodeVarintV2<int64_t>(positive, std::nullopt);
  const auto positivePrefixSize =
      EncodingPrefix::prefixSize(encodedPositive, /*useVarint=*/false);
  EXPECT_EQ(static_cast<uint8_t>(encodedPositive[positivePrefixSize + 1]), 0);
  expectDecode<int64_t>(positive, encodedPositive);

  std::vector<int64_t> allNegative(200);
  for (size_t i = 0; i < allNegative.size(); ++i) {
    allNegative[i] = -1'000'000'000 + static_cast<int64_t>(i % 50);
  }
  const auto encodedNegative =
      encodeVarintV2<int64_t>(allNegative, std::nullopt);
  const auto negativePrefixSize =
      EncodingPrefix::prefixSize(encodedNegative, /*useVarint=*/false);
  EXPECT_EQ(static_cast<uint8_t>(encodedNegative[negativePrefixSize + 1]), 0);
  expectDecode<int64_t>(allNegative, encodedNegative);
}

TEST_F(VarintV2EncodingTest, rebindSwitchesZigZagAndNonZigZagModes) {
  std::vector<int64_t> mixed(5'000);
  for (size_t i = 0; i < mixed.size(); ++i) {
    mixed[i] = (i % 3 == 0) ? -static_cast<int64_t>(i % 500)
                            : static_cast<int64_t>(i % 500);
  }
  std::vector<int64_t> positive(100);
  for (size_t i = 0; i < positive.size(); ++i) {
    positive[i] = 10'000 + static_cast<int64_t>(i);
  }

  const auto encodedCompressedZigZag = encodeVarintV2<int64_t>(
      mixed, CompressionOptions{.compressionType = CompressionType::Zstd});
  const auto encodedUncompressedPositive =
      encodeVarintV2<int64_t>(positive, std::nullopt);

  auto encoding = EncodingFactory().create(
      *pool_, encodedCompressedZigZag, [](uint32_t) -> void* {
        return nullptr;
      });
  Vector<int64_t> output{pool_.get(), mixed.size()};
  encoding->materialize(static_cast<uint32_t>(mixed.size()), output.data());
  EXPECT_THAT(output, ::testing::ElementsAreArray(mixed));

  ASSERT_TRUE(encoding->rebind(
      encodedUncompressedPositive, [](uint32_t) -> void* { return nullptr; }));
  output.resize(positive.size());
  encoding->materialize(static_cast<uint32_t>(positive.size()), output.data());
  EXPECT_THAT(output, ::testing::ElementsAreArray(positive));
}

TEST_F(VarintV2EncodingTest, estimateSizeReflectsZigZagForMixedSigned) {
  std::vector<int64_t> values(1'000);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] =
        (i % 5 == 0) ? -static_cast<int64_t>(i) : static_cast<int64_t>(i);
  }
  const std::span<const uint64_t> physicalValues{
      reinterpret_cast<const uint64_t*>(values.data()), values.size()};
  const auto statistics = Statistics<uint64_t>::create(physicalValues);
  const auto varintV1Estimate =
      VarintEncoding<uint64_t>::estimateSize(statistics);
  const auto varintV2Estimate =
      VarintV2Encoding<int64_t>::estimateSize(physicalValues, statistics);
  EXPECT_LT(varintV2Estimate, varintV1Estimate);
}

TEST_F(VarintV2EncodingTest, sliceAllSupportedTypesAndModes) {
  auto verifySlice = [&](auto tag, const std::vector<decltype(tag)>& values) {
    using T = decltype(tag);
    SCOPED_TRACE(toString(TypeTraits<T>::dataType));
    for (const bool useVarint : {false, true}) {
      const Encoding::Options options{.useVarintRowCount = useVarint};
      for (const auto compression :
           {CompressionType::Uncompressed, CompressionType::Zstd}) {
        SCOPED_TRACE(toString(compression));
        const auto encoded = encodeVarintV2<T>(
            values,
            CompressionOptions{
                .compressionType = compression, .zstdMinCompressionSize = 0},
            options);
        const uint32_t totalRows = static_cast<uint32_t>(values.size());
        for (const auto [offset, length] :
             std::vector<std::pair<uint32_t, uint32_t>>{
                 {0, 1},
                 {0, totalRows},
                 {1, totalRows - 2},
                 {totalRows / 2, 15},
                 {totalRows - 10, 10}}) {
          const auto sliced = EncodingFactory::slice(
              encoded, offset, length, *buffer_, options);
          auto encoding = EncodingFactory{options}.create(
              *pool_, sliced, [](uint32_t) -> void* { return nullptr; });
          EXPECT_EQ(encoding->encodingType(), EncodingType::VarintV2);
          EXPECT_EQ(encoding->rowCount(), length);
          Vector<T> output{pool_.get(), length};
          encoding->materialize(length, output.data());
          for (uint32_t i = 0; i < length; ++i) {
            ASSERT_EQ(asBits(output[i]), asBits(values[offset + i]))
                << "offset=" << offset << " i=" << i;
          }
        }
      }
    }
  };

  constexpr size_t kNumRows = 2'000;
  std::vector<int32_t> int32Values(kNumRows);
  std::vector<uint32_t> uint32Values(kNumRows);
  std::vector<int64_t> int64Values(kNumRows);
  std::vector<uint64_t> uint64Values(kNumRows);
  std::vector<float> floatValues(kNumRows);
  std::vector<double> doubleValues(kNumRows);
  for (size_t i = 0; i < kNumRows; ++i) {
    const int64_t signedSample = (i % 4 == 0) ? -static_cast<int64_t>(i % 300)
                                              : static_cast<int64_t>(i % 300);
    int32Values[i] = static_cast<int32_t>(signedSample);
    uint32Values[i] = 1'000U + static_cast<uint32_t>(i % 500);
    int64Values[i] = signedSample;
    uint64Values[i] = 1'000'000ULL + static_cast<uint64_t>(i % 500);
    floatValues[i] = (i % 11 == 0) ? -0.0f : static_cast<float>(signedSample);
    doubleValues[i] = (i % 11 == 0) ? -0.0 : static_cast<double>(signedSample);
  }

  verifySlice(int32_t{}, int32Values);
  verifySlice(uint32_t{}, uint32Values);
  verifySlice(int64_t{}, int64Values);
  verifySlice(uint64_t{}, uint64Values);
  verifySlice(float{}, floatValues);
  verifySlice(double{}, doubleValues);
}

} // namespace
} // namespace facebook::nimble::test
