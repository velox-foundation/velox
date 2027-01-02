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

#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoder.h"

#include <cuda_runtime.h> // @manual
#include <fmt/format.h>
#include <gflags/gflags.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <barrier>
#include <functional>
#include <thread>

#include "velox/common/base/VeloxException.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/serializer/Serializer.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/experimental/wave/dwio/decode/ReaderKernel.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

DECLARE_bool(blob_device_parse);
DECLARE_bool(blob_device_parse_check);

namespace facebook::velox::wave {
namespace {

class NimbleBlobDecoderTest : public testing::Test,
                              public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // Serializes 'row' into one Nimble serializer batch and returns it with the
  // stream offset of each top level column.
  std::pair<std::string, std::vector<int32_t>> serialize(
      const RowVectorPtr& row) {
    const auto type = asRowType(row->type());
    nimble::Serializer serializer({}, type, pool());
    std::string batch;
    serializer.serialize(row, nimble::OrderedRanges::of(0, row->size()), batch);
    const auto schema = nimble::SchemaReader::getSchema(
        serializer.schemaBuilder().schemaNodes());
    std::vector<int32_t> offsets;
    offsets.reserve(type->size());
    for (auto i = 0; i < type->size(); ++i) {
      offsets.push_back(
          static_cast<int32_t>(schema->asRow()
                                   .childAt(i)
                                   ->asScalar()
                                   .scalarDescriptor()
                                   .offset()));
    }
    return {std::move(batch), std::move(offsets)};
  }

  // Makes the arenas and the stream. Returns false if there is no GPU.
  bool initializeDevice() {
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      return false;
    }
    deviceArena_ =
        std::make_unique<GpuArena>(1 << 26, getDeviceAllocator(getDevice()));
    pinnedArena_ =
        std::make_unique<GpuArena>(1 << 26, getHostAllocator(getDevice()));
    resultArena_ =
        std::make_unique<GpuArena>(1 << 26, getAllocator(getDevice()));
    stream_ = std::make_unique<Stream>();
    return true;
  }

  template <typename T>
  std::vector<T> toHost(const WaveBufferPtr& buffer, int32_t size) {
    stream_->wait();
    const auto* values = buffer->as<T>();
    return std::vector<T>(values, values + size);
  }

  std::unique_ptr<GpuArena> deviceArena_;
  std::unique_ptr<GpuArena> pinnedArena_;
  std::unique_ptr<GpuArena> resultArena_;
  std::unique_ptr<Stream> stream_;
};

TEST_F(NimbleBlobDecoderTest, ranges) {
  if (!initializeDevice()) {
    GTEST_SKIP() << "No CUDA detected, skipping GPU test";
  }

  constexpr int32_t kNumRows = 5'000;
  std::vector<int64_t> longs(kNumRows);
  std::vector<int32_t> ints(kNumRows);
  for (auto i = 0; i < kNumRows; ++i) {
    longs[i] = i * 1'000'003LL;
    ints[i] = i % 77;
  }
  const auto [batch, offsets] = serialize(makeRowVector(
      {"a", "b"},
      {makeFlatVector<int64_t>(longs), makeFlatVector<int32_t>(ints)}));
  nimble::serde::StreamDataParser parser(pool());
  std::vector<std::string_view> streams;
  EXPECT_EQ(splitSerializedStreams(batch, parser, streams), kNumRows);

  NimbleBlobDecoder decoder(*pool(), *deviceArena_, *pinnedArena_);
  const auto longsIndex = decoder.stage(streams[offsets[0]]);
  const auto intsIndex = decoder.stage(streams[offsets[1]]);
  int64_t unused;
  VELOX_ASSERT_THROW(
      decoder.add(longsIndex, 0, 1, TypeKind::BIGINT, &unused),
      "Call toDevice() before add()");
  decoder.toDevice(*stream_);
  EXPECT_EQ(decoder.numRows(longsIndex), kNumRows);

  // The streams on the device do not change.
  VELOX_ASSERT_THROW(
      decoder.stage(streams[offsets[0]]), "Call stage() before toDevice()");
  VELOX_ASSERT_THROW(
      decoder.toDevice(*stream_), "toDevice() must be called only once");

  // Ranges and streams that do not exist are errors on the host.
  VELOX_ASSERT_THROW(
      decoder.add(2, 0, 1, TypeKind::BIGINT, &unused), "(2 vs. 2)");
  VELOX_ASSERT_THROW(
      decoder.add(longsIndex, kNumRows - 1, 2, TypeKind::BIGINT, &unused),
      "(5001 vs. 5000)");
  VELOX_ASSERT_THROW(
      decoder.add(longsIndex, -1, 1, TypeKind::BIGINT, &unused), "(-1 vs. 0)");

  // All of 'a' and a range of 'b' in one launch.
  auto allLongs = resultArena_->allocate<int64_t>(kNumRows);
  auto someInts = resultArena_->allocate<int32_t>(2'500);
  decoder.add(
      longsIndex, 0, kNumRows, TypeKind::BIGINT, allLongs->as<int64_t>());
  decoder.add(
      intsIndex, 1'000, 2'500, TypeKind::INTEGER, someInts->as<int32_t>());
  decoder.launch(*stream_);
  EXPECT_EQ(toHost<int64_t>(allLongs, kNumRows), longs);
  EXPECT_EQ(
      toHost<int32_t>(someInts, 2'500),
      std::vector<int32_t>(ints.begin() + 1'000, ints.begin() + 3'500));

  // A second launch on the same staged streams.
  auto lastLong = resultArena_->allocate<int64_t>(1);
  decoder.add(
      longsIndex, kNumRows - 1, 1, TypeKind::BIGINT, lastLong->as<int64_t>());
  decoder.launch(*stream_);
  EXPECT_EQ(toHost<int64_t>(lastLong, 1), std::vector<int64_t>{longs.back()});
}

TEST_F(NimbleBlobDecoderTest, destroyBeforeStreamIsDone) {
  if (!initializeDevice()) {
    GTEST_SKIP() << "No CUDA detected, skipping GPU test";
  }
  const auto [batch, offsets] =
      serialize(makeRowVector({"a"}, {makeFlatVector<int64_t>({1, 2, 3})}));
  nimble::serde::StreamDataParser parser(pool());
  std::vector<std::string_view> streams;
  splitSerializedStreams(batch, parser, streams);
  auto result = resultArena_->allocate<int64_t>(3);
  // Copies that take much longer than the calls that follow.
  constexpr int32_t kNumBytes = 32 << 20;
  auto host = pinnedArena_->allocateBytes(kNumBytes);
  auto device = deviceArena_->allocateBytes(kNumBytes);
  Event copiesDone;
  // The first launch loads the kernels.
  for (const bool isWarmup : {true, false}) {
    NimbleBlobDecoder decoder(*pool(), *deviceArena_, *pinnedArena_);
    const auto index = decoder.stage(streams[offsets[0]]);
    decoder.toDevice(*stream_);
    if (!isWarmup) {
      // toDevice() waits if the device parses the streams.
      for (auto i = 0; i < 100; ++i) {
        stream_->hostToDeviceAsync(
            device->as<char>(), host->as<char>(), kNumBytes);
      }
      copiesDone.record(*stream_);
    }
    decoder.add(index, 0, 3, TypeKind::BIGINT, result->as<int64_t>());
    decoder.launch(*stream_);
    if (isWarmup) {
      stream_->wait();
    } else {
      EXPECT_FALSE(copiesDone.query());
    }
  }
  // The buffers of the decoder are free, so the work that used them, which is
  // after the copies, must be done.
  EXPECT_TRUE(copiesDone.query());
  EXPECT_EQ(toHost<int64_t>(result, 3), (std::vector<int64_t>{1, 2, 3}));
}

// Columns whose values make the serializer choose different encodings: the
// device parses each stream into the same nodes as the host and the values
// decode correctly.
TEST_F(NimbleBlobDecoderTest, deviceParse) {
  if (int device; cudaGetDevice(&device) != cudaSuccess) {
    GTEST_SKIP() << "No CUDA detected, skipping GPU test";
  }
  gflags::FlagSaver flagSaver;
  FLAGS_blob_device_parse = true;
  FLAGS_blob_device_parse_check = true;
  deviceArena_ =
      std::make_unique<GpuArena>(1 << 26, getDeviceAllocator(getDevice()));
  pinnedArena_ =
      std::make_unique<GpuArena>(1 << 26, getHostAllocator(getDevice()));
  resultArena_ = std::make_unique<GpuArena>(1 << 26, getAllocator(getDevice()));
  stream_ = std::make_unique<Stream>();

  constexpr int32_t kNumRows = 5'000;
  const std::vector<std::function<int64_t(int32_t)>> patterns = {
      [](auto) { return 7; },
      [](auto row) { return row % 97 == 0 ? row : 0; },
      [](auto row) { return row / 50; },
      [](auto row) { return (row % 5) * 1'000'000'000'000LL; },
      [](auto row) { return row; },
      [](auto row) { return (row * 7'919LL) % 1'000; },
      [](auto row) { return row * 1'000'003LL; },
      [](auto row) { return (row / 300) * 1'000'000'007LL + row % 3; },
  };
  std::vector<VectorPtr> columns;
  std::vector<std::string> names;
  std::vector<std::vector<int64_t>> expected;
  for (auto i = 0; i < patterns.size(); ++i) {
    auto& values = expected.emplace_back(kNumRows);
    for (auto row = 0; row < kNumRows; ++row) {
      values[row] = patterns[i](row);
    }
    columns.push_back(makeFlatVector<int64_t>(values));
    names.push_back(fmt::format("c{}", i));
  }
  const auto [batch, offsets] = serialize(makeRowVector(names, columns));
  nimble::serde::StreamDataParser parser(pool());
  std::vector<std::string_view> streams;
  ASSERT_EQ(splitSerializedStreams(batch, parser, streams), kNumRows);

  const auto before = NimbleBlobDecoder::stats();
  NimbleBlobDecoder decoder(*pool(), *deviceArena_, *pinnedArena_);
  std::vector<int32_t> indices;
  for (auto offset : offsets) {
    indices.push_back(decoder.stage(streams[offset]));
  }
  decoder.toDevice(*stream_);
  const auto after = NimbleBlobDecoder::stats();
  EXPECT_EQ(
      after.deviceParsedStreams - before.deviceParsedStreams, patterns.size());
  EXPECT_EQ(after.deviceParseFallbacks, before.deviceParseFallbacks);

  std::vector<WaveBufferPtr> results;
  for (auto i = 0; i < indices.size(); ++i) {
    EXPECT_EQ(decoder.numRows(indices[i]), kNumRows);
    results.push_back(resultArena_->allocate<int64_t>(kNumRows));
    decoder.add(
        indices[i],
        0,
        kNumRows,
        TypeKind::BIGINT,
        results.back()->as<int64_t>());
  }
  decoder.launch(*stream_);
  for (auto i = 0; i < results.size(); ++i) {
    EXPECT_EQ(toHost<int64_t>(results[i], kNumRows), expected[i]) << i;
  }
}

// Decoders that launch different signatures at the same time all add to the
// signatures of the process.
TEST_F(NimbleBlobDecoderTest, concurrentSignatures) {
  if (!initializeDevice()) {
    GTEST_SKIP() << "No CUDA detected, skipping GPU test";
  }

  const auto [batch, offsets] =
      serialize(makeRowVector({"a"}, {makeFlatVector<int64_t>({1, 2, 3})}));
  nimble::serde::StreamDataParser parser(pool());
  std::vector<std::string_view> streams;
  splitSerializedStreams(batch, parser, streams);

  // The result type is part of the signature.
  const std::vector<TypeKind> kinds = {TypeKind::BIGINT, TypeKind::INTEGER};
  auto result = resultArena_->allocate<int64_t>(3 * kinds.size());
  std::vector<std::unique_ptr<NimbleBlobDecoder>> decoders;
  std::vector<DecodeSignature> signatures;
  for (size_t i = 0; i < kinds.size(); ++i) {
    auto& decoder = decoders.emplace_back(
        std::make_unique<NimbleBlobDecoder>(
            *pool(), *deviceArena_, *pinnedArena_));
    const auto index = decoder->stage(streams[offsets[0]]);
    decoder->toDevice(*stream_);
    decoder->add(index, 0, 3, kinds[i], result->as<int64_t>() + 3 * i);
    decoder->addSignatures(signatures);
  }
  ASSERT_GE(signatures.size(), kinds.size());

  std::barrier start(static_cast<std::ptrdiff_t>(kinds.size()));
  std::vector<std::thread> threads;
  for (auto& decoder : decoders) {
    threads.emplace_back([&start, &decoder]() {
      Stream stream;
      start.arrive_and_wait();
      decoder->launch(stream);
      stream.wait();
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_THAT(
      NimbleBlobDecoder::knownSignatures(), testing::IsSupersetOf(signatures));
}

TEST_F(NimbleBlobDecoderTest, splitCompressedBatch) {
  constexpr int32_t kNumRows = 1'024;
  const auto row = makeRowVector(
      {"value"}, {makeFlatVector<int64_t>(std::vector<int64_t>(kNumRows, 17))});
  const auto serializeBlob = [&](nimble::CompressionType compressionType) {
    nimble::SerializerOptions options;
    options.version = nimble::SerializationVersion::kBlob;
    options.blobCompressionOptions.compressionType = compressionType;
    nimble::Serializer serializer(options, row->type(), pool());
    std::string batch;
    serializer.serialize(row, nimble::OrderedRanges::of(0, kNumRows), batch);
    return batch;
  };

  const auto compressedBatch = serializeBlob(nimble::CompressionType::Lz4);
  const auto uncompressedBatch =
      serializeBlob(nimble::CompressionType::Uncompressed);
  ASSERT_LT(compressedBatch.size(), uncompressedBatch.size());

  // The compressed views borrow from their parser, so each batch has its own.
  nimble::serde::StreamDataParser compressedParser(pool());
  nimble::serde::StreamDataParser uncompressedParser(pool());
  std::vector<std::string_view> compressedStreams;
  std::vector<std::string_view> uncompressedStreams;
  ASSERT_EQ(
      splitSerializedStreams(
          compressedBatch, compressedParser, compressedStreams),
      kNumRows);
  ASSERT_EQ(
      splitSerializedStreams(
          uncompressedBatch, uncompressedParser, uncompressedStreams),
      kNumRows);
  ASSERT_FALSE(compressedStreams.empty());
  EXPECT_EQ(compressedStreams, uncompressedStreams);
}

TEST_F(NimbleBlobDecoderTest, singleValue) {
  constexpr int64_t kLargeValue = (1LL << 40) + 17;
  const auto [batch, offsets] = serialize(makeRowVector(
      {"a", "b"},
      {makeFlatVector<int32_t>({17}), makeFlatVector<int64_t>({kLargeValue})}));
  nimble::serde::StreamDataParser parser(pool());
  std::vector<std::string_view> streams;
  EXPECT_EQ(splitSerializedStreams(batch, parser, streams), 1);
  EXPECT_EQ(decodeSingleValue(streams[offsets[0]], *pool()), 17);
  EXPECT_EQ(decodeSingleValue(streams[offsets[1]], *pool()), kLargeValue);
  EXPECT_EQ(decodeSingleValue({}, *pool()), 0);

  // Negative values of all widths.
  const auto [negative, negativeOffsets] = serialize(makeRowVector(
      {"a", "b", "c", "d"},
      {makeFlatVector<int32_t>({-1}),
       makeFlatVector<int64_t>({-1}),
       makeFlatVector<int16_t>({-1}),
       makeFlatVector<int8_t>({-1})}));
  nimble::serde::StreamDataParser negativeParser(pool());
  EXPECT_EQ(splitSerializedStreams(negative, negativeParser, streams), 1);
  for (const auto offset : negativeOffsets) {
    EXPECT_EQ(decodeSingleValue(streams[offset], *pool()), -1);
  }

  // Other types and row counts go through the Encoding.
  const auto [other, otherOffsets] = serialize(makeRowVector(
      {"a", "b"},
      {makeFlatVector<int16_t>({12, 12}), makeFlatVector<int32_t>({7, 7})}));
  nimble::serde::StreamDataParser otherParser(pool());
  EXPECT_EQ(splitSerializedStreams(other, otherParser, streams), 2);
  VELOX_ASSERT_THROW(
      decodeSingleValue(streams[otherOffsets[0]], *pool()), "(2 vs. 1)");
  VELOX_ASSERT_THROW(
      decodeSingleValue(streams[otherOffsets[1]], *pool()), "(2 vs. 1)");

  // Values that are not integers do not fit the result.
  const auto [strings, stringsOffsets] = serialize(makeRowVector(
      {"a", "b"},
      {makeFlatVector<std::string>({"a string that is not inline"}),
       makeFlatVector<double>({1.5})}));
  nimble::serde::StreamDataParser stringsParser(pool());
  EXPECT_EQ(splitSerializedStreams(strings, stringsParser, streams), 1);
  for (const auto offset : stringsOffsets) {
    VELOX_ASSERT_THROW(
        decodeSingleValue(streams[offset], *pool()),
        "Nimble stream of a single value must have integers");
  }
}

} // namespace
} // namespace facebook::velox::wave
