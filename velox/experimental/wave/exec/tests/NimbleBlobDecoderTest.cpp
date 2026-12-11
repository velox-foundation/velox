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
#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/serializer/Serializer.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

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
  if (int device; cudaGetDevice(&device) != cudaSuccess) {
    GTEST_SKIP() << "No CUDA detected, skipping GPU test";
  }
  deviceArena_ =
      std::make_unique<GpuArena>(1 << 26, getDeviceAllocator(getDevice()));
  pinnedArena_ =
      std::make_unique<GpuArena>(1 << 26, getHostAllocator(getDevice()));
  resultArena_ = std::make_unique<GpuArena>(1 << 26, getAllocator(getDevice()));
  stream_ = std::make_unique<Stream>();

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
  EXPECT_EQ(decoder.numRows(longsIndex), kNumRows);
  decoder.toDevice(*stream_);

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
}

} // namespace
} // namespace facebook::velox::wave
