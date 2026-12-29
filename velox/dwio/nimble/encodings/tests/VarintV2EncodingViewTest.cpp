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

#include "velox/dwio/nimble/encodings/tests/EncodingViewTestUtils.h"

#include <limits>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "velox/buffer/BufferPool.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/VarintV2Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrimitives.h"

using namespace facebook;

using VarintV2EncodingViewTest = nimble::test::EncodingViewTest;

TEST_P(VarintV2EncodingViewTest, readsVarintV2Encoding) {
  expectReads<nimble::VarintV2Encoding<uint32_t>>(
      makeVector<uint32_t>({1'000, 1'000'000, 5, 70'000, 1'000, 300'000'000}),
      {5, 0, 3, 3, 1, 2});
  expectReads<nimble::VarintV2Encoding<int32_t>>(
      makeVector<int32_t>({-100, 1'000'000, -5, 70'000, 0, 300'000'000}),
      {5, 0, 3, 3, 1, 2});
  expectReads<nimble::VarintV2Encoding<uint64_t>>(
      makeVector<uint64_t>(
          {1'000, 1'000'000'000'000, 5, 70'000, 1'000, 9'000'000'000'000'000}),
      {5, 0, 3, 3, 1, 2});
  expectReads<nimble::VarintV2Encoding<int64_t>>(
      makeVector<int64_t>(
          {std::numeric_limits<int64_t>::min(),
           std::numeric_limits<int64_t>::max(),
           -5,
           70'000,
           0,
           -1'000}),
      {5, 0, 3, 3, 1, 2});
  expectReads<nimble::VarintV2Encoding<float>>(
      makeVector<float>({-0.0f, 0.0f, 1.5f, -42.25f, 1024.0f}),
      {4, 0, 2, 2, 1, 3});
  expectReads<nimble::VarintV2Encoding<double>>(
      makeVector<double>({-0.0, 0.0, 1.25, -42.5, 1024.125}),
      {4, 0, 2, 2, 1, 3});

  // Empty stream exercises zero-row bind, empty range, and empty indexed reads.
  expectReads<nimble::VarintV2Encoding<uint32_t>>(makeVector<uint32_t>({}), {});
}

TEST_P(VarintV2EncodingViewTest, readsInternallyCompressedAndZigZagStreams) {
  nimble::Vector<int64_t> signedValues{pool_.get()};
  signedValues.resize(kConcurrentRows);
  for (size_t i = 0; i < signedValues.size(); ++i) {
    if (i == 0) {
      signedValues[i] = std::numeric_limits<int64_t>::min();
    } else if (i == 1) {
      signedValues[i] = std::numeric_limits<int64_t>::max();
    } else {
      signedValues[i] = (i % 3 == 0) ? -static_cast<int64_t>(i * 7)
                                     : static_cast<int64_t>(i * 5);
    }
  }
  const auto unsignedValues = randomNarrowUnsigned<uint32_t>(/*seed=*/41);
  const auto positions = randomizedPositions(/*seed=*/42);

  for (const auto compressionType : {
           nimble::CompressionType::Uncompressed,
           nimble::CompressionType::Zstd,
#ifndef DISABLE_META_INTERNAL_COMPRESSOR
           nimble::CompressionType::MetaInternal,
#endif
       }) {
    SCOPED_TRACE(nimble::toString(compressionType));
    expectReads<nimble::VarintV2Encoding<int64_t>>(
        signedValues, positions, {}, compressionType);
    expectReads<nimble::VarintV2Encoding<uint32_t>>(
        unsignedValues, positions, {}, compressionType);

    // Exercises the single-index scatter fast path, dense tail-only scatter
    // reads, and sparse wide-span scatter reads (skipping gaps with SWAR
    // bulkVarintSkip instead of decoding the full span).
    expectReads<nimble::VarintV2Encoding<int64_t>>(
        signedValues, {500}, {}, compressionType);
    expectReads<nimble::VarintV2Encoding<int64_t>>(
        signedValues, {500, 500}, {}, compressionType);
    expectReads<nimble::VarintV2Encoding<int64_t>>(
        signedValues, {1'023, 1'020, 1'022, 1'020}, {}, compressionType);
    expectReads<nimble::VarintV2Encoding<int64_t>>(
        signedValues, {1'023, 0, 512, 1'023, 0}, {}, compressionType);
  }
}

TEST_P(VarintV2EncodingViewTest, readAtSparseWideSpan) {
  constexpr size_t kRowCount{100'000};
  nimble::Vector<int64_t> values{pool_.get(), kRowCount};
  for (size_t i{0}; i < kRowCount; ++i) {
    values[i] = (i % 5 == 0) ? -static_cast<int64_t>(i * 3)
                             : static_cast<int64_t>(i * 2);
  }
  expectReads<nimble::VarintV2Encoding<int64_t>>(
      values,
      {99'999, 0, 50'000, 99'999, 0, 17, 83'211},
      {},
      nimble::CompressionType::Zstd);
}

TEST_P(VarintV2EncodingViewTest, readAtRejectsOutOfRangeIndex) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto serialized =
      nimble::test::Encoder<nimble::VarintV2Encoding<uint32_t>>::encode(
          *buffer_,
          makeVector<uint32_t>({10, 300, 70'000}),
          nimble::CompressionType::Uncompressed,
          options);
  auto view = nimble::createEncodingView(serialized, pool_.get(), options);
  const std::vector<uint32_t> indices{2, 3};
  std::vector<uint32_t> output(indices.size());
  NIMBLE_ASSERT_THROW(
      view->readAt(std::span<const uint32_t>{indices}, output.data()),
      "Read index out of range");
}

TEST_P(VarintV2EncodingViewTest, rebindsVarintV2Views) {
  const std::vector<nimble::Vector<int32_t>> valueSets{
      makeVector<int32_t>({-10, 0, 10, -20, 20}),
      makeVector<int32_t>({1'000, 1'001, 1'002}),
      makeVector<int32_t>({}),
      makeVector<int32_t>({-1'000'000, 1'000'000, 0, -1}),
  };
  for (const auto compressionType :
       {nimble::CompressionType::Uncompressed, nimble::CompressionType::Zstd}) {
    SCOPED_TRACE(nimble::toString(compressionType));
    expectRebinds<nimble::VarintV2Encoding<int32_t>>(
        valueSets, compressionType);
  }

  // Rebinds across compression modes and returns the previous decompressed
  // payload to the buffer pool.
  velox::BufferPool bufferPool{/*capacity=*/8};
  const nimble::Encoding::Options options{
      .bufferPool = &bufferPool,
      .cacheEncodingView = cacheEncodingView(),
  };
  const auto compressible = randomInt32(/*seed=*/47);
  const auto small = makeVector<int32_t>({10, 20, 30});
  const auto compressed =
      nimble::test::Encoder<nimble::VarintV2Encoding<int32_t>>::encode(
          *buffer_, compressible, nimble::CompressionType::Zstd, options);
  const auto uncompressed =
      nimble::test::Encoder<nimble::VarintV2Encoding<int32_t>>::encode(
          *buffer_, small, nimble::CompressionType::Uncompressed, options);
  {
    auto view = nimble::createEncodingView(compressed, pool_.get(), options);
    ASSERT_EQ(bufferPool.size(), 0);
    ASSERT_TRUE(view->rebind(uncompressed, options));
    EXPECT_EQ(bufferPool.size(), 1);
  }
  expectEncodedRebinds<int32_t>(
      {compressed, uncompressed, compressed},
      {compressible, small, compressible},
      options);
}

TEST_P(VarintV2EncodingViewTest, rejectsUnsupportedDataTypes) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  for (const auto dataType :
       {nimble::DataType::Int16, nimble::DataType::String}) {
    SCOPED_TRACE(nimble::toString(dataType));
    std::string serialized(nimble::EncodingPrefix::kFixedPrefixSize, 0);
    char* position = serialized.data();
    nimble::encoding::writeChar(
        static_cast<char>(nimble::EncodingType::VarintV2), position);
    nimble::encoding::writeChar(static_cast<char>(dataType), position);
    nimble::encoding::writeUint32(/*value=*/1, position);
    NIMBLE_ASSERT_THROW(
        nimble::createEncodingView(serialized, pool_.get(), options),
        "VarintV2 encoding only supports 32- and 64-bit numeric data types");
  }
}

TEST_P(VarintV2EncodingViewTest, rejectsCorruptStreams) {
  const nimble::Encoding::Options options{
      .cacheEncodingView = cacheEncodingView()};
  const auto encoded =
      nimble::test::Encoder<nimble::VarintV2Encoding<int32_t>>::encode(
          *buffer_,
          makeVector<int32_t>({-10, 0, 10, -20, 20}),
          nimble::CompressionType::Uncompressed,
          options);
  const auto prefixSize =
      nimble::EncodingPrefix::prefixSize(encoded, /*useVarint=*/false);

  // Truncated header.
  {
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            encoded.substr(0, prefixSize + 2), pool_.get(), options),
        "VarintV2 header is truncated.");
  }

  // Unknown flag bit.
  {
    std::string badFlags{encoded};
    badFlags[prefixSize + 1] = static_cast<char>(0x04);
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(badFlags, pool_.get(), options),
        "Unsupported VarintV2 flags");
  }

  // Truncated payload with fewer bytes than rowCount.
  {
    const auto headerEnd =
        prefixSize + nimble::VarintV2Encoding<int32_t>::kHeaderSize;
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(
            encoded.substr(0, headerEnd + 2), pool_.get(), options),
        "VarintV2 payload is truncated.");
  }

  // Truncated payload with trailing continuation bit set.
  {
    std::string trailingContinuation{encoded};
    trailingContinuation.back() = static_cast<char>(0x80);
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(trailingContinuation, pool_.get(), options),
        "VarintV2 payload is truncated.");
  }

  // Interior continuation bytes leaving fewer than rowCount complete varints.
  {
    std::string underTerminated{encoded};
    const size_t payloadOffset =
        prefixSize + nimble::VarintV2Encoding<int32_t>::kHeaderSize;
    for (size_t i = payloadOffset; i + 1 < underTerminated.size(); ++i) {
      underTerminated[i] = static_cast<char>(0x80);
    }
    underTerminated.back() = static_cast<char>(0x01);
    NIMBLE_ASSERT_FILE_THROW(
        nimble::createEncodingView(underTerminated, pool_.get(), options),
        "Varint skip runs past the end of the encoding.");
  }
}

TEST_P(VarintV2EncodingViewTest, concurrent) {
  expectConcurrentReads<nimble::VarintV2Encoding<uint32_t>>(
      randomNarrowUnsigned<uint32_t>(/*seed=*/43),
      randomizedPositions(/*seed=*/44));
  expectConcurrentReads<nimble::VarintV2Encoding<int32_t>>(
      randomInt32(/*seed=*/45), randomizedPositions(/*seed=*/46));
}

INSTANTIATE_ENCODING_VIEW_TEST_SUITE(VarintV2EncodingViewTest);
