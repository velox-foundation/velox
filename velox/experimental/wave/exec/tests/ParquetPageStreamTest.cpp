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

#include <folly/Varint.h>
#include <folly/io/IOBufQueue.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/experimental/wave/dwio/parquet/ParquetPageStream.h"

namespace facebook::velox::wave {
namespace {
namespace thrift = parquet::thrift;

std::string makeSingleValueDeltaPage(uint64_t blockSize) {
  constexpr uint64_t kNumMiniblocks = 4;
  constexpr uint64_t kNumValues = 1;
  constexpr uint64_t kFirstValue = 0;
  std::string body;
  for (const auto value :
       {blockSize, kNumMiniblocks, kNumValues, kFirstValue}) {
    uint8_t encoded[folly::kMaxVarintLength64];
    const auto size = folly::encodeVarint(value, encoded);
    body.append(reinterpret_cast<const char*>(encoded), size);
  }

  thrift::PageHeader header;
  header.type() = thrift::PageType::DATA_PAGE;
  header.compressed_page_size() = body.size();
  header.uncompressed_page_size() = body.size();
  auto& dataHeader = header.data_page_header().emplace();
  dataHeader.num_values() = kNumValues;
  dataHeader.encoding() = thrift::Encoding::DELTA_BINARY_PACKED;
  dataHeader.definition_level_encoding() = thrift::Encoding::RLE;
  dataHeader.repetition_level_encoding() = thrift::Encoding::RLE;
  folly::IOBufQueue serialized;
  thrift::serialize(header, &serialized);
  std::string page;
  serialized.appendToString(page);
  page += body;
  return page;
}

TEST(ParquetPageStreamTest, deltaBlockSizeMustDivideIntoMiniblocks) {
  const parquet::ParquetTypeWithId type(
      INTEGER(),
      {},
      0,
      0,
      0,
      "a",
      thrift::Type::INT32,
      std::nullopt,
      std::nullopt,
      0,
      0,
      false,
      false);
  ParquetColumn column;
  column.type = &type;
  memory::MemoryManager manager;
  const auto pool = manager.addLeafPool();
  constexpr bool kReadValues = true;
  const auto valid = makeSingleValueDeltaPage(128);
  EXPECT_NO_THROW(makeDeviceChunk(
      column, valid, 1, common::CompressionKind_NONE, kReadValues, *pool));
  const auto uneven = makeSingleValueDeltaPage(129);
  VELOX_ASSERT_THROW(
      makeDeviceChunk(
          column, uneven, 1, common::CompressionKind_NONE, kReadValues, *pool),
      "Parquet delta block size must be divisible by its miniblock count");
}
} // namespace
} // namespace facebook::velox::wave
