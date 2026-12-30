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

#include <cstdint>
#include <limits>
#include <string>

#include "velox/common/file/File.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Checksum.h"
#include "velox/dwio/nimble/index/tests/ClusterIndexTestUtils.h"
#include "velox/dwio/nimble/tablet/Checkpoint.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"

namespace facebook::nimble::test {

/// Size of the stream in stripe 0 of writeOneStreamStripes(); each later stripe
/// adds one byte, so stream sizes identify their stripes.
constexpr uint32_t kStreamBytes{10};

/// Metadata compression threshold that leaves every metadata section
/// uncompressed.
constexpr uint32_t kNoMetadataCompression{std::numeric_limits<uint32_t>::max()};

/// Writes `numStripes` stripes of one uncompressed stream each, with chunk
/// stats. A `metadataFlushThreshold` of 1 closes a stripe group after every
/// stripe. Metadata sections larger than `metadataCompressionThreshold` bytes
/// are compressed when that makes them smaller.
inline std::string writeOneStreamStripes(
    velox::memory::MemoryPool& pool,
    uint32_t numStripes,
    uint32_t metadataFlushThreshold,
    uint32_t metadataCompressionThreshold) {
  std::string file;
  velox::InMemoryWriteFile writeFile(&file);
  auto writer = nimble::TabletWriter::create(
      &writeFile,
      pool,
      {
          .metadataFlushThreshold = metadataFlushThreshold,
          .metadataCompressionThreshold = metadataCompressionThreshold,
          .streamDeduplicationEnabled = false,
          .enableChunkStats = true,
          .chunkStatsMinAvgChunks = 0,
      });
  nimble::Buffer buffer{pool};
  for (uint32_t i{0}; i < numStripes; ++i) {
    writer->writeStripe(
        100,
        {nimble::index::test::createStream(
            buffer,
            {
                .offset = 0,
                .chunks = {{.rowCount = 100, .size = kStreamBytes + i}},
            })});
  }
  writer->close();
  writeFile.close();
  return file;
}

/// Reconstructs the completed tablet state with a checksum covering its
/// entire file, including the postscript bytes excluded at the previous close.
inline nimble::Checkpoint::State createResumeState(
    const nimble::TabletReader& tablet,
    velox::ReadFile& readFile,
    velox::memory::MemoryPool& pool) {
  nimble::Checkpoint::State state;
  for (uint32_t stripe = 0; stripe < tablet.stripeCount(); ++stripe) {
    state.stripeRowCounts.push_back(tablet.stripeRowCount(stripe));
    state.stripeOffsets.push_back(tablet.stripeOffset(stripe));
    state.stripeSizes.push_back(tablet.stripeSize(stripe));
    state.stripeGroupIndices.push_back(tablet.stripeGroupIndex(stripe));
  }
  state.stripeGroups = tablet.stripeGroupsMetadata();
  state.checksum = nimble::ChecksumFactory::create(tablet.checksumType());
  nimble::TabletReader::updateChecksum(
      pool, &readFile, readFile.size(), *state.checksum, /*chunkSize=*/17);
  return state;
}

} // namespace facebook::nimble::test
