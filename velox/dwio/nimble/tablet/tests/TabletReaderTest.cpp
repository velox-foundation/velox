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

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "velox/common/caching/AsyncDataCache.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/caching/FileIds.h"
#include "velox/common/file/File.h"
#include "velox/common/io/IoStatistics.h"
#include "velox/common/memory/MallocAllocator.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/tablet/BlockCache.h"
#include "velox/dwio/nimble/tablet/Constants.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tablet/tests/TestTablets.h"
#include "velox/dwio/nimble/writer/Writer.h"

using namespace facebook;
using nimble::kPostscriptSize;
using nimble::test::kNoMetadataCompression;
using nimble::test::writeOneStreamStripes;

namespace {

class TabletReaderTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  void TearDown() override {
    nimble::testingResetBlockCache();
    if (cache_ != nullptr) {
      cache_->shutdown();
    }
  }

  // Opens 'file' with the options that tablet tests use.
  std::shared_ptr<nimble::TabletReader> createTabletReader(
      const std::string& file) {
    return nimble::TabletReader::create(
        std::make_shared<velox::InMemoryReadFile>(file),
        pool_.get(),
        nimble::test::makeTestTabletOptions(pool_.get()));
  }

  // Opens 'file' with 'options'. With 'cached', the reader reads metadata
  // through a block cache, under a file id of its own, so that no other file's
  // cached metadata is served for it.
  std::shared_ptr<nimble::TabletReader> createTabletReader(
      const std::string& file,
      nimble::TabletReader::Options options,
      bool cached) {
    auto readFile = std::make_shared<velox::InMemoryReadFile>(file);
    options.ioOptions.emplace(pool_.get())
        .setMetadataIoStats(std::make_shared<velox::io::IoStatistics>());
    if (cached) {
      if (cache_ == nullptr) {
        allocator_ = std::make_shared<velox::memory::MallocAllocator>(
            velox::memory::MemoryAllocator::Options{.capacity = 1UL << 30});
        cache_ = velox::cache::AsyncDataCache::create(allocator_.get());
        nimble::testingResetBlockCache();
      }
      auto& fileHandle =
          fileHandles_.emplace_back(std::make_unique<velox::FileHandle>());
      fileHandle->uuid = velox::StringIdLease(
          velox::fileIds(),
          fmt::format("TabletReaderTest_{}", fileHandles_.size()));
      fileHandle->groupId =
          velox::StringIdLease(velox::fileIds(), "TabletReaderTest");
      fileHandle->file = readFile;
      options.blockCache = nimble::getBlockCache(cache_.get());
      options.fileHandle = fileHandle.get();
      options.cacheMetadata = true;
    }
    return nimble::TabletReader::create(readFile, pool_.get(), options);
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_{
      velox::memory::memoryManager()->addRootPool("TabletReaderTest")};
  std::shared_ptr<velox::memory::MemoryPool> pool_{
      rootPool_->addLeafChild("TabletReaderTest")};
  std::shared_ptr<velox::memory::MallocAllocator> allocator_;
  std::shared_ptr<velox::cache::AsyncDataCache> cache_;
  std::vector<std::unique_ptr<velox::FileHandle>> fileHandles_;
};

} // namespace

TEST_F(TabletReaderTest, stripeGroupIndex) {
  {
    SCOPED_TRACE("one stripe group for each stripe");
    const auto tablet = createTabletReader(writeOneStreamStripes(
        *pool_,
        /*numStripes=*/3,
        /*metadataFlushThreshold=*/1,
        kNoMetadataCompression));
    ASSERT_EQ(tablet->stripeCount(), 3);
    for (uint32_t stripe = 0; stripe < 3; ++stripe) {
      EXPECT_EQ(tablet->stripeGroupIndex(stripe), stripe);
    }
  }
  {
    SCOPED_TRACE("one stripe group for all stripes");
    const auto tablet = createTabletReader(writeOneStreamStripes(
        *pool_,
        /*numStripes=*/3,
        /*metadataFlushThreshold=*/std::numeric_limits<uint32_t>::max(),
        kNoMetadataCompression));
    ASSERT_EQ(tablet->stripeCount(), 3);
    for (uint32_t stripe = 0; stripe < 3; ++stripe) {
      EXPECT_EQ(tablet->stripeGroupIndex(stripe), 0);
    }
  }
}

TEST_F(TabletReaderTest, loadSchema) {
  auto writerPool = rootPool_->addAggregateChild("writer");
  std::string file;
  nimble::Writer writer(
      velox::ROW({{"a", velox::BIGINT()}, {"b", velox::VARCHAR()}}),
      std::make_unique<velox::InMemoryWriteFile>(&file),
      *writerPool,
      {});
  writer.close();

  // The schema outlives the reader, and loads again once its preloaded section
  // is used up.
  std::shared_ptr<const nimble::Type> schema;
  {
    const auto reader = createTabletReader(file);
    for (const bool keepCache : {true, false, false}) {
      schema = reader->loadSchema(pool_.get(), keepCache);
    }
  }
  const auto& row = schema->asRow();
  ASSERT_EQ(row.childrenCount(), 2);
  EXPECT_EQ(row.nameAt(0), "a");
  EXPECT_EQ(
      row.childAt(0)->asScalar().scalarDescriptor().scalarKind(),
      nimble::ScalarKind::Int64);
  EXPECT_EQ(row.nameAt(1), "b");
  EXPECT_EQ(
      row.childAt(1)->asScalar().scalarDescriptor().scalarKind(),
      nimble::ScalarKind::String);

  // TabletWriter writes no schema.
  const auto reader = createTabletReader(writeOneStreamStripes(
      *pool_,
      /*numStripes=*/1,
      /*metadataFlushThreshold=*/1,
      kNoMetadataCompression));
  NIMBLE_ASSERT_FILE_THROW(
      reader->loadSchema(pool_.get()),
      "File must have a schema: <InMemoryReadFile>");
}

TEST_F(TabletReaderTest, verifyMetadataRejectsBadMetadata) {
  for (const bool cached : {false, true}) {
    SCOPED_TRACE(fmt::format("cached={}", cached));

    // Uncompressed metadata, so that its bytes can be changed in place.
    const auto file = writeOneStreamStripes(
        *pool_,
        /*numStripes=*/2,
        /*metadataFlushThreshold=*/1,
        kNoMetadataCompression);
    nimble::TabletReader::Options options;
    options.verifyMetadata = true;
    const auto tablet = createTabletReader(file, options, cached);
    EXPECT_EQ(tablet->stripeCount(), 2);

    // Sets the root offset of the FlatBuffer at 'offset' past the end of
    // 'file'.
    const auto withBadRoot = [&](uint64_t offset) {
      auto bytes = file;
      const uint32_t badRootOffset{0xFFFF'FFF0};
      std::memcpy(bytes.data() + offset, &badRootOffset, sizeof(badRootOffset));
      return bytes;
    };
    {
      SCOPED_TRACE("footer");
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(
              withBadRoot(file.size() - kPostscriptSize - tablet->footerSize()),
              options,
              cached),
          "Corrupt footer");
    }
    {
      SCOPED_TRACE("stripes section");
      const auto stripes = tablet->stripesMetadata();
      ASSERT_TRUE(stripes.has_value());
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(withBadRoot(stripes->offset()), options, cached),
          "Corrupt stripes section");
    }
    {
      SCOPED_TRACE("footer size past the file");
      auto bytes = file;
      const auto footerSize = static_cast<uint32_t>(file.size());
      std::memcpy(
          bytes.data() + file.size() - kPostscriptSize,
          &footerSize,
          sizeof(footerSize));
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(bytes, options, cached),
          "Footer size exceeds file size");
    }
    {
      SCOPED_TRACE("file properties");
      std::string withProperties;
      velox::InMemoryWriteFile writeFile(&withProperties);
      auto writer = nimble::TabletWriter::create(
          &writeFile,
          *pool_,
          {.metadataCompressionThreshold = kNoMetadataCompression});
      writer->writeOptionalSection(
          std::string(nimble::kPropertiesSection), std::string(8, '\xff'));
      writer->close();
      writeFile.close();
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(withProperties, options, cached),
          "Corrupt file properties");
    }
    {
      SCOPED_TRACE("Zstd uncompressed sizes");

      // Compress every metadata section that shrinks. Enough stripes make the
      // footer and the stripes section shrink.
      const auto compressedFile = writeOneStreamStripes(
          *pool_,
          /*numStripes=*/50,
          /*metadataFlushThreshold=*/1,
          /*metadataCompressionThreshold=*/0);
      const auto compressedTablet =
          createTabletReader(compressedFile, options, cached);
      ASSERT_EQ(
          compressedFile.at(compressedFile.size() - kPostscriptSize + 4),
          static_cast<char>(nimble::CompressionType::Zstd));
      const auto stripes = compressedTablet->stripesMetadata();
      ASSERT_TRUE(stripes.has_value());
      ASSERT_EQ(stripes->compressionType(), nimble::CompressionType::Zstd);

      // Raises by 64 the uncompressed size that the compressed section at
      // 'offset' starts with.
      const auto withLargerSize = [&](uint64_t offset) {
        auto bytes = compressedFile;
        uint32_t size{0};
        std::memcpy(&size, bytes.data() + offset, sizeof(size));
        size += 64;
        std::memcpy(bytes.data() + offset, &size, sizeof(size));
        return bytes;
      };
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(
              withLargerSize(
                  compressedFile.size() - kPostscriptSize -
                  compressedTablet->footerSize()),
              options,
              cached),
          "must have a Zstd frame that records its uncompressed size");
      NIMBLE_ASSERT_FILE_THROW(
          createTabletReader(
              withLargerSize(stripes->offset()), options, cached),
          "must have a Zstd frame that records its uncompressed size");
    }
  }
}
