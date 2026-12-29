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

#include "velox/common/file/File.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
#include "velox/dwio/nimble/index/tests/ClusterIndexTestUtils.h"
#include "velox/dwio/nimble/tablet/MetadataBuffer.h"
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/TabletWriter.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tablet/tests/TestTablets.h"

using namespace facebook;
using nimble::test::createResumeState;
using nimble::test::kNoMetadataCompression;
using nimble::test::writeOneStreamStripes;

namespace {

class TabletWriterTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_{
      velox::memory::memoryManager()->addRootPool("TabletWriterTest")};
  std::shared_ptr<velox::memory::MemoryPool> pool_{
      rootPool_->addLeafChild("TabletWriterTest")};
};

} // namespace

TEST_F(TabletWriterTest, restoreRejectsInvalidState) {
  // Three stripes in three groups, so the group index cases have room.
  auto file = writeOneStreamStripes(
      *pool_,
      /*numStripes=*/3,
      /*metadataFlushThreshold=*/1,
      kNoMetadataCompression);
  auto initialReadFile =
      std::make_shared<velox::InMemoryReadFile>(std::string{file});
  const auto tablet = nimble::TabletReader::create(
      initialReadFile,
      pool_.get(),
      nimble::test::makeTestTabletOptions(pool_.get()));
  velox::InMemoryWriteFile appendFile{&file};
  const auto initialBytes = file;
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeOffsets.back() = std::numeric_limits<uint64_t>::max();
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)), "Stripe offset exceeds file size");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeSizes.back() = file.size();
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)), "Stripe end exceeds file size");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    // The last stripe now points past the last stripe group.
    state.stripeGroups.pop_back();
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)), "Unexpected stripe group count");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeGroupIndices = {0, 1, 1};
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)), "Unexpected stripe group count");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeOffsets.pop_back();
    NIMBLE_ASSERT_THROW(
        writer->restore(std::move(state)), "Stripe offset count mismatch");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeSizes.pop_back();
    NIMBLE_ASSERT_THROW(
        writer->restore(std::move(state)), "Stripe size count mismatch");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeGroupIndices.pop_back();
    NIMBLE_ASSERT_THROW(
        writer->restore(std::move(state)), "Stripe group index count mismatch");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.stripeGroups.front() = nimble::MetadataSection{
        file.size(),
        /*size=*/1,
        nimble::CompressionType::Uncompressed,
        /*uncompressedSize=*/1};
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)),
        "Stripe group end exceeds file size");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    const auto& group = state.stripeGroups.front();
    state.stripeGroups.front() = nimble::MetadataSection{
        group.offset(), group.size(), group.compressionType()};
    NIMBLE_ASSERT_FILE_THROW(
        writer->restore(std::move(state)),
        "Stripe group uncompressed size is missing");
  }
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    state.checksum.reset();
    NIMBLE_ASSERT_THROW(
        writer->restore(std::move(state)), "Restored checksum is missing");

    // The rejected state left the writer untouched, so a valid one restores.
    writer->restore(createResumeState(*tablet, *initialReadFile, *pool_));
  }
  EXPECT_EQ(file, initialBytes);
  {
    auto writer = nimble::TabletWriter::create(&appendFile, *pool_, {});
    auto state = createResumeState(*tablet, *initialReadFile, *pool_);
    writer->writeStripe(1, {});
    NIMBLE_ASSERT_THROW(
        writer->restore(std::move(state)),
        "Cannot restore after writing stripes");
  }
}

TEST_F(TabletWriterTest, restoreRejectsChunkStats) {
  std::string file;
  velox::InMemoryWriteFile writeFile{&file};
  nimble::TabletWriter::Options options;
  options.enableChunkStats = true;
  auto writer =
      nimble::TabletWriter::create(&writeFile, *pool_, std::move(options));
  nimble::TabletWriter::ResumeState state;
  NIMBLE_ASSERT_THROW(
      writer->restore(std::move(state)),
      "Continuing a tablet with chunk statistics is not supported yet");
  EXPECT_TRUE(file.empty());
}

TEST_F(TabletWriterTest, restoreRejectsStripeGroupFlushCallback) {
  std::string file;
  velox::InMemoryWriteFile writeFile{&file};
  nimble::TabletWriter::Options options;
  options.stripeGroupFlushCallback = [](const auto&, const auto&) {};
  auto writer =
      nimble::TabletWriter::create(&writeFile, *pool_, std::move(options));
  nimble::TabletWriter::ResumeState state;
  NIMBLE_ASSERT_THROW(
      writer->restore(std::move(state)),
      "Continuing a tablet with a stripe group flush callback is not supported yet");
  EXPECT_TRUE(file.empty());
}

TEST_F(TabletWriterTest, flushStripeGroup) {
  std::string file;
  velox::InMemoryWriteFile writeFile{&file};

  // A flush threshold that no stripe reaches, so only flushStripeGroup() and
  // close() write stripe groups.
  auto writer = nimble::TabletWriter::create(
      &writeFile,
      *pool_,
      {.metadataFlushThreshold = std::numeric_limits<uint32_t>::max()});
  nimble::Buffer buffer{*pool_};
  const auto writeStripe = [&] {
    writer->writeStripe(
        /*rowCount=*/100,
        {nimble::index::test::createStream(
            buffer, {.offset = 0, .chunks = {{.rowCount = 100, .size = 8}}})});
  };
  writeStripe();
  writeStripe();
  const auto sizeBeforeFlush = writer->size();
  writer->flushStripeGroup();
  EXPECT_GT(writer->size(), sizeBeforeFlush);

  // Without stripes to group, a flush writes nothing.
  const auto sizeAfterFlush = writer->size();
  writer->flushStripeGroup();
  EXPECT_EQ(writer->size(), sizeAfterFlush);

  writeStripe();
  writer->close();
  writeFile.close();
  NIMBLE_ASSERT_USER_THROW(
      writer->flushStripeGroup(), "TabletWriter is already closed");

  const auto tablet = nimble::TabletReader::create(
      std::make_shared<velox::InMemoryReadFile>(file),
      pool_.get(),
      nimble::test::makeTestTabletOptions(pool_.get()));
  ASSERT_EQ(tablet->stripeCount(), 3);
  EXPECT_EQ(tablet->stripeGroupIndex(0), 0);
  EXPECT_EQ(tablet->stripeGroupIndex(1), 0);
  EXPECT_EQ(tablet->stripeGroupIndex(2), 1);
}
