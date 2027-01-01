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
#include "velox/dwio/nimble/common/tests/GTestUtils.h"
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
  // Three stripes in three groups.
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
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeSizes.pop_back();
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe sizes differ in number from stripe offsets");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.fileChecksum = nullptr;
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Checkpoint state is missing the file checksum");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeGroupIndices.back() =
        static_cast<uint32_t>(state.stripeGroups.size());
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe group index exceeds stripe group count");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeOffsets.back() = std::numeric_limits<uint64_t>::max();
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe offset exceeds file size");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeSizes.back() = file.size();
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe end exceeds file size");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeGroups.front() = nimble::MetadataSection{
        file.size() + 1,
        /*size=*/0,
        nimble::CompressionType::Uncompressed,
        /*uncompressedSize=*/0};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe group offset exceeds file size");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    state.stripeGroups.front() = nimble::MetadataSection{
        file.size(),
        /*size=*/1,
        nimble::CompressionType::Uncompressed,
        /*uncompressedSize=*/1};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe group end exceeds file size");
  }
  {
    auto state = createResumeState(*tablet, *initialReadFile);
    const auto& group = state.stripeGroups.front();
    state.stripeGroups.front() = nimble::MetadataSection{
        group.offset(), group.size(), group.compressionType()};
    NIMBLE_ASSERT_FILE_THROW(
        nimble::TabletWriter::restore(&appendFile, state, *pool_, {}),
        "Stripe group uncompressed size is missing");
  }
  EXPECT_EQ(file, initialBytes);
}
