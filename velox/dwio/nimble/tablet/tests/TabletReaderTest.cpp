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
#include "velox/dwio/nimble/tablet/TabletReader.h"
#include "velox/dwio/nimble/tablet/tests/TabletTestUtils.h"
#include "velox/dwio/nimble/tablet/tests/TestTablets.h"

using namespace facebook;
using nimble::test::kNoMetadataCompression;
using nimble::test::writeOneStreamStripes;

namespace {

class TabletReaderTest : public ::testing::Test {
 protected:
  static void SetUpTestCase() {
    velox::memory::MemoryManager::testingSetInstance({});
  }

  // Opens 'file' with the options that tablet tests use.
  std::shared_ptr<nimble::TabletReader> createTabletReader(
      const std::string& file) {
    return nimble::TabletReader::create(
        std::make_shared<velox::InMemoryReadFile>(file),
        pool_.get(),
        nimble::test::makeTestTabletOptions(pool_.get()));
  }

  std::shared_ptr<velox::memory::MemoryPool> rootPool_{
      velox::memory::memoryManager()->addRootPool("TabletReaderTest")};
  std::shared_ptr<velox::memory::MemoryPool> pool_{
      rootPool_->addLeafChild("TabletReaderTest")};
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
