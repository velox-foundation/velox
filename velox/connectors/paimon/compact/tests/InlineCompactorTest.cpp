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
#include "velox/connectors/paimon/compact/InlineCompactor.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"
#include "velox/connectors/paimon/compact/tests/CompactionTestData.h"
#include "velox/connectors/paimon/tests/PaimonMergeReaderTestBase.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

using compaction_test::makeFile;

// Returns the handle of a table of the INT columns 'k' and 'v'. Without
// 'primaryKeys', the table is append-only.
std::shared_ptr<const PaimonInsertTableHandle> makeHandle(
    std::unordered_map<std::string, std::string> options,
    std::vector<std::string> primaryKeys = {"k"}) {
  options.emplace(PaimonTableOptions::kBucket, "1");
  return std::make_shared<PaimonInsertTableHandle>(
      "file:/warehouse/db.db/t",
      /*schemaId=*/0,
      ROW({{"k", INTEGER()}, {"v", INTEGER()}}),
      std::vector<PaimonFieldId>{{0, {}}, {1, {}}},
      /*types=*/std::vector<std::string>{"INT", "INT"},
      /*partitionKeys=*/std::vector<std::string>{},
      std::move(primaryKeys),
      std::move(options),
      /*overwrite=*/true,
      /*rowKindColumn=*/std::nullopt,
      /*restore=*/nullptr,
      std::unordered_map<int64_t, PaimonTableHandle::Schema>{});
}

const std::unordered_map<std::string, std::string> kMoveOptions{
    {PaimonTableOptions::kTargetFileSize, "10 b"},
    {PaimonTableOptions::kNumSortedRunCompactionTrigger, "3"},
};

class InlineCompactorTest : public PaimonMergeReaderTestBase {
 protected:
  // Returns the compactor of the bucket, which has 'existingFiles' before the
  // write. Moves write no rows and no files, so neither function may be called.
  InlineCompactor makeCompactor(
      const PaimonInsertTableHandle& handle,
      std::vector<PaimonCommitMessage::DataFile> existingFiles) {
    return InlineCompactor(
        handle,
        {
            .tableHandle = makeTableHandle(
                handle.rowType(), handle.options(), handle.primaryKeys()),
            .existingFiles = std::move(existingFiles),
            .bucketDirectory = bucketDirectory_->getPath(),
            .connectorQueryCtx = connectorQueryCtx_.get(),
            .fileConfig = fileConfig_,
            .fileHandleFactory = &fileHandleFactory_,
        },
        [](const auto&, const auto&) { VELOX_FAIL("write"); },
        []() { VELOX_FAIL("close"); });
  }

  // Creates an empty file in the bucket. Returns it as a file of 10 bytes,
  // which the tables of the tests move rather than merge if its keys overlap no
  // other file.
  PaimonCommitMessage::DataFile file(
      const std::string& name,
      int32_t level,
      int32_t minKey,
      int32_t maxKey) const {
    std::ofstream{filePath(name)};
    auto result = *makeFile(name, level, 10, minKey, maxKey, minKey);
    result.deleteRowCount = 0;
    return result;
  }

  // Returns rows of the table whose keys and values are 'keys'.
  RowVectorPtr makeRows(const std::vector<int32_t>& keys) {
    return makeRowVector(
        {"k", "v"},
        {makeFlatVector<int32_t>(keys), makeFlatVector<int32_t>(keys)});
  }

  // Writes 'rows' to the file 'name' of the bucket. Returns the metadata of the
  // file without the sequence numbers of its rows.
  PaimonCommitMessage::DataFile writeFile(
      const std::string& name,
      const RowVectorPtr& rows) {
    const auto path = filePath(name);
    writeDwrfFile(rows, makeFieldIds(rows->type()->asRow()), path);
    PaimonCommitMessage::DataFile result;
    result.fileName = name;
    result.fileSize = static_cast<int64_t>(std::filesystem::file_size(path));
    result.rowCount = rows->size();
    return result;
  }

  // Returns the names of the files in the directory of the bucket.
  std::vector<std::string> listFiles() const {
    std::vector<std::string> names;
    for (const auto& entry :
         std::filesystem::directory_iterator(bucketDirectory_->getPath())) {
      names.emplace_back(entry.path().filename());
    }
    return names;
  }

  std::string filePath(const std::string& name) const {
    return fmt::format("{}/{}", bucketDirectory_->getPath(), name);
  }

  const std::shared_ptr<common::testutil::TempDirectoryPath> bucketDirectory_{
      common::testutil::TempDirectoryPath::create()};
};

TEST_F(InlineCompactorTest, tooFewRuns) {
  const auto handle = makeHandle(kMoveOptions);
  auto compactor = makeCompactor(*handle, {});
  compactor.compact();
  compactor.addNewFile(file("a", 0, 0, 9));
  compactor.compact();
  EXPECT_EQ(compactor.finish(), PaimonCommitMessage::CompactIncrement{});
}

TEST_F(InlineCompactorTest, moveFiles) {
  const auto handle = makeHandle(kMoveOptions);
  auto top = file("top", 3, 100, 109);
  top.fileSize = 10'000;
  auto compactor = makeCompactor(*handle, {top});
  const auto first = file("a", 0, 0, 9);
  const auto second = file("b", 0, 10, 19);
  compactor.addNewFile(first);
  compactor.addNewFile(second);
  compactor.compact();

  // finish() compacts these, and returns the files of both compactions. The
  // files that moved before are at the output level already, so they stay.
  const auto third = file("c", 0, 20, 29);
  const auto fourth = file("d", 0, 30, 39);
  compactor.addNewFile(third);
  compactor.addNewFile(fourth);
  const auto increment = compactor.finish();
  // The files move to the level below the file that stays.
  const auto moved = [](PaimonCommitMessage::DataFile file) {
    file.level = 2;
    return file;
  };
  EXPECT_THAT(
      increment.filesToRemove,
      testing::UnorderedElementsAre(first, second, third, fourth));
  EXPECT_THAT(
      increment.filesToAdd,
      testing::UnorderedElementsAre(
          moved(first), moved(second), moved(third), moved(fourth)));
  EXPECT_THAT(
      listFiles(), testing::UnorderedElementsAre("top", "a", "b", "c", "d"));
}

// A write compacts the whole bucket if its last full compaction is older than
// 'compaction.optimization-interval'. Each write has a compactor of its own, so
// the creation time of the newest file of the highest level tells when that
// was.
TEST_F(InlineCompactorTest, fullCompactionInterval) {
  constexpr int64_t kDayMs{86'400'000};
  constexpr int32_t kHighestLevel{5};
  // The two runs of the bucket need no compaction but by the interval.
  const auto handle = makeHandle({
      {PaimonTableOptions::kTargetFileSize, "10 b"},
      {PaimonTableOptions::kCompactionOptimizationInterval, "1 d"},
  });
  const auto newFile = file("new", 0, 0, 9);
  auto movedFile = newFile;
  movedFile.level = kHighestLevel;
  PaimonCommitMessage::CompactIncrement fullCompaction;
  fullCompaction.filesToRemove = {newFile};
  fullCompaction.filesToAdd = {movedFile};

  struct TestParam {
    // How long before the write the file of the highest level was created.
    int64_t ageMs;
    PaimonCommitMessage::CompactIncrement expected;
  };
  const std::vector<TestParam> testSettings{
      {kDayMs / 2, PaimonCommitMessage::CompactIncrement{}},
      {2 * kDayMs, fullCompaction},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(fmt::format("ageMs {}", testData.ageMs));
    auto existingFile = file("existing", kHighestLevel, 100, 109);
    existingFile.fileSize = 10'000;
    existingFile.creationTimeMs =
        LocalTime::now<std::chrono::milliseconds>() - testData.ageMs;
    auto compactor = makeCompactor(*handle, {existingFile});
    compactor.addNewFile(newFile);
    EXPECT_EQ(compactor.finish(), testData.expected);
  }

  // A bucket without files in the highest level was never compacted fully.
  auto compactor = makeCompactor(*handle, {file("other", 0, 10, 19)});
  compactor.addNewFile(newFile);
  EXPECT_THAT(compactor.finish().filesToAdd, testing::SizeIs(2));
}

// The compactions of an append-only table keep the order of the rows. The file
// of the first compaction, which the second one rewrites, goes from the disk
// and from the result.
TEST_F(InlineCompactorTest, appendOnlyTable) {
  const auto handle = makeHandle(
      {{PaimonTableOptions::kBucketKey, "k"},
       {PaimonTableOptions::kCompactionMinFileNum, "2"}},
      /*primaryKeys=*/{});
  // Writes a file of new rows, whose sequence numbers are their keys.
  const auto writeNewRows = [&](const std::string& name,
                                const std::vector<int32_t>& keys) {
    auto file = writeFile(name, makeRows(keys));
    file.minSequenceNumber = keys.front();
    file.maxSequenceNumber = keys.back();
    return file;
  };
  const auto first = writeNewRows("a.dwrf", {0, 1});
  const auto second = writeNewRows("b.dwrf", {2, 3, 4});
  const auto third = writeNewRows("c.dwrf", {5, 6, 7});

  // Rows of the files that the compactions write, in order.
  std::vector<RowVectorPtr> compactedRows;
  bool fileOpen{false};
  InlineCompactor::DataFileCallback onFileClose;
  InlineCompactor compactor(
      *handle,
      {
          .tableHandle = std::make_shared<PaimonTableHandle>(
              "test-paimon",
              "paimon_table",
              /*schemaId=*/0,
              handle->rowType(),
              handle->fieldIds(),
              PaimonTableType::kAppendOnly),
          // The compactor orders the files itself.
          .existingFiles = {second, first},
          .bucketDirectory = bucketDirectory_->getPath(),
          .connectorQueryCtx = connectorQueryCtx_.get(),
          .fileConfig = fileConfig_,
          .fileHandleFactory = &fileHandleFactory_,
      },
      [&](const RowVectorPtr& rows,
          const InlineCompactor::DataFileCallback& onClose) {
        if (!fileOpen) {
          fileOpen = true;
          onFileClose = onClose;
          compactedRows.emplace_back(makeRows({}));
        }
        compactedRows.back()->append(rows.get());
      },
      [&]() {
        ASSERT_TRUE(fileOpen);
        fileOpen = false;
        onFileClose(writeFile(
            fmt::format("compacted-{}.dwrf", compactedRows.size()),
            compactedRows.back()));
      });
  compactor.compact();
  EXPECT_THAT(
      listFiles(),
      testing::UnorderedElementsAre(
          "a.dwrf", "b.dwrf", "c.dwrf", "compacted-1.dwrf"));

  compactor.addNewFile(third);
  const auto increment = compactor.finish();
  EXPECT_THAT(
      increment.filesToRemove, testing::ElementsAre(first, second, third));
  ASSERT_EQ(increment.filesToAdd.size(), 1);
  const auto& compacted = increment.filesToAdd[0];
  EXPECT_EQ(compacted.fileName, "compacted-2.dwrf");
  EXPECT_EQ(compacted.fileSource, PaimonDataFile::Source::kCompact);
  EXPECT_EQ(compacted.minSequenceNumber, 0);
  EXPECT_EQ(compacted.maxSequenceNumber, 7);
  EXPECT_THAT(
      listFiles(),
      testing::UnorderedElementsAre(
          "a.dwrf", "b.dwrf", "c.dwrf", "compacted-2.dwrf"));
  ASSERT_EQ(compactedRows.size(), 2);
  velox::test::assertEqualVectors(makeRows({0, 1, 2, 3, 4}), compactedRows[0]);
  velox::test::assertEqualVectors(
      makeRows({0, 1, 2, 3, 4, 5, 6, 7}), compactedRows[1]);
}

TEST_F(InlineCompactorTest, finish) {
  const auto newFile = file("a", 0, 0, 9);
  {
    // Universal compaction does not pick the only file.
    const auto handle = makeHandle(kMoveOptions);
    auto compactor = makeCompactor(*handle, {});
    compactor.addNewFile(newFile);
    EXPECT_EQ(compactor.finish(), PaimonCommitMessage::CompactIncrement{});
  }
  {
    // A full compaction moves it to the highest level.
    auto options = kMoveOptions;
    options.emplace("full-compaction.delta-commits", "1");
    options.emplace("num-levels", "4");
    const auto handle = makeHandle(options);
    auto compactor = makeCompactor(*handle, {});
    compactor.addNewFile(newFile);
    compactor.compact();
    const auto increment = compactor.finish();
    auto movedFile = newFile;
    movedFile.level = 3;
    EXPECT_THAT(increment.filesToRemove, testing::ElementsAre(newFile));
    EXPECT_THAT(increment.filesToAdd, testing::ElementsAre(movedFile));
  }
}

TEST_F(InlineCompactorTest, invalidOptions) {
  const auto handle =
      makeHandle({{PaimonTableOptions::kNumSortedRunCompactionTrigger, "0"}});
  VELOX_ASSERT_USER_THROW(
      makeCompactor(*handle, {}),
      "Paimon table option 'num-sorted-run.compaction-trigger' must be "
      "positive");
}

} // namespace
} // namespace facebook::velox::connector::paimon::compact
