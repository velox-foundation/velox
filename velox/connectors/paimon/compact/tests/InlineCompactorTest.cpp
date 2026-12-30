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

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/paimon/compact/tests/CompactionTestData.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

using compaction_test::makeFile;

// Returns the handle of a table keyed by the INT column 'k'.
std::shared_ptr<const PaimonInsertTableHandle> makeHandle(
    std::unordered_map<std::string, std::string> options) {
  options.emplace("bucket", "1");
  return std::make_shared<PaimonInsertTableHandle>(
      "file:/warehouse/db.db/t",
      /*schemaId=*/0,
      ROW({{"k", INTEGER()}, {"v", INTEGER()}}),
      std::vector<PaimonFieldId>{{0, {}}, {1, {}}},
      /*timestampPrecisions=*/std::unordered_map<std::string, int32_t>{},
      /*charLengths=*/std::unordered_map<std::string, int32_t>{},
      /*partitionKeys=*/std::vector<std::string>{},
      /*primaryKeys=*/std::vector<std::string>{"k"},
      std::move(options),
      /*overwrite=*/true,
      /*restore=*/nullptr,
      std::unordered_map<int64_t, PaimonTableHandle::Schema>{});
}

// Moves need no reader, no compactor and no deletes, so none may be called.
InlineCompactor makeCompactor(
    const PaimonInsertTableHandle& handle,
    std::vector<PaimonCommitMessage::DataFile> existingFiles) {
  return InlineCompactor(
      handle,
      {.existingFiles = std::move(existingFiles),
       .createReaderFn = [](const auto&, const auto&, bool)
           -> std::unique_ptr<MergeTreeReader> { VELOX_FAIL("read"); },
       .deleteFileFn = [](const auto&) { VELOX_FAIL("delete"); }},
      [](const auto&, const auto&) { VELOX_FAIL("write"); },
      []() { VELOX_FAIL("close"); });
}

// Returns a file of 10 bytes, which the tables of the tests move rather than
// merge if its keys overlap no other file.
PaimonCommitMessage::DataFile
file(const std::string& name, int32_t level, int32_t minKey, int32_t maxKey) {
  auto result = *makeFile(name, level, 10, minKey, maxKey, minKey);
  result.deleteRowCount = 0;
  return result;
}

const std::unordered_map<std::string, std::string> kMoveOptions{
    {"target-file-size", "10 b"},
    {"num-sorted-run.compaction-trigger", "3"},
};

TEST(InlineCompactorTest, tooFewRuns) {
  const auto handle = makeHandle(kMoveOptions);
  auto compactor = makeCompactor(*handle, {});
  compactor.compact();
  compactor.addNewFile(file("a", 0, 0, 9));
  compactor.compact();
  EXPECT_EQ(compactor.finish(), PaimonCommitMessage::CompactIncrement{});
}

TEST(InlineCompactorTest, moveFiles) {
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
}

TEST(InlineCompactorTest, invalidOptions) {
  const auto handle = makeHandle({{"num-sorted-run.compaction-trigger", "0"}});
  VELOX_ASSERT_USER_THROW(
      makeCompactor(*handle, {}),
      "Paimon table option 'num-sorted-run.compaction-trigger' must be "
      "positive");
}

} // namespace
} // namespace facebook::velox::connector::paimon::compact
