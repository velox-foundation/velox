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
#include "velox/connectors/paimon/compact/AppendCompactManager.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/json.h>
#include <gtest/gtest.h>

#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/compact/Levels.h"
#include "velox/connectors/paimon/compact/tests/CompactionTestData.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

using compaction_test::fileNames;
using compaction_test::fixtures;

// Returns the data file of an append-only table that 'json' describes.
DataFilePtr makeAppendFile(const folly::dynamic& json) {
  auto file = std::make_shared<PaimonCommitMessage::DataFile>();
  file->fileName = json["name"].asString();
  file->fileSize = json["size"].asInt();
  file->minSequenceNumber = json["minSequenceNumber"].asInt();
  file->maxSequenceNumber = json["maxSequenceNumber"].asInt();
  file->rowCount = file->maxSequenceNumber - file->minSequenceNumber + 1;
  return file;
}

// Returns the data file 'name' of an append-only table, of 'size' bytes and 10
// rows from sequence number 'minSequenceNumber' on.
DataFilePtr makeAppendFile(
    const std::string& name,
    int64_t size,
    int64_t minSequenceNumber) {
  return makeAppendFile(
      folly::dynamic::object("name", name)("size", size)(
          "minSequenceNumber", minSequenceNumber)(
          "maxSequenceNumber", minSequenceNumber + 9));
}

// Returns 'file', a data file of an append-only table, as the fixtures hold it.
folly::dynamic toAppendJson(const DataFilePtr& file) {
  return folly::dynamic::object("name", file->fileName)("size", file->fileSize)(
      "minSequenceNumber", file->minSequenceNumber)(
      "maxSequenceNumber", file->maxSequenceNumber);
}

// Records the names of the files of each call in 'calls'. Rewrites them into
// one file named 'rewrite-<call>', after the number of calls before it, of
// their total size and rows, whose sequence numbers start from the smallest of
// the first file, as the rewriter of the fixtures does.
class RecordingAppendRewriter : public AppendCompactManager::Rewriter {
 public:
  explicit RecordingAppendRewriter(folly::dynamic* calls) : calls_(calls) {}

  std::vector<DataFilePtr> rewrite(
      const std::vector<DataFilePtr>& files) override {
    int64_t size{0};
    int64_t rowCount{0};
    for (const auto& file : files) {
      size += file->fileSize;
      rowCount += file->rowCount;
    }
    const auto minSequenceNumber = files.front()->minSequenceNumber;
    auto after = makeAppendFile(
        folly::dynamic::object(
            "name", fmt::format("rewrite-{}", calls_->size()))("size", size)(
            "minSequenceNumber", minSequenceNumber)(
            "maxSequenceNumber", minSequenceNumber + rowCount - 1));
    calls_->push_back(fileNames(files));
    return {std::move(after)};
  }

 private:
  folly::dynamic* const calls_;
};

// Records the names of the files of each call in 'calls', and rewrites them
// into two files.
class SplittingAppendRewriter : public AppendCompactManager::Rewriter {
 public:
  explicit SplittingAppendRewriter(folly::dynamic* calls) : calls_(calls) {}

  std::vector<DataFilePtr> rewrite(
      const std::vector<DataFilePtr>& files) override {
    calls_->push_back(fileNames(files));
    return {makeAppendFile("new-0", 10, 0), makeAppendFile("new-1", 10, 10)};
  }

 private:
  folly::dynamic* const calls_;
};

// Compares the files that each compaction of a manager rewrites and writes.
// Paimon Java's manager keeps fewer of them for its next compaction, so the
// 'files' of the steps, which are those that it kept, differ.
TEST(AppendCompactManagerTest, matchesJava) {
  for (const auto& testCase : fixtures("appendManagers")) {
    SCOPED_TRACE(testCase["name"].asString());
    std::vector<DataFilePtr> files;
    for (const auto& file : testCase["files"]) {
      files.emplace_back(makeAppendFile(file));
    }
    folly::dynamic calls = folly::dynamic::array;
    AppendCompactManager manager(
        files,
        std::make_unique<RecordingAppendRewriter>(&calls),
        {
            .compactionFileSize = 70,
            .forceRewriteAllFiles = testCase["forceRewriteAllFiles"].asBool(),
            .minFileNum = static_cast<int32_t>(testCase["minFileNum"].asInt()),
            .targetFileSize = 100,
        });
    for (const auto& step : testCase["steps"]) {
      if (const auto* file = step.get_ptr("add")) {
        manager.addNewFile(makeAppendFile(*file));
        continue;
      }
      SCOPED_TRACE(fmt::format("step {}", folly::toJson(step)));
      const auto numCalls = calls.size();
      const auto result = manager.compact(step["fullCompaction"].asBool());
      EXPECT_EQ(
          folly::dynamic::array_range(calls.begin() + numCalls, calls.end()),
          step["calls"]);
      folly::dynamic resultJson = nullptr;
      if (result.has_value()) {
        folly::dynamic after = folly::dynamic::array;
        for (const auto& file : result->filesToAdd) {
          after.push_back(toAppendJson(file));
        }
        resultJson = folly::dynamic::object(
            "before", fileNames(result->filesToRemove))("after", after);
      }
      EXPECT_EQ(resultJson, step["result"]);
    }
  }
}

// Each compaction picks from the current files of the bucket: the new files of
// the compactions before it, and the files that they skipped.
TEST(AppendCompactManagerTest, repeatedCompactions) {
  folly::dynamic calls = folly::dynamic::array;
  AppendCompactManager manager(
      {makeAppendFile("a", 250, 0),
       makeAppendFile("b", 10, 10),
       makeAppendFile("c", 10, 20),
       makeAppendFile("d", 10, 30)},
      std::make_unique<RecordingAppendRewriter>(&calls),
      {.compactionFileSize = 70, .minFileNum = 2, .targetFileSize = 100});
  EXPECT_TRUE(manager.compact(/*fullCompaction=*/false).has_value());
  // The new file is between 'a' and 'd', where 'b' and 'c' were.
  EXPECT_TRUE(manager.compact(/*fullCompaction=*/false).has_value());
  EXPECT_FALSE(manager.compact(/*fullCompaction=*/false).has_value());

  // Too few of the files after 'a' for a full compaction, which keeps them.
  manager.addNewFile(makeAppendFile("e", 100, 40));
  EXPECT_FALSE(manager.compact(/*fullCompaction=*/true).has_value());
  manager.addNewFile(makeAppendFile("f", 10, 50));
  EXPECT_TRUE(manager.compact(/*fullCompaction=*/true).has_value());
  EXPECT_EQ(
      calls,
      folly::dynamic::array(
          folly::dynamic::array("b", "c"),
          folly::dynamic::array("rewrite-0", "d"),
          folly::dynamic::array("rewrite-1", "e", "f")));
}

// A compaction that reaches the target file size writes several files, which
// the next compaction finds in order.
TEST(AppendCompactManagerTest, severalNewFiles) {
  folly::dynamic calls = folly::dynamic::array;
  AppendCompactManager manager(
      {makeAppendFile("a", 10, 0),
       makeAppendFile("b", 10, 10),
       makeAppendFile("c", 10, 20)},
      std::make_unique<SplittingAppendRewriter>(&calls),
      {.compactionFileSize = 70, .minFileNum = 2, .targetFileSize = 100});
  EXPECT_TRUE(manager.compact(/*fullCompaction=*/false).has_value());
  EXPECT_TRUE(manager.compact(/*fullCompaction=*/true).has_value());
  EXPECT_EQ(
      calls,
      folly::dynamic::array(
          folly::dynamic::array("a", "b"),
          folly::dynamic::array("new-0", "new-1", "c")));
}

// A full compaction with fewer files than 'fullCompactionMinFileNum' picks
// files as if it was not full. One with enough files does not, even if it
// rewrites none.
TEST(AppendCompactManagerTest, fullCompactionMinFileNum) {
  struct TestParam {
    std::vector<int64_t> fileSizes;
    int32_t minFileNum;
    int32_t fullCompactionMinFileNum;
    // Number of files that the compaction rewrites.
    size_t expectedFiles;

    std::string debugString() const {
      return fmt::format(
          "fileSizes {}, minFileNum {}, fullCompactionMinFileNum {}",
          fmt::join(fileSizes, ","),
          minFileNum,
          fullCompactionMinFileNum);
    }
  };
  const std::vector<TestParam> testSettings = {
      // Enough files, and most are small.
      {{10, 10}, 5, 2, 2},
      // Too few for a full compaction, but enough for one that is not.
      {{10, 10}, 2, 3, 2},
      // Too few for either.
      {{10, 10}, 3, 3, 0},
      // Enough files, but most are large. A compaction that is not full would
      // rewrite them all.
      {{10, 10, 80, 80, 100}, 5, 3, 0},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    std::vector<DataFilePtr> files;
    for (const auto size : testData.fileSizes) {
      files.emplace_back(makeAppendFile(
          fmt::format("file-{}", files.size()),
          size,
          static_cast<int64_t>(files.size()) * 10));
    }
    folly::dynamic calls = folly::dynamic::array;
    AppendCompactManager manager(
        files,
        std::make_unique<RecordingAppendRewriter>(&calls),
        {
            .compactionFileSize = 70,
            .minFileNum = testData.minFileNum,
            .targetFileSize = 100,
            .fullCompactionMinFileNum = testData.fullCompactionMinFileNum,
        });
    const auto result = manager.compact(/*fullCompaction=*/true);
    EXPECT_EQ(
        result.has_value() ? result->filesToRemove.size() : 0,
        testData.expectedFiles);
  }
}

// With deletion vectors, a full compaction of an append-only bucket rewrites
// the files from the first below the compaction file size or with a deletion
// vector, however few, as Paimon Java's does.
TEST(AppendCompactManagerTest, deletionVectors) {
  struct TestParam {
    std::vector<DataFilePtr> files;
    bool deletionVectors;
    // Files that the full compaction rewrites.
    std::vector<std::string> expectedRewrite;

    std::string debugString() const {
      return fmt::format(
          "files {}, deletionVectors {}",
          folly::toJson(fileNames(files)),
          deletionVectors);
    }
  };
  // Files 'd' have deletion vectors.
  const std::vector<TestParam> testSettings = {
      {{makeAppendFile("a", 100, 0), makeAppendFile("d", 100, 10)},
       true,
       {"d"}},
      {{makeAppendFile("a", 100, 0), makeAppendFile("d", 100, 10)}, false, {}},
      {{makeAppendFile("a", 10, 0),
        makeAppendFile("b", 100, 10),
        makeAppendFile("c", 100, 20)},
       true,
       {"a", "b", "c"}},
      {{makeAppendFile("a", 10, 0),
        makeAppendFile("b", 100, 10),
        makeAppendFile("c", 100, 20)},
       false,
       {}},
      {{makeAppendFile("a", 100, 0), makeAppendFile("b", 100, 10)}, true, {}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    folly::dynamic calls = folly::dynamic::array;
    AppendCompactManager manager(
        testData.files,
        std::make_unique<RecordingAppendRewriter>(&calls),
        {
            .compactionFileSize = 70,
            .targetFileSize = 100,
            .hasDeletionVectorFn = testData.deletionVectors
                ? std::function<bool(const DataFilePtr&)>(
                      [](const DataFilePtr& file) {
                        return file->fileName == "d";
                      })
                : nullptr,
        });
    const auto result = manager.compact(/*fullCompaction=*/true);
    if (testData.expectedRewrite.empty()) {
      EXPECT_FALSE(result.has_value());
      EXPECT_TRUE(calls.empty());
      continue;
    }
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(
        calls,
        folly::dynamic::array(
            folly::dynamic::array_range(
                testData.expectedRewrite.begin(),
                testData.expectedRewrite.end())));
  }
}

// A table may have a 'target-file-size' of 0. Its compactions that are not full
// then skip every file, as Paimon Java's do.
TEST(AppendCompactManagerTest, zeroTargetFileSize) {
  folly::dynamic calls = folly::dynamic::array;
  AppendCompactManager manager(
      {makeAppendFile("a", 10, 0), makeAppendFile("b", 10, 10)},
      std::make_unique<RecordingAppendRewriter>(&calls),
      {.minFileNum = 2, .targetFileSize = 0});
  EXPECT_FALSE(manager.compact(/*fullCompaction=*/false).has_value());
  EXPECT_TRUE(calls.empty());
}

} // namespace
} // namespace facebook::velox::connector::paimon::compact
