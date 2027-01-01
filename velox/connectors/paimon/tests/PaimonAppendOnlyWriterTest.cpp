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
#include "velox/connectors/paimon/PaimonAppendOnlyWriter.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"
#include "velox/connectors/paimon/tests/PaimonMergeReaderTestBase.h"

namespace facebook::velox::connector::paimon {
namespace {

using DataFile = PaimonCommitMessage::DataFile;
using CompactIncrement = PaimonCommitMessage::CompactIncrement;

class PaimonAppendOnlyWriterTest : public PaimonMergeReaderTestBase {
 protected:
  // Size of a row in the data files, as the writers and the metadata of the
  // files report it.
  static constexpr int64_t kRowBytes{10};

  // Statistic of the format writers: the number of rows of the file.
  static constexpr const char* kNumRowsStat{"numRows"};

  // A data file that the writer under test opened.
  struct TestFile {
    std::string name;
    RowVectorPtr rows;
    int32_t numFlushes{0};
    bool closed{false};
    bool aborted{false};
  };

  // Stands for the format writer of a data file, and tells its TestFile what
  // it is asked to do. Writes the file once it closes.
  class TestFileWriter : public dwio::common::Writer {
   public:
    TestFileWriter(
        PaimonAppendOnlyWriterTest* test,
        TestFile* file,
        PaimonRecordWriter::DataFileCallback onClose)
        : test_(test), file_(file), onClose_(std::move(onClose)) {
      setState(State::kRunning);
    }

    void write(const VectorPtr& data) override {
      file_->rows->append(data.get());
    }

    void flush() override {
      ++file_->numFlushes;
    }

    bool finish() override {
      return true;
    }

    std::unique_ptr<dwio::common::FileMetadata> close() override {
      setState(State::kClosed);
      file_->closed = true;
      onClose_(test_->writeFile(file_->name, file_->rows));
      return nullptr;
    }

    void abort() override {
      setState(State::kAborted);
      file_->aborted = true;
    }

    folly::F14FastMap<std::string, RuntimeMetric> runtimeStats()
        const override {
      return {{kNumRowsStat, RuntimeMetric(file_->rows->size())}};
    }

   private:
    PaimonAppendOnlyWriterTest* const test_;
    TestFile* const file_;
    const PaimonRecordWriter::DataFileCallback onClose_;
  };

  void TearDown() override {
    // The rows of the files are in the memory pool of the base class.
    files_.clear();
    PaimonMergeReaderTestBase::TearDown();
  }

  // Returns rows of the BIGINT column 'id'.
  RowVectorPtr makeIds(const std::vector<int64_t>& ids) {
    return makeRowVector({"id"}, {makeFlatVector<int64_t>(ids)});
  }

  // Writes 'rows' to the data file 'name' of the bucket. Returns the metadata
  // of the file without the sequence numbers of its rows.
  DataFile writeFile(const std::string& name, const RowVectorPtr& rows) {
    writeDwrfFile(
        rows,
        makeFieldIds(*rowType_),
        fmt::format("{}/{}", bucketDirectory_->getPath(), name));
    DataFile file;
    file.fileName = name;
    file.fileSize = rows->size() * kRowBytes;
    file.rowCount = rows->size();
    file.fileSource = PaimonDataFile::Source::kAppend;
    return file;
  }

  // Writes the rows of 'ids' to a data file that the bucket has before the
  // write. The sequence number of a row is its id.
  DataFile writeExistingFile(const std::vector<int64_t>& ids) {
    auto file =
        writeFile(fmt::format("existing-{}.dwrf", ids.front()), makeIds(ids));
    file.minSequenceNumber = ids.front();
    file.maxSequenceNumber = ids.back();
    return file;
  }

  // Returns the writer of a bucket of an append-only table with the table
  // options 'options'. The writer compacts the bucket if 'existingFiles', the
  // files that the bucket has before the write, is set.
  std::unique_ptr<PaimonAppendOnlyWriter> makeWriter(
      std::unordered_map<std::string, std::string> options,
      int64_t firstSequenceNumber,
      std::optional<std::vector<DataFile>> existingFiles,
      memory::MemoryPool* reclaimablePool = nullptr,
      tsan_atomic<bool>* nonReclaimableSection = nullptr) {
    options.insert({
        {PaimonTableOptions::kBucket, "1"},
        {PaimonTableOptions::kBucketKey, "id"},
    });
    std::optional<compact::InlineCompactor::Options> compactionOptions;
    if (existingFiles.has_value()) {
      compactionOptions = compact::InlineCompactor::Options{
          .tableHandle = std::make_shared<PaimonTableHandle>(
              "test-paimon",
              "paimon_table",
              /*schemaId=*/0,
              rowType_,
              makeFieldIds(*rowType_),
              PaimonTableType::kAppendOnly),
          .existingFiles = std::move(*existingFiles),
          .bucketDirectory = bucketDirectory_->getPath(),
          .connectorQueryCtx = connectorQueryCtx_.get(),
          .fileConfig = fileConfig_,
          .fileHandleFactory = &fileHandleFactory_,
      };
    }
    return std::make_unique<PaimonAppendOnlyWriter>(
        std::make_shared<PaimonInsertTableHandle>(
            "file:/warehouse/db.db/t",
            /*schemaId=*/0,
            rowType_,
            makeFieldIds(*rowType_),
            /*types=*/std::vector<std::string>{"BIGINT"},
            /*partitionKeys=*/std::vector<std::string>{},
            /*primaryKeys=*/std::vector<std::string>{},
            std::move(options),
            /*overwrite=*/true,
            /*rowKindColumn=*/std::nullopt,
            /*restore=*/nullptr,
            std::unordered_map<int64_t, PaimonTableHandle::Schema>{}),
        firstSequenceNumber,
        reclaimablePool,
        nonReclaimableSection,
        [this](PaimonRecordWriter::DataFileCallback onClose) {
          auto& file = files_.emplace_back(std::make_unique<TestFile>());
          file->name = fmt::format("data-{}.dwrf", files_.size() - 1);
          file->rows = BaseVector::create<RowVector>(rowType_, 0, pool());
          return std::make_unique<TestFileWriter>(
              this, file.get(), std::move(onClose));
        },
        [this]() { return files_.back()->rows->size() * kRowBytes; },
        std::move(compactionOptions));
  }

  // Returns the smallest and the largest sequence number of each of 'files'.
  static std::vector<std::pair<int64_t, int64_t>> sequenceNumbers(
      const std::vector<DataFile>& files) {
    std::vector<std::pair<int64_t, int64_t>> numbers;
    numbers.reserve(files.size());
    for (const auto& file : files) {
      numbers.emplace_back(file.minSequenceNumber, file.maxSequenceNumber);
    }
    return numbers;
  }

  const RowTypePtr rowType_{ROW("id", BIGINT())};
  const std::shared_ptr<common::testutil::TempDirectoryPath> bucketDirectory_{
      common::testutil::TempDirectoryPath::create()};

  // Data files that the writer under test opened, in order.
  std::vector<std::unique_ptr<TestFile>> files_;
};

// A data file rolls over at 'target-file-size' after a write, and its rows take
// the sequence numbers after those of the file before, or from 0 with data
// evolution.
TEST_F(PaimonAppendOnlyWriterTest, dataFiles) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    // Number of files that are complete after each write, and after close().
    std::vector<size_t> numFiles;
    std::vector<std::pair<int64_t, int64_t>> sequenceNumbers;

    std::string debugString() const {
      return fmt::format("options {}", fmt::join(options, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{{PaimonTableOptions::kTargetFileSize, "0 b"}},
       {1, 2, 3, 3},
       {{5, 6}, {7, 7}, {8, 10}}},
      {{{PaimonTableOptions::kTargetFileSize, "30 b"}},
       {0, 1, 2, 2},
       {{5, 7}, {8, 10}}},
      {{{PaimonTableOptions::kTargetFileSize, "31 b"}},
       {0, 0, 1, 1},
       {{5, 10}}},
      {{{PaimonTableOptions::kTargetFileSize, "1 mb"}},
       {0, 0, 0, 1},
       {{5, 10}}},
      {{{PaimonTableOptions::kTargetFileSize, "0 b"},
        {PaimonTableOptions::kDataEvolutionEnabled, "true"}},
       {1, 2, 3, 3},
       {{0, 1}, {0, 0}, {0, 2}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    files_.clear();
    const auto writer = makeWriter(
        testData.options,
        /*firstSequenceNumber=*/5,
        /*existingFiles=*/std::nullopt);
    std::vector<size_t> numFiles;
    for (const auto& ids :
         std::vector<std::vector<int64_t>>{{1, 2}, {3}, {4, 5, 6}}) {
      writer->write(makeIds(ids));
      numFiles.emplace_back(writer->dataFiles().size());
    }
    EXPECT_TRUE(writer->finish());
    EXPECT_EQ(writer->close(), nullptr);
    numFiles.emplace_back(writer->dataFiles().size());
    EXPECT_EQ(numFiles, testData.numFiles);
    EXPECT_EQ(sequenceNumbers(writer->dataFiles()), testData.sequenceNumbers);
    ASSERT_EQ(files_.size(), writer->dataFiles().size());
    for (size_t i = 0; i < files_.size(); ++i) {
      SCOPED_TRACE(files_[i]->name);
      EXPECT_TRUE(files_[i]->closed);
      EXPECT_EQ(writer->dataFiles()[i].fileName, files_[i]->name);
      EXPECT_EQ(writer->dataFiles()[i].rowCount, files_[i]->rows->size());
      EXPECT_EQ(
          writer->dataFiles()[i].fileSource, PaimonDataFile::Source::kAppend);
    }
    EXPECT_EQ(writer->compactIncrement(), CompactIncrement{});
  }
}

// Opens no data file for a write of no rows.
TEST_F(PaimonAppendOnlyWriterTest, emptyWrite) {
  const auto writer = makeWriter(
      /*options=*/{},
      /*firstSequenceNumber=*/0,
      /*existingFiles=*/std::nullopt);
  writer->write(makeIds({}));
  writer->close();
  EXPECT_THAT(files_, testing::IsEmpty());
  EXPECT_THAT(writer->dataFiles(), testing::IsEmpty());
}

// Flushes the data file that is open, if any, and leaves it open.
TEST_F(PaimonAppendOnlyWriterTest, flush) {
  const auto writer = makeWriter(
      {{PaimonTableOptions::kTargetFileSize, "20 b"}},
      /*firstSequenceNumber=*/0,
      /*existingFiles=*/std::nullopt);
  writer->flush();
  EXPECT_THAT(files_, testing::IsEmpty());

  writer->write(makeIds({1}));
  writer->flush();
  ASSERT_EQ(files_.size(), 1);
  EXPECT_EQ(files_[0]->numFlushes, 1);
  EXPECT_FALSE(files_[0]->closed);

  // The file rolls over.
  writer->write(makeIds({2}));
  EXPECT_TRUE(files_[0]->closed);
  writer->flush();
  EXPECT_EQ(files_[0]->numFlushes, 1);
}

// Memory reclaim closes the current data file, unless the writer is in a
// non-reclaimable section or has no file open. The next rows go to a new file,
// and close() still compacts all files.
TEST_F(PaimonAppendOnlyWriterTest, reclaim) {
  const auto rootPool = memory::memoryManager()->addRootPool(
      "reclaim", memory::kMaxMemory, memory::MemoryReclaimer::create());
  const auto writerPool = rootPool->addAggregateChild("writer");
  tsan_atomic<bool> nonReclaimableSection{false};
  const auto writer = makeWriter(
      {{PaimonTableOptions::kCompactionMinFileNum, "2"}},
      /*firstSequenceNumber=*/0,
      /*existingFiles=*/std::vector<DataFile>{},
      writerPool.get(),
      &nonReclaimableSection);
  const memory::ScopedMemoryArbitrationContext arbitrationContext(
      rootPool.get());
  memory::MemoryReclaimer::Stats stats;
  const auto reclaim = [&]() {
    writerPool->reclaim(/*targetBytes=*/1 << 20, /*maxWaitMs=*/0, stats);
  };
  EXPECT_FALSE(writerPool->reclaimableBytes().has_value());
  reclaim();
  EXPECT_THAT(files_, testing::IsEmpty());

  writer->write(makeIds({1, 2}));
  EXPECT_TRUE(writerPool->reclaimableBytes().has_value());
  nonReclaimableSection = true;
  reclaim();
  EXPECT_EQ(stats.numNonReclaimableAttempts, 1);
  EXPECT_THAT(writer->dataFiles(), testing::IsEmpty());
  nonReclaimableSection = false;
  reclaim();
  EXPECT_EQ(writer->dataFiles().size(), 1);
  EXPECT_FALSE(writerPool->reclaimableBytes().has_value());
  EXPECT_EQ(writer->compactIncrement(), CompactIncrement{});

  writer->write(makeIds({3}));
  writer->close();
  EXPECT_FALSE(writerPool->reclaimableBytes().has_value());
  const std::vector<std::pair<int64_t, int64_t>> expectedSequenceNumbers{
      {0, 1}, {2, 2}};
  EXPECT_EQ(sequenceNumbers(writer->dataFiles()), expectedSequenceNumbers);
  EXPECT_EQ(writer->compactIncrement().filesToRemove, writer->dataFiles());
}

// Aborts the data file that is open, and compacts nothing.
TEST_F(PaimonAppendOnlyWriterTest, abort) {
  const auto writer = makeWriter(
      {{PaimonTableOptions::kTargetFileSize, "20 b"},
       {PaimonTableOptions::kCompactionMinFileNum, "1"}},
      /*firstSequenceNumber=*/0,
      /*existingFiles=*/std::vector<DataFile>{});
  writer->write(makeIds({1, 2}));
  writer->write(makeIds({3}));
  writer->abort();
  ASSERT_EQ(files_.size(), 2);
  EXPECT_FALSE(files_[0]->aborted);
  EXPECT_TRUE(files_[1]->aborted);
  EXPECT_FALSE(files_[1]->closed);
  EXPECT_EQ(writer->compactIncrement(), CompactIncrement{});
  VELOX_ASSERT_THROW(
      writer->write(makeIds({4})), "Writer is not running: ABORTED");
}

// close() rewrites the first 'compaction.min.file-num' files of the bucket by
// sequence number, existing and new, or all files with
// 'full-compaction.delta-commits'. The new files roll over at
// 'target-file-size' after a batch of up to 'write.batch-size' rows, each of
// which comes from one of the rewritten files.
TEST_F(PaimonAppendOnlyWriterTest, compaction) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    size_t numCompacted;
    // Ids of the rows of each file that the compaction writes. The sequence
    // number of a row is its id.
    std::vector<std::vector<int64_t>> compactedIds;

    std::string debugString() const {
      return fmt::format("options {}", fmt::join(options, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{{PaimonTableOptions::kCompactionMinFileNum, "2"}},
       2,
       {{0, 1, 2, 3, 4}}},
      {{{PaimonTableOptions::kCompactionMinFileNum, "3"}},
       3,
       {{0, 1, 2, 3, 4, 5, 6, 7}}},
      // A full compaction takes the 3 files, fewer than the default of
      // 'compaction.min.file-num'.
      {{{PaimonTableOptions::kFullCompactionDeltaCommits, "1"}},
       3,
       {{0, 1, 2, 3, 4, 5, 6, 7}}},
      {{{PaimonTableOptions::kCompactionMinFileNum, "2"},
        {PaimonTableOptions::kTargetFileSize, "20 b"}},
       2,
       {{0, 1}, {2, 3, 4}}},
      {{{PaimonTableOptions::kCompactionMinFileNum, "2"},
        {PaimonTableOptions::kTargetFileSize, "20 b"},
        {PaimonTableOptions::kWriteBatchSize, "2"}},
       2,
       {{0, 1}, {2, 3}, {4}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    files_.clear();
    // The writer orders the files itself.
    const std::vector<DataFile> existingFiles{
        writeExistingFile({2, 3, 4}), writeExistingFile({0, 1})};
    const auto writer =
        makeWriter(testData.options, /*firstSequenceNumber=*/5, existingFiles);
    writer->write(makeIds({5, 6, 7}));
    EXPECT_EQ(writer->compactIncrement(), CompactIncrement{});
    writer->close();

    // Lists the new file even if the compaction rewrote it.
    const auto& dataFiles = writer->dataFiles();
    ASSERT_EQ(dataFiles.size(), 1);
    EXPECT_EQ(dataFiles[0].fileSource, PaimonDataFile::Source::kAppend);
    const std::vector<DataFile> files{
        existingFiles[1], existingFiles[0], dataFiles[0]};
    const auto& increment = writer->compactIncrement();
    EXPECT_THAT(
        increment.filesToRemove,
        testing::ElementsAreArray(
            files.begin(), files.begin() + testData.numCompacted));
    ASSERT_EQ(increment.filesToAdd.size(), testData.compactedIds.size());
    // The files of the compaction come after that of the new rows.
    ASSERT_EQ(files_.size(), 1 + increment.filesToAdd.size());
    for (size_t i = 0; i < increment.filesToAdd.size(); ++i) {
      const auto& file = increment.filesToAdd[i];
      SCOPED_TRACE(file.fileName);
      const auto& ids = testData.compactedIds[i];
      EXPECT_EQ(file.fileName, files_[i + 1]->name);
      EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kCompact);
      EXPECT_EQ(file.minSequenceNumber, ids.front());
      EXPECT_EQ(file.maxSequenceNumber, ids.back());
      velox::test::assertEqualVectors(makeIds(ids), files_[i + 1]->rows);
    }
  }
}

// abort() after a compaction that fails aborts the data file that the
// compaction was writing.
TEST_F(PaimonAppendOnlyWriterTest, abortAfterFailedCompaction) {
  std::vector<DataFile> existingFiles{
      writeExistingFile({0, 1}), writeExistingFile({2, 3})};
  existingFiles[1].fileName = "missing.dwrf";
  const auto writer = makeWriter(
      {{PaimonTableOptions::kCompactionMinFileNum, "2"}},
      /*firstSequenceNumber=*/4,
      existingFiles);
  VELOX_ASSERT_THROW(writer->close(), "missing.dwrf");
  ASSERT_EQ(files_.size(), 1);
  velox::test::assertEqualVectors(makeIds({0, 1}), files_[0]->rows);
  EXPECT_FALSE(files_[0]->aborted);
  writer->abort();
  EXPECT_TRUE(files_[0]->aborted);
}

// Leaves the files of the bucket alone if there are too few to compact.
TEST_F(PaimonAppendOnlyWriterTest, tooFewFiles) {
  const auto writer = makeWriter(
      {{PaimonTableOptions::kCompactionMinFileNum, "3"}},
      /*firstSequenceNumber=*/2,
      std::vector<DataFile>{writeExistingFile({0, 1})});
  writer->write(makeIds({2}));
  writer->close();
  EXPECT_EQ(files_.size(), 1);
  EXPECT_EQ(writer->compactIncrement(), CompactIncrement{});
}

// Adds up the statistics of the format writers of all data files, closed and
// open.
TEST_F(PaimonAppendOnlyWriterTest, runtimeStats) {
  const auto writer = makeWriter(
      {{PaimonTableOptions::kTargetFileSize, "20 b"}},
      /*firstSequenceNumber=*/0,
      /*existingFiles=*/std::nullopt);
  EXPECT_THAT(writer->runtimeStats(), testing::IsEmpty());
  writer->write(makeIds({1, 2}));
  writer->write(makeIds({3}));
  ASSERT_EQ(files_.size(), 2);
  EXPECT_TRUE(files_[0]->closed);
  EXPECT_FALSE(files_[1]->closed);
  const auto numRows = writer->runtimeStats().at(kNumRowsStat);
  EXPECT_EQ(numRows.count, 2);
  EXPECT_EQ(numRows.sum, 3);
}

} // namespace
} // namespace facebook::velox::connector::paimon
