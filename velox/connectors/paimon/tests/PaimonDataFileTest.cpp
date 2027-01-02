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
#include "velox/connectors/paimon/PaimonDataFile.h"

#include <filesystem>
#include <fstream>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/testutil/TempDirectoryPath.h"

namespace facebook::velox::connector::paimon {
namespace {

class MockFileSystem : public filesystems::FileSystem {
 public:
  MockFileSystem() : FileSystem(/*config=*/nullptr) {}

  MOCK_METHOD(std::string, name, (), (const, override));
  MOCK_METHOD(
      std::unique_ptr<ReadFile>,
      openFileForRead,
      (std::string_view, const filesystems::FileOptions&),
      (override));
  MOCK_METHOD(
      std::unique_ptr<WriteFile>,
      openFileForWrite,
      (std::string_view, const filesystems::FileOptions&),
      (override));
  MOCK_METHOD(void, remove, (std::string_view), (override));
  MOCK_METHOD(
      void,
      rename,
      (std::string_view, std::string_view, bool),
      (override));
  MOCK_METHOD(bool, exists, (std::string_view), (override));
  MOCK_METHOD(std::vector<std::string>, list, (std::string_view), (override));
  MOCK_METHOD(
      void,
      mkdir,
      (std::string_view, const filesystems::DirectoryOptions&),
      (override));
  MOCK_METHOD(void, rmdir, (std::string_view), (override));
};

TEST(PaimonDataFileTest, path) {
  PaimonCommitMessage::DataFile file;
  file.fileName = "data-1-0.parquet";
  EXPECT_EQ(
      dataFilePath("/table/bucket-0", file),
      "/table/bucket-0/data-1-0.parquet");

  file.externalPath = "s3://other/bucket-0/data-1-0.parquet";
  EXPECT_EQ(
      dataFilePath("/table/bucket-0", file),
      "s3://other/bucket-0/data-1-0.parquet");
}

TEST(PaimonDataFileTest, toPaimonDataFile) {
  PaimonCommitMessage::DataFile file;
  file.fileName = "data-1-0.zstd.parquet";
  file.fileSize = 100;
  file.rowCount = 10;
  file.minKey = "min";
  file.maxKey = "max";
  file.minSequenceNumber = 3;
  file.maxSequenceNumber = 12;
  file.schemaId = 2;
  file.level = 5;
  file.creationTimeMs = 1'700'000'000'000;
  file.deleteRowCount = 4;
  file.fileSource = PaimonDataFile::Source::kCompact;
  const auto dataFile = toPaimonDataFile(file, "/bucket-0/file");
  EXPECT_EQ(dataFile.path, "/bucket-0/file");
  EXPECT_EQ(dataFile.fileFormat, dwio::common::FileFormat::PARQUET);
  EXPECT_EQ(dataFile.size, 100);
  EXPECT_EQ(dataFile.rowCount, 10);
  EXPECT_EQ(dataFile.minKey, "min");
  EXPECT_EQ(dataFile.maxKey, "max");
  EXPECT_EQ(dataFile.minSequenceNumber, 3);
  EXPECT_EQ(dataFile.maxSequenceNumber, 12);
  EXPECT_EQ(dataFile.schemaId, 2);
  EXPECT_EQ(dataFile.level, 5);
  EXPECT_EQ(dataFile.creationTimeMs, 1'700'000'000'000);
  EXPECT_EQ(dataFile.deleteRowCount, 4);
  EXPECT_EQ(dataFile.source, PaimonDataFile::Source::kCompact);

  // Files of older writers have no source, and are not of compactions.
  file.fileSource = std::nullopt;
  EXPECT_EQ(
      toPaimonDataFile(file, "/bucket-0/file").source,
      PaimonDataFile::Source::kAppend);

  file.fileName = "data-1-0.unknown";
  VELOX_ASSERT_USER_THROW(
      toPaimonDataFile(file, "/bucket-0/file"),
      "Unknown Paimon data file format: data-1-0.unknown");

  // The format is the extension of the name, not the whole name.
  file.fileName = "parquet";
  VELOX_ASSERT_USER_THROW(
      toPaimonDataFile(file, "/bucket-0/file"),
      "Unknown Paimon data file format: parquet");
}

TEST(PaimonDataFileTest, deleteDataFile) {
  filesystems::registerLocalFileSystem();
  const auto directory = common::testutil::TempDirectoryPath::create();
  const auto bucketDirectory = directory->getPath();
  const auto addFile = [&](const std::string& name) {
    std::ofstream(bucketDirectory + "/" + name) << name;
  };
  const auto exists = [&](const std::string& name) {
    return std::filesystem::exists(bucketDirectory + "/" + name);
  };
  PaimonCommitMessage::DataFile file;
  file.fileName = "data-1-0.parquet";
  file.extraFiles = {"data-1-0.parquet.index"};
  addFile(file.fileName);
  addFile(file.extraFiles[0]);
  addFile("data-1-1.parquet");
  const auto path = dataFilePath(bucketDirectory, file);
  const auto fileSystem =
      filesystems::getFileSystem(bucketDirectory, /*config=*/nullptr);
  deleteDataFile(path, file, *fileSystem);
  EXPECT_FALSE(exists(file.fileName));
  EXPECT_FALSE(exists(file.extraFiles[0]));
  EXPECT_TRUE(exists("data-1-1.parquet"));

  // A failure to delete one of the files does not throw, or keep the others.
  addFile(file.extraFiles[0]);
  deleteDataFile(path, file, *fileSystem);
  EXPECT_FALSE(exists(file.extraFiles[0]));
}

// The extra files of a path without a directory are in no directory either.
TEST(PaimonDataFileTest, deleteDataFileWithoutDirectory) {
  PaimonCommitMessage::DataFile file;
  file.fileName = "data-1-0.parquet";
  file.extraFiles = {"data-1-0.parquet.index"};
  testing::StrictMock<MockFileSystem> fileSystem;
  EXPECT_CALL(fileSystem, remove("data-1-0.parquet"));
  EXPECT_CALL(fileSystem, remove("data-1-0.parquet.index"));
  deleteDataFile(file.fileName, file, fileSystem);
}

} // namespace
} // namespace facebook::velox::connector::paimon
