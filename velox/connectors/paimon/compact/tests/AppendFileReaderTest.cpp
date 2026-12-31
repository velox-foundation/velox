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
#include "velox/connectors/paimon/compact/AppendFileReader.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <folly/lang/Bits.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/connectors/hive/iceberg/DeletionVectorWriter.h"
#include "velox/connectors/paimon/tests/PaimonMergeReaderTestBase.h"
#include "velox/type/Filter.h"

namespace facebook::velox::connector::paimon::compact {
namespace {

class AppendFileReaderTest : public PaimonMergeReaderTestBase {
 protected:
  // Returns the handle of an append-only table of the columns 'rowType'.
  static PaimonTableHandle makeAppendTableHandle(
      const RowTypePtr& rowType,
      std::vector<std::string> partitionKeys = {}) {
    return PaimonTableHandle(
        "test-paimon",
        "paimon_table",
        /*schemaId=*/0,
        rowType,
        makeFieldIds(*rowType),
        PaimonTableType::kAppendOnly,
        std::move(partitionKeys));
  }

  // Writes 'rows' to a data file of an append-only table.
  PaimonDataFile writeFile(const RowVectorPtr& rows) {
    const auto file = exec::test::TempFilePath::create();
    writeDwrfFile(rows, makeFieldIds(*rows->rowType()), file->getPath());
    files_.push_back(file);
    PaimonDataFile dataFile;
    dataFile.path = file->getPath();
    dataFile.fileFormat = dwio::common::FileFormat::DWRF;
    dataFile.rowCount = rows->size();
    return dataFile;
  }

  // Writes the deletion vector of the rows at 'positions' of a data file as
  // Paimon Java does: a version byte, and then the length, a magic number, a
  // 32-bit RoaringBitmap and a CRC, which readers skip.
  PaimonDeletionFile writeDeletionFile(const std::vector<int64_t>& positions) {
    constexpr uint32_t kMagicNumber{1'581'511'376};
    hive::iceberg::DeletionVectorWriter writer;
    writer.addDeletedPositions(positions);
    // Positions below 2^32 form a single Roaring64 group. Dropping the group
    // count and key leaves its 32-bit RoaringBitmap.
    const auto bitmap =
        writer.serialize().substr(sizeof(uint64_t) + sizeof(uint32_t));
    const auto length = static_cast<uint32_t>(sizeof(uint32_t) + bitmap.size());
    std::string data(1, '\1');
    const auto appendInt = [&](uint32_t value) {
      value = folly::Endian::big(value);
      data.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    appendInt(length);
    appendInt(kMagicNumber);
    data += bitmap;
    appendInt(0);
    const auto file = exec::test::TempFilePath::create();
    file->append(data);
    files_.push_back(file);
    return PaimonDeletionFile(
        file->getPath(), /*offset=*/1, length, positions.size());
  }

  // Reads 'files' of the table of 'tableHandle', 'batchSize' rows at a time.
  // Returns the batches.
  std::vector<RowVectorPtr> read(
      const PaimonTableHandle& tableHandle,
      const std::vector<PaimonDataFile>& files,
      uint64_t batchSize) {
    AppendFileReader reader(
        tableHandle,
        files,
        connectorQueryCtx_.get(),
        fileConfig_,
        &fileHandleFactory_,
        /*executor=*/nullptr);
    std::vector<RowVectorPtr> batches;
    while (auto batch = reader.next(batchSize)) {
      for (const auto& column : batch->children()) {
        EXPECT_FALSE(column->isLazy());
      }
      batches.push_back(std::move(batch));
    }
    // The reader stays at its end.
    EXPECT_EQ(reader.next(batchSize), nullptr);
    return batches;
  }

  // Returns rows of the BIGINT column 'id'.
  RowVectorPtr makeIds(const std::vector<int64_t>& ids) {
    return makeRowVector({"id"}, {makeFlatVector<int64_t>(ids)});
  }

  // Checks that 'batches' have the ids 'expectedIds', in order. Tests compare
  // the batches after the last read, since the caller may keep them.
  void assertIds(
      const std::vector<std::vector<int64_t>>& expectedIds,
      const std::vector<RowVectorPtr>& batches) {
    ASSERT_EQ(batches.size(), expectedIds.size());
    for (size_t i = 0; i < batches.size(); ++i) {
      SCOPED_TRACE(fmt::format("batch {}", i));
      velox::test::assertEqualVectors(makeIds(expectedIds[i]), batches[i]);
    }
  }

  const RowTypePtr idType_{ROW("id", BIGINT())};

 private:
  // Data and deletion files, which must outlive the readers.
  std::vector<std::shared_ptr<exec::test::TempFilePath>> files_;
};

// Reads the rows of the files in the order of the files. A batch has rows of
// one file only.
TEST_F(AppendFileReaderTest, batches) {
  struct TestParam {
    uint64_t batchSize;
    std::vector<std::vector<int64_t>> expectedIds;

    std::string debugString() const {
      return fmt::format("batchSize {}", batchSize);
    }
  };
  const std::vector<TestParam> testSettings = {
      {1, {{3}, {4}, {5}, {1}, {2}, {6}}},
      {2, {{3, 4}, {5}, {1}, {2, 6}}},
      {1'000, {{3, 4, 5}, {1}, {2, 6}}},
  };
  const std::vector<PaimonDataFile> files{
      writeFile(makeIds({3, 4, 5})),
      writeFile(makeIds({1})),
      writeFile(makeIds({2, 6}))};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    assertIds(
        testData.expectedIds,
        read(makeAppendTableHandle(idType_), files, testData.batchSize));
  }
}

// A compaction must keep every row, so the reader ignores the filters and the
// sample rate of the table handle.
TEST_F(AppendFileReaderTest, ignoresFilters) {
  common::SubfieldFilters subfieldFilters;
  subfieldFilters.emplace(
      common::Subfield("id"),
      std::make_shared<common::BigintRange>(2, 2, /*nullAllowed=*/false));
  const PaimonTableHandle tableHandle(
      "test-paimon",
      "paimon_table",
      /*schemaId=*/0,
      idType_,
      makeFieldIds(*idType_),
      PaimonTableType::kAppendOnly,
      /*partitionKeys=*/{},
      /*options=*/{},
      std::move(subfieldFilters),
      /*remainingFilter=*/
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(), Variant(false)),
      /*filterColumnHandles=*/{},
      /*sampleRate=*/0.01);
  assertIds(
      {{1, 2, 3}},
      read(tableHandle, {writeFile(makeIds({1, 2, 3}))}, /*batchSize=*/10));
}

// Leaves out the rows that the deletion file of a file deletes. A batch, or a
// whole file, that loses all its rows does not end the read.
TEST_F(AppendFileReaderTest, deletedRows) {
  std::vector<PaimonDataFile> files{
      writeFile(makeIds({1, 2, 3, 4, 5})),
      writeFile(makeIds({6, 7})),
      writeFile(makeIds({8}))};
  files[0].deletionFile = writeDeletionFile({0, 1, 3});
  files[1].deletionFile = writeDeletionFile({0, 1});
  struct TestParam {
    uint64_t batchSize;
    std::vector<std::vector<int64_t>> expectedIds;

    std::string debugString() const {
      return fmt::format("batchSize {}", batchSize);
    }
  };
  const std::vector<TestParam> testSettings = {
      {2, {{3}, {5}, {8}}},
      {1'000, {{3, 5}, {8}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    assertIds(
        testData.expectedIds,
        read(makeAppendTableHandle(idType_), files, testData.batchSize));
  }
}

// The files of a bucket store the value of its partition, which the compacted
// files must store too, so the reader returns it like any other column.
TEST_F(AppendFileReaderTest, partitionColumns) {
  const auto rows = makeRowVector(
      {"id", "dt"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<std::string>({"2026-12-28", "2026-12-28"})});
  const auto batches = read(
      makeAppendTableHandle(rows->rowType(), {"dt"}), {writeFile(rows)}, 10);
  ASSERT_EQ(batches.size(), 1);
  velox::test::assertEqualVectors(rows, batches[0]);
}

// Returns timestamps with all their digits, whatever precision the session
// reads them with: milliseconds here, the default.
TEST_F(AppendFileReaderTest, timestamps) {
  const auto rows = makeRowVector(
      {"ts"},
      {makeFlatVector<Timestamp>(
          {Timestamp(1, 123'456'789), Timestamp(2, 1'000)})});
  const auto batches = read(
      makeAppendTableHandle(rows->rowType()),
      {writeFile(rows)},
      /*batchSize=*/10);
  ASSERT_EQ(batches.size(), 1);
  velox::test::assertEqualVectors(rows, batches[0]);
}

// Reads a file that was written before the table changed its schema in the
// current one: casts the columns whose types changed, and reads the columns
// that the file lacks as null.
TEST_F(AppendFileReaderTest, olderSchema) {
  const auto oldRows = makeRowVector(
      {"id", "value"},
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int32_t>({10, 20})});
  const auto newRows = makeRowVector(
      {"id", "value", "name"},
      {makeFlatVector<int64_t>({3}),
       makeFlatVector<int64_t>({30}),
       makeFlatVector<std::string>({"c"})});
  constexpr int64_t kOldSchemaId{0};
  constexpr int64_t kNewSchemaId{1};
  const auto& oldType = oldRows->rowType();
  const auto& newType = newRows->rowType();
  const PaimonTableHandle tableHandle(
      "test-paimon",
      "paimon_table",
      kNewSchemaId,
      newType,
      makeFieldIds(*newType),
      PaimonTableType::kAppendOnly,
      /*partitionKeys=*/{},
      /*options=*/{},
      /*subfieldFilters=*/{},
      /*remainingFilter=*/nullptr,
      /*filterColumnHandles=*/{},
      /*sampleRate=*/1.0,
      /*dbName=*/"",
      /*primaryKeys=*/{},
      {{kOldSchemaId, {oldType, makeFieldIds(*oldType), {"BIGINT", "INT"}}},
       {kNewSchemaId,
        {newType, makeFieldIds(*newType), {"BIGINT", "BIGINT", "STRING"}}}});
  std::vector<PaimonDataFile> files{writeFile(oldRows), writeFile(newRows)};
  files[0].schemaId = kOldSchemaId;
  files[1].schemaId = kNewSchemaId;
  const auto batches = read(tableHandle, files, /*batchSize=*/10);
  ASSERT_EQ(batches.size(), 2);
  velox::test::assertEqualVectors(
      makeRowVector(
          {"id", "value", "name"},
          {makeFlatVector<int64_t>({1, 2}),
           makeFlatVector<int64_t>({10, 20}),
           makeNullConstant(TypeKind::VARCHAR, 2)}),
      batches[0]);
  velox::test::assertEqualVectors(newRows, batches[1]);
}

TEST_F(AppendFileReaderTest, primaryKeyTable) {
  VELOX_ASSERT_THROW(
      read(
          *makeTableHandle(idType_, /*options=*/{}),
          {writeFile(makeIds({1}))},
          /*batchSize=*/10),
      "(PRIMARY_KEY vs. APPEND_ONLY)");
}

} // namespace
} // namespace facebook::velox::connector::paimon::compact
