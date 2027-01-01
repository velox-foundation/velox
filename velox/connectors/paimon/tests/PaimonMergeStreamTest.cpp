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
#include "velox/connectors/paimon/PaimonMergeStream.h"

#include <fmt/ranges.h>
#include <folly/lang/Bits.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <fstream>
#include <limits>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/connectors/common/FileDataSource.h"
#include "velox/connectors/hive/iceberg/DeletionVectorWriter.h"
#include "velox/connectors/paimon/PaimonConfig.h"
#include "velox/connectors/paimon/PaimonSplitReader.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/expression/Expr.h"

namespace facebook::velox::connector::paimon {
namespace {

const std::string kConnectorId{"test-paimon"};

// Table handle of the merge reads, which read the merge columns of a file, as
// PaimonSplitReader::openMergeStreams() builds it.
class MergeTableHandle final : public connector::FileTableHandle {
 public:
  MergeTableHandle(
      const connector::FileTableHandle& tableHandle,
      RowTypePtr mergeType)
      : connector::FileTableHandle(
            tableHandle.connectorId(),
            tableHandle.name(),
            tableHandle.dbName(),
            /*subfieldFilters=*/{},
            /*remainingFilter=*/nullptr,
            std::move(mergeType),
            tableHandle.tableParameters(),
            /*sampleRate=*/1.0,
            /*requiredSubfieldsComplete=*/false) {}

  std::vector<connector::FileColumnHandlePtr> filterColumnHandles()
      const override {
    return {};
  }
};

// Reads the columns of a file by name. If 'filtered', returns the positions of
// the rows in the file in a column after the others, as the merge reads do.
class RowNumberFileReader final : public connector::FileSplitReader {
 public:
  template <typename... Args>
  explicit RowNumberFileReader(bool filtered, Args&&... args)
      : connector::FileSplitReader(std::forward<Args>(args)...) {
    if (filtered) {
      baseRowReaderOpts_.setRowNumberColumnInfo(
          dwio::common::RowNumberColumnInfo{
              .insertPosition = readerOutputType_->size(),
              .name = std::string(PaimonMergeStream::kRowNumberColumn)});
    }
  }
};

class PaimonMergeStreamTest : public exec::test::HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    queryCtx_ = core::QueryCtx::create();
    connectorQueryCtx_ =
        ConnectorQueryCtx::Builder()
            .operatorPool(pool())
            .connectorPool(rootPool_.get())
            .sessionProperties(sessionProperties_.get())
            .expressionEvaluator(
                std::make_unique<exec::SimpleExpressionEvaluator>(
                    queryCtx_.get(), pool()))
            .queryId("PaimonMergeStreamTest")
            .taskId("PaimonMergeStreamTest")
            .planNodeId("scan")
            .build();
  }

  void TearDown() override {
    connectorQueryCtx_.reset();
    queryCtx_.reset();
    HiveConnectorTestBase::TearDown();
  }

  // Returns the handle of a primary-key table of 'rowType'.
  static std::shared_ptr<PaimonTableHandle> makeTableHandle(
      const RowTypePtr& rowType,
      const std::vector<std::string>& primaryKeys,
      const std::vector<std::string>& partitionKeys = {},
      std::unordered_map<std::string, std::string> options = {}) {
    std::vector<PaimonFieldId> fieldIds;
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      fieldIds.push_back({.id = static_cast<int32_t>(i), .children = {}});
    }
    return std::make_shared<PaimonTableHandle>(
        kConnectorId,
        "paimon_table",
        /*schemaId=*/0,
        rowType,
        std::move(fieldIds),
        PaimonTableType::kPrimaryKey,
        partitionKeys,
        std::move(options),
        common::SubfieldFilters{},
        /*remainingFilter=*/nullptr,
        std::vector<connector::FileColumnHandlePtr>{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        primaryKeys);
  }

  // Returns the layout of the merge columns of 'tableHandle' followed by
  // 'valueColumns'.
  static std::shared_ptr<const PaimonMergeLayout> makeLayout(
      const PaimonTableHandle& tableHandle,
      const RowTypePtr& valueColumns) {
    return std::make_shared<const PaimonMergeLayout>(
        PaimonMergeLayout::create(tableHandle, valueColumns));
  }

  // Writes 'rows' to a DWRF file in the layout of Paimon primary-key files,
  // [_KEY_<key> for each of 'keys', _SEQUENCE_NUMBER, _VALUE_KIND, table
  // columns], and returns its data file. Rows are inserts unless 'rowKinds'
  // says otherwise. 'lowerCaseSystemColumns' names _SEQUENCE_NUMBER and
  // _VALUE_KIND in lowercase, as readers that read file column names as
  // lowercase return them.
  PaimonDataFile writeFile(
      const std::vector<std::string>& keys,
      const RowVectorPtr& rows,
      const std::vector<int64_t>& sequenceNumbers,
      const std::vector<PaimonRowKind>& rowKinds = {},
      bool lowerCaseSystemColumns = false) {
    VELOX_CHECK_EQ(sequenceNumbers.size(), rows->size());
    std::vector<int8_t> valueKinds(
        rows->size(), static_cast<int8_t>(PaimonRowKind::kInsert));
    if (!rowKinds.empty()) {
      VELOX_CHECK_EQ(rowKinds.size(), rows->size());
      std::transform(
          rowKinds.begin(), rowKinds.end(), valueKinds.begin(), [](auto kind) {
            return static_cast<int8_t>(kind);
          });
    }
    std::vector<std::string> names;
    std::vector<VectorPtr> columns;
    for (const auto& key : keys) {
      names.push_back(fmt::format("_KEY_{}", key));
      columns.push_back(rows->childAt(key));
    }
    names.emplace_back(
        lowerCaseSystemColumns ? "_sequence_number" : "_SEQUENCE_NUMBER");
    columns.push_back(makeFlatVector<int64_t>(sequenceNumbers));
    names.emplace_back(lowerCaseSystemColumns ? "_value_kind" : "_VALUE_KIND");
    columns.push_back(makeFlatVector<int8_t>(valueKinds));
    const auto& rowType = rows->rowType();
    names.insert(names.end(), rowType->names().begin(), rowType->names().end());
    columns.insert(
        columns.end(), rows->children().begin(), rows->children().end());
    auto file = writeToFile(makeRowVector(names, columns));

    PaimonDataFile dataFile;
    dataFile.path = file->getPath();
    dataFile.fileFormat = dwio::common::FileFormat::DWRF;
    dataFile.rowCount = rows->size();
    dataFile.minSequenceNumber =
        *std::min_element(sequenceNumbers.begin(), sequenceNumbers.end());
    dataFile.maxSequenceNumber =
        *std::max_element(sequenceNumbers.begin(), sequenceNumbers.end());
    files_.push_back(std::move(file));
    return dataFile;
  }

  // Writes a deletion vector of 'positions' into an index file as Paimon Java
  // does: a version byte, then a version 2 frame of [length][magic][Roaring64
  // bitmap][CRC]. Returns its deletion file.
  PaimonDeletionFile writeDeletionVector(
      const std::vector<int64_t>& positions) {
    hive::iceberg::DeletionVectorWriter writer;
    writer.addDeletedPositions(positions);
    const auto bitmap = writer.serialize();
    const auto appendInt = [](std::string& data, uint32_t value, bool big) {
      value = big ? folly::Endian::big(value) : folly::Endian::little(value);
      data.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    std::string data(1, '\1');
    const auto offset = data.size();
    const auto frameLength =
        static_cast<uint32_t>(sizeof(uint32_t) + bitmap.size());
    appendInt(data, frameLength, /*big=*/true);
    appendInt(data, 1'681'511'377, /*big=*/false);
    data += bitmap;
    // Paimon Java skips the CRC on read, so leave it zero.
    appendInt(data, 0, /*big=*/true);
    auto file = exec::test::TempFilePath::create();
    {
      std::ofstream out(file->getPath(), std::ios::binary);
      out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    PaimonDeletionFile deletionFile(
        file->getPath(),
        offset,
        frameLength + 8,
        writer.numDistinctPositions());
    files_.push_back(std::move(file));
    return deletionFile;
  }

  // Opens the merge stream of 'dataFile', the file at 'fileIndex' of a split,
  // which reads the columns of 'layout' 'batchSize' rows at a time, as
  // PaimonSplitReader::openMergeStreams() does, but binds the columns of the
  // file by name: the files written here have no field IDs. A stream with
  // 'filters' reads only the rows that pass them. 'dataFile' must outlive the
  // stream.
  std::unique_ptr<PaimonMergeStream> openStream(
      size_t fileIndex,
      const PaimonDataFile& dataFile,
      const PaimonTableHandle& tableHandle,
      const std::shared_ptr<const PaimonMergeLayout>& layout,
      uint64_t batchSize,
      const common::SubfieldFilters& filters = {}) {
    const bool filtered = !filters.empty();
    auto reader = std::make_unique<RowNumberFileReader>(
        filtered,
        std::make_shared<connector::FileConnectorSplit>(
            kConnectorId,
            dataFile.path,
            dataFile.fileFormat,
            /*_start=*/0,
            /*_length=*/std::numeric_limits<uint64_t>::max(),
            /*splitWeight=*/0,
            /*cacheable=*/true,
            /*_properties=*/std::nullopt,
            /*_partitionKeys=*/
            std::unordered_map<std::string, std::optional<std::string>>{},
            dwio::common::ColumnMappingMode::kName),
        std::make_shared<MergeTableHandle>(tableHandle, layout->type),
        &partitionKeys_,
        connectorQueryCtx_.get(),
        fileConfig_,
        layout->type,
        ioStats_,
        metadataIoStats_,
        connectorIoStats_,
        &fileHandleFactory_,
        /*ioExecutor=*/nullptr,
        connector::FileDataSource::makeScanSpec(
            layout->type,
            /*outputSubfields=*/{},
            filters,
            layout->type,
            /*partitionKeys=*/{},
            /*infoColumns=*/{},
            /*specialColumns=*/{},
            /*disableStatsBasedFilterReorder=*/false,
            pool()));
    reader->initialize(/*randomSkip=*/nullptr, /*remainingFilterColumns=*/{});
    reader->prepareSplit(/*metadataFilter=*/nullptr, runtimeStats_);
    auto deletionVectorReader = dataFile.deletionFile.has_value()
        ? std::make_unique<PaimonDeletionVectorReader>(
              *dataFile.deletionFile,
              pool(),
              fileConfig_->config(),
              /*tokenProvider=*/nullptr)
        : nullptr;
    return std::make_unique<PaimonMergeStream>(
        fileIndex,
        dataFile,
        std::move(reader),
        std::move(deletionVectorReader),
        layout,
        filtered,
        batchSize,
        runtimeStats_,
        pool());
  }

  const std::shared_ptr<config::ConfigBase> sessionProperties_{
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{})};
  const std::shared_ptr<const PaimonConfig> fileConfig_{
      std::make_shared<PaimonConfig>(std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{}))};
  const std::unordered_map<std::string, connector::FileColumnHandlePtr>
      partitionKeys_;
  const std::shared_ptr<io::IoStatistics> ioStats_{
      std::make_shared<io::IoStatistics>()};
  const std::shared_ptr<io::IoStatistics> metadataIoStats_{
      std::make_shared<io::IoStatistics>()};
  const std::shared_ptr<IoStats> connectorIoStats_{std::make_shared<IoStats>()};

  FileHandleFactory fileHandleFactory_{
      std::make_unique<SimpleLRUCache<FileHandleKey, FileHandle>>(0),
      std::make_unique<FileHandleGenerator>()};
  dwio::common::RuntimeStats runtimeStats_;
  std::shared_ptr<core::QueryCtx> queryCtx_;
  std::unique_ptr<ConnectorQueryCtx> connectorQueryCtx_;
  // Data and deletion files, which must outlive the streams that read them.
  std::vector<std::shared_ptr<exec::test::TempFilePath>> files_;
};

// The layout holds the merge columns, which are the primary keys that are not
// partition columns, the sequence fields, _SEQUENCE_NUMBER and _VALUE_KIND, and
// then the value columns. All before _VALUE_KIND order rows.
TEST_F(PaimonMergeStreamTest, layout) {
  const auto rowType = ROW(
      {{"dt", VARCHAR()},
       {"id", BIGINT()},
       {"ts", BIGINT()},
       {"total", BIGINT()},
       {"name", VARCHAR()}});
  const auto tableHandle = makeTableHandle(
      rowType,
      /*primaryKeys=*/{"dt", "id"},
      /*partitionKeys=*/{"dt"},
      {{"sequence.field", "ts"}, {"sequence.field.sort-order", "descending"}});
  {
    const auto layout = PaimonMergeLayout::create(
        *tableHandle, ROW({{"total", BIGINT()}, {"name", VARCHAR()}}));
    EXPECT_EQ(
        *layout.type,
        *ROW(
            {{"id", BIGINT()},
             {"ts", BIGINT()},
             {"_SEQUENCE_NUMBER", BIGINT()},
             {"_VALUE_KIND", TINYINT()},
             {"total", BIGINT()},
             {"name", VARCHAR()}}));
    EXPECT_EQ(layout.numKeys, 1u);
    EXPECT_EQ(layout.sequenceNumberChannel(), 2u);
    EXPECT_EQ(layout.valueKindChannel(), 3u);
    ASSERT_EQ(layout.compareFlags.size(), 3u);
    EXPECT_TRUE(layout.compareFlags[0].ascending);
    EXPECT_FALSE(layout.compareFlags[1].ascending);
    EXPECT_TRUE(layout.compareFlags[2].ascending);
    for (const auto& flags : layout.compareFlags) {
      EXPECT_TRUE(flags.nullsFirst);
    }
  }

  // A key or a sequence field is already a merge column.
  VELOX_ASSERT_THROW(
      PaimonMergeLayout::create(*tableHandle, ROW({{"id", BIGINT()}})),
      "Duplicate Paimon merge column: id");
  VELOX_ASSERT_THROW(
      PaimonMergeLayout::create(*tableHandle, ROW({{"ts", BIGINT()}})),
      "Duplicate Paimon merge column: ts");
}

// A stream returns the rows of its file in file order and skips the rows its
// deletion vector deletes. If its reader skips rows by a filter and returns row
// numbers, the stream takes the file position of each row from them and applies
// the deletion vector at those positions. A file whose statistics rule out
// every row is skipped without reading.
TEST_F(PaimonMergeStreamTest, readRows) {
  const auto rowType = ROW({{"id", BIGINT()}, {"total", BIGINT()}});
  const auto tableHandle = makeTableHandle(rowType, {"id"});
  const auto layout = makeLayout(*tableHandle, ROW({{"total", BIGINT()}}));
  const auto totalChannel = layout->type->getChildIdx("total");
  // Ids 1 to 10 at rows 0 to 9, with totals of 10 times the id.
  const auto rows = makeRowVector(
      {"id", "total"},
      {makeFlatVector<int64_t>(10, [](auto row) { return row + 1; }),
       makeFlatVector<int64_t>(10, [](auto row) { return (row + 1) * 10; })});

  struct TestParam {
    // Filter on the ids the reader keeps, or null to keep every row.
    std::shared_ptr<const common::Filter> idFilter;
    std::vector<int64_t> deletedRows;
    std::vector<uint64_t> expectedFileRows;
    bool skipsFile;

    std::string debugString() const {
      return fmt::format(
          "ids {}, deletedRows [{}]",
          idFilter != nullptr ? idFilter->toString() : "all",
          fmt::join(deletedRows, ", "));
    }
  };
  const auto idRange = [](int64_t lower, int64_t upper) {
    return std::make_shared<common::BigintRange>(lower, upper, false);
  };
  // Batches of 3 rows. Deleting rows 3 to 5 deletes the whole second batch.
  // Ids 3 to 8 keep 1 row of the first batch and none of the last. Ids 1, 3, 5
  // and 6 keep rows 0 and 2 of the first batch, so the deletion vector applies
  // across the skipped row 1. Id 10 keeps no row of the first three batches,
  // so the stream reads past them to the last row.
  const std::vector<TestParam> testSettings{
      {nullptr, {}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, false},
      {nullptr, {0, 3, 4, 5, 9}, {1, 2, 6, 7, 8}, false},
      {nullptr, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {}, false},
      {idRange(3, 8), {}, {2, 3, 4, 5, 6, 7}, false},
      {idRange(3, 8), {0, 3, 5, 6, 9}, {2, 4, 7}, false},
      {common::createBigintValues({1, 3, 5, 6}, false),
       {1, 2, 4},
       {0, 5},
       false},
      {idRange(9, 9), {8}, {}, false},
      {idRange(10, 10), {}, {9}, false},
      {idRange(20, 30), {}, {}, true},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto dataFile = writeFile({"id"}, rows, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    if (!testData.deletedRows.empty()) {
      dataFile.deletionFile = writeDeletionVector(testData.deletedRows);
    }
    common::SubfieldFilters filters;
    if (testData.idFilter != nullptr) {
      filters.emplace(common::Subfield("id"), testData.idFilter->clone());
    }
    const auto numSkippedSplits = runtimeStats_.skippedSplits;
    auto stream = openStream(
        0,
        dataFile,
        *tableHandle,
        layout,
        /*batchSize=*/3,
        filters);
    EXPECT_EQ(
        runtimeStats_.skippedSplits - numSkippedSplits,
        testData.skipsFile ? 1 : 0);
    std::vector<uint64_t> fileRows;
    std::vector<int64_t> totals;
    while (stream->hasData()) {
      if (testData.idFilter == nullptr) {
        // The stream has moved past every row before the current one.
        EXPECT_EQ(stream->numConsumedRows(), stream->fileRow());
      }
      fileRows.push_back(stream->fileRow());
      totals.push_back(stream->batch()
                           ->childAt(totalChannel)
                           ->asChecked<SimpleVector<int64_t>>()
                           ->valueAt(stream->row()));
      stream->pop();
    }
    EXPECT_EQ(fileRows, testData.expectedFileRows);
    std::vector<int64_t> expectedTotals;
    expectedTotals.reserve(testData.expectedFileRows.size());
    for (const auto fileRow : testData.expectedFileRows) {
      expectedTotals.push_back(static_cast<int64_t>(fileRow + 1) * 10);
    }
    EXPECT_EQ(totals, expectedTotals);
    // The reads scan every row of a file that its statistics keep.
    EXPECT_EQ(stream->numConsumedRows(), testData.skipsFile ? 0 : rows->size());
  }
}

// A stream whose reader skips rows applies the deletion vector when the file
// rows that a batch spans take two words of the deletion bitmap. The first
// batch starts at row 1 and the second at row 101. Rows 1 and 65 are deleted,
// at offsets 0 and 64 of the first batch, and the same offsets of the second
// batch hold rows that are not.
TEST_F(PaimonMergeStreamTest, sparseDeletionVector) {
  const auto rows = makeRowVector(
      {"id"}, {makeFlatVector<int64_t>(200, [](auto row) { return row; })});
  const auto table = makeTableHandle(rows->rowType(), {"id"});
  auto dataFile =
      writeFile({"id"}, rows, std::vector<int64_t>(rows->size(), 1));
  dataFile.deletionFile =
      writeDeletionVector({0, 1, 64, 65, 98, 103, 166, 199});
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("id"),
      common::createBigintValues(
          {1, 64, 65, 66, 99, 101, 164, 165, 166, 199}, false));
  auto stream = openStream(
      0,
      dataFile,
      *table,
      makeLayout(*table, ROW({}, {})),
      /*batchSize=*/100,
      filters);
  std::vector<uint64_t> fileRows;
  while (stream->hasData()) {
    fileRows.push_back(stream->fileRow());
    stream->pop();
  }
  EXPECT_THAT(fileRows, testing::ElementsAre(66, 99, 101, 164, 165));
  EXPECT_EQ(stream->numConsumedRows(), rows->size());
}

// A batch that a caller holds keeps its rows when the stream reads the next
// one, also when the reads filter rows.
TEST_F(PaimonMergeStreamTest, heldBatch) {
  const auto rows =
      makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3, 4})});
  const auto tableHandle = makeTableHandle(rows->rowType(), {"id"});
  const auto layout = makeLayout(*tableHandle, ROW({}, {}));
  const auto dataFile = writeFile({"id"}, rows, {1, 2, 3, 4});
  for (bool filtered : {false, true}) {
    SCOPED_TRACE(fmt::format("filtered {}", filtered));
    common::SubfieldFilters filters;
    if (filtered) {
      // Keeps every row.
      filters.emplace(
          common::Subfield("id"),
          std::make_unique<common::BigintRange>(1, 4, false));
    }
    auto stream = openStream(
        0,
        dataFile,
        *tableHandle,
        layout,
        /*batchSize=*/2,
        filters);
    const auto heldBatch = stream->batch();
    stream->pop();
    stream->pop();
    ASSERT_TRUE(stream->hasData());
    EXPECT_EQ(stream->fileRow(), 2);
    test::assertEqualVectors(
        makeFlatVector<int64_t>({1, 2}), heldBatch->childAt(0));
    test::assertEqualVectors(
        makeFlatVector<int64_t>({3, 4}), stream->batch()->childAt(0));
  }
}

// A stream that reads every row fails on a file with more rows than its
// metadata counts at the batch past the count, and on one with fewer at the
// end of the file. A stream that filters rows also fails on a row past the
// count, but cannot tell that the file has fewer rows.
TEST_F(PaimonMergeStreamTest, rowCount) {
  const auto rows = makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3})});
  const auto tableHandle = makeTableHandle(rows->rowType(), {"id"});
  const auto layout = makeLayout(*tableHandle, ROW({}, {}));
  auto dataFile = writeFile({"id"}, rows, {1, 2, 3});

  struct TestParam {
    // Number of rows in the metadata of the file, which has 3.
    uint64_t rowCount;
    // True to read only the last row by a filter.
    bool filtered;
    bool fails;

    std::string debugString() const {
      return fmt::format("rowCount {}, filtered {}", rowCount, filtered);
    }
  };
  const std::vector<TestParam> testSettings{
      {2, false, true},
      {4, false, true},
      {2, true, true},
      {4, true, false},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    dataFile.rowCount = testData.rowCount;
    common::SubfieldFilters filters;
    if (testData.filtered) {
      filters.emplace(
          common::Subfield("id"),
          std::make_unique<common::BigintRange>(3, 3, false));
    }
    const auto countRows = [&]() {
      auto stream = openStream(
          0,
          dataFile,
          *tableHandle,
          layout,
          /*batchSize=*/3,
          filters);
      int32_t numRows{0};
      while (stream->hasData()) {
        ++numRows;
        stream->pop();
      }
      return numRows;
    };
    if (testData.fails) {
      VELOX_ASSERT_USER_THROW(
          countRows(),
          fmt::format(
              "(3 vs. {}) Paimon data file row count must match its metadata: "
              "{}",
              testData.rowCount,
              dataFile.path));
    } else {
      EXPECT_EQ(countRows(), 1);
    }
  }
}

// hasSameKey() compares every key column of the current row with a row of
// another stream, and no other column.
TEST_F(PaimonMergeStreamTest, hasSameKey) {
  const auto rowType =
      ROW({{"id", BIGINT()}, {"part", VARCHAR()}, {"total", BIGINT()}});
  const std::vector<std::string> keys{"id", "part"};
  const auto tableHandle = makeTableHandle(rowType, keys);
  const auto layout = makeLayout(*tableHandle, ROW({{"total", BIGINT()}}));
  // Key (1, b) differs from (1, a) in its second column only, and from (2, b)
  // in its first. The rows of key (1, a) differ in sequence number and total.
  const auto olderFile = writeFile(
      keys,
      makeRowVector(
          {"id", "part", "total"},
          {makeFlatVector<int64_t>({1, 1, 2}),
           makeFlatVector<std::string>({"a", "b", "b"}),
           makeFlatVector<int64_t>({10, 11, 20})}),
      {1, 2, 3});
  const auto newerFile = writeFile(
      keys,
      makeRowVector(
          {"id", "part", "total"},
          {makeFlatVector<int64_t>({1, 2}),
           makeFlatVector<std::string>({"a", "b"}),
           makeFlatVector<int64_t>({12, 21})}),
      {4, 5});
  auto older = openStream(0, olderFile, *tableHandle, layout, /*batchSize=*/10);
  auto newer = openStream(1, newerFile, *tableHandle, layout, /*batchSize=*/10);
  const auto& olderBatch = *older->batch();

  // 'newer' is at key (1, a).
  EXPECT_TRUE(newer->hasSameKey(olderBatch, 0));
  EXPECT_FALSE(newer->hasSameKey(olderBatch, 1));
  EXPECT_FALSE(newer->hasSameKey(olderBatch, 2));

  newer->pop();
  // 'newer' is at key (2, b).
  EXPECT_FALSE(newer->hasSameKey(olderBatch, 0));
  EXPECT_FALSE(newer->hasSameKey(olderBatch, 1));
  EXPECT_TRUE(newer->hasSameKey(olderBatch, 2));
}

// rowKind() returns the _VALUE_KIND of the current row, and isRetract() is true
// for DELETE and UPDATE_BEFORE rows.
TEST_F(PaimonMergeStreamTest, rowKind) {
  const auto rowType = ROW({{"id", BIGINT()}});
  const auto tableHandle = makeTableHandle(rowType, {"id"});
  const auto layout = makeLayout(*tableHandle, ROW({}, {}));
  const std::vector<PaimonRowKind> rowKinds{
      PaimonRowKind::kInsert,
      PaimonRowKind::kUpdateBefore,
      PaimonRowKind::kUpdateAfter,
      PaimonRowKind::kDelete};
  const auto dataFile = writeFile(
      {"id"},
      makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2, 3, 4})}),
      {1, 2, 3, 4},
      rowKinds);
  auto stream = openStream(0, dataFile, *tableHandle, layout, /*batchSize=*/10);
  for (const auto kind : rowKinds) {
    SCOPED_TRACE(fmt::format("{}", kind));
    ASSERT_TRUE(stream->hasData());
    EXPECT_EQ(stream->rowKind(), kind);
    EXPECT_EQ(
        stream->isRetract(),
        kind == PaimonRowKind::kUpdateBefore || kind == PaimonRowKind::kDelete);
    stream->pop();
  }
  EXPECT_FALSE(stream->hasData());
}

// Rows order by key, then by sequence fields and then by sequence number. Rows
// that tie order by file index.
TEST_F(PaimonMergeStreamTest, compare) {
  {
    const auto rowType = ROW({{"id", BIGINT()}});
    const auto tableHandle = makeTableHandle(rowType, {"id"});
    const auto layout = makeLayout(*tableHandle, ROW({}, {}));
    const auto ids = makeFlatVector<int64_t>({1, 2});
    const auto olderFile =
        writeFile({"id"}, makeRowVector({"id"}, {ids}), {5, 5});
    const auto newerFile =
        writeFile({"id"}, makeRowVector({"id"}, {ids}), {6, 5});
    auto older =
        openStream(0, olderFile, *tableHandle, layout, /*batchSize=*/10);
    auto newer =
        openStream(1, newerFile, *tableHandle, layout, /*batchSize=*/10);

    // Key 1 with sequence numbers 5 and 6.
    EXPECT_LT(older->compare(*newer), 0);
    EXPECT_GT(newer->compare(*older), 0);

    older->pop();
    // Key 2 against key 1.
    EXPECT_GT(older->compare(*newer), 0);
    EXPECT_LT(newer->compare(*older), 0);

    newer->pop();
    // Key 2 with sequence number 5 in both files.
    EXPECT_LT(older->compare(*newer), 0);
    EXPECT_GT(newer->compare(*older), 0);
  }

  // A descending sequence field orders the rows of a key before their
  // sequence numbers do.
  {
    const auto rowType = ROW({{"id", BIGINT()}, {"ts", BIGINT()}});
    const auto tableHandle = makeTableHandle(
        rowType,
        {"id"},
        /*partitionKeys=*/{},
        {{"sequence.field", "ts"},
         {"sequence.field.sort-order", "descending"}});
    const auto layout = makeLayout(*tableHandle, ROW({}, {}));
    const auto olderFile = writeFile(
        {"id"},
        makeRowVector(
            {"id", "ts"},
            {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({10})}),
        {1});
    const auto newerFile = writeFile(
        {"id"},
        makeRowVector(
            {"id", "ts"},
            {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({20})}),
        {2});
    auto older =
        openStream(0, olderFile, *tableHandle, layout, /*batchSize=*/10);
    auto newer =
        openStream(1, newerFile, *tableHandle, layout, /*batchSize=*/10);
    EXPECT_GT(older->compare(*newer), 0);
    EXPECT_LT(newer->compare(*older), 0);
  }
}

// The files of a split can differ in format, and so can the names their
// readers return for _SEQUENCE_NUMBER and _VALUE_KIND. Streams whose layouts
// differ only in those names compare rows and match keys by column index.
TEST_F(PaimonMergeStreamTest, systemColumnCasing) {
  const auto rowType = ROW({{"id", BIGINT()}});
  const auto tableHandle = makeTableHandle(rowType, {"id"});
  const auto upperCaseLayout = makeLayout(*tableHandle, ROW({}, {}));
  auto lowerCaseLayout = std::make_shared<PaimonMergeLayout>(*upperCaseLayout);
  lowerCaseLayout->type = ROW(
      {{"id", BIGINT()},
       {"_sequence_number", BIGINT()},
       {"_value_kind", TINYINT()}});
  const auto rows = makeRowVector({"id"}, {makeFlatVector<int64_t>({1})});
  const auto olderFile = writeFile({"id"}, rows, {1});
  const auto newerFile = writeFile(
      {"id"},
      rows,
      {2},
      /*rowKinds=*/{},
      /*lowerCaseSystemColumns=*/true);
  // The newer file comes first in the split, so only the sequence numbers
  // order the rows.
  auto older =
      openStream(1, olderFile, *tableHandle, upperCaseLayout, /*batchSize=*/10);
  auto newer =
      openStream(0, newerFile, *tableHandle, lowerCaseLayout, /*batchSize=*/10);

  EXPECT_LT(older->compare(*newer), 0);
  EXPECT_GT(newer->compare(*older), 0);
  EXPECT_TRUE(newer->hasSameKey(*older->batch(), older->row()));
}

} // namespace
} // namespace facebook::velox::connector::paimon
