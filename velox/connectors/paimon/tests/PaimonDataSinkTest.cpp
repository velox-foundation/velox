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

#include "velox/connectors/paimon/PaimonDataSink.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_set>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/String.h>
#include <folly/Synchronized.h>
#include <folly/init/Init.h>
#include <folly/json.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <re2/re2.h>

#include "velox/common/base/SpillConfig.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/file/File.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/testutil/OptionalEmpty.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/paimon/PaimonBinaryRow.h"
#include "velox/connectors/paimon/PaimonColumnHandle.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConnector.h"
#include "velox/connectors/paimon/PaimonConnectorSplit.h"
#include "velox/connectors/paimon/PaimonRowKind.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"
#include "velox/connectors/paimon/PaimonType.h"
#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/common/tests/utils/DataFiles.h"
#include "velox/exec/MemoryReclaimer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#ifdef VELOX_ENABLE_NIMBLE
#include "velox/dwio/nimble/selective/ReaderBase.h"
#include "velox/dwio/nimble/selective/SelectiveNimbleReader.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/dwio/nimble/writer/WriterFactory.h"
#endif

#ifdef VELOX_ENABLE_PARQUET
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/dwio/parquet/reader/ParquetReader.h"
#include "velox/dwio/parquet/reader/ParquetTypeWithId.h"
#endif

namespace facebook::velox::connector::paimon {
namespace {

const std::string kPaimonConnectorId{"test-paimon-sink"};

// Returns the bucket directory, the names of the first two data files with
// their UUID replaced by '<uuid>', and the value statistics that Paimon Java's
// append writers give the data files of case 'name', which
// examples/data_files.json holds.
const folly::dynamic& fixture(const std::string& name) {
  static const folly::dynamic fixtures = [] {
    std::ifstream file(
        test::getDataFilePath(
            "velox/connectors/paimon/tests", "examples/data_files.json"));
    std::stringstream contents;
    contents << file.rdbuf();
    return folly::parseJson(contents.str());
  }();
  return fixtures.at(name);
}

// Returns the bytes of the file 'path'.
std::string readFileBytes(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::stringstream contents;
  contents << file.rdbuf();
  return contents.str();
}

// Returns the hex of the bytes of each file index in 'bytes', which Paimon
// Java's FileIndexFormat lays out, by type and column, and checks the layout:
// the head and its size, then the indexes up to the end of 'bytes'.
std::map<std::string, std::map<std::string, std::string>> parseFileIndex(
    std::string_view bytes) {
  size_t position{0};
  const auto read = [&](uint64_t size) {
    VELOX_CHECK_LE(position + size, bytes.size());
    const auto value = bytes.substr(position, size);
    position += size;
    return value;
  };
  const auto readBigEndian = [&](uint64_t size) {
    uint64_t value{0};
    for (const auto byte : read(size)) {
      value = (value << 8) | static_cast<uint8_t>(byte);
    }
    return value;
  };
  EXPECT_EQ(readBigEndian(8), uint64_t{1'493'475'289'347'502});
  EXPECT_EQ(readBigEndian(4), uint64_t{1});
  const auto headSize = readBigEndian(4);
  const auto numColumns = readBigEndian(4);
  std::map<std::string, std::map<std::string, std::string>> indexes;
  uint64_t end{headSize};
  for (uint64_t i = 0; i < numColumns; ++i) {
    const std::string column(read(readBigEndian(2)));
    const auto numIndexes = readBigEndian(4);
    for (uint64_t j = 0; j < numIndexes; ++j) {
      const std::string type(read(readBigEndian(2)));
      const auto start = readBigEndian(4);
      const auto size = readBigEndian(4);
      VELOX_CHECK_LE(start + size, bytes.size());
      indexes[column][type] = folly::hexlify(bytes.substr(start, size));
      end = std::max(end, start + size);
    }
  }
  EXPECT_EQ(readBigEndian(4), uint64_t{0});
  EXPECT_EQ(position, headSize);
  EXPECT_EQ(end, bytes.size());
  return indexes;
}

// Returns 'fileName' with its UUID replaced by '<uuid>'.
std::string maskUuid(std::string fileName) {
  static const re2::RE2 kUuid(
      "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");
  re2::RE2::GlobalReplace(&fileName, kUuid, "<uuid>");
  return fileName;
}

// Returns 'fileName' with the ID of the writer of the postpone bucket in it,
// '-s-<ID>-w-', replaced by '<writeId>'.
std::string maskWriteId(std::string fileName) {
  static const re2::RE2 kWriteId("-s-[0-9]+-w-");
  re2::RE2::GlobalReplace(&fileName, kWriteId, "-s-<writeId>-w-");
  return fileName;
}

// Returns the UUID in 'fileName'.
std::string uuidOf(const std::string& fileName) {
  static const re2::RE2 kUuid(
      "([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})");
  std::string uuid;
  EXPECT_TRUE(re2::RE2::PartialMatch(fileName, kUuid, &uuid)) << fileName;
  return uuid;
}

// Returns the BinaryRow of no fields in its serialized form, which append-only
// data files have as their min and max keys.
std::string emptyRow() {
  return PaimonBinaryRow::serialize(0, PaimonBinaryWriter::row(0).complete());
}

// Returns field IDs for the columns of 'rowType': 1, 2 and so on for the
// fields of rows in pre-order, and -1 for the elements of arrays and the keys
// and values of maps.
std::vector<PaimonFieldId> makeFieldIds(const RowType& rowType) {
  int32_t nextId{1};
  std::function<PaimonFieldId(const Type&, int32_t)> makeFieldId =
      [&](const Type& type, int32_t id) {
        PaimonFieldId fieldId{id, {}};
        for (uint32_t i = 0; i < type.size(); ++i) {
          const auto childId = type.kind() == TypeKind::ROW ? nextId++ : -1;
          fieldId.children.emplace_back(makeFieldId(*type.childAt(i), childId));
        }
        return fieldId;
      };
  std::vector<PaimonFieldId> fieldIds;
  for (uint32_t i = 0; i < rowType.size(); ++i) {
    const auto id = nextId++;
    fieldIds.emplace_back(makeFieldId(*rowType.childAt(i), id));
  }
  return fieldIds;
}

// Returns the same existing files for every bucket, and records the buckets
// that writes ask about.
class RecordingWriteRestore : public PaimonWriteRestore {
 public:
  struct Request {
    std::string partition;
    int32_t bucket{0};

    bool operator==(const Request& other) const = default;
  };

  explicit RecordingWriteRestore(Bucket bucket) : bucket_(bucket) {}

  Bucket restore(std::string_view partition, int32_t bucket) const override {
    requests_.wlock()->push_back({std::string(partition), bucket});
    return bucket_;
  }

  std::vector<Request> requests() const {
    return *requests_.rlock();
  }

  // Returns the data files of the buckets that restore() returns.
  const std::vector<PaimonCommitMessage::DataFile>& dataFiles() const {
    return bucket_.dataFiles;
  }

  std::string toString() const override {
    return "RecordingWriteRestore";
  }

  folly::dynamic serialize() const override {
    folly::dynamic obj = folly::dynamic::object;
    obj["name"] = "RecordingWriteRestore";
    return obj;
  }

 private:
  const Bucket bucket_;
  mutable folly::Synchronized<std::vector<Request>> requests_;
};

// Returns columns with nested fields and collections.
RowTypePtr nestedRowType() {
  return ROW({
      {"id", BIGINT()},
      {"tags", ARRAY(VARCHAR())},
      {"attrs", MAP(VARCHAR(), ROW("x", INTEGER()))},
  });
}

// Returns the field IDs of the columns of nestedRowType().
std::vector<PaimonFieldId> nestedFieldIds() {
  return {
      {1, {}},
      {2, {{-1, {}}}},
      {3, {{-1, {}}, {-1, {{5, {}}}}}},
  };
}

// Returns the field ID of each node of nestedRowType() but the root in
// pre-order. The children of collections take Paimon Java's SpecialFields IDs:
// an element or value is Integer.MAX_VALUE / 4 + 1024 * <field ID> + <depth>,
// and a key is Integer.MAX_VALUE / 4 - 1024 * <field ID> - <depth>.
std::vector<std::string> nestedPreorderFieldIds() {
  return {"1", "2", "536872960", "3", "536867838", "536873984", "5"};
}

class PaimonDataSinkTest : public exec::test::HiveConnectorTestBase {
 protected:
  // Arguments of makeHandle(). Empty ones take the defaults of the table of
  // the fixtures.
  struct HandleArgs {
    RowTypePtr rowType{};
    std::vector<PaimonFieldId> fieldIds{};
    std::unordered_map<std::string, int32_t> timestampPrecisions{};
    std::vector<std::string> partitionKeys{};
    std::vector<std::string> primaryKeys{};
    std::unordered_map<std::string, std::string> options{};
    bool overwrite{false};
    std::optional<std::string> rowKindColumn{};
    std::shared_ptr<const PaimonWriteRestore> restore{};
  };

  // A written table and its commit messages.
  struct Written {
    std::shared_ptr<const PaimonInsertTableHandle> handle;
    std::vector<PaimonCommitMessage> messages;
    // Path of each data file by its name.
    std::unordered_map<std::string, std::string> paths;
  };

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    Type::registerSerDe();
    PaimonConnector::registerSerDe();
    connector_ = PaimonConnectorFactory().newConnector(
        kPaimonConnectorId,
        std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{}));
    ConnectorRegistry::global().insert(connector_->connectorId(), connector_);
#ifdef VELOX_ENABLE_NIMBLE
    velox::nimble::registerNimbleWriterFactory();
    facebook::nimble::registerSelectiveNimbleReaderFactory();
#endif
#ifdef VELOX_ENABLE_PARQUET
    parquet::registerParquetWriterFactory();
    parquet::registerParquetReaderFactory();
#endif
    root_ = memory::memoryManager()->addRootPool("PaimonDataSinkTest");
    operatorPool_ = root_->addLeafChild("operator");
    connectorPool_ = root_->addAggregateChild("connector");
    connectorQueryCtx_ = ConnectorQueryCtx::Builder()
                             .operatorPool(operatorPool_.get())
                             .connectorPool(connectorPool_.get())
                             .sessionProperties(sessionProperties_.get())
                             .queryId("query.PaimonDataSinkTest")
                             .taskId("task.PaimonDataSinkTest")
                             .planNodeId("planNodeId.PaimonDataSinkTest")
                             .build();
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
  }

  void TearDown() override {
    connectorQueryCtx_.reset();
    connectorPool_.reset();
    operatorPool_.reset();
    root_.reset();
#ifdef VELOX_ENABLE_NIMBLE
    velox::nimble::unregisterNimbleWriterFactory();
    facebook::nimble::unregisterSelectiveNimbleReaderFactory();
#endif
#ifdef VELOX_ENABLE_PARQUET
    parquet::unregisterParquetWriterFactory();
    parquet::unregisterParquetReaderFactory();
#endif
    ConnectorRegistry::global().erase(kPaimonConnectorId);
    HiveConnectorTestBase::TearDown();
  }

  // Rebuilds 'connectorQueryCtx_' with a spill config and with memory pools
  // that the arbitrator can reclaim memory from, as a table writer that may
  // spill has them.
  void enableSpill() {
    connectorQueryCtx_.reset();
    connectorPool_.reset();
    operatorPool_.reset();
    root_.reset();
    spillDirectory_ = common::testutil::TempDirectoryPath::create();
    spillConfig_ = std::make_unique<common::SpillConfig>(
        [path = spillDirectory_->getPath()]() -> const std::string& {
          return path;
        },
        [](uint64_t /*bytes*/) {},
        /*filePath=*/"",
        /*maxFileSize=*/0,
        /*writeBufferSize=*/0,
        /*readBufferSize=*/1 << 20,
        /*executor=*/nullptr,
        /*minSpillableReservationPct=*/10,
        /*spillableReservationGrowthPct=*/20,
        /*startPartitionBit=*/0,
        /*numPartitionBits=*/0,
        /*maxSpillLevel=*/0,
        /*maxSpillRunRows=*/0,
        /*writerFlushThresholdSize=*/0,
        /*compressionKind=*/"none",
        /*numMaxMergeFiles=*/0);
    root_ = memory::memoryManager()->addRootPool(
        "PaimonDataSinkTest", 1L << 30, exec::MemoryReclaimer::create());
    operatorPool_ = root_->addLeafChild("operator");
    connectorPool_ =
        root_->addAggregateChild("connector", exec::MemoryReclaimer::create());
    connectorQueryCtx_ = ConnectorQueryCtx::Builder()
                             .operatorPool(operatorPool_.get())
                             .connectorPool(connectorPool_.get())
                             .sessionProperties(sessionProperties_.get())
                             .spillConfig(spillConfig_.get())
                             .queryId("query.PaimonDataSinkTest")
                             .taskId("task.PaimonDataSinkTest")
                             .planNodeId("planNodeId.PaimonDataSinkTest")
                             .build();
  }

  // Returns the columns of the table of the fixtures, which have decimals and
  // timestamps of both of their BinaryRow forms.
  static RowTypePtr tableType() {
    return ROW({
        {"id", BIGINT()},
        {"dt", VARCHAR()},
        {"hr", INTEGER()},
        {"dec", DECIMAL(10, 2)},
        {"ldec", DECIMAL(38, 10)},
        {"ts", TIMESTAMP()},
        {"ts6", TIMESTAMP()},
        {"tags", ARRAY(VARCHAR())},
    });
  }

  // Returns the table directory of the current test.
  std::string tablePath() const {
    return tableDirectory_->getPath() + "/table";
  }

  std::shared_ptr<const PaimonInsertTableHandle> makeHandle(
      const HandleArgs& args) const {
    auto rowType = args.rowType;
    auto timestampPrecisions = args.timestampPrecisions;
    if (rowType == nullptr) {
      rowType = tableType();
      timestampPrecisions = {{"ts", 3}, {"ts6", 6}};
    }
    auto fieldIds = args.fieldIds;
    if (fieldIds.empty()) {
      fieldIds = makeFieldIds(*rowType);
    }
    std::vector<std::string> types;
    types.reserve(rowType->size());
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto precision = timestampPrecisions.find(rowType->nameOf(i));
      types.emplace_back(
          PaimonType::fromVelox(
              rowType->childAt(i),
              precision == timestampPrecisions.end() ? kMaxTimestampPrecision
                                                     : precision->second)
              .toString());
    }
    return std::make_shared<PaimonInsertTableHandle>(
        tablePath(),
        /*schemaId=*/3,
        rowType,
        std::move(fieldIds),
        types,
        args.partitionKeys,
        args.primaryKeys,
        args.options,
        args.overwrite,
        args.rowKindColumn,
        args.restore,
        /*schemas=*/std::unordered_map<int64_t, PaimonTableHandle::Schema>{});
  }

  // Returns 'numRows' rows of the table of the fixtures with ids from
  // 'firstId', in partition 'dt', 'hr'. Timestamps have the precisions of
  // their columns.
  RowVectorPtr makeRows(
      int64_t firstId,
      vector_size_t numRows,
      const std::optional<std::string>& dt,
      int32_t hr) {
    return makeRowVector(
        tableType()->names(),
        {
            makeFlatVector<int64_t>(
                numRows, [&](auto row) { return firstId + row; }),
            makeNullableFlatVector<std::string>(
                std::vector<std::optional<std::string>>(numRows, dt)),
            makeConstant<int32_t>(hr, numRows),
            makeFlatVector<int64_t>(
                numRows,
                [&](auto row) { return (firstId + row) * 101; },
                nullptr,
                DECIMAL(10, 2)),
            makeFlatVector<int128_t>(
                numRows,
                [&](auto row) {
                  return HugeInt::build(firstId + row, 7) * (row % 2 ? -1 : 1);
                },
                nullptr,
                DECIMAL(38, 10)),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  return Timestamp(1'700'000'000 + firstId + row, 123'000'000);
                }),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  return Timestamp(1'700'000'000 - firstId - row, 456'789'000);
                }),
            makeArrayVector<StringView>(
                numRows,
                [](auto row) { return row % 3; },
                [](auto index) {
                  return StringView(index % 2 ? "short" : "a longer string");
                }),
        });
  }

  // Returns the columns of the tables of the statistics cases of the
  // fixtures: one of each type that the sink writes, with decimals and
  // timestamps of both of their BinaryRow forms, and a column of only nulls.
  static RowTypePtr statsTableType() {
    return ROW({
        {"b", BOOLEAN()},
        {"ti", TINYINT()},
        {"si", SMALLINT()},
        {"i", INTEGER()},
        {"l", BIGINT()},
        {"f", REAL()},
        {"d", DOUBLE()},
        {"s", VARCHAR()},
        {"dec", DECIMAL(10, 2)},
        {"ldec", DECIMAL(38, 10)},
        {"dt", DATE()},
        {"ts", TIMESTAMP()},
        {"ts6", TIMESTAMP()},
        {"ts9", TIMESTAMP()},
        {"bin", VARBINARY()},
        {"arr", ARRAY(INTEGER())},
        {"m", MAP(VARCHAR(), INTEGER())},
        {"r", ROW({{"x", INTEGER()}, {"y", VARCHAR()}})},
        {"n", INTEGER()},
    });
  }

  // Returns the rows of the two data files of each statistics case of the
  // fixtures, of statsTableType(): values that sort differently by type, such
  // as negative numbers, NaN, -0.0 and strings of more than 16 characters of
  // 1, 2 and 4 bytes, and nulls.
  std::vector<RowVectorPtr> makeStatsRows() {
    const auto repeat = [](std::string_view value, int32_t count) {
      std::string repeated;
      for (int32_t i = 0; i < count; ++i) {
        repeated.append(value);
      }
      return repeated;
    };
    const auto names = statsTableType()->names();
    return {
        makeRowVector(
            names,
            {
                makeNullableFlatVector<bool>({true, false, std::nullopt}),
                makeNullableFlatVector<int8_t>({-5, 7, std::nullopt}),
                makeNullableFlatVector<int16_t>({300, -300, std::nullopt}),
                makeNullableFlatVector<int32_t>({-7, 42, std::nullopt}),
                makeNullableFlatVector<int64_t>(
                    {10'000'000'000, -1, std::nullopt}),
                makeNullableFlatVector<float>(
                    {1.5f,
                     std::numeric_limits<float>::quiet_NaN(),
                     std::nullopt}),
                makeNullableFlatVector<double>({-0.0, 0.0, std::nullopt}),
                makeNullableFlatVector<std::string>(
                    {"apple", std::string(20, 'z'), std::nullopt}),
                makeNullableFlatVector<int64_t>(
                    {1'234, -50, std::nullopt}, DECIMAL(10, 2)),
                makeNullableFlatVector<int128_t>(
                    {HugeInt::parse("123456789012345678900123456789"),
                     -10'000'000'000,
                     std::nullopt},
                    DECIMAL(38, 10)),
                makeNullableFlatVector<int32_t>(
                    {19'723, -1, std::nullopt}, DATE()),
                makeNullableFlatVector<Timestamp>(
                    {Timestamp(1'704'067'200, 123'000'000),
                     Timestamp(-1, 999'000'000),
                     std::nullopt}),
                makeNullableFlatVector<Timestamp>(
                    {Timestamp(1'704'067'200, 123'456'789),
                     Timestamp(-1, 999'999'000),
                     std::nullopt}),
                makeNullableFlatVector<Timestamp>(
                    {Timestamp(1'704'067'200, 123'456'789),
                     Timestamp(-1, 999'999'999),
                     std::nullopt}),
                makeNullableFlatVector<std::string>(
                    {std::string("\x01\x02"),
                     std::string("\xff"),
                     std::nullopt},
                    VARBINARY()),
                makeArrayVectorFromJson<int32_t>({"[1, 2]", "[]", "null"}),
                makeNullableMapVector<StringView, int32_t>(
                    {{{{"a", 1}}},
                     common::testutil::optionalEmpty,
                     std::nullopt}),
                makeRowVector(
                    {"x", "y"},
                    {
                        makeNullableFlatVector<int32_t>({1, std::nullopt, 0}),
                        makeFlatVector<std::string>({"x", "y", ""}),
                    },
                    [](auto row) { return row == 2; }),
                makeNullableFlatVector<int32_t>(
                    {std::nullopt, std::nullopt, std::nullopt}),
            }),
        makeRowVector(
            names,
            {
                makeFlatVector<bool>({true, true}),
                makeFlatVector<int8_t>({0, 127}),
                makeFlatVector<int16_t>({0, -32'768}),
                makeFlatVector<int32_t>(
                    {0, std::numeric_limits<int32_t>::min()}),
                makeFlatVector<int64_t>(
                    {0, std::numeric_limits<int64_t>::max()}),
                makeFlatVector<float>(
                    {-std::numeric_limits<float>::infinity(), -0.0f}),
                makeFlatVector<double>(
                    {1e300, std::numeric_limits<double>::quiet_NaN()}),
                makeFlatVector<std::string>(
                    {repeat("\xc3\xa9", 17), repeat("\xf0\x9f\x98\x80", 17)}),
                makeFlatVector<int64_t>({1, 9'999'999'999}, DECIMAL(10, 2)),
                makeFlatVector<int128_t>({0, -1}, DECIMAL(38, 10)),
                makeFlatVector<int32_t>({0, 2'932'896}, DATE()),
                makeFlatVector<Timestamp>(
                    {Timestamp(0, 0), Timestamp(7'258'118'400, 999'000'000)}),
                makeFlatVector<Timestamp>(
                    {Timestamp(0, 0), Timestamp(7'258'118'400, 999'999'000)}),
                makeFlatVector<Timestamp>(
                    {Timestamp(0, 0), Timestamp(7'258'118'400, 999'999'999)}),
                makeFlatVector<std::string>(
                    {std::string(), std::string(2, '\0')}, VARBINARY()),
                makeArrayVectorFromJson<int32_t>({"[3]", "[null]"}),
                makeNullableMapVector<StringView, int32_t>(
                    {{{{"b", 2}}}, {{{"c", std::nullopt}}}}),
                makeRowVector(
                    {"x", "y"},
                    {
                        makeFlatVector<int32_t>({3, 4}),
                        makeNullableFlatVector<std::string>(
                            {"z", std::nullopt}),
                    }),
                makeNullableFlatVector<int32_t>({std::nullopt, std::nullopt}),
            }),
    };
  }

  // Compares 'stats' with the statistics of a fixture: the hex of the
  // serialized minimum and maximum BinaryRows, and the null counts.
  static void assertStats(
      const PaimonCommitMessage::Stats& stats,
      const folly::dynamic& expected) {
    EXPECT_EQ(
        folly::hexlify(stats.minValues), expected.at("minValues").asString());
    EXPECT_EQ(
        folly::hexlify(stats.maxValues), expected.at("maxValues").asString());
    std::vector<std::optional<int64_t>> nullCounts;
    for (const auto& nullCount : expected.at("nullCounts")) {
      nullCounts.emplace_back(
          nullCount.isNull() ? std::nullopt
                             : std::optional<int64_t>(nullCount.asInt()));
    }
    EXPECT_EQ(stats.nullCounts, nullCounts);
  }

  // Compares the value statistics of 'file' with those of a fixture: the hex
  // of the serialized minimum and maximum BinaryRows, the null counts and the
  // columns.
  static void assertValueStats(
      const PaimonCommitMessage::DataFile& file,
      const folly::dynamic& expected) {
    assertStats(file.valueStats, expected);
    std::optional<std::vector<std::string>> columns;
    if (!expected.at("valueStatsCols").isNull()) {
      columns.emplace();
      for (const auto& column : expected.at("valueStatsCols")) {
        columns->emplace_back(column.asString());
      }
    }
    EXPECT_EQ(file.valueStatsCols, columns);
  }

  // Returns the columns of the table of the file index cases of the fixtures
  // but 'index_bitmap_containers' and 'index_bitmap_resize': one of each type
  // that a file index takes, a map, and 'bin0', whose values fall in the first
  // bin of a Java HashMap of up to 64 bins.
  static RowTypePtr indexTableType() {
    return ROW({
        {"b", BOOLEAN()},
        {"ti", TINYINT()},
        {"si", SMALLINT()},
        {"i", INTEGER()},
        {"l", BIGINT()},
        {"f", REAL()},
        {"d", DOUBLE()},
        {"s", VARCHAR()},
        {"dt", DATE()},
        {"ts", TIMESTAMP()},
        {"ts6", TIMESTAMP()},
        {"bin", VARBINARY()},
        {"m", MAP(VARCHAR(), INTEGER())},
        {"bin0", INTEGER()},
        {"dec", DECIMAL(10, 2)},
    });
  }

  // Returns rows 'firstRow' to 'firstRow' + 'numRows' - 1 of the 30 rows of
  // the data file of the file index cases of indexTableType(), as the fixture
  // generator makes them: columns without nulls, with one null and with many,
  // values that occur once and values that repeat, negative values, NaNs of
  // two bit patterns, -0.0 and 0.0, strings of characters of 1, 2 and 4 bytes,
  // map keys that some rows lack, and 12 values of 'bin0' that a Java HashMap
  // of 64 bins keeps in a tree in its first bin.
  RowVectorPtr makeIndexRows(int32_t firstRow, vector_size_t numRows) {
    // NaNs other than Java's canonical ones, which its floatToIntBits and
    // doubleToLongBits make canonical. Rows from 20 have the canonical ones.
    // A range-bitmap index keeps the bits of the first NaN.
    static const std::vector<float> kFloats{
        std::bit_cast<float>(uint32_t{0x7fc0'0001}),
        -0.0f,
        0.0f,
        1.5f,
        -std::numeric_limits<float>::infinity(),
    };
    static const std::vector<double> kDoubles{
        std::bit_cast<double>(uint64_t{0x7ff8'0000'0000'0001}),
        -0.0,
        0.0,
        1e300,
    };
    static const std::vector<std::string> kStrings{
        "apple",
        "\xc3\xa9",
        "\xf0\x9f\x98\x80x",
        "",
        "apple pie",
    };
    std::vector<std::optional<
        std::vector<std::pair<StringView, std::optional<int32_t>>>>>
        maps;
    for (vector_size_t row = 0; row < numRows; ++row) {
      const auto r = firstRow + row;
      if (r % 5 == 0) {
        maps.emplace_back(std::nullopt);
        continue;
      }
      std::vector<std::pair<StringView, std::optional<int32_t>>> entries;
      entries.emplace_back(
          "a", r % 7 == 1 ? std::nullopt : std::optional<int32_t>(r % 3));
      if (r % 2 == 0) {
        entries.emplace_back("b", r);
      }
      if (r % 3 == 0) {
        entries.emplace_back("c", 5);
      }
      if (r % 4 == 1) {
        entries.emplace_back("d", 0);
      }
      maps.emplace_back(std::move(entries));
    }
    return makeRowVector(
        indexTableType()->names(),
        {
            makeFlatVector<bool>(
                numRows,
                [&](auto row) { return (firstRow + row) % 2 == 0; },
                [&](auto row) { return (firstRow + row) % 3 == 0; }),
            makeFlatVector<int8_t>(
                numRows,
                [&](auto row) {
                  return static_cast<int8_t>((firstRow + row) % 5 - 2);
                }),
            makeFlatVector<int16_t>(
                numRows,
                [&](auto row) {
                  return static_cast<int16_t>(
                      (firstRow + row) % 4 * 1'000 - 1'500);
                },
                [&](auto row) { return firstRow + row == 7; }),
            makeFlatVector<int32_t>(
                numRows,
                [&](auto row) {
                  const auto r = firstRow + row;
                  return r == 11 ? std::numeric_limits<int32_t>::min()
                                 : r * 7 % 5;
                },
                [&](auto row) { return (firstRow + row) % 6 == 0; }),
            makeFlatVector<int64_t>(
                numRows,
                [&](auto row) {
                  const int64_t r = firstRow + row;
                  return r % 2 == 0 ? r * 10'000'000'000 : -1;
                }),
            makeFlatVector<float>(
                numRows,
                [&](auto row) {
                  const auto r = firstRow + row;
                  return r >= 20 && r % 5 == 0
                      ? std::bit_cast<float>(uint32_t{0x7fc0'0000})
                      : kFloats[r % 5];
                },
                [&](auto row) { return (firstRow + row) % 6 == 5; }),
            makeFlatVector<double>(
                numRows,
                [&](auto row) {
                  const auto r = firstRow + row;
                  return r >= 20 && r % 4 == 0
                      ? std::bit_cast<double>(uint64_t{0x7ff8'0000'0000'0000})
                      : kDoubles[r % 4];
                },
                [&](auto row) { return (firstRow + row) % 9 == 8; }),
            makeFlatVector<std::string>(
                numRows,
                [&](auto row) { return kStrings[(firstRow + row) % 5]; },
                [&](auto row) { return (firstRow + row) % 8 == 4; }),
            makeFlatVector<int32_t>(
                numRows,
                [&](auto row) { return 19'723 + (firstRow + row) % 3; },
                [&](auto row) { return (firstRow + row) % 4 == 0; },
                DATE()),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  const auto r = firstRow + row;
                  return Timestamp(1'704'067'200 + r % 4, r % 2 * 1'000'000);
                }),
            makeFlatVector<Timestamp>(
                numRows,
                [&](auto row) {
                  const auto r = firstRow + row;
                  return Timestamp(
                      1'704'067'200, r % 3 * 1'000'000 + r % 2 * 456'789);
                }),
            makeFlatVector<std::string>(
                numRows,
                [&](auto row) {
                  return std::string(
                      {static_cast<char>((firstRow + row) % 3), '\x01'});
                },
                [&](auto row) { return (firstRow + row) % 5 == 0; },
                VARBINARY()),
            makeNullableMapVector<StringView, int32_t>(maps),
            makeFlatVector<int32_t>(
                numRows, [&](auto row) { return (firstRow + row) % 12 * 64; }),
            makeFlatVector<int64_t>(
                numRows,
                [&](auto row) { return (firstRow + row) * 37 - 500; },
                [&](auto row) { return (firstRow + row) % 7 == 3; },
                DECIMAL(10, 2)),
        });
  }

  // Returns the columns of the table of the 'index_bitmap_containers' case of
  // the fixtures.
  static RowTypePtr containerTableType() {
    return ROW({"spaced", "runs", "sparse"}, INTEGER());
  }

  // Returns rows 'firstRow' to 'firstRow' + 'numRows' - 1 of the 8,193 rows
  // of the data file of the 'index_bitmap_containers' case, whose bitmaps take
  // each kind of Roaring container: 'spaced' has a value on every other row,
  // 4,097 times, and another 4,096 times, 'runs' has runs of 1,000 rows, and
  // 'sparse' has a value every 1,000 rows and nulls in between.
  RowVectorPtr makeContainerRows(int32_t firstRow, vector_size_t numRows) {
    return makeRowVector(
        containerTableType()->names(),
        {
            makeFlatVector<int32_t>(
                numRows, [&](auto row) { return (firstRow + row) % 2; }),
            makeFlatVector<int32_t>(
                numRows, [&](auto row) { return (firstRow + row) / 1'000; }),
            makeFlatVector<int32_t>(
                numRows,
                [](auto /*row*/) { return 7; },
                [&](auto row) { return (firstRow + row) % 1'000 != 0; }),
        });
  }

  // Returns the columns of the table of the 'index_bitmap_resize' case of the
  // fixtures.
  static RowTypePtr resizeTableType() {
    return ROW({"resized", "unresized"}, INTEGER());
  }

  // Returns rows 'firstRow' to 'firstRow' + 'numRows' - 1 of the 14 rows of
  // the data file of the 'index_bitmap_resize' case, whose bitmap indexes of
  // version 1 list their values in the order of Java's HashMap of them: 13
  // values, the last of which fills a HashMap of 16 bins past its threshold of
  // 12, then in 'resized' a value that comes again, which resizes the map, and
  // in 'unresized' a null.
  RowVectorPtr makeResizeRows(int32_t firstRow, vector_size_t numRows) {
    const auto valueAt = [&](vector_size_t row) {
      const auto r = firstRow + row;
      return r < 12 ? r + 1 : (r == 12 ? 17 : 1);
    };
    return makeRowVector(
        resizeTableType()->names(),
        {
            makeFlatVector<int32_t>(numRows, valueAt),
            makeFlatVector<int32_t>(
                numRows,
                valueAt,
                [&](auto row) { return firstRow + row == 13; }),
        });
  }

  // Returns the columns of the tables of the primary-key cases of the
  // fixtures, whose primary key is (name, id).
  static RowTypePtr primaryKeyTableType() {
    return ROW({
        {"id", BIGINT()},
        {"name", VARCHAR()},
        {"seq", BIGINT()},
        {"v", INTEGER()},
        {"price", DOUBLE()},
        {"tag", VARCHAR()},
        {"kind", VARCHAR()},
    });
  }

  // Returns rows of primaryKeyTableType() of name 'a' with the ids 'ids', the
  // values 'values' of 'v' and the short row kind strings 'kinds' of 'kind'.
  RowVectorPtr makeKeyRows(
      const std::vector<int64_t>& ids,
      const std::vector<int32_t>& values,
      const std::vector<std::string>& kinds) {
    const auto numRows = static_cast<vector_size_t>(ids.size());
    return makeRowVector(
        primaryKeyTableType()->names(),
        {
            makeFlatVector<int64_t>(ids),
            makeConstant<std::string>("a", numRows),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeFlatVector<int32_t>(values),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeFlatVector<std::string>(kinds),
        });
  }

  // Returns the columns of the append-only tables of the compaction tests.
  static RowTypePtr appendTableType() {
    return ROW({{"id", BIGINT()}, {"v", INTEGER()}, {"name", VARCHAR()}});
  }

  // Returns rows of appendTableType() with the ids 'ids', whose values are 10
  // times their ids and whose names have their ids.
  RowVectorPtr makeAppendRows(const std::vector<int64_t>& ids) {
    std::vector<int32_t> values;
    std::vector<std::string> names;
    values.reserve(ids.size());
    names.reserve(ids.size());
    for (const auto id : ids) {
      values.emplace_back(static_cast<int32_t>(id * 10));
      names.emplace_back(fmt::format("name {}", id));
    }
    return makeRowVector(
        appendTableType()->names(),
        {makeFlatVector<int64_t>(ids),
         makeFlatVector<int32_t>(values),
         makeFlatVector<std::string>(names)});
  }

  // Writes the rows of ids 0 to 5 to 3 data files of bucket 0 of an
  // append-only table of appendTableType() with the table options 'options',
  // in pairs, and without compactions. Returns the files.
  std::vector<PaimonCommitMessage::DataFile> writeAppendFiles(
      std::unordered_map<std::string, std::string> options) {
    options.insert({
        {"bucket", "1"},
        {"bucket-key", "id"},
        {"target-file-size", "1 b"},
        {"write-only", "true"},
    });
    const auto written = write(
        makeHandle({
            .rowType = appendTableType(),
            .options = options,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        {makeAppendRows({0, 1}),
         makeAppendRows({2, 3}),
         makeAppendRows({4, 5})});
    VELOX_CHECK_EQ(written.messages.size(), 1);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    VELOX_CHECK_EQ(files.size(), 3);
    return files;
  }

  // Returns column 'column' of 'rows' of a fixture, JSON arrays of numbers,
  // strings and nulls, as a vector of 'type'.
  template <typename T>
  VectorPtr makeFixtureColumn(
      const folly::dynamic& rows,
      column_index_t column,
      const TypePtr& type) {
    std::vector<std::optional<T>> values;
    for (const auto& row : rows) {
      const auto& value = row[column];
      if (value.isNull()) {
        values.emplace_back(std::nullopt);
      } else if constexpr (std::is_same_v<T, std::string>) {
        values.emplace_back(value.asString());
      } else if constexpr (std::is_floating_point_v<T>) {
        values.emplace_back(value.asDouble());
      } else {
        values.emplace_back(static_cast<T>(value.asInt()));
      }
    }
    return makeNullableFlatVector<T>(values, type);
  }

  // Returns 'rows' of a fixture, JSON arrays of the values of the columns
  // 'rowType' in order, which are TINYINT, INTEGER, BIGINT, DOUBLE and
  // VARCHAR columns.
  RowVectorPtr makeFixtureRows(
      const RowTypePtr& rowType,
      const folly::dynamic& rows) {
    std::vector<VectorPtr> columns;
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto& type = rowType->childAt(i);
      switch (type->kind()) {
        case TypeKind::TINYINT:
          columns.emplace_back(makeFixtureColumn<int8_t>(rows, i, type));
          break;
        case TypeKind::INTEGER:
          columns.emplace_back(makeFixtureColumn<int32_t>(rows, i, type));
          break;
        case TypeKind::BIGINT:
          columns.emplace_back(makeFixtureColumn<int64_t>(rows, i, type));
          break;
        case TypeKind::DOUBLE:
          columns.emplace_back(makeFixtureColumn<double>(rows, i, type));
          break;
        case TypeKind::VARCHAR:
          columns.emplace_back(makeFixtureColumn<std::string>(rows, i, type));
          break;
        default:
          VELOX_UNREACHABLE("Fixtures have no values of: {}", type->toString());
      }
    }
    return makeRowVector(rowType->names(), columns);
  }

  // Reads the rows of the data file 'path' of 'format' as the columns
  // 'rowType', which the reader matches with the columns of the file by their
  // field IDs 'fieldIds'. Reads timestamps with all their digits rather than
  // the default milliseconds.
  RowVectorPtr readDataFile(
      const std::string& path,
      dwio::common::FileFormat format,
      const RowTypePtr& rowType,
      const std::vector<PaimonFieldId>& fieldIds) {
    const auto split =
        PaimonConnectorSplitBuilder(
            kPaimonConnectorId,
            /*snapshotId=*/1,
            PaimonTableType::kAppendOnly)
            .addFile(path, format, std::filesystem::file_size(path))
            .build();
    return exec::test::AssertQueryBuilder(
               scanPlan(/*schemaId=*/3, rowType, fieldIds))
        .connectorSessionProperty(
            kPaimonConnectorId, PaimonConfig::kReadTimestampUnitSession, "9")
        .split(split)
        .copyResults(pool());
  }

  // Returns the columns of the input of a write to 'handle': the columns of
  // the table, and then the row kind column if the write has one.
  static RowTypePtr inputType(const PaimonInsertTableHandle& handle) {
    if (!handle.rowKindColumn().has_value()) {
      return handle.rowType();
    }
    auto names = handle.rowType()->names();
    auto types = handle.rowType()->children();
    names.emplace_back(handle.rowKindColumn().value());
    types.emplace_back(TINYINT());
    return ROW(std::move(names), std::move(types));
  }

  // Writes 'batches' with a sink of the connector and returns the commit
  // messages with the paths of the data files.
  Written write(
      const std::shared_ptr<const PaimonInsertTableHandle>& handle,
      const std::vector<RowVectorPtr>& batches) {
    auto sink = connector_->createDataSink(
        inputType(*handle),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    for (const auto& batch : batches) {
      sink->appendData(batch);
    }
    EXPECT_TRUE(sink->finish());
    // A query calls finish() again after the sink yields between its writers.
    EXPECT_TRUE(sink->finish());
    return decode(handle, sink->close());
  }

  // Returns the names of the files under the table directory.
  std::vector<std::string> listFiles() const {
    std::vector<std::string> names;
    if (std::filesystem::exists(tablePath())) {
      for (const auto& entry :
           std::filesystem::recursive_directory_iterator(tablePath())) {
        if (entry.is_regular_file()) {
          names.emplace_back(entry.path().filename());
        }
      }
    }
    return names;
  }

  // Decodes the commit messages 'fragments', and finds the files that they
  // list in the table directory: the data and changelog files, the files that
  // compactions removed and added, and their extra files. The directory must
  // have no other files but the restored data files of a RecordingWriteRestore,
  // which stay unless a compaction removed them.
  Written decode(
      const std::shared_ptr<const PaimonInsertTableHandle>& handle,
      const std::vector<std::string>& fragments) const {
    Written written{handle, {}, {}};
    for (const auto& fragment : fragments) {
      EXPECT_EQ(folly::hexlify(fragment.substr(0, 4)), "0000000b");
      written.messages.emplace_back(
          PaimonCommitMessage::deserialize(
              std::string_view(fragment).substr(4)));
    }
    // A compaction removes new files, and adds files that it moves to another
    // level under the same name.
    std::unordered_set<std::string> fileNames;
    const auto addFiles =
        [&](const std::vector<PaimonCommitMessage::DataFile>& files) {
          for (const auto& file : files) {
            fileNames.insert(file.fileName);
            fileNames.insert(file.extraFiles.begin(), file.extraFiles.end());
          }
        };
    for (const auto& message : written.messages) {
      addFiles(message.dataIncrement.newFiles);
      addFiles(message.dataIncrement.changelogFiles);
      addFiles(message.compactIncrement.filesToRemove);
      addFiles(message.compactIncrement.filesToAdd);
    }
    if (std::filesystem::exists(tablePath())) {
      for (const auto& entry :
           std::filesystem::recursive_directory_iterator(tablePath())) {
        if (entry.is_regular_file()) {
          written.paths.emplace(
              entry.path().filename().string(), entry.path().string());
        }
      }
    }
    if (const auto* restore = dynamic_cast<const RecordingWriteRestore*>(
            handle->restore().get())) {
      for (const auto& file : restore->dataFiles()) {
        if (written.paths.contains(file.fileName)) {
          fileNames.insert(file.fileName);
        }
      }
    }
    EXPECT_EQ(written.paths.size(), fileNames.size());
    return written;
  }

  // Returns a plan that scans the columns 'rowType' of an append-only table
  // with the field IDs 'fieldIds' through the Paimon connector. Paimon schemas
  // reject the name _SEQUENCE_NUMBER, so a _SEQUENCE_NUMBER column of
  // 'rowType' is a column of the scan but not of the table, and reads the
  // sequence numbers that primary-key files store.
  static core::PlanNodePtr scanPlan(
      int64_t schemaId,
      const RowTypePtr& rowType,
      const std::vector<PaimonFieldId>& fieldIds) {
    connector::ColumnHandleMap assignments;
    std::vector<std::string> tableNames;
    std::vector<TypePtr> tableTypes;
    std::vector<PaimonFieldId> tableFieldIds;
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto& name = rowType->nameOf(i);
      assignments[name] = std::make_shared<PaimonColumnHandle>(
          name,
          fieldIds[i].id,
          connector::FileColumnHandle::ColumnType::kRegular,
          rowType->childAt(i));
      if (name == PaimonSpecialFields::kSequenceNumberColumn) {
        continue;
      }
      tableNames.push_back(name);
      tableTypes.push_back(rowType->childAt(i));
      tableFieldIds.push_back(fieldIds[i]);
    }
    const auto tableHandle = std::make_shared<PaimonTableHandle>(
        kPaimonConnectorId,
        "paimon_table",
        schemaId,
        ROW(std::move(tableNames), std::move(tableTypes)),
        std::move(tableFieldIds),
        PaimonTableType::kAppendOnly,
        /*partitionNames=*/std::vector<std::string>{},
        /*options=*/std::unordered_map<std::string, std::string>{},
        /*subfieldFilters=*/common::SubfieldFilters{},
        /*remainingFilter=*/nullptr,
        /*filterColumns=*/std::vector<connector::FileColumnHandlePtr>{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        /*primaryKeys=*/std::vector<std::string>{});
    return exec::test::PlanBuilder()
        .startTableScan()
        .connectorId(kPaimonConnectorId)
        .outputType(rowType)
        .tableHandle(tableHandle)
        .assignments(assignments)
        .endTableScan()
        .planNode();
  }

  // Reads the data files of 'written' back through the Paimon connector and
  // compares them with 'expected'.
  void assertReadBack(
      const Written& written,
      const std::vector<RowVectorPtr>& expected) {
    const auto& handle = *written.handle;
    const auto plan =
        scanPlan(handle.schemaId(), handle.rowType(), handle.fieldIds());
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    for (const auto& message : written.messages) {
      for (const auto& file : message.dataIncrement.newFiles) {
        splits.emplace_back(PaimonConnectorSplitBuilder(
                                kPaimonConnectorId,
                                /*snapshotId=*/1,
                                PaimonTableType::kAppendOnly)
                                .addFile(
                                    written.paths.at(file.fileName),
                                    handle.writeOptions().fileFormat,
                                    file.fileSize)
                                .build());
      }
    }
    // Reads timestamps in nanoseconds rather than the default milliseconds.
    exec::test::AssertQueryBuilder(plan)
        .connectorSessionProperty(
            kPaimonConnectorId, PaimonConfig::kReadTimestampUnitSession, "9")
        .splits(splits)
        .assertResults(expected);
  }

  // Reads the data files of 'written', of a primary-key table with the table
  // options 'options', back through the Paimon connector, which merges the
  // rows of each key, and compares them with 'expected'.
  void assertPrimaryKeyReadBack(
      const Written& written,
      const std::unordered_map<std::string, std::string>& options,
      const std::vector<RowVectorPtr>& expected) {
    const auto& handle = *written.handle;
    const auto& rowType = handle.rowType();
    connector::ColumnHandleMap assignments;
    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto& name = rowType->nameOf(i);
      assignments[name] = std::make_shared<PaimonColumnHandle>(
          name,
          handle.fieldIds()[i].id,
          connector::FileColumnHandle::ColumnType::kRegular,
          rowType->childAt(i));
    }
    const auto tableHandle = std::make_shared<PaimonTableHandle>(
        kPaimonConnectorId,
        "paimon_table",
        handle.schemaId(),
        rowType,
        handle.fieldIds(),
        PaimonTableType::kPrimaryKey,
        /*partitionNames=*/std::vector<std::string>{},
        options,
        /*subfieldFilters=*/common::SubfieldFilters{},
        /*remainingFilter=*/nullptr,
        /*filterColumns=*/std::vector<connector::FileColumnHandlePtr>{},
        /*sampleRate=*/1.0,
        /*dbName=*/"",
        handle.primaryKeys());
    const auto plan = exec::test::PlanBuilder()
                          .startTableScan()
                          .connectorId(kPaimonConnectorId)
                          .outputType(rowType)
                          .tableHandle(tableHandle)
                          .assignments(assignments)
                          .endTableScan()
                          .planNode();
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    for (const auto& message : written.messages) {
      // Merge reads check the row counts of the files.
      std::vector<PaimonDataFile> dataFiles;
      for (const auto& file : message.dataIncrement.newFiles) {
        PaimonDataFile dataFile;
        dataFile.path = written.paths.at(file.fileName);
        dataFile.fileFormat = handle.writeOptions().fileFormat;
        dataFile.size = static_cast<uint64_t>(file.fileSize);
        dataFile.rowCount = static_cast<uint64_t>(file.rowCount);
        dataFile.level = file.level;
        dataFile.minSequenceNumber = file.minSequenceNumber;
        dataFile.maxSequenceNumber = file.maxSequenceNumber;
        dataFiles.emplace_back(std::move(dataFile));
      }
      splits.emplace_back(
          std::make_shared<PaimonConnectorSplit>(
              kPaimonConnectorId,
              /*snapshotId=*/1,
              PaimonTableType::kPrimaryKey,
              dataFiles,
              /*partitionKeys=*/
              std::unordered_map<std::string, std::optional<std::string>>{},
              message.bucket,
              /*rawConvertible=*/false));
    }
    exec::test::AssertQueryBuilder(plan).splits(splits).assertResults(expected);
  }

  // Checks the fields of the data file metadata of 'file' that Paimon Java's
  // append writers set the same for every file.
  void assertAppendFile(
      const Written& written,
      const PaimonCommitMessage::DataFile& file,
      int64_t creationTimeMs) const {
    SCOPED_TRACE(file.fileName);
    EXPECT_EQ(
        file.fileSize,
        std::filesystem::file_size(written.paths.at(file.fileName)));
    EXPECT_EQ(file.minKey, emptyRow());
    EXPECT_EQ(file.maxKey, emptyRow());
    EXPECT_EQ(file.keyStats, PaimonCommitMessage::Stats::empty());
    EXPECT_EQ(file.schemaId, 3);
    EXPECT_EQ(file.level, 0);
    EXPECT_THAT(file.extraFiles, testing::IsEmpty());
    // The creation time is the local date-time when the file closed.
    EXPECT_GE(file.creationTimeMs, creationTimeMs);
    EXPECT_LE(file.creationTimeMs, LocalTime::now<std::chrono::milliseconds>());
    EXPECT_EQ(file.deleteRowCount, 0);
    EXPECT_EQ(file.embeddedIndex, std::nullopt);
    EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kAppend);
    EXPECT_EQ(file.externalPath, std::nullopt);
    EXPECT_EQ(file.firstRowId, std::nullopt);
    EXPECT_EQ(file.writeCols, std::nullopt);
  }

  // Returns rows of nestedRowType().
  RowVectorPtr makeNestedRows() {
    return makeRowVector(
        nestedRowType()->names(),
        {
            makeFlatVector<int64_t>({1, 2}),
            makeArrayVector<StringView>({{"a", "b"}, {}}),
            makeMapVector(
                {0, 1},
                makeFlatVector<StringView>({"k", "l"}),
                makeRowVector({"x"}, {makeFlatVector<int32_t>({7, 8})})),
        });
  }

  // Returns the minimum and maximum sequence numbers of each data file of
  // 'message', in order.
  static std::vector<std::pair<int64_t, int64_t>> sequenceNumbers(
      const PaimonCommitMessage& message) {
    std::vector<std::pair<int64_t, int64_t>> sequenceNumbers;
    sequenceNumbers.reserve(message.dataIncrement.newFiles.size());
    for (const auto& file : message.dataIncrement.newFiles) {
      sequenceNumbers.emplace_back(
          file.minSequenceNumber, file.maxSequenceNumber);
    }
    return sequenceNumbers;
  }

#ifdef VELOX_ENABLE_PARQUET
  // Returns a reader of the Parquet file 'path' that names nodes by their
  // field IDs.
  std::unique_ptr<parquet::ParquetReader> parquetReader(
      const std::string& path) {
    dwio::common::ReaderOptions options(pool(), /*scanSpec=*/nullptr);
    options.setColumnMappingMode(
        dwio::common::ColumnMappingMode::kParquetFieldId);
    return std::make_unique<parquet::ParquetReader>(
        std::make_unique<dwio::common::BufferedInput>(
            std::make_shared<LocalReadFile>(path),
            FileIoContext{.pool = pool()}),
        options);
  }
#endif

  std::shared_ptr<config::ConfigBase> sessionProperties_ =
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{},
          /*mutable=*/true);
  std::shared_ptr<Connector> connector_;
  std::shared_ptr<memory::MemoryPool> root_;
  std::shared_ptr<memory::MemoryPool> operatorPool_;
  std::shared_ptr<memory::MemoryPool> connectorPool_;
  // Set by enableSpill().
  std::shared_ptr<common::testutil::TempDirectoryPath> spillDirectory_;
  std::unique_ptr<common::SpillConfig> spillConfig_;
  std::unique_ptr<ConnectorQueryCtx> connectorQueryCtx_;
  std::shared_ptr<common::testutil::TempDirectoryPath> tableDirectory_;
};

// Returns 'rowType' without the column 'name'.
RowTypePtr dropColumn(const RowTypePtr& rowType, std::string_view name) {
  auto names = rowType->names();
  auto types = rowType->children();
  const auto index = rowType->getChildIdx(name);
  names.erase(names.begin() + index);
  types.erase(types.begin() + index);
  return ROW(std::move(names), std::move(types));
}

TEST_F(PaimonDataSinkTest, dataFiles) {
  struct TestParam {
    std::string name;
    std::unordered_map<std::string, std::string> options;
    std::vector<std::string> partitionKeys;
    std::optional<std::string> dt;
    int32_t hr{0};
    // Bucket of the rows: the bucket function of fixed buckets takes the id
    // modulo the number of buckets.
    int32_t bucket{0};
    // Number of files to write, one per batch.
    int32_t numFiles{0};
    // Whether the table has the DECIMAL(38, 10) column 'ldec', which Nimble
    // files do not support.
    bool longDecimal{true};

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  // Nimble writers write no bytes before they close, so they never roll files
  // over at 'target-file-size'.
  const std::vector<TestParam> testSettings = {
      {"unpartitioned", {}, {}, "2024-01-01", 1, 0, 2, true},
      {"names",
       {{"file.compression", "GZIP"},
        {"file.suffix.include.compression", "true"},
        {"data-file.prefix", "part-"},
        {"bucket", "2"},
        {"bucket-key", "id"},
        {"bucket-function.type", "mod"}},
       {},
       "2024-01-01",
       1,
       1,
       2,
       true},
#ifdef VELOX_ENABLE_NIMBLE
      {"nimble",
       {{"file.format", "Nimble"}, {"file.suffix.include.compression", "true"}},
       {},
       "2024-01-01",
       1,
       0,
       1,
       false},
#endif
      {"partitioned",
       {{"data-file.path-directory", "data"},
        {"metadata.stats-dense-store", "false"},
        {"bucket", "4"},
        {"bucket-key", "id"},
        {"bucket-function.type", "mod"}},
       {"dt", "hr"},
       "2024-01-01",
       10,
       3,
       2,
       true},
      {"null_partition", {}, {"dt", "hr"}, std::nullopt, 7, 0, 2, true},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options["target-file-size"] = "1 b";
    // The fixtures hold the value statistics of data files without column
    // statistics.
    options["metadata.stats-mode"] = "none";
    const auto restore =
        std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{});
    const auto rowType =
        testData.longDecimal ? tableType() : dropColumn(tableType(), "ldec");
    const auto handle = makeHandle({
        .rowType = rowType,
        .timestampPrecisions = {{"ts", 3}, {"ts6", 6}},
        .partitionKeys = testData.partitionKeys,
        .options = options,
        .restore = restore,
    });
    const auto numBuckets = handle->writeOptions().numBuckets;
    // Each batch has one row of the bucket of the case.
    std::vector<RowVectorPtr> batches;
    for (int32_t i = 0; i < testData.numFiles; ++i) {
      const auto rows = makeRows(
          testData.bucket + i * std::max(numBuckets, 1),
          1,
          testData.dt,
          testData.hr);
      std::vector<VectorPtr> columns;
      for (const auto& name : rowType->names()) {
        columns.emplace_back(rows->childAt(name));
      }
      batches.emplace_back(makeRowVector(rowType->names(), columns));
    }
    const auto creationTimeMs = LocalTime::now<std::chrono::milliseconds>();
    const auto written = write(handle, batches);

    const auto& expected = fixture(testData.name);
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    const auto& files = message.dataIncrement.newFiles;
    ASSERT_EQ(files.size(), testData.numFiles);
    for (int32_t i = 0; i < testData.numFiles; ++i) {
      const auto& file = files[i];
      EXPECT_EQ(
          maskUuid(file.fileName), expected.at("fileNames")[i].asString());
      EXPECT_EQ(
          written.paths.at(file.fileName),
          fmt::format(
              "{}/{}/{}",
              tablePath(),
              expected.at("bucketPath").asString(),
              file.fileName));
      EXPECT_EQ(file.rowCount, 1);
      assertValueStats(file, expected);
      assertAppendFile(written, file, creationTimeMs);
    }
    // All files of a writer have one UUID.
    EXPECT_EQ(uuidOf(files[0].fileName), uuidOf(files.back().fileName));
    EXPECT_EQ(message.bucket, testData.bucket);
    EXPECT_EQ(message.totalBuckets, numBuckets);
    EXPECT_THAT(
        sequenceNumbers(message),
        testing::ElementsAreArray(
            testData.numFiles == 1
                ? std::vector<std::pair<int64_t, int64_t>>{{0, 0}}
                : std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {1, 1}}));
    assertReadBack(written, batches);
  }
}

TEST_F(PaimonDataSinkTest, valueStats) {
  struct TestParam {
    // Name of the fixture. Paimon Java takes the statistics of Parquet files
    // from their footers, and collects those of Avro files from their rows,
    // as the sink does for Nimble files.
    std::string name;
    std::unordered_map<std::string, std::string> options;

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  const std::vector<TestParam> testSettings = {
      {"stats_parquet", {}},
      {"stats_parquet_full",
       {{"metadata.stats-mode", "full"},
        {"metadata.stats-dense-store", "false"}}},
      {"stats_parquet_fields",
       {{"metadata.stats-mode", "NONE"},
        {"fields.l.stats-mode", "full"},
        {"fields.f.stats-mode", "full"},
        {"fields.s.stats-mode", "truncate(4)"},
        {"fields.ts9.stats-mode", "full"},
        {"fields.bin.stats-mode", "counts"},
        {"fields.arr.stats-mode", "Counts"}}},
      {"stats_parquet_first_columns",
       {{"metadata.stats-keep-first-n-columns", "3"},
        {"fields.ti.stats-mode", "full"},
        {"fields.d.stats-mode", "counts"}}},
#ifdef VELOX_ENABLE_NIMBLE
      {"stats_avro", {{"file.format", "nimble"}}},
      {"stats_avro_full",
       {{"file.format", "nimble"},
        {"metadata.stats-mode", "full"},
        {"metadata.stats-dense-store", "false"}}},
      {"stats_avro_fields",
       {{"file.format", "nimble"},
        {"metadata.stats-mode", "NONE"},
        {"fields.l.stats-mode", "full"},
        {"fields.f.stats-mode", "full"},
        {"fields.s.stats-mode", "truncate(4)"},
        {"fields.bin.stats-mode", "counts"},
        {"fields.arr.stats-mode", "Counts"}}},
#endif
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    auto options = testData.options;
    // Rolls over to the next data file after each batch.
    options["target-file-size"] = "1 b";
    const bool nimble = options.contains("file.format");
    auto rowType = statsTableType();
    std::unordered_map<std::string, int32_t> timestampPrecisions{
        {"ts", 3}, {"ts6", 6}, {"ts9", 9}};
    // Nimble files hold no decimal of a precision over 18, and the Avro files
    // whose statistics they take no TIMESTAMP(9).
    if (nimble) {
      rowType = dropColumn(dropColumn(rowType, "ldec"), "ts9");
      timestampPrecisions.erase("ts9");
    }
    std::vector<RowVectorPtr> batches;
    for (const auto& rows : makeStatsRows()) {
      std::vector<VectorPtr> columns;
      for (const auto& name : rowType->names()) {
        columns.emplace_back(rows->childAt(name));
      }
      batches.emplace_back(makeRowVector(rowType->names(), columns));
    }
    // Nimble writers write no bytes before they close, so they never roll
    // files over at 'target-file-size', and each file takes a write of its
    // own.
    std::vector<std::vector<RowVectorPtr>> writes{batches};
    if (nimble) {
      writes = {{batches[0]}, {batches[1]}};
    }
    std::vector<PaimonCommitMessage::DataFile> files;
    for (const auto& writeBatches : writes) {
      tableDirectory_ = common::testutil::TempDirectoryPath::create();
      const auto written = write(
          makeHandle({
              .rowType = rowType,
              .timestampPrecisions = timestampPrecisions,
              .options = options,
          }),
          writeBatches);
      ASSERT_EQ(written.messages.size(), 1);
      for (const auto& file : written.messages[0].dataIncrement.newFiles) {
        files.emplace_back(file);
      }
      assertReadBack(written, writeBatches);
    }

    const auto& expected = fixture(testData.name).at("files");
    ASSERT_EQ(files.size(), expected.size());
    for (size_t i = 0; i < files.size(); ++i) {
      SCOPED_TRACE(fmt::format("file {}", i));
      EXPECT_EQ(files[i].rowCount, batches[i]->size());
      assertValueStats(files[i], expected[i]);
    }
  }
}

TEST_F(PaimonDataSinkTest, truncatedStringStats) {
  // Truncated maximums that are upper bounds where those of Paimon Java are
  // not: after U+D7FF Paimon Java takes U+D800, which its UTF-8 encoder writes
  // as '?', and it decodes invalid UTF-8 with replacement characters.
  struct TestParam {
    std::string value;
    std::optional<std::string> min;
    std::optional<std::string> max;

    std::string debugString() const {
      return fmt::format("value {}", folly::hexlify(value));
    }
  };
  const std::vector<TestParam> testSettings = {
      {"a\xed\x9f\xbf"
       "b",
       "a\xed\x9f\xbf",
       "a\xee\x80\x80"},
      // No character before the truncation has a next code point.
      {"\xf4\x8f\xbf\xbf\xf4\x8f\xbf\xbf"
       "c",
       std::nullopt,
       std::nullopt},
      {"\xff\xfe\xfd", std::nullopt, std::nullopt},
      // A string of no more characters than the truncation keeps is its own
      // bound, as in Paimon Java.
      {"\xff\xfe", "\xff\xfe", "\xff\xfe"},
  };
  const auto rowType = ROW("s", VARCHAR());
  const auto statsRow = [](const std::optional<std::string>& value) {
    auto writer = PaimonBinaryWriter::row(1);
    if (value.has_value()) {
      writer.writeBinary(0, *value);
    } else {
      writer.setNullAt(0);
    }
    return PaimonBinaryRow::serialize(1, writer.complete());
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto written = write(
        makeHandle({
            .rowType = rowType,
            .options = {{"metadata.stats-mode", "truncate(2)"}},
        }),
        {makeRowVector({makeFlatVector<std::string>({testData.value})})});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), 1);
    EXPECT_EQ(files[0].valueStats.minValues, statsRow(testData.min));
    EXPECT_EQ(files[0].valueStats.maxValues, statsRow(testData.max));
    EXPECT_THAT(files[0].valueStats.nullCounts, testing::ElementsAre(0));
  }
}

TEST_F(PaimonDataSinkTest, fileIndexes) {
  // A table of file index cases: its columns, the rows of its data file, and
  // the number of rows of each write.
  struct IndexTable {
    RowTypePtr rowType;
    std::unordered_map<std::string, int32_t> timestampPrecisions;
    vector_size_t numRows;
    vector_size_t batchSize;
    std::function<RowVectorPtr(int32_t, vector_size_t)> makeRows;
  };
  const IndexTable indexTable{
      indexTableType(),
      {{"ts", 3}, {"ts6", 6}},
      30,
      10,
      [&](int32_t firstRow, vector_size_t numRows) {
        return makeIndexRows(firstRow, numRows);
      },
  };
  const IndexTable containerTable{
      containerTableType(),
      {},
      8'193,
      3'000,
      [&](int32_t firstRow, vector_size_t numRows) {
        return makeContainerRows(firstRow, numRows);
      },
  };
  const IndexTable resizeTable{
      resizeTableType(),
      {},
      14,
      7,
      [&](int32_t firstRow, vector_size_t numRows) {
        return makeResizeRows(firstRow, numRows);
      },
  };
  struct TestParam {
    // Name of the fixture, which holds the file index that the metadata of the
    // data file that Paimon Java writes embeds, or else that the index file
    // next to it holds.
    std::string name;
    IndexTable table;
    std::unordered_map<std::string, std::string> options;

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  const auto bloomOptions = [](std::string_view items) {
    const std::vector<std::string> columns{
        "ti", "si", "i", "l", "f", "d", "s", "dt", "ts", "ts6", "bin"};
    std::unordered_map<std::string, std::string> options{
        {"file-index.bloom-filter.columns", folly::join(",", columns)},
    };
    for (const auto& column : columns) {
      options.emplace(
          fmt::format("file-index.bloom-filter.{}.items", column), items);
    }
    return options;
  };
  auto bloomFileOptions = bloomOptions("100");
  bloomFileOptions.emplace("file-index.bloom-filter.s.fpp", "0.01");
  const std::vector<TestParam> testSettings = {
      {"index_bloom_embedded", indexTable, bloomOptions("5")},
      {"index_bloom_file", indexTable, bloomFileOptions},
      {"index_bitmap",
       indexTable,
       {{"file-index.bitmap.columns", "b,ti,si,i,l,f,d,s,dt,ts,ts6,bin0"},
        {"file-index.bitmap.i.version", "1"},
        {"file-index.bitmap.l.index-block-size", "64 b"}}},
      {"index_map",
       indexTable,
       {{"file-index.bloom-filter.columns", "m[a], m[b] ,s"},
        {"file-index.bloom-filter.m.items", "10"},
        {"file-index.bloom-filter.m[b].items", "20"},
        {"file-index.bloom-filter.s.items", "10"},
        {"file-index.bitmap.columns", "m[a],m[c],s"},
        {"file-index.in-manifest-threshold", "2 kb"}}},
      {"index_single",
       indexTable,
       {{"file-index.bloom-filter.columns", "i"},
        {"file-index.bloom-filter.i.items", "5"},
        {"file-index.in-manifest-threshold", "0 b"}}},
      {"index_bitmap_containers",
       containerTable,
       {{"file-index.bitmap.columns", "spaced,runs,sparse"}}},
      {"index_bitmap_resize",
       resizeTable,
       {{"file-index.bitmap.columns", "resized,unresized"},
        {"file-index.bitmap.resized.version", "1"},
        {"file-index.bitmap.unresized.version", "1"}}},
      // 'm[d]' has only zeros, which take no bits, and 'm[z]' has no values:
      // the map has no key 'z'.
      {"index_bsi",
       indexTable,
       {{"file-index.bsi.columns", "ti,si,i,l,dt,ts,ts6,dec,m[b],m[d],m[z]"}}},
      // The chunks of the dictionaries of 'ti' and 'i' hold three values each,
      // those of 's' hold up to 20 bytes of values after their first, and
      // those of 'l' hold one value each, as Java's int cast makes 4 GB 0
      // bytes.
      // The positions of the one value of 'm[c]' take one bit, and those of the
      // no values of 'm[z]' take 64.
      {"index_range_bitmap",
       indexTable,
       {{"file-index.range-bitmap.columns",
         "b,ti,si,i,l,f,d,s,dt,ts,ts6,dec,m[a],m[c],m[z]"},
        {"file-index.range-bitmap.ti.chunk-size", "2 b"},
        {"file-index.range-bitmap.i.chunk-size", "8 b"},
        {"file-index.range-bitmap.s.chunk-size", "20 b"},
        {"file-index.range-bitmap.l.chunk-size", "4 gb"}}},
  };
  std::vector<std::string> formats{"parquet"};
#ifdef VELOX_ENABLE_NIMBLE
  formats.emplace_back("nimble");
#endif
  for (const auto& testData : testSettings) {
    for (const auto& format : formats) {
      SCOPED_TRACE(
          fmt::format("{}, format {}", testData.debugString(), format));
      tableDirectory_ = common::testutil::TempDirectoryPath::create();
      auto options = testData.options;
      options["file.format"] = format;
      // Writes the rows of the data file in batches, which the indexes take
      // one after another.
      const auto& table = testData.table;
      std::vector<RowVectorPtr> batches;
      for (vector_size_t firstRow = 0; firstRow < table.numRows;
           firstRow += table.batchSize) {
        batches.emplace_back(table.makeRows(
            firstRow, std::min(table.batchSize, table.numRows - firstRow)));
      }
      const auto written = write(
          makeHandle({
              .rowType = table.rowType,
              .timestampPrecisions = table.timestampPrecisions,
              .options = options,
          }),
          batches);
      ASSERT_EQ(written.messages.size(), 1);
      ASSERT_EQ(written.messages[0].dataIncrement.newFiles.size(), 1);
      const auto& file = written.messages[0].dataIncrement.newFiles[0];

      const auto& expected = fixture(testData.name);
      std::string index;
      std::string expectedIndex;
      if (expected.count("embeddedIndex") > 0) {
        ASSERT_TRUE(file.embeddedIndex.has_value());
        EXPECT_THAT(file.extraFiles, testing::IsEmpty());
        index = *file.embeddedIndex;
        expectedIndex =
            folly::unhexlify(expected.at("embeddedIndex").asString());
      } else {
        EXPECT_EQ(file.embeddedIndex, std::nullopt);
        const auto indexFileName = file.fileName + ".index";
        EXPECT_THAT(file.extraFiles, testing::ElementsAre(indexFileName));
        index = readFileBytes(written.paths.at(indexFileName));
        expectedIndex = folly::unhexlify(expected.at("indexFile").asString());
      }
      // The format lists the indexes in another order than Paimon Java, which
      // lists them in the order of its hash maps, but each has the same bytes.
      const auto indexes = parseFileIndex(index);
      EXPECT_EQ(indexes, parseFileIndex(expectedIndex));
      EXPECT_EQ(index.size(), expectedIndex.size());
      if (indexes.size() == 1 && indexes.begin()->second.size() == 1) {
        EXPECT_EQ(folly::hexlify(index), folly::hexlify(expectedIndex));
      }
      // The data file has the size of what the writer wrote to it.
      EXPECT_EQ(
          file.fileSize,
          std::filesystem::file_size(written.paths.at(file.fileName)));
    }
  }
}

TEST_F(PaimonDataSinkTest, fileIndexThreshold) {
  struct TestParam {
    std::string threshold;
    bool embedded;

    std::string debugString() const {
      return fmt::format("threshold {}, embedded {}", threshold, embedded);
    }
  };
  // The metadata embeds the 60 bytes of the index of case 'index_single'
  // unless they are more than 'file-index.in-manifest-threshold'.
  const auto expected =
      folly::unhexlify(fixture("index_single").at("indexFile").asString());
  ASSERT_EQ(expected.size(), 60);
  const std::vector<TestParam> testSettings = {{"60 b", true}, {"59 b", false}};
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto written = write(
        makeHandle({
            .rowType = indexTableType(),
            .timestampPrecisions = {{"ts", 3}, {"ts6", 6}},
            .options =
                {
                    {"file-index.bloom-filter.columns", "i"},
                    {"file-index.bloom-filter.i.items", "5"},
                    {"file-index.in-manifest-threshold", testData.threshold},
                },
        }),
        {makeIndexRows(0, 30)});
    ASSERT_EQ(written.messages.size(), 1);
    ASSERT_EQ(written.messages[0].dataIncrement.newFiles.size(), 1);
    const auto& file = written.messages[0].dataIncrement.newFiles[0];
    if (testData.embedded) {
      EXPECT_EQ(file.embeddedIndex, expected);
      EXPECT_THAT(file.extraFiles, testing::IsEmpty());
    } else {
      EXPECT_EQ(file.embeddedIndex, std::nullopt);
      const auto indexFileName = file.fileName + ".index";
      EXPECT_THAT(file.extraFiles, testing::ElementsAre(indexFileName));
      EXPECT_EQ(readFileBytes(written.paths.at(indexFileName)), expected);
    }
  }
}

TEST_F(PaimonDataSinkTest, bsiIndexValues) {
  // Paimon Java's bsi index takes the unscaled long of a DECIMAL value, which
  // a DECIMAL of a precision above 18 has when it fits in a long. Parquet
  // files take such decimals, and Nimble files do not.
  const auto rowType = ROW({{"l", BIGINT()}, {"dec", DECIMAL(20, 2)}});
  const auto makeRows =
      [&](const std::vector<std::optional<int64_t>>& longs,
          const std::vector<std::optional<int128_t>>& decimals) {
        return makeRowVector(
            rowType->names(),
            {makeNullableFlatVector<int64_t>(longs),
             makeNullableFlatVector<int128_t>(decimals, DECIMAL(20, 2))});
      };
  const auto makeIndexHandle = [&]() {
    return makeHandle({
        .rowType = rowType,
        .options =
            {{"file-index.bsi.columns", "l,dec"},
             {"file-index.in-manifest-threshold", "1 mb"}},
    });
  };
  constexpr auto kMaxLong = std::numeric_limits<int64_t>::max();
  constexpr auto kMinLong = std::numeric_limits<int64_t>::min();
  {
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const std::vector<std::optional<int64_t>> values{
        0, -1, kMaxLong, std::nullopt, kMinLong + 1, 12'345};
    const auto written = write(
        makeIndexHandle(),
        {makeRows(
            values,
            std::vector<std::optional<int128_t>>(
                values.begin(), values.end()))});
    ASSERT_EQ(written.messages.size(), 1);
    ASSERT_EQ(written.messages[0].dataIncrement.newFiles.size(), 1);
    const auto& file = written.messages[0].dataIncrement.newFiles[0];
    ASSERT_TRUE(file.embeddedIndex.has_value());
    const auto indexes = parseFileIndex(*file.embeddedIndex);
    ASSERT_EQ(indexes.size(), 2);
    EXPECT_EQ(indexes.at("dec").at("bsi"), indexes.at("l").at("bsi"));
  }
  // Java fails to make a long of a larger decimal, and to negate the smallest
  // long.
  {
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    VELOX_ASSERT_THROW(
        write(
            makeIndexHandle(),
            {makeRows({1, 2}, {1, static_cast<int128_t>(kMaxLong) + 1})}),
        "Paimon bsi index must have DECIMAL values whose unscaled values fit "
        "in a BIGINT: dec");
  }
  {
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    VELOX_ASSERT_THROW(
        write(makeIndexHandle(), {makeRows({1, kMinLong}, {1, 2})}),
        "Paimon bsi index must not have the smallest BIGINT value: l");
  }
}

TEST_F(PaimonDataSinkTest, partitions) {
  // Rows of two partitions and of four buckets go to a writer per bucket of a
  // partition, and the messages hold the partitions as BinaryRows.
  const auto handle = makeHandle({
      .partitionKeys = {"dt", "hr"},
      .options = {{"bucket", "4"}, {"bucket-key", "id"}},
      .overwrite = true,
  });
  const std::vector<RowVectorPtr> batches = {
      makeRows(0, 100, "2024-01-01", 10),
      makeRows(100, 100, std::nullopt, 11),
      makeRows(200, 100, "2024-01-01", 10),
  };
  const auto written = write(handle, batches);
  ASSERT_EQ(written.messages.size(), 8);
  std::set<std::pair<std::string, int32_t>> buckets;
  for (const auto& message : written.messages) {
    buckets.emplace(folly::hexlify(message.partition), message.bucket);
    EXPECT_EQ(message.totalBuckets, 4);
    ASSERT_EQ(message.dataIncrement.newFiles.size(), 1);
    const auto& file = message.dataIncrement.newFiles[0];
    EXPECT_THAT(
        written.paths.at(file.fileName),
        testing::EndsWith(
            fmt::format("/bucket-{}/{}", message.bucket, file.fileName)));
  }
  auto writer = PaimonBinaryWriter::row(2);
  writer.writeBinary(0, "2024-01-01");
  writer.writeInt(1, 10);
  const auto firstPartition =
      folly::hexlify(PaimonBinaryRow::serialize(2, writer.complete()));
  writer.reset();
  writer.setNullAt(0);
  writer.writeInt(1, 11);
  const auto secondPartition =
      folly::hexlify(PaimonBinaryRow::serialize(2, writer.complete()));
  std::set<std::pair<std::string, int32_t>> expectedBuckets;
  for (int32_t bucket = 0; bucket < 4; ++bucket) {
    expectedBuckets.emplace(firstPartition, bucket);
    expectedBuckets.emplace(secondPartition, bucket);
  }
  EXPECT_EQ(buckets, expectedBuckets);
  assertReadBack(written, batches);
}

TEST_F(PaimonDataSinkTest, sequenceNumbers) {
  struct TestParam {
    std::string name;
    std::unordered_map<std::string, std::string> options;
    bool overwrite{false};
    bool restored{false};
    std::vector<std::pair<int64_t, int64_t>> sequenceNumbers;

    std::string debugString() const {
      return fmt::format("name {}", name);
    }
  };
  // Files of a restored bucket number their rows after the largest existing
  // sequence number, 41. Writes to unaware buckets and overwrites restore
  // nothing, and each file of a data-evolution table numbers its rows from 0.
  // The restore returns no existing files, which writes that compact need.
  const std::vector<TestParam> testSettings = {
      {"fixed",
       {{"bucket", "1"}, {"bucket-key", "id"}, {"write-only", "true"}},
       false,
       true,
       {{42, 44}, {45, 47}}},
      {"overwrite",
       {{"bucket", "1"}, {"bucket-key", "id"}},
       true,
       false,
       {{0, 2}, {3, 5}}},
      {"writeOnly",
       {{"bucket", "1"},
        {"bucket-key", "id"},
        {"bucket-append-ordered", "false"},
        {"write-only", "true"}},
       false,
       false,
       {{0, 2}, {3, 5}}},
      {"unaware", {}, false, false, {{0, 2}, {3, 5}}},
      {"dataEvolution",
       {{"bucket", "1"},
        {"bucket-key", "id"},
        {"data-evolution.enabled", "true"}},
       false,
       true,
       {{0, 2}, {0, 2}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options["target-file-size"] = "1 b";
    const auto restore = std::make_shared<RecordingWriteRestore>(
        PaimonWriteRestore::Bucket{.totalBuckets = 1, .maxSequenceNumber = 41});
    const auto handle = makeHandle({
        .partitionKeys = {"dt"},
        .options = options,
        .overwrite = testData.overwrite,
        .restore = restore,
    });
    const std::vector<RowVectorPtr> batches = {
        makeRows(0, 3, "a", 0),
        makeRows(3, 3, "a", 0),
    };
    const auto written = write(handle, batches);
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_THAT(
        sequenceNumbers(written.messages[0]),
        testing::ElementsAreArray(testData.sequenceNumbers));
    auto partition = PaimonBinaryWriter::row(1);
    partition.writeBinary(0, "a");
    if (testData.restored) {
      EXPECT_THAT(
          restore->requests(),
          testing::ElementsAre(
              RecordingWriteRestore::Request{
                  std::string(partition.complete()), 0}));
    } else {
      EXPECT_THAT(restore->requests(), testing::IsEmpty());
    }
  }
}

// A write to a fixed bucket of an append-only table compacts the bucket when
// it closes, as Paimon Java's BucketedAppendCompactManager does before a
// commit: the first 'compaction.min.file-num' files by sequence number,
// existing and new, or with 'full-compaction.delta-commits' all files if most
// are small. The rows of the new files take the sequence numbers from those of
// the first rewritten file on. The new files roll over after batches
// of up to 'write.batch-size' rows, each of which comes from one of the
// rewritten files, which have 2 rows each. An overwrite leaves out the existing
// files.
TEST_F(PaimonDataSinkTest, appendCompaction) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    bool overwrite{false};
    // Number of files that the compaction rewrites: the first of the 3
    // existing files, and then the new file.
    size_t numCompacted{0};
    // Number of files that the compaction writes.
    size_t numCompactedFiles{0};

    std::string debugString() const {
      return fmt::format(
          "options {}, overwrite {}", fmt::join(options, ", "), overwrite);
    }
  };
  // A full compaction leaves no files for another compaction of the write to
  // pick. Files of 1 byte are not small, so only
  // 'compaction.force-rewrite-all-files' rewrites them, each into a file of
  // its own.
  const std::vector<TestParam> testSettings = {
      {{{"compaction.min.file-num", "2"}}, false, 2, 1},
      {{{"compaction.min.file-num", "4"}}, false, 4, 1},
      {{}, false, 0, 0},
      {{{"full-compaction.delta-commits", "1"}}, false, 4, 1},
      {{{"full-compaction.delta-commits", "1"},
        {"compaction.min.file-num", "1"}},
       false,
       4,
       1},
      {{{"full-compaction.delta-commits", "1"},
        {"compaction.force-rewrite-all-files", "true"},
        {"target-file-size", "1 b"}},
       false,
       4,
       4},
      {{{"compaction.min.file-num", "2"}, {"write-only", "true"}}, false, 0, 0},
      {{{"compaction.min.file-num", "2"}, {"bucket-append-ordered", "false"}},
       true,
       0,
       0},
      {{{PaimonTableOptions::kCompactionMinFileNum, "3"},
        {PaimonTableOptions::kTargetFileSize, "1 b"}},
       false,
       3,
       3},
      {{{PaimonTableOptions::kCompactionMinFileNum, "3"},
        {PaimonTableOptions::kTargetFileSize, "1 b"},
        {PaimonTableOptions::kWriteBatchSize, "1"}},
       false,
       3,
       6},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto existingFiles = writeAppendFiles({});
    // Compactions skip files that their metadata makes larger than
    // 'target-file-size', which is a byte in some of the cases.
    for (auto& file : existingFiles) {
      file.fileSize = 0;
    }
    auto options = testData.options;
    options.insert({
        {"bucket", "1"},
        {"bucket-key", "id"},
        {"target-file-size", "1 mb"},
    });
    const auto written = write(
        makeHandle({
            .rowType = appendTableType(),
            .options = options,
            .overwrite = testData.overwrite,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{
                    .totalBuckets = 1,
                    .maxSequenceNumber = 5,
                    .dataFiles = existingFiles,
                }),
        }),
        {makeAppendRows({6, 7})});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    ASSERT_EQ(message.dataIncrement.newFiles.size(), 1);
    const auto& newFile = message.dataIncrement.newFiles[0];
    EXPECT_EQ(newFile.minSequenceNumber, 6);
    EXPECT_EQ(newFile.maxSequenceNumber, 7);
    const auto& increment = message.compactIncrement;
    if (testData.numCompacted == 0) {
      EXPECT_EQ(increment, PaimonCommitMessage::CompactIncrement{});
      continue;
    }
    auto files = existingFiles;
    files.emplace_back(newFile);
    EXPECT_THAT(
        increment.filesToRemove,
        testing::ElementsAreArray(
            files.begin(), files.begin() + testData.numCompacted));
    EXPECT_THAT(increment.newIndexFiles, testing::IsEmpty());
    // The ids of the rows are their sequence numbers.
    ASSERT_EQ(increment.filesToAdd.size(), testData.numCompactedFiles);
    int64_t sequenceNumber{0};
    for (const auto& compacted : increment.filesToAdd) {
      SCOPED_TRACE(compacted.fileName);
      EXPECT_EQ(compacted.minSequenceNumber, sequenceNumber);
      EXPECT_EQ(
          compacted.maxSequenceNumber, sequenceNumber + compacted.rowCount - 1);
      EXPECT_EQ(compacted.fileSource, PaimonDataFile::Source::kCompact);
      EXPECT_EQ(compacted.level, 0);
      EXPECT_EQ(compacted.deleteRowCount, 0);
      EXPECT_EQ(compacted.schemaId, 3);
      EXPECT_EQ(
          compacted.fileSize,
          std::filesystem::file_size(written.paths.at(compacted.fileName)));
      std::vector<int64_t> ids(static_cast<size_t>(compacted.rowCount));
      std::iota(ids.begin(), ids.end(), sequenceNumber);
      velox::test::assertEqualVectors(
          makeAppendRows(ids),
          readDataFile(
              written.paths.at(compacted.fileName),
              dwio::common::FileFormat::PARQUET,
              appendTableType(),
              makeFieldIds(*appendTableType())));
      sequenceNumber += compacted.rowCount;
    }
    EXPECT_EQ(sequenceNumber, static_cast<int64_t>(2 * testData.numCompacted));
  }
}

// Compactions of append-only tables rewrite timestamps with all their digits,
// whatever precision the session reads them with. A full compaction rewrites
// each of the 2 files of the write into a file of its own.
TEST_F(PaimonDataSinkTest, appendCompactionTimestamps) {
  const auto rowType =
      ROW({{"id", BIGINT()}, {"ts6", TIMESTAMP()}, {"ts9", TIMESTAMP()}});
  const std::vector<RowVectorPtr> batches = {
      makeRowVector(
          rowType->names(),
          {makeFlatVector<int64_t>({0}),
           makeFlatVector<Timestamp>({Timestamp(1, 123'456'000)}),
           makeFlatVector<Timestamp>({Timestamp(1, 123'456'789)})}),
      makeRowVector(
          rowType->names(),
          {makeFlatVector<int64_t>({1}),
           makeFlatVector<Timestamp>({Timestamp(-1, 999'999'000)}),
           makeFlatVector<Timestamp>({Timestamp(-1, 999'999'999)})}),
  };
  const auto written = write(
      makeHandle({
          .rowType = rowType,
          .timestampPrecisions = {{"ts6", 6}, {"ts9", 9}},
          .options =
              {{"bucket", "1"},
               {"bucket-key", "id"},
               {"target-file-size", "1 b"},
               {"full-compaction.delta-commits", "1"},
               {"compaction.force-rewrite-all-files", "true"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      batches);
  ASSERT_EQ(written.messages.size(), 1);
  const auto& compacted = written.messages[0].compactIncrement.filesToAdd;
  ASSERT_EQ(compacted.size(), batches.size());
  for (size_t i = 0; i < compacted.size(); ++i) {
    SCOPED_TRACE(compacted[i].fileName);
    velox::test::assertEqualVectors(
        batches[i],
        readDataFile(
            written.paths.at(compacted[i].fileName),
            dwio::common::FileFormat::PARQUET,
            rowType,
            makeFieldIds(*rowType)));
  }
}

// Writes do not support the compactions of Paimon Java that read the files
// without the rows that deletion vectors delete, or that sort the files of a
// bucket by the clustering columns.
TEST_F(PaimonDataSinkTest, appendCompactionErrors) {
  const auto makeSink =
      [&](std::unordered_map<std::string, std::string> options) {
        options.insert({{"bucket", "1"}, {"bucket-key", "id"}});
        const auto handle = makeHandle({
            .rowType = appendTableType(),
            .options = options,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        });
        return connector_->createDataSink(
            inputType(*handle),
            handle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit);
      };
  VELOX_ASSERT_THROW(
      makeSink({{"deletion-vectors.enabled", "true"}}),
      "Paimon write compactions do not support the table option: "
      "deletion-vectors.enabled");
  EXPECT_NE(
      makeSink({{"deletion-vectors.enabled", "true"}, {"write-only", "true"}}),
      nullptr);
  VELOX_ASSERT_THROW(
      makeSink(
          {{"bucket-append-ordered", "false"},
           {"clustering.incremental", "true"}}),
      "Paimon write compactions do not support the table option: "
      "clustering.incremental");
  // Paimon Java clusters only unordered buckets.
  EXPECT_NE(makeSink({{"clustering.incremental", "true"}}), nullptr);
  EXPECT_NE(
      makeSink(
          {{"bucket-append-ordered", "false"},
           {"clustering.incremental", "true"},
           {"write-only", "true"}}),
      nullptr);
}

TEST_F(PaimonDataSinkTest, bucketMismatch) {
  // The existing files of a bucket were written with 2 buckets, and the table
  // has 4. Paimon Java names the partition with the default
  // 'partition.default-name' and without escaping.
  const auto restore = std::make_shared<RecordingWriteRestore>(
      PaimonWriteRestore::Bucket{.totalBuckets = 2, .maxSequenceNumber = 7});
  {
    const auto handle = makeHandle({
        .options = {{"bucket", "4"}, {"bucket-key", "id"}},
        .restore = restore,
    });
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, "a", 0)}),
        "Try to write table with a new bucket num 4, but the previous bucket "
        "num is 2. Please switch to batch mode, and perform INSERT OVERWRITE "
        "to rescale current data layout first.");
  }
  {
    const auto handle = makeHandle({
        .partitionKeys = {"dt", "hr"},
        .options =
            {{"bucket", "4"},
             {"bucket-key", "id"},
             {"partition.default-name", "custom"}},
        .restore = restore,
    });
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, "a/b=c", 7)}),
        "Try to write partition {dt=a/b=c, hr=7} with a new bucket num 4, but "
        "the previous bucket num is 2.");
    VELOX_ASSERT_THROW(
        write(handle, {makeRows(0, 1, std::nullopt, 7)}),
        "Try to write partition {dt=__DEFAULT_PARTITION__, hr=7} with a new "
        "bucket num 4");
  }
}

// A writer opens a data file for its first row, as Paimon Java's writers do, so
// writes of no rows add no files to the table.
TEST_F(PaimonDataSinkTest, emptyInput) {
  struct TestParam {
    std::vector<std::string> primaryKeys;
    std::unordered_map<std::string, std::string> options;

    std::string debugString() const {
      return fmt::format(
          "primaryKeys [{}], options {}",
          fmt::join(primaryKeys, ", "),
          fmt::join(options, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, {}},
      {{},
       {{PaimonTableOptions::kBucket, "1"},
        {PaimonTableOptions::kBucketKey, "id"}}},
      {{"id"}, {{PaimonTableOptions::kBucket, "1"}}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto written = write(
        makeHandle({
            .primaryKeys = testData.primaryKeys,
            .options = testData.options,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        {makeRows(0, 0, "a", 0)});
    EXPECT_THAT(written.messages, testing::IsEmpty());
    EXPECT_THAT(written.paths, testing::IsEmpty());
  }
}

// An aborted write deletes all files that it created, whether they are open or
// closed, and keeps the files that the table had before.
TEST_F(PaimonDataSinkTest, abort) {
  const auto existingFiles = writeAppendFiles({});
  std::vector<std::string> existingNames;
  existingNames.reserve(existingFiles.size());
  for (const auto& file : existingFiles) {
    existingNames.emplace_back(file.fileName);
  }
  struct TestParam {
    std::string name;
    std::shared_ptr<const PaimonInsertTableHandle> handle;
    std::vector<RowVectorPtr> batches;
    // Smallest number of files that the write creates.
    size_t minFiles;
  };
  const std::vector<TestParam> testSettings{
      // A data file that the writer has not closed yet.
      {"open file",
       makeHandle({.rowType = appendTableType()}),
       {makeAppendRows({10, 11})},
       1},
      // A data file and the file of its file indexes for each batch.
      {"closed files",
       makeHandle({
           .rowType = appendTableType(),
           .options =
               {{PaimonTableOptions::kTargetFileSize, "1 b"},
                {PaimonTableOptions::kFileIndexInManifestThreshold, "1 b"},
                {"file-index.bloom-filter.columns", "name"}},
       }),
       {makeAppendRows({10, 11}), makeAppendRows({12, 13})},
       4},
      // Data and changelog files of the batches, and files of compactions.
      {"compactions",
       makeHandle({
           .rowType = primaryKeyTableType(),
           .primaryKeys = {"name", "id"},
           .options =
               {{PaimonTableOptions::kBucket, "1"},
                {PaimonTableOptions::kChangelogProducer, "input"},
                {PaimonTableOptions::kCompactionMaxSizeAmplificationPercent,
                 "0"},
                {PaimonTableOptions::kNumSortedRunCompactionTrigger, "2"},
                {PaimonTableOptions::kWriteBufferSize, "1 b"}},
           .restore = std::make_shared<RecordingWriteRestore>(
               PaimonWriteRestore::Bucket{}),
       }),
       {makeKeyRows({1, 2}, {10, 20}, {"+I", "+I"}),
        makeKeyRows({1, 3}, {11, 30}, {"+I", "+I"}),
        makeKeyRows({2, 3}, {21, 31}, {"+I", "+I"})},
       7},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.name);
    const auto sink = connector_->createDataSink(
        inputType(*testData.handle),
        testData.handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    for (const auto& batch : testData.batches) {
      sink->appendData(batch);
    }
    EXPECT_GE(listFiles().size(), existingFiles.size() + testData.minFiles);
    sink->abort();
    EXPECT_THAT(listFiles(), testing::UnorderedElementsAreArray(existingNames));
  }
}

// A write that fails to close deletes its files too, since the table writer
// does not abort it then. This one fails to read a file that its compaction
// rewrites.
TEST_F(PaimonDataSinkTest, failedClose) {
  auto existingFiles = writeAppendFiles({});
  std::vector<std::string> existingNames;
  existingNames.reserve(existingFiles.size());
  for (const auto& file : existingFiles) {
    existingNames.emplace_back(file.fileName);
  }
  existingFiles[1].fileName = "missing.parquet";
  const auto handle = makeHandle({
      .rowType = appendTableType(),
      .options =
          {{PaimonTableOptions::kBucket, "1"},
           {PaimonTableOptions::kBucketKey, "id"},
           {PaimonTableOptions::kCompactionMinFileNum, "3"}},
      .restore =
          std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{
              .totalBuckets = 1,
              .maxSequenceNumber = existingFiles.back().maxSequenceNumber,
              .dataFiles = existingFiles,
          }),
  });
  const auto sink = connector_->createDataSink(
      inputType(*handle),
      handle,
      connectorQueryCtx_.get(),
      CommitStrategy::kNoCommit);
  sink->appendData(makeAppendRows({10, 11}));
  EXPECT_TRUE(sink->finish());
  VELOX_ASSERT_THROW(sink->close(), "missing.parquet");
  EXPECT_THAT(listFiles(), testing::UnorderedElementsAreArray(existingNames));
}

#ifdef VELOX_ENABLE_NIMBLE
// The sink reports the statistics of the format writers of all its files, those
// of new rows and those of compactions.
TEST_F(PaimonDataSinkTest, writerRuntimeStats) {
  constexpr const char* kFileFormat{"file.format"};
  constexpr const char* kNimble{"nimble"};
  struct TestParam {
    std::vector<std::string> primaryKeys;
    std::unordered_map<std::string, std::string> options;
    size_t numNewFiles{0};
    size_t numCompactedFiles{0};

    std::string debugString() const {
      return fmt::format("primaryKeys [{}]", fmt::join(primaryKeys, ", "));
    }
  };
  // The rows of the append-only table go to one file, which the compaction
  // rewrites. Each batch of the primary-key table goes to a file of its own.
  const std::vector<TestParam> testSettings = {
      {{},
       {{PaimonTableOptions::kBucketKey, "id"},
        {PaimonTableOptions::kCompactionMinFileNum, "1"}},
       1,
       1},
      {{"id"},
       {{PaimonTableOptions::kWriteBufferSize, "1 b"},
        {PaimonTableOptions::kNumSortedRunCompactionTrigger, "2"},
        {PaimonTableOptions::kCompactionMaxSizeAmplificationPercent, "0"}},
       2,
       1},
  };
  const auto rowType = ROW("id", BIGINT());
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options.insert(
        {{kFileFormat, kNimble}, {PaimonTableOptions::kBucket, "1"}});
    const auto handle = makeHandle({
        .rowType = rowType,
        .primaryKeys = testData.primaryKeys,
        .options = std::move(options),
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    const auto sink = connector_->createDataSink(
        rowType, handle, connectorQueryCtx_.get(), CommitStrategy::kNoCommit);
    sink->appendData(makeRowVector({"id"}, {makeFlatVector<int64_t>({1, 2})}));
    sink->appendData(makeRowVector({"id"}, {makeFlatVector<int64_t>({2, 3})}));
    EXPECT_TRUE(sink->finish());
    const auto written = decode(handle, sink->close());
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    EXPECT_EQ(message.dataIncrement.newFiles.size(), testData.numNewFiles);
    EXPECT_EQ(
        message.compactIncrement.filesToAdd.size(), testData.numCompactedFiles);
    const auto numFiles = testData.numNewFiles + testData.numCompactedFiles;
    const auto stats = sink->stats();
    EXPECT_EQ(stats.numWrittenFiles, numFiles);
    const std::string writtenBytes{
        facebook::nimble::Writer::RuntimeStats::kWrittenBytes};
    ASSERT_TRUE(stats.writerRuntimeStats.contains(writtenBytes));
    EXPECT_EQ(stats.writerRuntimeStats.at(writtenBytes).count, numFiles);
  }
}
#endif

TEST_F(PaimonDataSinkTest, rotation) {
  // Files roll over at 'target-file-size' inside fixed buckets too, and not
  // before it.
  for (const auto* targetFileSize : {"1 b", "256 mb"}) {
    SCOPED_TRACE(targetFileSize);
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .options =
            {{"bucket", "1"},
             {"bucket-key", "id"},
             {"target-file-size", targetFileSize}},
        .overwrite = true,
    });
    const std::vector<RowVectorPtr> batches = {
        makeRows(0, 10, "a", 0),
        makeRows(10, 10, "a", 0),
        makeRows(20, 10, "a", 0),
    };
    const auto written = write(handle, batches);
    ASSERT_EQ(written.messages.size(), 1);
    std::vector<std::string> names;
    for (const auto& file : written.messages[0].dataIncrement.newFiles) {
      names.emplace_back(maskUuid(file.fileName));
    }
    if (std::string_view(targetFileSize) == "1 b") {
      EXPECT_THAT(
          names,
          testing::ElementsAre(
              "data-<uuid>-0.parquet",
              "data-<uuid>-1.parquet",
              "data-<uuid>-2.parquet"));
    } else {
      EXPECT_THAT(names, testing::ElementsAre("data-<uuid>-0.parquet"));
    }
    assertReadBack(written, batches);
  }
}

// Returns the columns of the data files of a table of the columns 'tableType'
// with the primary key (name, id), with their field IDs: the _KEY_ columns of
// the primary key unless 'thinMode', _SEQUENCE_NUMBER, _VALUE_KIND, and the
// columns of the table with the field IDs of makeFieldIds().
std::pair<RowTypePtr, std::vector<PaimonFieldId>> primaryKeyFileColumns(
    const RowType& tableType,
    bool thinMode) {
  const auto tableFieldIds = makeFieldIds(tableType);
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  std::vector<PaimonFieldId> fieldIds;
  if (!thinMode) {
    for (const auto* key : {"name", "id"}) {
      const auto index = tableType.getChildIdx(key);
      names.emplace_back(fmt::format("_KEY_{}", key));
      types.emplace_back(tableType.childAt(index));
      fieldIds.push_back(
          {PaimonSpecialFields::keyFieldId(tableFieldIds[index].id), {}});
    }
  }
  names.emplace_back("_SEQUENCE_NUMBER");
  types.emplace_back(BIGINT());
  fieldIds.push_back({PaimonSpecialFields::kSequenceNumberFieldId, {}});
  names.emplace_back("_VALUE_KIND");
  types.emplace_back(TINYINT());
  fieldIds.push_back({PaimonSpecialFields::kValueKindFieldId, {}});
  for (column_index_t i = 0; i < tableType.size(); ++i) {
    names.emplace_back(tableType.nameOf(i));
    types.emplace_back(tableType.childAt(i));
    fieldIds.emplace_back(tableFieldIds[i]);
  }
  return {ROW(std::move(names), std::move(types)), std::move(fieldIds)};
}

TEST_F(PaimonDataSinkTest, primaryKeyFiles) {
  struct TestParam {
    // Name of the fixture, which Paimon Java wrote with the options of the
    // case. The Nimble cases compare with the Parquet fixtures of the same
    // options, whose files take the same statistics. Paimon Java writes the
    // files of the postpone bucket as Avro files without statistics.
    std::string name;
    std::unordered_map<std::string, std::string> options;
    dwio::common::FileFormat format{dwio::common::FileFormat::PARQUET};

    std::string debugString() const {
      return fmt::format("name {}, format {}", name, format);
    }
  };
  const std::vector<TestParam> testSettings = {
      {"pk_deduplicate",
       {{"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}}},
#ifdef VELOX_ENABLE_NIMBLE
      {"pk_deduplicate",
       {{"file.format", "nimble"},
        {"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}},
       dwio::common::FileFormat::NIMBLE},
#endif
      {"pk_first_row",
       {{"merge-engine", "first-row"}, {"rowkind.field", "kind"}}},
      {"pk_partial_update",
       {{"merge-engine", "partial-update"},
        {"partial-update.remove-record-on-delete", "true"},
        {"rowkind.field", "kind"}}},
      {"pk_partial_update_groups",
       {{"merge-engine", "partial-update"},
        {"fields.seq.sequence-group", "price,tag"},
        {"rowkind.field", "kind"}}},
      {"pk_aggregation",
       {{"merge-engine", "aggregation"},
        {"fields.v.aggregate-function", "sum"},
        {"fields.price.aggregate-function", "max"},
        {"fields.price.ignore-retract", "true"},
        {"rowkind.field", "kind"}}},
      {"pk_aggregation_remove_on_delete",
       {{"merge-engine", "aggregation"},
        {"fields.v.aggregate-function", "sum"},
        {"aggregation.remove-record-on-delete", "true"},
        {"rowkind.field", "kind"}}},
      {"pk_sequence_field",
       {{"sequence.field", "seq"}, {"rowkind.field", "kind"}}},
      {"pk_thin", {{"data-file.thin-mode", "true"}, {"rowkind.field", "kind"}}},
      {"pk_ignore_delete",
       {{"ignore-delete", "true"}, {"rowkind.field", "kind"}}},
      {"pk_ignore_update_before",
       {{"ignore-update-before", "true"}, {"rowkind.field", "kind"}}},
      {"pk_input_changelog",
       {{"changelog-producer", "input"},
        {"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}}},
#ifdef VELOX_ENABLE_NIMBLE
      {"pk_input_changelog",
       {{"file.format", "nimble"},
        {"changelog-producer", "input"},
        {"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}},
       dwio::common::FileFormat::NIMBLE},
#endif
      {"pk_input_changelog_thin",
       {{"changelog-producer", "input"},
        {"changelog-file.prefix", "log-"},
        {"data-file.thin-mode", "true"},
        {"rowkind.field", "kind"}}},
      {"pk_first_columns",
       {{"metadata.stats-mode", "full"},
        {"metadata.stats-keep-first-n-columns", "2"},
        {"rowkind.field", "kind"}}},
#ifdef VELOX_ENABLE_NIMBLE
      {"pk_first_columns",
       {{"file.format", "nimble"},
        {"metadata.stats-mode", "full"},
        {"metadata.stats-keep-first-n-columns", "2"},
        {"rowkind.field", "kind"}},
       dwio::common::FileFormat::NIMBLE},
#endif
      {"pk_postpone",
       {{"bucket", "-2"},
        {"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}}},
#ifdef VELOX_ENABLE_NIMBLE
      {"pk_postpone",
       {{"file.format", "nimble"},
        {"bucket", "-2"},
        {"rowkind.field", "kind"},
        {"file-index.bloom-filter.columns", "tag"},
        {"file-index.bloom-filter.tag.items", "5"}},
       dwio::common::FileFormat::NIMBLE},
#endif
      {"pk_postpone_retracts",
       {{"bucket", "-2"},
        {"data-file.thin-mode", "true"},
        {"rowkind.field", "kind"}}},
  };
  const auto tableType = primaryKeyTableType();
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options.emplace("bucket", "1");
    // Paimon Java wrote the fixtures with 'write-only', so it did not compact
    // them.
    options.emplace("write-only", "true");
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options = options,
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    const auto& expected = fixture(testData.name);
    const auto written =
        write(handle, {makeFixtureRows(tableType, expected.at("input"))});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    EXPECT_EQ(message.bucket, expected.at("bucket").asInt());
    EXPECT_EQ(message.totalBuckets, expected.at("totalBuckets").asInt());
    const bool thinMode = options.contains("data-file.thin-mode");
    const auto [fileType, fileFieldIds] =
        primaryKeyFileColumns(*tableType, thinMode);
    // The rows of the files as Paimon Java reads them: their sequence numbers,
    // row kinds and columns.
    std::vector<std::string> rowNames{"_SEQUENCE_NUMBER", "_VALUE_KIND"};
    std::vector<TypePtr> rowTypes{BIGINT(), TINYINT()};
    for (column_index_t i = 0; i < tableType->size(); ++i) {
      rowNames.emplace_back(tableType->nameOf(i));
      rowTypes.emplace_back(tableType->childAt(i));
    }
    const auto rowType = ROW(rowNames, rowTypes);
    // Checks the data or changelog file 'file' against its fixture
    // 'expectedFile', and returns its rows.
    const auto checkFile = [&](const PaimonCommitMessage::DataFile& file,
                               const folly::dynamic& expectedFile) {
      SCOPED_TRACE(file.fileName);
      auto expectedName = expectedFile.at("fileName").asString();
      // The sink writes the files of the fixtures in the format of the case.
      expectedName.replace(
          expectedName.rfind('.'),
          std::string::npos,
          testData.format == dwio::common::FileFormat::NIMBLE ? ".nimble"
                                                              : ".parquet");
      EXPECT_EQ(maskWriteId(maskUuid(file.fileName)), expectedName);
      EXPECT_EQ(file.rowCount, expectedFile.at("rowCount").asInt());
      EXPECT_EQ(
          folly::hexlify(file.minKey), expectedFile.at("minKey").asString());
      EXPECT_EQ(
          folly::hexlify(file.maxKey), expectedFile.at("maxKey").asString());
      // primaryKeyPostpone checks the statistics of the postpone bucket.
      if (message.bucket !=
          PaimonInsertTableHandle::WriteOptions::kPostponeBucket) {
        assertStats(file.keyStats, expectedFile.at("keyStats"));
        assertValueStats(file, expectedFile);
      }
      EXPECT_EQ(
          file.minSequenceNumber, expectedFile.at("minSequenceNumber").asInt());
      EXPECT_EQ(
          file.maxSequenceNumber, expectedFile.at("maxSequenceNumber").asInt());
      EXPECT_EQ(file.deleteRowCount, expectedFile.at("deleteRowCount").asInt());
      EXPECT_EQ(file.level, expectedFile.at("level").asInt());
      EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kAppend);
      EXPECT_EQ(file.schemaId, 3);
      EXPECT_THAT(file.extraFiles, testing::IsEmpty());
      const auto& embeddedIndex = expectedFile.at("embeddedIndex");
      EXPECT_EQ(
          file.embeddedIndex.has_value()
              ? std::optional<std::string>(folly::hexlify(*file.embeddedIndex))
              : std::nullopt,
          embeddedIndex.isNull()
              ? std::nullopt
              : std::optional<std::string>(embeddedIndex.asString()));
      EXPECT_EQ(
          file.fileSize,
          std::filesystem::file_size(written.paths.at(file.fileName)));

      auto fileRows = readDataFile(
          written.paths.at(file.fileName),
          testData.format,
          fileType,
          fileFieldIds);
      std::vector<VectorPtr> columns;
      columns.reserve(rowNames.size());
      for (const auto& name : rowNames) {
        columns.emplace_back(fileRows->childAt(name));
      }
      velox::test::assertEqualVectors(
          makeFixtureRows(rowType, expectedFile.at("rows")),
          makeRowVector(rowNames, columns));
      // The _KEY_ columns copy the primary key columns.
      if (!thinMode) {
        velox::test::assertEqualVectors(
            fileRows->childAt("name"), fileRows->childAt("_KEY_name"));
        velox::test::assertEqualVectors(
            fileRows->childAt("id"), fileRows->childAt("_KEY_id"));
      }
      return fileRows;
    };
    // Changelog files hold the rows of the writes before they merge, which
    // batch reads do not read.
    const auto& changelogFiles = message.dataIncrement.changelogFiles;
    const auto& expectedChangelogFiles = expected.at("changelogFiles");
    ASSERT_EQ(changelogFiles.size(), expectedChangelogFiles.size());
    for (size_t i = 0; i < changelogFiles.size(); ++i) {
      checkFile(changelogFiles[i], expectedChangelogFiles[i]);
    }
    const auto& files = message.dataIncrement.newFiles;
    const auto& expectedFiles = expected.at("files");
    ASSERT_EQ(files.size(), expectedFiles.size());
    std::vector<RowVectorPtr> readBack;
    for (size_t i = 0; i < files.size(); ++i) {
      const auto fileRows = checkFile(files[i], expectedFiles[i]);
      // A merge read keeps the INSERT and UPDATE_AFTER rows of the files,
      // which have one row per key.
      std::vector<vector_size_t> kept;
      const auto* kinds =
          fileRows->childAt("_VALUE_KIND")->asFlatVector<int8_t>();
      for (vector_size_t row = 0; row < fileRows->size(); ++row) {
        const auto kind = paimonRowKindFromValue(kinds->valueAt(row));
        if (kind == PaimonRowKind::kInsert ||
            kind == PaimonRowKind::kUpdateAfter) {
          kept.push_back(row);
        }
      }
      std::vector<VectorPtr> tableColumns;
      tableColumns.reserve(tableType->size());
      for (const auto& name : tableType->names()) {
        tableColumns.emplace_back(fileRows->childAt(name));
      }
      const auto tableRows = makeRowVector(tableType->names(), tableColumns);
      const auto numKept = static_cast<vector_size_t>(kept.size());
      auto keptRows = std::static_pointer_cast<RowVector>(
          BaseVector::create(tableType, numKept, pool()));
      for (vector_size_t j = 0; j < numKept; ++j) {
        keptRows->copy(tableRows.get(), j, kept[j], 1);
      }
      readBack.emplace_back(std::move(keptRows));
    }
    // Batch reads of Paimon Java skip the postpone bucket, whose files hold
    // unmerged rows.
    if (message.bucket !=
        PaimonInsertTableHandle::WriteOptions::kPostponeBucket) {
      assertPrimaryKeyReadBack(written, options, readBack);
    }
  }
}

TEST_F(PaimonDataSinkTest, primaryKeySequenceNumbers) {
  // The rows of a restored bucket take the sequence numbers after the largest
  // existing one, 41, in the order of the rows over the batches. A merged row
  // takes that of the last row of its key. The restore returns none of the
  // files of the bucket, which a write that compacts needs.
  const auto restore = std::make_shared<RecordingWriteRestore>(
      PaimonWriteRestore::Bucket{.totalBuckets = 1, .maxSequenceNumber = 41});
  const auto tableType = primaryKeyTableType();
  const auto handle = makeHandle({
      .rowType = tableType,
      .primaryKeys = {"name", "id"},
      .options = {{"bucket", "1"}, {"write-only", "true"}},
      .restore = restore,
  });
  const auto makeBatch = [&](const std::vector<int64_t>& ids,
                             const std::vector<int32_t>& values) {
    const auto numRows = static_cast<vector_size_t>(ids.size());
    return makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(ids),
            makeConstant<std::string>("a", numRows),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeFlatVector<int32_t>(values),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  const auto written =
      write(handle, {makeBatch({1, 2}, {10, 20}), makeBatch({1}, {30})});
  ASSERT_EQ(written.messages.size(), 1);
  EXPECT_THAT(
      sequenceNumbers(written.messages[0]),
      testing::ElementsAre(std::pair<int64_t, int64_t>{43, 44}));
  EXPECT_THAT(
      restore->requests(),
      testing::ElementsAre(
          RecordingWriteRestore::Request{
              std::string(PaimonBinaryWriter::row(0).complete()), 0}));
  const auto& file = written.messages[0].dataIncrement.newFiles[0];
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto fileRows = readDataFile(
      written.paths.at(file.fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({44, 43}), fileRows->childAt("_SEQUENCE_NUMBER"));
  velox::test::assertEqualVectors(
      makeFlatVector<int32_t>({30, 20}), fileRows->childAt("v"));
}

// The last row of a key in the order of its sequence field wins, whether the
// rows meet in the write buffer or a read merges them from the files of several
// writes of the buffer. Paimon Java 1.4.1 ignores the sort order in the buffer.
TEST_F(PaimonDataSinkTest, primaryKeySequenceFieldSortOrder) {
  const auto tableType = primaryKeyTableType();
  const auto makeBatch = [&](const std::vector<int64_t>& ids,
                             const std::vector<std::optional<int64_t>>& seqs) {
    const auto numRows = static_cast<vector_size_t>(ids.size());
    return makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(ids),
            makeConstant<std::string>("a", numRows),
            makeNullableFlatVector<int64_t>(seqs),
            makeConstant<int32_t>(0, numRows),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  // A null comes first in either order.
  const std::vector<RowVectorPtr> batches{
      makeBatch({1, 2}, {5, 4}),
      makeBatch({1, 2}, {3, std::nullopt}),
      makeBatch({1}, {7}),
  };
  struct TestParam {
    std::string sortOrder;
    std::string writeBufferSize;
    std::vector<std::optional<int64_t>> expectedSeqs;

    std::string debugString() const {
      return fmt::format(
          "sortOrder {}, writeBufferSize {}", sortOrder, writeBufferSize);
    }
  };
  // A buffer of a byte writes a file per batch.
  const std::vector<TestParam> testSettings{
      {"ascending", "1 mb", {7, 4}},
      {"ascending", "1 b", {7, 4}},
      {"descending", "1 mb", {3, 4}},
      {"descending", "1 b", {3, 4}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const std::unordered_map<std::string, std::string> options{
        {PaimonTableOptions::kBucket, "1"},
        {PaimonTableOptions::kSequenceField, "seq"},
        {PaimonTableOptions::kSequenceFieldSortOrder, testData.sortOrder},
        {PaimonTableOptions::kWriteBufferSize, testData.writeBufferSize},
        {PaimonTableOptions::kWriteOnly, "true"},
    };
    const auto written = write(
        makeHandle({
            .rowType = tableType,
            .primaryKeys = {"name", "id"},
            .options = options,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        batches);
    assertPrimaryKeyReadBack(
        written, options, {makeBatch({1, 2}, testData.expectedSeqs)});
  }
}

// The rows of a key have the same values of the key and partition columns, so
// these do not order them, even if they are all the columns of the table.
TEST_F(PaimonDataSinkTest, primaryKeySequenceFieldsAreKeys) {
  const auto tableType = ROW({"p", "a", "b"}, BIGINT());
  const std::unordered_map<std::string, std::string> options{
      {PaimonTableOptions::kBucket, "1"},
      {PaimonTableOptions::kSequenceField, "p,a,b"},
      {PaimonTableOptions::kWriteOnly, "true"},
  };
  const auto makeBatch = [&](const std::vector<int64_t>& columnA,
                             const std::vector<int64_t>& columnB) {
    return makeRowVector(
        tableType->names(),
        {makeConstant<int64_t>(1, static_cast<vector_size_t>(columnA.size())),
         makeFlatVector<int64_t>(columnA),
         makeFlatVector<int64_t>(columnB)});
  };
  const auto written = write(
      makeHandle({
          .rowType = tableType,
          .partitionKeys = {"p"},
          .primaryKeys = {"p", "a", "b"},
          .options = options,
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeBatch({2, 1, 2}, {3, 4, 3})});
  ASSERT_EQ(written.messages.size(), 1);
  // The second of the two rows of key (2, 3) wins.
  EXPECT_THAT(
      sequenceNumbers(written.messages[0]),
      testing::ElementsAre(std::pair<int64_t, int64_t>{1, 2}));
  assertPrimaryKeyReadBack(written, options, {makeBatch({1, 2}, {4, 3})});
}

TEST_F(PaimonDataSinkTest, primaryKeyWriteBuffer) {
  // Rows that take 'write-buffer-size' go to a data file before the next
  // batch, so a write buffer of a byte writes a data file per batch, and a
  // key in two batches has a row in each file. The metadata of each file, as
  // the commit message holds it, describes the rows of the file.
  const auto tableType = primaryKeyTableType();
  const std::unordered_map<std::string, std::string> options{
      {"bucket", "1"}, {"write-buffer-size", "1 b"}};
  const auto handle = makeHandle({
      .rowType = tableType,
      .primaryKeys = {"name", "id"},
      .options = options,
      .restore =
          std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{}),
  });
  const auto makeBatch = [&](const std::vector<std::string>& names,
                             const std::vector<int32_t>& values) {
    const auto numRows = static_cast<vector_size_t>(names.size());
    return makeRowVector(
        tableType->names(),
        {
            makeConstant<int64_t>(1, numRows),
            makeFlatVector<std::string>(names),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeFlatVector<int32_t>(values),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  const auto written = write(
      handle,
      {makeBatch({"b", "a"}, {10, 20}), makeBatch({"c", "a"}, {30, 40})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& files = written.messages[0].dataIncrement.newFiles;
  ASSERT_EQ(files.size(), 2);
  std::vector<std::string> names;
  names.reserve(files.size());
  for (const auto& file : files) {
    names.emplace_back(maskUuid(file.fileName));
  }
  EXPECT_THAT(
      names,
      testing::ElementsAre("data-<uuid>-0.parquet", "data-<uuid>-1.parquet"));
  EXPECT_THAT(
      sequenceNumbers(written.messages[0]),
      testing::ElementsAre(
          std::pair<int64_t, int64_t>{0, 1},
          std::pair<int64_t, int64_t>{2, 3}));
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto serializeKey = [](const std::string& name) {
    auto key = PaimonBinaryWriter::row(2);
    key.writeBinary(0, name);
    key.writeLong(1, 1);
    return PaimonBinaryRow::serialize(2, key.complete());
  };
  const std::vector<std::vector<std::string>> expectedNames = {
      {"a", "b"}, {"a", "c"}};
  for (size_t i = 0; i < files.size(); ++i) {
    const auto& file = files[i];
    SCOPED_TRACE(file.fileName);
    const auto& path = written.paths.at(file.fileName);
    const auto fileRows = readDataFile(
        path, dwio::common::FileFormat::PARQUET, fileType, fileFieldIds);
    velox::test::assertEqualVectors(
        makeFlatVector<std::string>(expectedNames[i]),
        fileRows->childAt("name"));

    EXPECT_EQ(file.fileSize, std::filesystem::file_size(path));
    EXPECT_EQ(file.rowCount, fileRows->size());
    EXPECT_EQ(file.minKey, serializeKey(expectedNames[i].front()));
    EXPECT_EQ(file.maxKey, serializeKey(expectedNames[i].back()));
    const auto* fileSequenceNumbers =
        fileRows->childAt("_SEQUENCE_NUMBER")->asFlatVector<int64_t>();
    const auto [min, max] = std::minmax_element(
        fileSequenceNumbers->rawValues(),
        fileSequenceNumbers->rawValues() + fileRows->size());
    EXPECT_EQ(file.minSequenceNumber, *min);
    EXPECT_EQ(file.maxSequenceNumber, *max);
    EXPECT_EQ(file.schemaId, handle->schemaId());
    EXPECT_EQ(file.level, 0);
    EXPECT_EQ(file.deleteRowCount, 0);
    EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kAppend);
  }
  // A read of the files by their metadata merges the 2 rows of key a.
  assertPrimaryKeyReadBack(
      written, options, {makeBatch({"a", "b", "c"}, {40, 10, 30})});
}

TEST_F(PaimonDataSinkTest, creationTimes) {
  // A file takes its creation time when it closes, not when the sink closes,
  // both for a primary-key and for an append-only table.
  struct TestParam {
    std::vector<std::string> primaryKeys;
    // Closes a file after each batch.
    std::unordered_map<std::string, std::string> options;

    std::string debugString() const {
      return fmt::format("primaryKeys [{}]", fmt::join(primaryKeys, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{},
       {{"bucket", "1"}, {"bucket-key", "id"}, {"target-file-size", "1 b"}}},
      {{"id"}, {{"bucket", "1"}, {"write-buffer-size", "1 b"}}},
  };
  const auto rowType = ROW("id", BIGINT());
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = rowType,
        .primaryKeys = testData.primaryKeys,
        .options = testData.options,
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    auto sink = connector_->createDataSink(
        rowType, handle, connectorQueryCtx_.get(), CommitStrategy::kNoCommit);
    const auto startTimeMs = LocalTime::now<std::chrono::milliseconds>();
    sink->appendData(makeRowVector({"id"}, {makeFlatVector<int64_t>({1})}));
    const auto firstFileTimeMs = LocalTime::now<std::chrono::milliseconds>();
    // The second file closes at a later millisecond.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    sink->appendData(makeRowVector({"id"}, {makeFlatVector<int64_t>({2})}));
    EXPECT_TRUE(sink->finish());
    const auto written = decode(handle, sink->close());
    ASSERT_EQ(written.messages.size(), 1);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), 2);
    EXPECT_GE(files[0].creationTimeMs, startTimeMs);
    EXPECT_LE(files[0].creationTimeMs, firstFileTimeMs);
    EXPECT_GT(files[1].creationTimeMs, firstFileTimeMs);
    EXPECT_LE(
        files[1].creationTimeMs, LocalTime::now<std::chrono::milliseconds>());
  }
}

// The writers of the buckets of a write share the 'write-buffer-size' bytes,
// as the writers of Paimon Java's MemoryPoolFactory do. Once the rows of the
// writers take them all, the writer with the most buffered rows, but for the
// writer that buffers, writes them to data files. Here the rows of bucket 1
// make bucket 0 write its first rows, so the keys of bucket 0 have a row in
// each of two files instead of a merged row in one.
TEST_F(PaimonDataSinkTest, primaryKeySharedWriteBuffer) {
  const auto tableType = primaryKeyTableType();
  constexpr vector_size_t kNumRows{1'000};
  // Rows of the even ids, of bucket 0, or the odd ids, of bucket 1, with tags
  // of 300 bytes.
  const auto makeBatch = [&](int64_t firstId, int32_t value) {
    return makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(
                kNumRows, [&](auto row) { return firstId + 2 * row; }),
            makeConstant<std::string>("a", kNumRows),
            makeNullConstant(TypeKind::BIGINT, kNumRows),
            makeConstant<int32_t>(value, kNumRows),
            makeNullConstant(TypeKind::DOUBLE, kNumRows),
            makeFlatVector<std::string>(
                kNumRows,
                [](auto row) { return fmt::format("{:0>300}", row); }),
            makeConstant<std::string>("+I", kNumRows),
        });
  };
  struct TestParam {
    std::string writeBufferSize;
    // Number of data files of each bucket.
    std::vector<size_t> numFiles;

    std::string debugString() const {
      return fmt::format("writeBufferSize {}", writeBufferSize);
    }
  };
  // The rows of a batch take about 2.5 MB of a buffer: they fit in 4 MB, and
  // those of two batches do not. In 8 MB, the rows of all batches fit.
  const std::vector<TestParam> testSettings = {
      {"4 mb", {2, 1}},
      {"8 mb", {1, 1}},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options =
            {{"bucket", "2"},
             {"bucket-key", "id"},
             {"bucket-function.type", "mod"},
             {"write-buffer-size", testData.writeBufferSize},
             {"write-buffer-spillable", "false"}},
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    const auto written =
        write(handle, {makeBatch(0, 1), makeBatch(1, 1), makeBatch(0, 2)});
    ASSERT_EQ(written.messages.size(), 2);
    for (const auto& message : written.messages) {
      SCOPED_TRACE(message.bucket);
      EXPECT_EQ(
          message.dataIncrement.newFiles.size(),
          testData.numFiles.at(message.bucket));
    }
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyInputChangelog) {
  const auto tableType = primaryKeyTableType();
  const auto makeBatch = [&](const std::vector<std::string>& names,
                             int64_t firstId) {
    const auto numRows = static_cast<vector_size_t>(names.size());
    return makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(
                numRows, [&](auto row) { return firstId + row; }),
            makeFlatVector<std::string>(names),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeConstant<int32_t>(0, numRows),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  // Returns the handle of a write to the table with input changelog files and
  // the table options 'options'.
  const auto makeChangelogHandle =
      [&](std::unordered_map<std::string, std::string> options) {
        options["bucket"] = "1";
        options["changelog-producer"] = "input";
        return makeHandle({
            .rowType = tableType,
            .primaryKeys = {"name", "id"},
            .options = std::move(options),
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        });
      };
  // Returns the names of 'files' with their UUIDs masked.
  const auto fileNames =
      [](const std::vector<PaimonCommitMessage::DataFile>& files) {
        std::vector<std::string> names;
        names.reserve(files.size());
        for (const auto& file : files) {
          names.emplace_back(maskUuid(file.fileName));
        }
        return names;
      };
  // Returns the row counts of 'files'.
  const auto rowCounts =
      [](const std::vector<PaimonCommitMessage::DataFile>& files) {
        std::vector<int64_t> counts;
        counts.reserve(files.size());
        for (const auto& file : files) {
          counts.emplace_back(file.rowCount);
        }
        return counts;
      };
  {
    // Each write of the buffered rows writes a changelog file and then a data
    // file, which share the UUID and the counter in the names of the files,
    // as in Paimon Java. A write buffer of a byte writes the rows of each
    // batch. The sink counts the changelog files and their bytes.
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeChangelogHandle({{"write-buffer-size", "1 b"}});
    auto sink = connector_->createDataSink(
        inputType(*handle),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    sink->appendData(makeBatch({"b", "a"}, 1));
    sink->appendData(makeBatch({"c", "a"}, 1));
    EXPECT_TRUE(sink->finish());
    const auto written = decode(handle, sink->close());
    ASSERT_EQ(written.messages.size(), 1);
    const auto& increment = written.messages[0].dataIncrement;
    EXPECT_THAT(
        fileNames(increment.changelogFiles),
        testing::ElementsAre(
            "changelog-<uuid>-0.parquet", "changelog-<uuid>-2.parquet"));
    EXPECT_THAT(
        fileNames(increment.newFiles),
        testing::ElementsAre("data-<uuid>-1.parquet", "data-<uuid>-3.parquet"));
    for (const auto* files : {&increment.changelogFiles, &increment.newFiles}) {
      for (const auto& file : *files) {
        EXPECT_EQ(
            file.fileSize,
            std::filesystem::file_size(written.paths.at(file.fileName)));
      }
    }
    const auto stats = sink->stats();
    EXPECT_EQ(stats.numWrittenFiles, 4);
    uint64_t numBytes{0};
    for (const auto& [_, path] : written.paths) {
      numBytes += std::filesystem::file_size(path);
    }
    EXPECT_EQ(stats.numWrittenBytes, numBytes);
  }
  {
    // Changelog files roll over at 'target-file-size' as data files do: after
    // each batch of rows they take.
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto batchSize =
        PaimonInsertTableHandle::WriteOptions{}.writeBatchSize;
    const auto numRows = batchSize + 476;
    const auto written = write(
        makeChangelogHandle({{"target-file-size", "1 b"}}),
        {makeBatch(std::vector<std::string>(numRows, "a"), 0)});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& increment = written.messages[0].dataIncrement;
    EXPECT_THAT(
        rowCounts(increment.changelogFiles),
        testing::ElementsAre(batchSize, 476));
    EXPECT_THAT(
        rowCounts(increment.newFiles), testing::ElementsAre(batchSize, 476));
  }
  {
    // A changelog file that a write creates while a data file is open takes
    // the number after that of the data file. Each key has a row with a long
    // tag and then a row without, which replaces it, so the changelog files
    // roll over after each batch of rows while the data files of the merged
    // rows stay open.
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto numRows =
        4 * PaimonInsertTableHandle::WriteOptions{}.writeBatchSize;
    auto batch = makeBatch(std::vector<std::string>(numRows, "a"), 0);
    batch->childAt(0) =
        makeFlatVector<int64_t>(numRows, [](auto row) { return row / 2; });
    batch->childAt(5) = makeFlatVector<std::string>(
        numRows,
        [](auto row) { return fmt::format("{:0>300}", row); },
        [](auto row) { return row % 2 == 1; });
    const auto written = write(
        makeChangelogHandle(
            {{"target-file-size", "100 kb"},
             {"file.compression", "uncompressed"}}),
        {batch});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& increment = written.messages[0].dataIncrement;
    EXPECT_GT(increment.changelogFiles.size(), 2);
    std::vector<std::string> names = fileNames(increment.changelogFiles);
    for (const auto& name : fileNames(increment.newFiles)) {
      names.emplace_back(name);
    }
    // The numbers of the files, from 0, after the UUID.
    std::set<int32_t> numbers;
    for (const auto& name : names) {
      const auto start = name.find("<uuid>-") + 7;
      numbers.insert(std::stoi(name.substr(start, name.find('.') - start)));
    }
    EXPECT_EQ(numbers.size(), names.size());
    EXPECT_EQ(*numbers.rbegin(), names.size() - 1);
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyWriteBufferSpill) {
  // With a spill config, a full write buffer spills to disk, as Paimon Java's
  // spillable write buffer does, so the rows of all batches go to one data
  // file at finish. A write buffer that does not spill goes to a data file
  // before the next batch. One whose spill files take
  // 'write-buffer-spill.max-disk-size' goes to data files the next time it is
  // full, and the next buffer spills again.
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::vector<std::vector<std::string>> expectedNames;
    std::vector<std::pair<int64_t, int64_t>> expectedSequenceNumbers;
    bool expectSpill;

    std::string debugString() const {
      return fmt::format("options {}", fmt::join(options, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, {{"a", "b", "c", "d", "e"}}, {{0, 7}}, true},
      {{{"write-buffer-spillable", "false"}},
       {{"a", "b"}, {"a", "c"}, {"a", "d"}, {"a", "e"}},
       {{0, 1}, {2, 3}, {4, 5}, {6, 7}},
       false},
      // The row of 'a' with sequence number 7 replaces the one with 4.
      {{{"write-buffer-spill.max-disk-size", "1 b"}},
       {{"a", "b", "c"}, {"a", "d", "e"}},
       {{0, 3}, {5, 7}},
       true},
  };
  enableSpill();
  const auto tableType = primaryKeyTableType();
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto makeBatch = [&](const std::vector<std::string>& names) {
    const auto numRows = static_cast<vector_size_t>(names.size());
    return makeRowVector(
        tableType->names(),
        {
            makeConstant<int64_t>(1, numRows),
            makeFlatVector<std::string>(names),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeConstant<int32_t>(0, numRows),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options.emplace("bucket", "1");
    options.emplace("write-buffer-size", "1 b");
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options = options,
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    auto sink = connector_->createDataSink(
        handle->rowType(),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    for (const auto& names : std::vector<std::vector<std::string>>{
             {"b", "a"}, {"c", "a"}, {"a", "d"}, {"e", "a"}}) {
      sink->appendData(makeBatch(names));
    }
    ASSERT_TRUE(sink->finish());
    const auto fragments = sink->close();
    // The sink reports the spill statistics once it is closed.
    EXPECT_EQ(sink->stats().spillStats.spilledBytes > 0, testData.expectSpill);
    const auto written = decode(handle, fragments);
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_EQ(
        sequenceNumbers(written.messages[0]), testData.expectedSequenceNumbers);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), testData.expectedNames.size());
    for (size_t i = 0; i < files.size(); ++i) {
      const auto fileRows = readDataFile(
          written.paths.at(files[i].fileName),
          dwio::common::FileFormat::PARQUET,
          fileType,
          fileFieldIds);
      velox::test::assertEqualVectors(
          makeFlatVector<std::string>(testData.expectedNames[i]),
          fileRows->childAt("name"));
    }
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyWriteBufferReclaim) {
  // Memory reclaim spills the write buffer of a primary-key table if the
  // buffer may spill, and the rows of all batches still go to one data file
  // at finish.
  const auto tableType = primaryKeyTableType();
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto makeBatch = [&](const std::vector<std::string>& names) {
    const auto numRows = static_cast<vector_size_t>(names.size());
    return makeRowVector(
        tableType->names(),
        {
            makeConstant<int64_t>(1, numRows),
            makeFlatVector<std::string>(names),
            makeNullConstant(TypeKind::BIGINT, numRows),
            makeConstant<int32_t>(0, numRows),
            makeNullConstant(TypeKind::DOUBLE, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeConstant<std::string>("+I", numRows),
        });
  };
  for (const bool spillable : {true, false}) {
    SCOPED_TRACE(fmt::format("spillable {}", spillable));
    enableSpill();
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options =
            {{"bucket", "1"},
             {"write-buffer-spillable", spillable ? "true" : "false"}},
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    auto sink = connector_->createDataSink(
        handle->rowType(),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    sink->appendData(makeBatch({"b", "a"}));
    sink->appendData(makeBatch({"c", "a"}));
    {
      const memory::ScopedMemoryArbitrationContext arbitrationContext(
          root_.get());
      memory::MemoryReclaimer::Stats reclaimStats;
      EXPECT_EQ(root_->reclaim(1L << 30, 0, reclaimStats) > 0, spillable);
    }
    sink->appendData(makeBatch({"a", "d"}));
    ASSERT_TRUE(sink->finish());
    const auto fragments = sink->close();
    EXPECT_EQ(sink->stats().spillStats.spilledBytes > 0, spillable);
    const auto written = decode(handle, fragments);
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_THAT(
        sequenceNumbers(written.messages[0]),
        testing::ElementsAre(std::pair<int64_t, int64_t>{0, 5}));
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), 1);
    const auto fileRows = readDataFile(
        written.paths.at(files[0].fileName),
        dwio::common::FileFormat::PARQUET,
        fileType,
        fileFieldIds);
    velox::test::assertEqualVectors(
        makeFlatVector<std::string>({"a", "b", "c", "d"}),
        fileRows->childAt("name"));
  }
}

// Memory reclaim closes the current data file of a writer of an append-only
// table, if the query may spill, which frees the buffers of the file. The rows
// after the reclaim go to a new file.
TEST_F(PaimonDataSinkTest, appendOnlyReclaim) {
  // enableSpill() makes the queries that follow it spill.
  for (const bool spill : {false, true}) {
    SCOPED_TRACE(fmt::format("spill {}", spill));
    if (spill) {
      enableSpill();
    }
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({});
    auto sink = connector_->createDataSink(
        handle->rowType(),
        handle,
        connectorQueryCtx_.get(),
        CommitStrategy::kNoCommit);
    const std::vector<RowVectorPtr> batches = {
        makeRows(0, 3, "a", 0),
        makeRows(3, 3, "a", 0),
    };
    sink->appendData(batches[0]);
    {
      const memory::ScopedMemoryArbitrationContext arbitrationContext(
          root_.get());
      memory::MemoryReclaimer::Stats reclaimStats;
      EXPECT_EQ(root_->reclaim(1L << 30, 0, reclaimStats) > 0, spill);
    }
    sink->appendData(batches[1]);
    ASSERT_TRUE(sink->finish());
    const auto written = decode(handle, sink->close());
    ASSERT_EQ(written.messages.size(), 1);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), spill ? 2 : 1);
    const auto expectedSequenceNumbers = spill
        ? std::vector<std::pair<int64_t, int64_t>>{{0, 2}, {3, 5}}
        : std::vector<std::pair<int64_t, int64_t>>{{0, 5}};
    EXPECT_EQ(sequenceNumbers(written.messages[0]), expectedSequenceNumbers);
    assertReadBack(written, batches);
  }
}

TEST_F(PaimonDataSinkTest, appendOnlyReclaimEmptyWriter) {
  enableSpill();
  const auto handle = makeHandle({.options = {{"file.format", "parquet"}}});
  auto sink = connector_->createDataSink(
      handle->rowType(),
      handle,
      connectorQueryCtx_.get(),
      CommitStrategy::kNoCommit);
  sink->appendData(makeRows(0, 0, "a", 0));
  {
    const memory::ScopedMemoryArbitrationContext arbitrationContext(
        root_.get());
    connectorPool_->visitChildren([&](memory::MemoryPool* writerPool) {
      EXPECT_FALSE(writerPool->reclaimableBytes().has_value());
      memory::MemoryReclaimer::Stats reclaimStats;
      EXPECT_EQ(writerPool->reclaim(1L << 30, 0, reclaimStats), 0);
      return true;
    });
  }
  const auto batch = makeRows(0, 3, "a", 0);
  sink->appendData(batch);
  ASSERT_TRUE(sink->finish());
  const auto written = decode(handle, sink->close());
  ASSERT_EQ(written.messages.size(), 1);
  ASSERT_EQ(written.messages[0].dataIncrement.newFiles.size(), 1);
  const std::vector<std::pair<int64_t, int64_t>> expectedSequenceNumbers{
      {0, 2}};
  EXPECT_EQ(sequenceNumbers(written.messages[0]), expectedSequenceNumbers);
  assertReadBack(written, {batch});
}

TEST_F(PaimonDataSinkTest, primaryKeyRollover) {
  // The merged rows of a flush go to the data files in batches of
  // 'write.batch-size' rows, 1,024 by default, and a file rolls over at
  // 'target-file-size' after a batch. Each file then has a range of keys after
  // those of the file before.
  for (const auto* targetFileSize : {"1 b", "128 mb"}) {
    SCOPED_TRACE(targetFileSize);
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto tableType = primaryKeyTableType();
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options = {{"bucket", "1"}, {"target-file-size", targetFileSize}},
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    constexpr vector_size_t kNumRows{2'500};
    const auto batch = makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(
                kNumRows, [](auto row) { return kNumRows - row; }),
            makeConstant<std::string>("a", kNumRows),
            makeNullConstant(TypeKind::BIGINT, kNumRows),
            makeFlatVector<int32_t>(kNumRows, [](auto row) { return row; }),
            makeNullConstant(TypeKind::DOUBLE, kNumRows),
            makeNullConstant(TypeKind::VARCHAR, kNumRows),
            makeConstant<std::string>("+I", kNumRows),
        });
    const auto written = write(handle, {batch});
    ASSERT_EQ(written.messages.size(), 1);
    std::vector<int64_t> rowCounts;
    std::vector<std::string> minKeys;
    for (const auto& file : written.messages[0].dataIncrement.newFiles) {
      rowCounts.push_back(file.rowCount);
      minKeys.emplace_back(file.minKey);
    }
    if (std::string_view(targetFileSize) == "1 b") {
      EXPECT_THAT(rowCounts, testing::ElementsAre(1'024, 1'024, 452));
    } else {
      EXPECT_THAT(rowCounts, testing::ElementsAre(kNumRows));
    }
    // The keys of a file are (a, id) with ids from 1 up.
    auto key = PaimonBinaryWriter::row(2);
    for (size_t i = 0; i < minKeys.size(); ++i) {
      key.reset();
      key.writeBinary(0, "a");
      key.writeLong(1, static_cast<int64_t>(i * 1'024 + 1));
      EXPECT_EQ(minKeys[i], PaimonBinaryRow::serialize(2, key.complete()));
    }
    assertPrimaryKeyReadBack(written, {{"bucket", "1"}}, {batch});
  }
}

// Returns the names of 'files' with their UUIDs replaced by '<uuid>'.
std::vector<std::string> maskedFileNames(
    const std::vector<PaimonCommitMessage::DataFile>& files) {
  std::vector<std::string> names;
  names.reserve(files.size());
  for (const auto& file : files) {
    names.emplace_back(maskUuid(file.fileName));
  }
  return names;
}

// A write buffer of a byte writes a level-0 file per batch, and with a size
// amplification of 0%, each time the bucket has 2 sorted runs, universal
// compaction compacts them all into the highest level, 2, which drops DELETE
// rows. The second compaction rewrites the file of the first, which no commit
// needs, so the writer deletes it. The files store the partition column, which
// the compactions read.
TEST_F(PaimonDataSinkTest, primaryKeyCompaction) {
  const auto tableType = primaryKeyTableType();
  const auto handle = makeHandle({
      .rowType = tableType,
      .partitionKeys = {"name"},
      .primaryKeys = {"name", "id"},
      .options =
          {{"bucket", "1"},
           {"rowkind.field", "kind"},
           {"write-buffer-size", "1 b"},
           {"num-sorted-run.compaction-trigger", "2"},
           {"compaction.max-size-amplification-percent", "0"}},
      .restore =
          std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{}),
  });
  const auto written = write(
      handle,
      {makeKeyRows({1, 2, 3}, {10, 20, 30}, {"+I", "+I", "+I"}),
       makeKeyRows({2, 4}, {21, 40}, {"+I", "+I"}),
       makeKeyRows({1, 5}, {0, 50}, {"-D", "+I"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& message = written.messages[0];
  const auto& newFiles = message.dataIncrement.newFiles;
  // The first compaction writes file 2, after the file of the second batch.
  EXPECT_THAT(
      maskedFileNames(newFiles),
      testing::ElementsAre(
          "data-<uuid>-0.parquet",
          "data-<uuid>-1.parquet",
          "data-<uuid>-3.parquet"));
  for (const auto& file : newFiles) {
    EXPECT_EQ(file.level, 0);
    EXPECT_EQ(file.fileSource, PaimonDataFile::Source::kAppend);
    // The append snapshot needs the file, though a compaction rewrote it.
    EXPECT_TRUE(written.paths.contains(file.fileName));
  }
  EXPECT_THAT(
      message.compactIncrement.filesToRemove,
      testing::UnorderedElementsAreArray(newFiles));
  ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
  const auto& compacted = message.compactIncrement.filesToAdd[0];
  EXPECT_EQ(maskUuid(compacted.fileName), "data-<uuid>-4.parquet");
  EXPECT_EQ(compacted.level, 2);
  EXPECT_EQ(compacted.fileSource, PaimonDataFile::Source::kCompact);
  EXPECT_EQ(compacted.rowCount, 4);
  EXPECT_EQ(compacted.deleteRowCount, 0);
  EXPECT_EQ(compacted.minSequenceNumber, 2);
  EXPECT_EQ(compacted.maxSequenceNumber, 6);
  EXPECT_THAT(
      written.paths.at(compacted.fileName),
      testing::EndsWith(
          fmt::format("/name=a/bucket-0/{}", compacted.fileName)));
  EXPECT_FALSE(written.paths.contains(
      fmt::format("data-{}-2.parquet", uuidOf(compacted.fileName))));
  // The rows keep their sequence numbers, and key 1 is deleted.
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto rows = readDataFile(
      written.paths.at(compacted.fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({2, 3, 4, 5}), rows->childAt("id"));
  velox::test::assertEqualVectors(
      makeFlatVector<int32_t>({21, 30, 40, 50}), rows->childAt("v"));
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({3, 2, 4, 6}), rows->childAt("_SEQUENCE_NUMBER"));
  velox::test::assertEqualVectors(
      makeFlatVector<int8_t>({0, 0, 0, 0}), rows->childAt("_VALUE_KIND"));
}

// A compaction moves new files that overlap no other file to the highest level
// without rewriting them, and a later one merges them with a file that overlaps
// both. The files stay on disk under the names that the append snapshot adds.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionRewritesMovedFiles) {
  const auto tableType = primaryKeyTableType();
  const auto written = write(
      makeHandle({
          .rowType = tableType,
          .primaryKeys = {"name", "id"},
          .options =
              {{"bucket", "1"},
               {"rowkind.field", "kind"},
               {"write-buffer-size", "1 b"},
               // Moves files of any size.
               {"target-file-size", "1 b"},
               {"num-sorted-run.compaction-trigger", "2"},
               {"compaction.max-size-amplification-percent", "0"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeKeyRows({1, 2}, {10, 20}, {"+I", "+I"}),
       makeKeyRows({10, 11}, {100, 110}, {"+I", "+I"}),
       makeKeyRows({2, 10}, {21, 101}, {"+I", "+I"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& message = written.messages[0];
  const auto& newFiles = message.dataIncrement.newFiles;
  // The first compaction writes no file, so the numbers have no gap.
  EXPECT_THAT(
      maskedFileNames(newFiles),
      testing::ElementsAre(
          "data-<uuid>-0.parquet",
          "data-<uuid>-1.parquet",
          "data-<uuid>-2.parquet"));
  for (const auto& file : newFiles) {
    EXPECT_TRUE(written.paths.contains(file.fileName));
  }
  // Removes the moved files at level 0, where the append snapshot adds them.
  EXPECT_THAT(
      message.compactIncrement.filesToRemove,
      testing::UnorderedElementsAreArray(newFiles));
  ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
  const auto& compacted = message.compactIncrement.filesToAdd[0];
  EXPECT_EQ(maskUuid(compacted.fileName), "data-<uuid>-3.parquet");
  EXPECT_EQ(compacted.level, 2);
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto rows = readDataFile(
      written.paths.at(compacted.fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({1, 2, 10, 11}), rows->childAt("id"));
  velox::test::assertEqualVectors(
      makeFlatVector<int32_t>({10, 21, 101, 110}), rows->childAt("v"));
}

// Writes of the buffered rows and compactions write 'write.batch-size' rows to
// a data file at a time, and the file rolls over at 'target-file-size' after
// each batch. The second write of the buffered rows overlaps every file of the
// first, so a compaction rewrites them all.
TEST_F(PaimonDataSinkTest, primaryKeyWriteBatchSize) {
  struct TestParam {
    std::optional<std::string> batchSize;
    // Rows of each file that the two writes of the buffered rows add.
    std::vector<int64_t> newFileRowCounts;
    // Rows of each file that the compaction adds.
    std::vector<int64_t> compactedFileRowCounts;

    std::string debugString() const {
      return fmt::format("batchSize {}", batchSize.value_or("default"));
    }
  };
  const std::vector<TestParam> testSettings = {
      {std::nullopt, {5, 2}, {5}},
      {"2", {2, 2, 1, 2}, {2, 2, 1}},
  };
  const auto rowCounts =
      [](const std::vector<PaimonCommitMessage::DataFile>& files) {
        std::vector<int64_t> counts;
        counts.reserve(files.size());
        for (const auto& file : files) {
          counts.emplace_back(file.rowCount);
        }
        return counts;
      };
  const std::vector<RowVectorPtr> batches = {
      makeKeyRows(
          {1, 2, 3, 4, 5},
          {10, 20, 30, 40, 50},
          {"+I", "+I", "+I", "+I", "+I"}),
      makeKeyRows({1, 5}, {11, 51}, {"+I", "+I"}),
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    std::unordered_map<std::string, std::string> options{
        {PaimonTableOptions::kBucket, "1"},
        {PaimonTableOptions::kRowKindField, "kind"},
        {PaimonTableOptions::kWriteBufferSize, "1 b"},
        {PaimonTableOptions::kTargetFileSize, "1 b"},
        {PaimonTableOptions::kNumSortedRunCompactionTrigger, "2"},
        {PaimonTableOptions::kCompactionMaxSizeAmplificationPercent, "0"},
    };
    if (testData.batchSize.has_value()) {
      options.emplace(PaimonTableOptions::kWriteBatchSize, *testData.batchSize);
    }
    const auto written = write(
        makeHandle({
            .rowType = primaryKeyTableType(),
            .primaryKeys = {"name", "id"},
            .options = std::move(options),
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        batches);
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    EXPECT_EQ(
        rowCounts(message.dataIncrement.newFiles), testData.newFileRowCounts);
    EXPECT_EQ(
        rowCounts(message.compactIncrement.filesToAdd),
        testData.compactedFileRowCounts);
  }
}

// A compaction reads files whose key ranges do not overlap as several sections,
// in the order of their keys rather than of the writes, and merges small files
// into one.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionSections) {
  const auto tableType = primaryKeyTableType();
  const auto written = write(
      makeHandle({
          .rowType = tableType,
          .primaryKeys = {"name", "id"},
          .options =
              {{"bucket", "1"},
               {"rowkind.field", "kind"},
               {"write-buffer-size", "1 b"},
               {"num-sorted-run.compaction-trigger", "2"},
               {"compaction.max-size-amplification-percent", "0"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeKeyRows({300, 301}, {30, 31}, {"+I", "+I"}),
       makeKeyRows({-5, 4}, {-50, 40}, {"+I", "+I"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& message = written.messages[0];
  EXPECT_EQ(message.dataIncrement.newFiles.size(), 2);
  ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto rows = readDataFile(
      written.paths.at(message.compactIncrement.filesToAdd[0].fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({-5, 4, 300, 301}), rows->childAt("id"));
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({2, 3, 0, 1}), rows->childAt("_SEQUENCE_NUMBER"));
}

// Compactions of primary-key tables merge keys and rewrite rows with all the
// digits of their timestamps, whatever precision the session reads them with:
// keys 1 microsecond apart stay apart. The compaction merges the files of the
// 2 batches, whose keys overlap.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionTimestamps) {
  const auto rowType = ROW({"ts", "v"}, TIMESTAMP());
  const auto written = write(
      makeHandle({
          .rowType = rowType,
          .timestampPrecisions = {{"ts", 6}, {"v", 9}},
          .primaryKeys = {"ts"},
          .options =
              {{"bucket", "1"},
               {"write-buffer-size", "1 b"},
               {"num-sorted-run.compaction-trigger", "2"},
               {"compaction.max-size-amplification-percent", "0"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeRowVector(
           rowType->names(),
           {makeFlatVector<Timestamp>(
                {Timestamp(1, 1'000), Timestamp(1, 2'000)}),
            makeFlatVector<Timestamp>(
                {Timestamp(10, 123'456'789), Timestamp(20, 1)})}),
       makeRowVector(
           rowType->names(),
           {makeFlatVector<Timestamp>({Timestamp(1, 1'000)}),
            makeFlatVector<Timestamp>({Timestamp(30, 999'999'999)})})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& compacted = written.messages[0].compactIncrement.filesToAdd;
  ASSERT_EQ(compacted.size(), 1);
  velox::test::assertEqualVectors(
      makeRowVector(
          rowType->names(),
          {makeFlatVector<Timestamp>(
               {Timestamp(1, 1'000), Timestamp(1, 2'000)}),
           makeFlatVector<Timestamp>(
               {Timestamp(30, 999'999'999), Timestamp(20, 1)})}),
      readDataFile(
          written.paths.at(compacted[0].fileName),
          dwio::common::FileFormat::PARQUET,
          rowType,
          makeFieldIds(*rowType)));
}

TEST_F(PaimonDataSinkTest, primaryKeyCompactionWithMaxTrigger) {
  const auto written = write(
      makeHandle({
          .rowType = primaryKeyTableType(),
          .primaryKeys = {"name", "id"},
          .options =
              {{"bucket", "1"},
               {"num-sorted-run.compaction-trigger", "2147483647"},
               {"compaction.force-up-level-0", "true"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeKeyRows({1}, {10}, {"+I"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& compacted = written.messages[0].compactIncrement.filesToAdd;
  ASSERT_EQ(compacted.size(), 1);
  EXPECT_EQ(compacted[0].level, std::numeric_limits<int32_t>::max() - 1);
}

// The writer compacts the files of the bucket before the write with its new
// files: a full compaction merges the file of an earlier write and the new
// file into a file of the highest level.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionRestore) {
  const auto tableType = primaryKeyTableType();
  const std::unordered_map<std::string, std::string> options{
      {"bucket", "1"},
      {"rowkind.field", "kind"},
      {"num-sorted-run.compaction-trigger", "2"},
      {"compaction.max-size-amplification-percent", "0"},
  };
  auto writeOnlyOptions = options;
  writeOnlyOptions.emplace("write-only", "true");
  const auto first = write(
      makeHandle({
          .rowType = tableType,
          .primaryKeys = {"name", "id"},
          .options = writeOnlyOptions,
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{}),
      }),
      {makeKeyRows({1, 2, 3}, {10, 20, 30}, {"+I", "+I", "+I"})});
  ASSERT_EQ(first.messages.size(), 1);
  ASSERT_EQ(first.messages[0].dataIncrement.newFiles.size(), 1);
  const auto restoredFile = first.messages[0].dataIncrement.newFiles[0];

  const auto written = write(
      makeHandle({
          .rowType = tableType,
          .primaryKeys = {"name", "id"},
          .options = options,
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{
                  .totalBuckets = 1,
                  .maxSequenceNumber = restoredFile.maxSequenceNumber,
                  .dataFiles = {restoredFile},
              }),
      }),
      {makeKeyRows({2, 3}, {21, 0}, {"+I", "-D"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& message = written.messages[0];
  ASSERT_EQ(message.dataIncrement.newFiles.size(), 1);
  EXPECT_THAT(
      message.compactIncrement.filesToRemove,
      testing::UnorderedElementsAre(
          restoredFile, message.dataIncrement.newFiles[0]));
  ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
  const auto& compacted = message.compactIncrement.filesToAdd[0];
  EXPECT_EQ(compacted.level, 2);
  EXPECT_EQ(compacted.rowCount, 2);
  EXPECT_EQ(compacted.minSequenceNumber, 0);
  EXPECT_EQ(compacted.maxSequenceNumber, 3);
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto rows = readDataFile(
      written.paths.at(compacted.fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({1, 2}), rows->childAt("id"));
  velox::test::assertEqualVectors(
      makeFlatVector<int32_t>({10, 21}), rows->childAt("v"));
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({0, 3}), rows->childAt("_SEQUENCE_NUMBER"));
}

// A compaction into a level below the highest level that has files keeps
// DELETE rows, which delete the rows of their keys in the higher levels. With
// a size ratio of -100%, universal compaction picks runs only by their number:
// once the bucket has 3, it compacts the 2 level-0 files into level 1, above
// the restored file of level 2, which the write does not read.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionKeepsDeletes) {
  const auto tableType = primaryKeyTableType();
  auto key = PaimonBinaryWriter::row(2);
  key.writeBinary(0, "a");
  key.writeLong(1, 100);
  PaimonCommitMessage::DataFile restoredFile;
  restoredFile.fileName = "data-restored-0.parquet";
  restoredFile.fileSize = 1'000;
  restoredFile.rowCount = 1;
  restoredFile.minKey = PaimonBinaryRow::serialize(2, key.complete());
  restoredFile.maxKey = restoredFile.minKey;
  restoredFile.schemaId = 3;
  restoredFile.level = 2;
  const auto written = write(
      makeHandle({
          .rowType = tableType,
          .primaryKeys = {"name", "id"},
          .options =
              {{"bucket", "1"},
               {"rowkind.field", "kind"},
               {"write-buffer-size", "1 b"},
               {"num-sorted-run.compaction-trigger", "2"},
               {"compaction.size-ratio", "-100"},
               {"compaction.max-size-amplification-percent", "1000000"}},
          .restore = std::make_shared<RecordingWriteRestore>(
              PaimonWriteRestore::Bucket{
                  .totalBuckets = 1,
                  .maxSequenceNumber = 9,
                  .dataFiles = {restoredFile},
              }),
      }),
      {makeKeyRows({1, 2}, {10, 20}, {"+I", "+I"}),
       makeKeyRows({1}, {0}, {"-D"})});
  ASSERT_EQ(written.messages.size(), 1);
  const auto& message = written.messages[0];
  EXPECT_THAT(
      message.compactIncrement.filesToRemove,
      testing::UnorderedElementsAreArray(message.dataIncrement.newFiles));
  ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
  const auto& compacted = message.compactIncrement.filesToAdd[0];
  EXPECT_EQ(compacted.level, 1);
  EXPECT_EQ(compacted.rowCount, 2);
  EXPECT_EQ(compacted.deleteRowCount, 1);
  const auto [fileType, fileFieldIds] =
      primaryKeyFileColumns(*tableType, /*thinMode=*/false);
  const auto rows = readDataFile(
      written.paths.at(compacted.fileName),
      dwio::common::FileFormat::PARQUET,
      fileType,
      fileFieldIds);
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({1, 2}), rows->childAt("id"));
  velox::test::assertEqualVectors(
      makeFlatVector<int64_t>({12, 11}), rows->childAt("_SEQUENCE_NUMBER"));
  velox::test::assertEqualVectors(
      makeFlatVector<int8_t>(
          {static_cast<int8_t>(PaimonRowKind::kDelete),
           static_cast<int8_t>(PaimonRowKind::kInsert)}),
      rows->childAt("_VALUE_KIND"));
}

// With the 'full-compaction.delta-commits' table option, a write fully
// compacts the bucket when it finishes, as the Flink sink of Paimon Java does
// at the end of a batch write: all files of the bucket merge into a file of
// the highest level, which drops the DELETE rows. Universal compaction picks
// no files from the 3 sorted runs, fewer than its trigger of 5.
TEST_F(PaimonDataSinkTest, primaryKeyFullCompaction) {
  struct TestParam {
    std::string deltaCommits;
    bool fullCompaction;

    std::string debugString() const {
      return fmt::format(
          "delta commits {}, full compaction {}", deltaCommits, fullCompaction);
    }
  };
  // Paimon Java's Flink sink takes 0 as 1, and ignores negative values.
  const std::vector<TestParam> testSettings = {
      {"1", true},
      {"0", true},
      {"-1", false},
  };
  const auto tableType = primaryKeyTableType();
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto written = write(
        makeHandle({
            .rowType = tableType,
            .primaryKeys = {"name", "id"},
            .options =
                {{"bucket", "1"},
                 {"rowkind.field", "kind"},
                 {"write-buffer-size", "1 b"},
                 {"full-compaction.delta-commits", testData.deltaCommits}},
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        {makeKeyRows({1, 2}, {10, 20}, {"+I", "+I"}),
         makeKeyRows({2, 3}, {21, 30}, {"+I", "+I"}),
         makeKeyRows({1}, {0}, {"-D"})});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    const auto& newFiles = message.dataIncrement.newFiles;
    ASSERT_EQ(newFiles.size(), 3);
    if (!testData.fullCompaction) {
      EXPECT_EQ(
          message.compactIncrement, PaimonCommitMessage::CompactIncrement{});
      continue;
    }
    EXPECT_THAT(
        message.compactIncrement.filesToRemove,
        testing::UnorderedElementsAreArray(newFiles));
    ASSERT_EQ(message.compactIncrement.filesToAdd.size(), 1);
    const auto& compacted = message.compactIncrement.filesToAdd[0];
    EXPECT_EQ(maskUuid(compacted.fileName), "data-<uuid>-3.parquet");
    // The table has 6 levels, one more than the trigger.
    EXPECT_EQ(compacted.level, 5);
    EXPECT_EQ(compacted.fileSource, PaimonDataFile::Source::kCompact);
    EXPECT_EQ(compacted.deleteRowCount, 0);
    const auto [fileType, fileFieldIds] =
        primaryKeyFileColumns(*tableType, /*thinMode=*/false);
    const auto rows = readDataFile(
        written.paths.at(compacted.fileName),
        dwio::common::FileFormat::PARQUET,
        fileType,
        fileFieldIds);
    velox::test::assertEqualVectors(
        makeFlatVector<int64_t>({2, 3}), rows->childAt("id"));
    velox::test::assertEqualVectors(
        makeFlatVector<int32_t>({21, 30}), rows->childAt("v"));
    velox::test::assertEqualVectors(
        makeFlatVector<int64_t>({2, 3}), rows->childAt("_SEQUENCE_NUMBER"));
  }
}

// Writes add level-0 files only with the 'write-only' table option, or with
// the session property 'write_compaction' false.
TEST_F(PaimonDataSinkTest, primaryKeyCompactionOff) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::string writeCompaction;

    std::string debugString() const {
      return fmt::format(
          "options {}, write_compaction {}",
          fmt::join(options, ", "),
          writeCompaction);
    }
  };
  const std::vector<TestParam> testSettings = {
      {{{"write-only", "true"}}, "true"},
      {{{"write.compaction-skip", "true"}}, "true"},
      {{}, "false"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    sessionProperties_->set(
        PaimonConfig::kWriteCompactionSession, testData.writeCompaction);
    auto options = testData.options;
    options.insert({
        {"bucket", "1"},
        {"write-buffer-size", "1 b"},
        {"num-sorted-run.compaction-trigger", "2"},
        {"compaction.max-size-amplification-percent", "0"},
    });
    const auto written = write(
        makeHandle({
            .rowType = primaryKeyTableType(),
            .primaryKeys = {"name", "id"},
            .options = options,
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        }),
        {makeKeyRows({1}, {10}, {"+I"}),
         makeKeyRows({2}, {20}, {"+I"}),
         makeKeyRows({3}, {30}, {"+I"})});
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_EQ(written.messages[0].dataIncrement.newFiles.size(), 3);
    EXPECT_EQ(
        written.messages[0].compactIncrement,
        PaimonCommitMessage::CompactIncrement{});
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyCompactionErrors) {
  const auto makeSink =
      [&](std::unordered_map<std::string, std::string> options,
          const PaimonWriteRestore::Bucket& bucket) {
        options.emplace("bucket", "1");
        const auto handle = makeHandle({
            .rowType = primaryKeyTableType(),
            .primaryKeys = {"name", "id"},
            .options = std::move(options),
            .restore = std::make_shared<RecordingWriteRestore>(bucket),
        });
        return connector_->createDataSink(
            inputType(*handle),
            handle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit);
      };
  // Paimon Java's compactions drop expired rows.
  VELOX_ASSERT_THROW(
      makeSink(
          {{"record-level.expire-time", "1 d"},
           {"record-level.time-field", "seq"}},
          {}),
      "Paimon write compactions do not support the table option: "
      "record-level.expire-time");
  VELOX_ASSERT_THROW(
      makeSink({{"sequence.snapshot-ordering", "true"}}, {}),
      "Paimon write compactions do not support the table option: "
      "sequence.snapshot-ordering");
  EXPECT_NE(
      makeSink(
          {{"record-level.expire-time", "1 d"},
           {"record-level.time-field", "seq"},
           {"write-only", "true"}},
          {}),
      nullptr);
  // The writer of a bucket checks the settings of its compactions.
  VELOX_ASSERT_THROW(
      makeSink({{"num-sorted-run.compaction-trigger", "0"}}, {})
          ->appendData(makeKeyRows({1}, {10}, {"+I"})),
      "Paimon table option 'num-sorted-run.compaction-trigger' must be "
      "positive");
  VELOX_ASSERT_THROW(
      makeSink({{"num-levels", "1"}}, {})
          ->appendData(makeKeyRows({1}, {10}, {"+I"})),
      "Paimon tables must have at least 2 levels");
  // A write that compacts needs the files of a bucket that has files.
  const PaimonWriteRestore::Bucket bucketWithoutFiles{
      .totalBuckets = 1, .maxSequenceNumber = 5};
  VELOX_ASSERT_THROW(
      makeSink({}, bucketWithoutFiles)
          ->appendData(makeKeyRows({1}, {10}, {"+I"})),
      "Paimon write restore must return the data files of a bucket that has "
      "files when writes compact: max sequence number 5");
  makeSink({{"write-only", "true"}}, bucketWithoutFiles)
      ->appendData(makeKeyRows({1}, {10}, {"+I"}));
}

TEST_F(PaimonDataSinkTest, primaryKeyErrors) {
  const auto tableType = primaryKeyTableType();
  const auto makeBatch =
      [&](const std::vector<std::optional<std::string>>& names,
          const std::vector<std::optional<std::string>>& kinds) {
        const auto numRows = static_cast<vector_size_t>(names.size());
        return makeRowVector(
            tableType->names(),
            {
                makeConstant<int64_t>(1, numRows),
                makeNullableFlatVector<std::string>(names),
                makeNullConstant(TypeKind::BIGINT, numRows),
                makeConstant<int32_t>(0, numRows),
                makeNullConstant(TypeKind::DOUBLE, numRows),
                makeNullConstant(TypeKind::VARCHAR, numRows),
                makeNullableFlatVector<std::string>(kinds),
            });
      };
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    RowVectorPtr batch;
    std::string error;

    std::string debugString() const {
      return error;
    }
  };
  const std::vector<TestParam> testSettings = {
      // Paimon Java checks the rows of a key against its merge engine only when
      // they meet in the write buffer.
      {{{"merge-engine", "first-row"},
        {"rowkind.field", "kind"},
        {"write-only", "true"}},
       makeBatch({"a", "a"}, {"+I", "-D"}),
       "Paimon first-row table cannot merge a DELETE or UPDATE_BEFORE row "
       "unless 'ignore-delete' is true"},
      {{{"merge-engine", "partial-update"}, {"rowkind.field", "kind"}},
       makeBatch({"a", "a"}, {"+I", "-U"}),
       "Paimon partial-update table cannot merge a DELETE or UPDATE_BEFORE "
       "row"},
      {{{"rowkind.field", "kind"}},
       makeBatch({"a", std::nullopt}, {"+I", "+I"}),
       "Paimon primary key column must not be null: name"},
      {{{"rowkind.field", "kind"}},
       makeBatch({"a"}, {"+X"}),
       "Paimon row kind must be +I, -U, +U or -D: +X"},
      {{{"rowkind.field", "kind"}},
       makeBatch({"a"}, {std::nullopt}),
       "Paimon row kind column must not be null: kind"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options["bucket"] = "1";
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options = options,
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    VELOX_ASSERT_THROW(write(handle, {testData.batch}), testData.error);
  }
  // Lone DELETE and UPDATE_BEFORE rows of their keys pass the merge engine by,
  // as in Paimon Java, and count as deleted rows.
  {
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options =
            {{"bucket", "1"},
             {"merge-engine", "first-row"},
             {"rowkind.field", "kind"},
             {"write-only", "true"}},
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    const auto written =
        write(handle, {makeBatch({"a", "b", "c"}, {"+I", "-D", "-U"})});
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_EQ(written.messages[0].dataIncrement.newFiles[0].deleteRowCount, 2);
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyPostpone) {
  const auto tableType = primaryKeyTableType();
  // Returns rows of the keys (a, <id>) for 'ids', with 'seqs' and 'kinds'.
  const auto makeBatch = [&](const std::vector<int64_t>& ids,
                             const std::vector<std::optional<int64_t>>& seqs,
                             const std::vector<std::string>& kinds) {
    const auto numRows = static_cast<vector_size_t>(ids.size());
    return makeRowVector(
        tableType->names(),
        {
            makeFlatVector<int64_t>(ids),
            makeConstant<std::string>("a", numRows),
            makeNullableFlatVector<int64_t>(seqs),
            makeConstant<int32_t>(0, numRows),
            makeConstant<double>(1.0, numRows),
            makeNullConstant(TypeKind::VARCHAR, numRows),
            makeFlatVector<std::string>(kinds),
        });
  };
  // Returns the serialized key (a, 'id').
  const auto key = [](int64_t id) {
    auto writer = PaimonBinaryWriter::row(2);
    writer.writeBinary(0, "a");
    writer.writeLong(1, id);
    return PaimonBinaryRow::serialize(2, writer.complete());
  };
  {
    // The postpone bucket takes the rows as they come, without sequence
    // numbers. It ignores the existing files, writes no changelog files, and
    // rolls a file over at 'target-file-size' after each write.
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto restore =
        std::make_shared<RecordingWriteRestore>(PaimonWriteRestore::Bucket{});
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options =
            {{"bucket", "-2"},
             {"changelog-producer", "input"},
             {"commit.user-prefix", "job"},
             {"target-file-size", "1 b"},
             {"rowkind.field", "kind"}},
        .restore = restore,
    });
    const auto written = write(
        handle,
        {makeBatch({5, 9, 3}, {1, 2, 3}, {"+I", "-D", "+I"}),
         makeBatch({1, 7}, {4, 5}, {"+U", "+I"})});
    EXPECT_THAT(restore->requests(), testing::IsEmpty());
    ASSERT_EQ(written.messages.size(), 1);
    const auto& message = written.messages[0];
    EXPECT_EQ(message.bucket, -2);
    EXPECT_EQ(message.totalBuckets, -2);
    EXPECT_THAT(message.dataIncrement.changelogFiles, testing::IsEmpty());
    const auto& files = message.dataIncrement.newFiles;
    ASSERT_EQ(files.size(), 2);
    EXPECT_EQ(files[0].rowCount, 3);
    EXPECT_EQ(files[0].minKey, key(5));
    EXPECT_EQ(files[0].maxKey, key(3));
    EXPECT_EQ(files[0].deleteRowCount, 1);
    // The files have the statistics that those of fixed buckets have.
    EXPECT_EQ(files[0].keyStats.minValues, key(3));
    EXPECT_EQ(files[0].keyStats.maxValues, key(9));
    EXPECT_THAT(
        files[0].valueStats.nullCounts,
        testing::ElementsAre(0, 0, 0, 0, 0, 3, 0));
    EXPECT_EQ(files[1].rowCount, 2);
    EXPECT_EQ(files[1].minKey, key(1));
    EXPECT_EQ(files[1].maxKey, key(7));
    EXPECT_EQ(files[1].deleteRowCount, 0);
    // The files of a sink share a commit user, the ID of the writer and a
    // UUID, which Paimon Java's PostponeBucketFileStoreWrite picks at random.
    static const re2::RE2 kName(
        "data--u-job_([0-9a-f-]{36})-s-([0-9]+)-w-([0-9a-f-]{36})-([0-9]+)"
        "\\.parquet");
    std::vector<std::string> prefixes;
    for (size_t i = 0; i < files.size(); ++i) {
      SCOPED_TRACE(files[i].fileName);
      EXPECT_EQ(files[i].minSequenceNumber, -1);
      EXPECT_EQ(files[i].maxSequenceNumber, -1);
      EXPECT_EQ(
          std::filesystem::path(written.paths.at(files[i].fileName))
              .parent_path(),
          std::filesystem::path(tablePath()) / "bucket-postpone");
      std::string commitUser;
      std::string writeId;
      std::string uuid;
      std::string counter;
      ASSERT_TRUE(
          re2::RE2::FullMatch(
              files[i].fileName,
              kName,
              &commitUser,
              &writeId,
              &uuid,
              &counter));
      EXPECT_EQ(counter, std::to_string(i));
      EXPECT_LT(std::stoll(writeId), std::numeric_limits<int32_t>::max());
      prefixes.emplace_back(fmt::format("{} {} {}", commitUser, writeId, uuid));
    }
    EXPECT_EQ(prefixes[0], prefixes[1]);
  }

  // The writer of the postpone bucket checks its first DELETE or
  // UPDATE_BEFORE row against the merge engine, as Paimon Java does, though
  // no rows merge.
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    std::vector<std::optional<int64_t>> seqs;
    std::vector<std::string> kinds;
    // Error of the write, or empty if it writes all rows but those that the
    // table ignores.
    std::string error;
    int64_t numRows;

    std::string debugString() const {
      return fmt::format(
          "options {}, kinds {}",
          fmt::join(options, ", "),
          fmt::join(kinds, ", "));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, {1}, {"-D"}, "", 1},
      {{{"ignore-update-before", "true"}},
       {1, 2, 3},
       {"-U", "+I", "-D"},
       "",
       2},
      {{{"merge-engine", "first-row"}},
       {1, 2},
       {"+I", "-D"},
       "Paimon first-row table cannot merge a DELETE or UPDATE_BEFORE row "
       "unless 'ignore-delete' is true",
       0},
      {{{"merge-engine", "first-row"}, {"ignore-delete", "true"}},
       {1, 2},
       {"+I", "-D"},
       "",
       1},
      {{{"merge-engine", "partial-update"}},
       {1},
       {"-U"},
       "Paimon partial-update table cannot merge a DELETE or UPDATE_BEFORE "
       "row",
       0},
      {{{"merge-engine", "aggregation"},
        {"fields.price.aggregate-function", "max"}},
       {1},
       {"-D"},
       "Paimon aggregate function max cannot retract a row unless "
       "'fields.price.ignore-retract' is true",
       0},
      // The table drops the UPDATE_BEFORE row, so the DELETE row is the first
      // that the writer checks.
      {{{"merge-engine", "aggregation"},
        {"fields.price.aggregate-function", "max"},
        {"ignore-update-before", "true"}},
       {1, 2, 3},
       {"-U", "+I", "-D"},
       "Paimon aggregate function max cannot retract a row unless "
       "'fields.price.ignore-retract' is true",
       0},
      // A retract of a null sequence group retracts nothing, and the writer
      // checks no other row.
      {{{"merge-engine", "partial-update"},
        {"fields.seq.sequence-group", "price"},
        {"fields.price.aggregate-function", "max"}},
       {std::nullopt, 2},
       {"-D", "-D"},
       "",
       2},
      {{{"merge-engine", "partial-update"},
        {"fields.seq.sequence-group", "price"},
        {"fields.price.aggregate-function", "max"}},
       {2, std::nullopt},
       {"-D", "-D"},
       "Paimon aggregate function max cannot retract a row unless "
       "'fields.price.ignore-retract' is true",
       0},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    auto options = testData.options;
    options.emplace("bucket", "-2");
    options.emplace("rowkind.field", "kind");
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options = options,
    });
    std::vector<int64_t> ids(testData.kinds.size());
    std::iota(ids.begin(), ids.end(), 0);
    const auto batch = makeBatch(ids, testData.seqs, testData.kinds);
    if (!testData.error.empty()) {
      VELOX_ASSERT_THROW(write(handle, {batch}), testData.error);
      continue;
    }
    const auto written = write(handle, {batch});
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_EQ(
        written.messages[0].dataIncrement.newFiles[0].rowCount,
        testData.numRows);
  }
  {
    // Nor does it check the DELETE and UPDATE_BEFORE rows of later writes.
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = tableType,
        .primaryKeys = {"name", "id"},
        .options =
            {{"bucket", "-2"},
             {"rowkind.field", "kind"},
             {"merge-engine", "partial-update"},
             {"fields.seq.sequence-group", "price"},
             {"fields.price.aggregate-function", "max"}},
    });
    const auto written = write(
        handle,
        {makeBatch({0}, {std::nullopt}, {"-D"}), makeBatch({1}, {2}, {"-D"})});
    ASSERT_EQ(written.messages.size(), 1);
    EXPECT_EQ(written.messages[0].dataIncrement.newFiles[0].rowCount, 2);
  }
}

TEST_F(PaimonDataSinkTest, primaryKeyRowKindColumn) {
  // The row kind column of a write gives the kinds of the rows with Paimon's
  // values from 0 to 3, so a write with it writes what one with the kinds as
  // '+I', '-U', '+U' and '-D' in the 'rowkind.field' column does. The
  // 'rowkind.field' column wins over the row kind column, as Paimon Java's
  // 'rowkind.field' wins over the kinds of its rows.
  const auto tableType = primaryKeyTableType();
  const std::vector<std::string> names{"a", "b", "a", "c", "b", "d", "d"};
  const std::vector<std::string> kinds{
      "+I", "+I", "-U", "+I", "-D", "+U", "+I"};
  const auto numRows = static_cast<vector_size_t>(names.size());
  const auto rows = makeRowVector(
      tableType->names(),
      {
          makeConstant<int64_t>(1, numRows),
          makeFlatVector<std::string>(names),
          makeNullConstant(TypeKind::BIGINT, numRows),
          makeFlatVector<int32_t>(numRows, [](auto row) { return row; }),
          makeNullConstant(TypeKind::DOUBLE, numRows),
          makeNullConstant(TypeKind::VARCHAR, numRows),
          makeFlatVector<std::string>(kinds),
      });
  // Returns 'rows' with the row kind column 'rowKinds'.
  const auto withRowKinds = [&](const VectorPtr& rowKinds) {
    auto inputNames = tableType->names();
    inputNames.emplace_back("_row_kind");
    auto columns = rows->children();
    columns.emplace_back(rowKinds);
    return makeRowVector(inputNames, columns);
  };
  // Returns the handle of a write to the table with the table options
  // 'options' and the row kind column 'rowKindColumn'.
  const auto makePrimaryKeyHandle =
      [&](std::unordered_map<std::string, std::string> options,
          std::optional<std::string> rowKindColumn) {
        options["bucket"] = "1";
        return makeHandle({
            .rowType = tableType,
            .primaryKeys = {"name", "id"},
            .options = std::move(options),
            .rowKindColumn = std::move(rowKindColumn),
            .restore = std::make_shared<RecordingWriteRestore>(
                PaimonWriteRestore::Bucket{}),
        });
      };
  // Returns the commit message of the bucket that 'written' wrote, with the
  // names and creation times of its data files cleared, and the bytes of the
  // data files.
  const auto contents = [&](const Written& written) {
    EXPECT_EQ(written.messages.size(), 1);
    auto message = written.messages.at(0);
    std::vector<std::string> files;
    for (auto& file : message.dataIncrement.newFiles) {
      files.emplace_back(readFileBytes(written.paths.at(file.fileName)));
      file.fileName.clear();
      file.creationTimeMs = 0;
    }
    return std::make_pair(message.serialize(), std::move(files));
  };

  tableDirectory_ = common::testutil::TempDirectoryPath::create();
  const auto fieldWritten = write(
      makePrimaryKeyHandle({{"rowkind.field", "kind"}}, std::nullopt), {rows});
  // The last rows of 'a' and 'b' are an UPDATE_BEFORE and a DELETE row.
  ASSERT_EQ(fieldWritten.messages.size(), 1);
  EXPECT_EQ(
      fieldWritten.messages[0].dataIncrement.newFiles[0].deleteRowCount, 2);
  const auto expected = contents(fieldWritten);
  {
    struct TestParam {
      std::unordered_map<std::string, std::string> options;
      std::vector<int8_t> rowKinds;

      std::string debugString() const {
        return fmt::format(
            "options {}, rowKinds {}",
            fmt::join(options, ", "),
            fmt::join(rowKinds, ", "));
      }
    };
    const std::vector<TestParam> testSettings = {
        {{}, {0, 0, 1, 0, 3, 2, 0}},
        {{{"rowkind.field", "kind"}}, {0, 0, 0, 0, 0, 0, 0}},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      tableDirectory_ = common::testutil::TempDirectoryPath::create();
      EXPECT_EQ(
          contents(write(
              makePrimaryKeyHandle(testData.options, "_row_kind"),
              {withRowKinds(makeFlatVector<int8_t>(testData.rowKinds))})),
          expected);
    }
  }
  {
    struct TestParam {
      RowVectorPtr batch;
      std::string error;

      std::string debugString() const {
        return error;
      }
    };
    const std::vector<TestParam> testSettings = {
        {withRowKinds(
             makeNullableFlatVector<int8_t>({0, 0, std::nullopt, 0, 0, 0, 0})),
         "Paimon row kind column must not be null: _row_kind"},
        {withRowKinds(makeFlatVector<int8_t>({0, 0, 4, 0, 0, 0, 0})),
         "Paimon row kind must be from 0 to 3: _row_kind"},
        {withRowKinds(makeFlatVector<int8_t>({0, 0, -1, 0, 0, 0, 0})),
         "Paimon row kind must be from 0 to 3: _row_kind"},
    };
    for (const auto& testData : testSettings) {
      SCOPED_TRACE(testData.debugString());
      tableDirectory_ = common::testutil::TempDirectoryPath::create();
      VELOX_ASSERT_THROW(
          write(makePrimaryKeyHandle({}, "_row_kind"), {testData.batch}),
          testData.error);
    }
  }
}

// A write to an append-only table writes its INSERT and UPDATE_AFTER rows, as
// Paimon Java's TableWriteImpl does, with the kinds from 'rowkind.field' or
// the row kind column of the write, which no file stores. The write drops the
// retract rows that 'ignore-delete' and 'ignore-update-before' drop, and fails
// on the others.
TEST_F(PaimonDataSinkTest, appendOnlyRowKinds) {
  const auto tableType = primaryKeyTableType();
  const std::vector<std::string> kinds{"+I", "+u", "-U", "-D", "+I"};
  const std::vector<int8_t> kindValues{0, 2, 1, 3, 0};
  const auto numRows = static_cast<vector_size_t>(kinds.size());
  const auto rows = makeRowVector(
      tableType->names(),
      {
          makeFlatVector<int64_t>(numRows, [](auto row) { return row; }),
          makeFlatVector<std::string>({"a", "b", "c", "d", "e"}),
          makeNullConstant(TypeKind::BIGINT, numRows),
          makeFlatVector<int32_t>(numRows, [](auto row) { return 10 * row; }),
          makeNullConstant(TypeKind::DOUBLE, numRows),
          makeNullConstant(TypeKind::VARCHAR, numRows),
          makeFlatVector<std::string>(kinds),
      });
  auto inputNames = tableType->names();
  inputNames.emplace_back("_row_kind");
  auto inputColumns = rows->children();
  inputColumns.emplace_back(makeFlatVector<int8_t>(kindValues));
  const auto withRowKinds = makeRowVector(inputNames, inputColumns);
  struct TestParam {
    std::string name;
    std::unordered_map<std::string, std::string> options;
    std::optional<std::string> rowKindColumn;
    // Rows of 'rows' that the file has, or empty if the write fails.
    std::vector<vector_size_t> writtenRows;
    std::string error;

    std::string debugString() const {
      return name;
    }
  };
  const std::vector<TestParam> testSettings = {
      {"rowkind.field",
       {{"rowkind.field", "kind"}, {"ignore-delete", "true"}},
       std::nullopt,
       {0, 1, 4},
       ""},
      {"row kind column",
       {{"deduplicate.ignore-delete", "true"}},
       "_row_kind",
       {0, 1, 4},
       ""},
      {"UPDATE_BEFORE",
       {{"rowkind.field", "kind"}},
       std::nullopt,
       {},
       "Paimon write to an append-only table must not have UPDATE_BEFORE "
       "rows unless 'ignore-delete' or 'ignore-update-before' is true"},
      {"DELETE",
       {{"ignore-update-before", "true"}},
       "_row_kind",
       {},
       "Paimon write to an append-only table must not have DELETE rows "
       "unless 'ignore-delete' is true"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({
        .rowType = tableType,
        .options = testData.options,
        .rowKindColumn = testData.rowKindColumn,
    });
    const auto batch = testData.rowKindColumn.has_value() ? withRowKinds : rows;
    if (!testData.error.empty()) {
      VELOX_ASSERT_THROW(write(handle, {batch}), testData.error);
      continue;
    }
    const auto written = write(handle, {batch});
    ASSERT_EQ(written.messages.size(), 1);
    const auto& files = written.messages[0].dataIncrement.newFiles;
    ASSERT_EQ(files.size(), 1);
    const auto fileRows = readDataFile(
        written.paths.at(files[0].fileName),
        dwio::common::FileFormat::PARQUET,
        tableType,
        makeFieldIds(*tableType));
    test::assertEqualVectors(
        wrapInDictionary(
            makeIndices(testData.writtenRows),
            static_cast<vector_size_t>(testData.writtenRows.size()),
            rows),
        fileRows);
  }
}

#ifdef VELOX_ENABLE_NIMBLE
// Appends the 'paimon.id' attribute of each node of 'type' in pre-order, or ""
// for a node without one.
void appendNimbleFieldIds(
    const facebook::nimble::Type& type,
    std::vector<std::string>& fieldIds) {
  std::string fieldId;
  for (const auto& [key, value] : type.attributes()) {
    if (key == PaimonSpecialFields::kFieldIdAttribute) {
      fieldId = value;
    }
  }
  fieldIds.emplace_back(std::move(fieldId));
  switch (type.kind()) {
    case facebook::nimble::Kind::Row:
      for (size_t i = 0; i < type.asRow().childrenCount(); ++i) {
        appendNimbleFieldIds(*type.asRow().childAt(i), fieldIds);
      }
      break;
    case facebook::nimble::Kind::Array:
      appendNimbleFieldIds(*type.asArray().elements(), fieldIds);
      break;
    case facebook::nimble::Kind::Map:
      appendNimbleFieldIds(*type.asMap().keys(), fieldIds);
      appendNimbleFieldIds(*type.asMap().values(), fieldIds);
      break;
    default:
      break;
  }
}

TEST_F(PaimonDataSinkTest, nimbleFieldIds) {
  const auto handle = makeHandle({
      .rowType = nestedRowType(),
      .fieldIds = nestedFieldIds(),
      .options = {{"file.format", "nimble"}},
  });
  const auto batches = std::vector<RowVectorPtr>{makeNestedRows()};
  const auto written = write(handle, batches);
  ASSERT_EQ(written.paths.size(), 1);
  const auto readFile =
      std::make_shared<LocalReadFile>(written.paths.begin()->second);
  const auto reader = facebook::nimble::ReaderBase::create(
      std::make_unique<dwio::common::BufferedInput>(
          readFile, FileIoContext{.pool = pool()}),
      dwio::common::ReaderOptions(pool(), /*scanSpec=*/nullptr));
  std::vector<std::string> fieldIds;
  appendNimbleFieldIds(*reader->nimbleSchema(), fieldIds);
  auto expected = nestedPreorderFieldIds();
  expected.insert(expected.begin(), "");
  EXPECT_EQ(fieldIds, expected);
  assertReadBack(written, batches);
}
#endif

#ifdef VELOX_ENABLE_PARQUET
// Appends the name of each node of 'node' in pre-order, which a reader that
// names nodes by their field IDs gives them.
void appendParquetNames(
    const dwio::common::TypeWithId& node,
    std::vector<std::string>& names) {
  names.emplace_back(
      static_cast<const parquet::ParquetTypeWithId&>(node).name_);
  for (uint32_t i = 0; i < node.size(); ++i) {
    appendParquetNames(*node.childAt(i), names);
  }
}

TEST_F(PaimonDataSinkTest, parquetFieldIds) {
  const auto handle = makeHandle({
      .rowType = nestedRowType(),
      .fieldIds = nestedFieldIds(),
  });
  const auto batches = std::vector<RowVectorPtr>{makeNestedRows()};
  const auto written = write(handle, batches);
  ASSERT_EQ(written.paths.size(), 1);
  const auto reader = parquetReader(written.paths.begin()->second);
  std::vector<std::string> names;
  for (uint32_t i = 0; i < reader->typeWithId()->size(); ++i) {
    appendParquetNames(*reader->typeWithId()->childAt(i), names);
  }
  EXPECT_EQ(names, nestedPreorderFieldIds());
  assertReadBack(written, batches);
}

TEST_F(PaimonDataSinkTest, parquetTimestamps) {
  // Paimon Java reads INT64 timestamps in milliseconds for precisions of 3 or
  // less and in microseconds for 4 to 6. Files whose timestamps need more,
  // or units of both, or whose precisions are unknown, store INT96.
  struct TestParam {
    std::vector<int32_t> precisions;
    bool nested{false};
    std::string expected;

    std::string debugString() const {
      return fmt::format(
          "precisions {}, nested {}", folly::join(",", precisions), nested);
    }
  };
  const std::vector<TestParam> testSettings = {
      {{0, 3}, false, "INT64 MILLIS"},
      {{4, 6}, false, "INT64 MICROS"},
      {{7}, false, "INT96"},
      {{9}, false, "INT96"},
      {{3, 6}, false, "INT96"},
      {{3}, true, "INT96"},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    std::vector<VectorPtr> columns;
    std::unordered_map<std::string, int32_t> precisions;
    for (size_t i = 0; i < testData.precisions.size(); ++i) {
      const auto precision = testData.precisions[i];
      names.emplace_back(fmt::format("ts{}", i));
      types.emplace_back(TIMESTAMP());
      precisions.emplace(names.back(), precision);
      // Nanoseconds that the precision of the column keeps.
      uint64_t unit{1};
      for (int32_t digits = precision; digits < 9; ++digits) {
        unit *= 10;
      }
      columns.emplace_back(
          makeFlatVector<Timestamp>(
              {Timestamp(1'700'000'000, 123'456'789 / unit * unit),
               Timestamp(-1, 999'999'999 / unit * unit)}));
    }
    if (testData.nested) {
      names.emplace_back("nested");
      types.emplace_back(ARRAY(TIMESTAMP()));
      columns.emplace_back(
          makeArrayVector<Timestamp>({{Timestamp(1, 2)}, {Timestamp(3, 4)}}));
    }
    const auto rowType = ROW(names, types);
    const auto handle = makeHandle({
        .rowType = rowType,
        .timestampPrecisions = precisions,
    });
    const auto batches =
        std::vector<RowVectorPtr>{makeRowVector(names, columns)};
    const auto written = write(handle, batches);
    ASSERT_EQ(written.paths.size(), 1);
    const auto reader = parquetReader(written.paths.begin()->second);
    for (uint32_t i = 0; i < testData.precisions.size(); ++i) {
      const auto& node = static_cast<const parquet::ParquetTypeWithId&>(
          *reader->typeWithId()->childAt(i));
      std::string kind;
      if (node.parquetType_ == parquet::thrift::Type::INT96) {
        kind = "INT96";
      } else {
        ASSERT_EQ(node.parquetType_, parquet::thrift::Type::INT64);
        const auto unit =
            node.logicalType_->TIMESTAMP().value().unit()->getType();
        kind = unit == parquet::thrift::TimeUnit::Type::MILLIS
            ? "INT64 MILLIS"
            : (unit == parquet::thrift::TimeUnit::Type::MICROS ? "INT64 MICROS"
                                                               : "INT64 NANOS");
      }
      EXPECT_EQ(kind, testData.expected);
    }
    assertReadBack(written, batches);
  }
}

TEST_F(PaimonDataSinkTest, parquetCompression) {
  struct TestParam {
    std::unordered_map<std::string, std::string> options;
    common::CompressionKind expected;

    std::string debugString() const {
      return fmt::format(
          "expected {}", common::compressionKindToString(expected));
    }
  };
  const std::vector<TestParam> testSettings = {
      {{}, common::CompressionKind_ZSTD},
      {{{"file.compression", "snappy"}}, common::CompressionKind_SNAPPY},
      {{{"file.compression", "none"}}, common::CompressionKind_NONE},
      {{{"file.compression", "gzip"}, {"parquet.compression", "uncompressed"}},
       common::CompressionKind_NONE},
  };
  for (const auto& testData : testSettings) {
    SCOPED_TRACE(testData.debugString());
    tableDirectory_ = common::testutil::TempDirectoryPath::create();
    const auto handle = makeHandle({.options = testData.options});
    const auto batches =
        std::vector<RowVectorPtr>{makeRows(0, 10, "2024-01-01", 1)};
    const auto written = write(handle, batches);
    ASSERT_EQ(written.paths.size(), 1);
    const auto reader = parquetReader(written.paths.begin()->second);
    EXPECT_EQ(
        reader->fileMetaData().rowGroup(0).columnChunk(0).compression(),
        testData.expected);
    assertReadBack(written, batches);
  }
}
#endif

TEST_F(PaimonDataSinkTest, invalidSink) {
  const auto handle = makeHandle({});
  VELOX_ASSERT_THROW(
      connector_->createDataSink(
          ROW("id", BIGINT()),
          handle,
          connectorQueryCtx_.get(),
          CommitStrategy::kNoCommit),
      "Paimon write input must have the columns of the table");
  {
    const auto primaryKeyHandle = makeHandle({
        .rowType = primaryKeyTableType(),
        .primaryKeys = {"name", "id"},
        .options = {{"bucket", "1"}},
        .rowKindColumn = "_row_kind",
        .restore = std::make_shared<RecordingWriteRestore>(
            PaimonWriteRestore::Bucket{}),
    });
    VELOX_ASSERT_THROW(
        connector_->createDataSink(
            primaryKeyHandle->rowType(),
            primaryKeyHandle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit),
        "Paimon write input must have the columns of the table and then the "
        "row kind column, if any");
  }
  VELOX_ASSERT_THROW(
      connector_->createDataSink(
          handle->rowType(),
          handle,
          connectorQueryCtx_.get(),
          CommitStrategy::kTaskCommit),
      "Paimon writes do not support the commit strategy: TASK_COMMIT");
#ifdef VELOX_ENABLE_NIMBLE
  {
    const auto nimbleHandle = makeHandle({
        .rowType = ROW({{"id", BIGINT()}, {"prices", ARRAY(DECIMAL(38, 10))}}),
        .options = {{"file.format", "nimble"}},
    });
    VELOX_ASSERT_THROW(
        connector_->createDataSink(
            nimbleHandle->rowType(),
            nimbleHandle,
            connectorQueryCtx_.get(),
            CommitStrategy::kNoCommit),
        "Paimon writes of Nimble files do not support decimals of a precision "
        "over 18: prices");
  }
#endif
}

TEST_F(PaimonDataSinkTest, tableWriter) {
  // A table write plan writes the rows and returns the commit messages as
  // fragments.
  const auto handle = makeHandle({
      .partitionKeys = {"dt"},
      .options = {{"bucket", "2"}, {"bucket-key", "id"}},
      .overwrite = true,
  });
  const std::vector<RowVectorPtr> batches = {
      makeRows(0, 50, "x", 0),
      makeRows(50, 50, "y", 0),
  };
  const auto plan = exec::test::PlanBuilder()
                        .values(batches)
                        .startTableWriter()
                        .connectorId(kPaimonConnectorId)
                        .insertHandle(handle)
                        .endTableWriter()
                        .planNode();
  const auto result = exec::test::AssertQueryBuilder(plan).copyResults(pool());
  const auto* fragments =
      result->childAt(1)->asChecked<SimpleVector<StringView>>();
  std::vector<std::string> messages;
  for (vector_size_t row = 0; row < result->size(); ++row) {
    if (!fragments->isNullAt(row)) {
      messages.emplace_back(fragments->valueAt(row).str());
    }
  }
  const auto written = decode(handle, messages);
  EXPECT_EQ(written.messages.size(), 4);
  assertReadBack(written, batches);
}

} // namespace
} // namespace facebook::velox::connector::paimon

// Initializes folly, which gtest_main does not. The queries of these tests use
// folly singletons, such as the Timekeeper that a failed query waits on.
int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  folly::Init init{&argc, &argv, false};
  return RUN_ALL_TESTS();
}
