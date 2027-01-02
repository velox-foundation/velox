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

// Measures the merges of primary-key Paimon tables: merge-on-read scans, and
// the reads of compactions, which return the merged rows in key order. The
// cases differ in the files of the bucket, the keys and the merge engine.
//
// The connector writes the files of each case, so they have the metadata that
// real files have, such as their key ranges. Each case has files at level 5
// that share its keys without overlap, as a compaction leaves them, and files
// at level 0 that update some of the keys. Times and heap bytes are per row of
// the files, so cases with other files compare. The 'raw' case reads the files
// of its first merge case without merging them.

#include <fmt/format.h>
#include <folly/Benchmark.h>
#include <folly/init/Init.h>
#include <folly/memory/MallctlHelper.h>
#include <folly/memory/Malloc.h>
#include <gflags/gflags.h>
#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "velox/common/base/BitUtil.h"
#include "velox/common/file/FileSystems.h"
#include "velox/common/memory/Memory.h"
#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/paimon/PaimonColumnHandle.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConfig.h"
#include "velox/connectors/paimon/PaimonConnector.h"
#include "velox/connectors/paimon/PaimonConnectorSplit.h"
#include "velox/connectors/paimon/PaimonDataFile.h"
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"
#include "velox/connectors/paimon/PaimonMergeEngine.h"
#include "velox/connectors/paimon/PaimonTableHandle.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"
#include "velox/connectors/paimon/PaimonType.h"
#include "velox/connectors/paimon/compact/IntervalPartition.h"
#include "velox/connectors/paimon/compact/MergeTreeReader.h"
#include "velox/core/QueryCtx.h"
#include "velox/dwio/common/FileSink.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/RegisterParquetWriter.h"
#include "velox/expression/Expr.h"
#include "velox/vector/FlatVector.h"
#include "velox/vector/tests/utils/VectorMaker.h"

#ifdef VELOX_ENABLE_NIMBLE
#include "velox/dwio/nimble/selective/SelectiveNimbleReader.h"
#include "velox/dwio/nimble/writer/WriterFactory.h"
#endif

DEFINE_int32(paimon_merge_keys, 500'000, "Number of keys of the table");
DEFINE_int32(
    paimon_merge_batch_rows,
    1'024,
    "Number of rows that each read of a batch asks for");
DEFINE_string(
    paimon_merge_format,
    "parquet",
    "File format of the data files: parquet, or nimble where Velox has its "
    "writer");

namespace facebook::velox::connector::paimon {
namespace {

constexpr const char* kConnectorId{"paimon-merge-benchmark"};

// Seed of the random data of each case. Each case draws from a generator of
// its own, so that its files and checksum do not depend on the cases that ran
// before it.
constexpr uint64_t kSeed{42};

// Level of the files that a compaction left.
constexpr int32_t kCompactedLevel{5};

// Heap bytes the calling thread has allocated, from jemalloc. 0 without
// jemalloc.
uint64_t threadAllocatedBytes() {
  if (!folly::usingJEMalloc()) {
    return 0;
  }
  uint64_t bytes{0};
  folly::mallctlRead("thread.allocated", &bytes);
  return bytes;
}

// How a case reads its files.
enum class ReadMode {
  // A scan that does not merge.
  kRaw,
  // A merge-on-read scan.
  kScan,
  // The read of a compaction.
  kCompaction,
};

struct MergeCase {
  std::string name;
  ReadMode mode{ReadMode::kScan};
  // Columns of the primary key: 'k' BIGINT, 's' VARCHAR, or both.
  RowTypePtr keyType{ROW("k", BIGINT())};
  // Number of files at level 5, which split the keys in ranges.
  int32_t numCompactedFiles{1};
  // Fraction of the keys that each file at level 0 updates.
  std::vector<double> updateFractions{};
  // Whether each file at level 0 updates consecutive keys rather than random
  // ones.
  bool clusteredUpdates{false};
  int32_t numValueColumns{4};
  // Fraction of the values of the files at level 0 that are null.
  double updateNullFraction{0};
  std::unordered_map<std::string, std::string> options{};
};

std::vector<MergeCase> mergeCases() {
  const std::vector<double> smallUpdates(4, 0.01);
  const std::vector<double> largeUpdates(4, 0.1);
  const auto stringKey = ROW("s", VARCHAR());
  const auto compositeKey = ROW({{"k", BIGINT()}, {"s", VARCHAR()}});
  const auto mergeEngine = [](PaimonMergeEngine engine) {
    return std::unordered_map<std::string, std::string>{
        {PaimonTableOptions::kMergeEngine, paimonMergeEngineString(engine)}};
  };
  const auto firstRow = mergeEngine(PaimonMergeEngine::kFirstRow);
  const auto partialUpdate = mergeEngine(PaimonMergeEngine::kPartialUpdate);
  auto aggregation = mergeEngine(PaimonMergeEngine::kAggregation);
  aggregation.insert({
      {PaimonTableOptions::fieldAggregateFunction("v0"),
       PaimonAggregateFunction::kSum},
      {PaimonTableOptions::fieldAggregateFunction("v1"),
       PaimonAggregateFunction::kMax},
      {PaimonTableOptions::fieldAggregateFunction("v2"),
       PaimonAggregateFunction::kLastNonNullValue},
      {PaimonTableOptions::fieldAggregateFunction("v3"),
       PaimonAggregateFunction::kSum},
  });
  return {
      {.name = "raw", .mode = ReadMode::kRaw, .updateFractions = smallUpdates},
      {.name = "small_updates", .updateFractions = smallUpdates},
      {.name = "large_updates", .updateFractions = largeUpdates},
      {.name = "clustered_updates",
       .updateFractions = largeUpdates,
       .clusteredUpdates = true},
      {.name = "all_keys_twice", .updateFractions = {1}},
      {.name = "16_level0_files",
       .updateFractions = std::vector<double>(16, 0.01)},
      {.name = "100_level0_files",
       .updateFractions = std::vector<double>(100, 0.01)},
      {.name = "50_compacted_files",
       .numCompactedFiles = 50,
       .updateFractions = {0.01, 0.01, 0.01}},
      {.name = "string_key_small_updates",
       .keyType = stringKey,
       .updateFractions = smallUpdates},
      {.name = "string_key_large_updates",
       .keyType = stringKey,
       .updateFractions = largeUpdates},
      {.name = "composite_key_small_updates",
       .keyType = compositeKey,
       .updateFractions = smallUpdates},
      {.name = "composite_key_large_updates",
       .keyType = compositeKey,
       .updateFractions = largeUpdates},
      {.name = "sequence_field_large_updates",
       .updateFractions = largeUpdates,
       .options = {{PaimonTableOptions::kSequenceField, "v0"}}},
      {.name = "40_columns_small_updates",
       .updateFractions = smallUpdates,
       .numValueColumns = 40},
      {.name = "first_row_large_updates",
       .updateFractions = largeUpdates,
       .options = firstRow},
      {.name = "partial_update_small_updates",
       .updateFractions = smallUpdates,
       .updateNullFraction = 0.5,
       .options = partialUpdate},
      {.name = "partial_update_large_updates",
       .updateFractions = largeUpdates,
       .updateNullFraction = 0.5,
       .options = partialUpdate},
      {.name = "aggregation_small_updates",
       .updateFractions = smallUpdates,
       .options = aggregation},
      {.name = "aggregation_large_updates",
       .updateFractions = largeUpdates,
       .options = aggregation},
      {.name = "compaction_small_updates",
       .mode = ReadMode::kCompaction,
       .updateFractions = smallUpdates},
      {.name = "compaction_large_updates",
       .mode = ReadMode::kCompaction,
       .updateFractions = largeUpdates},
      {.name = "compaction_50_compacted_files",
       .mode = ReadMode::kCompaction,
       .numCompactedFiles = 50,
       .updateFractions = {0.01, 0.01, 0.01}},
  };
}

// Returns the columns of the table of 'mergeCase': those of its primary key,
// then the value columns v0, v1 and so on.
RowTypePtr makeTableType(const MergeCase& mergeCase) {
  static const std::vector<TypePtr> kValueTypes{
      BIGINT(), DOUBLE(), VARCHAR(), INTEGER()};
  auto names = mergeCase.keyType->names();
  auto types = mergeCase.keyType->children();
  for (int32_t i = 0; i < mergeCase.numValueColumns; ++i) {
    names.emplace_back(fmt::format("v{}", i));
    types.emplace_back(kValueTypes[i % kValueTypes.size()]);
  }
  return ROW(std::move(names), std::move(types));
}

std::vector<PaimonFieldId> makeFieldIds(const RowType& rowType) {
  std::vector<PaimonFieldId> fieldIds;
  fieldIds.reserve(rowType.size());
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    fieldIds.push_back({.id = static_cast<int32_t>(i), .children = {}});
  }
  return fieldIds;
}

std::shared_ptr<ConnectorQueryCtx> makeConnectorQueryCtx(
    core::QueryCtx* queryCtx,
    const config::ConfigBase* sessionProperties,
    memory::MemoryPool* pool) {
  return ConnectorQueryCtx::Builder()
      .operatorPool(pool)
      .connectorPool(pool->parent())
      .sessionProperties(sessionProperties)
      .expressionEvaluator(
          std::make_unique<exec::SimpleExpressionEvaluator>(queryCtx, pool))
      .queryId("paimon_merge_benchmark")
      .taskId("paimon_merge_benchmark")
      .planNodeId("merge")
      .build();
}

// Makes the rows of the data files of a case.
class RowMaker {
 public:
  RowMaker(const MergeCase& mergeCase, memory::MemoryPool* pool)
      : mergeCase_(mergeCase),
        tableType_(makeTableType(mergeCase)),
        random_(kSeed),
        maker_(pool) {
    for (int32_t i = 0; i < 1'000; ++i) {
      auto& text = strings_.emplace_back(8 + random_() % 33, ' ');
      for (auto& character : text) {
        character = static_cast<char>('a' + random_() % 26);
      }
    }
  }

  // Returns the rows of each data file, in the order in which they are written:
  // the files at level 5 and then those at level 0. Keys are sorted and unique
  // within a file.
  std::vector<RowVectorPtr> makeFiles() {
    const auto numKeys = static_cast<int64_t>(FLAGS_paimon_merge_keys);
    std::vector<RowVectorPtr> files;
    for (int32_t i = 0; i < mergeCase_.numCompactedFiles; ++i) {
      std::vector<int64_t> keys;
      for (auto key = numKeys * i / mergeCase_.numCompactedFiles;
           key < numKeys * (i + 1) / mergeCase_.numCompactedFiles;
           ++key) {
        keys.emplace_back(key);
      }
      files.emplace_back(makeRows(keys, /*nullFraction=*/0));
    }
    for (const auto fraction : mergeCase_.updateFractions) {
      std::vector<int64_t> keys;
      if (mergeCase_.clusteredUpdates) {
        const auto numUpdates = static_cast<int64_t>(numKeys * fraction);
        const auto start =
            static_cast<int64_t>(random_() % (numKeys - numUpdates + 1));
        for (auto key = start; key < start + numUpdates; ++key) {
          keys.emplace_back(key);
        }
      } else {
        std::bernoulli_distribution update(fraction);
        for (int64_t key = 0; key < numKeys; ++key) {
          if (update(random_)) {
            keys.emplace_back(key);
          }
        }
      }
      files.emplace_back(makeRows(keys, mergeCase_.updateNullFraction));
    }
    return files;
  }

 private:
  // Returns the rows of 'keys' with random values, of which a random
  // 'nullFraction' is null. The key columns have values in the order of 'keys'.
  RowVectorPtr makeRows(const std::vector<int64_t>& keys, double nullFraction) {
    const auto numRows = static_cast<vector_size_t>(keys.size());
    VELOX_USER_CHECK_GT(
        numRows,
        0,
        "--paimon_merge_keys is too small for the files of a case: {}",
        FLAGS_paimon_merge_keys);
    const bool compositeKey = mergeCase_.keyType->size() > 1;
    std::vector<VectorPtr> columns;
    for (column_index_t i = 0; i < tableType_->size(); ++i) {
      const auto& type = tableType_->childAt(i);
      if (i < mergeCase_.keyType->size()) {
        // Ten keys share the first column of a composite key.
        columns.emplace_back(
            type->isBigint() ? VectorPtr(maker_.flatVector<int64_t>(
                                   numRows,
                                   [&](auto row) {
                                     return compositeKey ? keys[row] / 10
                                                         : keys[row];
                                   }))
                             : VectorPtr(makeKeyStrings(keys)));
        continue;
      }
      switch (type->kind()) {
        case TypeKind::BIGINT:
          columns.emplace_back(maker_.flatVector<int64_t>(
              numRows, [&](auto /*row*/) { return random_() % 1'000'000; }));
          break;
        case TypeKind::DOUBLE:
          columns.emplace_back(
              maker_.flatVector<double>(numRows, [&](auto /*row*/) {
                return static_cast<double>(random_() % 1'000'000) / 7;
              }));
          break;
        case TypeKind::INTEGER:
          columns.emplace_back(maker_.flatVector<int32_t>(
              numRows, [&](auto /*row*/) { return random_() % 1'000; }));
          break;
        default:
          columns.emplace_back(
              maker_.flatVector<StringView>(numRows, [&](auto /*row*/) {
                return StringView(strings_[random_() % strings_.size()]);
              }));
      }
    }
    if (nullFraction > 0) {
      std::bernoulli_distribution isNull(nullFraction);
      for (auto i = mergeCase_.keyType->size(); i < columns.size(); ++i) {
        for (vector_size_t row = 0; row < numRows; ++row) {
          if (isNull(random_)) {
            columns[i]->setNull(row, true);
          }
        }
      }
    }
    return maker_.rowVector(tableType_->names(), columns);
  }

  // Returns strings that sort as 'keys' do and share a prefix, as names with
  // IDs in them do.
  VectorPtr makeKeyStrings(const std::vector<int64_t>& keys) {
    std::vector<std::string> values;
    values.reserve(keys.size());
    for (const auto key : keys) {
      values.emplace_back(fmt::format("user-{:012}", key));
    }
    return maker_.flatVector<std::string>(values);
  }

  const MergeCase& mergeCase_;
  const RowTypePtr tableType_;
  std::mt19937_64 random_;
  // Values of the VARCHAR value columns.
  std::vector<std::string> strings_;
  test::VectorMaker maker_;
};

// The data files of a case and what its reads take.
struct MergeInput {
  std::shared_ptr<PaimonTableHandle> tableHandle;
  // Split of all data files, which the scans read.
  std::shared_ptr<PaimonConnectorSplit> split;
  // Sections of the data files, which the compactions read.
  std::vector<std::vector<PaimonDataFile>> sections;
  // Compares the min and max keys of the data files.
  std::shared_ptr<const PaimonKeyComparator> keyComparator;
  uint64_t numFileRows{0};
};

// Writes the files of 'mergeCase' to 'directory' through 'connector', with
// memory of 'pool', and returns what its reads take.
MergeInput makeInput(
    const MergeCase& mergeCase,
    Connector& connector,
    const std::string& directory,
    memory::MemoryPool* pool) {
  const auto tableType = makeTableType(mergeCase);
  const auto fieldIds = makeFieldIds(*tableType);
  std::vector<std::string> types;
  for (const auto& type : tableType->children()) {
    types.emplace_back(PaimonType::fromVelox(type).toString());
  }
  const auto tablePath = fmt::format("{}/{}", directory, mergeCase.name);
  auto writeOptions = mergeCase.options;
  writeOptions.insert({
      {PaimonTableOptions::kBucket, "1"},
      {PaimonTableOptions::kFileFormat, FLAGS_paimon_merge_format},
      {PaimonTableOptions::kWriteOnly, "true"},
      // Writes a data file for each batch.
      {PaimonTableOptions::kWriteBufferSize, "1 b"},
  });
  const auto insertHandle = std::make_shared<PaimonInsertTableHandle>(
      tablePath,
      /*schemaId=*/0,
      tableType,
      fieldIds,
      types,
      /*partitionKeys=*/std::vector<std::string>{},
      mergeCase.keyType->names(),
      std::move(writeOptions),
      /*overwrite=*/true,
      /*restore=*/nullptr,
      /*schemas=*/std::unordered_map<int64_t, PaimonTableHandle::Schema>{});

  const auto queryCtx = core::QueryCtx::create();
  const config::ConfigBase sessionProperties(
      std::unordered_map<std::string, std::string>{});
  const auto connectorQueryCtx =
      makeConnectorQueryCtx(queryCtx.get(), &sessionProperties, pool);
  const auto sink = connector.createDataSink(
      tableType,
      insertHandle,
      connectorQueryCtx.get(),
      CommitStrategy::kNoCommit);
  for (const auto& rows : RowMaker(mergeCase, pool).makeFiles()) {
    sink->appendData(rows);
  }
  while (!sink->finish()) {
  }
  const auto fragments = sink->close();
  VELOX_CHECK_EQ(fragments.size(), 1);
  // A commit message follows its 4-byte version.
  const auto message = PaimonCommitMessage::deserialize(
      std::string_view(fragments[0]).substr(sizeof(int32_t)));

  MergeInput input;
  input.keyComparator = std::make_shared<const PaimonKeyComparator>(
      insertHandle->keyComparator());
  std::vector<compact::DataFilePtr> compactionFiles;
  std::vector<PaimonDataFile> dataFiles;
  const auto makeDataFile = [&](const PaimonCommitMessage::DataFile& file) {
    return toPaimonDataFile(
        file,
        bucketFilePath(fmt::format("{}/bucket-0", tablePath), file.fileName));
  };
  const auto& newFiles = message.dataIncrement.newFiles;
  const auto numCompactedFiles =
      static_cast<size_t>(mergeCase.numCompactedFiles);
  VELOX_CHECK_EQ(
      newFiles.size(), numCompactedFiles + mergeCase.updateFractions.size());
  for (size_t i = 0; i < newFiles.size(); ++i) {
    auto file = newFiles[i];
    if (i < numCompactedFiles) {
      // A compaction that writes several files puts rows of any sequence number
      // in each of them.
      file.level = kCompactedLevel;
      file.minSequenceNumber = newFiles.front().minSequenceNumber;
      file.maxSequenceNumber =
          newFiles[numCompactedFiles - 1].maxSequenceNumber;
    }
    dataFiles.emplace_back(makeDataFile(file));
    input.numFileRows += dataFiles.back().rowCount;
    compactionFiles.emplace_back(
        std::make_shared<const PaimonCommitMessage::DataFile>(std::move(file)));
  }
  for (const auto& section : compact::partitionIntervals(
           std::move(compactionFiles), *input.keyComparator)) {
    auto& files = input.sections.emplace_back();
    for (const auto& run : section) {
      for (const auto& file : run.files()) {
        files.emplace_back(makeDataFile(*file));
      }
    }
  }
  input.split = std::make_shared<PaimonConnectorSplit>(
      kConnectorId,
      /*snapshotId=*/1,
      PaimonTableType::kPrimaryKey,
      std::move(dataFiles),
      std::unordered_map<std::string, std::optional<std::string>>{},
      /*tableBucketNumber=*/std::nullopt,
      /*rawConvertible=*/mergeCase.mode == ReadMode::kRaw);
  input.tableHandle = std::make_shared<PaimonTableHandle>(
      kConnectorId,
      "paimon_table",
      /*schemaId=*/0,
      tableType,
      fieldIds,
      PaimonTableType::kPrimaryKey,
      /*partitionKeys=*/std::vector<std::string>{},
      mergeCase.options,
      common::SubfieldFilters{},
      /*remainingFilter=*/nullptr,
      /*filterColumnHandles=*/std::vector<connector::FileColumnHandlePtr>{},
      /*sampleRate=*/1.0,
      /*dbName=*/"",
      mergeCase.keyType->names());
  return input;
}

// Reads 'input' through a data source of 'connector', with memory of 'pool',
// and passes each batch to 'consume'.
void scan(
    Connector& connector,
    const MergeInput& input,
    memory::MemoryPool* pool,
    const std::function<void(const RowVectorPtr&)>& consume) {
  const auto queryCtx = core::QueryCtx::create();
  const config::ConfigBase sessionProperties(
      std::unordered_map<std::string, std::string>{});
  const auto connectorQueryCtx =
      makeConnectorQueryCtx(queryCtx.get(), &sessionProperties, pool);
  const auto& tableType = input.tableHandle->rowType();
  connector::ColumnHandleMap columns;
  for (column_index_t i = 0; i < tableType->size(); ++i) {
    const auto& name = tableType->nameOf(i);
    columns[name] = std::make_shared<PaimonColumnHandle>(
        name,
        i,
        connector::FileColumnHandle::ColumnType::kRegular,
        tableType->childAt(i));
  }
  const auto source = connector.createDataSource(
      tableType, input.tableHandle, columns, connectorQueryCtx.get());
  source->addSplit(input.split);
  auto future = ContinueFuture::makeEmpty();
  for (;;) {
    const auto rows = source->next(FLAGS_paimon_merge_batch_rows, future);
    VELOX_CHECK(rows.has_value());
    if (*rows == nullptr) {
      return;
    }
    consume(*rows);
  }
}

// Reads 'input' as a compaction does, with memory of 'pool', and passes each
// batch to 'consume'.
void readCompaction(
    const MergeInput& input,
    memory::MemoryPool* pool,
    const std::function<void(const RowVectorPtr&)>& consume) {
  const auto queryCtx = core::QueryCtx::create();
  const config::ConfigBase sessionProperties(
      std::unordered_map<std::string, std::string>{});
  const auto connectorQueryCtx =
      makeConnectorQueryCtx(queryCtx.get(), &sessionProperties, pool);
  FileHandleFactory fileHandleFactory(
      std::make_unique<SimpleLRUCache<FileHandleKey, FileHandle>>(0),
      std::make_unique<FileHandleGenerator>());
  compact::MergeTreeReader reader(
      *input.tableHandle,
      *input.keyComparator,
      input.sections,
      /*dropDelete=*/true,
      connectorQueryCtx.get(),
      std::make_shared<PaimonConfig>(std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{})),
      &fileHandleFactory,
      /*executor=*/nullptr);
  while (const auto rows = reader.next(FLAGS_paimon_merge_batch_rows)) {
    consume(rows);
  }
}

void read(
    const MergeCase& mergeCase,
    Connector& connector,
    const MergeInput& input,
    memory::MemoryPool* pool,
    const std::function<void(const RowVectorPtr&)>& consume) {
  if (mergeCase.mode == ReadMode::kCompaction) {
    readCompaction(input, pool, consume);
  } else {
    scan(connector, input, pool, consume);
  }
}

// Number of rows that the reads of a case return and a checksum of their values
// in order, which a change must keep.
struct ReadResult {
  uint64_t numRows{0};
  uint64_t checksum{0};
};

// Registers the benchmark of each case. The benchmarks keep 'connector' and
// 'rootPool', which must outlive folly::runBenchmarks().
void registerBenchmarks(
    Connector* connector,
    const std::string& directory,
    memory::MemoryPool* rootPool) {
  for (const auto& mergeCase : mergeCases()) {
    auto input = std::make_shared<MergeInput>();
    auto result = std::make_shared<ReadResult>();
    folly::addBenchmark(
        __FILE__,
        mergeCase.name,
        [mergeCase, input, result, connector, directory, rootPool](
            folly::UserCounters& counters, unsigned iterations) {
          // Writes the files and reads them for their rows and checksum on the
          // first run only, since a suspender adds noise to every run.
          if (input->split == nullptr) {
            folly::BenchmarkSuspender suspender;
            auto writePool = rootPool->addAggregateChild(
                fmt::format("{}_write", mergeCase.name));
            auto writeLeafPool = writePool->addLeafChild("rows");
            *input = makeInput(
                mergeCase, *connector, directory, writeLeafPool.get());
            auto pool = rootPool->addLeafChild(
                fmt::format("{}_checksum", mergeCase.name));
            read(
                mergeCase,
                *connector,
                *input,
                pool.get(),
                [&](const RowVectorPtr& rows) {
                  for (const auto& child : rows->children()) {
                    child->loadedVector();
                  }
                  result->numRows += rows->size();
                  for (vector_size_t row = 0; row < rows->size(); ++row) {
                    result->checksum =
                        bits::hashMix(result->checksum, rows->hashValueAt(row));
                  }
                });
          }
          int64_t peakBytes{0};
          const auto heapBytes = threadAllocatedBytes();
          for (unsigned i = 0; i < iterations; ++i) {
            auto pool =
                rootPool->addLeafChild(fmt::format("{}_{}", mergeCase.name, i));
            // Loads the columns, as a consumer of the rows does.
            read(
                mergeCase,
                *connector,
                *input,
                pool.get(),
                [](const RowVectorPtr& rows) {
                  for (const auto& child : rows->children()) {
                    folly::doNotOptimizeAway(child->loadedVector());
                  }
                });
            peakBytes = std::max(peakBytes, pool->peakBytes());
          }
          const auto allocatedBytes = threadAllocatedBytes() - heapBytes;
          const auto numFileRows = input->numFileRows * iterations;
          VELOX_CHECK_GT(numFileRows, 0);
          VELOX_CHECK_LE(numFileRows, std::numeric_limits<unsigned>::max());
          counters["out_rows"] = folly::UserMetric(
              static_cast<int64_t>(result->numRows),
              folly::UserMetric::Type::METRIC);
          counters["checksum"] = folly::UserMetric(
              static_cast<int64_t>(result->checksum % 1'000'000'007));
          counters["peak_B"] =
              folly::UserMetric(peakBytes, folly::UserMetric::Type::METRIC);
          counters["heap_B/row"] = folly::UserMetric(
              static_cast<double>(allocatedBytes) /
                  static_cast<double>(numFileRows),
              folly::UserMetric::Type::METRIC);
          return static_cast<unsigned>(numFileRows);
        });
  }
}

} // namespace
} // namespace facebook::velox::connector::paimon

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  VELOX_USER_CHECK_GT(
      FLAGS_paimon_merge_keys, 0, "--paimon_merge_keys must be positive");
  VELOX_USER_CHECK_GT(
      FLAGS_paimon_merge_batch_rows,
      0,
      "--paimon_merge_batch_rows must be positive");
  using namespace facebook::velox;
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  filesystems::registerLocalFileSystem();
  dwio::common::LocalFileSink::registerFactory();
  parquet::registerParquetReaderFactory();
  parquet::registerParquetWriterFactory();
#ifdef VELOX_ENABLE_NIMBLE
  facebook::nimble::registerSelectiveNimbleReaderFactory();
  facebook::velox::nimble::registerNimbleWriterFactory();
#endif
  const auto rootPool =
      memory::memoryManager()->addRootPool("paimon_merge_benchmark");
  const auto directory = common::testutil::TempDirectoryPath::create();
  const auto connector =
      connector::paimon::PaimonConnectorFactory().newConnector(
          connector::paimon::kConnectorId,
          std::make_shared<config::ConfigBase>(
              std::unordered_map<std::string, std::string>{}));
  connector::paimon::registerBenchmarks(
      connector.get(), directory->getPath(), rootPool.get());
  folly::runBenchmarks();
  return 0;
}
