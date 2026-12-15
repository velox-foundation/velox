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

#include <cuda_runtime.h> // @manual
#include <folly/Random.h>
#include <folly/String.h>
#include <gflags/gflags.h>

#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/experimental/fb_dpp/DppCompare.h"
#include "velox/experimental/fb_dpp/DppPlan.h"
#include "velox/experimental/fb_dpp/MockSequenceIndex.h"
#include "velox/experimental/fb_dpp/SequenceMergeFunction.h"
#include "velox/experimental/fb_dpp/tests/SequenceTestData.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/experimental/wave/exec/tests/utils/FileFormat.h"

DECLARE_int32(wave_max_reader_batch_rows);

DEFINE_int32(
    dpp_test_stage,
    3,
    "Last stage of the dataframe in DppDataframeTest: 1 scan and expressions, "
    "2 and the index lookup, 3 and seq_merge");

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;

namespace test {
// Registers the host Nimble reader, see CpuNimbleReader.cpp.
void registerCpuNimbleReader();
} // namespace test

namespace {

using exec::test::AssertQueryBuilder;
using exec::test::PlanBuilder;
using test::SequenceTestData;
using test::WindowTraits;

constexpr const char* kIndexConnectorId = "mock-sequence-index-dpp";

// Keys of user_id_list_features. The lookup keys are single element lists, as
// in the IG training table.
constexpr int32_t kViewerRidKey = 1'735'888'816;
constexpr int32_t kQueryTimeKey = 1'538'730'816;
// Logged sequences: A has a timestamp and two traits, B a timestamp and one.
constexpr int32_t kTimeA = 7'001;
constexpr int32_t kIdsA = 7'002;
constexpr int32_t kSmallA = 7'003;
constexpr int32_t kTimeB = 8'001;
constexpr int32_t kIdsB = 8'002;
// Other id lists read by the dataframe.
constexpr std::array<int32_t, 3> kOtherIdLists = {9'001, 9'002, 9'003};
// An embedding in user_embedding_features.
constexpr int32_t kEmbeddingKey = 5'001;

constexpr int32_t kNumFloatKeys = 40;
// Keys of user_float_features that the dataframe reads.
constexpr int32_t kNumReadFloats = 30;

constexpr const char* kTime = "long_traits[\"7\"]";
constexpr const char* kLongIds = "long_traits[\"218\"]";
constexpr const char* kOwner = "long_traits[\"11\"]";
constexpr const char* kSmall = "int_traits[\"149\"]";

// A mockup of the IG ROO preprocessing dataframe on the training table: a
// scan of many flat map features read as structs, expressions on them,
// lookup keys taken from id lists, an index lookup of the Sequence Storage
// histories of two sequences, and one seq_merge of all their traits.
class DppDataframeTest : public exec::test::HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    test::registerCpuNimbleReader();
    registerWave();
    WaveHiveDataSource::registerConnector();
    NimbleSplitReader::registerFactory();
    registerSequenceMergeFunction("seq_merge");
    connector::ConnectorRegistry::global().insert(
        kIndexConnectorId,
        std::make_shared<MockSequenceIndexConnector>(kIndexConnectorId));
    FLAGS_wave_max_reader_batch_rows = 1'000;
  }

  void TearDown() override {
    connector::ConnectorRegistry::global().erase(kIndexConnectorId);
    HiveConnectorTestBase::TearDown();
  }

  // Returns 'numEvents' ascending timestamps ending before 'end'.
  std::vector<int64_t> times(int64_t end, int32_t numEvents) {
    std::vector<int64_t> result(numEvents);
    int64_t time = end;
    for (auto i = numEvents - 1; i >= 0; --i) {
      time -= 1 + folly::Random::rand32(3, rng_);
      result[i] = time;
    }
    return result;
  }

  std::vector<int64_t> randomValues(int32_t size, int64_t range) {
    std::vector<int64_t> result(size);
    for (auto& value : result) {
      value = static_cast<int64_t>(folly::Random::rand64(range, rng_));
    }
    return result;
  }

  // Makes the windows of one sequence of a viewer: 'traits' get random
  // values, the timestamps end before 'end'.
  std::vector<WindowTraits> makeWindows(
      int64_t end,
      const std::vector<std::string>& traits) {
    std::vector<WindowTraits> windows;
    const auto numWindows = folly::Random::rand32(4, rng_);
    for (auto i = 0; i < numWindows; ++i) {
      const auto numEvents = 1 + folly::Random::rand32(1'000, rng_);
      auto windowTimes = times(end, numEvents);
      end = windowTimes.front();
      WindowTraits window{{kTime, windowTimes}};
      for (const auto& trait : traits) {
        window[trait] =
            randomValues(numEvents, trait == kSmall ? 50 : 1L << 40);
      }
      windows.push_back(std::move(window));
    }
    return windows;
  }

  // Runs 'plan' with Wave, or without Wave adapters as plain Velox on the
  // host.
  RowVectorPtr run(
      const core::PlanNodePtr& plan,
      const core::PlanNodeId& scanId,
      const std::shared_ptr<connector::ConnectorSplit>& split,
      bool withWave) {
    auto adapters = exec::DriverFactory::adapters;
    if (!withWave) {
      exec::DriverFactory::adapters.clear();
    }
    SCOPE_EXIT {
      exec::DriverFactory::adapters = adapters;
    };
    return AssertQueryBuilder(plan)
        .split(scanId, wave::test::copySplit(split))
        .copyResults(pool());
  }

  folly::Random::DefaultGenerator rng_{1};
};

TEST_F(DppDataframeTest, roo) {
  constexpr int32_t kNumRows = 3'000;
  constexpr int32_t kCapA = 1'200;
  constexpr int32_t kCapB = 600;
  // The storage events of A are cut to [query time - 1 day, query time], those
  // of B to [query time - 1 day, query time - 10 minutes].
  const SequenceMergeConfig::HistoryWindow windowA{
      .lookbackDays = 1, .mutableWindowMinutes = 0};
  const SequenceMergeConfig::HistoryWindow windowB{
      .lookbackDays = 1, .mutableWindowMinutes = 10};
  const auto valueType =
      ROW({"int_traits", "long_traits"},
          {MAP(BIGINT(), ARRAY(INTEGER())), MAP(BIGINT(), ARRAY(BIGINT()))});
  const std::vector<std::string> projectedA{kSmall, kTime, kLongIds};
  const std::vector<std::string> projectedB{kSmall, kTime, kOwner};
  const SequenceTestData data(valueType, pool());
  auto store =
      std::make_shared<SequenceBlobStore>(std::vector<std::string>{"wa", "wb"});

  // The training table and the expected merges.
  std::vector<int64_t> viewers;
  std::vector<vector_size_t> idOffsets;
  std::vector<int32_t> idKeys;
  std::vector<std::vector<int64_t>> idValues;
  std::vector<vector_size_t> floatOffsets;
  std::vector<int32_t> floatKeys;
  std::vector<float> floatValues;
  std::vector<std::vector<float>> embeddings;
  // Merged rows of each logged field, in the order of the logged ROW.
  std::vector<std::vector<std::vector<int64_t>>> expectedMerged(5);
  for (auto row = 0; row < kNumRows; ++row) {
    const int64_t viewer = 1'000 + row;
    viewers.push_back(viewer);
    idOffsets.push_back(idKeys.size());
    // Every 11th row has no viewer rid: no lookup.
    const bool hasRid = row % 11 != 0;
    idKeys.push_back(kViewerRidKey);
    idValues.push_back(
        hasRid ? std::vector<int64_t>{viewer} : std::vector<int64_t>{});
    // The query time falls in the newest storage events. Every 13th row has
    // no query time, so the lookup key is -1, which keeps no storage events.
    const int64_t end = 1'000'000;
    const bool hasQueryTime = row % 13 != 0;
    const int64_t queryTime =
        hasQueryTime ? end - folly::Random::rand32(1'500, rng_) : -1;
    idKeys.push_back(kQueryTimeKey);
    idValues.push_back(
        hasQueryTime ? std::vector<int64_t>{queryTime}
                     : std::vector<int64_t>{});
    const auto numA = folly::Random::rand32(300, rng_);
    const auto timesA = times(end + 1'000, numA);
    const auto idsA = randomValues(numA, 1L << 40);
    const auto smallA = randomValues(numA, 50);
    const auto numB = folly::Random::rand32(200, rng_);
    const auto timesB = times(end + 500, numB);
    const auto idsB = randomValues(numB, 1L << 40);
    for (const auto& [key, values] :
         std::vector<std::pair<int32_t, std::vector<int64_t>>>{
             {kTimeA, timesA},
             {kIdsA, idsA},
             {kSmallA, smallA},
             {kTimeB, timesB},
             {kIdsB, idsB}}) {
      idKeys.push_back(key);
      idValues.push_back(values);
    }
    for (auto key : kOtherIdLists) {
      idKeys.push_back(key);
      idValues.push_back(randomValues(folly::Random::rand32(20, rng_), 1'000));
    }
    floatOffsets.push_back(floatKeys.size());
    for (auto key = 0; key < kNumFloatKeys; ++key) {
      // Some features are absent and read as null.
      if (folly::Random::rand32(5, rng_) != 0) {
        floatKeys.push_back(key);
        floatValues.push_back(folly::Random::randDouble01(rng_));
      }
    }
    std::vector<float> embedding(8);
    for (auto& value : embedding) {
      value = static_cast<float>(folly::Random::randDouble01(rng_));
    }
    embeddings.push_back(std::move(embedding));

    std::vector<WindowTraits> windowsA;
    std::vector<WindowTraits> windowsB;
    // Every 7th viewer has no history.
    if (hasRid && row % 7 != 0) {
      windowsA = makeWindows(end, {kLongIds, kSmall});
      windowsB = makeWindows(end, {kOwner, kSmall});
      std::vector<std::string> valuesA;
      for (const auto& window : windowsA) {
        valuesA.push_back(data.makeWindow(window, projectedA));
      }
      std::vector<std::string> valuesB;
      for (const auto& window : windowsB) {
        valuesB.push_back(data.makeWindow(window, projectedB));
      }
      store->add(viewer, 0, std::move(valuesA));
      store->add(viewer, 1, std::move(valuesB));
    }
    const auto cutA = SequenceTestData::historyWindow(queryTime, windowA);
    const auto cutB = SequenceTestData::historyWindow(queryTime, windowB);
    expectedMerged[0].push_back(
        SequenceTestData::expectedRow(
            windowsA, timesA, timesA, kTime, kTime, kCapA, cutA));
    expectedMerged[1].push_back(
        SequenceTestData::expectedRow(
            windowsA, timesA, idsA, kTime, kLongIds, kCapA, cutA));
    expectedMerged[2].push_back(
        SequenceTestData::expectedRow(
            windowsA, timesA, smallA, kTime, kSmall, kCapA, cutA));
    expectedMerged[3].push_back(
        SequenceTestData::expectedRow(
            windowsB, timesB, timesB, kTime, kTime, kCapB, cutB));
    expectedMerged[4].push_back(
        SequenceTestData::expectedRow(
            windowsB, timesB, idsB, kTime, kOwner, kCapB, cutB));
  }
  std::vector<vector_size_t> embeddingOffsets;
  std::vector<int32_t> embeddingKeys;
  for (auto row = 0; row < kNumRows; ++row) {
    embeddingOffsets.push_back(row);
    embeddingKeys.push_back(kEmbeddingKey);
  }
  auto table = makeRowVector(
      {"viewer_id",
       "positions",
       "user_id_list_features",
       "user_float_features",
       "user_embedding_features"},
      {makeFlatVector<int64_t>(viewers),
       makeArrayVector<int64_t>(
           kNumRows,
           [](auto row) { return 1 + row % 15; },
           [](auto row, auto index) { return row * 100 + index; }),
       makeMapVector(
           idOffsets,
           makeFlatVector<int32_t>(idKeys),
           makeArrayVector<int64_t>(idValues),
           {}),
       makeMapVector(
           floatOffsets,
           makeFlatVector<int32_t>(floatKeys),
           makeFlatVector<float>(floatValues),
           {}),
       makeMapVector(
           embeddingOffsets,
           makeFlatVector<int32_t>(embeddingKeys),
           makeArrayVector<float>(embeddings),
           {})});
  auto file = common::testutil::TempFilePath::create();
  SequenceTestData::writeNimbleFile(
      table,
      {"user_id_list_features",
       "user_float_features",
       "user_embedding_features"},
      file->getPath(),
      *rootPool_);
  auto split = connector::hive::HiveConnectorSplitBuilder(file->getPath())
                   .connectorId(exec::test::kHiveConnectorId)
                   .fileFormat(dwio::common::FileFormat::NIMBLE)
                   .build();

  // The flat maps are read as structs of the keys the dataframe uses.
  std::vector<std::string> idNames;
  for (auto key : {kViewerRidKey, kQueryTimeKey, kTimeA, kIdsA, kSmallA}) {
    idNames.push_back(std::to_string(key));
  }
  for (auto key : {kTimeB, kIdsB}) {
    idNames.push_back(std::to_string(key));
  }
  for (auto key : kOtherIdLists) {
    idNames.push_back(std::to_string(key));
  }
  std::vector<std::string> floatNames;
  for (auto key = 0; key < kNumReadFloats; ++key) {
    floatNames.push_back(std::to_string(key));
  }
  const auto scanType =
      ROW({"viewer_id",
           "positions",
           "user_id_list_features",
           "user_float_features",
           "user_embedding_features"},
          {BIGINT(),
           ARRAY(BIGINT()),
           ROW(std::vector<std::string>(idNames),
               std::vector<TypePtr>(idNames.size(), ARRAY(BIGINT()))),
           ROW(std::vector<std::string>(floatNames),
               std::vector<TypePtr>(floatNames.size(), REAL())),
           ROW({std::to_string(kEmbeddingKey)}, {ARRAY(REAL())})});

  // The expressions before the lookup, which Wave runs.
  auto id = [](int32_t key) {
    return fmt::format("user_id_list_features.\"{}\"", key);
  };
  std::vector<std::string> scanProjections{
      "viewer_id",
      fmt::format(
          "if(cardinality({0}) = 1, element_at({0}, 1), -1) AS lookup_viewer_rid",
          id(kViewerRidKey)),
      fmt::format(
          "if(cardinality({0}) = 1, element_at({0}, 1), -1) AS lookup_query_time",
          id(kQueryTimeKey)),
      fmt::format("{} AS la_time", id(kTimeA)),
      fmt::format("{} AS la_ids", id(kIdsA)),
      fmt::format("{} AS la_small", id(kSmallA)),
      fmt::format("{} AS lb_time", id(kTimeB)),
      fmt::format("{} AS lb_ids", id(kIdsB)),
      fmt::format(
          "transform(user_embedding_features.\"{}\", x -> x * 2.0::REAL) AS embedding",
          kEmbeddingKey)};
  std::vector<std::string> passThrough{
      "viewer_id",
      "lookup_query_time",
      "la_time",
      "la_ids",
      "la_small",
      "lb_time",
      "lb_ids",
      "embedding"};
  for (auto key : kOtherIdLists) {
    scanProjections.push_back(fmt::format("{} AS other_{}", id(key), key));
    passThrough.push_back(fmt::format("other_{}", key));
  }
  for (auto key = 0; key < kNumReadFloats; ++key) {
    scanProjections.push_back(
        fmt::format(
            "coalesce(user_float_features.\"{}\", 0.0::REAL) AS f{}",
            key,
            key));
    passThrough.push_back(fmt::format("f{}", key));
  }

  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto planBuilder = PlanBuilder(planNodeIdGenerator, pool());
  auto indexScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      PlanBuilder::TableScanBuilder(planBuilder)
          .tableHandle(
              std::make_shared<MockSequenceIndexTableHandle>(
                  kIndexConnectorId, store, "key"))
          .outputType(
              ROW({"key", "wa", "wb"},
                  {BIGINT(), ARRAY(VARBINARY()), ARRAY(VARBINARY())}))
          .assignments(
              {{"key", std::make_shared<MockSequenceIndexColumnHandle>("key")},
               {"wa", std::make_shared<MockSequenceIndexColumnHandle>("wa")},
               {"wb", std::make_shared<MockSequenceIndexColumnHandle>("wb")}})
          .endTableScan()
          .planNode());
  // One seq_merge of both sequences. The windows are fields c1, c2 of their
  // row_constructor() and the logged traits fields c1 .. c5 of theirs.
  registerSequenceMergeConfig(
      "roo",
      fmt::format(
          R"({{"sequences": [)"
          R"({{"windows": "c1", "projected": ["{0}", "{1}", "{2}"],)"
          R"( "timestamp": "{1}", "logged_timestamp": "c1", "cap": {5},)"
          R"( "lookback_days": 1, "mutable_window_minutes": 0,)"
          R"( "traits": {{"c1": "{1}", "c2": "{2}", "c3": "{0}"}}}},)"
          R"({{"windows": "c2", "projected": ["{0}", "{1}", "{3}"],)"
          R"( "timestamp": "{1}", "logged_timestamp": "c4", "cap": {4},)"
          R"( "lookback_days": 1, "mutable_window_minutes": 10,)"
          R"( "traits": {{"c4": "{1}", "c5": "{3}"}}}}]}})",
          "int_traits[\\\"149\\\"]",
          "long_traits[\\\"7\\\"]",
          "long_traits[\\\"218\\\"]",
          "long_traits[\\\"11\\\"]",
          kCapB,
          kCapA));
  std::vector<std::string> joinOutput = passThrough;
  joinOutput.insert(joinOutput.end(), {"wa", "wb"});
  std::vector<std::string> mergeProjections = passThrough;
  mergeProjections.push_back(
      "seq_merge(row_constructor(wa, wb),"
      " row_constructor(la_time, la_ids, la_small, lb_time, lb_ids), 'roo',"
      " lookup_query_time) AS merged");
  std::vector<std::string> finalProjections = passThrough;
  for (auto i = 1; i <= 5; ++i) {
    finalProjections.push_back(fmt::format("merged.c{} AS m{}", i, i));
  }
  core::PlanNodeId scanId;
  if (FLAGS_dpp_test_stage < 3) {
    auto builder = PlanBuilder(planNodeIdGenerator, pool())
                       .tableScan(scanType, {}, "", asRowType(table->type()))
                       .capturePlanNodeId(scanId)
                       .project(scanProjections);
    if (FLAGS_dpp_test_stage == 2) {
      builder.startIndexLookupJoin()
          .leftKeys({"lookup_viewer_rid"})
          .rightKeys({"key"})
          .indexSource(indexScan)
          .outputLayout(joinOutput)
          .joinType(core::JoinType::kLeft)
          .endIndexLookupJoin();
    }
    auto partial = builder.planNode();
    exec::test::assertEqualResults(
        {run(partial, scanId, split, false)},
        {run(partial, scanId, split, true)});
    return;
  }
  auto plan = PlanBuilder(planNodeIdGenerator, pool())
                  .tableScan(scanType, {}, "", asRowType(table->type()))
                  .capturePlanNodeId(scanId)
                  .project(scanProjections)
                  .startIndexLookupJoin()
                  .leftKeys({"lookup_viewer_rid"})
                  .rightKeys({"key"})
                  .indexSource(indexScan)
                  .outputLayout(joinOutput)
                  .joinType(core::JoinType::kLeft)
                  .endIndexLookupJoin()
                  .project(mergeProjections)
                  .project(finalProjections)
                  .planNode();

  const auto copiesBefore = WaveVector::numFromVeloxCopies();
  auto gpu = run(plan, scanId, split, true);
  const auto gpuCopies = WaveVector::numFromVeloxCopies() - copiesBefore;
  auto cpu = run(plan, scanId, split, false);
  ASSERT_EQ(gpu->size(), kNumRows);
  // The GPU dataframe matches the host one.
  exec::test::assertEqualResults({cpu}, {gpu});

  // The merged traits match the merge rules.
  std::vector<VectorPtr> expected{makeFlatVector<int64_t>(viewers)};
  std::vector<VectorPtr> actual{gpu->childAt(0)};
  for (auto i = 0; i < 5; ++i) {
    expected.push_back(makeArrayVector<int64_t>(expectedMerged[i]));
    actual.push_back(gpu->childAt(gpu->type()->size() - 5 + i));
  }
  exec::test::assertEqualResults(
      {makeRowVector(expected)}, {makeRowVector(actual)});
  // With Wave the logged arrays came from the scan's device memory.
  EXPECT_EQ(gpuCopies, 0);
}

// A plan that makes and reads ROW values, like the DPP dataframes, runs on
// Wave from the scan to its last node once the ROW values are taken apart.
TEST_F(DppDataframeTest, flattenedRows) {
  constexpr int32_t kNumRows = 2'000;
  std::vector<vector_size_t> floatOffsets;
  std::vector<int32_t> floatKeys;
  std::vector<float> floatValues;
  std::vector<vector_size_t> idOffsets;
  std::vector<int32_t> idKeys;
  std::vector<std::vector<int64_t>> idValues;
  for (auto row = 0; row < kNumRows; ++row) {
    floatOffsets.push_back(floatKeys.size());
    for (auto key = 1; key <= 4; ++key) {
      if ((row + key) % 5 != 0) {
        floatKeys.push_back(key);
        floatValues.push_back(row * 0.25f + key);
      }
    }
    idOffsets.push_back(idKeys.size());
    for (auto key = 11; key <= 12; ++key) {
      idKeys.push_back(key);
      idValues.push_back(randomValues(folly::Random::rand32(30, rng_), 1'000));
    }
  }
  auto table = makeRowVector(
      {"viewer_id", "user_float_features", "user_id_list_features"},
      {makeFlatVector<int64_t>(kNumRows, [](auto row) { return row; }),
       makeMapVector(
           floatOffsets,
           makeFlatVector<int32_t>(floatKeys),
           makeFlatVector<float>(floatValues),
           {}),
       makeMapVector(
           idOffsets,
           makeFlatVector<int32_t>(idKeys),
           makeArrayVector<int64_t>(idValues),
           {})});
  auto file = common::testutil::TempFilePath::create();
  SequenceTestData::writeNimbleFile(
      table,
      {"user_float_features", "user_id_list_features"},
      file->getPath(),
      *rootPool_);
  auto split = connector::hive::HiveConnectorSplitBuilder(file->getPath())
                   .connectorId(exec::test::kHiveConnectorId)
                   .fileFormat(dwio::common::FileFormat::NIMBLE)
                   .build();
  const auto floatsType =
      ROW({"1", "2", "3", "4"}, {REAL(), REAL(), REAL(), REAL()});
  const auto idsType = ROW({"11", "12"}, {ARRAY(BIGINT()), ARRAY(BIGINT())});
  const auto scanType =
      ROW({"viewer_id", "user_float_features", "user_id_list_features"},
          {BIGINT(), floatsType, idsType});

  auto floats = std::make_shared<core::FieldAccessTypedExpr>(
      floatsType, "user_float_features");
  auto ids = std::make_shared<core::FieldAccessTypedExpr>(
      idsType, "user_id_list_features");
  auto fieldOf = [](const core::TypedExprPtr& row, const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(
        asRowType(row->type())->findChild(name), row, name);
  };
  // Renames the struct of floats and pairs the id lists, as DPP does with
  // casts of row_constructor().
  const auto namedType = ROW({"a", "b", "c", "d"}, floatsType->children());
  const auto pairType = ROW({"first", "second"}, idsType->children());
  core::PlanNodeId scanId;
  auto plan =
      PlanBuilder(pool())
          .tableScan(scanType, {}, "", asRowType(table->type()))
          .capturePlanNodeId(scanId)
          .addNode([&](auto id, auto source) {
            return std::make_shared<core::ProjectNode>(
                id,
                std::vector<std::string>{"viewer_id", "named", "pair"},
                std::vector<core::TypedExprPtr>{
                    std::make_shared<core::FieldAccessTypedExpr>(
                        BIGINT(), "viewer_id"),
                    std::make_shared<core::CastTypedExpr>(
                        namedType, floats, false),
                    std::make_shared<core::CastTypedExpr>(
                        pairType,
                        std::make_shared<core::CallTypedExpr>(
                            ROW({"c1", "c2"}, idsType->children()),
                            std::vector<core::TypedExprPtr>{
                                fieldOf(ids, "11"), fieldOf(ids, "12")},
                            "row_constructor"),
                        false)},
                source);
          })
          .project(
              {"viewer_id",
               "coalesce(named.b, 0::REAL) + coalesce(named.d, 0::REAL) AS s",
               "concat(pair.first, pair.second) AS ids",
               "named"})
          .planNode();
  auto flat = flattenRows(plan);
  auto runPlan = [&](const core::PlanNodePtr& planNode, bool withWave) {
    std::shared_ptr<exec::Task> task;
    auto adapters = exec::DriverFactory::adapters;
    if (!withWave) {
      exec::DriverFactory::adapters.clear();
    }
    SCOPE_EXIT {
      exec::DriverFactory::adapters = adapters;
    };
    auto result = AssertQueryBuilder(planNode)
                      .split(scanId, wave::test::copySplit(split))
                      .copyResults(pool(), task);
    return std::make_pair(result, task);
  };
  auto expected = runPlan(plan, false).first;
  auto [actual, task] = runPlan(flat, true);
  exec::test::assertEqualResults({expected}, {actual});
  // Wave runs everything but the last Project, which makes the ROW columns.
  std::vector<std::string> hostOperators;
  for (const auto& pipeline : task->taskStats().pipelineStats) {
    for (const auto& op : pipeline.operatorStats) {
      if (op.operatorType != "Wave" && op.planNodeId != "dpp-rows" &&
          op.planNodeId != "N/A") {
        hostOperators.push_back(op.operatorType + ":" + op.planNodeId);
      }
    }
  }
  EXPECT_TRUE(hostOperators.empty()) << folly::join(", ", hostOperators);
}

// The DPP dataframes filter rows and pass id lists through: the arrays of the
// scan, top level and fields of a flat map read as a struct, are those of the
// rows that pass the filter.
TEST_F(DppDataframeTest, arraysAfterFilter) {
  constexpr int32_t kNumRows = 2'000;
  std::vector<vector_size_t> idOffsets;
  std::vector<int32_t> idKeys;
  std::vector<std::vector<int64_t>> idValues;
  for (auto row = 0; row < kNumRows; ++row) {
    idOffsets.push_back(idKeys.size());
    idKeys.push_back(11);
    idValues.push_back(
        randomValues(1 + folly::Random::rand32(30, rng_), 1'000));
  }
  auto table = makeRowVector(
      {"viewer_id", "arr", "user_id_list_features"},
      {makeFlatVector<int64_t>(kNumRows, [](auto row) { return row; }),
       makeArrayVector<int64_t>(
           kNumRows,
           [](auto row) { return 1 + row % 7; },
           [](auto row, auto index) { return row * 10 + index; }),
       makeMapVector(
           idOffsets,
           makeFlatVector<int32_t>(idKeys),
           makeArrayVector<int64_t>(idValues),
           {})});
  auto file = common::testutil::TempFilePath::create();
  SequenceTestData::writeNimbleFile(
      table, {"user_id_list_features"}, file->getPath(), *rootPool_);
  auto split = connector::hive::HiveConnectorSplitBuilder(file->getPath())
                   .connectorId(exec::test::kHiveConnectorId)
                   .fileFormat(dwio::common::FileFormat::NIMBLE)
                   .build();
  const auto scanType =
      ROW({"viewer_id", "arr", "user_id_list_features"},
          {BIGINT(), ARRAY(BIGINT()), ROW({"11"}, {ARRAY(BIGINT())})});
  for (const auto& projection :
       {"user_id_list_features.\"11\" AS a", "arr AS a"}) {
    SCOPED_TRACE(projection);
    core::PlanNodeId scanId;
    auto plan = PlanBuilder(pool())
                    .tableScan(scanType, {}, "", asRowType(table->type()))
                    .capturePlanNodeId(scanId)
                    .filter("viewer_id % 2 = 0")
                    .project({"viewer_id", projection})
                    .planNode();
    auto comparison = compareRows(
        {run(plan, scanId, split, false)},
        {run(plan, scanId, split, true)},
        {.keyColumns = {"viewer_id"}});
    EXPECT_TRUE(comparison.equal(false)) << comparison.toString();
  }
}

} // namespace
} // namespace facebook::velox::fb_dpp
