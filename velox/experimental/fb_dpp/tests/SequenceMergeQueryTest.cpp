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
#include <gflags/gflags.h>

#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/fb_dpp/MockSequenceIndex.h"
#include "velox/experimental/fb_dpp/SequenceMergeFunction.h"
#include "velox/experimental/fb_dpp/tests/SequenceTestData.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/experimental/wave/exec/tests/utils/FileFormat.h"
#include "velox/experimental/wave/vector/WaveVector.h"

DECLARE_int32(wave_max_reader_batch_rows);

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;
namespace {

using exec::test::AssertQueryBuilder;
using exec::test::PlanBuilder;
using test::SequenceTestData;
using test::WindowTraits;

constexpr const char* kIndexConnectorId = "mock-sequence-index";

class SequenceMergeQueryTest : public exec::test::HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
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

  // Writes 'rows' to a Nimble file with 'logged' as a flat map and returns
  // its split.
  std::shared_ptr<connector::ConnectorSplit> writeFile(
      const RowVectorPtr& rows) {
    file_ = common::testutil::TempFilePath::create();
    SequenceTestData::writeNimbleFile(
        rows, {"logged"}, file_->getPath(), *rootPool_);
    return connector::hive::HiveConnectorSplitBuilder(file_->getPath())
        .connectorId(exec::test::kHiveConnectorId)
        .fileFormat(dwio::common::FileFormat::NIMBLE)
        .build();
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

  std::vector<int64_t> randomValues(int32_t size) {
    std::vector<int64_t> result(size);
    for (auto& value : result) {
      value = static_cast<int64_t>(folly::Random::rand64(1L << 40, rng_));
    }
    return result;
  }

  folly::Random::DefaultGenerator rng_{1};
  std::shared_ptr<common::testutil::TempFilePath> file_;
};

// The table scan of the logged sequences runs on the GPU, the index lookup on
// the host and seq_merge on the GPU again. The logged arrays reach seq_merge
// through the host join as views on the scan's device memory. The merge runs
// once with its result in unified memory, read by the host, and once with
// its result in device memory, read by a second seq_merge on the device.
TEST_F(SequenceMergeQueryTest, scanLookupMerge) {
  constexpr int32_t kNumRows = 2'000;
  constexpr int32_t kCap = 1'500;
  const auto valueType =
      ROW({"int_traits", "long_traits"},
          {MAP(BIGINT(), ARRAY(INTEGER())), MAP(BIGINT(), ARRAY(BIGINT()))});
  const std::vector<std::string> projected{
      "int_traits[\"149\"]", "long_traits[\"7\"]", "long_traits[\"218\"]"};
  const SequenceTestData data(valueType, pool());
  auto store =
      std::make_shared<SequenceBlobStore>(std::vector<std::string>{"w"});

  std::vector<int64_t> viewers;
  std::vector<vector_size_t> mapOffsets;
  std::vector<int32_t> mapKeys;
  std::vector<std::vector<int64_t>> mapValues;
  std::vector<std::vector<int64_t>> expected;
  std::vector<std::vector<int64_t>> expectedTimes;
  for (auto row = 0; row < kNumRows; ++row) {
    const int64_t viewer = 1'000 + row;
    viewers.push_back(viewer);
    int64_t end = 1'000'000;
    const auto numLogged = folly::Random::rand32(400, rng_);
    auto loggedTimes = times(end + 1'000, numLogged);
    auto loggedIds = randomValues(numLogged);
    mapOffsets.push_back(mapKeys.size());
    mapKeys.push_back(7);
    mapValues.push_back(loggedTimes);
    mapKeys.push_back(218);
    mapValues.push_back(loggedIds);
    // Every 7th viewer has no history in the index.
    std::vector<WindowTraits> windows;
    if (row % 7 != 0) {
      const auto numWindows = folly::Random::rand32(4, rng_);
      std::vector<std::string> values;
      for (auto i = 0; i < numWindows; ++i) {
        const auto numEvents = 1 + folly::Random::rand32(1'000, rng_);
        auto windowTimes = times(end, numEvents);
        end = windowTimes.front();
        windows.push_back(
            {{"int_traits[\"149\"]", std::vector<int64_t>(numEvents, 1)},
             {"long_traits[\"7\"]", windowTimes},
             {"long_traits[\"218\"]", randomValues(numEvents)}});
        values.push_back(data.makeWindow(windows.back(), projected));
      }
      store->add(viewer, 0, std::move(values));
    }
    expected.push_back(
        SequenceTestData::expectedRow(
            windows,
            loggedTimes,
            loggedIds,
            "long_traits[\"7\"]",
            "long_traits[\"218\"]",
            kCap,
            std::nullopt));
    expectedTimes.push_back(
        SequenceTestData::expectedRow(
            windows,
            loggedTimes,
            loggedTimes,
            "long_traits[\"7\"]",
            "long_traits[\"7\"]",
            kCap,
            std::nullopt));
  }
  auto logged = makeMapVector(
      mapOffsets,
      makeFlatVector<int32_t>(mapKeys),
      makeArrayVector<int64_t>(mapValues),
      {});
  auto split = writeFile(makeRowVector(
      {"viewer_rid", "logged"}, {makeFlatVector<int64_t>(viewers), logged}));

  const auto fileType = ROW(
      {"viewer_rid", "logged"}, {BIGINT(), MAP(INTEGER(), ARRAY(BIGINT()))});
  const auto scanType = ROW(
      {"viewer_rid", "logged"}, {BIGINT(), ROW({"7", "218"}, ARRAY(BIGINT()))});
  auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
  auto planBuilder = PlanBuilder(planNodeIdGenerator, pool());
  auto indexScan = std::dynamic_pointer_cast<const core::TableScanNode>(
      PlanBuilder::TableScanBuilder(planBuilder)
          .tableHandle(
              std::make_shared<MockSequenceIndexTableHandle>(
                  kIndexConnectorId, store, "key"))
          .outputType(ROW({"key", "w"}, {BIGINT(), ARRAY(VARBINARY())}))
          .assignments(
              {{"key", std::make_shared<MockSequenceIndexColumnHandle>("key")},
               {"w", std::make_shared<MockSequenceIndexColumnHandle>("w")}})
          .endTableScan()
          .planNode());
  // One call merges both traits. The fields of row_constructor() are c1,
  // c2, ...
  const auto config = fmt::format(
      R"({{"sequences": [{{"windows": "c1",)"
      R"( "projected": ["int_traits[\"149\"]", "long_traits[\"7\"]",)"
      R"( "long_traits[\"218\"]"],)"
      R"( "timestamp": "long_traits[\"7\"]", "logged_timestamp": "c1",)"
      R"( "cap": {},)"
      R"( "traits": {{"c1": "long_traits[\"7\"]",)"
      R"( "c2": "long_traits[\"218\"]"}}}}]}})",
      kCap);
  core::PlanNodeId scanId;
  // A literal of more than 12 bytes would be held in the FilterProject's
  // memory pool, which the Wave driver adapter initializes when it makes the
  // drivers, and the Task allows no memory use at that time.
  registerSequenceMergeConfig("reels", config);
  registerSequenceMergeConfig(
      "reels_device", R"({"device_result": true, )" + config.substr(1));
  // A window of length 0 keeps no storage events, so the merge keeps the
  // logged events as they are.
  registerSequenceMergeConfig(
      "keep",
      fmt::format(
          R"({{"sequences": [{{"windows": "c1",)"
          R"( "projected": ["int_traits[\"149\"]", "long_traits[\"7\"]",)"
          R"( "long_traits[\"218\"]"],)"
          R"( "timestamp": "long_traits[\"7\"]", "logged_timestamp": "c1",)"
          R"( "lookback_days": 0, "mutable_window_minutes": 0,)"
          R"( "cap": {}, "traits": {{"c1": "long_traits[\"7\"]"}}}}]}})",
          kCap));
  // The scan and the lookup, then 'projections'.
  auto makePlan =
      [&](const std::vector<std::vector<std::string>>& projections) {
        auto builder =
            PlanBuilder(planNodeIdGenerator, pool())
                .tableScan(scanType, {}, "", fileType)
                .capturePlanNodeId(scanId)
                .project(
                    {"viewer_rid",
                     "logged.\"7\" AS logged_ts",
                     "logged.\"218\" AS logged_ids"})
                .startIndexLookupJoin()
                .leftKeys({"viewer_rid"})
                .rightKeys({"key"})
                .indexSource(indexScan)
                .outputLayout({"viewer_rid", "logged_ts", "logged_ids", "w"})
                .joinType(core::JoinType::kLeft)
                .endIndexLookupJoin();
        for (const auto& projection : projections) {
          builder.project(projection);
        }
        return builder.planNode();
      };
  const auto expectedRows = makeRowVector(
      {makeFlatVector<int64_t>(viewers),
       makeArrayVector<int64_t>(expectedTimes),
       makeArrayVector<int64_t>(expected)});

  {
    auto plan = makePlan(
        {{"viewer_rid",
          "seq_merge(row_constructor(w),"
          " row_constructor(logged_ts, logged_ids), 'reels') AS merged"},
         {"viewer_rid", "merged.c1", "merged.c2"}});
    const auto copiesBefore = WaveVector::numFromVeloxCopies();
    AssertQueryBuilder(plan)
        .split(scanId, wave::test::copySplit(split))
        .assertResults(expectedRows);
    // The logged arrays came from the scan's device memory without a copy.
    EXPECT_EQ(WaveVector::numFromVeloxCopies(), copiesBefore);
  }
  {
    // The second merge reads the device memory result of the first, which
    // the host cannot read, and puts it in unified memory.
    auto plan = makePlan(
        {{"viewer_rid",
          "w",
          "seq_merge(row_constructor(w),"
          " row_constructor(logged_ts, logged_ids), 'reels_device') AS merged"},
         {"viewer_rid", "w", "merged.c1 AS merged_ts"},
         {"viewer_rid",
          "seq_merge(row_constructor(w), row_constructor(merged_ts), 'keep',"
          " viewer_rid) AS kept"},
         {"viewer_rid", "kept.c1"}});
    const auto copiesBefore = WaveVector::numFromVeloxCopies();
    AssertQueryBuilder(plan)
        .split(scanId, wave::test::copySplit(split))
        .assertResults(makeRowVector(
            {makeFlatVector<int64_t>(viewers),
             makeArrayVector<int64_t>(expectedTimes)}));
    EXPECT_EQ(WaveVector::numFromVeloxCopies(), copiesBefore);
  }
}

} // namespace
} // namespace facebook::velox::fb_dpp
