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
#include <folly/ScopeGuard.h>
#include <gflags/gflags.h>
#include <gmock/gmock.h>
#include <filesystem>
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/wave/dwio/parquet/ParquetSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"

DECLARE_bool(wave_delayed_load);
DECLARE_int32(wave_min_load_cost);
DECLARE_int32(wave_max_reader_batch_rows);
DECLARE_int32(wave_varlen_units_per_row);

using namespace facebook::velox;
using namespace facebook::velox::exec::test;
using testing::ElementsAre;
using testing::UnorderedElementsAre;

namespace {

using Loads = std::vector<std::vector<std::string>>;

// Adds the nodes after the source to a plan.
using PlanTail = std::function<PlanBuilder&(PlanBuilder&)>;

class DelayedLoadTest : public HiveConnectorTestBase {
 protected:
  static constexpr int32_t kVectorSize = 3'000;
  static constexpr int32_t kNumVectors = 6;

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    dwio::common::LocalFileSink::registerFactory();
    wave::registerWave();
    wave::WaveHiveDataSource::registerConnector();
    wave::ParquetSplitReader::registerFactory();
    // Several batches per row group.
    FLAGS_wave_max_reader_batch_rows = 1'700;
    vectors_.reserve(kNumVectors);
    for (auto i = 0; i < kNumVectors; ++i) {
      vectors_.push_back(makeData(i * kVectorSize));
    }
    // Two row groups per file.
    files_.reserve(kNumVectors / 2);
    for (auto i = 0; i < kNumVectors; i += 2) {
      files_.push_back(writeParquet({vectors_[i], vectors_[i + 1]}));
    }
  }

  void TearDown() override {
    wave::setLoadObserver(nullptr);
    vectors_.clear();
    HiveConnectorTestBase::TearDown();
  }

  RowVectorPtr makeData(int64_t first) {
    auto nullEvery = [](int32_t n) {
      return [n](auto row) { return row % n == n - 1; };
    };
    auto numbers = [&](int64_t factor, int32_t nullPeriod) {
      return makeFlatVector<int64_t>(
          kVectorSize,
          [=](auto row) { return (first + row) * factor % 1'009; },
          nullEvery(nullPeriod));
    };
    auto strings = [&](int32_t size, const std::string& prefix) {
      return makeFlatVector<std::string>(
          size,
          [&, prefix](auto row) {
            return fmt::format("{} {}", prefix, first + row);
          },
          nullEvery(11));
    };
    std::vector<vector_size_t> offsets(kVectorSize);
    for (auto row = 0; row < kVectorSize; ++row) {
      offsets[row] = row * 2;
    }
    return makeRowVector(
        {"id", "k", "s", "str", "a", "m", "aa", "st"},
        {makeFlatVector<int64_t>(
             kVectorSize, [&](auto row) { return first + row; }),
         numbers(7, 13),
         numbers(31, 17),
         strings(kVectorSize, "a string that is not inline"),
         makeArrayVector<int64_t>(
             kVectorSize,
             [&](auto row) { return (first + row) % 6; },
             [&](auto index) { return first + index; },
             nullEvery(9),
             nullEvery(23)),
         makeMapVector<int64_t, int64_t>(
             kVectorSize,
             [&](auto row) { return (first + row) % 4; },
             [](auto index) { return index; },
             [&](auto index) { return first + index * 2; },
             nullEvery(19)),
         makeArrayVector(
             offsets,
             makeArrayVector<int64_t>(
                 kVectorSize * 2,
                 [](auto row) { return row % 3; },
                 [&](auto index) { return first + index; })),
         makeRowVector(
             {"x", "y"},
             {numbers(3, 5), strings(kVectorSize, "a struct field")},
             nullEvery(21))});
  }

  std::shared_ptr<common::testutil::TempFilePath> writeParquet(
      const std::vector<RowVectorPtr>& vectors) {
    auto file = common::testutil::TempFilePath::create();
    // The sink creates the file.
    std::filesystem::remove(file->getPath());
    auto sink = dwio::common::FileSink::create(
        fmt::format("file:{}", file->getPath()), {.pool = rootPool_.get()});
    dwio::common::WriterOptions options;
    options.memoryPool = rootPool_.get();
    options.compressionKind = common::CompressionKind_ZSTD;
    parquet::Writer writer(
        std::move(sink), options, asRowType(vectors[0]->type()));
    for (const auto& vector : vectors) {
      writer.write(vector);
      writer.flush();
    }
    writer.close();
    return file;
  }

  RowTypePtr rowType() const {
    return asRowType(vectors_[0]->type());
  }

  std::vector<std::shared_ptr<connector::ConnectorSplit>> splits() const {
    std::vector<std::shared_ptr<connector::ConnectorSplit>> result;
    for (const auto& file : files_) {
      result.push_back(
          connector::hive::HiveConnectorSplitBuilder(file->getPath())
              .connectorId(kHiveConnectorId)
              .fileFormat(dwio::common::FileFormat::PARQUET)
              .build());
    }
    return result;
  }

  // Runs the filters and 'tail' over the rows in memory with Velox on CPU.
  RowVectorPtr runOnCpu(
      const std::vector<std::string>& filters,
      const PlanTail& tail) {
    auto saved = std::move(exec::DriverFactory::adapters);
    exec::DriverFactory::adapters.clear();
    auto guard = folly::makeGuard(
        [&]() { exec::DriverFactory::adapters = std::move(saved); });
    PlanBuilder builder(planNodeIds_, pool_.get());
    builder.values(vectors_);
    for (const auto& filter : filters) {
      builder.filter(filter);
    }
    return AssertQueryBuilder(tail(builder).planNode()).copyResults(pool());
  }

  // Scans 'outputType' with the filters and adds 'tail'. Checks the result
  // with and without delayed loads. Returns the columns that the scan and each
  // load read.
  Loads run(
      const RowTypePtr& outputType,
      const std::vector<std::string>& pushdownFilters,
      const std::string& remainingFilter,
      const PlanTail& tail,
      int32_t numDrivers = 1) {
    auto filters = pushdownFilters;
    if (!remainingFilter.empty()) {
      filters.push_back(remainingFilter);
    }
    auto expected = runOnCpu(filters, tail);

    core::PlanNodeId scanId;
    PlanBuilder builder(planNodeIds_, pool_.get());
    builder.tableScan(outputType, pushdownFilters, remainingFilter, rowType())
        .capturePlanNodeId(scanId);
    auto plan = tail(builder).planNode();
    gflags::FlagSaver saver;
    Loads loads;
    wave::setLoadObserver([&](const Loads& observed) { loads = observed; });
    for (const bool isDelayed : {false, true}) {
      SCOPED_TRACE(fmt::format("delayed: {}", isDelayed));
      FLAGS_wave_delayed_load = isDelayed;
      loads.clear();
      AssertQueryBuilder(plan)
          .splits(scanId, splits())
          .maxDrivers(numDrivers)
          .assertResults(expected);
      EXPECT_FALSE(loads.empty()) << "The scan did not run on Wave";
      if (!isDelayed) {
        EXPECT_EQ(loads.size(), 1);
      }
    }
    return loads;
  }

  // Shared by the plans of a test, so that a tail can add a join build.
  std::shared_ptr<core::PlanNodeIdGenerator> planNodeIds_{
      std::make_shared<core::PlanNodeIdGenerator>()};
  std::vector<RowVectorPtr> vectors_;
  std::vector<std::shared_ptr<common::testutil::TempFilePath>> files_;
};

TEST_F(DelayedLoadTest, remainingFilter) {
  auto identity = [](PlanBuilder& builder) -> PlanBuilder& { return builder; };
  EXPECT_THAT(
      run(rowType(), {}, "id % 3 = 1", identity),
      ElementsAre(
          UnorderedElementsAre("id"),
          UnorderedElementsAre("k", "s", "str", "a", "m", "aa", "st")));

  // The filter uses columns that the scan does not return.
  auto projected = [](PlanBuilder& builder) -> PlanBuilder& {
    return builder.project({"str", "a"});
  };
  EXPECT_THAT(
      run(ROW({{"str", VARCHAR()}, {"a", ARRAY(BIGINT())}}),
          {},
          "(id + k) % 3 = 1",
          projected),
      ElementsAre(
          UnorderedElementsAre("id", "k"), UnorderedElementsAre("str", "a")));
}

TEST_F(DelayedLoadTest, filterColumnNamedLikeOutput) {
  // The output "k" is the table column "s". The last filter is on the table
  // column "k", which the scan does not return.
  for (const std::string filter :
       {"", "id % 3 = 1", "s % 3 = 1", "k % 3 = 1"}) {
    SCOPED_TRACE(filter);
    auto tableHandle = makeTableHandle(
        {},
        filter.empty() ? nullptr : parseExpr(filter, rowType()),
        "hive_table",
        rowType());
    core::PlanNodeId scanId;
    auto plan = PlanBuilder(planNodeIds_, pool_.get())
                    .startTableScan()
                    .outputType(ROW({"id", "k"}, BIGINT()))
                    .tableHandle(tableHandle)
                    .assignments(
                        {{"id", regularColumn("id", BIGINT())},
                         {"k", regularColumn("s", BIGINT())}})
                    .endTableScan()
                    .capturePlanNodeId(scanId)
                    .planNode();
    std::vector<std::string> filters;
    if (!filter.empty()) {
      filters.push_back(filter);
    }
    auto expected = runOnCpu(filters, [](PlanBuilder& builder) -> PlanBuilder& {
      return builder.project({"id", "s AS k"});
    });
    Loads loads;
    wave::setLoadObserver([&](const Loads& observed) { loads = observed; });
    AssertQueryBuilder(plan).splits(scanId, splits()).assertResults(expected);
    EXPECT_FALSE(loads.empty()) << "The scan did not run on Wave";
  }
}

TEST_F(DelayedLoadTest, pushdownAndRemainingFilter) {
  auto tail = [](PlanBuilder& builder) -> PlanBuilder& {
    return builder.filter("cardinality(a) > 2")
        .project({"id", "k", "s", "str", "a", "m", "aa", "st"});
  };
  // The scan reads the columns with pushdown filters. The array is loaded for
  // the second filter, the rest for the rows that pass both.
  EXPECT_THAT(
      run(rowType(), {"k < 900"}, "id % 3 = 1", tail),
      ElementsAre(
          UnorderedElementsAre("id", "k"),
          UnorderedElementsAre("a"),
          UnorderedElementsAre("s", "str", "m", "aa", "st")));
}

TEST_F(DelayedLoadTest, cheapColumnsAreBundled) {
  // 's' has its first use after the last filter, where nothing else is
  // loaded, and goes with the load before.
  EXPECT_THAT(
      run(rowType(),
          {},
          "",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("id % 3 = 1")
                .filter("cardinality(a) > 2")
                .filter("k % 2 = 0")
                .project({"id", "s + 1"});
          }),
      ElementsAre(
          testing::Contains("id"), UnorderedElementsAre("a", "k", "s")));

  // Without an expensive column the scan reads all.
  auto cheap = [](PlanBuilder& builder) -> PlanBuilder& {
    return builder.filter("id % 3 = 1").project({"id", "k + 1", "s"});
  };
  EXPECT_THAT(
      run(rowType(), {}, "", cheap),
      ElementsAre(testing::IsSupersetOf({"id", "k", "s"})));

  gflags::FlagSaver saver;
  FLAGS_wave_min_load_cost = 1;
  EXPECT_THAT(
      run(rowType(), {}, "", cheap),
      ElementsAre(testing::Contains("id"), UnorderedElementsAre("k", "s")));
}

TEST_F(DelayedLoadTest, loadBeforeFirstUse) {
  // The renames are not a use. The projected expression is.
  EXPECT_THAT(
      run(rowType(),
          {},
          "",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder
                .project(
                    {"id",
                     "k",
                     "str as renamed",
                     "m as features",
                     "cardinality(a) as numbers"})
                .filter("id % 5 <> 2")
                .project({"id", "k", "renamed", "features", "numbers"})
                .filter("k % 3 = 0")
                .project({"renamed", "features", "numbers + k"});
          }),
      ElementsAre(
          testing::IsSupersetOf({"id", "k", "a"}),
          UnorderedElementsAre("str", "m")));
}

TEST_F(DelayedLoadTest, allAndNoRowsPass) {
  auto tail = [](PlanBuilder& builder) -> PlanBuilder& {
    return builder.project({"id", "a", "m", "aa", "str", "st"});
  };
  for (const auto* filter : {"id % 3 < 5", "id % 3 > 5", "id / 1700 % 2 = 1"}) {
    SCOPED_TRACE(filter);
    EXPECT_EQ(run(rowType(), {}, filter, tail).size(), 2);
  }
}

TEST_F(DelayedLoadTest, valuesAcrossLoads) {
  // The values are computed between two filters and used after a later load.
  gflags::FlagSaver saver;
  FLAGS_wave_min_load_cost = 1;
  for (const std::string value :
       {"k % 5",
        "if(k % 5 = 0, 'positives', 'negatives')",
        "if(k % 5 = 0, 'positives', if(k % 5 = 1, 'dominant_task_positives', "
        "'negatives'))",
        "if(array_max(a) % 2 = 0, 'positives', 'negatives')"}) {
    for (const std::string use :
         {"if(v = w, s, k + s)", "if(v = w, concat(aa[1], a), a)"}) {
      SCOPED_TRACE(fmt::format("{} in {}", value, use));
      const std::string other = value == "k % 5" ? "2" : "'positives'";
      run(rowType(),
          {},
          "id % 3 = 1",
          [&](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("cardinality(a) > 0")
                .project(
                    {"id",
                     "k",
                     "s",
                     "a",
                     "aa",
                     "str",
                     value + " AS v",
                     other + " AS w"})
                .filter("k % 7 <> 1")
                .project(
                    {"id", "k", "s", "a", "aa", "v", "w", "length(str) AS l"})
                .filter("l % 4 <> 1")
                .project({"id", use + " AS r", "v"});
          });
    }
  }
}

TEST_F(DelayedLoadTest, joinIsBarrier) {
  // Each probe row has up to 2 matches. The columns that are used after the
  // join are loaded before it, once per probe row.
  auto build = makeRowVector(
      {"u", "v"},
      {makeFlatVector<int64_t>(2'000, [](auto row) { return row / 2; }),
       makeFlatVector<int64_t>(2'000, [](auto row) { return row; })});
  auto tail = [&](PlanBuilder& builder) -> PlanBuilder& {
    return builder.filter("id % 3 = 1")
        .hashJoin(
            {"k"},
            {"u"},
            PlanBuilder(planNodeIds_, pool_.get()).values({build}).planNode(),
            "",
            {"id", "k", "v", "a", "str"})
        .filter("k % 5 <> 0")
        .project({"id", "v", "a", "str"});
  };
  EXPECT_THAT(
      run(rowType(), {}, "", tail),
      ElementsAre(
          testing::Contains("id"), UnorderedElementsAre("k", "a", "str")));
}

TEST_F(DelayedLoadTest, beforeHostOperator) {
  // Wave has no regexp_like, so the second filter runs on the host. The loaded
  // columns stay on the device until the Wave operators after it, while the
  // scan goes on to the next stripes.
  EXPECT_THAT(
      run(rowType(),
          {},
          "id % 3 = 1",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("regexp_like(str, '1')")
                .project({"id + k as x", "str", "a", "m", "aa"});
          }),
      ElementsAre(
          testing::Contains("id"),
          testing::IsSupersetOf({"str", "a", "m", "aa"})));
}

TEST_F(DelayedLoadTest, remainingFilterOnHost) {
  // Wave cannot compute the filter, so the scan runs on the CPU.
  const std::string filter = "regexp_like(str, '1')";
  auto tail = [](PlanBuilder& builder) -> PlanBuilder& {
    return builder.project({"id + k as x", "a"});
  };
  auto expected = runOnCpu({filter}, tail);
  PlanBuilder builder(planNodeIds_, pool_.get());
  auto plan =
      tail(builder.tableScan(rowType(), {}, filter, rowType())).planNode();
  parquet::registerParquetReaderFactory();
  SCOPE_EXIT {
    parquet::unregisterParquetReaderFactory();
  };
  bool isOnWave = false;
  wave::setLoadObserver([&](const Loads& /*loads*/) { isOnWave = true; });
  AssertQueryBuilder(plan).splits(splits()).assertResults(expected);
  EXPECT_FALSE(isOnWave);
}

TEST_F(DelayedLoadTest, retryBeforeLoad) {
  // The concat runs out of space, so the filter and the load after it run
  // again.
  gflags::FlagSaver saver;
  FLAGS_wave_varlen_units_per_row = 1;
  const auto retries = wave::numVarlenRetries();
  EXPECT_THAT(
      run(rowType(),
          {},
          "",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("cardinality(concat(a, a)) > 4")
                .project({"id", "str", "m", "aa"});
          }),
      ElementsAre(
          testing::Contains("a"),
          UnorderedElementsAre("id", "str", "m", "aa")));
  EXPECT_LT(retries, wave::numVarlenRetries());
}

TEST_F(DelayedLoadTest, aggregation) {
  gflags::FlagSaver saver;
  FLAGS_wave_min_load_cost = 1;
  EXPECT_THAT(
      run(rowType(),
          {},
          "id % 3 = 1",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.project({"id % 7 as g", "k + s as v"})
                .singleAggregation({"g"}, {"sum(v)"});
          }),
      ElementsAre(testing::Contains("id"), UnorderedElementsAre("k", "s")));
}

TEST_F(DelayedLoadTest, structFields) {
  EXPECT_THAT(
      run(rowType(),
          {},
          "",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("st.x % 3 = 1").project({"id", "st.y"});
          }),
      ElementsAre(
          testing::Contains("st.x"), UnorderedElementsAre("id", "st.y")));
}

TEST_F(DelayedLoadTest, renamedStructField) {
  // Projecting a struct field is a rename. The field is loaded for the rows
  // that pass the filter after the project.
  EXPECT_THAT(
      run(rowType(),
          {},
          "",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.project({"id", "k", "st.y as renamed", "st.x as x"})
                .filter("id % 3 = 1")
                .project({"x + k", "renamed"});
          }),
      ElementsAre(
          testing::Contains("id"), UnorderedElementsAre("k", "st.x", "st.y")));
}

TEST_F(DelayedLoadTest, manyDrivers) {
  EXPECT_EQ(
      run(
          rowType(),
          {"k < 900"},
          "id % 3 = 1",
          [](PlanBuilder& builder) -> PlanBuilder& {
            return builder.filter("cardinality(a) > 2")
                .project({"id", "str", "a", "m", "aa", "st"});
          },
          3)
          .size(),
      3);
}

} // namespace
