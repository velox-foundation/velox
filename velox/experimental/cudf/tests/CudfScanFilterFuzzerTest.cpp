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

// Fuzzes the filters of the GPU scan against the CPU. Each iteration writes a
// Parquet file of random columns, and scans it with each filter on the GPU and
// with the Velox Hive connector, whose data source the GPU scan falls back to.
//
// Each filter case the GPU scan allows (see GpuScanFilterCases) must pass
// --cudf_fuzzer_samples_per_case times with the scan on the GPU, and so must
// each comparison of a REAL or DOUBLE column with one of its values in a
// remaining filter. The run ends once none is short of samples.
//
//  $ ./velox_cudf_scan_filter_fuzzer_test --seed 123

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/expression/PrestoFunctions.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"
#include "velox/experimental/cudf/tests/utils/GpuScanFilterCases.h"

#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/type/DecimalUtil.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

#include <fmt/format.h>
#include <folly/Random.h>
#include <folly/ScopeGuard.h>
#include <gflags/gflags.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <map>
#include <random>

DEFINE_uint32(seed, 0, "Seed of the first iteration. 0 picks a random seed.");
DEFINE_int32(
    cudf_scan_filter_fuzzer_duration_sec,
    1800,
    "Most seconds to run for. The run ends earlier once every case has "
    "--cudf_fuzzer_samples_per_case samples.");
DEFINE_int32(
    cudf_fuzzer_samples_per_case,
    3,
    "Scans each filter case the GPU scan allows, and each REAL and DOUBLE "
    "comparison in a remaining filter, must pass with the scan on the GPU. "
    "The test fails if a case has fewer when the duration ends. 0 runs for "
    "the whole duration and needs no samples.");
DEFINE_bool(
    cudf_fuzzer_keep_going,
    false,
    "Logs a failed scan and goes on. The test then fails at the end.");

namespace facebook::velox::cudf_velox::exec::test {
namespace {

using cudf_velox::test::FilterCase;
using cudf_velox::test::FilterCases;
using cudf_velox::test::GpuScanFilterCases;
using facebook::velox::exec::test::AssertQueryBuilder;
using facebook::velox::exec::test::PlanBuilder;

const std::string kCpuHiveConnectorId{"test-cpu-hive"};
constexpr int kNumColumns{5};
// Every special value of a column type fits in this many first rows.
constexpr vector_size_t kNumFirstRows{6};
constexpr std::array<std::string_view, 6> kComparisons{
    "eq",
    "neq",
    "lt",
    "lte",
    "gt",
    "gte",
};

// The column types of the scan filter allow list. The cuDF data source
// converts filters on top-level columns only.
const std::vector<TypePtr>& columnTypes() {
  static const std::vector<TypePtr> kTypes{
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      TIMESTAMP(),
      DATE(),
      DECIMAL(10, 2),
      DECIMAL(18, 4),
      DECIMAL(38, 6),
  };
  return kTypes;
}

template <typename T>
void setValue(const VectorPtr& column, vector_size_t row, T value) {
  if (auto* flat = column->asFlatVector<T>()) {
    flat->set(row, value);
  }
}

template <typename T>
T pickOne(const std::vector<T>& values, uint64_t index) {
  return values[index % values.size()];
}

// Sets values that filters tend to get wrong: NaN, infinities and -0.0, the
// extremes of integer and DECIMAL types, timestamps before the epoch, and
// empty, long and non-ASCII strings. The first rows hold every such value of
// their column's type, and about one row in 16 holds a random one.
void injectSpecialValues(const RowVectorPtr& data, FuzzerGenerator& rng) {
  static const std::vector<double> kDoubles{
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -0.0,
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::lowest(),
  };
  static const std::vector<std::string> kStrings{
      "", std::string(300, 'z'), "é", "日本"};
  static const std::vector<Timestamp> kTimestamps{
      Timestamp(0, 0),
      Timestamp(-1, 999'000'000),
      Timestamp(-2'208'988'800, 0),
      Timestamp(7'258'118'400, 0),
  };
  for (const auto& column : data->children()) {
    const auto& type = column->type();
    for (vector_size_t row = 0; row < column->size(); ++row) {
      const bool firstRow = row < kNumFirstRows;
      if (!firstRow &&
          (column->isNullAt(row) || folly::Random::rand32(16, rng) != 0)) {
        continue;
      }
      const uint64_t index = firstRow ? row : folly::Random::rand64(rng);
      if (type->isDecimal()) {
        const auto precision = getDecimalPrecisionScale(*type).first;
        const auto extreme = DecimalUtil::kPowersOfTen[precision] - 1;
        const auto value = pickOne<int128_t>({extreme, -extreme, 0}, index);
        if (type->isShortDecimal()) {
          setValue<int64_t>(column, row, static_cast<int64_t>(value));
        } else {
          setValue<int128_t>(column, row, value);
        }
      } else if (type->isReal()) {
        setValue<float>(
            column, row, static_cast<float>(pickOne(kDoubles, index)));
      } else if (type->isDouble()) {
        setValue<double>(column, row, pickOne(kDoubles, index));
      } else if (type->isTinyint()) {
        setValue<int8_t>(
            column, row, pickOne<int8_t>({INT8_MIN, INT8_MAX, 0, -1}, index));
      } else if (type->isSmallint()) {
        setValue<int16_t>(
            column,
            row,
            pickOne<int16_t>({INT16_MIN, INT16_MAX, 0, -1}, index));
      } else if (type->isInteger() && !type->isDate()) {
        setValue<int32_t>(
            column,
            row,
            pickOne<int32_t>({INT32_MIN, INT32_MAX, 0, -1}, index));
      } else if (type->isBigint()) {
        setValue<int64_t>(
            column,
            row,
            pickOne<int64_t>({INT64_MIN, INT64_MAX, 0, -1}, index));
      } else if (type->isVarchar()) {
        setValue<StringView>(
            column, row, StringView(kStrings[index % kStrings.size()]));
      } else if (type->isTimestamp()) {
        setValue<Timestamp>(column, row, pickOne(kTimestamps, index));
      }
    }
  }
}

std::string comparisonName(std::string_view comparison, const Type& type) {
  return fmt::format("remaining {} {}", comparison, type.toString());
}

class CudfScanFilterFuzzerTest : public CudfHiveConnectorTestBase {
 protected:
  static void SetUpTestCase() {
    CudfHiveConnectorTestBase::SetUpTestCase();
    facebook::velox::parquet::registerParquetReaderFactory();
    facebook::velox::functions::prestosql::registerAllScalarFunctions();
  }

  static void TearDownTestCase() {
    facebook::velox::parquet::unregisterParquetReaderFactory();
    CudfHiveConnectorTestBase::TearDownTestCase();
  }

  void SetUp() override {
    CudfHiveConnectorTestBase::SetUp();
    registerPrestoFunctions(CudfConfig::getInstance().functionNamePrefix);
    facebook::velox::connector::hive::HiveConnectorFactory factory;
    auto connector = factory.newConnector(
        kCpuHiveConnectorId,
        std::make_shared<facebook::velox::config::ConfigBase>(
            std::unordered_map<std::string, std::string>{}),
        ioExecutor_.get());
    facebook::velox::connector::ConnectorRegistry::global().insert(
        connector->connectorId(), connector);
    directory_ = facebook::velox::common::testutil::TempDirectoryPath::create();
  }

  void TearDown() override {
    facebook::velox::connector::ConnectorRegistry::global().erase(
        kCpuHiveConnectorId);
    CudfHiveConnectorTestBase::TearDown();
  }

  // Lists each filter case the GPU scan allows, and each comparison of a REAL
  // or DOUBLE column in a remaining filter, with no samples yet.
  void addCases() {
    for (const auto& type : columnTypes()) {
      for (const auto& filterCase : FilterCases::forType(type)) {
        if (GpuScanFilterCases::allowed(filterCase)) {
          samples_.emplace(filterCase.toString(), 0);
        }
      }
      if (type->isReal() || type->isDouble()) {
        for (const auto comparison : kComparisons) {
          samples_.emplace(comparisonName(comparison, *type), 0);
        }
      }
    }
  }

  bool needsSamples(const std::string& name) const {
    const auto it = samples_.find(name);
    return it != samples_.end() &&
        it->second < FLAGS_cudf_fuzzer_samples_per_case;
  }

  // Picks one of 'candidates' that is short of samples three times in four,
  // and otherwise any, so that scans also fall back to the CPU.
  template <typename T, typename Name>
  T choose(const std::vector<T>& candidates, Name name, FuzzerGenerator& rng)
      const {
    std::vector<T> shortOfSamples;
    for (const auto& candidate : candidates) {
      if (needsSamples(name(candidate))) {
        shortOfSamples.push_back(candidate);
      }
    }
    const auto& pickFrom =
        !shortOfSamples.empty() && !folly::Random::oneIn(4, rng)
        ? shortOfSamples
        : candidates;
    return pickFrom[folly::Random::rand32(pickFrom.size(), rng)];
  }

  // Scans 'data' with 'filters' and 'remainingFilter' on the GPU and on the
  // CPU, and expects the same rows. Returns whether the scan ran on the GPU,
  // or std::nullopt if it failed.
  std::optional<bool> checkScan(
      const RowVectorPtr& data,
      const common::SubfieldFilters& filters,
      const core::TypedExprPtr& remainingFilter,
      const std::string& description) {
    const auto rowType = asRowType(data->type());
    const auto makePlan = [&](const std::string& connectorId) {
      common::SubfieldFilters filtersCopy;
      for (const auto& [subfield, filter] : filters) {
        filtersCopy.emplace(subfield.clone(), filter->clone());
      }
      return PlanBuilder(pool_.get())
          .startTableScan()
          .connectorId(connectorId)
          .outputType(rowType)
          .assignments(
              facebook::velox::exec::test::HiveConnectorTestBase::
                  allRegularColumns(rowType))
          .tableHandle(
              std::make_shared<
                  facebook::velox::connector::hive::HiveTableHandle>(
                  connectorId,
                  "fuzz",
                  std::move(filtersCopy),
                  remainingFilter,
                  rowType))
          .endTableScan()
          .planNode();
    };
    // A file no earlier scan read; see wasCudfScanUsed(). Its name is new too:
    // the file handle and data caches are keyed by path, so a reused name
    // could read an earlier file.
    const auto filePath =
        fmt::format("{}/{}.parquet", directory_->getPath(), numFiles_++);
    writeWithVeloxWriter(filePath, data);
    SCOPE_EXIT {
      std::filesystem::remove(filePath);
    };
    try {
      const auto gpuPlan = makePlan(kCudfHiveConnectorId);
      std::shared_ptr<facebook::velox::exec::Task> task;
      const auto actual = AssertQueryBuilder(gpuPlan)
                              .config(CudfConfig::kCudfEnabled, true)
                              .split(
                                  facebook::velox::exec::Split(
                                      makeCudfHiveConnectorSplit(filePath)))
                              .copyResults(pool(), task);
      const bool gpu = wasCudfScanUsed(task, gpuPlan->id());
      const auto expected =
          AssertQueryBuilder(makePlan(kCpuHiveConnectorId))
              .config(CudfConfig::kCudfEnabled, false)
              .split(
                  facebook::velox::exec::Split(
                      facebook::velox::connector::hive::
                          HiveConnectorSplitBuilder(filePath)
                              .connectorId(kCpuHiveConnectorId)
                              .fileFormat(dwio::common::FileFormat::PARQUET)
                              .build()))
              .copyResults(pool());
      if (facebook::velox::exec::test::assertEqualResults(
              {expected}, {actual})) {
        return gpu;
      }
      LOG(ERROR) << "Results differ with the scan on the "
                 << (gpu ? "GPU" : "CPU") << ": " << description;
    } catch (const std::exception& e) {
      ADD_FAILURE() << e.what();
      LOG(ERROR) << "Failed: " << description << ": " << e.what();
    }
    ++numFailures_;
    VELOX_CHECK(FLAGS_cudf_fuzzer_keep_going, "Failed: {}", description);
    return std::nullopt;
  }

  // Writes a file of random columns, and checks a scan of it with a subfield
  // filter on each column, and with a remaining filter that compares each
  // REAL or DOUBLE column with one of its values.
  void runIteration(uint32_t seed) {
    FuzzerGenerator rng(seed);
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    for (int i = 0; i < kNumColumns; ++i) {
      names.push_back(fmt::format("c{}", i));
      types.push_back(
          columnTypes()[folly::Random::rand32(columnTypes().size(), rng)]);
    }
    const auto rowType = ROW(std::move(names), std::move(types));
    VectorFuzzer::Options options;
    options.vectorSize = kNumFirstRows + folly::Random::rand32(1'000, rng);
    options.nullRatio = 0.1;
    options.timestampPrecision =
        facebook::velox::fuzzer::FuzzerTimestampPrecision::kMilliSeconds;
    VectorFuzzer vectorFuzzer(options, pool(), seed);
    const auto data = vectorFuzzer.fuzzInputFlatRow(rowType);
    injectSpecialValues(data, rng);

    for (column_index_t i = 0; i < rowType->size(); ++i) {
      const auto& name = rowType->nameOf(i);
      const auto& type = rowType->childAt(i);
      const auto& column = data->childAt(i);

      const auto filterCase = choose(
          FilterCases::forType(type),
          [](const FilterCase& candidate) { return candidate.toString(); },
          rng);
      const auto selectPct = folly::Random::rand32(101, rng);
      const auto startPct =
          selectPct < 100 ? folly::Random::rand32(100 - selectPct, rng) : 0;
      common::SubfieldFilters filters;
      filters.emplace(
          common::Subfield(name),
          FilterCases::makeFilter(filterCase, *column, startPct, selectPct));
      const auto description = fmt::format(
          "{} on {}: {}",
          filterCase.toString(),
          name,
          filters.begin()->second->toString());
      if (const auto gpu = checkScan(data, filters, nullptr, description)) {
        // The GPU scan runs a lone subfield filter exactly when its case is
        // allowed.
        if (*gpu != GpuScanFilterCases::allowed(filterCase)) {
          ++numRoutingMismatches_;
          LOG(ERROR) << "The scan ran on the " << (*gpu ? "GPU" : "CPU")
                     << " with " << description;
        }
        if (*gpu) {
          ++samples_[filterCase.toString()];
        }
      }

      if (type->isReal() || type->isDouble()) {
        const auto comparison = choose(
            std::vector<std::string_view>(
                kComparisons.begin(), kComparisons.end()),
            [&](std::string_view candidate) {
              return comparisonName(candidate, *type);
            },
            rng);
        // The first rows are not null.
        auto row = folly::Random::rand32(data->size(), rng);
        if (column->isNullAt(row)) {
          row = 0;
        }
        const auto remainingFilter = std::make_shared<core::CallTypedExpr>(
            BOOLEAN(),
            std::vector<core::TypedExprPtr>{
                std::make_shared<core::FieldAccessTypedExpr>(type, name),
                std::make_shared<core::ConstantTypedExpr>(
                    type, column->variantAt(row))},
            std::string(comparison));
        if (checkScan(data, {}, remainingFilter, remainingFilter->toString())
                .value_or(false)) {
          ++samples_[comparisonName(comparison, *type)];
        }
      }
    }
  }

  // Returns the cases with fewer samples than needed.
  std::vector<std::string> casesShortOfSamples() const {
    std::vector<std::string> cases;
    for (const auto& [name, numSamples] : samples_) {
      if (numSamples < FLAGS_cudf_fuzzer_samples_per_case) {
        cases.push_back(name);
      }
    }
    return cases;
  }

  void logCases() const {
    LOG(INFO) << "Cases, with the scans that passed on the GPU ("
              << samples_.size() << " cases):";
    for (const auto& [name, numSamples] : samples_) {
      LOG(INFO) << "  " << name << ": " << numSamples;
    }
    LOG(INFO) << "Scans that ran where their filter case does not allow: "
              << numRoutingMismatches_;
    LOG(INFO) << "Failed scans: " << numFailures_;
  }

  std::shared_ptr<facebook::velox::common::testutil::TempDirectoryPath>
      directory_;
  int64_t numFiles_{0};
  // Scans that passed with the scan on the GPU, per filter case the GPU scan
  // allows and per REAL or DOUBLE comparison in a remaining filter.
  std::map<std::string, int64_t> samples_;
  int64_t numRoutingMismatches_{0};
  int64_t numFailures_{0};
};

TEST_F(CudfScanFilterFuzzerTest, run) {
  addCases();
  auto seed = FLAGS_seed != 0 ? FLAGS_seed : std::random_device{}();
  LOG(INFO) << "Running CudfScanFilterFuzzer with seed " << seed;
  const auto deadline = std::chrono::steady_clock::now() +
      std::chrono::seconds(FLAGS_cudf_scan_filter_fuzzer_duration_sec);
  for (int i = 0; std::chrono::steady_clock::now() < deadline &&
       (FLAGS_cudf_fuzzer_samples_per_case == 0 ||
        !casesShortOfSamples().empty());
       ++i) {
    LOG(INFO) << "Starting iteration " << i << ", seed=" << seed;
    try {
      runIteration(seed);
    } catch (...) {
      logCases();
      throw;
    }
    seed = std::mt19937(seed)();
  }
  logCases();
  EXPECT_EQ(numFailures_, 0);
  EXPECT_EQ(numRoutingMismatches_, 0);
  EXPECT_THAT(casesShortOfSamples(), testing::IsEmpty())
      << "Cases with fewer than " << FLAGS_cudf_fuzzer_samples_per_case
      << " samples";
}

} // namespace
} // namespace facebook::velox::cudf_velox::exec::test
