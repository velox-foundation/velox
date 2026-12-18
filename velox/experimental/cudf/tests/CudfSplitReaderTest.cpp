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

#include "velox/experimental/cudf/connectors/hive/CudfHiveConfig.h"
#include "velox/experimental/cudf/connectors/hive/CudfSplitReader.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/SubfieldFiltersToAst.h"
#include "velox/experimental/cudf/tests/utils/CudfHiveConnectorTestBase.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/caching/FileHandle.h"
#include "velox/common/config/Config.h"
#include "velox/exec/tests/utils/QueryAssertions.h"

#include <cudf/ast/expressions.hpp>
#include <cudf/types.hpp>

#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace facebook::velox::cudf_velox::connector::hive {
namespace {

class MetadataOnlySplitReader final : public CudfSplitReader {
 public:
  using CudfSplitReader::CudfSplitReader;

  cudf::ast::expression const* logicalFilter() const {
    return subfieldFilterAst();
  }

  cudf::ast::expression const* splitFilter() const {
    return pushdownFilter();
  }

  bool hasSplitFilter() const {
    return hasSplitSpecificPushdownFilter();
  }

 protected:
  void prepareSplitInternal(
      dwio::common::RuntimeStats& /*runtimeStats*/) override {}
};

class CudfSplitReaderTest : public ::facebook::velox::cudf_velox::exec::test::
                                CudfHiveConnectorTestBase {};

TEST_F(CudfSplitReaderTest, dynamicFilterSchema) {
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{}, true);
  auto context = makeConnectorQueryCtx(properties.get());
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1'000),
      std::make_unique<FileHandleGenerator>());
  auto check = [&](const VectorPtr& values,
                   const TypePtr& declaredType,
                   bool matches,
                   bool statistics = true,
                   const std::vector<std::string>& physicalNames = {"key"}) {
    SCOPED_TRACE(::testing::PrintToString(physicalNames));
    SCOPED_TRACE(
        fmt::format(
            "file: {}, declared: {}",
            values->type()->toString(),
            declaredType->toString()));
    auto file = common::testutil::TempFilePath::create();
    auto data = makeRowVector(
        physicalNames, std::vector<VectorPtr>(physicalNames.size(), values));
    if (statistics) {
      writeToFile(file->getPath(), data);
    } else {
      auto stream = cudf::get_default_stream();
      auto table = with_arrow::toCudfTable(
          data, pool_.get(), stream, cudf::get_current_device_resource_ref());
      cudf::io::table_input_metadata metadata(table->view());
      metadata.column_metadata[0].set_name("key");
      auto options =
          cudf::io::parquet_writer_options::builder(
              cudf::io::sink_info(file->getPath()), table->view())
              .metadata(metadata)
              .stats_level(cudf::io::statistics_freq::STATISTICS_NONE)
              .build();
      cudf::io::write_parquet(options, stream);
    }
    auto rowType = ROW("key", declaredType);
    common::SubfieldFilters filters;
    filters.emplace(
        common::Subfield("key"),
        std::make_shared<common::BigintRange>(1, 3, false));
    CudfSplitReader reader(
        CudfHiveConnectorSplitBuilder(file->getPath()).build(),
        makeTableHandle("parquet_table", rowType),
        rowType,
        {"key"},
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(properties),
        std::make_shared<io::IoStatistics>(),
        std::make_shared<IoStats>(),
        nullptr,
        &filters);
    dwio::common::RuntimeStats stats;
    reader.prepareSplit(stats);
    EXPECT_EQ(reader.dynamicFiltersSatisfied(), matches);
  };
  std::vector<VectorPtr> values{
      makeFlatVector<int8_t>({1, 2, 3}),
      makeFlatVector<int16_t>({1, 2, 3}),
      makeFlatVector<int32_t>({1, 2, 3}),
      makeFlatVector<int64_t>({1, 2, 3})};
  for (const auto& fileValues : values) {
    check(fileValues, fileValues->type(), /*matches=*/true);
  }
  check(values[2], BIGINT(), /*matches=*/false);
  auto date = makeFlatVector<int32_t>({1, 2, 3});
  date->setType(DATE());
  check(date, INTEGER(), false);
  auto decimal = makeFlatVector<int64_t>({1, 2, 3});
  decimal->setType(DECIMAL(9, 2));
  check(decimal, BIGINT(), false);
  check(values.back(), BIGINT(), /*matches=*/false, /*statistics=*/false);
  properties->set(
      ::facebook::velox::connector::hive::HiveConfig::
          kFileColumnNamesReadAsLowerCaseSession,
      "true");
  check(
      values.back(), BIGINT(), /*matches=*/true, /*statistics=*/true, {"KEY"});
  check(
      values.back(),
      BIGINT(),
      /*matches=*/true,
      /*statistics=*/true,
      {"KEY", "备注"});
  check(
      values.back(),
      BIGINT(),
      /*matches=*/false,
      /*statistics=*/true,
      {"key", "KEY"});
  check(
      values.back(),
      BIGINT(),
      /*matches=*/false,
      /*statistics=*/true,
      {"KEY", "\u212Aey"});
}

TEST_F(CudfSplitReaderTest, dynamicFilterUnavailable) {
  auto file = common::testutil::TempFilePath::create();
  writeToFile(
      file->getPath(),
      makeRowVector(
          {"key", "narrow"},
          {makeFlatVector<int64_t>({1, 2, 3}),
           makeFlatVector<int32_t>({1, 2, 3})}));
  const config::ConfigBase properties{{}};
  auto context = makeConnectorQueryCtx(&properties);
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1'000),
      std::make_unique<FileHandleGenerator>());
  const auto rowType = ROW({
      {"key", BIGINT()},
      {"narrow", BIGINT()},
      {"missing", BIGINT()},
      {"unsupported", HUGEINT()},
  });
  // A missing file column and a width mismatch are detected in the footer.
  // The other two predicates can be discarded before opening the file.
  for (const auto& unavailable :
       {"narrow", "missing", "unsupported", "unprojected"}) {
    SCOPED_TRACE(unavailable);
    common::SubfieldFilters filters;
    filters.emplace(
        common::Subfield("key"),
        std::make_shared<common::BigintRange>(10, 20, false));
    filters.emplace(
        common::Subfield(unavailable),
        std::make_shared<common::BigintRange>(1, 3, false));
    auto ioStats = std::make_shared<IoStats>();
    CudfSplitReader reader(
        CudfHiveConnectorSplitBuilder(file->getPath()).build(),
        makeTableHandle("parquet_table", rowType),
        rowType,
        rowType->names(),
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>{})),
        std::make_shared<io::IoStatistics>(),
        ioStats,
        nullptr,
        &filters);
    dwio::common::RuntimeStats stats;
    reader.prepareSplit(stats);
    // The filter on key rejects the only group, regardless of the other field.
    const auto counters = ioStats->stats();
    EXPECT_EQ(
        counters.at(CudfSplitReader::kDynamicFilterSkippedRowGroups).sum, 1);
    EXPECT_EQ(counters.at(CudfSplitReader::kSelectedRowGroups).sum, 0);
    EXPECT_FALSE(reader.next(100).has_value());
  }
}

TEST_F(CudfSplitReaderTest, dynamicFilterRowGroups) {
  auto file = common::testutil::TempFilePath::create();
  auto negative = makeNamedRowVector("key", makeFlatVector<int64_t>({-9, -3}));
  auto nulls = makeNamedRowVector(
      "key", makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt}));
  auto positive = makeNamedRowVector("key", makeFlatVector<int64_t>({2, 5}));
  writeToFile(file->getPath(), {negative, nulls, positive});
  auto rowType = asRowType(negative->type());
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto context = makeConnectorQueryCtx(properties.get());
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1'000),
      std::make_unique<FileHandleGenerator>());

  auto check = [&](common::FilterPtr filter,
                   const std::vector<RowVectorPtr>& expected,
                   bool allRowsMatch,
                   bool collectStats = true) {
    SCOPED_TRACE(filter->toString());
    common::SubfieldFilters filters;
    filters.emplace(common::Subfield("key"), filter);
    auto ioStats = collectStats ? std::make_shared<IoStats>() : nullptr;
    CudfSplitReader reader(
        CudfHiveConnectorSplitBuilder(file->getPath()).build(),
        makeTableHandle("parquet_table", rowType),
        rowType,
        rowType->names(),
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(properties),
        std::make_shared<io::IoStatistics>(),
        ioStats,
        nullptr,
        &filters);
    dwio::common::RuntimeStats stats;
    ASSERT_EQ(reader.fileMetaDatas().front().row_groups.size(), 3);
    reader.prepareSplit(stats);
    EXPECT_EQ(reader.dynamicFiltersSatisfied(), allRowsMatch);
    std::vector<RowVectorPtr> actual;
    while (auto chunk = reader.next(100)) {
      actual.push_back(
          with_arrow::toVeloxColumn(
              chunk->table->view(),
              pool_.get(),
              rowType,
              reader.stream(),
              cudf::get_current_device_resource_ref()));
      reader.stream().sync();
    }
    if (expected.empty()) {
      EXPECT_TRUE(actual.empty());
    } else {
      ::facebook::velox::exec::test::assertEqualResults(expected, actual);
    }
    if (ioStats) {
      const auto counters = ioStats->stats();
      EXPECT_EQ(
          counters.at(CudfSplitReader::kSelectedRowGroups).sum,
          expected.size());
      EXPECT_EQ(
          counters.at(CudfSplitReader::kDynamicFilterSkippedRowGroups).sum,
          3 - expected.size());
    }
  };
  check(std::make_shared<common::BigintRange>(-9, -3, false), {negative}, true);
  check(
      std::make_shared<common::BigintRange>(-9, -3, true),
      {negative, nulls},
      true);
  // The reader retains the whole group, but -9 still needs row filtering.
  check(
      std::make_shared<common::BigintRange>(-4, -3, false), {negative}, false);
  check(std::make_shared<common::AlwaysFalse>(), {}, true);
  // Both bounds may be in the set while a value between them is absent.
  check(common::createBigintValues({-9, -3}, false), {negative}, false);
  // No key lies in [2, 5], even though the set spans that interval.
  check(common::createBigintValues({-9, 10'000}, false), {negative}, false);
  check(common::createBigintValues({1, 10'000}, true), {nulls}, false);
  check(std::make_shared<common::IsNull>(), {nulls}, false);
  check(std::make_shared<common::IsNotNull>(), {negative, positive}, false);
  check(
      std::make_shared<common::NegatedBigintRange>(-9, -3, false),
      {positive},
      false);
  check(
      std::make_shared<common::BigintRange>(2, 5, false),
      {positive},
      true,
      /*collectStats=*/false);
}

TEST_F(CudfSplitReaderTest, dynamicFilterBeforeStatic) {
  auto file = common::testutil::TempFilePath::create();
  auto first = makeNamedRowVector("key", makeFlatVector<int64_t>({1, 2}));
  auto last = makeNamedRowVector("key", makeFlatVector<int64_t>({4, 5}));
  writeToFile(file->getPath(), {first, last});
  const auto rowType = first->rowType();
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto context = makeConnectorQueryCtx(properties.get());
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1'000),
      std::make_unique<FileHandleGenerator>());
  cudf::ast::tree tree;
  std::vector<std::unique_ptr<cudf::scalar>> scalars;
  const auto& staticFilter = createAstFromSubfieldFilter(
      common::Subfield("key"),
      common::BigintRange(1, 2, false),
      tree,
      scalars,
      rowType);
  auto check = [&](common::FilterPtr filter,
                   int64_t skipped,
                   int64_t selected) {
    common::SubfieldFilters filters;
    if (filter) {
      filters.emplace(common::Subfield("key"), filter);
    }
    auto ioStats = std::make_shared<IoStats>();
    CudfSplitReader reader(
        CudfHiveConnectorSplitBuilder(file->getPath()).build(),
        makeTableHandle("parquet_table", rowType),
        rowType,
        rowType->names(),
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(properties),
        std::make_shared<io::IoStatistics>(),
        ioStats,
        &staticFilter,
        filter ? &filters : nullptr);
    dwio::common::RuntimeStats stats;
    reader.prepareSplit(stats);
    const auto counters = ioStats->stats();
    EXPECT_EQ(counters.at(CudfSplitReader::kSelectedRowGroups).sum, selected);
    if (filter) {
      EXPECT_EQ(
          counters.at(CudfSplitReader::kDynamicFilterSkippedRowGroups).sum,
          skipped);
      EXPECT_TRUE(reader.dynamicFiltersSatisfied());
    } else {
      EXPECT_FALSE(
          counters.contains(CudfSplitReader::kDynamicFilterSkippedRowGroups));
    }
  };
  check(nullptr, 0, 1);
  // Both predicates exclude the last group. Attribute it to dynamic pruning.
  check(std::make_shared<common::BigintRange>(1, 2, false), 1, 1);
  // Only the static filter excludes the partially matching last group.
  check(std::make_shared<common::BigintRange>(1, 4, false), 0, 1);
  check(std::make_shared<common::AlwaysFalse>(), 2, 0);
}

TEST_F(CudfSplitReaderTest, dynamicFilterSplitRange) {
  auto file = common::testutil::TempFilePath::create();
  auto first = makeNamedRowVector("key", makeFlatVector<int64_t>({1, 2}));
  auto second = makeNamedRowVector("key", makeFlatVector<int64_t>({2, 5}));
  writeToFile(file->getPath(), {first, second});
  const auto rowType = first->rowType();
  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto context = makeConnectorQueryCtx(properties.get());
  FileHandleFactory files(
      std::make_unique<FileHandleCache>(1'000),
      std::make_unique<FileHandleGenerator>());
  common::SubfieldFilters filters;
  filters.emplace(
      common::Subfield("key"),
      std::make_shared<common::BigintRange>(1, 3, false));
  auto makeReader = [&](uint64_t length) {
    return std::make_unique<CudfSplitReader>(
        CudfHiveConnectorSplitBuilder(file->getPath()).length(length).build(),
        makeTableHandle("parquet_table", rowType),
        rowType,
        rowType->names(),
        &files,
        ioExecutor_.get(),
        context.get(),
        std::make_shared<CudfHiveConfig>(properties),
        std::make_shared<io::IoStatistics>(),
        nullptr,
        nullptr,
        &filters);
  };
  auto full = makeReader(std::numeric_limits<uint64_t>::max());
  const auto& groups = full->fileMetaDatas().front().row_groups;
  ASSERT_EQ(groups.size(), 2);
  ASSERT_FALSE(groups.front().columns.empty());
  // End the split in the first group. Only the second group contains a 5.
  auto partial =
      makeReader(groups.front().columns.front().meta_data.data_page_offset + 1);
  dwio::common::RuntimeStats stats;
  full->prepareSplit(stats);
  EXPECT_FALSE(full->dynamicFiltersSatisfied());
  partial->prepareSplit(stats);
  EXPECT_TRUE(partial->dynamicFiltersSatisfied());
  const auto chunk = partial->next(100);
  ASSERT_TRUE(chunk.has_value());
  EXPECT_EQ(chunk->numRows, first->size());
  EXPECT_FALSE(partial->next(100).has_value());
}

TEST_F(CudfSplitReaderTest, setsPushdownFilterAfterReadingMetadata) {
  auto rowType = ROW({"c0"}, {BIGINT()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector("c0", makeFlatVector<int64_t>({1, 2, 3})));

  auto properties = std::make_shared<config::ConfigBase>(
      std::unordered_map<std::string, std::string>{});
  auto connectorQueryCtx = makeConnectorQueryCtx(properties.get());
  FileHandleFactory fileHandleFactory(
      std::make_unique<FileHandleCache>(1000),
      std::make_unique<FileHandleGenerator>());
  auto split =
      CudfHiveConnectorSplitBuilder(dataFile->getPath())
          .connectorId(
              ::facebook::velox::cudf_velox::exec::test::kCudfHiveConnectorId)
          .build();

  cudf::ast::column_reference logicalFilter{0};
  cudf::ast::column_reference splitFilter{0};
  MetadataOnlySplitReader reader(
      std::move(split),
      ::facebook::velox::cudf_velox::exec::test::CudfHiveConnectorTestBase::
          makeTableHandle("parquet_table", rowType),
      rowType,
      {"c0"},
      &fileHandleFactory,
      ioExecutor_.get(),
      connectorQueryCtx.get(),
      std::make_shared<CudfHiveConfig>(properties),
      std::make_shared<io::IoStatistics>(),
      std::make_shared<IoStats>(),
      &logicalFilter,
      nullptr);

  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &logicalFilter);
  EXPECT_FALSE(reader.hasSplitFilter());

  const auto& fileMetadatas = reader.fileMetaDatas();
  ASSERT_FALSE(fileMetadatas.empty());
  EXPECT_GT(fileMetadatas.front().schema.size(), 1);
  EXPECT_EQ(&reader.fileMetaDatas(), &fileMetadatas);

  reader.setPushdownFilter(&splitFilter);
  dwio::common::RuntimeStats runtimeStats;
  reader.prepareSplit(runtimeStats);
  EXPECT_EQ(reader.logicalFilter(), &logicalFilter);
  EXPECT_EQ(reader.splitFilter(), &splitFilter);
  EXPECT_TRUE(reader.hasSplitFilter());
  EXPECT_EQ(runtimeStats.processedSplits, 1);
}

TEST_F(CudfSplitReaderTest, timestampConfigRejectsDays) {
  const auto days =
      std::to_string(static_cast<int32_t>(cudf::type_id::TIMESTAMP_DAYS));
  const auto micros = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));
  const config::ConfigBase emptySession(
      std::unordered_map<std::string, std::string>{});
  const config::ConfigBase daysSession(
      std::unordered_map<std::string, std::string>{
          {CudfHiveConfig::kTimestampTypeSession, days}});
  const config::ConfigBase microsSession(
      std::unordered_map<std::string, std::string>{
          {CudfHiveConfig::kTimestampTypeSession, micros}});
  const CudfHiveConfig daysConfig(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {CudfHiveConfig::kTimestampType, days}}));
  const CudfHiveConfig microsConfig(
      std::make_shared<config::ConfigBase>(
          std::unordered_map<std::string, std::string>{
              {CudfHiveConfig::kTimestampType, micros}}));
  VELOX_ASSERT_USER_THROW(
      daysConfig.timestampType(), "Invalid Parquet TIMESTAMP reader unit");
  VELOX_ASSERT_USER_THROW(
      daysConfig.timestampTypeSession(&emptySession),
      "Invalid Parquet TIMESTAMP reader unit");
  VELOX_ASSERT_USER_THROW(
      microsConfig.timestampTypeSession(&daysSession),
      "Invalid Parquet TIMESTAMP reader unit");
  // A valid session override still takes precedence over the connector.
  EXPECT_EQ(
      daysConfig.timestampTypeSession(&microsSession).id(),
      cudf::type_id::TIMESTAMP_MICROSECONDS);
}

// The reader casts file timestamps to the session's
// parquet.reader.timestamp_type when the session sets it, and to the
// connector's parquet.reader.timestamp-type otherwise.
TEST_F(CudfSplitReaderTest, timestampTypeFollowsSession) {
  auto rowType = ROW({"c0"}, {TIMESTAMP()});
  auto dataFile = common::testutil::TempFilePath::create();
  writeToFile(
      dataFile->getPath(),
      makeNamedRowVector(
          "c0", makeFlatVector<Timestamp>({Timestamp(1, 0), Timestamp(2, 0)})));
  // Both settings take the enumerator's integer value.
  const auto seconds =
      std::to_string(static_cast<int32_t>(cudf::type_id::TIMESTAMP_SECONDS));
  const auto microseconds = std::to_string(
      static_cast<int32_t>(cudf::type_id::TIMESTAMP_MICROSECONDS));

  // Reads the file with the connector config 'connectorConfig' under
  // 'session' and returns the cuDF type of its column.
  const auto readTimestampType =
      [&](const std::unordered_map<std::string, std::string>& connectorConfig,
          const std::unordered_map<std::string, std::string>& session) {
        auto sessionProperties = std::make_shared<config::ConfigBase>(
            std::unordered_map<std::string, std::string>(session));
        auto connectorQueryCtx = makeConnectorQueryCtx(sessionProperties.get());
        FileHandleFactory fileHandleFactory(
            std::make_unique<FileHandleCache>(1000),
            std::make_unique<FileHandleGenerator>());
        auto split = CudfHiveConnectorSplitBuilder(dataFile->getPath())
                         .connectorId(
                             ::facebook::velox::cudf_velox::exec::test::
                                 kCudfHiveConnectorId)
                         .build();
        CudfSplitReader reader(
            std::move(split),
            ::facebook::velox::cudf_velox::exec::test::
                CudfHiveConnectorTestBase::makeTableHandle(
                    "parquet_table", rowType),
            rowType,
            {"c0"},
            &fileHandleFactory,
            ioExecutor_.get(),
            connectorQueryCtx.get(),
            std::make_shared<CudfHiveConfig>(
                std::make_shared<config::ConfigBase>(
                    std::unordered_map<std::string, std::string>(
                        connectorConfig))),
            std::make_shared<io::IoStatistics>(),
            std::make_shared<IoStats>(),
            /*subfieldFilterAst=*/nullptr,
            /*dynamicFilters=*/nullptr);
        dwio::common::RuntimeStats runtimeStats;
        reader.prepareSplit(runtimeStats);
        auto chunk = reader.next(std::numeric_limits<uint64_t>::max());
        reader.stream().sync();
        if (!chunk.has_value()) {
          ADD_FAILURE() << "The reader returned no chunk";
          return cudf::type_id::EMPTY;
        }
        return chunk->table->view().column(0).type().id();
      };

  EXPECT_EQ(readTimestampType({}, {}), cudf::type_id::TIMESTAMP_MILLISECONDS);
  EXPECT_EQ(
      readTimestampType({{CudfHiveConfig::kTimestampType, seconds}}, {}),
      cudf::type_id::TIMESTAMP_SECONDS);
  EXPECT_EQ(
      readTimestampType(
          {{CudfHiveConfig::kTimestampType, seconds}},
          {{CudfHiveConfig::kTimestampTypeSession, microseconds}}),
      cudf::type_id::TIMESTAMP_MICROSECONDS);
}

} // namespace
} // namespace facebook::velox::cudf_velox::connector::hive
