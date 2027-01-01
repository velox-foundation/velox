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

#include <cstring>
#include <map>

#include <folly/io/IOBufQueue.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/common/ScanSpec.h"
#include "velox/dwio/parquet/common/RebaseDateTime.h"
#include "velox/dwio/parquet/reader/DatetimeRebase.h"
#include "velox/dwio/parquet/tests/ParquetTestBase.h"
#include "velox/dwio/parquet/thrift/ParquetThrift.h"
#include "velox/type/Filter.h"

namespace {

using namespace facebook::velox;
using namespace facebook::velox::dwio::common;
using namespace facebook::velox::parquet;
using facebook::velox::test::assertEqualVectors;

// Spark's own results: proleptic days, their Julian label and the reverse.
struct DaySample {
  int32_t days;
  int32_t toJulian;
  int32_t toGregorian;
};

const DaySample kDaySamples[] = {
#include "velox/dwio/parquet/tests/common/RebaseDaysSamples.inc"
};

struct MicrosSample {
  const char* zone;
  int64_t micros;
  int64_t toJulian;
  int64_t toGregorian;
};

const MicrosSample kMicrosSamples[] = {
#include "velox/dwio/parquet/tests/common/RebaseDateTimeSamples.inc"
};

class ParquetRebaseTest : public ParquetTestBase {
 protected:
  static ParquetWriterOptions writerOptions(
      RebaseMode mode,
      std::string timeZone = "UTC",
      bool int96 = false) {
    ParquetWriterOptions options;
    options.datetimeRebaseMode = mode;
    options.int96RebaseMode = mode;
    options.rebaseTimeZone = std::move(timeZone);
    options.writeInt96AsTimestamp = int96;
    options.parquetWriteTimestampUnit = TimestampPrecision::kMicroseconds;
    options.parquetWriteTimestampTimeZone = "UTC";
    return options;
  }

  // Returns a MemorySink holding a copy of 'sink' with 'entries' appended to
  // its Parquet Thrift FileMetaData key_value_metadata.
  std::unique_ptr<dwio::common::MemorySink> withFooterMetadata(
      const dwio::common::MemorySink& sink,
      const std::map<std::string, std::string>& entries) {
    std::string bytes(sink.data(), sink.size());
    if (!entries.empty()) {
      uint32_t footerLen = 0;
      std::memcpy(
          &footerLen, bytes.data() + bytes.size() - 8, sizeof(uint32_t));
      const size_t footerOffset = bytes.size() - 8 - footerLen;
      thrift::FileMetaData metadata;
      thrift::deserialize(
          &metadata, std::string_view(bytes.data() + footerOffset, footerLen));
      auto& keyValues = metadata.key_value_metadata().ensure();
      for (const auto& [key, value] : entries) {
        thrift::KeyValue kv;
        kv.key() = key;
        kv.value() = value;
        keyValues.push_back(std::move(kv));
      }
      folly::IOBufQueue queue;
      thrift::serialize(metadata, &queue);
      std::string newFooter;
      queue.appendToString(newFooter);
      bytes.resize(footerOffset);
      bytes.append(newFooter);
      const auto newFooterLen = static_cast<uint32_t>(newFooter.size());
      bytes.append(
          reinterpret_cast<const char*>(&newFooterLen), sizeof(uint32_t));
      bytes.append("PAR1", 4);
    }
    auto out = std::make_unique<dwio::common::MemorySink>(
        bytes.size(), dwio::common::FileSink::Options{.pool = leafPool_.get()});
    dwio::common::DataBuffer<char> buf(*leafPool_, bytes.size());
    std::memcpy(buf.data(), bytes.data(), bytes.size());
    out->write(std::move(buf));
    return out;
  }

  RowVectorPtr read(
      const dwio::common::MemorySink& sink,
      const RowTypePtr& type,
      std::optional<RebaseMode> datetimeMode = std::nullopt,
      std::optional<RebaseMode> int96Mode = std::nullopt,
      const std::string& timeZone = "UTC",
      TimestampPrecision precision = TimestampPrecision::kMicroseconds) {
    auto options = makeDefaultReaderOptions(makeScanSpec(type));
    auto parquetOptions = std::make_shared<ParquetReaderOptions>();
    parquetOptions->setDatetimeRebase(datetimeMode, int96Mode, timeZone);
    options.setFormatSpecificOptions(std::move(parquetOptions));
    auto reader = createReaderInMemory(sink, options);
    auto rowReaderOptions = makeRowReaderOpts(type);
    rowReaderOptions.setTimestampPrecision(precision);
    auto rowReader = reader->createRowReader(rowReaderOptions);
    VectorPtr result = BaseVector::create(type, 0, leafPool_.get());
    rowReader->next(1 << 20, result);
    return std::dynamic_pointer_cast<RowVector>(
        BaseVector::loadedVectorShared(result));
  }

  RowVectorPtr dayData(bool toJulian = false) {
    std::vector<int32_t> days;
    for (const auto& s : kDaySamples) {
      days.push_back(toJulian ? s.toJulian : s.days);
    }
    return makeRowVector({makeFlatVector<int32_t>(days, DATE())});
  }

  static std::vector<MicrosSample> samplesOf(const std::string& zone) {
    std::vector<MicrosSample> result;
    for (const auto& s : kMicrosSamples) {
      if (zone == s.zone) {
        result.push_back(s);
      }
    }
    return result;
  }
};

TEST_F(ParquetRebaseTest, writeDates) {
  const auto input = dayData();
  std::vector<int32_t> julian;
  for (const auto& s : kDaySamples) {
    julian.push_back(s.toJulian);
  }

  auto* legacy = write(input, writerOptions(RebaseMode::kLegacy));
  assertEqualVectors(
      makeRowVector({makeFlatVector<int32_t>(julian, DATE())}),
      read(*legacy, input->rowType()));

  auto* corrected = write(input, writerOptions(RebaseMode::kCorrected));
  assertEqualVectors(input, read(*corrected, input->rowType()));

  auto* unset = write(input, ParquetWriterOptions{});
  assertEqualVectors(input, read(*unset, input->rowType()));
}

TEST_F(ParquetRebaseTest, writeDatesException) {
  auto modern = makeRowVector({makeFlatVector<int32_t>(
      {kLastSwitchGregorianDay, 0, 19'000, 2'932'896}, DATE())});
  auto* sink = write(modern, writerOptions(RebaseMode::kException));
  assertEqualVectors(modern, read(*sink, modern->rowType()));

  auto ancient = makeRowVector(
      {makeFlatVector<int32_t>({0, kLastSwitchGregorianDay - 1}, DATE())});
  VELOX_ASSERT_THROW(
      write(ancient, writerOptions(RebaseMode::kException)),
      "WRITE_ANCIENT_DATETIME");

  auto withNull = makeRowVector({makeNullableFlatVector<int32_t>(
      {std::nullopt, 5, std::nullopt}, DATE())});
  EXPECT_NO_THROW(write(withNull, writerOptions(RebaseMode::kException)));
}

TEST_F(ParquetRebaseTest, writeNestedDates) {
  auto dates = makeFlatVector<int32_t>(
      {-719'162, -718'464, 0, -700'000, -141'438, -141'427}, DATE());
  auto rowDates = makeFlatVector<int32_t>({-719'162, 0, -141'438}, DATE());
  auto array = makeArrayVector({0, 2, 4}, dates);
  auto keys = makeFlatVector<int32_t>({1, 2, 3, 4, 5, 6});
  auto map = makeMapVector({0, 2, 4}, keys, dates);
  auto row = makeRowVector({"d"}, {rowDates});
  auto input = makeRowVector({"a", "m", "r"}, {array, map, row});

  auto* legacy = write(input, writerOptions(RebaseMode::kLegacy));
  auto stored = read(*legacy, input->rowType());

  auto rebased = [&](const VectorPtr& vec) {
    auto* flat = vec->as<FlatVector<int32_t>>();
    std::vector<int32_t> out;
    for (auto i = 0; i < flat->size(); ++i) {
      out.push_back(rebaseGregorianToJulianDays(flat->valueAt(i)));
    }
    return makeFlatVector<int32_t>(out, DATE());
  };
  auto expectedDates = rebased(dates);
  auto expected = makeRowVector(
      {"a", "m", "r"},
      {makeArrayVector({0, 2, 4}, expectedDates),
       makeMapVector({0, 2, 4}, keys, expectedDates),
       makeRowVector({"d"}, {rebased(rowDates)})});
  assertEqualVectors(expected, stored);

  auto marked = withFooterMetadata(
      *legacy,
      {{"org.apache.spark.version", "3.5.0"},
       {"org.apache.spark.legacyDateTime", ""}});
  assertEqualVectors(
      input,
      read(
          *marked,
          input->rowType(),
          RebaseMode::kException,
          RebaseMode::kException));
}

TEST_F(ParquetRebaseTest, writeTimestamps) {
  for (const std::string zone :
       {"UTC", "America/Los_Angeles", "Asia/Shanghai", "Europe/Moscow"}) {
    const auto samples = samplesOf(zone);
    if (samples.empty()) {
      continue;
    }
    std::vector<Timestamp> input;
    std::vector<Timestamp> toJulian;
    for (const auto& s : samples) {
      input.push_back(Timestamp::fromMicros(s.micros));
      toJulian.push_back(Timestamp::fromMicros(s.toJulian));
    }
    auto data = makeRowVector({makeFlatVector<Timestamp>(input)});
    auto expected = makeRowVector({makeFlatVector<Timestamp>(toJulian)});

    for (bool int96 : {false, true}) {
      SCOPED_TRACE(fmt::format("{} int96={}", zone, int96));
      auto* legacy =
          write(data, writerOptions(RebaseMode::kLegacy, zone, int96));
      assertEqualVectors(expected, read(*legacy, data->rowType()));

      auto* corrected =
          write(data, writerOptions(RebaseMode::kCorrected, zone, int96));
      assertEqualVectors(data, read(*corrected, data->rowType()));
    }
  }
}

TEST_F(ParquetRebaseTest, writeTimestampsException) {
  auto ancient = makeRowVector({makeFlatVector<Timestamp>(
      {Timestamp::fromMicros(0),
       Timestamp::fromMicros(-2'208'988'800'000'001LL)})});
  for (bool int96 : {false, true}) {
    VELOX_ASSERT_THROW(
        write(ancient, writerOptions(RebaseMode::kException, "UTC", int96)),
        "WRITE_ANCIENT_DATETIME");
  }
  auto modern = makeRowVector({makeFlatVector<Timestamp>(
      {Timestamp::fromMicros(0),
       Timestamp::fromMicros(-2'208'988'800'000'000LL)})});
  auto* sink = write(modern, writerOptions(RebaseMode::kException));
  assertEqualVectors(modern, read(*sink, modern->rowType()));
}

TEST_F(ParquetRebaseTest, readDecidesPerFile) {
  const auto input = dayData();
  const auto type = input->rowType();
  auto* baseSink = write(input, ParquetWriterOptions{});

  std::vector<int32_t> gregorian;
  for (const auto& s : kDaySamples) {
    gregorian.push_back(s.toGregorian);
  }
  const auto legacyResult =
      makeRowVector({makeFlatVector<int32_t>(gregorian, DATE())});

  struct FooterCase {
    std::map<std::string, std::string> entries;
    std::optional<RebaseMode> decides;
  };
  const std::vector<FooterCase> footers = {
      {{}, std::nullopt},
      {{{"org.apache.spark.version", "2.4.5"}}, RebaseMode::kLegacy},
      {{{"org.apache.spark.version", "3.0.0"}}, RebaseMode::kCorrected},
      {{{"org.apache.spark.version", "3.5.0"}}, RebaseMode::kCorrected},
      {{{"org.apache.spark.version", "3.5.0"},
        {"org.apache.spark.legacyDateTime", ""}},
       RebaseMode::kLegacy},
      {{{"org.apache.spark.legacyDateTime", ""}}, std::nullopt},
      {{{"org.apache.spark.version", "3.5.0"},
        {"org.apache.spark.legacyINT96", ""}},
       RebaseMode::kCorrected},
  };

  for (const auto& footer : footers) {
    auto sink = withFooterMetadata(*baseSink, footer.entries);
    for (auto session :
         {RebaseMode::kLegacy,
          RebaseMode::kCorrected,
          RebaseMode::kException}) {
      const auto mode = footer.decides.value_or(session);
      if (mode == RebaseMode::kLegacy) {
        assertEqualVectors(legacyResult, read(*sink, type, session, session));
      } else if (mode == RebaseMode::kCorrected) {
        assertEqualVectors(input, read(*sink, type, session, session));
      } else {
        VELOX_ASSERT_THROW(
            read(*sink, type, session, session), "READ_ANCIENT_DATETIME");
      }
    }
    assertEqualVectors(input, read(*sink, type));
  }
}

TEST_F(ParquetRebaseTest, readTimestamps) {
  const auto samples = samplesOf("America/Los_Angeles");
  ASSERT_FALSE(samples.empty());
  std::vector<Timestamp> stored;
  std::vector<Timestamp> expected;
  for (const auto& s : samples) {
    stored.push_back(Timestamp::fromMicros(s.micros));
    expected.push_back(Timestamp::fromMicros(s.toGregorian));
  }
  auto data = makeRowVector({makeFlatVector<Timestamp>(stored)});
  auto result = makeRowVector({makeFlatVector<Timestamp>(expected)});

  for (bool int96 : {false, true}) {
    auto* sink =
        write(data, writerOptions(RebaseMode::kCorrected, "UTC", int96));
    assertEqualVectors(
        result,
        read(
            *sink,
            data->rowType(),
            RebaseMode::kLegacy,
            RebaseMode::kLegacy,
            "America/Los_Angeles"));
    assertEqualVectors(
        data,
        read(
            *sink,
            data->rowType(),
            RebaseMode::kCorrected,
            RebaseMode::kCorrected,
            "America/Los_Angeles"));
  }

  auto* baseSink = write(data, writerOptions(RebaseMode::kCorrected));
  auto marked = withFooterMetadata(
      *baseSink,
      {{"org.apache.spark.version", "3.5.0"},
       {"org.apache.spark.legacyDateTime", ""},
       {"org.apache.spark.timeZone", "America/Los_Angeles"}});
  assertEqualVectors(
      result,
      read(
          *marked,
          data->rowType(),
          RebaseMode::kCorrected,
          RebaseMode::kCorrected,
          "Asia/Shanghai"));
}

TEST_F(ParquetRebaseTest, writePreservesNanosAndSkipsTimestampNtz) {
  {
    const Timestamp modern(1'700'000'000, 123'456'789);
    const Timestamp ancient(-5'364'662'400, 987'654'321);
    auto data = makeRowVector({makeFlatVector<Timestamp>({modern, ancient})});
    auto options = writerOptions(
        RebaseMode::kLegacy, "America/Los_Angeles", /*int96=*/false);
    options.parquetWriteTimestampUnit = TimestampPrecision::kNanoseconds;
    auto* sink = write(data, options);
    assertEqualVectors(
        data,
        read(
            *sink,
            data->rowType(),
            RebaseMode::kLegacy,
            RebaseMode::kLegacy,
            "America/Los_Angeles",
            TimestampPrecision::kNanoseconds));
  }

  {
    const Timestamp ancient = Timestamp::fromMicros(-14'831'769'600'000'000LL);
    auto data = makeRowVector({makeFlatVector<Timestamp>({ancient})});
    for (auto mode : {RebaseMode::kLegacy, RebaseMode::kException}) {
      ParquetWriterOptions options;
      options.datetimeRebaseMode = mode;
      options.rebaseTimeZone = "UTC";
      options.parquetWriteTimestampUnit = TimestampPrecision::kMicroseconds;
      options.parquetWriteTimestampTimeZone = std::nullopt;
      auto* sink = write(data, options);
      assertEqualVectors(data, read(*sink, data->rowType()));
      assertEqualVectors(
          data,
          read(
              *sink,
              data->rowType(),
              RebaseMode::kLegacy,
              RebaseMode::kLegacy,
              "UTC"));
      assertEqualVectors(
          data,
          read(
              *sink,
              data->rowType(),
              RebaseMode::kException,
              RebaseMode::kException,
              "UTC"));
    }
  }
}

TEST_F(ParquetRebaseTest, filterOnlyColumnThrowsInExceptionMode) {
  auto data = makeRowVector(
      {"n", "d", "t"},
      {makeFlatVector<int64_t>({1, 2}),
       makeFlatVector<int32_t>({kLastSwitchJulianDay - 1, 0}, DATE()),
       makeFlatVector<Timestamp>(
           {Timestamp::fromMicros(kLastSwitchJulianMicros - 1),
            Timestamp::fromMicros(0)})});
  auto* sink = write(data, writerOptions(RebaseMode::kCorrected));

  auto scanWithFilterOnly = [&](const std::string& filterCol,
                                std::shared_ptr<common::Filter> filter) {
    auto outputType = ROW({"n"}, {BIGINT()});
    auto scanSpec = std::make_shared<common::ScanSpec>("root");
    scanSpec->addField("n", 0);
    scanSpec->getOrCreateChild(filterCol)->setFilter(std::move(filter));
    auto options = makeDefaultReaderOptions(std::move(scanSpec));
    auto parquetOptions = std::make_shared<ParquetReaderOptions>();
    parquetOptions->setDatetimeRebase(
        RebaseMode::kException, RebaseMode::kException, "UTC");
    options.setFormatSpecificOptions(std::move(parquetOptions));
    auto reader = createReaderInMemory(*sink, options);
    auto rowReaderOptions = makeRowReaderOpts(data->rowType());
    rowReaderOptions.setTimestampPrecision(TimestampPrecision::kMicroseconds);
    auto rowReader = reader->createRowReader(rowReaderOptions);
    VectorPtr result = BaseVector::create(outputType, 0, leafPool_.get());
    rowReader->next(16, result);
  };

  VELOX_ASSERT_THROW(
      scanWithFilterOnly("d", std::make_shared<common::IsNotNull>()),
      "READ_ANCIENT_DATETIME");
  VELOX_ASSERT_THROW(
      scanWithFilterOnly(
          "d", std::make_shared<common::BigintRange>(0, 100, false)),
      "READ_ANCIENT_DATETIME");
  VELOX_ASSERT_THROW(
      scanWithFilterOnly("t", std::make_shared<common::IsNotNull>()),
      "READ_ANCIENT_DATETIME");
  VELOX_ASSERT_THROW(
      scanWithFilterOnly(
          "t",
          std::make_shared<common::TimestampRange>(
              Timestamp::fromMicros(0), Timestamp::fromMicros(100), false)),
      "READ_ANCIENT_DATETIME");
}

TEST_F(ParquetRebaseTest, writeIgnoresNullContainersAndUnreferencedElements) {
  // Ancient date inside a NULL struct row must not trigger kException.
  auto structDates =
      makeFlatVector<int32_t>({kLastSwitchGregorianDay - 1, 0}, DATE());
  auto rowNulls = allocateNulls(2, leafPool_.get());
  bits::setNull(rowNulls->asMutable<uint64_t>(), 0, true);
  auto nullStruct = std::make_shared<RowVector>(
      leafPool_.get(),
      ROW({"d"}, {DATE()}),
      rowNulls,
      2,
      std::vector<VectorPtr>{structDates});

  // Ancient date in an unreferenced array element (size == 0 for row 0) must
  // not trigger kException.
  auto arrayDates =
      makeFlatVector<int32_t>({kLastSwitchGregorianDay - 1, 0}, DATE());
  auto offsets = allocateIndices(2, leafPool_.get());
  auto sizes = allocateIndices(2, leafPool_.get());
  offsets->asMutable<vector_size_t>()[0] = 0;
  sizes->asMutable<vector_size_t>()[0] = 0;
  offsets->asMutable<vector_size_t>()[1] = 1;
  sizes->asMutable<vector_size_t>()[1] = 1;
  auto slicedArray = std::make_shared<ArrayVector>(
      leafPool_.get(), ARRAY(DATE()), nullptr, 2, offsets, sizes, arrayDates);

  auto input = makeRowVector({"r", "a"}, {nullStruct, slicedArray});
  EXPECT_NO_THROW(write(input, writerOptions(RebaseMode::kException)));
}

} // namespace
