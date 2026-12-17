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

#pragma once

#include <cuda_runtime.h> // @manual
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>

#include "velox/common/file/File.h"
#include "velox/common/testutil/TempFilePath.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/type/DecimalUtil.h"

DECLARE_int32(wave_max_reader_batch_rows);
DECLARE_int32(wave_reader_rows_per_tb);

namespace facebook::velox::wave::test {

using facebook::velox::exec::test::assertEqualResults;
using facebook::velox::exec::test::AssertQueryBuilder;
using facebook::velox::exec::test::HiveConnectorTestBase;
using facebook::velox::exec::test::kHiveConnectorId;
using facebook::velox::exec::test::MaterializedRow;
using facebook::velox::exec::test::MaterializedRowMultiset;
using facebook::velox::exec::test::PlanBuilder;
using facebook::velox::exec::test::PushdownConfig;
namespace nimble = facebook::nimble;
using nimble::CompressionType;
using nimble::EncodingLayout;
using nimble::EncodingType;

// Shape of the values of a column. Each favors a different encoding.
enum class Distribution {
  kRandom,
  kNarrow,
  kFewDistinct,
  kRuns,
  kMainlyConstant,
  kConstant,
  kAscending,
};

inline std::string_view distributionName(Distribution distribution) {
  switch (distribution) {
    case Distribution::kRandom:
      return "random";
    case Distribution::kNarrow:
      return "narrow";
    case Distribution::kFewDistinct:
      return "fewDistinct";
    case Distribution::kRuns:
      return "runs";
    case Distribution::kMainlyConstant:
      return "mainlyConstant";
    case Distribution::kConstant:
      return "constant";
    case Distribution::kAscending:
      return "ascending";
  }
  VELOX_UNREACHABLE();
}

inline EncodingLayout leaf(EncodingType type) {
  return EncodingLayout{type, {}, CompressionType::Uncompressed};
}

inline std::string layoutName(const std::optional<EncodingLayout>& layout) {
  if (!layout.has_value()) {
    return "auto";
  }
  std::string name{nimble::toString(layout->encodingType())};
  if (layout->childrenCount() == 0) {
    return name;
  }
  std::vector<std::string> children;
  children.reserve(layout->childrenCount());
  for (uint8_t i = 0; i < layout->childrenCount(); ++i) {
    children.push_back(layoutName(layout->child(i)));
  }
  return fmt::format("{}({})", name, fmt::join(children, ", "));
}

// How the nulls of a column are placed. Each favors a different encoding of
// nulls, e.g. RLE or bit-packed runs of Parquet definition levels.
enum class NullPattern {
  // Each row is null with the null ratio.
  kRandom,
  // Runs of up to 300 rows that are all null or all not null.
  kRuns,
  // Every n-th row is null, or every n-th row is not null.
  kPeriodic,
};

inline std::string_view nullPatternName(NullPattern pattern) {
  switch (pattern) {
    case NullPattern::kRandom:
      return "random";
    case NullPattern::kRuns:
      return "runs";
    case NullPattern::kPeriodic:
      return "periodic";
  }
  VELOX_UNREACHABLE();
}

// One generated column or nested field: its values for all its rows and the
// layout a scalar is written with. A scalar has values, a struct has a field
// per child, an array has its elements and a map its keys and values as
// children. The rows of the children of an array or map are its elements.
struct ColumnSpec {
  // Top level column name, or the path of a field of a struct, e.g. "c1.f0",
  // which is the same in SQL and in a Subfield.
  std::string name;
  // Type of the column or field.
  TypePtr type;
  // How the values of a scalar are drawn.
  Distribution distribution{Distribution::kRandom};
  // Fraction of the rows that are null.
  double nullRatio{0};
  // Where the null rows fall.
  NullPattern nullPattern{NullPattern::kRandom};
  // Nimble encoding a scalar is written with. Unset lets the writer choose.
  std::optional<EncodingLayout> layout;
  // True for each null row.
  std::vector<bool> nulls;
  // Values of a boolean, integer, decimal or timestamp scalar, one per row.
  std::vector<int64_t> integers;
  // Values of a REAL or DOUBLE scalar, one per row.
  std::vector<double> doubles;
  // Values of a VARCHAR scalar, one per row.
  std::vector<std::string> strings;
  // Fields of a struct, the elements of an array or the keys and values of a
  // map.
  std::vector<ColumnSpec> children;
  // Index of the first element of each row of an array or map and the end of
  // the last row. A null row has no elements.
  std::vector<int32_t> offsets;
  // True for a MAP of INTEGER keys written as a flat map. It is read as a
  // struct of 'selectedKeys'. DuckDB gets a struct of 'keyPool'.
  bool isFlatMap{false};
  // The distinct keys of an INTEGER keyed map.
  std::vector<int32_t> keyPool;
  // The keys of a flat map that the scan reads, in the order of the struct.
  // A key may be absent from the file.
  std::vector<int32_t> selectedKeys;
};

// How one iteration writes and reads its file.
struct FileSpec {
  std::vector<ColumnSpec> columns;
  std::vector<int32_t> chunkSizes;
  // Nimble: chunks per stripe and compression of the file.
  int32_t chunksPerStripe{1};
  CompressionType compression{CompressionType::Uncompressed};
  int32_t batchRows{5'000};
  int32_t rowsPerTb{1'024};
  std::vector<std::string> projection;
  // SQL text of the filters, for DuckDB and the description.
  std::vector<std::string> filters;
  // The same filters with the name of their column, for the scan.
  std::vector<std::pair<std::string, common::FilterPtr>> scanFilters;
  // Number of IS NULL and IS NOT NULL filters on structs.
  int32_t numStructNullFilters{0};
  // The structs and flat maps that the scan returns whole, by name. Their
  // fields are not separate output columns.
  std::set<std::string> wholeStructs;
  // Number of filters on columns with an RLE layout, which test each run once.
  int32_t numRunFilters{0};
  // Number of filters on columns with a Delta or DeltaBlock layout.
  int32_t numDeltaFilters{0};
};

// Options of a fuzzer run, from the flags of the format's test.
struct ScanFuzzerConfig {
  // Seed of the first iteration. Iteration i uses seed + i. 0 picks a random
  // seed.
  int64_t seed{1};
  int32_t iterations{30};
  // Generate VARCHAR columns besides numeric ones.
  bool strings{true};
  // Generate struct, array, map and, if the format has them, flat map
  // columns besides scalar ones.
  bool nested{true};
  // If set, copies the file of each failing iteration to this directory.
  std::string keepDir;
  // Print the description of every iteration, not only of failures.
  bool verbose{false};
};

// Writes files with random data, scans them on the GPU with random
// projections and filters and compares the results with DuckDB. A subclass
// per file format writes the files and chooses the format's options: Nimble
// encodings, chunks and stripes, or Parquet row groups, pages, dictionaries
// and compression.
class ScanFuzzer : public HiveConnectorTestBase {
 protected:
  explicit ScanFuzzer(ScanFuzzerConfig config) : config_(std::move(config)) {}

  // Registers the GPU split reader of the format.
  virtual void registerFormat() = 0;

  // Name of the format in reports, e.g. "Nimble".
  virtual std::string formatName() const = 0;

  // File name extension of the format, e.g. "nimble".
  virtual std::string fileExtension() const = 0;

  // Returns the layout that a scalar column of 'type' with values of
  // 'distribution' is written with, nullopt to let the writer choose.
  virtual std::optional<EncodingLayout> randomLayout(
      const TypePtr& /*type*/,
      Distribution /*distribution*/) {
    return std::nullopt;
  }

  // True if the format writes maps of integer keys as flat maps.
  virtual bool supportsFlatMaps() const {
    return false;
  }

  // Returns the scalar types besides the integer, floating point and VARCHAR
  // ones that the format has for a value under 'numRepeated' arrays or maps.
  virtual std::vector<TypePtr> extraScalarTypes(int32_t /*numRepeated*/) const {
    return {};
  }

  // Chooses the file level options of the format for 'file'.
  virtual void randomizeFormat(FileSpec& file) = 0;

  // Describes the file level options of 'file' in one line.
  virtual std::string describeFormat(const FileSpec& file) const = 0;

  // Writes 'chunks', the rows of 'file', and returns the split of the file.
  // Adds the file to 'files_'.
  virtual std::shared_ptr<connector::ConnectorSplit> writeFile(
      const FileSpec& file,
      const std::vector<RowVectorPtr>& chunks) = 0;

  // Prints counts of the format, e.g. how many column chunks the GPU decoded
  // from the pages, after the summary of runFuzz().
  virtual void printFormatStats() const {}

  // Runs the iterations of 'config_' and reports failures and counts.
  void runFuzz() {
    const int64_t firstSeed =
        config_.seed != 0 ? config_.seed : std::random_device()();
    for (auto i = 0; i < config_.iterations; ++i) {
      const auto seed = firstSeed + i;
      auto failure = runIteration(seed);
      if (!failure.empty()) {
        ADD_FAILURE() << failure;
        if (!config_.keepDir.empty()) {
          std::filesystem::copy_file(
              files_.back()->getPath(),
              fmt::format(
                  "{}/{}_fuzzer_{}.{}",
                  config_.keepDir,
                  fileExtension(),
                  seed,
                  fileExtension()),
              std::filesystem::copy_options::overwrite_existing);
        }
      }
    }
    std::cout << fmt::format(
                     "{} fuzzer: {} iterations from seed {}, {} writer "
                     "rejects, {} plan errors, {} read errors, {} wrong "
                     "results, {} DuckDB errors, {} struct null filters, {} "
                     "run filters, {} delta filters, {} whole structs",
                     formatName(),
                     config_.iterations,
                     firstSeed,
                     numWriterRejects_,
                     numPlanErrors_,
                     numReadErrors_,
                     numMismatches_,
                     numDuckDbErrors_,
                     numStructNullFilters_,
                     numRunFilters_,
                     numDeltaFilters_,
                     numWholeStructs_)
              << std::endl;
    std::cout << fmt::format(
                     "{} fuzzer GPU: {} scans launched {} kernels, {} scans "
                     "launched none",
                     formatName(),
                     numScans_,
                     numKernelLaunches_,
                     numScansWithoutLaunches_)
              << std::endl;
    EXPECT_GT(numKernelLaunches_, 0) << "The scans did not run on the GPU";
    printFormatStats();
    for (const auto& [encoding, count] : layoutCounts_) {
      std::cout << "  layout " << encoding << " x" << count << std::endl;
    }
    for (const auto& [message, count] : failures_) {
      std::cout << "  failure x" << count << ": " << message << std::endl;
    }
    for (const auto& [message, count] : writerRejects_) {
      std::cout << "  writer reject x" << count << ": " << message << std::endl;
    }
  }

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
    wave::WaveHiveDataSource::registerConnector();
    registerFormat();
  }

  int64_t randomInt(int64_t min, int64_t max) {
    return std::uniform_int_distribution<int64_t>(min, max)(rng_);
  }

  bool coin(double probability) {
    return std::uniform_real_distribution<double>(0, 1)(rng_) < probability;
  }

  template <typename T>
  const T& pick(const std::vector<T>& values) {
    return values[randomInt(0, values.size() - 1)];
  }

  static bool isInteger(const TypePtr& type) {
    return type->isTinyint() || type->isSmallint() || type->isInteger() ||
        type->isBigint();
  }

  // True for the types whose values are made from 'ColumnSpec::integers':
  // integers, short decimals, long decimals with longDecimal() and timestamps
  // of milliseconds.
  static bool isIntegerBased(const TypePtr& type) {
    return isInteger(type) || type->isHugeint() || type->isTimestamp();
  }

  // Returns the long decimal value of integer 'value' of 'type'. The values
  // are increasing with 'value' and use the bits above 64.
  static int128_t longDecimal(const TypePtr& type, int64_t value) {
    const auto precision = getDecimalPrecisionScale(*type).first;
    int128_t multiplier = 1;
    for (auto i = 19; i < precision; ++i) {
      multiplier *= 10;
    }
    return static_cast<int128_t>(value) * multiplier +
        ((value % multiplier) + multiplier) % multiplier;
  }

  // Returns the SQL text of integer 'value' of an integer based 'type'.
  static std::string integerLiteral(const TypePtr& type, int64_t value) {
    if (type->isTimestamp()) {
      return fmt::format("epoch_ms({})", value);
    }
    if (type->isDecimal()) {
      const auto [precision, scale] = getDecimalPrecisionScale(*type);
      return fmt::format(
          "CAST('{}' AS DECIMAL({}, {}))",
          DecimalUtil::toString(
              type->isHugeint() ? longDecimal(type, value) : value, type),
          precision,
          scale);
    }
    return fmt::format("{}", value);
  }

  static std::pair<int64_t, int64_t> integerRange(const TypePtr& type) {
    if (type->isShortDecimal()) {
      const auto precision = getDecimalPrecisionScale(*type).first;
      int64_t max = 1;
      for (auto i = 0; i < precision; ++i) {
        max *= 10;
      }
      return {-(max - 1), max - 1};
    }
    if (type->isTimestamp()) {
      // About 285 years around 1970, which nanoseconds since the epoch in
      // 64 bits can hold.
      return {-9'000'000'000'000, 9'000'000'000'000};
    }
    switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::BOOLEAN:
        return {0, 1};
      case TypeKind::TINYINT:
        return {INT8_MIN, INT8_MAX};
      case TypeKind::SMALLINT:
        return {INT16_MIN, INT16_MAX};
      case TypeKind::INTEGER:
        return {INT32_MIN, INT32_MAX};
      default:
        return {INT64_MIN, INT64_MAX};
    }
  }

  // Returns a value of 'column' for a row, as an int64_t to be cast to the
  // column type. 'state' carries the current value of runs.
  int64_t randomInteger(const ColumnSpec& column, int64_t row, int64_t& state) {
    auto [min, max] = integerRange(column.type);
    switch (column.distribution) {
      case Distribution::kRandom:
        return coin(0.02) ? (coin(0.5) ? min : max) : randomInt(min, max);
      case Distribution::kNarrow: {
        const int64_t typeBits = isInteger(column.type)
            ? static_cast<int64_t>(column.type->cppSizeInBytes() * 8)
            : 64;
        const auto width = std::min<int64_t>(state & 63, typeBits - 2);
        return (state >> 6) + randomInt(0, (1LL << width) - 1);
      }
      case Distribution::kFewDistinct:
      case Distribution::kRuns:
      case Distribution::kMainlyConstant:
      case Distribution::kConstant:
        return 0;
      case Distribution::kAscending:
        return min / 2 + row * 3;
    }
    VELOX_UNREACHABLE();
  }

  // Sets the nulls of 'numRows' rows of 'column' with its null ratio and
  // pattern.
  void makeNulls(ColumnSpec& column, int32_t numRows) {
    column.nulls.assign(numRows, false);
    if (column.nullRatio == 0) {
      return;
    }
    switch (column.nullPattern) {
      case NullPattern::kRandom:
        for (auto row = 0; row < numRows; ++row) {
          column.nulls[row] = coin(column.nullRatio);
        }
        break;
      case NullPattern::kRuns:
        for (int32_t row = 0; row < numRows;) {
          const bool isNull = coin(column.nullRatio);
          const auto end = std::min<int32_t>(
              numRows, row + static_cast<int32_t>(randomInt(1, 300)));
          for (; row < end; ++row) {
            column.nulls[row] = isNull;
          }
        }
        break;
      case NullPattern::kPeriodic: {
        // Every 'period'th row is null, or every 'period'th row is not null.
        const auto period = randomInt(2, 9);
        const bool sparse = column.nullRatio < 0.5;
        for (auto row = 0; row < numRows; ++row) {
          column.nulls[row] = (row % period == 0) == sparse;
        }
        break;
      }
    }
  }

  // Fills the values and nulls of 'column' for 'numRows' rows.
  void makeValues(ColumnSpec& column, int32_t numRows) {
    makeNulls(column, numRows);
    // A pool of values for the distributions that repeat values.
    std::vector<int64_t> pool;
    auto [min, max] = integerRange(column.type);
    const auto poolSize = column.distribution == Distribution::kFewDistinct
        ? randomInt(1, 50)
        : 1'000;
    pool.reserve(poolSize);
    for (auto i = 0; i < poolSize; ++i) {
      pool.push_back(coin(0.5) ? randomInt(min, max) : randomInt(-100, 100));
    }
    int64_t narrowState = randomInt(0, 40) | (randomInt(-1'000, 1'000) << 6);
    if (column.type->isTinyint() || column.type->isSmallint()) {
      narrowState = randomInt(0, 6);
    }
    const int64_t constant = pool[0];
    int64_t runValue = pick(pool);
    int64_t runLeft = 0;
    std::vector<int64_t> integers(numRows);
    for (auto row = 0; row < numRows; ++row) {
      switch (column.distribution) {
        case Distribution::kFewDistinct:
          integers[row] = pick(pool);
          break;
        case Distribution::kRuns:
          if (runLeft-- <= 0) {
            runValue = pick(pool);
            runLeft = randomInt(1, 300);
          }
          integers[row] = runValue;
          break;
        case Distribution::kMainlyConstant:
          integers[row] = coin(0.95) ? constant : pick(pool);
          break;
        case Distribution::kConstant:
          integers[row] = constant;
          break;
        case Distribution::kRandom:
        case Distribution::kNarrow:
        case Distribution::kAscending:
          integers[row] = randomInteger(column, row, narrowState);
      }
      integers[row] = std::clamp(integers[row], min, max);
    }
    if (isIntegerBased(column.type) || column.type->isBoolean()) {
      column.integers = std::move(integers);
    } else if (column.type->isVarchar()) {
      // Gives each distinct integer one string, so that the strings repeat
      // like the integers.
      std::map<int64_t, std::string> strings;
      for (auto value : integers) {
        auto it = strings.find(value);
        if (it == strings.end()) {
          std::string string = fmt::format("s{}", value);
          const auto length = randomInt(0, 30);
          for (auto i = 0; i < length; ++i) {
            string.push_back(static_cast<char>('a' + randomInt(0, 25)));
          }
          // Some values are the empty string.
          if (randomInt(0, 19) == 0) {
            string.clear();
          }
          it = strings.emplace(value, std::move(string)).first;
        }
        column.strings.push_back(it->second);
      }
    } else {
      for (auto value : integers) {
        column.doubles.push_back(
            column.distribution == Distribution::kRandom
                ? static_cast<double>(value) / 1e9
                : static_cast<double>(value) / 4);
      }
      if (column.type->isReal()) {
        for (auto& value : column.doubles) {
          value = static_cast<float>(value);
        }
      }
      // NaN is greater than all other values in filters.
      if (coin(0.2)) {
        for (auto& value : column.doubles) {
          if (coin(0.05)) {
            value = std::numeric_limits<double>::quiet_NaN();
          }
        }
      }
    }
  }

  // Returns the scalar types of a value under 'numRepeated' arrays or maps.
  std::vector<TypePtr> scalarTypes(int32_t numRepeated) const {
    std::vector<TypePtr> types = {
        BOOLEAN(),
        TINYINT(),
        SMALLINT(),
        INTEGER(),
        BIGINT(),
        REAL(),
        DOUBLE(),
    };
    if (config_.strings) {
      types.push_back(VARCHAR());
    }
    for (auto& type : extraScalarTypes(numRepeated)) {
      types.push_back(std::move(type));
    }
    return types;
  }

  // Returns the type of a field of a struct or the elements of an array at
  // nesting 'depth'. Below depth 3 all are scalars, and below depth 2 all but
  // structs that are not in an array, so that there are structs of structs of
  // structs. DuckDB fails to load arrays of structs of structs of strings.
  // There are no maps below an array, which the DuckDB test runner does not
  // support.
  TypePtr randomNestedType(int32_t depth, bool allowMap, int32_t numRepeated) {
    const auto choice = randomInt(0, 9);
    if (depth >= 3 || choice < 6 || (choice == 9 && !allowMap) ||
        (depth >= 2 && (choice >= 8 || numRepeated > 0))) {
      return pick(scalarTypes(numRepeated));
    }
    if (choice < 8) {
      return randomRowType(depth + 1, allowMap, numRepeated);
    }
    if (choice < 9) {
      return ARRAY(
          randomNestedType(depth + 1, /*allowMap=*/false, numRepeated + 1));
    }
    return MAP(INTEGER(), pick(scalarTypes(numRepeated + 1)));
  }

  TypePtr randomRowType(int32_t depth, bool allowMap, int32_t numRepeated) {
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    const auto numFields = randomInt(1, 4);
    for (auto i = 0; i < numFields; ++i) {
      names.push_back(fmt::format("f{}", i));
      types.push_back(randomNestedType(depth, allowMap, numRepeated));
    }
    return ROW(std::move(names), std::move(types));
  }

  // Returns the type of a top level column and sets 'isFlatMap' if it is a
  // map to write as a flat map.
  TypePtr randomColumnType(bool& isFlatMap) {
    isFlatMap = false;
    if (!config_.nested || coin(0.7)) {
      return pick(scalarTypes(0));
    }
    switch (randomInt(0, 3)) {
      case 0:
        return randomRowType(1, /*allowMap=*/true, 0);
      case 1:
        return ARRAY(randomNestedType(1, /*allowMap=*/false, 1));
      case 2:
        // The DuckDB test runner supports only maps of scalars.
        return MAP(
            coin(0.5) ? TypePtr(INTEGER()) : TypePtr(VARCHAR()),
            pick(scalarTypes(1)));
      default:
        isFlatMap = supportsFlatMaps();
        return MAP(INTEGER(), pick(scalarTypes(1)));
    }
  }

  // Fills 'column' with 'numRows' rows of its type: values and a layout for a
  // scalar and children for a struct, array or map.
  void makeColumn(ColumnSpec& column, int32_t numRows) {
    column.nullRatio =
        coin(0.5) ? 0 : pick(std::vector<double>{0.01, 0.1, 0.5, 0.99, 1});
    column.nullPattern = pick(kNullPatterns);
    if (column.type->isPrimitiveType()) {
      column.distribution = pick(kDistributions);
      column.layout = randomLayout(column.type, column.distribution);
      makeValues(column, numRows);
      return;
    }
    makeNulls(column, numRows);
    if (column.type->isRow()) {
      const auto& row = column.type->asRow();
      for (auto i = 0; i < row.size(); ++i) {
        auto& child = column.children.emplace_back();
        child.name = fmt::format("{}.{}", column.name, row.nameOf(i));
        child.type = row.childAt(i);
        makeColumn(child, numRows);
      }
      return;
    }
    const auto maxSize = randomInt(0, column.type->isArray() ? 5 : 8);
    if (column.type->isMap()) {
      // Keys of a map are distinct in a row.
      std::set<int32_t> keys;
      const auto numKeys = randomInt(1, 8);
      while (keys.size() < numKeys) {
        keys.insert(static_cast<int32_t>(randomInt(0, 100)));
      }
      column.keyPool.assign(keys.begin(), keys.end());
    }
    column.offsets.push_back(0);
    for (auto row = 0; row < numRows; ++row) {
      auto size =
          static_cast<int32_t>(column.nulls[row] ? 0 : randomInt(0, maxSize));
      if (column.type->isMap()) {
        size = std::min(size, static_cast<int32_t>(column.keyPool.size()));
      }
      column.offsets.push_back(column.offsets.back() + size);
    }
    const int32_t numElements = column.offsets.back();
    if (column.type->isArray()) {
      auto& elements = column.children.emplace_back();
      elements.name = column.name + "[]";
      elements.type = column.type->childAt(0);
      makeColumn(elements, numElements);
      return;
    }
    auto& keys = column.children.emplace_back();
    keys.name = column.name + "[key]";
    keys.type = column.type->childAt(0);
    keys.distribution = Distribution::kRandom;
    keys.layout = randomLayout(keys.type, keys.distribution);
    keys.nulls.resize(numElements, false);
    std::vector<int32_t> shuffled = column.keyPool;
    for (auto row = 0; row < numRows; ++row) {
      std::shuffle(shuffled.begin(), shuffled.end(), rng_);
      for (auto i = column.offsets[row]; i < column.offsets[row + 1]; ++i) {
        const auto key = shuffled[i - column.offsets[row]];
        if (keys.type->isVarchar()) {
          keys.strings.push_back(fmt::format("k{}", key));
        } else {
          keys.integers.push_back(key);
        }
      }
    }
    auto& values = column.children.emplace_back();
    values.name = column.name + "[value]";
    values.type = column.type->childAt(1);
    makeColumn(values, numElements);
  }

  // Adds the scalars and structs of 'column' that may have a filter: those
  // that are not inside an array or map.
  static void addFilterTargets(
      const ColumnSpec& column,
      std::vector<const ColumnSpec*>& targets) {
    if (column.type->isPrimitiveType()) {
      targets.push_back(&column);
    } else if (column.type->isRow()) {
      targets.push_back(&column);
      for (const auto& child : column.children) {
        addFilterTargets(child, targets);
      }
    }
  }

  FileSpec randomFile() {
    FileSpec file;
    const auto numChunks = randomInt(1, 8);
    for (auto i = 0; i < numChunks; ++i) {
      file.chunkSizes.push_back(
          static_cast<int32_t>(
              coin(0.2) ? randomInt(1, 50) : randomInt(100, 6'000)));
    }
    const int32_t numRows =
        std::accumulate(file.chunkSizes.begin(), file.chunkSizes.end(), 0);
    randomizeFormat(file);
    file.rowsPerTb = 1'024 * (1 << randomInt(0, 2));
    file.batchRows = file.rowsPerTb * static_cast<int32_t>(randomInt(1, 10));

    const auto numColumns = randomInt(1, 8);
    for (auto i = 0; i < numColumns; ++i) {
      auto& column = file.columns.emplace_back();
      column.name = fmt::format("c{}", i);
      column.type = randomColumnType(column.isFlatMap);
      makeColumn(column, numRows);
      if (column.isFlatMap) {
        // Reads some keys of the map, sometimes one that is not in the file.
        for (auto key : column.keyPool) {
          if (coin(0.6)) {
            column.selectedKeys.push_back(key);
          }
        }
        if (column.selectedKeys.empty() || coin(0.1)) {
          column.selectedKeys.push_back(1'000);
        }
        std::shuffle(
            column.selectedKeys.begin(), column.selectedKeys.end(), rng_);
      }
    }

    for (const auto& column : file.columns) {
      if (file.projection.empty() || coin(0.7)) {
        file.projection.push_back(column.name);
      }
    }
    std::vector<const ColumnSpec*> targets;
    for (const auto& column : file.columns) {
      addFilterTargets(column, targets);
    }
    std::vector<const ColumnSpec*> structs;
    std::copy_if(
        targets.begin(),
        targets.end(),
        std::back_inserter(structs),
        [](const auto* target) { return target->type->isRow(); });
    const auto numFilters = targets.empty() ? 0 : randomInt(0, 3);
    // The structs that have an IS NULL or IS NOT NULL filter.
    std::set<std::string> nullFilteredStructs;
    for (auto i = 0; i < numFilters; ++i) {
      // Structs are a small part of the targets. They get a third of the
      // filters when there are any.
      const auto& column =
          !structs.empty() && coin(0.33) ? *pick(structs) : *pick(targets);
      if (std::any_of(
              file.scanFilters.begin(),
              file.scanFilters.end(),
              [&](const auto& filter) {
                return filter.first == column.name;
              })) {
        continue;
      }
      if (column.type->isRow()) {
        const bool isNull = coin(0.5);
        file.scanFilters.emplace_back(
            column.name,
            isNull ? common::FilterPtr(std::make_shared<common::IsNull>())
                   : common::FilterPtr(std::make_shared<common::IsNotNull>()));
        file.filters.push_back(
            fmt::format("{} is {}null", column.name, isNull ? "" : "not "));
        ++file.numStructNullFilters;
        nullFilteredStructs.insert(column.name);
        continue;
      }
      auto [filter, sql] = randomFilter(column);
      if (filter == nullptr) {
        continue;
      }
      if (column.layout.has_value()) {
        const auto encoding = column.layout->encodingType();
        file.numRunFilters += encoding == EncodingType::RLE;
        file.numDeltaFilters += encoding == EncodingType::Delta ||
            encoding == EncodingType::DeltaBlock;
      }
      file.scanFilters.emplace_back(column.name, std::move(filter));
      file.filters.push_back(std::move(sql));
    }
    for (const auto& column : file.columns) {
      if (std::find(
              file.projection.begin(), file.projection.end(), column.name) !=
          file.projection.end()) {
        pickWholeStructs(column, nullFilteredStructs, file.wholeStructs);
      }
    }
    return file;
  }

  // True if 'column' or a struct in it is in 'nullFilteredStructs'.
  static bool hasStructNullFilter(
      const ColumnSpec& column,
      const std::set<std::string>& nullFilteredStructs) {
    if (nullFilteredStructs.count(column.name) != 0) {
      return true;
    }
    if (!column.type->isRow()) {
      return false;
    }
    return std::any_of(
        column.children.begin(), column.children.end(), [&](const auto& child) {
          return hasStructNullFilter(child, nullFilteredStructs);
        });
  }

  static bool containsMap(const TypePtr& type) {
    if (type->isMap()) {
      return true;
    }
    for (auto i = 0; i < type->size(); ++i) {
      if (containsMap(type->childAt(i))) {
        return true;
      }
    }
    return false;
  }

  // Adds to 'wholeStructs' some flat maps and structs of 'column' that are not
  // inside an array or map, for the scan to return whole. The reader does not
  // return a struct whole if it or a struct in it has an IS NULL or IS NOT
  // NULL filter. The DuckDB test runner does not return maps in structs.
  void pickWholeStructs(
      const ColumnSpec& column,
      const std::set<std::string>& nullFilteredStructs,
      std::set<std::string>& wholeStructs) {
    if (column.isFlatMap) {
      if (coin(0.4)) {
        wholeStructs.insert(column.name);
      }
      return;
    }
    if (!column.type->isRow()) {
      return;
    }
    if (!hasStructNullFilter(column, nullFilteredStructs) &&
        !containsMap(column.type) && coin(0.4)) {
      wholeStructs.insert(column.name);
      return;
    }
    for (const auto& child : column.children) {
      pickWholeStructs(child, nullFilteredStructs, wholeStructs);
    }
  }

  // Returns the SQL text of a value of row 'row' of 'column'.
  static std::string literal(const ColumnSpec& column, int32_t row) {
    if (column.type->isBoolean()) {
      return column.integers[row] != 0 ? "true" : "false";
    }
    if (isIntegerBased(column.type)) {
      return integerLiteral(column.type, column.integers[row]);
    }
    if (column.type->isVarchar()) {
      return fmt::format("'{}'", column.strings[row]);
    }
    if (column.type->isReal()) {
      return fmt::format("CAST({} AS REAL)", column.doubles[row]);
    }
    return fmt::format("{}", column.doubles[row]);
  }

  // Returns a range filter on 'column' with the bounds at rows 'lower' and
  // 'upper'. A row of -1 leaves that side unbounded. Returns nullptr if an
  // exclusive integer bound has no value beyond it, e.g. c < INT64_MIN, since
  // the filter then matches no row and the inclusive bound would overflow.
  static common::FilterPtr makeRange(
      const ColumnSpec& column,
      int32_t lower,
      bool lowerExclusive,
      int32_t upper,
      bool upperExclusive,
      bool nullAllowed) {
    if (isInteger(column.type)) {
      int64_t low = lower < 0 ? INT64_MIN : column.integers[lower];
      int64_t high = upper < 0 ? INT64_MAX : column.integers[upper];
      if (lowerExclusive) {
        if (low == INT64_MAX) {
          return nullptr;
        }
        ++low;
      }
      if (upperExclusive) {
        if (high == INT64_MIN) {
          return nullptr;
        }
        --high;
      }
      return std::make_shared<common::BigintRange>(low, high, nullAllowed);
    }
    if (column.type->isHugeint() || column.type->isTimestamp()) {
      // The bounds of an unbounded side are the limits of the values.
      const auto [min, max] = integerRange(column.type);
      if ((lowerExclusive && column.integers[lower] == max) ||
          (upperExclusive && column.integers[upper] == min)) {
        return nullptr;
      }
      const int64_t low = lower < 0 ? min
          : lowerExclusive          ? column.integers[lower] + 1
                                    : column.integers[lower];
      const int64_t high = upper < 0 ? max
          : upperExclusive           ? column.integers[upper] - 1
                                     : column.integers[upper];
      if (column.type->isTimestamp()) {
        return std::make_shared<common::TimestampRange>(
            Timestamp::fromMillis(low),
            Timestamp::fromMillis(high),
            nullAllowed);
      }
      return std::make_shared<common::HugeintRange>(
          longDecimal(column.type, low),
          longDecimal(column.type, high),
          nullAllowed);
    }
    if (column.type->isVarchar()) {
      return std::make_shared<common::BytesRange>(
          lower < 0 ? std::string() : std::string(column.strings[lower]),
          lower < 0,
          lowerExclusive,
          upper < 0 ? std::string() : std::string(column.strings[upper]),
          upper < 0,
          upperExclusive,
          nullAllowed);
    }
    const double low = lower < 0 ? 0 : column.doubles[lower];
    const double high = upper < 0 ? 0 : column.doubles[upper];
    if (column.type->isReal()) {
      return std::make_shared<common::FloatRange>(
          static_cast<float>(low),
          lower < 0,
          lowerExclusive,
          static_cast<float>(high),
          upper < 0,
          upperExclusive,
          nullAllowed);
    }
    return std::make_shared<common::DoubleRange>(
        low,
        lower < 0,
        lowerExclusive,
        high,
        upper < 0,
        upperExclusive,
        nullAllowed);
  }

  // Returns true if the value at row 'left' of 'column' is less than or equal
  // to the value at row 'right'.
  static bool
  lessOrEqual(const ColumnSpec& column, int32_t left, int32_t right) {
    if (isIntegerBased(column.type)) {
      return column.integers[left] <= column.integers[right];
    }
    if (column.type->isVarchar()) {
      return column.strings[left] <= column.strings[right];
    }
    return column.doubles[left] <= column.doubles[right];
  }

  // Returns an IN filter on an integer or VARCHAR 'column' with the values at
  // 'rows', or a NOT IN filter if 'negated' is true.
  static common::FilterPtr makeIn(
      const ColumnSpec& column,
      const std::vector<int32_t>& rows,
      bool negated,
      bool nullAllowed) {
    if (column.type->isVarchar()) {
      std::vector<std::string> strings;
      strings.reserve(rows.size());
      for (auto row : rows) {
        strings.push_back(column.strings[row]);
      }
      if (negated) {
        return std::make_shared<common::NegatedBytesValues>(
            strings, nullAllowed);
      }
      return std::make_shared<common::BytesValues>(strings, nullAllowed);
    }
    std::vector<int64_t> integers;
    integers.reserve(rows.size());
    for (auto row : rows) {
      integers.push_back(column.integers[row]);
    }
    std::sort(integers.begin(), integers.end());
    integers.erase(
        std::unique(integers.begin(), integers.end()), integers.end());
    // Makes a bitmask for a small range and a hash table otherwise. One value
    // or a run of consecutive values is a range.
    return negated ? common::createNegatedBigintValues(integers, nullAllowed)
                   : common::createBigintValues(integers, nullAllowed);
  }

  // Returns true if row 'row' of a REAL or DOUBLE 'column' is NaN.
  static bool isNan(const ColumnSpec& column, int32_t row) {
    return !column.doubles.empty() && std::isnan(column.doubles[row]);
  }

  // Returns 'filter' and 'sql', or no filter if 'filter' is nullptr.
  static std::pair<common::FilterPtr, std::string> orSkip(
      common::FilterPtr filter,
      std::string sql) {
    if (filter == nullptr) {
      return {nullptr, ""};
    }
    return {std::move(filter), std::move(sql)};
  }

  // Returns a filter on 'column' with constants taken from its values and the
  // same filter in SQL.
  std::pair<common::FilterPtr, std::string> randomFilter(
      const ColumnSpec& column) {
    const auto numRows = static_cast<int32_t>(column.nulls.size());
    const auto& name = column.name;
    const auto choice = randomInt(0, 9);
    if (choice == 0) {
      return {
          std::make_shared<common::IsNull>(), fmt::format("{} is null", name)};
    }
    if (choice == 1) {
      return {
          std::make_shared<common::IsNotNull>(),
          fmt::format("{} is not null", name)};
    }
    const bool nullAllowed = coin(0.2);
    auto withNulls = [&](std::string sql) {
      return nullAllowed ? fmt::format("({} OR {} is null)", sql, name) : sql;
    };
    const auto row = static_cast<int32_t>(randomInt(0, numRows - 1));
    const auto value = literal(column, row);
    if (column.type->isBoolean()) {
      return {
          std::make_shared<common::BoolValue>(
              column.integers[row] != 0, nullAllowed),
          withNulls(fmt::format("{} = {}", name, value))};
    }
    // A bound of a filter is not NaN. The filter is skipped. Rows for other
    // bounds below are checked the same way.
    if (isNan(column, row)) {
      return {nullptr, ""};
    }
    switch (choice) {
      case 2:
        return orSkip(
            makeRange(column, -1, false, row, true, nullAllowed),
            withNulls(fmt::format("{} < {}", name, value)));
      case 3:
        return {
            makeRange(column, row, false, -1, false, nullAllowed),
            withNulls(fmt::format("{} >= {}", name, value))};
      case 4:
        return {
            makeRange(column, row, false, row, false, nullAllowed),
            withNulls(fmt::format("{} = {}", name, value))};
      case 5:
      case 6: {
        if (!isInteger(column.type) && !column.type->isVarchar()) {
          return orSkip(
              makeRange(column, row, true, -1, false, nullAllowed),
              withNulls(fmt::format("{} > {}", name, value)));
        }
        const bool negated = choice == 6;
        // Lists of different sizes from values of different spread get a
        // bitmap or a hash table.
        std::vector<int32_t> rows = {row};
        const auto numValues = randomInt(1, 20);
        for (auto i = 0; i < numValues; ++i) {
          rows.push_back(static_cast<int32_t>(randomInt(0, numRows - 1)));
        }
        std::vector<std::string> literals;
        literals.reserve(rows.size());
        for (auto valueRow : rows) {
          literals.push_back(literal(column, valueRow));
        }
        return {
            makeIn(column, rows, negated, nullAllowed),
            withNulls(
                fmt::format(
                    "{} {} ({})",
                    name,
                    negated ? "not in" : "in",
                    fmt::join(literals, ", ")))};
      }
      case 7: {
        if (column.type->isVarchar()) {
          int32_t low = row;
          auto high = static_cast<int32_t>(randomInt(0, numRows - 1));
          if (!lessOrEqual(column, low, high)) {
            std::swap(low, high);
          }
          return {
              std::make_shared<common::NegatedBytesRange>(
                  column.strings[low],
                  false,
                  false,
                  column.strings[high],
                  false,
                  false,
                  nullAllowed),
              withNulls(
                  fmt::format(
                      "not ({} between {} and {})",
                      name,
                      literal(column, low),
                      literal(column, high)))};
        }
        if (!isInteger(column.type)) {
          return {
              makeRange(column, row, false, row, false, nullAllowed),
              withNulls(fmt::format("{} = {}", name, value))};
        }
        int64_t low = column.integers[row];
        int64_t high = column.integers[randomInt(0, numRows - 1)];
        if (low > high) {
          std::swap(low, high);
        }
        return {
            std::make_shared<common::NegatedBigintRange>(
                low, high, nullAllowed),
            withNulls(
                fmt::format(
                    "not ({} between {} and {})",
                    name,
                    integerLiteral(column.type, low),
                    integerLiteral(column.type, high)))};
      }
      default: {
        int32_t low = row;
        auto high = static_cast<int32_t>(randomInt(0, numRows - 1));
        if (isNan(column, high)) {
          return {nullptr, ""};
        }
        if (!lessOrEqual(column, low, high)) {
          std::swap(low, high);
        }
        return {
            makeRange(column, low, false, high, false, nullAllowed),
            withNulls(
                fmt::format(
                    "{} between {} and {}",
                    name,
                    literal(column, low),
                    literal(column, high)))};
      }
    }
  }

  template <typename T>
  VectorPtr
  makeChunkColumn(const ColumnSpec& column, int32_t first, int32_t size) {
    return makeFlatVector<T>(
        size,
        [&](auto row) {
          if constexpr (std::is_same_v<T, StringView>) {
            return StringView(column.strings[first + row]);
          } else if constexpr (std::is_floating_point_v<T>) {
            return static_cast<T>(column.doubles[first + row]);
          } else if constexpr (std::is_same_v<T, int128_t>) {
            return longDecimal(column.type, column.integers[first + row]);
          } else if constexpr (std::is_same_v<T, Timestamp>) {
            return Timestamp::fromMillis(column.integers[first + row]);
          } else {
            return static_cast<T>(column.integers[first + row]);
          }
        },
        [&](auto row) { return column.nulls[first + row]; },
        column.type);
  }

  // Returns rows [first, first + size) of a scalar 'column'.
  VectorPtr
  makeScalarVector(const ColumnSpec& column, int32_t first, int32_t size) {
    switch (column.type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::BOOLEAN:
        return makeChunkColumn<bool>(column, first, size);
      case TypeKind::TINYINT:
        return makeChunkColumn<int8_t>(column, first, size);
      case TypeKind::SMALLINT:
        return makeChunkColumn<int16_t>(column, first, size);
      case TypeKind::INTEGER:
        return makeChunkColumn<int32_t>(column, first, size);
      case TypeKind::BIGINT:
        return makeChunkColumn<int64_t>(column, first, size);
      case TypeKind::HUGEINT:
        return makeChunkColumn<int128_t>(column, first, size);
      case TypeKind::TIMESTAMP:
        return makeChunkColumn<Timestamp>(column, first, size);
      case TypeKind::REAL:
        return makeChunkColumn<float>(column, first, size);
      case TypeKind::DOUBLE:
        return makeChunkColumn<double>(column, first, size);
      case TypeKind::VARCHAR:
        return makeChunkColumn<StringView>(column, first, size);
      default:
        VELOX_UNREACHABLE();
    }
  }

  // Returns rows [first, first + size) of 'column'. If 'forDuckDb', a flat
  // map is a struct with a field k<key> per key of its 'keyPool', which is
  // null in the rows without the key.
  VectorPtr makeVector(
      const ColumnSpec& column,
      int32_t first,
      int32_t size,
      bool forDuckDb) {
    if (column.type->isPrimitiveType()) {
      return makeScalarVector(column, first, size);
    }
    auto isNullAt = [&](vector_size_t row) {
      return column.nulls[first + row];
    };
    if (column.type->isRow()) {
      std::vector<VectorPtr> fields;
      fields.reserve(column.children.size());
      for (const auto& child : column.children) {
        fields.push_back(makeVector(child, first, size, forDuckDb));
      }
      return makeRowVector(column.type->asRow().names(), fields, isNullAt);
    }
    if (size == 0) {
      // VectorMaker cannot make an empty array or map.
      return BaseVector::create(column.type, 0, pool_.get());
    }
    const int32_t firstElement = column.offsets[first];
    const int32_t numElements = column.offsets[first + size] - firstElement;
    std::vector<vector_size_t> offsets;
    std::vector<vector_size_t> nulls;
    for (auto row = 0; row < size; ++row) {
      offsets.push_back(column.offsets[first + row] - firstElement);
      if (column.nulls[first + row]) {
        nulls.push_back(row);
      }
    }
    if (column.type->isArray()) {
      return makeArrayVector(
          offsets,
          makeVector(column.children[0], firstElement, numElements, forDuckDb),
          nulls);
    }
    auto values =
        makeVector(column.children[1], firstElement, numElements, forDuckDb);
    if (!forDuckDb || !column.isFlatMap) {
      return makeMapVector(
          offsets,
          makeVector(column.children[0], firstElement, numElements, forDuckDb),
          values,
          nulls);
    }
    const auto& keys = column.children[0].integers;
    std::vector<std::string> names;
    std::vector<VectorPtr> fields;
    for (auto key : column.keyPool) {
      // DuckDB does not quote the field names of its table.
      names.push_back(fmt::format("k{}", key));
      auto field = BaseVector::create(values->type(), size, pool_.get());
      for (auto row = 0; row < size; ++row) {
        field->setNull(row, true);
        for (auto i = column.offsets[first + row];
             i < column.offsets[first + row + 1];
             ++i) {
          if (keys[i] == key) {
            field->copy(values.get(), row, i - firstElement, 1);
          }
        }
      }
      fields.push_back(std::move(field));
    }
    return makeRowVector(names, fields, isNullAt);
  }

  // Returns the chunks of 'file'. If 'forDuckDb', flat maps are structs. See
  // makeVector().
  std::vector<RowVectorPtr> makeChunks(const FileSpec& file, bool forDuckDb) {
    std::vector<std::string> names;
    names.reserve(file.columns.size());
    for (const auto& column : file.columns) {
      names.push_back(column.name);
    }
    std::vector<RowVectorPtr> chunks;
    int32_t first = 0;
    for (auto size : file.chunkSizes) {
      std::vector<VectorPtr> children;
      children.reserve(file.columns.size());
      for (const auto& column : file.columns) {
        children.push_back(makeVector(column, first, size, forDuckDb));
      }
      chunks.push_back(makeRowVector(names, children));
      first += size;
    }
    return chunks;
  }

  // Returns the type the scan reads 'column' as. A flat map is a struct of
  // its selected keys.
  static TypePtr scanType(const ColumnSpec& column) {
    if (!column.isFlatMap) {
      return column.type;
    }
    std::vector<std::string> names;
    names.reserve(column.selectedKeys.size());
    for (auto key : column.selectedKeys) {
      names.push_back(std::to_string(key));
    }
    return ROW(std::move(names), column.type->childAt(1));
  }

  // An output column of the plan: its expression over the scan, the same in
  // DuckDB SQL, and its type.
  struct Projection {
    std::string expr;
    std::string sql;
    TypePtr type;
  };

  // Adds the output columns of 'column', whose expression is 'expr' and SQL
  // 'sql'. A struct or flat map in 'wholeStructs' is one output column.
  // Another struct is its fields and another flat map the fields of its
  // selected keys. DuckDB has a flat map as a struct of all its keys. See
  // makeVector().
  static void addProjections(
      const ColumnSpec& column,
      const std::string& expr,
      const std::string& sql,
      const std::set<std::string>& wholeStructs,
      std::vector<Projection>& projections) {
    const std::string parent = expr.find('.') == std::string::npos
        ? std::string(expr)
        : fmt::format("({})", expr);
    if (wholeStructs.count(column.name) != 0) {
      if (!column.isFlatMap) {
        projections.push_back({expr, sql, column.type});
        return;
      }
      const auto& valueType = column.type->childAt(1);
      std::vector<std::string> fields;
      for (auto key : column.selectedKeys) {
        const bool inFile =
            std::find(column.keyPool.begin(), column.keyPool.end(), key) !=
            column.keyPool.end();
        fields.push_back(
            fmt::format(
                "\"{}\" := {}",
                key,
                inFile
                    ? fmt::format("{}.k{}", sql, key)
                    : fmt::format("CAST(NULL AS {})", valueType->toString())));
      }
      projections.push_back(
          {expr,
           fmt::format(
               "CASE WHEN {} IS NULL THEN NULL ELSE struct_pack({}) END",
               sql,
               fmt::join(fields, ", ")),
           scanType(column)});
      return;
    }
    if (column.isFlatMap) {
      const auto& valueType = column.type->childAt(1);
      for (auto key : column.selectedKeys) {
        const bool inFile =
            std::find(column.keyPool.begin(), column.keyPool.end(), key) !=
            column.keyPool.end();
        projections.push_back(
            {fmt::format("{}.\"{}\"", parent, key),
             inFile ? fmt::format("{}.k{}", sql, key)
                    : fmt::format("CAST(NULL AS {})", valueType->toString()),
             valueType});
      }
    } else if (column.type->isRow()) {
      const auto& row = column.type->asRow();
      for (auto i = 0; i < row.size(); ++i) {
        addProjections(
            column.children[i],
            fmt::format("{}.{}", parent, row.nameOf(i)),
            fmt::format("{}.{}", sql, row.nameOf(i)),
            wholeStructs,
            projections);
      }
    } else {
      projections.push_back({expr, sql, column.type});
    }
  }

  static void
  describeColumn(const ColumnSpec& column, int32_t indent, std::string& out) {
    if (column.type->isPrimitiveType()) {
      out += fmt::format(
          "{:{}}{} {} {} nulls {} {} layout {}\n",
          "",
          indent,
          column.name,
          column.type->toString(),
          distributionName(column.distribution),
          column.nullRatio,
          nullPatternName(column.nullPattern),
          layoutName(column.layout));
      return;
    }
    out += fmt::format(
        "{:{}}{} {} nulls {} {}{}\n",
        "",
        indent,
        column.name,
        column.type->toString(),
        column.nullRatio,
        nullPatternName(column.nullPattern),
        column.isFlatMap ? fmt::format(
                               " flat map, keys {}, reads keys {}",
                               fmt::join(column.keyPool, " "),
                               fmt::join(column.selectedKeys, " "))
                         : "");
    for (const auto& child : column.children) {
      describeColumn(child, indent + 2, out);
    }
  }

  std::string describe(const FileSpec& file) const {
    std::string out = fmt::format(
        "  chunks {}, {}, batch rows {}, rows per TB {}\n",
        fmt::join(file.chunkSizes, " "),
        describeFormat(file),
        file.batchRows,
        file.rowsPerTb);
    for (const auto& column : file.columns) {
      describeColumn(column, 2, out);
    }
    out += fmt::format(
        "  SELECT {} FROM tmp{}{}\n",
        fmt::join(file.projection, ", "),
        file.filters.empty() ? "" : " WHERE ",
        fmt::join(file.filters, " AND "));
    if (!file.wholeStructs.empty()) {
      out += fmt::format(
          "  whole structs: {}\n", fmt::join(file.wholeStructs, ", "));
    }
    return out;
  }

  // Describes the rows that only DuckDB returns and the rows that only the
  // scan returns, at most 5 of each.
  static std::string differences(
      const MaterializedRowMultiset& expected,
      const RowVectorPtr& actual,
      const RowTypePtr& type) {
    MaterializedRowMultiset actualRows;
    for (auto row = 0; row < actual->size(); ++row) {
      MaterializedRow values;
      for (auto column = 0; column < actual->childrenSize(); ++column) {
        values.push_back(actual->childAt(column)->variantAt(row));
      }
      actualRows.insert(std::move(values));
    }
    std::vector<MaterializedRow> missing;
    std::set_difference(
        expected.begin(),
        expected.end(),
        actualRows.begin(),
        actualRows.end(),
        std::back_inserter(missing));
    std::vector<MaterializedRow> extra;
    std::set_difference(
        actualRows.begin(),
        actualRows.end(),
        expected.begin(),
        expected.end(),
        std::back_inserter(extra));
    auto print = [&](const MaterializedRow& row) {
      std::vector<std::string> values;
      values.reserve(row.size());
      for (auto i = 0; i < row.size(); ++i) {
        values.push_back(row[i].toJson(type->childAt(i)));
      }
      return fmt::format("({})", fmt::join(values, ", "));
    };
    std::string out = fmt::format(
        "  expected {} rows, got {}: {} missing, {} extra\n",
        expected.size(),
        actual->size(),
        missing.size(),
        extra.size());
    for (auto i = 0; i < std::min<size_t>(5, missing.size()); ++i) {
      out += "    missing " + print(missing[i]) + "\n";
    }
    for (auto i = 0; i < std::min<size_t>(5, extra.size()); ++i) {
      out += "    extra " + print(extra[i]) + "\n";
    }
    return out;
  }

  // Counts the failure of 'kind' by its message and returns its report.
  std::string failure(
      int64_t seed,
      std::string_view kind,
      const std::exception& error,
      const std::string& description) {
    const auto* veloxError = dynamic_cast<const VeloxException*>(&error);
    const std::string message = veloxError != nullptr
        ? std::string(veloxError->message())
        : std::string(error.what());
    ++failures_[fmt::format("{}: {}", kind, message.substr(0, 160))];
    return fmt::format(
        "Seed {}: {}: {}\n{}", seed, kind, error.what(), description);
  }

  // Counts the encoding of the layout of 'column' and its descendants. A
  // missing layout counts as "writer".
  void countLayouts(const ColumnSpec& column) {
    if (column.type->isPrimitiveType()) {
      ++layoutCounts_
          [column.layout.has_value()
               ? std::string(nimble::toString(column.layout->encodingType()))
               : "writer"];
    }
    for (const auto& child : column.children) {
      countLayouts(child);
    }
  }

  // Runs one iteration. Returns an empty string on success, else the failure
  // with the description of the file.
  std::string runIteration(int64_t seed) {
    rng_.seed(seed);
    auto file = randomFile();
    numStructNullFilters_ += file.numStructNullFilters;
    numWholeStructs_ += static_cast<int32_t>(file.wholeStructs.size());
    numRunFilters_ += file.numRunFilters;
    numDeltaFilters_ += file.numDeltaFilters;
    for (const auto& column : file.columns) {
      countLayouts(column);
    }
    const auto description = describe(file);
    if (config_.verbose) {
      std::cout << "Seed " << seed << ":\n" << description << std::flush;
    }
    auto chunks = makeChunks(file, /*forDuckDb=*/false);
    std::shared_ptr<connector::ConnectorSplit> split;
    try {
      split = writeFile(file, chunks);
    } catch (const std::exception& e) {
      // The writer rejects some layouts for the data, e.g. Constant for
      // varying values. These are not reader failures.
      ++numWriterRejects_;
      ++writerRejects_[std::string(e.what()).substr(0, 200)];
      return "";
    }
    try {
      createDuckDbTable(makeChunks(file, /*forDuckDb=*/true));
    } catch (const std::exception& e) {
      ++numDuckDbErrors_;
      return failure(seed, "DuckDB error", e, description);
    }
    FLAGS_wave_max_reader_batch_rows = file.batchRows;
    FLAGS_wave_reader_rows_per_tb = file.rowsPerTb;

    std::vector<TypePtr> scanTypes;
    std::vector<Projection> projections;
    for (const auto& name : file.projection) {
      for (const auto& column : file.columns) {
        if (column.name == name) {
          scanTypes.push_back(scanType(column));
          addProjections(
              column, column.name, column.name, file.wholeStructs, projections);
        }
      }
    }
    auto dataType = asRowType(chunks[0]->type());
    auto scanOutputType =
        ROW(std::vector<std::string>(file.projection), std::move(scanTypes));
    std::vector<std::string> exprs;
    std::vector<std::string> names;
    std::vector<std::string> selects;
    std::vector<TypePtr> types;
    for (auto i = 0; i < projections.size(); ++i) {
      names.push_back(fmt::format("p{}", i));
      exprs.push_back(fmt::format("{} AS {}", projections[i].expr, names[i]));
      selects.push_back(projections[i].sql);
      types.push_back(projections[i].type);
    }
    auto outputType = ROW(std::move(names), std::move(types));
    PushdownConfig pushdown;
    for (const auto& [name, filter] : file.scanFilters) {
      pushdown.subfieldFiltersMap[common::Subfield(name)] = filter;
    }
    core::PlanNodePtr plan;
    try {
      plan = PlanBuilder(pool_.get())
                 .tableScanWithPushDown(scanOutputType, pushdown, dataType)
                 .project(exprs)
                 .planNode();
    } catch (const std::exception& e) {
      ++numPlanErrors_;
      return failure(seed, "plan error", e, description);
    }
    const auto sql = fmt::format(
        "SELECT {} FROM tmp{}{}",
        fmt::join(selects, ", "),
        file.filters.empty() ? "" : " WHERE ",
        fmt::join(file.filters, " AND "));
    RowVectorPtr actual;
    const auto numLaunchesBefore = wave::CompiledModule::numLaunches();
    try {
      actual = AssertQueryBuilder(plan).split(split).copyResults(pool_.get());
    } catch (const std::exception& e) {
      ++numReadErrors_;
      return failure(seed, "read error", e, description);
    }
    const auto numLaunches =
        wave::CompiledModule::numLaunches() - numLaunchesBefore;
    ++numScans_;
    numKernelLaunches_ += numLaunches;
    numScansWithoutLaunches_ += numLaunches == 0;
    MaterializedRowMultiset expected;
    try {
      expected = duckDbQueryRunner_.execute(sql, outputType);
    } catch (const std::exception& e) {
      ++numDuckDbErrors_;
      return failure(seed, "DuckDB error", e, description);
    }
    if (!assertEqualResults(expected, outputType, {actual})) {
      ++numMismatches_;
      ++failures_["wrong result"];
      return fmt::format(
          "Seed {}: wrong result\n{}{}",
          seed,
          description,
          differences(expected, actual, outputType));
    }
    return "";
  }

  static inline const std::vector<NullPattern> kNullPatterns = {
      NullPattern::kRandom,
      NullPattern::kRuns,
      NullPattern::kPeriodic,
  };

  static inline const std::vector<Distribution> kDistributions = {
      Distribution::kRandom,
      Distribution::kNarrow,
      Distribution::kFewDistinct,
      Distribution::kRuns,
      Distribution::kMainlyConstant,
      Distribution::kConstant,
      Distribution::kAscending,
  };

  const ScanFuzzerConfig config_;
  // Source of all random choices, seeded by the seed of each iteration.
  std::mt19937_64 rng_;
  // The files written so far. The last is the file of the latest iteration.
  std::vector<std::shared_ptr<common::testutil::TempFilePath>> files_;
  // Number of files the writer rejected, e.g. for a layout that does not fit
  // the data. These are not reader failures.
  int32_t numWriterRejects_{0};
  // Number of writer rejects by error message.
  std::map<std::string, int32_t> writerRejects_;
  // Number of failures by kind and error message.
  std::map<std::string, int32_t> failures_;
  // Number of plans that failed to build, of scans that threw, and of scans
  // with a result different from DuckDB's.
  int32_t numPlanErrors_{0};
  int32_t numReadErrors_{0};
  int32_t numMismatches_{0};
  // Failures of DuckDB to load the data or run the query, which are test
  // harness limitations, not reader failures.
  int32_t numDuckDbErrors_{0};
  // Structs and flat maps that scans returned whole.
  int32_t numWholeStructs_{0};
  // Sums of the counts of the same names in the files. See FileSpec.
  int32_t numStructNullFilters_{0};
  int32_t numRunFilters_{0};
  int32_t numDeltaFilters_{0};
  // Number of GPU scans that returned a result, the GPU kernels they
  // launched, and the scans that launched none.
  int32_t numScans_{0};
  int64_t numKernelLaunches_{0};
  int32_t numScansWithoutLaunches_{0};
  // Number of scalar columns and fields by the encoding of their layout.
  std::map<std::string, int32_t> layoutCounts_;
};

} // namespace facebook::velox::wave::test
