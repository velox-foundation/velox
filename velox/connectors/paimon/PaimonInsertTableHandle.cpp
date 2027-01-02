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
#include "velox/connectors/paimon/PaimonInsertTableHandle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_set>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/String.h>

#include "velox/common/base/Exceptions.h"
#include "velox/connectors/paimon/PaimonJava.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"

namespace facebook::velox::connector::paimon {
namespace {

// Names of the fields of the serialized form.
constexpr const char* kRowKindColumnKey{"rowKindColumn"};

using Options = std::unordered_map<std::string, std::string>;

// Name of the Paimon types of the columns in the serialized form.
constexpr const char* kTypesKey{"types"};

// Returns the value of the option 'key', or nullptr if it is not set.
const std::string* findOption(const Options& options, const std::string& key) {
  const auto it = options.find(key);
  return it == options.end() ? nullptr : &it->second;
}

bool booleanOption(
    const Options& options,
    const std::string& key,
    bool defaultValue) {
  const auto* value = findOption(options, key);
  return value == nullptr ? defaultValue
                          : PaimonTableOptions::parseBoolean(key, *value);
}

std::string stringOption(
    const Options& options,
    const std::string& key,
    std::string_view defaultValue) {
  const auto* value = findOption(options, key);
  return value == nullptr ? std::string(defaultValue) : *value;
}

// Returns 'value' in lower case, as Paimon Java takes the names of formats and
// codecs in any capitalization.
std::string lowerAscii(std::string_view value) {
  std::string lower{value};
  folly::toLowerAscii(lower);
  return lower;
}

// Returns the format of data files that the 'file.format' option 'format'
// names, which Paimon Java takes in any capitalization.
dwio::common::FileFormat dataFileFormat(const std::string& format) {
  if (format == "parquet") {
    return dwio::common::FileFormat::PARQUET;
  }
  if (format == "nimble") {
    return dwio::common::FileFormat::NIMBLE;
  }
  VELOX_NYI("Paimon writes support only Parquet and Nimble files: {}", format);
}

// Fails if the 'file.format.per.level' option gives the files of a level
// another format than 'format', the 'file.format' option in lower case: writes
// give the files of all levels that format.
void checkFileFormatPerLevel(
    const Options& options,
    const std::string& format) {
  const auto* formatPerLevel =
      findOption(options, PaimonTableOptions::kFileFormatPerLevel);
  if (formatPerLevel == nullptr || formatPerLevel->empty()) {
    return;
  }
  for (const auto levelFormat :
       PaimonTableOptions::split(*formatPerLevel, ',')) {
    // The format follows the level and a colon.
    const auto levelFormatName =
        PaimonTableOptions::trim(levelFormat.substr(levelFormat.find(':') + 1));
    if (lowerAscii(levelFormatName) != format) {
      VELOX_NYI(
          "Paimon writes do not support a '{}' other than '{}' yet: {}",
          PaimonTableOptions::kFileFormatPerLevel,
          PaimonTableOptions::kFileFormat,
          *formatPerLevel);
    }
  }
}

// Returns the compression of Parquet files for 'codec', the value of the
// option 'key'. Paimon Java's Parquet writer takes parquet-mr's codec names in
// any capitalization. parquet-mr's LZ4 frames blocks as Hadoop does, and its
// LZ4_RAW does not. 'none' in lowercase is no codec name, but means no
// compression in the options for files of any format, such as
// 'file.compression'. 'parquet.compression' does not take it.
common::CompressionKind parquetCompressionKind(
    const std::string& key,
    const std::string& codec) {
  if (codec == kNoCompression &&
      key != PaimonTableOptions::kParquetCompression) {
    return common::CompressionKind_NONE;
  }
  const auto lower = lowerAscii(codec);
  if (lower == "uncompressed") {
    return common::CompressionKind_NONE;
  }
  if (lower == "snappy") {
    return common::CompressionKind_SNAPPY;
  }
  if (lower == "gzip") {
    return common::CompressionKind_GZIP;
  }
  if (lower == "zstd") {
    return common::CompressionKind_ZSTD;
  }
  if (lower == "lz4") {
    return common::CompressionKind_LZ4_HADOOP;
  }
  if (lower == "lz4_raw") {
    return common::CompressionKind_LZ4;
  }
  VELOX_USER_FAIL(
      "Paimon table option must be a Parquet compression codec: {}: {}",
      key,
      codec);
}

// Returns the extension of the data files of 'compression', the
// 'file.compression' option, as Paimon Java's
// DataFilePathFactory.compressFileExtension returns it from
// HadoopCompressionType, which takes the names in any capitalization. Returns
// nullopt for none.
std::optional<std::string> compressionExtension(
    const std::string& compression) {
  if (compression.empty()) {
    return std::nullopt;
  }
  auto lower = lowerAscii(compression);
  if (lower == kNoCompression) {
    return std::nullopt;
  }
  if (lower == "gzip") {
    return "gz";
  }
  if (lower == "bzip2") {
    return "bz2";
  }
  if (lower == "zstd") {
    return "zst";
  }
  if (lower == "deflate" || lower == "snappy" || lower == "lz4") {
    return lower;
  }
  // Paimon Java uses the name of a compression that Hadoop does not know.
  return compression;
}

using ColumnStatsMode = PaimonInsertTableHandle::WriteOptions::ColumnStatsMode;

// Returns the stats mode that 'value' of the option 'key' names, as Paimon
// Java's SimpleColStatsCollector.from() parses it: 'none', 'counts', 'full' or
// 'truncate(<length>)' in any capitalization, with a length of decimal digits
// greater than 0.
ColumnStatsMode parseStatsMode(
    const std::string& key,
    const std::string& value) {
  const auto mode = lowerAscii(value);
  if (mode == "none") {
    return {.kind = ColumnStatsMode::Kind::kNone};
  }
  if (mode == "counts") {
    return {.kind = ColumnStatsMode::Kind::kCounts};
  }
  if (mode == "full") {
    return {.kind = ColumnStatsMode::Kind::kFull};
  }
  constexpr std::string_view kTruncate{"truncate("};
  if (mode.starts_with(kTruncate) && mode.ends_with(')')) {
    const auto digits = std::string_view(mode).substr(
        kTruncate.size(), mode.size() - kTruncate.size() - 1);
    if (!digits.empty() && std::all_of(digits.begin(), digits.end(), isDigit)) {
      const auto length = PaimonTableOptions::parseInteger(key, digits);
      VELOX_USER_CHECK_GT(
          length,
          0,
          "Paimon table option must have a truncate length greater than 0: {}",
          key);
      return {
          .kind = ColumnStatsMode::Kind::kTruncate, .truncateLength = length};
    }
  }
  VELOX_USER_FAIL(
      "Paimon table option must be none, counts, full or truncate(<length>): {}",
      key);
}

// A column of a data file, which columnStatsModes() picks the stats mode of.
struct StatsColumn {
  std::string name;

  // Whether the column is a system column of the data files of primary-key
  // tables, _KEY_<column>, _SEQUENCE_NUMBER or _VALUE_KIND, or in thin mode,
  // whose data files leave out the _KEY_<column> columns, a key column of the
  // table, whose statistics are then the key statistics of the file. Paimon
  // Java's StatsCollectorFactories gives such a column 'truncate(128)' unless
  // its 'fields.<column>.stats-mode' option is set, without counting it
  // towards 'metadata.stats-keep-first-n-columns'.
  bool systemOrKey{false};
};

// Returns the stats mode of each of 'columns', in order, with the table options
// 'options', as Paimon Java's StatsCollectorFactories picks them: the
// 'fields.<column>.stats-mode' option of the column if set, or else
// 'truncate(128)' for a 'systemOrKey' column, or else 'none' after the first
// 'metadata.stats-keep-first-n-columns' columns that are not 'systemOrKey'
// unless that option is -1, or else the 'metadata.stats-mode' option, which
// defaults to 'truncate(16)'. Parses the table-wide options once, so unlike
// Paimon Java it fails on an invalid 'metadata.stats-mode' that no column
// takes.
std::vector<ColumnStatsMode> columnStatsModes(
    const std::vector<StatsColumn>& columns,
    const Options& options) {
  int32_t numFirstColumns{-1};
  if (const auto* value = findOption(
          options, PaimonTableOptions::kMetadataStatsKeepFirstNColumns)) {
    numFirstColumns = PaimonTableOptions::parseInteger(
        PaimonTableOptions::kMetadataStatsKeepFirstNColumns, *value);
  }
  const auto tableMode = parseStatsMode(
      PaimonTableOptions::kMetadataStatsMode,
      stringOption(
          options,
          PaimonTableOptions::kMetadataStatsMode,
          kDefaultMetadataStatsMode));
  std::vector<ColumnStatsMode> modes;
  modes.reserve(columns.size());
  int32_t numCountedColumns{0};
  for (const auto& column : columns) {
    const auto key = PaimonTableOptions::fieldStatsMode(column.name);
    if (const auto* value = findOption(options, key)) {
      modes.emplace_back(parseStatsMode(key, *value));
      ++numCountedColumns;
    } else if (column.systemOrKey) {
      modes.emplace_back(
          ColumnStatsMode{
              .kind = ColumnStatsMode::Kind::kTruncate,
              .truncateLength = kSystemOrKeyStatsTruncateLength});
    } else if (numFirstColumns >= 0 && numCountedColumns >= numFirstColumns) {
      modes.emplace_back(ColumnStatsMode{.kind = ColumnStatsMode::Kind::kNone});
      ++numCountedColumns;
    } else {
      modes.emplace_back(tableMode);
      ++numCountedColumns;
    }
  }
  return modes;
}

// Returns the stats mode of each column of 'rowType' with the table options
// 'options'. See WriteOptions::statsModes.
std::vector<ColumnStatsMode> statsModes(
    const RowType& rowType,
    const Options& options) {
  std::vector<StatsColumn> columns;
  columns.reserve(rowType.size());
  for (const auto& name : rowType.names()) {
    columns.emplace_back(StatsColumn{.name = name});
  }
  return columnStatsModes(columns, options);
}

// Returns the stats modes of the key columns and of the columns of the table
// of the data files of a primary-key table of the columns 'rowType' with the
// key 'keys', as Paimon Java's StatsCollectorFactories picks them for the
// columns of the files: _KEY_<key>... unless 'thinMode', _SEQUENCE_NUMBER,
// _VALUE_KIND and the columns of the table. See
// WriteOptions::PrimaryKeyOptions::keyStatsModes.
std::pair<std::vector<ColumnStatsMode>, std::vector<ColumnStatsMode>>
statsModesWithPrimaryKey(
    const RowType& rowType,
    const std::vector<std::string>& keys,
    bool thinMode,
    const Options& options) {
  const size_t numKeyColumns = thinMode ? 0 : keys.size();
  std::vector<StatsColumn> columns;
  columns.reserve(numKeyColumns + 2 + rowType.size());
  for (size_t i = 0; i < numKeyColumns; ++i) {
    columns.emplace_back(
        StatsColumn{
            .name = fmt::format(
                "{}{}", PaimonSpecialFields::kKeyColumnPrefix, keys[i]),
            .systemOrKey = true});
  }
  for (const auto name :
       {PaimonSpecialFields::kSequenceNumberColumn,
        PaimonSpecialFields::kValueKindColumn}) {
    columns.emplace_back(
        StatsColumn{.name = std::string(name), .systemOrKey = true});
  }
  for (const auto& name : rowType.names()) {
    const bool key = std::find(keys.begin(), keys.end(), name) != keys.end();
    columns.emplace_back(
        StatsColumn{.name = name, .systemOrKey = thinMode && key});
  }
  const auto modes = columnStatsModes(columns, options);
  std::vector<ColumnStatsMode> keyModes(
      modes.begin(), modes.begin() + numKeyColumns);
  std::vector<ColumnStatsMode> valueModes(
      modes.begin() + numKeyColumns + 2, modes.end());
  if (thinMode) {
    for (const auto& key : keys) {
      keyModes.emplace_back(valueModes[rowType.getChildIdx(key)]);
    }
  }
  return {std::move(keyModes), std::move(valueModes)};
}

// Sets the stats modes of the columns 'rowType' of the table in
// 'writeOptions', and for a primary-key table those of its key columns.
void setStatsModes(
    const RowType& rowType,
    const Options& options,
    PaimonInsertTableHandle::WriteOptions& writeOptions) {
  if (!writeOptions.primaryKeyOptions.has_value()) {
    writeOptions.statsModes = statsModes(rowType, options);
    return;
  }
  auto& primaryKeyOptions = writeOptions.primaryKeyOptions.value();
  auto [keyStatsModes, valueStatsModes] = statsModesWithPrimaryKey(
      rowType, primaryKeyOptions.keys, primaryKeyOptions.thinMode, options);
  primaryKeyOptions.keyStatsModes = std::move(keyStatsModes);
  writeOptions.statsModes = std::move(valueStatsModes);
}

// Returns whether a table writer only adds new files, and leaves compactions
// to a dedicated job: PaimonTableOptions::kWriteOnly, or if it is not set, its
// older name kWriteCompactionSkip.
bool isWriteOnly(const Options& options) {
  return booleanOption(
      options,
      options.contains(PaimonTableOptions::kWriteOnly)
          ? PaimonTableOptions::kWriteOnly
          : PaimonTableOptions::kWriteCompactionSkip,
      false);
}

// Parses the compaction settings of a primary-key table from the table options
// 'options'. Leaves checks of the settings to the writes that compact, as
// Paimon Java does.
PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions::Compaction
parseCompaction(const Options& options) {
  const auto intOption = [&](const std::string& key, int32_t defaultValue) {
    const auto* value = findOption(options, key);
    return value == nullptr ? defaultValue
                            : PaimonTableOptions::parseInteger(key, *value);
  };
  const auto memorySizeOption =
      [&](const std::string& key) -> std::optional<int64_t> {
    const auto* value = findOption(options, key);
    if (value == nullptr) {
      return std::nullopt;
    }
    return PaimonTableOptions::parseMemorySize(key, *value);
  };
  PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions::Compaction
      compaction;
  compaction.writeOnly = isWriteOnly(options);
  compaction.numSortedRunCompactionTrigger =
      intOption(PaimonTableOptions::kNumSortedRunCompactionTrigger, 5);
  // Paimon Java's MathUtils.incrementSafely() does not overflow.
  const auto trigger = compaction.numSortedRunCompactionTrigger;
  compaction.numLevels = intOption(
      PaimonTableOptions::kNumLevels,
      trigger == std::numeric_limits<int32_t>::max() ? trigger : trigger + 1);
  compaction.maxSizeAmplificationPercent = intOption(
      PaimonTableOptions::kCompactionMaxSizeAmplificationPercent, 200);
  compaction.sizeRatio = intOption(PaimonTableOptions::kCompactionSizeRatio, 1);
  compaction.forceUpLevel0 = booleanOption(
      options, PaimonTableOptions::kCompactionForceUpLevel0, false);
  compaction.offPeakStartHour =
      intOption(PaimonTableOptions::kCompactionOffPeakStartHour, -1);
  compaction.offPeakEndHour =
      intOption(PaimonTableOptions::kCompactionOffPeakEndHour, -1);
  compaction.offPeakRatio =
      intOption(PaimonTableOptions::kCompactionOffPeakRatio, 0);
  if (const auto* interval = findOption(
          options, PaimonTableOptions::kCompactionOptimizationInterval)) {
    compaction.optimizationIntervalMs = PaimonTableOptions::parseDuration(
        PaimonTableOptions::kCompactionOptimizationInterval, *interval);
  }
  compaction.totalSizeThreshold =
      memorySizeOption(PaimonTableOptions::kCompactionTotalSizeThreshold);
  compaction.incrementalSizeThreshold =
      memorySizeOption(PaimonTableOptions::kCompactionIncrementalSizeThreshold);
  compaction.forceRewriteAllFiles = booleanOption(
      options, PaimonTableOptions::kCompactionForceRewriteAllFiles, false);
  compaction.keepDeletes =
      booleanOption(options, PaimonTableOptions::kChainTableEnabled, false);
  return compaction;
}

// Parses the compaction settings of an append-only table with fixed buckets
// from the table options 'options'.
PaimonInsertTableHandle::WriteOptions::AppendCompaction parseAppendCompaction(
    const Options& options) {
  PaimonInsertTableHandle::WriteOptions::AppendCompaction compaction;
  compaction.writeOnly = isWriteOnly(options);
  if (const auto* value =
          findOption(options, PaimonTableOptions::kCompactionMinFileNum)) {
    compaction.minFileNum = PaimonTableOptions::parseInteger(
        PaimonTableOptions::kCompactionMinFileNum, *value);
  }
  return compaction;
}

// Parses the write settings of a primary-key table of the columns 'rowType'
// with the primary key 'primaryKeys' and the partition columns
// 'partitionKeys' from the table options 'options'.
PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions parsePrimaryKeyOptions(
    const RowTypePtr& rowType,
    const std::vector<std::string>& partitionKeys,
    const std::vector<std::string>& primaryKeys,
    const Options& options) {
  for (const auto& name : rowType->names()) {
    VELOX_USER_CHECK(
        !name.starts_with(PaimonSpecialFields::kKeyColumnPrefix),
        "Paimon column name must not start with {}: {}",
        PaimonSpecialFields::kKeyColumnPrefix,
        name);
    VELOX_USER_CHECK(
        !PaimonSpecialFields::isSystemColumn(name),
        "Paimon column name must not be a system column name: {}",
        name);
  }
  PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions primaryKeyOptions;
  std::unordered_set<std::string> seen;
  for (const auto& key : primaryKeys) {
    VELOX_USER_CHECK(
        rowType->containsChild(key), "Unknown Paimon primary key: {}", key);
    VELOX_USER_CHECK(
        seen.insert(key).second, "Duplicate Paimon primary key: {}", key);
    VELOX_USER_CHECK(
        rowType->findChild(key)->isPrimitiveType(),
        "Paimon primary key must not be an ARRAY, MAP or ROW column: {}",
        key);
    // The rows of a data file share their partition, so its key leaves out
    // the partition columns and keeps the order of the other primary key
    // columns, as Paimon Java's TableSchema.trimmedPrimaryKeys() does. Paimon
    // Java requires no order of the partition columns in the primary key,
    // which need not even include all of them.
    if (std::find(partitionKeys.begin(), partitionKeys.end(), key) ==
        partitionKeys.end()) {
      primaryKeyOptions.keys.push_back(key);
    }
  }
  VELOX_USER_CHECK(
      !primaryKeyOptions.keys.empty(),
      "Paimon primary keys must not all be partition columns: [{}]",
      fmt::join(primaryKeys, ", "));
  primaryKeyOptions.mergeOptions =
      PaimonTableHandle::MergeOptions::parse(rowType, primaryKeys, options);
  if (const auto* producer =
          findOption(options, PaimonTableOptions::kChangelogProducer)) {
    primaryKeyOptions.changelogProducer =
        paimonChangelogProducerFromString(*producer);
  }
  if (primaryKeyOptions.mergeOptions.mergeEngine ==
      PaimonMergeEngine::kFirstRow) {
    VELOX_USER_CHECK(
        primaryKeyOptions.changelogProducer == PaimonChangelogProducer::kNone ||
            primaryKeyOptions.changelogProducer ==
                PaimonChangelogProducer::kLookup,
        "Paimon table option 'changelog-producer' of a first-row table must "
        "be 'none' or 'lookup': {}",
        primaryKeyOptions.changelogProducer);
  }
  primaryKeyOptions.changelogFilePrefix = stringOption(
      options,
      PaimonTableOptions::kChangelogFilePrefix,
      kDefaultChangelogFilePrefix);
  if (const auto* fieldOpts =
          findOption(options, PaimonTableOptions::kRowKindField)) {
    VELOX_USER_CHECK(
        rowType->containsChild(*fieldOpts),
        "Paimon table option 'rowkind.field' must name a column: {}",
        *fieldOpts);
    VELOX_USER_CHECK_EQ(
        rowType->findChild(*fieldOpts)->kind(),
        TypeKind::VARCHAR,
        "Paimon table option 'rowkind.field' must name a VARCHAR column: {}",
        *fieldOpts);
    primaryKeyOptions.rowKindField = *fieldOpts;
  }
  primaryKeyOptions.ignoreUpdateBefore =
      booleanOption(options, PaimonTableOptions::kIgnoreUpdateBefore, false);
  primaryKeyOptions.thinMode =
      booleanOption(options, PaimonTableOptions::kDataFileThinMode, false);
  if (const auto* sizeOpts =
          findOption(options, PaimonTableOptions::kWriteBufferSize)) {
    primaryKeyOptions.writeBufferSize = PaimonTableOptions::parseMemorySize(
        PaimonTableOptions::kWriteBufferSize, *sizeOpts);
  }
  primaryKeyOptions.writeBufferSpillable =
      booleanOption(options, PaimonTableOptions::kWriteBufferSpillable, true);
  if (const auto* size = findOption(
          options, PaimonTableOptions::kWriteBufferSpillMaxDiskSize)) {
    primaryKeyOptions.writeBufferMaxDiskSize =
        PaimonTableOptions::parseMemorySize(
            PaimonTableOptions::kWriteBufferSpillMaxDiskSize, *size);
  }
  primaryKeyOptions.compaction = parseCompaction(options);
  return primaryKeyOptions;
}

// Returns the table option that makes a primary-key table with the settings
// 'primaryKeyOptions' and the table options 'options' need lookup or full
// compactions after writes, or nullopt if none does. Paimon Java and paimon-cpp
// batch scans skip the level-0 files of deletion-vector and first-row tables,
// which lookup compactions empty. The lookup and full-compaction changelog
// producers write changelog files only in those compactions. 'force-lookup'
// asks writes to compact level 0 with lookups before each commit.
std::optional<std::string> optionRequiringCompaction(
    const PaimonInsertTableHandle::WriteOptions::PrimaryKeyOptions&
        primaryKeyOptions,
    const Options& options) {
  if (booleanOption(
          options, PaimonTableOptions::kDeletionVectorsEnabled, false)) {
    return "'deletion-vectors.enabled' = true";
  }
  if (primaryKeyOptions.mergeOptions.mergeEngine ==
      PaimonMergeEngine::kFirstRow) {
    return "'merge-engine' = first-row";
  }
  if (primaryKeyOptions.changelogProducer == PaimonChangelogProducer::kLookup ||
      primaryKeyOptions.changelogProducer ==
          PaimonChangelogProducer::kFullCompaction) {
    return fmt::format(
        "'changelog-producer' = {}", primaryKeyOptions.changelogProducer);
  }
  if (booleanOption(options, PaimonTableOptions::kForceLookup, false)) {
    return "'force-lookup' = true";
  }
  return std::nullopt;
}

using FileIndex = PaimonInsertTableHandle::WriteOptions::FileIndex;

// Fails unless a file index of 'kind', which the option names 'type', takes
// values of 'paimonType', as Paimon Java's FastHash of a bloom filter,
// BitmapTypeVisitor of a bitmap index, value mapper of a bsi index and
// KeyFactory of a range-bitmap index do. 'column' names the index.
void checkFileIndexType(
    FileIndex::Kind kind,
    const std::string& type,
    const PaimonType& paimonType,
    const std::string& column) {
  const auto& valueType = *paimonType.veloxType;
  bool supported{false};
  if (valueType.isDecimal()) {
    supported =
        kind == FileIndex::Kind::kBsi || kind == FileIndex::Kind::kRangeBitmap;
  } else {
    switch (valueType.kind()) {
      case TypeKind::TINYINT:
      case TypeKind::SMALLINT:
      case TypeKind::INTEGER:
      case TypeKind::BIGINT:
      case TypeKind::TIMESTAMP:
        supported = true;
        break;
      case TypeKind::REAL:
      case TypeKind::DOUBLE:
      case TypeKind::VARCHAR:
        supported = kind != FileIndex::Kind::kBsi;
        break;
      case TypeKind::BOOLEAN:
        supported = kind == FileIndex::Kind::kBitmap ||
            kind == FileIndex::Kind::kRangeBitmap;
        break;
      case TypeKind::VARBINARY:
        supported = kind == FileIndex::Kind::kBloomFilter;
        break;
      default:
        break;
    }
  }
  VELOX_USER_CHECK(
      supported,
      "Paimon file index does not support the column type: {} index of {} {}",
      type,
      column,
      valueType.toString());
  if (kind != FileIndex::Kind::kRangeBitmap) {
    return;
  }
  // KeyFactory keys decimals by their unscaled longs and timestamps by their
  // milliseconds or microseconds, so it takes up to 18 digits and up to
  // microseconds.
  if (valueType.isDecimal()) {
    VELOX_USER_CHECK_LE(
        static_cast<int32_t>(getDecimalPrecisionScale(valueType).first),
        18,
        "Paimon range-bitmap index of DECIMAL values must have a precision of "
        "at most 18: {}",
        column);
  } else if (valueType.kind() == TypeKind::TIMESTAMP) {
    VELOX_USER_CHECK_LE(
        paimonType.precision,
        6,
        "Paimon range-bitmap index of TIMESTAMP values must have a precision "
        "of at most 6: {}",
        column);
  }
}

// Returns the file indexes of the columns 'rowType' that the table options
// 'options' ask for, as Paimon Java's FileIndexOptions and DataFileIndexWriter
// read them. See WriteOptions::fileIndexes. 'types' has the Paimon types of the
// columns.
std::vector<FileIndex> fileIndexes(
    const RowType& rowType,
    const std::vector<PaimonType>& types,
    const Options& options) {
  constexpr std::string_view kPrefix{"file-index."};
  constexpr std::string_view kColumnsSuffix{".columns"};
  // Table options of each index by name, by index type and column.
  using IndexOptions = std::map<std::string, std::string>;
  using IndexColumn = PaimonTableOptions::IndexColumn;
  std::map<std::pair<std::string, IndexColumn>, IndexOptions> indexes;
  // Table options of the indexes of the keys of each map column, by index type
  // and map column.
  std::map<std::pair<std::string, std::string>, IndexOptions> mapIndexes;
  for (const auto& [key, value] : options) {
    if (!key.starts_with(kPrefix) || !key.ends_with(kColumnsSuffix)) {
      continue;
    }
    VELOX_USER_CHECK_GE(
        key.size(),
        kPrefix.size() + kColumnsSuffix.size(),
        "Paimon table option must name a file index type: {}",
        key);
    const auto type = key.substr(
        kPrefix.size(), key.size() - kPrefix.size() - kColumnsSuffix.size());
    for (const auto& name : PaimonTableOptions::splitList(value)) {
      VELOX_USER_CHECK(
          !PaimonTableOptions::isBlank(name),
          "Paimon table option must not name an empty column: {}",
          key);
      auto column =
          PaimonTableOptions::parseIndexColumn(PaimonTableOptions::trim(name));
      if (column.mapKey.has_value()) {
        mapIndexes.try_emplace({type, column.column});
      }
      indexes.try_emplace({type, std::move(column)});
    }
  }
  for (const auto& [key, value] : options) {
    if (!key.starts_with(kPrefix) || key.ends_with(kColumnsSuffix)) {
      continue;
    }
    // Paimon Java ignores the other options that do not name an index type,
    // a column and an option.
    const auto parts = PaimonTableOptions::split(
        std::string_view(key).substr(kPrefix.size()), '.');
    if (parts.size() != 3) {
      continue;
    }
    const std::string type{parts[0]};
    const std::string name{parts[1]};
    if (const auto it =
            indexes.find({type, PaimonTableOptions::parseIndexColumn(name)});
        it != indexes.end()) {
      it->second.emplace(parts[2], key);
      continue;
    }
    const auto it = mapIndexes.find({type, name});
    VELOX_USER_CHECK(
        it != mapIndexes.end(),
        "Paimon table option must be for a column that a file index is of: {}",
        key);
    it->second.emplace(parts[2], key);
  }

  std::vector<FileIndex> result;
  for (const auto& [typeAndColumn, indexOptions] : indexes) {
    const auto& [type, column] = typeAndColumn;
    const auto columnName = column.mapKey.has_value()
        ? fmt::format("{}[{}]", column.column, *column.mapKey)
        : column.column;
    const auto channel = rowType.getChildIdxIfExists(column.column);
    VELOX_USER_CHECK(
        channel.has_value(),
        "Paimon file index must be of a column of the table: {}",
        columnName);
    const auto* paimonType = &types[*channel];
    // Options of the index, after those of the map column of a map key.
    IndexOptions optionKeys;
    if (column.mapKey.has_value()) {
      // A MULTISET is a MAP in Velox too, but has no values to index.
      const bool isMap = paimonType->veloxType->isMap() &&
          paimonType->kind != PaimonType::Kind::kMultiset;
      VELOX_USER_CHECK(
          isMap,
          "Paimon file index of a map key must be of a map column: {} {}",
          columnName,
          paimonType->toString());
      // Paimon Java's MapFileIndexMaintainer takes only string keys.
      VELOX_USER_CHECK_EQ(
          paimonType->veloxType->childAt(0)->kind(),
          TypeKind::VARCHAR,
          "Paimon file index of a map key must be of a map with VARCHAR keys: {}",
          columnName);
      paimonType = &paimonType->children[1];
      if (paimonType->veloxType->kind() == TypeKind::TIMESTAMP) {
        VELOX_NYI(
            "Paimon writes do not support file indexes of TIMESTAMP map "
            "values yet: {}",
            columnName);
      }
      optionKeys = mapIndexes.at({type, column.column});
    }
    for (const auto& [option, key] : indexOptions) {
      optionKeys[option] = key;
    }
    FileIndex index{
        .kind = PaimonTableOptions::fileIndexKind(type),
        .column = column.column,
        .mapKey = column.mapKey,
    };
    checkFileIndexType(index.kind, type, *paimonType, columnName);

    // Returns the table option of the index option 'option', or nullptr.
    const auto findKey = [&](const std::string& option) -> const std::string* {
      const auto it = optionKeys.find(option);
      return it == optionKeys.end() ? nullptr : &it->second;
    };
    switch (index.kind) {
      case FileIndex::Kind::kBloomFilter:
        if (const auto* key = findKey("items")) {
          index.bloomFilterItems =
              PaimonTableOptions::parseInteger(*key, options.at(*key));
        }
        if (const auto* key = findKey("fpp")) {
          index.bloomFilterFpp =
              PaimonTableOptions::parseDouble(*key, options.at(*key));
        }
        VELOX_USER_CHECK_GT(
            index.bloomFilterBits(),
            0,
            "Paimon bloom filter index must have options that give it bits: {}",
            columnName);
        break;
      case FileIndex::Kind::kBitmap:
        if (const auto* key = findKey("version")) {
          index.bitmapVersion =
              PaimonTableOptions::parseInteger(*key, options.at(*key));
        }
        VELOX_USER_CHECK(
            index.bitmapVersion == 1 || index.bitmapVersion == 2,
            "Paimon bitmap index version must be 1 or 2: {}",
            columnName);
        if (const auto* key = findKey("index-block-size")) {
          index.bitmapIndexBlockSize =
              PaimonTableOptions::parseMemorySize(*key, options.at(*key));
        }
        break;
      case FileIndex::Kind::kBsi:
        // BitSliceIndexBitmapFileIndex takes no options.
        break;
      case FileIndex::Kind::kRangeBitmap:
        // Paimon Java takes the 'chunk-size' option, cast to an int, or else
        // the default chunk size of the KeyFactory of the value type: 0 bytes,
        // which chunks nothing, for BOOLEAN, TINYINT and SMALLINT values, and
        // 16 KB, the default of 'rangeBitmapChunkSize', for others.
        if (const auto* key = findKey("chunk-size")) {
          index.rangeBitmapChunkSize =
              static_cast<int32_t>(static_cast<uint32_t>(
                  PaimonTableOptions::parseMemorySize(*key, options.at(*key))));
          VELOX_USER_CHECK_GE(
              index.rangeBitmapChunkSize,
              0,
              "Paimon range-bitmap index chunk size must not be negative as "
              "a Java int: {}",
              columnName);
        } else if (const auto kind = paimonType->veloxType->kind();
                   kind == TypeKind::BOOLEAN || kind == TypeKind::TINYINT ||
                   kind == TypeKind::SMALLINT) {
          index.rangeBitmapChunkSize = 0;
        }
        break;
    }
    result.emplace_back(std::move(index));
  }
  std::sort(
      result.begin(),
      result.end(),
      [](const FileIndex& left, const FileIndex& right) {
        return std::tie(left.column, left.mapKey, left.kind) <
            std::tie(right.column, right.mapKey, right.kind);
      });
  return result;
}

// Parses 'types', the Paimon types of the columns of 'rowType'.
std::vector<PaimonType> parseTypes(
    const std::vector<std::string>& types,
    const RowTypePtr& rowType) {
  VELOX_USER_CHECK_NOT_NULL(rowType, "Paimon write must have a row type");
  VELOX_USER_CHECK_EQ(
      types.size(),
      rowType->size(),
      "Paimon write must have a Paimon type for each column");
  std::vector<PaimonType> paimonTypes;
  paimonTypes.reserve(types.size());
  for (column_index_t i = 0; i < rowType->size(); ++i) {
    paimonTypes.emplace_back(PaimonType::parse(types[i], rowType->childAt(i)));
  }
  return paimonTypes;
}

void checkPartitionKeys(
    const RowType& rowType,
    const std::vector<std::string>& partitionKeys) {
  std::unordered_set<std::string> keys;
  for (const auto& key : partitionKeys) {
    VELOX_USER_CHECK(
        rowType.containsChild(key), "Unknown Paimon partition column: {}", key);
    const bool inserted = keys.insert(key).second;
    VELOX_USER_CHECK(inserted, "Duplicate Paimon partition column: {}", key);
  }
}

// Returns whether writes to the fixed buckets of a table restore them. See
// WriteOptions::restoreBuckets.
bool restoreBuckets(
    bool primaryKeyTable,
    bool postpone,
    bool overwrite,
    const Options& options) {
  if (primaryKeyTable) {
    // New files take the sequence numbers after those of the existing files,
    // with 'write-only' too. The postpone bucket ignores the existing files,
    // as in Paimon Java.
    return !overwrite && !postpone;
  }
  if (booleanOption(options, PaimonTableOptions::kBucketAppendOrdered, true)) {
    // An ordered bucket, the default, is a log like a bucket of a primary-key
    // table: new files take the sequence numbers after those of the existing
    // files, unless the write overwrites them.
    return !overwrite;
  }
  // The files of an unordered bucket need no sequence numbers. Writes,
  // overwrites included, restore the bucket only to compact its files, which
  // 'write-only' skips, as Paimon Java's BucketedAppendFileStoreWrite does.
  return !isWriteOnly(options);
}

// Returns the 'target-file-size' option of a table, or else its default, which
// Paimon Java's CoreOptions.targetFileSize() makes smaller for a primary-key
// table than for an append-only table.
int64_t targetFileSize(bool primaryKeyTable, const Options& options) {
  if (const auto* size =
          findOption(options, PaimonTableOptions::kTargetFileSize)) {
    return PaimonTableOptions::parseMemorySize(
        PaimonTableOptions::kTargetFileSize, *size);
  }
  return primaryKeyTable ? kDefaultPrimaryKeyTargetFileSize
                         : kDefaultTargetFileSize;
}

// Fails unless the options of changelog files, if set, have the values of the
// options of data files that they default to: writes give changelog files the
// format, compression and statistics of data files.
void checkChangelogFileOptions(const Options& options) {
  const auto checkOption = [&](const std::string& changelogKey,
                               const std::string& dataKey,
                               std::string_view defaultValue) {
    if (const auto* value = findOption(options, changelogKey)) {
      VELOX_USER_CHECK_EQ(
          lowerAscii(*value),
          lowerAscii(stringOption(options, dataKey, defaultValue)),
          "Paimon writes do not support a '{}' other than '{}' yet",
          changelogKey,
          dataKey);
    }
  };
  checkOption(
      PaimonTableOptions::kChangelogFileFormat,
      PaimonTableOptions::kFileFormat,
      kDefaultFileFormat);
  checkOption(
      PaimonTableOptions::kChangelogFileCompression,
      PaimonTableOptions::kFileCompression,
      kDefaultFileCompression);
  checkOption(
      PaimonTableOptions::kChangelogFileStatsMode,
      PaimonTableOptions::kMetadataStatsMode,
      kDefaultMetadataStatsMode);
}

PaimonInsertTableHandle::WriteOptions parseWriteOptions(
    const RowTypePtr& rowType,
    const std::vector<PaimonType>& types,
    const std::vector<std::string>& partitionKeys,
    const std::vector<std::string>& primaryKeys,
    const Options& options,
    bool overwrite) {
  checkPartitionKeys(*rowType, partitionKeys);
  PaimonInsertTableHandle::WriteOptions writeOptions;
  const bool primaryKeyTable = !primaryKeys.empty();
  if (primaryKeyTable) {
    writeOptions.primaryKeyOptions =
        parsePrimaryKeyOptions(rowType, partitionKeys, primaryKeys, options);
  } else if (
      findOption(options, PaimonTableOptions::kRowKindField) != nullptr) {
    VELOX_NYI(
        "Paimon writes to append-only tables do not support the "
        "'rowkind.field' table option yet");
  }

  if (const auto* bucket = findOption(options, PaimonTableOptions::kBucket)) {
    writeOptions.numBuckets =
        PaimonTableOptions::parseInteger(PaimonTableOptions::kBucket, *bucket);
  }
  if (primaryKeyTable) {
    // With dynamic buckets, Paimon Java's writers look up the bucket of each
    // key in an index of its partition, which maps the hash of every key to
    // its bucket, and open a new bucket when the others reach
    // 'dynamic-bucket.target-row-num' rows.
    if (writeOptions.numBuckets == -1) {
      VELOX_NYI(
          "Paimon writes to primary-key tables with dynamic buckets are not "
          "supported yet");
    }
    VELOX_USER_CHECK(
        !booleanOption(
            options, PaimonTableOptions::kDataEvolutionEnabled, false),
        "Paimon table option 'data-evolution.enabled' must not be true for a "
        "primary-key table");
  }
  // Paimon Java takes the postpone bucket only for primary-key tables.
  const bool postpone = primaryKeyTable &&
      writeOptions.numBuckets ==
          PaimonInsertTableHandle::WriteOptions::kPostponeBucket;
  if (writeOptions.numBuckets == -1) {
    VELOX_USER_CHECK_NULL(
        findOption(options, PaimonTableOptions::kBucketKey),
        "Paimon table option 'bucket-key' must not be set with 'bucket' = -1");
  } else {
    if (!postpone) {
      VELOX_USER_CHECK_GT(
          writeOptions.numBuckets,
          0,
          "Paimon table option 'bucket' must be -1 or greater than 0");
    }
    writeOptions.bucketKeys =
        paimonBucketKeys(*rowType, partitionKeys, primaryKeys, options);
    if (const auto* type =
            findOption(options, PaimonTableOptions::kBucketFunctionType)) {
      writeOptions.bucketFunctionType =
          paimonBucketFunctionTypeFromString(*type);
    }
    writeOptions.restoreBuckets =
        restoreBuckets(primaryKeyTable, postpone, overwrite, options);
    // Paimon Java takes data-evolution tables only with the 'bucket' option
    // -1, whose files writes do not compact.
    if (!primaryKeyTable &&
        !booleanOption(
            options, PaimonTableOptions::kDataEvolutionEnabled, false)) {
      writeOptions.appendCompaction = parseAppendCompaction(options);
    }
  }
  // Writes compact only by merging files. Paimon Java does not compact the
  // postpone bucket in writes either.
  if (primaryKeyTable && !postpone && !isWriteOnly(options)) {
    if (const auto errorMsg = optionRequiringCompaction(
            *writeOptions.primaryKeyOptions, options)) {
      VELOX_USER_FAIL(
          "Paimon writes do not support lookup and full compactions, so table "
          "option 'write-only' must be true for a primary-key table with: {}",
          *errorMsg);
    }
  }

  const auto format = lowerAscii(stringOption(
      options, PaimonTableOptions::kFileFormat, kDefaultFileFormat));
  writeOptions.fileFormat = dataFileFormat(format);
  if (primaryKeyTable) {
    checkFileFormatPerLevel(options, format);
  }
  const auto compression = stringOption(
      options, PaimonTableOptions::kFileCompression, kDefaultFileCompression);
  if (writeOptions.fileFormat == dwio::common::FileFormat::PARQUET) {
    const auto* codec =
        findOption(options, PaimonTableOptions::kParquetCompression);
    writeOptions.compressionKind = codec != nullptr
        ? parquetCompressionKind(
              PaimonTableOptions::kParquetCompression, *codec)
        : parquetCompressionKind(
              PaimonTableOptions::kFileCompression, compression);
  }
  writeOptions.dataFilePrefix = stringOption(
      options, PaimonTableOptions::kDataFilePrefix, kDefaultDataFilePrefix);
  writeOptions.dataFileExtension = "." + format;
  if (booleanOption(
          options, PaimonTableOptions::kFileSuffixIncludeCompression, false)) {
    if (const auto extension = compressionExtension(compression)) {
      writeOptions.dataFileExtension =
          fmt::format(".{}.{}", *extension, format);
    }
  }
  if (postpone) {
    // The compaction that moves the rows to fixed buckets writes the changelog
    // files that the 'changelog-producer' option asks for, as in Paimon Java.
    writeOptions.primaryKeyOptions->changelogProducer =
        PaimonChangelogProducer::kNone;
  }
  if (primaryKeyTable &&
      writeOptions.primaryKeyOptions->changelogProducer ==
          PaimonChangelogProducer::kInput) {
    checkChangelogFileOptions(options);
  }
  if (const auto* directory =
          findOption(options, PaimonTableOptions::kDataFilePathDirectory)) {
    VELOX_USER_CHECK(
        !directory->empty(),
        "Paimon table option 'data-file.path-directory' must not be empty");
    writeOptions.dataFilePathDirectory = *directory;
  }
  if (const auto* prefix =
          findOption(options, PaimonTableOptions::kCommitUserPrefix)) {
    writeOptions.commitUserPrefix = *prefix;
  }
  if (const auto* paths =
          findOption(options, PaimonTableOptions::kDataFileExternalPaths);
      paths != nullptr && !paths->empty()) {
    const auto strategy = lowerAscii(stringOption(
        options,
        PaimonTableOptions::kDataFileExternalPathsStrategy,
        kDefaultExternalPathsStrategy));
    if (strategy != kDefaultExternalPathsStrategy) {
      VELOX_NYI("Paimon writes do not support external data file paths yet");
    }
  }
  writeOptions.targetFileSize = targetFileSize(primaryKeyTable, options);
  if (const auto* batchSize =
          findOption(options, PaimonTableOptions::kWriteBatchSize)) {
    writeOptions.writeBatchSize = PaimonTableOptions::parseInteger(
        PaimonTableOptions::kWriteBatchSize, *batchSize);
    VELOX_USER_CHECK_GT(
        writeOptions.writeBatchSize,
        0,
        "Paimon table option must be greater than 0: {}",
        PaimonTableOptions::kWriteBatchSize);
  }
  writeOptions.partitionDefaultName = stringOption(
      options,
      PaimonTableOptions::kPartitionDefaultName,
      writeOptions.partitionDefaultName);
  writeOptions.partitionLegacyName =
      booleanOption(options, PaimonTableOptions::kPartitionLegacyName, true);
  writeOptions.statsDenseStore = booleanOption(
      options, PaimonTableOptions::kMetadataStatsDenseStore, true);
  setStatsModes(*rowType, options, writeOptions);
  writeOptions.fileIndexes = fileIndexes(*rowType, types, options);
  if (const auto* threshold = findOption(
          options, PaimonTableOptions::kFileIndexInManifestThreshold)) {
    writeOptions.fileIndexInManifestThreshold =
        PaimonTableOptions::parseMemorySize(
            PaimonTableOptions::kFileIndexInManifestThreshold, *threshold);
  }
  writeOptions.dataEvolution =
      booleanOption(options, PaimonTableOptions::kDataEvolutionEnabled, false);
  return writeOptions;
}

// Adds the IDs of 'fieldId' and of the fields nested in it to 'ids'. The
// element of an array and the key and value of a map have none.
void addFieldIds(
    const PaimonFieldId& fieldId,
    std::unordered_set<int32_t>& ids) {
  if (fieldId.id >= 0) {
    const bool inserted = ids.insert(fieldId.id).second;
    VELOX_USER_CHECK(inserted, "Duplicate Paimon field ID: {}", fieldId.id);
  }
  for (const auto& child : fieldId.children) {
    addFieldIds(child, ids);
  }
}

} // namespace

int32_t PaimonInsertTableHandle::WriteOptions::FileIndex::bloomFilterBits()
    const {
  // Java negates 'items' as a long and multiplies it by a double.
  const auto numBits = PaimonJava::intCast(
      static_cast<double>(-static_cast<int64_t>(bloomFilterItems)) *
      std::log(bloomFilterFpp) / (std::log(2.0) * std::log(2.0)));
  // Java rounds up to whole bytes, adding a byte to whole bytes, with int
  // arithmetic that wraps.
  return static_cast<int32_t>(
      static_cast<uint32_t>(numBits) + static_cast<uint32_t>(8 - numBits % 8));
}

int32_t
PaimonInsertTableHandle::WriteOptions::FileIndex::bloomFilterHashFunctions()
    const {
  // Java divides by 'items' as doubles, and casts the rounded long to an int,
  // which keeps its low 32 bits.
  const auto rounded = PaimonJava::round(
      static_cast<double>(bloomFilterBits()) /
      static_cast<double>(bloomFilterItems) * std::log(2.0));
  return std::max(1, static_cast<int32_t>(static_cast<uint32_t>(rounded)));
}

PaimonInsertTableHandle::PaimonInsertTableHandle(
    std::string tablePath,
    int64_t schemaId,
    RowTypePtr rowType,
    std::vector<PaimonFieldId> fieldIds,
    const std::vector<std::string>& types,
    std::vector<std::string> partitionKeys,
    std::vector<std::string> primaryKeys,
    std::unordered_map<std::string, std::string> options,
    bool overwrite,
    std::optional<std::string> rowKindColumn,
    std::shared_ptr<const PaimonWriteRestore> restore,
    std::unordered_map<int64_t, PaimonTableHandle::Schema> schemas)
    : tablePath_(std::move(tablePath)),
      schemaId_(schemaId),
      rowType_(std::move(rowType)),
      fieldIds_(std::move(fieldIds)),
      types_(parseTypes(types, rowType_)),
      partitionKeys_(std::move(partitionKeys)),
      primaryKeys_(std::move(primaryKeys)),
      options_(std::move(options)),
      overwrite_(overwrite),
      rowKindColumn_(std::move(rowKindColumn)),
      restore_(std::move(restore)),
      schemas_(std::move(schemas)),
      writeOptions_(parseWriteOptions(
          rowType_,
          types_,
          partitionKeys_,
          primaryKeys_,
          options_,
          overwrite_)) {
  VELOX_USER_CHECK(!tablePath_.empty(), "Paimon write must have a table path");
  VELOX_USER_CHECK_GE(schemaId_, 0, "Paimon schema ID must not be negative");
  // Checks that the field IDs fit the columns.
  PaimonSpecialFields::preorderFieldIds(*rowType_, fieldIds_);
  std::unordered_set<int32_t> ids;
  for (const auto& fieldId : fieldIds_) {
    addFieldIds(fieldId, ids);
  }
  PaimonTableHandle::Schema::check(schemas_, schemaId_, *rowType_, fieldIds_);
  if (rowKindColumn_.has_value()) {
    if (!writeOptions_.primaryKeyOptions.has_value()) {
      VELOX_NYI(
          "Paimon writes to append-only tables do not support a row kind "
          "column yet");
    }
    VELOX_USER_CHECK(
        !rowKindColumn_->empty(),
        "Paimon row kind column name must not be empty");
    VELOX_USER_CHECK(
        !rowType_->containsChild(*rowKindColumn_),
        "Paimon row kind column must not be a column of the table: {}",
        *rowKindColumn_);
  }
  if (writeOptions_.restoreBuckets) {
    VELOX_USER_CHECK_NOT_NULL(
        restore_,
        "Paimon write to fixed buckets must have a PaimonWriteRestore");
  }
}

PaimonKeyComparator PaimonInsertTableHandle::keyComparator() const {
  VELOX_CHECK(
      writeOptions_.primaryKeyOptions.has_value(),
      "Paimon table must have primary keys");
  const auto& keys = writeOptions_.primaryKeyOptions->keys;
  std::vector<TypePtr> types;
  types.reserve(keys.size());
  std::vector<int32_t> timestampPrecisions;
  timestampPrecisions.reserve(keys.size());
  for (const auto& key : keys) {
    const auto& type = columnType(key);
    types.emplace_back(type.veloxType);
    timestampPrecisions.emplace_back(type.precision);
  }
  return PaimonKeyComparator(
      ROW(std::vector<std::string>(keys), std::move(types)),
      std::move(timestampPrecisions));
}

const PaimonType& PaimonInsertTableHandle::columnType(
    const std::string& name) const {
  return types_[rowType_->getChildIdx(name)];
}

std::string PaimonInsertTableHandle::toString() const {
  return fmt::format(
      "PaimonInsertTableHandle[tablePath {}, schemaId {}, rowType {}, "
      "partitionKeys [{}], fileFormat {}, numBuckets {}, overwrite {}, "
      "rowKindColumn {}, restore {}]",
      tablePath_,
      schemaId_,
      rowType_->toString(),
      fmt::join(partitionKeys_, ", "),
      writeOptions_.fileFormat,
      writeOptions_.numBuckets,
      overwrite_,
      rowKindColumn_.value_or("none"),
      restore_ == nullptr ? "none" : restore_->toString());
}

folly::dynamic PaimonInsertTableHandle::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "PaimonInsertTableHandle";
  obj["tablePath"] = tablePath_;
  obj["schemaId"] = schemaId_;
  obj["rowType"] = rowType_->serialize();
  folly::dynamic fieldIds = folly::dynamic::array;
  for (const auto& fieldId : fieldIds_) {
    fieldIds.push_back(fieldId.serialize());
  }
  obj["fieldIds"] = std::move(fieldIds);
  folly::dynamic types = folly::dynamic::array;
  for (const auto& type : types_) {
    types.push_back(type.toString());
  }
  obj[kTypesKey] = std::move(types);
  obj["partitionKeys"] = ISerializable::serialize(partitionKeys_);
  obj["primaryKeys"] = ISerializable::serialize(primaryKeys_);
  folly::dynamic options = folly::dynamic::object;
  for (const auto& [key, value] : options_) {
    options[key] = value;
  }
  obj["options"] = std::move(options);
  obj["overwrite"] = overwrite_;
  if (rowKindColumn_.has_value()) {
    obj[kRowKindColumnKey] = *rowKindColumn_;
  }
  if (restore_ != nullptr) {
    obj["restore"] = restore_->serialize();
  }
  if (!schemas_.empty()) {
    obj["schemas"] = PaimonTableHandle::Schema::serialize(schemas_);
  }
  return obj;
}

// static
std::shared_ptr<const PaimonInsertTableHandle> PaimonInsertTableHandle::create(
    const folly::dynamic& obj,
    void* context) {
  std::vector<PaimonFieldId> fieldIds;
  for (const auto& fieldId : obj.at("fieldIds")) {
    fieldIds.push_back(PaimonFieldId::create(fieldId));
  }
  std::unordered_map<std::string, std::string> options;
  for (const auto& [key, value] : obj.at("options").items()) {
    options.emplace(key.asString(), value.asString());
  }
  std::optional<std::string> rowKindColumn;
  if (const auto* rowKindColumnObj = obj.get_ptr(kRowKindColumnKey)) {
    rowKindColumn = rowKindColumnObj->asString();
  }
  std::shared_ptr<const PaimonWriteRestore> restore;
  if (const auto* restoreObj = obj.get_ptr("restore")) {
    restore =
        ISerializable::deserialize<PaimonWriteRestore>(*restoreObj, context);
  }
  std::unordered_map<int64_t, PaimonTableHandle::Schema> schemas;
  if (const auto* schemasObj = obj.get_ptr("schemas")) {
    schemas = PaimonTableHandle::Schema::deserialize(*schemasObj, context);
  }
  return std::make_shared<PaimonInsertTableHandle>(
      obj.at("tablePath").asString(),
      obj.at("schemaId").asInt(),
      ISerializable::deserialize<RowType>(obj.at("rowType"), context),
      std::move(fieldIds),
      ISerializable::deserialize<std::vector<std::string>>(obj.at(kTypesKey)),
      ISerializable::deserialize<std::vector<std::string>>(
          obj.at("partitionKeys")),
      ISerializable::deserialize<std::vector<std::string>>(
          obj.at("primaryKeys")),
      std::move(options),
      obj.at("overwrite").asBool(),
      std::move(rowKindColumn),
      std::move(restore),
      std::move(schemas));
}

// static
void PaimonInsertTableHandle::registerSerDe() {
  DeserializationWithContextRegistryForSharedPtr().Register(
      "PaimonInsertTableHandle", create);
}

} // namespace facebook::velox::connector::paimon
