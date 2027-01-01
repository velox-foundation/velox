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
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <type_traits>

#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <fmt/format.h>
#include <folly/Random.h>
#include <folly/ScopeGuard.h>
#include <folly/String.h>
#include <folly/Unicode.h>
#include <folly/lang/Bits.h>
#include <glog/logging.h>

#include "velox/common/Casts.h"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/Nulls.h"
#include "velox/common/memory/MemoryArbitrator.h"
#include "velox/common/time/Timer.h"
#include "velox/connectors/paimon/PaimonBinaryRow.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonConstants.h"
#include "velox/connectors/paimon/PaimonDataFile.h"
#include "velox/connectors/paimon/PaimonFileIndexWriter.h"
#include "velox/connectors/paimon/PaimonTableOptions.h"
#include "velox/connectors/paimon/aggregate/PaimonValues.h"
#include "velox/dwio/common/FileSink.h"
#include "velox/exec/MemoryReclaimer.h"
#include "velox/functions/lib/Utf8Utils.h"
#include "velox/type/Variant.h"
#include "velox/vector/DecodedVector.h"

#ifdef VELOX_ENABLE_NIMBLE
#include "velox/dwio/nimble/writer/WriterFactory.h"
#endif

#ifdef VELOX_ENABLE_PARQUET
#include "velox/dwio/parquet/writer/Writer.h"
#endif

namespace facebook::velox::connector::paimon {
namespace {

// Returns the channels of the columns 'names' of 'rowType', in order.
std::vector<column_index_t> columnChannels(
    const RowType& rowType,
    const std::vector<std::string>& names) {
  std::vector<column_index_t> channels;
  channels.reserve(names.size());
  for (const auto& name : names) {
    channels.emplace_back(rowType.getChildIdx(name));
  }
  return channels;
}

// Returns the columns 'names' of 'rowType', in order.
RowTypePtr selectColumns(
    const RowType& rowType,
    const std::vector<std::string>& names) {
  std::vector<TypePtr> types;
  types.reserve(names.size());
  for (const auto& name : names) {
    types.emplace_back(rowType.findChild(name));
  }
  return ROW(std::vector<std::string>(names), std::move(types));
}

// Returns the columns of the input of a write to the table of 'handle': the
// columns of the table, and then the row kind column if the write has one.
RowTypePtr writeInputType(const PaimonInsertTableHandle& handle) {
  if (!handle.rowKindColumn().has_value()) {
    return handle.rowType();
  }
  auto names = handle.rowType()->names();
  auto types = handle.rowType()->children();
  names.emplace_back(handle.rowKindColumn().value());
  types.emplace_back(TINYINT());
  return ROW(std::move(names), std::move(types));
}

// Returns the channels of the input that the writers of the table of
// 'handle' take: all columns of the table, since Paimon data files hold the
// partition columns too, and of a primary-key table the row kind column, which
// its writers read the row kinds from. PaimonDataSink::appendData() takes the
// row kind column out of the rows of an append-only table.
std::vector<column_index_t> dataChannels(
    const PaimonInsertTableHandle& handle) {
  const auto inputType = handle.writeOptions().primaryKeyOptions.has_value()
      ? writeInputType(handle)
      : handle.rowType();
  return columnChannels(*inputType, inputType->names());
}

// Returns a computer of the partitions of the table of 'handle' that names a
// null or blank value 'defaultPartitionName', or nullptr if the table is not
// partitioned.
std::unique_ptr<PaimonPartitionComputer> makePartitionComputer(
    const PaimonInsertTableHandle& handle,
    const std::string& defaultPartitionName) {
  if (handle.partitionKeys().empty()) {
    return nullptr;
  }
  std::vector<PaimonPartitionComputer::Key> keys;
  keys.reserve(handle.partitionKeys().size());
  for (const auto& name : handle.partitionKeys()) {
    const auto& type = handle.columnType(name);
    keys.push_back({name, type.veloxType, type.precision});
  }
  return std::make_unique<PaimonPartitionComputer>(
      std::move(keys),
      defaultPartitionName,
      handle.writeOptions().partitionLegacyName);
}

// Returns the function that maps rows to the fixed buckets of the table of
// 'handle', or nullptr if the table has unaware buckets.
std::unique_ptr<core::PartitionFunction> makeBucketFunction(
    const PaimonInsertTableHandle& handle) {
  const auto& writeOptions = handle.writeOptions();
  if (writeOptions.numBuckets <= 0) {
    return nullptr;
  }
  const auto& rowType = *handle.rowType();
  std::vector<PaimonBucketFunction::Key> keys;
  keys.reserve(writeOptions.bucketKeys.size());
  for (const auto& name : writeOptions.bucketKeys) {
    const auto& type = handle.columnType(name);
    keys.push_back({rowType.getChildIdx(name), type.veloxType, type.precision});
  }
  // The sink takes the bucket of each row as is: it picks the writer and the
  // 'bucket-N' directory of the row, and the commit message records it. Only
  // the exchange before the writers maps buckets to its partitions, with a
  // PaimonPartitionFunctionSpec.
  return std::make_unique<PaimonBucketFunction>(
      writeOptions.bucketFunctionType,
      writeOptions.numBuckets,
      std::move(keys),
      /*bucketToPartition=*/std::vector<int32_t>{});
}

// Returns the handle of the table of 'handle' that the compactions of the
// writes read through the connector 'connectorId', or nullptr if the writes do
// not compact: writes to append-only tables without fixed buckets and to the
// postpone bucket, with the 'write-only' table option, or with the session
// property of 'config' off in 'connectorQueryCtx'.
std::shared_ptr<const PaimonTableHandle> makeCompactionTableHandle(
    const PaimonInsertTableHandle& handle,
    const PaimonConfig& config,
    const ConnectorQueryCtx& connectorQueryCtx,
    const std::string& connectorId) {
  const auto& writeOptions = handle.writeOptions();
  const auto& primaryKeyOptions = writeOptions.primaryKeyOptions;
  const auto& appendCompaction = writeOptions.appendCompaction;
  const bool writeOnly = primaryKeyOptions.has_value()
      ? primaryKeyOptions->compaction.writeOnly
      : !appendCompaction.has_value() || appendCompaction->writeOnly;
  if (writeOnly ||
      writeOptions.numBuckets ==
          PaimonInsertTableHandle::WriteOptions::kPostponeBucket ||
      !config.writeCompaction(connectorQueryCtx.sessionProperties())) {
    return nullptr;
  }
  const auto& options = handle.options();
  const auto booleanOption = [&](const std::string& key, bool defaultValue) {
    const auto it = options.find(key);
    return it == options.end()
        ? defaultValue
        : PaimonTableOptions::parseBoolean(it->first, it->second);
  };
  if (primaryKeyOptions.has_value()) {
    // Paimon Java drops the expired rows of the files that it compacts.
    if (options.contains(PaimonTableOptions::kRecordLevelExpireTime)) {
      VELOX_NYI(
          "Paimon write compactions do not support the table option: {}",
          PaimonTableOptions::kRecordLevelExpireTime);
    }
    if (primaryKeyOptions->mergeOptions.sequenceSnapshotOrdering) {
      VELOX_NYI(
          "Paimon write compactions do not support the table option: {}",
          PaimonTableOptions::kSequenceSnapshotOrdering);
    }
  } else if (booleanOption(
                 PaimonTableOptions::kDeletionVectorsEnabled, false)) {
    // Paimon Java's compactions read the files without the rows that the
    // deletion vectors of the bucket delete, and drop the vectors of the files
    // that they rewrite.
    VELOX_NYI(
        "Paimon write compactions do not support the table option: {}",
        PaimonTableOptions::kDeletionVectorsEnabled);
  } else if (
      !booleanOption(PaimonTableOptions::kBucketAppendOrdered, true) &&
      booleanOption(PaimonTableOptions::kClusteringIncremental, false)) {
    // Paimon Java's BucketedAppendClusterManager sorts the files of a bucket
    // by the clustering columns.
    VELOX_NYI(
        "Paimon write compactions do not support the table option: {}",
        PaimonTableOptions::kClusteringIncremental);
  }
  return std::make_shared<PaimonTableHandle>(
      connectorId,
      handle.tablePath(),
      handle.schemaId(),
      handle.rowType(),
      handle.fieldIds(),
      primaryKeyOptions.has_value() ? PaimonTableType::kPrimaryKey
                                    : PaimonTableType::kAppendOnly,
      handle.partitionKeys(),
      handle.options(),
      common::SubfieldFilters{},
      /*remainingFilter=*/nullptr,
      std::vector<connector::FileColumnHandlePtr>{},
      /*sampleRate=*/1.0,
      /*dbName=*/"",
      handle.primaryKeys(),
      handle.schemas());
}

std::unique_ptr<hive::PartitionIdGenerator> makePartitionIdGenerator(
    const PaimonInsertTableHandle& handle,
    const PaimonConfig& config,
    const ConnectorQueryCtx& connectorQueryCtx) {
  if (handle.partitionKeys().empty()) {
    return nullptr;
  }
  return std::make_unique<hive::PartitionIdGenerator>(
      handle.rowType(),
      columnChannels(*handle.rowType(), handle.partitionKeys()),
      config.maxPartitionsPerWriters(connectorQueryCtx.sessionProperties()),
      connectorQueryCtx.memoryPool());
}

// Returns whether 'type' or a type nested in it is of kind 'kind'.
bool containsKind(const Type& type, TypeKind kind) {
  if (type.kind() == kind) {
    return true;
  }
  for (uint32_t i = 0; i < type.size(); ++i) {
    if (containsKind(*type.childAt(i), kind)) {
      return true;
    }
  }
  return false;
}

// Returns the unit in which Parquet files store the TIMESTAMP columns of the
// table of 'handle' as INT64, or nullopt to store them as INT96. Paimon Java
// reads an INT64 timestamp as milliseconds if its column has a precision of 3
// or less, and as microseconds if 4 to 6. It reads an INT96 timestamp at any
// precision. A Parquet file has one unit for all its timestamps. A table with a
// timestamp in an ARRAY, MAP or ROW stores INT96 for now. Only Parquet needs
// this: Nimble files store Velox timestamps at nanosecond precision.
std::optional<TimestampPrecision> parquetTimestampUnit(
    const PaimonInsertTableHandle& handle) {
  const auto& rowType = *handle.rowType();
  bool hasMillis{false};
  bool hasMicros{false};
  for (column_index_t i = 0; i < rowType.size(); ++i) {
    const auto& type = rowType.childAt(i);
    if (type->kind() == TypeKind::TIMESTAMP) {
      const auto precision = handle.columnType(rowType.nameOf(i)).precision;
      if (precision <= kMaxMillisecondTimestampPrecision) {
        hasMillis = true;
      } else if (precision <= kMaxMicrosecondTimestampPrecision) {
        hasMicros = true;
      } else {
        return std::nullopt;
      }
    } else if (containsKind(*type, TypeKind::TIMESTAMP)) {
      return std::nullopt;
    }
  }
  // E.g. a TIMESTAMP(3) and a TIMESTAMP(6) column: microseconds would make
  // Paimon Java read the first as microseconds, and milliseconds would drop
  // the microseconds of the second, so the file stores INT96 instead.
  if (hasMillis && hasMicros) {
    return std::nullopt;
  }
  return hasMicros ? TimestampPrecision::kMicroseconds
                   : TimestampPrecision::kMilliseconds;
}

// Returns the columns of the data files of the table of 'handle'.
RowTypePtr dataFileType(const PaimonInsertTableHandle& handle) {
  return handle.writeOptions().primaryKeyOptions.has_value()
      ? PaimonMergeTreeWriter::keyValueType(handle)
      : handle.rowType();
}

// Returns the field IDs of the columns of dataFileType('handle').
std::vector<PaimonFieldId> dataFileFieldIds(
    const PaimonInsertTableHandle& handle) {
  return handle.writeOptions().primaryKeyOptions.has_value()
      ? PaimonMergeTreeWriter::keyValueFieldIds(handle)
      : handle.fieldIds();
}

// Returns the start of the names of the data files of a write with the write
// options 'writeOptions': the 'data-file.prefix' option, or for the postpone
// bucket '<data-file.prefix>-u-<commit user>-s-<write ID>-w-'. Paimon Java's
// PostponeBucketFileStoreWrite picks the commit user, with the
// 'commit.user-prefix' option, and the ID of the write at random unless its
// caller gives them, and a compaction reads the files of each ID in order.
std::string makeDataFilePrefix(
    const PaimonInsertTableHandle::WriteOptions& writeOptions) {
  if (writeOptions.numBuckets !=
      PaimonInsertTableHandle::WriteOptions::kPostponeBucket) {
    return writeOptions.dataFilePrefix;
  }
  auto commitUser = boost::uuids::to_string(boost::uuids::random_generator()());
  if (writeOptions.commitUserPrefix.has_value()) {
    commitUser =
        fmt::format("{}_{}", writeOptions.commitUserPrefix.value(), commitUser);
  }
  // Paimon Java picks an ID from 0 to Integer.MAX_VALUE - 1.
  return fmt::format(
      "{}-u-{}-s-{}-w-",
      writeOptions.dataFilePrefix,
      commitUser,
      folly::Random::rand32(std::numeric_limits<int32_t>::max()));
}

// Returns the name of file 'count' of a writer with UUID 'uuid', a data or
// changelog file of the prefix 'prefix', as Paimon Java's DataFilePathFactory
// names it.
std::string dataFileName(
    const PaimonInsertTableHandle::WriteOptions& writeOptions,
    std::string_view prefix,
    std::string_view uuid,
    uint32_t count) {
  return fmt::format(
      "{}{}-{}{}", prefix, uuid, count, writeOptions.dataFileExtension);
}

// Returns whether 'left' sorts before 'right' as Java's Float.compare() and
// Double.compare() order them, as the statistics of Paimon Java do: -0.0
// before 0.0, and NaN after all other values.
template <typename T>
bool javaLess(T left, T right) {
  return aggregate::compareValues(left, right) < 0;
}

// Returns the number of bytes of the UTF-8 character that starts with 'byte',
// as Paimon Java's BinaryString counts them: 1 for a byte that starts none.
int32_t utf8CharSize(uint8_t byte) {
  if ((byte & 0xe0) == 0xc0 && (byte & 0x1e) != 0) {
    return 2;
  }
  if ((byte & 0xf0) == 0xe0) {
    return 3;
  }
  if ((byte & 0xf8) == 0xf0) {
    return 4;
  }
  return 1;
}

// Returns the first 'nchars' characters of 'value', as Paimon Java's
// BinaryString.substring() counts them.
std::string_view truncateString(std::string_view value, int32_t nchars) {
  size_t size{0};
  for (int32_t i = 0; i < nchars && size < value.size(); ++i) {
    size += utf8CharSize(value[size]);
  }
  return value.substr(0, size);
}

// Returns an upper bound of 'value' of at most 'nchars' characters, as Paimon
// Java's TruncateSimpleColStatsCollector makes it: 'value' if it is no
// longer, or else its first 'nchars' characters with the last that has a next
// code point replaced by that and the ones after dropped. Returns nullopt if
// none has a next code point. Paimon Java decodes invalid UTF-8 with
// replacement characters, and writes U+D800, the code point after U+D7FF, as
// '?', both into a string that is no upper bound. This returns nullopt for
// invalid UTF-8, and takes U+E000 after U+D7FF.
std::optional<std::string> truncateMax(std::string_view value, int32_t nchars) {
  const auto truncated = truncateString(value, nchars);
  if (truncated.size() == value.size()) {
    return std::string(value);
  }
  // Offset of each character of 'truncated' and its code point. Decodes all the
  // characters first: one that is not valid UTF-8 has no next code point, and
  // the maximum then has no upper bound.
  std::vector<std::pair<size_t, char32_t>> characters;
  for (size_t offset = 0; offset < truncated.size();) {
    const auto size = utf8CharSize(truncated[offset]);
    int32_t codePoint{0};
    if (offset + size > truncated.size() ||
        functions::tryGetUtf8CharLength(
            truncated.data() + offset, size, codePoint) != size) {
      return std::nullopt;
    }
    characters.emplace_back(offset, static_cast<char32_t>(codePoint));
    offset += size;
  }
  // Replaces the last character that has a next code point with that, and
  // drops the characters after it. U+10FFFF has none, and U+E000 follows
  // U+D7FF, since the code points in between are surrogates.
  for (auto it = characters.rbegin(); it != characters.rend(); ++it) {
    const auto next = it->second == 0xd7ff ? 0xe000 : it->second + 1;
    if (next <= 0x10'ffff) {
      return std::string(truncated.substr(0, it->first)) +
          folly::codePointToUtf8(next);
    }
  }
  return std::nullopt;
}

// Returns whether the statistics of a column of 'type' have a minimum and
// maximum. Paimon Java's statistics have none of VARBINARY, ARRAY, MAP and
// ROW values, which do not compare, and its Parquet writer stores a TIMESTAMP
// of a precision over 6, 'timestampPrecision' of a TIMESTAMP column, as INT96,
// of which the footer has no statistics.
bool hasMinMax(const Type& type, int32_t timestampPrecision, bool parquet) {
  switch (type.kind()) {
    case TypeKind::BOOLEAN:
    case TypeKind::TINYINT:
    case TypeKind::SMALLINT:
    case TypeKind::INTEGER:
    case TypeKind::BIGINT:
    case TypeKind::HUGEINT:
    case TypeKind::REAL:
    case TypeKind::DOUBLE:
    case TypeKind::VARCHAR:
      return true;
    case TypeKind::TIMESTAMP:
      return !parquet || timestampPrecision <= 6;
    default:
      return false;
  }
}

// Returns the version of Paimon Java's CommitMessageSerializer as a big-endian
// int, which starts each commit message.
std::string commitMessageVersion() {
  const auto version = folly::Endian::big(PaimonCommitMessage::kVersion);
  std::string bytes(sizeof(version), '\0');
  std::memcpy(bytes.data(), &version, sizeof(version));
  return bytes;
}

#ifdef VELOX_ENABLE_NIMBLE
// Sets the field ID of each node of the file schema but the root as its
// 'paimon.id' attribute, as Paimon Java's ORC writer stamps them.
void setNimbleFieldIds(
    const std::vector<int32_t>& preorderFieldIds,
    dwio::common::WriterOptions& options) {
  auto* nimbleOptions =
      checkedPointerCast<velox::nimble::NimbleWriterOptions>(&options);
  for (uint32_t node = 1; node < preorderFieldIds.size(); ++node) {
    nimbleOptions->schemaAttributes[node] = {
        {std::string(PaimonSpecialFields::kFieldIdAttribute),
         std::to_string(preorderFieldIds[node])},
    };
  }
}
#endif

#ifdef VELOX_ENABLE_PARQUET
// Sets the field IDs of the columns and how to store timestamps over the
// options of the session, so that Paimon Java reads the file.
void setParquetOptions(
    const std::vector<dwio::common::FieldId>& fieldIds,
    std::optional<TimestampPrecision> timestampUnit,
    dwio::common::WriterOptions& options) {
  std::shared_ptr<parquet::ParquetWriterOptions> parquetOptions;
  if (options.formatSpecificOptions == nullptr) {
    parquetOptions = std::make_shared<parquet::ParquetWriterOptions>();
  } else {
    parquetOptions = checkedPointerCast<parquet::ParquetWriterOptions>(
        options.formatSpecificOptions);
  }
  parquetOptions->parquetFieldIds = fieldIds;
  parquetOptions->parquetWriteTimestampUnit =
      timestampUnit.value_or(TimestampPrecision::kNanoseconds);
  parquetOptions->writeInt96AsTimestamp = !timestampUnit.has_value();
  parquetOptions->parquetWriteTimestampTimeZone = std::nullopt;
  options.formatSpecificOptions = std::move(parquetOptions);
}
#endif

// Collects the statistics of the values of the rows of a data file, as Paimon
// Java's writers collect them for the metadata of the file: of a Parquet file
// as Paimon Java takes them from the footer that its Parquet writer makes, and
// of a Nimble file as it collects them from the rows of a file of a format
// without statistics in the footer, such as Avro. Both order values as Java's
// compareTo() does.
//
// TODO: Enable the column statistics of the Nimble writer, and take the
// statistics of a Nimble file from them rather than from its rows.
class ValueStatsCollector {
 public:
  using ColumnStatsMode =
      PaimonInsertTableHandle::WriteOptions::ColumnStatsMode;

  // Collects the statistics of the columns 'columns' of the table of 'handle'
  // in a file in 'format', with the stats mode of each column in 'modes'.
  // 'denseStore' leaves out the columns without statistics, as the
  // 'metadata.stats-dense-store' table option does.
  ValueStatsCollector(
      const PaimonInsertTableHandle& handle,
      dwio::common::FileFormat format,
      const std::vector<std::string>& columns,
      const std::vector<ColumnStatsMode>& modes,
      bool denseStore);

  // Adds the values of 'rows', which have the columns of the statistics.
  void add(const RowVector& rows);

  // Statistics of the values of a data file, as its metadata holds them.
  struct Stats {
    // Statistics of the values of the columns, as Paimon Java's
    // SimpleStatsConverter stores them.
    PaimonCommitMessage::Stats valueStats;
    // Columns that 'valueStats' are of with the 'metadata.stats-dense-store'
    // option, unless they are all the columns of the table.
    std::optional<std::vector<std::string>> valueStatsColumns;
  };

  // Returns the statistics of the values added.
  Stats finish() const;

 private:
  // Statistics of the values of a column.
  struct Column {
    ColumnStatsMode mode{};

    // Paimon precision of a TIMESTAMP column.
    int32_t timestampPrecision{0};

    // Whether the statistics have the number of nulls of the column.
    bool countsNulls{false};

    // Whether the statistics have the minimum and maximum of the column.
    bool hasMinMax{false};

    int64_t numNulls{0};

    // Smallest and largest non-null values added, or nulls before any.
    Variant min{};
    Variant max{};
  };

  // Adds the values of the first 'numRows' rows of 'decoded_', of the C++ type
  // T, to 'column', in the order of 'less'.
  template <typename T, typename Less>
  void addValues(vector_size_t numRows, const Less& less, Column& column);

  // Returns the minimum and maximum of 'column' as its statistics hold them,
  // or nulls if they hold none.
  std::pair<Variant, Variant> bounds(const Column& column, const Type& type)
      const;

  const RowTypePtr rowType_;
  const bool parquet_;
  const bool statsDenseStore_;
  std::vector<Column> columns_;
  // Whether no column has statistics, which then need no values.
  bool disabled_{true};
  DecodedVector decoded_;
};

ValueStatsCollector::ValueStatsCollector(
    const PaimonInsertTableHandle& handle,
    dwio::common::FileFormat format,
    const std::vector<std::string>& columns,
    const std::vector<ColumnStatsMode>& modes,
    bool denseStore)
    : rowType_(selectColumns(*handle.rowType(), columns)),
      parquet_(format == dwio::common::FileFormat::PARQUET),
      statsDenseStore_(denseStore) {
  VELOX_CHECK_EQ(modes.size(), rowType_->size());
  columns_.reserve(rowType_->size());
  for (column_index_t i = 0; i < rowType_->size(); ++i) {
    const auto& type = *rowType_->childAt(i);
    auto& column = columns_.emplace_back(Column{.mode = modes[i]});
    column.timestampPrecision =
        handle.columnType(rowType_->nameOf(i)).precision;
    // The 'none' mode collects nothing, and 'counts' only the number of nulls.
    // The footer of a Parquet file has the statistics of the fields of an
    // ARRAY, MAP or ROW column and none of the column, so Paimon Java takes
    // none of it. hasMinMax() tells the types that have a minimum and maximum.
    const bool nested = type.kind() == TypeKind::ARRAY ||
        type.kind() == TypeKind::MAP || type.kind() == TypeKind::ROW;
    column.countsNulls = column.mode.kind != ColumnStatsMode::Kind::kNone &&
        !(parquet_ && nested);
    column.hasMinMax = column.countsNulls &&
        column.mode.kind != ColumnStatsMode::Kind::kCounts &&
        hasMinMax(type, column.timestampPrecision, parquet_);
    if (column.countsNulls) {
      disabled_ = false;
    }
  }
}

void ValueStatsCollector::add(const RowVector& rows) {
  if (disabled_) {
    return;
  }
  const auto numRows = rows.size();
  for (column_index_t i = 0; i < columns_.size(); ++i) {
    auto& column = columns_[i];
    if (!column.countsNulls) {
      continue;
    }
    decoded_.decode(*rows.childAt(i));
    if (!column.hasMinMax) {
      const auto* nulls = decoded_.nulls();
      column.numNulls += nulls == nullptr
          ? 0
          : static_cast<int64_t>(bits::countNulls(nulls, 0, numRows));
      continue;
    }
    switch (rowType_->childAt(i)->kind()) {
      case TypeKind::BOOLEAN:
        addValues<bool>(numRows, std::less<bool>(), column);
        break;
      case TypeKind::TINYINT:
        addValues<int8_t>(numRows, std::less<int8_t>(), column);
        break;
      case TypeKind::SMALLINT:
        addValues<int16_t>(numRows, std::less<int16_t>(), column);
        break;
      case TypeKind::INTEGER:
        addValues<int32_t>(numRows, std::less<int32_t>(), column);
        break;
      case TypeKind::BIGINT:
        addValues<int64_t>(numRows, std::less<int64_t>(), column);
        break;
      case TypeKind::HUGEINT:
        addValues<int128_t>(numRows, std::less<int128_t>(), column);
        break;
      case TypeKind::REAL:
        addValues<float>(numRows, javaLess<float>, column);
        break;
      case TypeKind::DOUBLE:
        addValues<double>(numRows, javaLess<double>, column);
        break;
      case TypeKind::VARCHAR:
        addValues<StringView>(numRows, std::less<StringView>(), column);
        break;
      case TypeKind::TIMESTAMP:
        addValues<Timestamp>(numRows, std::less<Timestamp>(), column);
        break;
      default:
        VELOX_UNREACHABLE(
            "Paimon statistics have no minimum of: {}",
            rowType_->childAt(i)->toString());
    }
  }
}

template <typename T, typename Less>
void ValueStatsCollector::addValues(
    vector_size_t numRows,
    const Less& less,
    Column& column) {
  // A Variant holds a VARCHAR value as a std::string.
  using Stored =
      std::conditional_t<std::is_same_v<T, StringView>, std::string, T>;
  std::optional<T> min;
  std::optional<T> max;
  for (vector_size_t row = 0; row < numRows; ++row) {
    if (decoded_.isNullAt(row)) {
      ++column.numNulls;
      continue;
    }
    const auto value = decoded_.valueAt<T>(row);
    if (!min.has_value() || less(value, *min)) {
      min = value;
    }
    if (!max.has_value() || less(*max, value)) {
      max = value;
    }
  }
  if (!min.has_value()) {
    return;
  }
  if (column.min.isNull() || less(*min, T(column.min.value<Stored>()))) {
    column.min = Variant(Stored(*min));
  }
  if (column.max.isNull() || less(T(column.max.value<Stored>()), *max)) {
    column.max = Variant(Stored(*max));
  }
}

std::pair<Variant, Variant> ValueStatsCollector::bounds(
    const Column& column,
    const Type& type) const {
  if (!column.hasMinMax || column.min.isNull()) {
    return {};
  }
  if (type.kind() == TypeKind::VARCHAR &&
      column.mode.kind == ColumnStatsMode::Kind::kTruncate) {
    const auto nchars = column.mode.truncateLength;
    auto max = truncateMax(column.max.value<std::string>(), nchars);
    if (!max.has_value()) {
      return {};
    }
    return {
        Variant(
            std::string(
                truncateString(column.min.value<std::string>(), nchars))),
        Variant(std::move(*max))};
  }
  // Paimon Java's Parquet writer stores a TIMESTAMP of a precision of 4 to 6
  // in microseconds.
  if (parquet_ && type.kind() == TypeKind::TIMESTAMP &&
      column.timestampPrecision > kMaxMillisecondTimestampPrecision) {
    const auto toMicros = [](const Variant& value) {
      const auto& timestamp = value.value<Timestamp>();
      return Variant(Timestamp(
          timestamp.getSeconds(),
          timestamp.getNanos() - timestamp.getNanos() % 1'000));
    };
    return {toMicros(column.min), toMicros(column.max)};
  }
  return {column.min, column.max};
}

ValueStatsCollector::Stats ValueStatsCollector::finish() const {
  // Columns that the statistics are of: those that have statistics with the
  // 'metadata.stats-dense-store' option, or else all.
  std::vector<column_index_t> channels;
  for (column_index_t i = 0; i < columns_.size(); ++i) {
    if (!statsDenseStore_ || columns_[i].countsNulls) {
      channels.push_back(i);
    }
  }
  const auto numFields = static_cast<int32_t>(channels.size());
  auto minWriter = PaimonBinaryWriter::row(numFields);
  auto maxWriter = PaimonBinaryWriter::row(numFields);
  std::vector<std::optional<int64_t>> nullCounts;
  for (int32_t field = 0; field < numFields; ++field) {
    const auto& column = columns_[channels[field]];
    const auto& type = *rowType_->childAt(channels[field]);
    const auto [min, max] = bounds(column, type);
    minWriter.writeField(field, min, type, column.timestampPrecision);
    maxWriter.writeField(field, max, type, column.timestampPrecision);
    nullCounts.emplace_back(
        column.countsNulls ? std::optional<int64_t>(column.numNulls)
                           : std::nullopt);
  }
  Stats stats{
      .valueStats =
          {
              .minValues =
                  PaimonBinaryRow::serialize(numFields, minWriter.complete()),
              .maxValues =
                  PaimonBinaryRow::serialize(numFields, maxWriter.complete()),
              .nullCounts = std::move(nullCounts),
          },
      .valueStatsColumns = std::nullopt,
  };
  if (statsDenseStore_ && channels.size() != columns_.size()) {
    stats.valueStatsColumns.emplace();
    for (const auto channel : channels) {
      stats.valueStatsColumns->emplace_back(rowType_->nameOf(channel));
    }
  }
  return stats;
}

// Returns the channels of the key columns of the table of 'handle' in the rows
// of a data file of the table, which have the columns of
// PaimonMergeTreeWriter::keyValueType(): the columns of the table follow
// _VALUE_KIND, whose channel is 'valueKindChannel'.
std::vector<column_index_t> keyChannels(
    const PaimonInsertTableHandle& handle,
    column_index_t valueKindChannel) {
  std::vector<column_index_t> channels;
  for (const auto& key : handle.writeOptions().primaryKeyOptions->keys) {
    channels.emplace_back(
        valueKindChannel + 1 + handle.rowType()->getChildIdx(key));
  }
  return channels;
}

// Returns the Paimon precision of each key column of the table of 'handle'
// that is a TIMESTAMP, and 0 for the other key columns.
std::vector<int32_t> keyTimestampPrecisions(
    const PaimonInsertTableHandle& handle) {
  std::vector<int32_t> precisions;
  for (const auto& key : handle.writeOptions().primaryKeyOptions->keys) {
    precisions.emplace_back(handle.columnType(key).precision);
  }
  return precisions;
}

} // namespace

// Collects what the metadata of a data file of a primary-key table holds about
// its rows, which have the columns of PaimonMergeTreeWriter::keyValueType()
// and are sorted by key but in the postpone bucket: the keys of the first and
// last rows, the statistics of the key columns, which Paimon Java holds for
// all key columns, the range of the sequence numbers and the number of DELETE
// and UPDATE_BEFORE rows.
class PaimonDataSink::KeyStatsCollector {
 public:
  KeyStatsCollector(
      const PaimonInsertTableHandle& handle,
      dwio::common::FileFormat format);

  // Adds 'rows', which come after the rows added before.
  void add(const RowVector& rows);

  // Returns what the metadata holds about the rows added. Call once, after
  // the last add().
  FileMeta::PrimaryKey finish();

 private:
  // Returns the key of row 'row' of 'keys', which have the key columns, as a
  // serialized BinaryRow.
  std::string serializeKey(const RowVector& keys, vector_size_t row);

  // Key columns, in the order of the primary key.
  const RowTypePtr keyType_;
  // Channels of _SEQUENCE_NUMBER and _VALUE_KIND in the rows.
  const column_index_t sequenceNumberChannel_;
  const column_index_t valueKindChannel_;
  // Channels of the key columns of the table in the rows, and the Paimon
  // precision of each that is a TIMESTAMP.
  const std::vector<column_index_t> keyChannels_;
  const std::vector<int32_t> timestampPrecisions_;
  ValueStatsCollector stats_;
  // Keys of the first and last rows added, as serialized BinaryRows.
  std::string minKey_;
  std::string maxKey_;
  int64_t minSequenceNumber_{std::numeric_limits<int64_t>::max()};
  int64_t maxSequenceNumber_{std::numeric_limits<int64_t>::min()};
  // Number of DELETE and UPDATE_BEFORE rows added.
  int64_t numDeletes_{0};
  int64_t numRows_{0};
  DecodedVector decoded_;
};

PaimonDataSink::KeyStatsCollector::KeyStatsCollector(
    const PaimonInsertTableHandle& handle,
    dwio::common::FileFormat format)
    : keyType_(selectColumns(
          *handle.rowType(),
          handle.writeOptions().primaryKeyOptions->keys)),
      sequenceNumberChannel_(
          PaimonMergeTreeWriter::keyValueType(handle)->getChildIdx(
              PaimonSpecialFields::kSequenceNumberColumn)),
      valueKindChannel_(sequenceNumberChannel_ + 1),
      keyChannels_(keyChannels(handle, valueKindChannel_)),
      timestampPrecisions_(keyTimestampPrecisions(handle)),
      stats_(
          handle,
          format,
          handle.writeOptions().primaryKeyOptions->keys,
          handle.writeOptions().primaryKeyOptions->keyStatsModes,
          /*denseStore=*/false) {}

void PaimonDataSink::KeyStatsCollector::add(const RowVector& rows) {
  const auto numRows = rows.size();
  if (numRows == 0) {
    return;
  }
  std::vector<VectorPtr> keyColumns;
  keyColumns.reserve(keyChannels_.size());
  for (const auto channel : keyChannels_) {
    keyColumns.emplace_back(rows.childAt(channel));
  }
  const auto keys = std::make_shared<RowVector>(
      rows.pool(), keyType_, nullptr, numRows, std::move(keyColumns));
  stats_.add(*keys);
  if (numRows_ == 0) {
    minKey_ = serializeKey(*keys, 0);
  }
  maxKey_ = serializeKey(*keys, numRows - 1);

  decoded_.decode(*rows.childAt(sequenceNumberChannel_));
  for (vector_size_t row = 0; row < numRows; ++row) {
    const auto sequenceNumber = decoded_.valueAt<int64_t>(row);
    minSequenceNumber_ = std::min(minSequenceNumber_, sequenceNumber);
    maxSequenceNumber_ = std::max(maxSequenceNumber_, sequenceNumber);
  }
  decoded_.decode(*rows.childAt(valueKindChannel_));
  for (vector_size_t row = 0; row < numRows; ++row) {
    const auto kind = paimonRowKindFromValue(decoded_.valueAt<int8_t>(row));
    if (kind == PaimonRowKind::kUpdateBefore ||
        kind == PaimonRowKind::kDelete) {
      ++numDeletes_;
    }
  }
  numRows_ += numRows;
}

std::string PaimonDataSink::KeyStatsCollector::serializeKey(
    const RowVector& keys,
    vector_size_t row) {
  const auto numKeys = static_cast<int32_t>(keyType_->size());
  auto writer = PaimonBinaryWriter::row(numKeys);
  for (int32_t i = 0; i < numKeys; ++i) {
    decoded_.decode(*keys.childAt(i));
    writer.writeField(
        i, decoded_, row, *keyType_->childAt(i), timestampPrecisions_[i]);
  }
  return PaimonBinaryRow::serialize(numKeys, writer.complete());
}

PaimonDataSink::FileMeta::PrimaryKey
PaimonDataSink::KeyStatsCollector::finish() {
  return {
      .minKey = std::move(minKey_),
      .maxKey = std::move(maxKey_),
      .keyStats = stats_.finish().valueStats,
      .minSequenceNumber = minSequenceNumber_,
      .maxSequenceNumber = maxSequenceNumber_,
      .numDeletes = numDeletes_,
  };
}

void PaimonDataSink::FileMeta::PrimaryKey::copyTo(
    PaimonCommitMessage::DataFile& dataFile) const {
  dataFile.minKey = minKey;
  dataFile.maxKey = maxKey;
  dataFile.keyStats = keyStats;
  dataFile.minSequenceNumber = minSequenceNumber;
  dataFile.maxSequenceNumber = maxSequenceNumber;
  dataFile.deleteRowCount = numDeletes;
}

class PaimonDataSink::FileMetaWriter : public dwio::common::Writer {
 public:
  // Writes with 'writer', collects the statistics of the values and the file
  // indexes of the file of a table of 'handle' in 'format', with memory of
  // 'pool' for the indexes, and calls 'onClose' with what the metadata of the
  // file holds about its rows when it closes the file, with the file indexes
  // in FileMeta::embeddedIndex. The rows of a file of a primary-key table have
  // the columns of PaimonMergeTreeWriter::keyValueType(), and the metadata of
  // the file what it holds about their keys too.
  FileMetaWriter(
      std::unique_ptr<dwio::common::Writer> writer,
      const PaimonInsertTableHandle& handle,
      dwio::common::FileFormat format,
      memory::MemoryPool* pool,
      std::function<void(FileMeta)> onClose)
      : writer_(std::move(writer)),
        onClose_(std::move(onClose)),
        tableType_(handle.rowType()),
        indexWriter_(
            handle.writeOptions().fileIndexes.empty()
                ? nullptr
                : std::make_unique<PaimonFileIndexWriter>(handle, pool)),
        keyCollector_(
            handle.writeOptions().primaryKeyOptions.has_value()
                ? std::make_unique<KeyStatsCollector>(handle, format)
                : nullptr),
        collector_(
            handle,
            format,
            handle.rowType()->names(),
            handle.writeOptions().statsModes,
            handle.writeOptions().statsDenseStore) {
    setState(State::kRunning);
  }

  void write(const VectorPtr& data) override {
    const auto rows = std::dynamic_pointer_cast<RowVector>(data);
    VELOX_CHECK_NOT_NULL(rows);
    if (keyCollector_ != nullptr) {
      keyCollector_->add(*rows);
    }
    addValues(*tableColumns(rows));
    numRows_ += rows->size();
    writer_->write(data);
  }

  void flush() override {
    writer_->flush();
  }

  bool finish() override {
    return writer_->finish();
  }

  std::unique_ptr<dwio::common::FileMetadata> close() override {
    setState(State::kClosed);
    auto metadata = writer_->close();
    auto stats = collector_.finish();
    FileMeta fileMeta{
        .numRows = numRows_,
        .valueStats = std::move(stats.valueStats),
        .valueStatsColumns = std::move(stats.valueStatsColumns),
    };
    if (indexWriter_ != nullptr) {
      fileMeta.embeddedIndex = indexWriter_->serialize();
    }
    if (keyCollector_ != nullptr) {
      fileMeta.primaryKey = keyCollector_->finish();
    }
    onClose_(std::move(fileMeta));
    return metadata;
  }

  void abort() override {
    setState(State::kAborted);
    writer_->abort();
  }

  folly::F14FastMap<std::string, RuntimeMetric> runtimeStats() const override {
    return writer_->runtimeStats();
  }

  uint64_t numDuplicateRows() const override {
    return writer_->numDuplicateRows();
  }

 private:
  // Returns the columns of the table in 'rows': 'rows' themselves for an
  // append-only table, and their last columns for a primary-key table, whose
  // rows have the columns of PaimonMergeTreeWriter::keyValueType().
  RowVectorPtr tableColumns(const RowVectorPtr& rows) const {
    if (keyCollector_ == nullptr) {
      return rows;
    }
    const auto& children = rows->children();
    return std::make_shared<RowVector>(
        rows->pool(),
        tableType_,
        nullptr,
        rows->size(),
        std::vector<VectorPtr>(
            children.end() - tableType_->size(), children.end()));
  }

  // Adds 'rows', which have the columns of the table, to the statistics and
  // the file indexes.
  void addValues(const RowVector& rows) {
    collector_.add(rows);
    if (indexWriter_ != nullptr) {
      indexWriter_->add(rows);
    }
  }

  const std::unique_ptr<dwio::common::Writer> writer_;
  const std::function<void(FileMeta)> onClose_;
  const RowTypePtr tableType_;
  // Null for a table without file indexes.
  const std::unique_ptr<PaimonFileIndexWriter> indexWriter_;
  // Null for an append-only table.
  const std::unique_ptr<KeyStatsCollector> keyCollector_;
  ValueStatsCollector collector_;
  // Number of rows written to the file.
  int64_t numRows_{0};
};

PaimonDataSink::PaimonDataSink(
    RowTypePtr inputType,
    std::shared_ptr<const PaimonInsertTableHandle> insertTableHandle,
    const ConnectorQueryCtx* connectorQueryCtx,
    CommitStrategy commitStrategy,
    std::shared_ptr<const PaimonConfig> paimonConfig,
    const std::string& connectorId,
    FileHandleFactory* fileHandleFactory,
    folly::Executor* ioExecutor)
    : FileDataSink(
          std::move(inputType),
          connectorQueryCtx,
          commitStrategy,
          insertTableHandle->writeOptions().fileFormat,
          paimonConfig->maxPartitionsPerWriters(
              connectorQueryCtx->sessionProperties()),
          columnChannels(
              *insertTableHandle->rowType(),
              insertTableHandle->partitionKeys()),
          dataChannels(*insertTableHandle),
          std::max(insertTableHandle->writeOptions().numBuckets, 0),
          makeBucketFunction(*insertTableHandle),
          makePartitionIdGenerator(
              *insertTableHandle,
              *paimonConfig,
              *connectorQueryCtx),
          dwio::common::getWriterFactory(
              insertTableHandle->writeOptions().fileFormat),
          // The Parquet writer flushes its rows at this size, so that the
          // PaimonRecordWriter of the bucket sees them in the size of the file
          // and rolls the file over. 0, which 'target-file-size' may be, would
          // turn the flushes off.
          static_cast<uint64_t>(std::max<int64_t>(
              insertTableHandle->writeOptions().targetFileSize,
              1)),
          /*partitionKeyAsLowerCase=*/false,
          connectorQueryCtx->spillConfig(),
          // Finishes the writers of the buckets of a primary-key table in one
          // call, as Hive does without a time slice limit.
          /*sortWriterFinishTimeSliceLimitMs=*/
          std::numeric_limits<uint64_t>::max()),
      insertTableHandle_(std::move(insertTableHandle)),
      paimonConfig_(std::move(paimonConfig)),
      fileHandleFactory_(fileHandleFactory),
      ioExecutor_(ioExecutor),
      compactionTableHandle_(makeCompactionTableHandle(
          *insertTableHandle_,
          *paimonConfig_,
          *connectorQueryCtx,
          connectorId)),
      partitionComputer_(makePartitionComputer(
          *insertTableHandle_,
          insertTableHandle_->writeOptions().partitionDefaultName)),
      dataFilePrefix_(makeDataFilePrefix(insertTableHandle_->writeOptions())),
      fileType_(dataFileType(*insertTableHandle_)),
      fieldIdTree_(
          PaimonSpecialFields::fieldIdTree(
              *fileType_,
              dataFileFieldIds(*insertTableHandle_))),
      preorderFieldIds_(
          PaimonSpecialFields::preorderFieldIds(
              *fileType_,
              dataFileFieldIds(*insertTableHandle_))),
      parquetTimestampUnit_(parquetTimestampUnit(*insertTableHandle_)),
      writeBufferPool_(
          insertTableHandle_->writeOptions().primaryKeyOptions.has_value()
              ? std::make_shared<PaimonMergeTreeWriter::BufferPool>(
                    insertTableHandle_->writeOptions()
                        .primaryKeyOptions->writeBufferSize)
              : nullptr) {
  VELOX_USER_CHECK(
      !isCommitRequired(),
      "Paimon writes do not support the commit strategy: {}",
      CommitStrategyName::toName(commitStrategy_));
  const auto expectedInputType = writeInputType(*insertTableHandle_);
  VELOX_USER_CHECK(
      *inputType_ == *expectedInputType,
      "Paimon write input must have the columns of the table and then the "
      "row kind column, if any: {} vs. {}",
      inputType_->toString(),
      expectedInputType->toString());
  if (compactionTableHandle_ != nullptr) {
    VELOX_CHECK_NOT_NULL(fileHandleFactory_);
  }
  if (storageFormat_ == dwio::common::FileFormat::NIMBLE) {
    const auto& rowType = *insertTableHandle_->rowType();
    for (column_index_t i = 0; i < rowType.size(); ++i) {
      if (containsKind(*rowType.childAt(i), TypeKind::HUGEINT)) {
        VELOX_NYI(
            "Paimon writes of Nimble files do not support decimals of a "
            "precision over 18: {}",
            rowType.nameOf(i));
      }
    }
  }
  // PaimonMergeTreeWriter, the writer of a bucket of a primary-key table,
  // sorts its rows by key.
  sortWrite_ = insertTableHandle_->writeOptions().primaryKeyOptions.has_value();
}

DataSink::Stats PaimonDataSink::stats() const {
  auto stats = FileDataSink::stats();
  if (state_ == State::kAborted) {
    return stats;
  }
  for (const auto& writer : bucketWriters_) {
    if (writer.changelogIoStats != nullptr) {
      stats.numWrittenBytes += writer.changelogIoStats->rawBytesWritten();
      stats.writeIOTimeUs += writer.changelogIoStats->writeIOTimeUs();
    }
    // FileDataSink counts the files once the sink is closed.
    if (state_ == State::kClosed) {
      stats.numWrittenFiles +=
          static_cast<uint32_t>(writer.changelogFiles.size());
    }
  }
  return stats;
}

std::vector<std::string> PaimonDataSink::close() {
  SCOPE_FAIL {
    // The table writer does not abort a sink that it failed to close.
    for (size_t i = 0; i < writers_.size(); ++i) {
      const auto& writer = writers_[i];
      if (writer == nullptr ||
          writer->state() == dwio::common::Writer::State::kClosed) {
        continue;
      }
      memory::NonReclaimableSectionGuard nonReclaimableGuard(
          writerInfo_[i]->nonReclaimableSectionHolder.get());
      try {
        writer->abort();
      } catch (const std::exception& e) {
        LOG(WARNING) << "Failed to abort Paimon writer: " << e.what();
      }
    }
    deleteFiles();
  };
  auto messages = FileDataSink::close();
  // The commit of the write takes over the files.
  filePaths_.clear();
  return messages;
}

void PaimonDataSink::abort() {
  // Deletes the files even if a writer fails to abort.
  SCOPE_EXIT {
    deleteFiles();
  };
  FileDataSink::abort();
}

void PaimonDataSink::deleteFiles() {
  for (const auto& path : filePaths_) {
    try {
      const auto fileSystem =
          filesystems::getFileSystem(path, paimonConfig_->config());
      // A compaction may have deleted a file that an earlier one wrote.
      if (fileSystem->exists(path)) {
        deleteQuietly(path, *fileSystem);
      }
    } catch (const std::exception& e) {
      LOG(WARNING) << "Failed to look up Paimon file " << path << ": "
                   << e.what();
    }
  }
  filePaths_.clear();
}

std::unique_ptr<dwio::common::FileSink> PaimonDataSink::createFileSink(
    std::string path,
    memory::MemoryPool* pool,
    io::IoStatistics* ioStats) {
  const auto& filePath = filePaths_.emplace_back(std::move(path));
  return dwio::common::FileSink::create(
      filePath,
      {
          // TODO: Revisit whether the sink should buffer the writes.
          .bufferWrite = false,
          .connectorProperties = paimonConfig_->config(),
          .fileCreateConfig = "",
          .pool = pool,
          .metricLogger = dwio::common::MetricsLog::voidLog(),
          .stats = ioStats,
          .fileSystemStats = fileSystemStats_.get(),
          .storageParameters = {},
      });
}

PaimonCommitMessage::DataFile PaimonDataSink::makeDataFile(
    const std::string& fileName,
    uint64_t fileSize,
    const FileMeta& fileMeta) const {
  static const auto kEmptyRow =
      PaimonBinaryRow::serialize(0, PaimonBinaryWriter::row(0).complete());
  PaimonCommitMessage::DataFile dataFile;
  dataFile.fileName = fileName;
  dataFile.fileSize = static_cast<int64_t>(fileSize);
  dataFile.rowCount = fileMeta.numRows;
  dataFile.minKey = kEmptyRow;
  dataFile.maxKey = kEmptyRow;
  dataFile.keyStats = PaimonCommitMessage::Stats::empty();
  dataFile.valueStats = fileMeta.valueStats;
  dataFile.valueStatsCols = fileMeta.valueStatsColumns;
  dataFile.embeddedIndex = fileMeta.embeddedIndex;
  dataFile.extraFiles = fileMeta.extraFiles;
  dataFile.schemaId = insertTableHandle_->schemaId();
  dataFile.level = 0;
  dataFile.creationTimeMs = LocalTime::now<std::chrono::milliseconds>();
  dataFile.deleteRowCount = 0;
  dataFile.fileSource = PaimonDataFile::Source::kAppend;
  if (const auto& primaryKey = fileMeta.primaryKey) {
    primaryKey->copyTo(dataFile);
  }
  return dataFile;
}

std::vector<std::string> PaimonDataSink::commitMessage() const {
  const auto& writeOptions = insertTableHandle_->writeOptions();
  const auto numPartitionKeys =
      static_cast<int32_t>(insertTableHandle_->partitionKeys().size());
  const auto version = commitMessageVersion();
  std::vector<std::string> messages;
  for (size_t i = 0; i < writerInfo_.size(); ++i) {
    const auto& bucketWriter = bucketWriters_.at(i);
    const auto& recordWriter =
        *checkedPointerCast<const PaimonRecordWriter>(writers_[i].get());
    PaimonCommitMessage message;
    message.dataIncrement.newFiles = recordWriter.dataFiles();
    message.compactIncrement = recordWriter.compactIncrement();
    // A writer writes no data files if the table drops all its rows, but may
    // still compact the files of its bucket, which removes files.
    if (message.dataIncrement.newFiles.empty() &&
        message.compactIncrement.filesToRemove.empty()) {
      // Each write of the buffered rows to changelog files writes data files
      // too.
      VELOX_CHECK(bucketWriter.changelogFiles.empty());
      continue;
    }
    message.partition =
        PaimonBinaryRow::serialize(numPartitionKeys, bucketWriter.partition);
    message.bucket = bucketWriter.bucket;
    // A bucket of restored files that the table had with another number of
    // buckets fails in ensureWriter().
    message.totalBuckets = writeOptions.numBuckets;
    message.dataIncrement.changelogFiles = bucketWriter.changelogFiles;
    messages.emplace_back(version + message.serialize());
  }
  return messages;
}

void PaimonDataSink::computePartitionAndBucketIds(const RowVectorPtr& input) {
  VELOX_CHECK(isPartitioned() || isBucketed());
  if (isPartitioned()) {
    partitionIdGenerator_->run(input, partitionIds_);
  }
  if (isBucketed()) {
    bucketFunction_->partition(*input, bucketIds_);
  }
}

uint32_t PaimonDataSink::ensureWriter(const hive::WriterId& id) {
  if (const auto it = writerIndexMap_.find(id); it != writerIndexMap_.end()) {
    return it->second;
  }
  VELOX_CHECK_EQ(bucketWriters_.size(), writerInfo_.size());

  BucketWriter writer;
  writer.partition = isPartitioned()
      ? partitionComputer_->partitionRow(
            *partitionIdGenerator_->partitionValues(),
            static_cast<vector_size_t>(id.partitionId.value()))
      : std::string(PaimonBinaryWriter::row(0).complete());
  writer.bucket = insertTableHandle_->writeOptions().numBuckets ==
          PaimonInsertTableHandle::WriteOptions::kPostponeBucket
      ? PaimonInsertTableHandle::WriteOptions::kPostponeBucket
      : static_cast<int32_t>(id.bucketId.value_or(0));
  writer.uuid = boost::uuids::to_string(boost::uuids::random_generator()());
  if (insertTableHandle_->writeOptions().restoreBuckets) {
    auto restored =
        insertTableHandle_->restore()->restore(writer.partition, writer.bucket);
    if (restored.totalBuckets.has_value()) {
      checkRestoredBuckets(id, restored.totalBuckets.value());
    }
    VELOX_CHECK_GE(
        restored.maxSequenceNumber,
        -1,
        "Paimon write restore must return a sequence number of -1 or more");
    writer.firstSequenceNumber = restored.maxSequenceNumber + 1;
    // An overwrite replaces the existing files of the bucket, which writes to
    // an append-only table without 'bucket-append-ordered' restore for their
    // sequence numbers only.
    if (compactionTableHandle_ != nullptr && !insertTableHandle_->overwrite()) {
      // A compaction that misses existing files could overlap them in their
      // level, or drop the deletes of their rows, and the compactions of an
      // append-only table would never pick them.
      VELOX_USER_CHECK(
          restored.maxSequenceNumber < 0 || !restored.dataFiles.empty(),
          "Paimon write restore must return the data files of a bucket that "
          "has files when writes compact: max sequence number {}",
          restored.maxSequenceNumber);
      writer.existingFiles = std::move(restored.dataFiles);
    }
  }
  bucketWriters_.emplace_back(std::move(writer));
  return appendWriter(id);
}

void PaimonDataSink::checkRestoredBuckets(
    const hive::WriterId& id,
    int32_t restoredBuckets) const {
  const auto numBuckets = insertTableHandle_->writeOptions().numBuckets;
  // The counts differ after the 'bucket' table option changed since the files
  // of the bucket were written, e.g. ALTER TABLE SET ('bucket' = '8') after
  // writes with 4 buckets. Writes may not mix the two: the existing files of a
  // bucket hold the keys that the old count hashes to it. Paimon Java fails
  // the same way, and an INSERT OVERWRITE rescales the data.
  if (restoredBuckets == numBuckets) {
    return;
  }
  VELOX_CHECK_EQ(id.partitionId.has_value(), isPartitioned());
  std::string target{"table"};
  if (isPartitioned()) {
    // Paimon Java names the partition with the default 'partition.default-name'
    // rather than the table's.
    const auto computer = makePartitionComputer(
        *insertTableHandle_, std::string(kDefaultPartitionName));
    const auto values = computer->partitionValues(
        *partitionIdGenerator_->partitionValues(),
        static_cast<vector_size_t>(id.partitionId.value()));
    const auto& keys = insertTableHandle_->partitionKeys();
    std::vector<std::string> entries;
    entries.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      entries.emplace_back(fmt::format("{}={}", keys[i], values[i]));
    }
    target = fmt::format("partition {{{}}}", folly::join(", ", entries));
  }
  VELOX_USER_FAIL(
      "Try to write {} with a new bucket num {}, but the previous bucket num "
      "is {}. Please switch to batch mode, and perform INSERT OVERWRITE to "
      "rescale current data layout first.",
      target,
      numBuckets,
      restoredBuckets);
}

std::unique_ptr<dwio::common::Writer> PaimonDataSink::createWriterForIndex(
    size_t writerIndex) {
  VELOX_CHECK_LT(writerIndex, writerInfo_.size());
  VELOX_CHECK_LT(writerIndex, ioStats_.size());
  VELOX_CHECK_LT(writerIndex, bucketWriters_.size());
  const auto firstSequenceNumber =
      bucketWriters_[writerIndex].firstSequenceNumber;
  auto createDataFileWriterFn =
      [this, writerIndex](PaimonRecordWriter::DataFileCallback onClose) {
        return createDataFileWriter(writerIndex, std::move(onClose));
      };
  auto getDataFileBytesFn = [this, writerIndex]() {
    return getCurrentFileBytes(writerIndex);
  };
  const auto& info = *writerInfo_[writerIndex];
  std::optional<compact::InlineCompactor::Options> compactionOptions;
  if (compactionTableHandle_ != nullptr) {
    compactionOptions = compact::InlineCompactor::Options{
        .tableHandle = compactionTableHandle_,
        .existingFiles = std::move(bucketWriters_[writerIndex].existingFiles),
        .bucketDirectory = info.writerParameters.targetDirectory(),
        .connectorQueryCtx = connectorQueryCtx_,
        .fileConfig = paimonConfig_,
        .fileHandleFactory = fileHandleFactory_,
        .executor = ioExecutor_,
    };
  }
  if (!insertTableHandle_->writeOptions().primaryKeyOptions.has_value()) {
    // Like the writers of Hive tables, those of append-only tables give memory
    // back only if the query may spill.
    const bool reclaimable = spillConfig_ != nullptr &&
        connectorQueryCtx_->connectorMemoryPool()->reclaimer() != nullptr;
    return std::make_unique<PaimonAppendOnlyWriter>(
        insertTableHandle_,
        firstSequenceNumber,
        reclaimable ? info.writerPool.get() : nullptr,
        info.nonReclaimableSectionHolder.get(),
        std::move(createDataFileWriterFn),
        std::move(getDataFileBytesFn),
        std::move(compactionOptions));
  }
  return std::make_unique<PaimonMergeTreeWriter>(
      insertTableHandle_,
      firstSequenceNumber,
      info.sortPool.get(),
      info.sinkPool.get(),
      info.nonReclaimableSectionHolder.get(),
      connectorQueryCtx_->prefixSortConfig(),
      spillConfig_,
      std::move(createDataFileWriterFn),
      std::move(getDataFileBytesFn),
      /*createChangelogFileWriterFn=*/
      [this, writerIndex]() { return createChangelogFileWriter(writerIndex); },
      /*getChangelogFileBytesFn=*/
      [this, writerIndex]() { return changelogFileBytes(writerIndex); },
      info.spillStats.get(),
      writeBufferPool_,
      std::move(compactionOptions));
}

void PaimonDataSink::setMemoryReclaimers(
    hive::WriterInfo* writerInfo,
    io::IoStatistics* /*ioStats*/) {
  // sortWrite() is true for primary-key tables, whose PaimonMergeTreeWriter
  // buffers rows in the sort pool and sets the reclaimer of that pool. For
  // append-only tables, PaimonAppendOnlyWriter sets that of the writer pool.
  if (!sortWrite() ||
      connectorQueryCtx_->connectorMemoryPool()->reclaimer() == nullptr) {
    return;
  }
  writerInfo->writerPool->setReclaimer(exec::MemoryReclaimer::create());
}

std::unique_ptr<dwio::common::Writer> PaimonDataSink::createDataFileWriter(
    size_t writerIndex,
    PaimonRecordWriter::DataFileCallback onClose) {
  auto& info = writerInfo_[writerIndex];
  const auto& writeOptions = insertTableHandle_->writeOptions();
  const auto fileName = dataFileName(
      writeOptions,
      dataFilePrefix_,
      bucketWriters_[writerIndex].uuid,
      info->fileSequenceNumber);
  // The PaimonRecordWriter of the bucket rolls its files over itself, so
  // rotateWriter() does not advance the number that names the next file. A
  // changelog file may be created while the data file is open, so the data file
  // takes its number now.
  ++info->fileSequenceNumber;
  info->currentWriteFileName = fileName;
  info->currentTargetFileName = fileName;
  auto options = createWriterOptions(writerIndex);

  // Keeps memory from being reclaimed from the writer while it is created.
  memory::NonReclaimableSectionGuard nonReclaimableGuard(
      info->nonReclaimableSectionHolder.get());
  auto writer = writerFactory_->createWriter(
      createFileSink(
          bucketFilePath(info->writerParameters.targetDirectory(), fileName),
          info->sinkPool.get(),
          ioStats_[writerIndex].get()),
      options);
  return std::make_unique<FileMetaWriter>(
      std::move(writer),
      *insertTableHandle_,
      storageFormat_,
      info->sinkPool.get(),
      [this, writerIndex, fileName, onClose = std::move(onClose)](
          FileMeta fileMeta) {
        writeExternalFileIndexes(writerIndex, fileName, fileMeta);
        // The size of the file is known once its writer closed it. The base
        // class finalizes the file again after this, which does nothing.
        auto& writerInfo = *writerInfo_[writerIndex];
        // The writer of a bucket of a primary-key table writes fewer rows than
        // it takes when keys merge.
        writerInfo.currentFileWrittenRows =
            static_cast<uint64_t>(fileMeta.numRows);
        const auto numFiles = writerInfo.writtenFiles.size();
        finalizeWriterFile(writerIndex);
        VELOX_CHECK_EQ(writerInfo.writtenFiles.size(), numFiles + 1);
        onClose(makeDataFile(
            fileName, writerInfo.writtenFiles.back().fileSize, fileMeta));
      });
}

std::unique_ptr<dwio::common::Writer> PaimonDataSink::createChangelogFileWriter(
    size_t writerIndex) {
  auto& info = *writerInfo_[writerIndex];
  auto& writer = bucketWriters_[writerIndex];
  const auto& writeOptions = insertTableHandle_->writeOptions();
  // Changelog files share the UUID and the counter in the names of the data
  // files, as in Paimon Java.
  const auto fileName = dataFileName(
      writeOptions,
      writeOptions.primaryKeyOptions.value().changelogFilePrefix,
      writer.uuid,
      info.fileSequenceNumber);
  ++info.fileSequenceNumber;
  if (writer.changelogIoStats == nullptr) {
    writer.changelogIoStats = std::make_unique<io::IoStatistics>();
  }
  writer.closedChangelogFileBytes = writer.changelogIoStats->rawBytesWritten();
  auto options = createWriterOptions(writerIndex);

  // Keeps memory from being reclaimed from the writer while it is created.
  memory::NonReclaimableSectionGuard nonReclaimableGuard(
      info.nonReclaimableSectionHolder.get());
  auto fileWriter = writerFactory_->createWriter(
      createFileSink(
          bucketFilePath(info.writerParameters.targetDirectory(), fileName),
          info.sinkPool.get(),
          writer.changelogIoStats.get()),
      options);
  return std::make_unique<FileMetaWriter>(
      std::move(fileWriter),
      *insertTableHandle_,
      storageFormat_,
      info.sinkPool.get(),
      [this, writerIndex, fileName](FileMeta fileMeta) {
        writeExternalFileIndexes(writerIndex, fileName, fileMeta);
        bucketWriters_[writerIndex].changelogFiles.emplace_back(
            makeDataFile(fileName, changelogFileBytes(writerIndex), fileMeta));
      });
}

uint64_t PaimonDataSink::changelogFileBytes(size_t writerIndex) const {
  const auto& writer = bucketWriters_.at(writerIndex);
  VELOX_CHECK_NOT_NULL(writer.changelogIoStats);
  return writer.changelogIoStats->rawBytesWritten() -
      writer.closedChangelogFileBytes;
}

void PaimonDataSink::writeExternalFileIndexes(
    size_t writerIndex,
    std::string_view fileName,
    FileMeta& fileMeta) {
  if (!fileMeta.embeddedIndex.has_value() ||
      static_cast<int64_t>(fileMeta.embeddedIndex->size()) <=
          insertTableHandle_->writeOptions().fileIndexInManifestThreshold) {
    return;
  }
  fileMeta.extraFiles.emplace_back(
      writeIndexFile(writerIndex, fileName, *fileMeta.embeddedIndex));
  fileMeta.embeddedIndex.reset();
}

std::string PaimonDataSink::writeIndexFile(
    size_t writerIndex,
    std::string_view fileName,
    std::string_view bytes) {
  const auto& info = writerInfo_[writerIndex];
  auto indexFileName = fmt::format("{}.index", fileName);
  // Leaves the IoStatistics of the writer alone: FileDataSink takes the size
  // of the data file from them after the writer closes the file.
  auto sink = createFileSink(
      bucketFilePath(info->writerParameters.targetDirectory(), indexFileName),
      info->sinkPool.get(),
      /*ioStats=*/nullptr);
  dwio::common::DataBuffer<char> buffer(*info->sinkPool);
  buffer.append(0, bytes.data(), bytes.size());
  sink->write(std::move(buffer));
  sink->close();
  return indexFileName;
}

std::shared_ptr<dwio::common::WriterOptions>
PaimonDataSink::createWriterOptions() const {
  // appendWriter() calls this for the writer it just added.
  return createWriterOptions(writerInfo_.size() - 1);
}

std::shared_ptr<dwio::common::WriterOptions>
PaimonDataSink::createWriterOptions(size_t writerIndex) const {
  VELOX_CHECK_LT(writerIndex, writerInfo_.size());
  const auto& info = *writerInfo_[writerIndex];
  std::shared_ptr<dwio::common::WriterOptions> options =
      writerFactory_->createWriterOptions();
  options->schema = fileType_;
  options->memoryPool = info.writerPool.get();
  options->nonReclaimableSection = info.nonReclaimableSectionHolder.get();
  // The writers of data files give no memory back themselves, so they take no
  // memory reclaimers. The writer pool of an append-only table reclaims memory
  // by closing the file, and that of a primary-key table by spilling the write
  // buffer.
  options->memoryReclaimerFactory =
      []() -> std::unique_ptr<memory::MemoryReclaimer> { return nullptr; };
  // Paimon TIMESTAMP columns hold date-times without a time zone, which data
  // files store as they are.
  options->sessionTimezoneName = "";
  options->adjustTimestampToTimezone = false;
  options->maxTargetFileSizeBytes = maxTargetFileBytes_;

  const auto* session = connectorQueryCtx_->sessionProperties();
  const auto formatScopedConfigs =
      paimonConfig_->formatScopedConfigs(storageFormat_, *session);
  auto sessionFormatOptions = writerFactory_->createFormatOptions(
      formatScopedConfigs.connectorConfig,
      formatScopedConfigs.sessionProperties);
  if (options->formatSpecificOptions == nullptr) {
    options->formatSpecificOptions = std::move(sessionFormatOptions);
  } else if (sessionFormatOptions != nullptr) {
    options->formatSpecificOptions->merge(*sessionFormatOptions);
  }
  options->processConfigs(*paimonConfig_->config(), *session);

  switch (storageFormat_) {
#ifdef VELOX_ENABLE_NIMBLE
    case dwio::common::FileFormat::NIMBLE:
      setNimbleFieldIds(preorderFieldIds_, *options);
      break;
#endif
#ifdef VELOX_ENABLE_PARQUET
    case dwio::common::FileFormat::PARQUET:
      options->compressionKind =
          insertTableHandle_->writeOptions().compressionKind;
      setParquetOptions(fieldIdTree_, parquetTimestampUnit_, *options);
      break;
#endif
    default:
      VELOX_UNSUPPORTED(
          "Paimon writes of this file format are not built in: {}",
          storageFormat_);
  }
  return options;
}

std::string PaimonDataSink::getPartitionName(uint32_t partitionId) const {
  VELOX_CHECK_NOT_NULL(partitionComputer_);
  return partitionComputer_->partitionPath(
      *partitionIdGenerator_->partitionValues(),
      static_cast<vector_size_t>(partitionId));
}

hive::WriterParameters PaimonDataSink::getWriterParameters(
    const std::optional<std::string>& partition,
    std::optional<uint32_t> /*bucketId*/) const {
  // ensureWriter() added the writer, with its bucket, before appendWriter()
  // calls this.
  VELOX_CHECK_EQ(bucketWriters_.size(), writerInfo_.size() + 1);
  const auto& writeOptions = insertTableHandle_->writeOptions();
  std::filesystem::path directory{insertTableHandle_->tablePath()};
  if (writeOptions.dataFilePathDirectory.has_value()) {
    directory /= writeOptions.dataFilePathDirectory.value();
  }
  if (partition.has_value()) {
    directory /= partition.value();
  }
  const auto bucket = bucketWriters_.back().bucket;
  directory /= bucket == PaimonInsertTableHandle::WriteOptions::kPostponeBucket
      ? std::string(kPostponeBucketDirectory)
      : fmt::format("bucket-{}", bucket);
  // Paimon writes add files to the directories of buckets, and an overwrite
  // drops the files it replaces when the engine commits.
  return hive::WriterParameters(
      hive::WriterParameters::UpdateMode::kAppend,
      partition,
      // The name of the first file of the writer: file 0. A writer numbers
      // its files from 0, and createDataFileWriter() names each one by its
      // file sequence number.
      dataFileName(
          writeOptions,
          dataFilePrefix_,
          bucketWriters_.back().uuid,
          /*count=*/0),
      directory.string());
}

bool PaimonDataSink::canRotate() const {
  return false;
}

namespace {

// Returns the row kind of row 'row' of 'kinds', the 'rowkind.field' column
// 'name' if 'shortStrings', or else the row kind column of the write.
PaimonRowKind rowKindAt(
    const DecodedVector& kinds,
    bool shortStrings,
    std::string_view name,
    vector_size_t row) {
  VELOX_USER_CHECK(
      !kinds.isNullAt(row),
      "Paimon row kind column must not be null: {}",
      name);
  if (shortStrings) {
    const auto value = kinds.valueAt<StringView>(row);
    return paimonRowKindFromShortString(
        std::string_view(value.data(), value.size()));
  }
  const auto value = kinds.valueAt<int8_t>(row);
  VELOX_USER_CHECK_GE(
      value, 0, "Paimon row kind must be from 0 to 3: {}", name);
  VELOX_USER_CHECK_LE(
      value, 3, "Paimon row kind must be from 0 to 3: {}", name);
  return static_cast<PaimonRowKind>(value);
}

} // namespace

void PaimonDataSink::appendData(RowVectorPtr input) {
  const auto& handle = *insertTableHandle_;
  const auto& options = handle.writeOptions();
  // The writer of a bucket of a primary-key table takes the row kinds itself.
  if (options.primaryKeyOptions.has_value() ||
      (!options.rowKindField.has_value() &&
       !handle.rowKindColumn().has_value())) {
    hive::FileDataSink::appendData(std::move(input));
    return;
  }
  // The 'rowkind.field' column wins over the row kind column.
  const auto& rowType = *handle.rowType();
  const bool shortStrings = options.rowKindField.has_value();
  const auto& name =
      shortStrings ? *options.rowKindField : *handle.rowKindColumn();
  const DecodedVector kinds(*input->childAt(
      shortStrings ? rowType.getChildIdx(name) : rowType.size()));
  const auto numRows = input->size();
  auto* pool = input->pool();
  auto keptRows = allocateIndices(numRows, pool);
  auto* rawKeptRows = keptRows->asMutable<vector_size_t>();
  vector_size_t numKeptRows{0};
  for (vector_size_t row = 0; row < numRows; ++row) {
    const auto kind = rowKindAt(kinds, shortStrings, name, row);
    if (kind == PaimonRowKind::kDelete) {
      VELOX_USER_CHECK(
          options.ignoreDelete,
          "Paimon write to an append-only table must not have DELETE rows "
          "unless 'ignore-delete' is true");
      continue;
    }
    if (kind == PaimonRowKind::kUpdateBefore) {
      VELOX_USER_CHECK(
          options.ignoreDelete || options.ignoreUpdateBefore,
          "Paimon write to an append-only table must not have UPDATE_BEFORE "
          "rows unless 'ignore-delete' or 'ignore-update-before' is true");
      continue;
    }
    rawKeptRows[numKeptRows++] = row;
  }
  if (numKeptRows == 0) {
    return;
  }
  std::vector<VectorPtr> columns(
      input->children().begin(), input->children().begin() + rowType.size());
  if (numKeptRows < numRows) {
    for (auto& column : columns) {
      column = BaseVector::wrapInDictionary(
          /*nulls=*/nullptr, keptRows, numKeptRows, std::move(column));
    }
  }
  hive::FileDataSink::appendData(
      std::make_shared<RowVector>(
          pool,
          handle.rowType(),
          /*nulls=*/nullptr,
          numKeptRows,
          std::move(columns)));
}

} // namespace facebook::velox::connector::paimon
