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

#include <fmt/format.h>
#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include <folly/CPortability.h>

#include "velox/connectors/Connector.h"
#include "velox/connectors/paimon/PaimonDataFileMeta.h"
#include "velox/dwio/common/Options.h"

namespace facebook::velox::connector::paimon {

// PaimonConnectorSplit represents a planner-selected Paimon DataSplit: a
// logical read unit with one or more files from the same partition/bucket.
// Unlike a single-file split, it can group multiple physical files. A bucket
// may produce several splits; a split need not contain every file in it.
//
// The planner supplies the file set and its snapshot identity. Files may
// span LSM levels; when logical merging is needed, the necessary files must
// remain together in the split. The split does not discover files from
// storage or select snapshots.
//
// partitionKeys carries this split's partition values, including nulls,
// rather than the table's partition column declaration. dataFiles carries
// file paths and per-file metadata. PaimonTableHandle separately carries
// the table definition and scan conditions.
//
// rawConvertible indicates that the planner-selected files can be read
// without logical merging. It does not imply support for every file feature:
// deletion vectors and changelog files require their own read semantics.
//
// isStreaming marks the splits of a streaming scan, whose files hold the rows
// of the changes that the scan reads. A read returns all of them, without
// merging the rows of a key or dropping DELETE and UPDATE_BEFORE rows, and the
// rowkind column tells their kinds. Only streaming splits hold changelog files.
//
// beforeFiles marks an incremental split, which reads what changed in a bucket
// between two snapshots. It lists the files that only the older snapshot has,
// and dataFiles those that only the newer snapshot has. A streaming scan plans
// one for an overwrite, which deletes beforeFiles and adds dataFiles. A batch
// scan plans one to compare any two snapshots.
//
// Like Paimon Java, a read of an incremental split of a primary-key table
// merges the files of each snapshot on their own, and drops the DELETE and
// UPDATE_BEFORE rows that the merges pick. A streaming split returns the merged
// rows of beforeFiles as DELETE rows, and then the merged rows of dataFiles. It
// does not compare them, so a key whose row did not change returns both. A read
// of an incremental split of an append-only table returns the rows of dataFiles
// and ignores beforeFiles. Incremental splits ignore rawConvertible.

enum class PaimonTableType {
  kAppendOnly,
  kPrimaryKey,
};

/// Returns the string name of the table type (e.g., "APPEND_ONLY").
std::string paimonTableTypeString(PaimonTableType type);

/// Parses a table type from its string name.
PaimonTableType paimonTableTypeFromString(const std::string& str);

FOLLY_ALWAYS_INLINE std::ostream& operator<<(
    std::ostream& os,
    PaimonTableType type) {
  os << paimonTableTypeString(type);
  return os;
}

} // namespace facebook::velox::connector::paimon

template <>
struct fmt::formatter<facebook::velox::connector::paimon::PaimonTableType>
    : formatter<std::string> {
  auto format(
      facebook::velox::connector::paimon::PaimonTableType type,
      format_context& ctx) const {
    return formatter<std::string>::format(
        facebook::velox::connector::paimon::paimonTableTypeString(type), ctx);
  }
};

namespace facebook::velox::connector::paimon {

/// Logical read unit carrying planner-selected files, partition values,
/// snapshot identity and raw-read eligibility. See the file-level design above.
class PaimonConnectorSplit : public connector::ConnectorSplit {
 public:
  /// @param connectorId Connector identifier.
  /// @param snapshotId Snapshot ID associated with the planner-selected files.
  /// @param tableType Whether this is an append-only or primary-key table.
  /// @param dataFiles Files in this logical split, each with its format. For an
  ///        incremental split, the files that only the newer snapshot has. Only
  ///        incremental splits may have none.
  /// @param partitionKeys Partition key-value pairs. Keys map to partition
  ///        column names; values are nullopt for null partitions.
  /// @param tableBucketNumber Optional bucket identifier for this split.
  /// @param rawConvertible Planner-provided flag indicating that this split
  ///        can be read directly without logical merging.
  /// @param isStreaming Whether a streaming scan planned this split, whose rows
  ///        a read returns unmerged, as Paimon Java's MergeFileSplitRead does.
  /// @param beforeFiles Set only for an incremental split, which reads what
  ///        changed in a bucket between two snapshots: the files that only the
  ///        older snapshot has. For example, an overwrite that replaces files A
  ///        and B with C gives beforeFiles [A, B] and dataFiles [C]. One of the
  ///        two may be empty, but not both.
  PaimonConnectorSplit(
      const std::string& connectorId,
      int64_t snapshotId,
      PaimonTableType tableType,
      const std::vector<PaimonDataFile>& dataFiles,
      std::unordered_map<std::string, std::optional<std::string>> partitionKeys,
      std::optional<int32_t> tableBucketNumber,
      bool rawConvertible = true,
      bool isStreaming = false,
      std::optional<std::vector<PaimonDataFile>> beforeFiles = std::nullopt);

  int64_t snapshotId() const {
    return snapshotId_;
  }

  PaimonTableType tableType() const {
    return tableType_;
  }

  const std::vector<PaimonDataFile>& dataFiles() const {
    return dataFiles_;
  }

  const std::unordered_map<std::string, std::optional<std::string>>&
  partitionKeys() const {
    return partitionKeys_;
  }

  std::optional<int32_t> tableBucketNumber() const {
    return tableBucketNumber_;
  }

  bool rawConvertible() const {
    return rawConvertible_;
  }

  bool isStreaming() const {
    return isStreaming_;
  }

  /// Files that only the older snapshot of an incremental split has, unset for
  /// other splits.
  const std::optional<std::vector<PaimonDataFile>>& beforeFiles() const {
    return beforeFiles_;
  }

  std::string toString() const override;

  folly::dynamic serialize() const override;

  static std::shared_ptr<PaimonConnectorSplit> create(
      const folly::dynamic& obj);

  static void registerSerDe();

 private:
  const int64_t snapshotId_;
  const PaimonTableType tableType_;
  const std::vector<PaimonDataFile> dataFiles_;
  const std::unordered_map<std::string, std::optional<std::string>>
      partitionKeys_;
  const std::optional<int32_t> tableBucketNumber_;
  const bool rawConvertible_;
  const bool isStreaming_;
  const std::optional<std::vector<PaimonDataFile>> beforeFiles_;
};

/// Builder for PaimonConnectorSplit construction.
class PaimonConnectorSplitBuilder {
 public:
  PaimonConnectorSplitBuilder(
      std::string connectorId,
      int64_t snapshotId,
      PaimonTableType tableType)
      : connectorId_(std::move(connectorId)),
        snapshotId_(snapshotId),
        tableType_(tableType) {}

  PaimonConnectorSplitBuilder& addFile(
      std::string filePath,
      dwio::common::FileFormat fileFormat,
      uint64_t fileSize,
      int32_t level = 0);

  PaimonConnectorSplitBuilder& partitionKey(
      std::string name,
      std::optional<std::string> value);

  PaimonConnectorSplitBuilder& tableBucketNumber(int32_t bucketId);

  PaimonConnectorSplitBuilder& rawConvertible(bool value);

  PaimonConnectorSplitBuilder& isStreaming(bool value);

  /// Makes the split an incremental split with 'files' as its beforeFiles.
  PaimonConnectorSplitBuilder& beforeFiles(std::vector<PaimonDataFile> files);

  std::shared_ptr<PaimonConnectorSplit> build();

 private:
  const std::string connectorId_;
  const int64_t snapshotId_;
  const PaimonTableType tableType_;
  std::vector<PaimonDataFile> dataFiles_;
  std::unordered_map<std::string, std::optional<std::string>> partitionKeys_;
  std::optional<int32_t> tableBucketNumber_;
  bool rawConvertible_{true};
  bool isStreaming_{false};
  std::optional<std::vector<PaimonDataFile>> beforeFiles_;
};

} // namespace facebook::velox::connector::paimon
