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
#include "velox/connectors/paimon/PaimonConnectorSplit.h"

#include <fmt/format.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {
namespace {

// Names of the fields of the serialized form.
constexpr const char* kIsStreamingKey{"isStreaming"};
constexpr const char* kDataFilesKey{"dataFiles"};
constexpr const char* kBeforeFilesKey{"beforeFiles"};

// Checks that each of 'files' has a format, and both or neither of its smallest
// and largest key.
void checkFiles(const std::vector<PaimonDataFile>& files) {
  for (const auto& file : files) {
    VELOX_CHECK_NE(
        file.fileFormat,
        dwio::common::FileFormat::UNKNOWN,
        "Paimon data file must have a format: {}",
        file.path);
    VELOX_CHECK_EQ(
        file.minKey.has_value(),
        file.maxKey.has_value(),
        "Paimon data file must have both or neither of minKey and maxKey: {}",
        file.path);
  }
}

// Returns 'files' as toString() lists them.
std::string filesString(const std::vector<PaimonDataFile>& files) {
  std::string result;
  for (const auto& file : files) {
    if (!result.empty()) {
      result += ", ";
    }
    result += file.toString();
  }
  return result;
}

// Returns 'files' as serialize() writes them.
folly::dynamic serializeFiles(const std::vector<PaimonDataFile>& files) {
  folly::dynamic filesArray = folly::dynamic::array;
  for (const auto& file : files) {
    filesArray.push_back(file.serialize());
  }
  return filesArray;
}

// Returns the files of 'filesArray', which serializeFiles() wrote.
std::vector<PaimonDataFile> createFiles(const folly::dynamic& filesArray) {
  std::vector<PaimonDataFile> files;
  for (const auto& fileObj : filesArray) {
    files.emplace_back(PaimonDataFile::create(fileObj));
  }
  return files;
}

} // namespace

std::string paimonTableTypeString(PaimonTableType type) {
  switch (type) {
    case PaimonTableType::kAppendOnly:
      return "APPEND_ONLY";
    case PaimonTableType::kPrimaryKey:
      return "PRIMARY_KEY";
    default:
      VELOX_FAIL("Unknown PaimonTableType: {}", static_cast<int>(type));
  }
}

PaimonTableType paimonTableTypeFromString(const std::string& str) {
  if (str == "APPEND_ONLY") {
    return PaimonTableType::kAppendOnly;
  }
  if (str == "PRIMARY_KEY") {
    return PaimonTableType::kPrimaryKey;
  }
  VELOX_FAIL("Unknown PaimonTableType: {}", str);
}

PaimonConnectorSplit::PaimonConnectorSplit(
    const std::string& connectorId,
    int64_t snapshotId,
    PaimonTableType tableType,
    const std::vector<PaimonDataFile>& dataFiles,
    std::unordered_map<std::string, std::optional<std::string>> partitionKeys,
    std::optional<int32_t> tableBucketNumber,
    bool rawConvertible,
    bool isStreaming,
    std::optional<std::vector<PaimonDataFile>> beforeFiles)
    : ConnectorSplit(connectorId),
      snapshotId_(snapshotId),
      tableType_(tableType),
      dataFiles_(dataFiles),
      partitionKeys_(std::move(partitionKeys)),
      tableBucketNumber_(tableBucketNumber),
      rawConvertible_(rawConvertible),
      isStreaming_(isStreaming),
      beforeFiles_(std::move(beforeFiles)) {
  checkFiles(dataFiles_);
  if (!beforeFiles_.has_value()) {
    VELOX_CHECK(
        !dataFiles_.empty(),
        "PaimonConnectorSplit requires non-empty dataFiles");
    return;
  }
  VELOX_CHECK(
      !dataFiles_.empty() || !beforeFiles_->empty(),
      "Paimon incremental split must have data files or before files");
  checkFiles(*beforeFiles_);
}

std::string PaimonConnectorSplit::toString() const {
  const auto beforeFilesString = beforeFiles_.has_value()
      ? fmt::format(", beforeFiles=[{}]", filesString(*beforeFiles_))
      : std::string{};
  return fmt::format(
      "PaimonConnectorSplit[snapshot {}, type {}, rawConvertible {}, "
      "isStreaming {}, connector '{}', dataFiles=[{}]{}]",
      snapshotId_,
      paimonTableTypeString(tableType_),
      rawConvertible_,
      isStreaming_,
      connectorId,
      filesString(dataFiles_),
      beforeFilesString);
}

folly::dynamic PaimonConnectorSplit::serialize() const {
  folly::dynamic obj = folly::dynamic::object;
  obj["name"] = "PaimonConnectorSplit";
  obj["connectorId"] = connectorId;
  obj["snapshotId"] = snapshotId_;
  obj["tableType"] = paimonTableTypeString(tableType_);
  obj["rawConvertible"] = rawConvertible_;
  obj[kIsStreamingKey] = isStreaming_;

  obj[kDataFilesKey] = serializeFiles(dataFiles_);
  if (beforeFiles_.has_value()) {
    obj[kBeforeFilesKey] = serializeFiles(*beforeFiles_);
  }

  folly::dynamic partitionKeysObj = folly::dynamic::object;
  for (const auto& [key, value] : partitionKeys_) {
    partitionKeysObj[key] =
        value.has_value() ? folly::dynamic(value.value()) : nullptr;
  }
  obj["partitionKeys"] = partitionKeysObj;

  obj["tableBucketNumber"] = tableBucketNumber_.has_value()
      ? folly::dynamic(tableBucketNumber_.value())
      : nullptr;

  return obj;
}

// static
std::shared_ptr<PaimonConnectorSplit> PaimonConnectorSplit::create(
    const folly::dynamic& obj) {
  const auto connectorId = obj["connectorId"].asString();
  const auto snapshotId = obj["snapshotId"].asInt();
  const auto tableType = paimonTableTypeFromString(obj["tableType"].asString());
  const auto rawConvertible = obj["rawConvertible"].asBool();
  // Splits serialized before the flag existed lack it, and are batch splits.
  const auto isStreaming = obj.getDefault(kIsStreamingKey, false).asBool();

  const auto dataFiles = createFiles(obj[kDataFilesKey]);
  std::optional<std::vector<PaimonDataFile>> beforeFiles;
  if (const auto* beforeFilesArray = obj.get_ptr(kBeforeFilesKey);
      beforeFilesArray != nullptr) {
    beforeFiles = createFiles(*beforeFilesArray);
  }

  std::unordered_map<std::string, std::optional<std::string>> partitionKeys;
  for (const auto& [key, value] : obj["partitionKeys"].items()) {
    partitionKeys[key.asString()] = value.isNull()
        ? std::nullopt
        : std::optional<std::string>(value.asString());
  }

  const auto tableBucketNumber = obj["tableBucketNumber"].isNull()
      ? std::nullopt
      : std::optional<int32_t>(obj["tableBucketNumber"].asInt());

  return std::make_shared<PaimonConnectorSplit>(
      connectorId,
      snapshotId,
      tableType,
      dataFiles,
      std::move(partitionKeys),
      tableBucketNumber,
      rawConvertible,
      isStreaming,
      std::move(beforeFiles));
}

// static
void PaimonConnectorSplit::registerSerDe() {
  auto& registry = DeserializationRegistryForSharedPtr();
  registry.Register("PaimonConnectorSplit", PaimonConnectorSplit::create);
}

// --- Builder ---

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::addFile(
    std::string filePath,
    dwio::common::FileFormat fileFormat,
    uint64_t fileSize,
    int32_t level) {
  PaimonDataFile meta;
  meta.path = std::move(filePath);
  meta.fileFormat = fileFormat;
  meta.size = fileSize;
  meta.level = level;
  dataFiles_.emplace_back(std::move(meta));
  return *this;
}

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::partitionKey(
    std::string name,
    std::optional<std::string> value) {
  partitionKeys_.emplace(std::move(name), std::move(value));
  return *this;
}

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::tableBucketNumber(
    int32_t bucketId) {
  tableBucketNumber_ = bucketId;
  return *this;
}

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::rawConvertible(
    bool value) {
  rawConvertible_ = value;
  return *this;
}

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::isStreaming(
    bool value) {
  isStreaming_ = value;
  return *this;
}

PaimonConnectorSplitBuilder& PaimonConnectorSplitBuilder::beforeFiles(
    std::vector<PaimonDataFile> files) {
  beforeFiles_ = std::move(files);
  return *this;
}

std::shared_ptr<PaimonConnectorSplit> PaimonConnectorSplitBuilder::build() {
  return std::make_shared<PaimonConnectorSplit>(
      connectorId_,
      snapshotId_,
      tableType_,
      dataFiles_,
      partitionKeys_,
      tableBucketNumber_,
      rawConvertible_,
      isStreaming_,
      beforeFiles_);
}

} // namespace facebook::velox::connector::paimon
