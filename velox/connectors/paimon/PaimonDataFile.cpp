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
#include "velox/connectors/paimon/PaimonDataFile.h"

#include <vector>

#include <fmt/format.h>
#include <glog/logging.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon {

std::string bucketFilePath(
    std::string_view bucketDirectory,
    std::string_view fileName) {
  return fmt::format("{}/{}", bucketDirectory, fileName);
}

std::string dataFilePath(
    std::string_view bucketDirectory,
    const PaimonCommitMessage::DataFile& file) {
  if (file.externalPath.has_value()) {
    return *file.externalPath;
  }
  return bucketFilePath(bucketDirectory, file.fileName);
}

PaimonDataFile toPaimonDataFile(
    const PaimonCommitMessage::DataFile& file,
    std::string path) {
  const auto& name = file.fileName;
  PaimonDataFile dataFile;
  dataFile.path = std::move(path);
  // A name without an extension names no format, even if the name is one.
  if (const auto dot = name.rfind('.'); dot != std::string::npos) {
    dataFile.fileFormat = dwio::common::toFileFormat(name.substr(dot + 1));
  }
  VELOX_USER_CHECK_NE(
      dataFile.fileFormat,
      dwio::common::FileFormat::UNKNOWN,
      "Unknown Paimon data file format: {}",
      name);
  dataFile.schemaId = file.schemaId;
  dataFile.size = static_cast<uint64_t>(file.fileSize);
  dataFile.rowCount = static_cast<uint64_t>(file.rowCount);
  dataFile.level = file.level;
  dataFile.minSequenceNumber = file.minSequenceNumber;
  dataFile.maxSequenceNumber = file.maxSequenceNumber;
  dataFile.minKey = file.minKey;
  dataFile.maxKey = file.maxKey;
  dataFile.deleteRowCount = file.deleteRowCount;
  dataFile.creationTimeMs = file.creationTimeMs;
  dataFile.source = file.fileSource.value_or(PaimonDataFile::Source::kAppend);
  return dataFile;
}

void deleteDataFile(
    const std::string& path,
    const PaimonCommitMessage::DataFile& file,
    filesystems::FileSystem& fileSystem) {
  // The directory of 'path' with the slash after it, or empty if 'path' has no
  // slash.
  const auto slash = path.rfind('/');
  const auto directory = slash == std::string::npos
      ? std::string_view{}
      : std::string_view(path).substr(0, slash + 1);
  std::vector<std::string> paths;
  paths.reserve(1 + file.extraFiles.size());
  paths.push_back(path);
  for (const auto& extraFile : file.extraFiles) {
    paths.push_back(fmt::format("{}{}", directory, extraFile));
  }
  for (const auto& filePath : paths) {
    try {
      fileSystem.remove(filePath);
    } catch (const std::exception& e) {
      LOG(WARNING) << "Failed to delete Paimon data file " << filePath << ": "
                   << e.what();
    }
  }
}

} // namespace facebook::velox::connector::paimon
