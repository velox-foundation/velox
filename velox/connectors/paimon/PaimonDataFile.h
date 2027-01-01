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

#include <string>
#include <string_view>

#include "velox/common/file/FileSystems.h"
#include "velox/connectors/paimon/PaimonCommitMessage.h"
#include "velox/connectors/paimon/PaimonDataFileMeta.h"

namespace facebook::velox::connector::paimon {

/// Returns the path of 'fileName', a data, changelog or index file of the
/// bucket in 'bucketDirectory'.
std::string bucketFilePath(
    std::string_view bucketDirectory,
    std::string_view fileName);

/// Returns the path of 'file', a data file of the bucket in 'bucketDirectory',
/// as Paimon Java's DataFilePathFactory.toPath() does. A file outside the
/// table directory names its own path.
std::string dataFilePath(
    std::string_view bucketDirectory,
    const PaimonCommitMessage::DataFile& file);

/// Returns 'file', a data file at 'path' that a commit message lists, as
/// splits describe the data files to read. Takes the format of the file from
/// the extension of its name, as Paimon Java's DataFileMeta.fileFormat() does.
PaimonDataFile toPaimonDataFile(
    const PaimonCommitMessage::DataFile& file,
    std::string path);

/// Deletes the file 'path' of 'fileSystem', which no commit lists. Logs a
/// failure, as Paimon Java's FileIO.deleteQuietly() does: such a file is only
/// an orphan.
void deleteQuietly(
    const std::string& path,
    filesystems::FileSystem& fileSystem);

/// Deletes 'file', a data file at 'path' that no commit lists, and its extra
/// files, which are next to it, with deleteQuietly(). 'fileSystem' is the file
/// system of 'path'. Deletes one file at a time, as file systems have no batch
/// delete. Paimon Java 1.4.1 leaves the extra files behind as orphans, and
/// newer versions delete them too.
void deleteDataFile(
    const std::string& path,
    const PaimonCommitMessage::DataFile& file,
    filesystems::FileSystem& fileSystem);

} // namespace facebook::velox::connector::paimon
