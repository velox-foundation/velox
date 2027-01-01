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
#include "velox/connectors/paimon/compact/Levels.h"

#include <algorithm>
#include <limits>
#include <tuple>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::connector::paimon::compact {

namespace {

// Sums the on-disk sizes of a run's files.
int64_t totalFileSize(const std::vector<DataFilePtr>& files) {
  int64_t totalSize{0};
  for (const auto& file : files) {
    totalSize += file->fileSize;
  }
  return totalSize;
}

// Returns the number of levels: 'numLevels', or more if 'files' have higher
// levels.
int32_t restoredNumLevels(
    int32_t numLevels,
    const std::vector<DataFilePtr>& files) {
  for (const auto& file : files) {
    VELOX_CHECK_LT(
        file->level,
        std::numeric_limits<int32_t>::max(),
        "Level of a Paimon data file is too large: {}",
        file->fileName);
    numLevels = std::max(numLevels, file->level + 1);
  }
  // The 'num-levels' table option sets the number of levels.
  VELOX_USER_CHECK_GT(
      numLevels, 1, "Paimon tables must have at least 2 levels");
  return numLevels;
}

} // namespace

SortedRun::SortedRun(std::vector<DataFilePtr> files)
    : files_(std::move(files)), totalSize_(totalFileSize(files_)) {}

SortedRun SortedRun::fromSorted(std::vector<DataFilePtr> files) {
  return SortedRun(std::move(files));
}

SortedRun SortedRun::fromUnsorted(
    std::vector<DataFilePtr> files,
    const PaimonKeyComparator& comparator) {
  std::stable_sort(
      files.begin(), files.end(), [&](const auto& left, const auto& right) {
        return comparator.compare(left->minKey, right->minKey) < 0;
      });
  SortedRun run(std::move(files));
  run.validate(comparator);
  return run;
}

void SortedRun::validate(const PaimonKeyComparator& comparator) const {
  for (size_t i = 1; i < files_.size(); ++i) {
    VELOX_CHECK_GT(
        comparator.compare(files_[i]->minKey, files_[i - 1]->maxKey),
        0,
        "Key ranges of Paimon data files of a sorted run overlap: {}, {}",
        files_[i - 1]->fileName,
        files_[i]->fileName);
  }
}

bool Levels::Level0Order::operator()(
    const DataFilePtr& left,
    const DataFilePtr& right) const {
  if (left->maxSequenceNumber != right->maxSequenceNumber) {
    return left->maxSequenceNumber > right->maxSequenceNumber;
  }
  // Keep distinct L0 files even when their sequence bounds and timestamps
  // match. The file name breaks ties in the set, not between rows.
  return std::tie(
             left->minSequenceNumber, left->creationTimeMs, left->fileName) <
      std::tie(
             right->minSequenceNumber, right->creationTimeMs, right->fileName);
}

Levels::Levels(
    const std::vector<DataFilePtr>& files,
    int32_t numLevels,
    PaimonKeyComparator comparator)
    : comparator_(std::move(comparator)),
      numLevels_(restoredNumLevels(numLevels, files)) {
  update({}, files);
}

void Levels::addLevel0File(const DataFilePtr& file) {
  VELOX_CHECK_EQ(file->level, 0);
  const bool inserted = level0_.insert(file).second;
  VELOX_CHECK(
      inserted, "Paimon data file is in level 0 twice: {}", file->fileName);
}

const SortedRun& Levels::runOfLevel(int32_t level) const {
  VELOX_CHECK_GT(level, 0, "Level 0 has no single sorted run");
  VELOX_CHECK_LE(level, maxLevel());
  static const SortedRun kEmptyRun;
  const auto run = levels_.find(level);
  return run == levels_.end() ? kEmptyRun : run->second;
}

int32_t Levels::numSortedRuns() const {
  return static_cast<int32_t>(level0_.size() + levels_.size());
}

int32_t Levels::nonEmptyHighestLevel() const {
  if (!levels_.empty()) {
    return levels_.rbegin()->first;
  }
  return level0_.empty() ? -1 : 0;
}

int64_t Levels::totalFileSize() const {
  int64_t totalSize{0};
  for (const auto& file : level0_) {
    totalSize += file->fileSize;
  }
  for (const auto& [level, run] : levels_) {
    totalSize += run.totalSize();
  }
  return totalSize;
}

std::vector<DataFilePtr> Levels::allFiles() const {
  std::vector<DataFilePtr> files;
  for (const auto& run : levelSortedRuns()) {
    files.insert(files.end(), run.run.files().begin(), run.run.files().end());
  }
  return files;
}

std::vector<LevelSortedRun> Levels::levelSortedRuns() const {
  std::vector<LevelSortedRun> runs;
  runs.reserve(level0_.size() + levels_.size());
  for (const auto& file : level0_) {
    runs.push_back({.level = 0, .run = SortedRun::fromSorted({file})});
  }
  for (const auto& [level, run] : levels_) {
    runs.push_back({.level = level, .run = run});
  }
  return runs;
}

void Levels::update(
    const std::vector<DataFilePtr>& filesToRemove,
    const std::vector<DataFilePtr>& filesToAdd) {
  struct LevelUpdate {
    std::vector<DataFilePtr> filesToRemove;
    std::vector<DataFilePtr> filesToAdd;
  };
  std::map<int32_t, LevelUpdate> updates;
  const auto updateFor = [&](const DataFilePtr& file) -> LevelUpdate& {
    VELOX_CHECK_GE(file->level, 0);
    VELOX_CHECK_LT(
        file->level,
        numLevels_,
        "Level of a Paimon data file is above the highest level: {}",
        file->fileName);
    return updates[file->level];
  };
  for (const auto& file : filesToRemove) {
    updateFor(file).filesToRemove.push_back(file);
  }
  for (const auto& file : filesToAdd) {
    updateFor(file).filesToAdd.push_back(file);
  }
  for (const auto& [level, update] : updates) {
    updateLevel(level, update.filesToRemove, update.filesToAdd);
  }
}

void Levels::updateLevel(
    int32_t level,
    const std::vector<DataFilePtr>& filesToRemove,
    const std::vector<DataFilePtr>& filesToAdd) {
  VELOX_CHECK(!filesToRemove.empty() || !filesToAdd.empty());
  if (level == 0) {
    for (const auto& file : filesToRemove) {
      level0_.erase(file);
    }
    for (const auto& file : filesToAdd) {
      addLevel0File(file);
    }
    return;
  }
  std::vector<DataFilePtr> files;
  for (const auto& file : runOfLevel(level).files()) {
    const bool removed = std::any_of(
        filesToRemove.begin(),
        filesToRemove.end(),
        [&](const auto& removedFile) { return *removedFile == *file; });
    if (!removed) {
      files.emplace_back(file);
    }
  }
  files.insert(files.end(), filesToAdd.begin(), filesToAdd.end());
  if (files.empty()) {
    levels_.erase(level);
  } else {
    levels_.insert_or_assign(
        level, SortedRun::fromUnsorted(std::move(files), comparator_));
  }
}

} // namespace facebook::velox::connector::paimon::compact
