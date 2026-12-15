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

#include "velox/experimental/fb_dpp/tests/SequenceTestData.h"

#include <algorithm>
#include <limits>

#include "velox/common/file/File.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/serializer/Projector.h"
#include "velox/dwio/nimble/serializer/Serializer.h"
#include "velox/dwio/nimble/writer/FlushPolicy.h"
#include "velox/dwio/nimble/writer/Writer.h"
#include "velox/experimental/fb_dpp/SequenceBlob.h"

namespace facebook::velox::fb_dpp::test {

// static
std::pair<std::string, int64_t> SequenceTestData::splitSubfield(
    const std::string& subfield) {
  const auto open = subfield.find("[\"");
  const auto close = subfield.find("\"]");
  return {
      subfield.substr(0, open),
      std::stoll(subfield.substr(open + 2, close - open - 2))};
}

std::string SequenceTestData::makeWindow(
    const WindowTraits& traits,
    const std::vector<std::string>& projected,
    const nimble::EncodingSelectionPolicyCreator& policyCreator) const {
  std::map<std::string, std::map<int64_t, std::vector<int64_t>>> columns;
  nimble::SerializerOptions options;
  options.encodingSelectionPolicyCreator = policyCreator;
  for (const auto& name : valueType_->names()) {
    columns[name];
    options.flatMapColumns[name];
  }
  for (const auto& subfield : projected) {
    const auto [column, key] = splitSubfield(subfield);
    options.flatMapColumns[column].insert(std::to_string(key));
  }
  for (const auto& [subfield, values] : traits) {
    const auto [column, key] = splitSubfield(subfield);
    columns[column][key] = values;
  }
  std::vector<VectorPtr> children;
  for (auto i = 0; i < valueType_->size(); ++i) {
    children.push_back(
        makeColumn(valueType_->childAt(i), columns[valueType_->nameOf(i)]));
  }
  auto row = maker_.rowVector(valueType_->names(), children);
  nimble::Serializer serializer(options, valueType_, pool_);
  std::string serialized;
  serializer.serialize(row, nimble::OrderedRanges::of(0, 1), serialized);
  std::vector<common::Subfield> subfields;
  for (const auto& subfield : projected) {
    subfields.emplace_back(subfield);
  }
  nimble::serde::Projector projector(
      nimble::SchemaReader::getSchema(serializer.schemaBuilder().schemaNodes()),
      subfields,
      pool_,
      {});
  auto buffer = projector.project(serialized);
  std::string result(1, static_cast<char>(kSequenceStorageNimbleHeader));
  for (const auto& range : buffer) {
    result.append(reinterpret_cast<const char*>(range.data()), range.size());
  }
  return result;
}

VectorPtr SequenceTestData::makeColumn(
    const TypePtr& type,
    const std::map<int64_t, std::vector<int64_t>>& keys) const {
  std::vector<int64_t> keyValues;
  std::vector<std::vector<int64_t>> arrays;
  for (const auto& [key, values] : keys) {
    keyValues.push_back(key);
    arrays.push_back(values);
  }
  VectorPtr elements;
  if (type->childAt(1)->childAt(0)->kind() == TypeKind::INTEGER) {
    std::vector<std::vector<int32_t>> narrow;
    for (const auto& values : arrays) {
      narrow.emplace_back(values.begin(), values.end());
    }
    elements = maker_.arrayVector<int32_t>(narrow);
  } else {
    elements = maker_.arrayVector<int64_t>(arrays);
  }
  auto offsets = allocateOffsets(1, pool_);
  auto sizes = allocateSizes(1, pool_);
  sizes->asMutable<vector_size_t>()[0] = keyValues.size();
  return std::make_shared<MapVector>(
      pool_,
      type,
      nullptr,
      1,
      offsets,
      sizes,
      maker_.flatVector<int64_t>(keyValues),
      elements);
}

// static
void SequenceTestData::writeNimbleFile(
    const RowVectorPtr& rows,
    const std::vector<std::string>& flatMapColumns,
    const std::string& path,
    memory::MemoryPool& pool) {
  nimble::WriterOptions options{
      .compressionOptions =
          nimble::CompressionOptions{
              .compressionAcceptRatio = 0,
              .compressionType = nimble::CompressionType::Uncompressed},
      .minStreamChunkRawSize = 0,
      .flushPolicyFactory =
          []() {
            return std::make_unique<nimble::LambdaFlushPolicy>(
                [](const auto&) { return false; },
                [](const auto&) { return true; });
          },
  };
  for (const auto& name : flatMapColumns) {
    options.flatMapColumns[name] = {};
  }
  nimble::Writer writer(
      rows->type(),
      std::make_unique<LocalWriteFile>(path, false, false),
      pool,
      std::move(options));
  writer.write(rows);
  writer.close();
}

// static
std::vector<int64_t> SequenceTestData::expectedRow(
    const std::vector<WindowTraits>& windows,
    const std::vector<int64_t>& loggedTimestamps,
    const std::vector<int64_t>& loggedTrait,
    const std::string& timestamp,
    const std::string& trait,
    int32_t cap,
    const std::optional<std::pair<int64_t, int64_t>>& window) {
  // Storage events in ascending time, with the trait value, or 0 if the
  // trait does not have the events of the timestamps in a window.
  std::vector<int64_t> storageTimes;
  std::vector<int64_t> storageValues;
  for (auto it = windows.rbegin(); it != windows.rend(); ++it) {
    const auto times =
        it->count(timestamp) ? it->at(timestamp) : std::vector<int64_t>{};
    const auto values =
        it->count(trait) ? it->at(trait) : std::vector<int64_t>{};
    for (size_t i = 0; i < times.size(); ++i) {
      storageTimes.push_back(times[i]);
      storageValues.push_back(values.size() == times.size() ? values[i] : 0);
    }
  }
  if (window.has_value()) {
    const auto [startTs, endTs] = *window;
    int64_t begin = 0;
    int64_t end = 0;
    if (startTs < endTs) {
      begin =
          std::lower_bound(storageTimes.begin(), storageTimes.end(), startTs) -
          storageTimes.begin();
      end = std::upper_bound(
                storageTimes.begin() + begin, storageTimes.end(), endTs) -
          storageTimes.begin();
    }
    storageTimes = std::vector<int64_t>(
        storageTimes.begin() + begin, storageTimes.begin() + end);
    storageValues = std::vector<int64_t>(
        storageValues.begin() + begin, storageValues.begin() + end);
  }
  const int64_t boundary = storageTimes.empty() ? 0 : storageTimes.back();
  int32_t loggedSuffix = 0;
  for (auto time : loggedTimestamps) {
    loggedSuffix += time > boundary;
  }
  const int32_t loggedKept = std::min(loggedSuffix, cap);
  const int32_t storageKept =
      std::min<int32_t>(storageTimes.size(), cap - loggedKept);
  std::vector<int64_t> result(
      storageValues.end() - storageKept, storageValues.end());
  for (int32_t i = 0; i < loggedKept; ++i) {
    result.push_back(
        loggedTrait.size() >= loggedKept
            ? loggedTrait[loggedTrait.size() - loggedKept + i]
            : 0);
  }
  return result;
}

// static
std::pair<int64_t, int64_t> SequenceTestData::historyWindow(
    int64_t queryTime,
    const SequenceMergeConfig::HistoryWindow& window) {
  constexpr int64_t kDaySeconds = 86'400;
  const bool minuteOverride = window.mutableWindowMinutes.has_value();
  if (minuteOverride && queryTime <= 0) {
    return {0, 0};
  }
  int64_t endTs = 0;
  if (!minuteOverride) {
    endTs = queryTime - window.mutableDays * kDaySeconds;
  } else {
    const int64_t mutableSeconds = *window.mutableWindowMinutes * 60L;
    endTs = queryTime < std::numeric_limits<int64_t>::min() + mutableSeconds
        ? std::numeric_limits<int64_t>::min()
        : queryTime - mutableSeconds;
    if (endTs <= 0) {
      return {0, 0};
    }
  }
  return {queryTime - window.lookbackDays * kDaySeconds, endTs};
}

} // namespace facebook::velox::fb_dpp::test
