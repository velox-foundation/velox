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

#include "velox/experimental/fb_dpp/SequenceMerge.h"

#include <deque>

#include <folly/json.h>

#include "velox/common/base/BitUtil.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoder.h"

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;

namespace {

int32_t fieldIndex(const RowType& type, const std::string& name) {
  auto index = type.getChildIdxIfExists(name);
  VELOX_USER_CHECK(
      index.has_value(), "No field {} in {}", name, type.toString());
  return static_cast<int32_t>(*index);
}

std::optional<SequenceMergeConfig::HistoryWindow> parseWindow(
    const folly::dynamic& item) {
  const auto* lookback = item.get_ptr("lookback_days");
  if (lookback == nullptr) {
    VELOX_USER_CHECK(
        item.get_ptr("mutable_days") == nullptr &&
            item.get_ptr("mutable_window_minutes") == nullptr,
        "A sequence with a mutable window must have lookback_days");
    return std::nullopt;
  }
  SequenceMergeConfig::HistoryWindow window;
  window.lookbackDays = static_cast<int32_t>(lookback->asInt());
  VELOX_USER_CHECK_GE(
      window.lookbackDays, 0, "lookback_days must not be negative");
  if (const auto* days = item.get_ptr("mutable_days")) {
    window.mutableDays = static_cast<int32_t>(days->asInt());
  }
  if (const auto* minutes = item.get_ptr("mutable_window_minutes")) {
    window.mutableWindowMinutes = static_cast<int32_t>(minutes->asInt());
    VELOX_USER_CHECK_GE(
        *window.mutableWindowMinutes,
        0,
        "mutable_window_minutes must not be negative");
  }
  return window;
}

} // namespace

bool SequenceMergeConfig::needsQueryTime() const {
  return std::any_of(
      sequences.begin(), sequences.end(), [](const Sequence& sequence) {
        return sequence.window.has_value();
      });
}

// static
SequenceMergeConfig SequenceMergeConfig::parse(
    std::string_view json,
    const RowType& windowsType,
    const RowType& loggedType) {
  const auto object = folly::parseJson(json);
  SequenceMergeConfig config;
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  if (const auto* columns = object.get_ptr("columns")) {
    for (const auto& [name, type] : columns->items()) {
      names.push_back(name.asString());
      const auto& typeName = type.asString();
      VELOX_USER_CHECK(
          typeName == "INTEGER" || typeName == "BIGINT",
          "Sequence Storage trait columns must be INTEGER or BIGINT: {}",
          typeName);
      types.push_back(
          MAP(BIGINT(),
              ARRAY(typeName == "INTEGER" ? TypePtr(INTEGER()) : BIGINT())));
    }
  } else {
    names = {"int_traits", "long_traits"};
    types = {MAP(BIGINT(), ARRAY(INTEGER())), MAP(BIGINT(), ARRAY(BIGINT()))};
  }
  config.valueType = ROW(std::move(names), std::move(types));
  if (const auto* deviceResult = object.get_ptr("device_result")) {
    config.deviceResult = deviceResult->asBool();
  }
  for (const auto& item : object["sequences"]) {
    Sequence sequence;
    sequence.windowsField = fieldIndex(windowsType, item["windows"].asString());
    for (const auto& subfield : item["projected"]) {
      sequence.projected.push_back(subfield.asString());
    }
    sequence.timestamp = item["timestamp"].asString();
    sequence.loggedTimestamp =
        fieldIndex(loggedType, item["logged_timestamp"].asString());
    sequence.cap = static_cast<int32_t>(item["cap"].asInt());
    VELOX_USER_CHECK_GT(sequence.cap, 0, "Sequence merge cap must be positive");
    for (const auto& [field, trait] : item["traits"].items()) {
      sequence.traits.emplace_back(
          fieldIndex(loggedType, field.asString()), trait.asString());
    }
    sequence.window = parseWindow(item);
    config.sequences.push_back(std::move(sequence));
  }
  return config;
}

SequenceMerger::SequenceMerger(
    SequenceMergeConfig config,
    RowTypePtr loggedType)
    : config_(std::move(config)), loggedType_(std::move(loggedType)) {
  std::vector<bool> merged(loggedType_->size());
  for (const auto& sequence : config_.sequences) {
    SequenceBlobSchema schema(config_.valueType, sequence.projected);
    auto timestamps = schema.streams(sequence.timestamp);
    VELOX_USER_CHECK(
        timestamps.kind == TypeKind::BIGINT,
        "Sequence Storage timestamps must be BIGINT: {}",
        sequence.timestamp);
    std::vector<SequenceBlobSchema::TraitStreams> traits;
    for (const auto& [field, trait] : sequence.traits) {
      VELOX_USER_CHECK(!merged[field], "Field merged twice: {}", field);
      merged[field] = true;
      const auto& type = loggedType_->childAt(field);
      VELOX_USER_CHECK(
          type->isArray() &&
              (type->childAt(0)->kind() == TypeKind::INTEGER ||
               type->childAt(0)->kind() == TypeKind::BIGINT),
          "Logged traits must be arrays of INTEGER or BIGINT: {}",
          type->toString());
      traits.push_back(schema.streams(trait));
      VELOX_USER_CHECK(
          traits.back().kind == TypeKind::INTEGER ||
              type->childAt(0)->kind() == TypeKind::BIGINT,
          "A BIGINT trait must merge into an array of BIGINT: {}",
          trait);
    }
    plans_.push_back(
        SequencePlan{
            .schema = std::move(schema),
            .timestamps = timestamps,
            .traits = std::move(traits)});
  }
}

namespace {

GpuArena& deviceArena() {
  static auto* arena =
      new GpuArena(1 << 28, getDeviceAllocator(getDevice()), 1UL << 30);
  return *arena;
}

GpuArena& pinnedArena() {
  static auto* arena =
      new GpuArena(1 << 26, getHostAllocator(getDevice()), 1UL << 28);
  return *arena;
}

// The windows of one sequence for all rows.
class SequenceWindows {
 public:
  // A window of a row.
  struct Window {
    int32_t numEvents{0};
    // The staged timestamps, -1 if not staged.
    int32_t timestampStream{-1};
  };

  // The windows of a row, newest first, and its newest non-empty window.
  struct Row {
    int32_t firstWindow{0};
    int32_t numWindows{0};
    int64_t numEvents{0};
    int32_t newestWindow{-1};
  };

  // Stages the timestamps of every non-empty window if 'allTimestamps',
  // otherwise those of the newest non-empty window of each row.
  SequenceWindows(
      const SequenceBlobSchema::TraitStreams& timestamps,
      const std::vector<SequenceBlobSchema::TraitStreams>& traits,
      bool allTimestamps,
      NimbleBlobDecoder& decoder,
      memory::MemoryPool& pool)
      : timestamps_(timestamps),
        traits_(traits),
        allTimestamps_(allTimestamps),
        decoder_(decoder),
        pool_(pool) {}

  // Parses the windows of the next row and stages the streams of the traits
  // of every window and the timestamps.
  void addRow(const std::vector<std::string_view>& values) {
    Row row{.firstWindow = static_cast<int32_t>(windows_.size())};
    for (const auto& value : values) {
      parseSequenceWindow(value, parsers_.emplace_back(&pool_), streams_);
      Window window;
      window.numEvents = static_cast<int32_t>(
          decodeSingleValue(stream(timestamps_.lengths), pool_));
      if (window.numEvents > 0) {
        if (allTimestamps_ || row.newestWindow < 0) {
          window.timestampStream = decoder_.stage(stream(timestamps_.elements));
        }
        if (row.newestWindow < 0) {
          row.newestWindow = static_cast<int32_t>(windows_.size());
        }
      }
      for (const auto& trait : traits_) {
        traitStreams_.push_back(stageTrait(trait, window));
      }
      row.numEvents += window.numEvents;
      windows_.push_back(window);
      ++row.numWindows;
    }
    rows_.push_back(row);
  }

  const Row& row(int32_t index) const {
    return rows_[index];
  }

  const Window& window(int32_t index) const {
    return windows_[index];
  }

  // The staged stream of trait 'trait' of window 'window', -1 if the trait's
  // part of the window is zeros.
  int32_t traitStream(int32_t window, int32_t trait) const {
    return traitStreams_[window * traits_.size() + trait];
  }

 private:
  std::string_view stream(int32_t index) const {
    return index < streams_.size() ? streams_[index] : std::string_view();
  }

  // Stages the elements of 'trait' in the current window. A trait whose
  // events differ from the timestamps' gets zeros.
  int32_t stageTrait(
      const SequenceBlobSchema::TraitStreams& trait,
      const Window& window) {
    if (window.numEvents == 0) {
      return -1;
    }
    if (decodeSingleValue(stream(trait.lengths), pool_) != window.numEvents ||
        stream(trait.elements).empty()) {
      return -1;
    }
    if (window.timestampStream >= 0 && trait.elements == timestamps_.elements) {
      return window.timestampStream;
    }
    return decoder_.stage(stream(trait.elements));
  }

  const SequenceBlobSchema::TraitStreams& timestamps_;
  const std::vector<SequenceBlobSchema::TraitStreams>& traits_;
  const bool allTimestamps_;
  NimbleBlobDecoder& decoder_;
  memory::MemoryPool& pool_;
  // One parser per window. The staged streams may borrow from them until the
  // decoder's toDevice() returns.
  std::deque<nimble::serde::StreamDataParser> parsers_;
  std::vector<std::string_view> streams_;
  std::vector<Window> windows_;
  std::vector<Row> rows_;
  // The staged stream of each trait of each window.
  std::vector<int32_t> traitStreams_;
};

template <typename T>
WaveBufferPtr toDevice(const std::vector<T>& values, Stream& stream) {
  WaveBufferPtr buffer = deviceArena().allocateBytes(
      std::max<int64_t>(values.size() * sizeof(T), 8));
  if (!values.empty()) {
    stream.hostToDeviceAsync(
        buffer->template as<char>(), values.data(), values.size() * sizeof(T));
  }
  return buffer;
}

// Adds the decode of the storage events [first, end) of trait 'trait' of
// row 'row', in the ascending events of its windows, to 'target'. The part of
// a window where the trait is zeros goes to 'zeroRanges'.
void addStorageRanges(
    const SequenceWindows& windows,
    int32_t row,
    int32_t trait,
    int64_t first,
    int64_t end,
    TypeKind kind,
    char* target,
    int32_t elementBytes,
    NimbleBlobDecoder& decoder,
    std::vector<ZeroRange>& zeroRanges) {
  if (first >= end) {
    return;
  }
  const auto& rowWindows = windows.row(row);
  // The windows are newest first. 'position' is the first event of a window
  // in the ascending events.
  int64_t position = rowWindows.numEvents;
  for (auto w = 0; w < rowWindows.numWindows && position > first; ++w) {
    const auto windowIdx = rowWindows.firstWindow + w;
    const auto& window = windows.window(windowIdx);
    position -= window.numEvents;
    const auto from = std::max(position, first);
    const auto to = std::min(position + window.numEvents, end);
    if (to <= from) {
      continue;
    }
    char* rangeTarget = target + (from - first) * elementBytes;
    const auto count = static_cast<int32_t>(to - from);
    const auto streamIdx = windows.traitStream(windowIdx, trait);
    if (streamIdx < 0) {
      zeroRanges.push_back(ZeroRange{rangeTarget, count, elementBytes});
    } else {
      decoder.add(
          streamIdx,
          static_cast<int32_t>(from - position),
          count,
          kind,
          rangeTarget);
    }
  }
}

constexpr int64_t kDaySeconds = 86'400;

// Sets the window fields of 'task' from 'window'.
void setWindow(
    const std::optional<SequenceMergeConfig::HistoryWindow>& window,
    CutTask& task) {
  task.hasWindow = window.has_value();
  if (!window.has_value()) {
    return;
  }
  task.lookbackSeconds = window->lookbackDays * kDaySeconds;
  task.minuteOverride = window->mutableWindowMinutes.has_value();
  task.mutableSeconds = task.minuteOverride
      ? *window->mutableWindowMinutes * 60L
      : window->mutableDays * kDaySeconds;
}

} // namespace

std::vector<std::unique_ptr<WaveVector>> SequenceMerger::merge(
    const Input& input,
    GpuArena& resultArena,
    GpuArena& metadataArena,
    Stream& stream,
    memory::MemoryPool& pool) const {
  const auto numRows = input.numRows;
  const auto numSequences = static_cast<int32_t>(config_.sequences.size());
  VELOX_CHECK_EQ(input.windows.size(), numSequences);
  VELOX_CHECK_EQ(input.logged.size(), loggedType_->size());
  VELOX_CHECK(
      !config_.needsQueryTime() || input.queryTimes.values != nullptr,
      "A sequence merge with a history window needs the query times");

  // All windows of all sequences go to the device in one copy.
  NimbleBlobDecoder decoder(pool, deviceArena(), pinnedArena());
  std::vector<std::unique_ptr<SequenceWindows>> sequences;
  for (auto i = 0; i < numSequences; ++i) {
    const auto& plan = plans_[i];
    auto& windows = sequences.emplace_back(
        std::make_unique<SequenceWindows>(
            plan.timestamps,
            plan.traits,
            config_.sequences[i].window.has_value(),
            decoder,
            pool));
    VELOX_CHECK_EQ(input.windows[i].size(), numRows);
    for (const auto& rowWindows : input.windows[i]) {
      windows->addRow(rowWindows);
    }
  }
  decoder.toDevice(stream);

  // The storage timestamps of each row and sequence that the cut reads, in
  // ascending time: all of them with a window, else the newest. Then the
  // storage and logged events to keep.
  const int64_t numCuts = static_cast<int64_t>(numSequences) * numRows;
  std::vector<int64_t> storageStarts(numCuts);
  std::vector<int32_t> storageSizes(numCuts);
  int64_t numStorageTimes = 0;
  for (auto i = 0; i < numSequences; ++i) {
    const bool allTimes = config_.sequences[i].window.has_value();
    for (auto row = 0; row < numRows; ++row) {
      const auto cut = i * numRows + row;
      const auto numEvents = sequences.at(i)->row(row).numEvents;
      VELOX_CHECK_LE(numEvents, std::numeric_limits<int32_t>::max());
      storageSizes[cut] = static_cast<int32_t>(numEvents);
      if (allTimes) {
        storageStarts[cut] = numStorageTimes;
        numStorageTimes += numEvents;
      } else if (numEvents > 0) {
        // Only the newest timestamp, at index numEvents - 1, is stored.
        storageStarts[cut] = numStorageTimes - (numEvents - 1);
        ++numStorageTimes;
      }
    }
  }
  auto storageTimes =
      deviceArena().allocate<int64_t>(std::max<int64_t>(numStorageTimes, 1));
  for (auto i = 0; i < numSequences; ++i) {
    const bool allTimes = config_.sequences[i].window.has_value();
    for (auto row = 0; row < numRows; ++row) {
      const auto& rowWindows = sequences[i]->row(row);
      if (rowWindows.numEvents == 0) {
        continue;
      }
      int64_t* rowTimes =
          storageTimes->as<int64_t>() + storageStarts[i * numRows + row];
      if (!allTimes) {
        const auto& newest = sequences[i]->window(rowWindows.newestWindow);
        decoder.add(
            newest.timestampStream,
            newest.numEvents - 1,
            1,
            TypeKind::BIGINT,
            rowTimes + rowWindows.numEvents - 1);
        continue;
      }
      // The windows are newest first.
      int64_t position = rowWindows.numEvents;
      for (auto w = 0; w < rowWindows.numWindows; ++w) {
        const auto& window = sequences[i]->window(rowWindows.firstWindow + w);
        if (window.numEvents == 0) {
          continue;
        }
        position -= window.numEvents;
        decoder.add(
            window.timestampStream,
            0,
            window.numEvents,
            TypeKind::BIGINT,
            rowTimes + position);
      }
    }
  }
  decoder.launch(stream);
  auto startsBuffer = toDevice(storageStarts, stream);
  auto sizesOfStorage = toDevice(storageSizes, stream);
  // loggedKept, storageKept and storageEnd of each cut.
  auto keptBuffer =
      deviceArena().allocate<int32_t>(std::max<int64_t>(3 * numCuts, 1));
  int32_t* deviceKept = keptBuffer->as<int32_t>();
  std::vector<CutTask> cuts;
  for (auto i = 0; i < numSequences; ++i) {
    const auto& sequence = config_.sequences[i];
    CutTask task{
        .timestamps = input.logged[sequence.loggedTimestamp],
        .loggedNulls = input.loggedNulls,
        .storageTimes = storageTimes->as<int64_t>(),
        .storageStarts = startsBuffer->as<int64_t>() + i * numRows,
        .storageSizes = sizesOfStorage->as<int32_t>() + i * numRows,
        .queryTimes = input.queryTimes,
        .lookbackSeconds = 0,
        .mutableSeconds = 0,
        .minuteOverride = false,
        .hasWindow = false,
        .cap = sequence.cap,
        .loggedKept = deviceKept + i * numRows,
        .storageKept = deviceKept + numCuts + i * numRows,
        .storageEnd = deviceKept + 2 * numCuts + i * numRows};
    setWindow(sequence.window, task);
    cuts.push_back(task);
  }
  auto cutBuffer = toDevice(cuts, stream);
  launchSequenceCuts(cutBuffer->as<CutTask>(), numSequences, numRows, stream);
  std::vector<int32_t> kept(3 * numCuts);
  stream.deviceToHostAsync(
      kept.data(), deviceKept, 3 * numCuts * sizeof(int32_t));
  stream.wait();
  const int32_t* loggedKept = kept.data();
  const int32_t* storageKept = kept.data() + numCuts;
  const int32_t* storageEnd = kept.data() + 2 * numCuts;

  // Sizes of the result rows of each sequence, shared by its traits.
  const auto stride = bits::roundUp(numRows, kBlockSize);
  std::vector<int32_t> offsetsAndSizes(2 * stride * numSequences);
  std::vector<int64_t> numElements(numSequences);
  for (auto i = 0; i < numSequences; ++i) {
    int32_t* offsets = offsetsAndSizes.data() + 2 * stride * i;
    for (auto row = 0; row < numRows; ++row) {
      const auto cut = i * numRows + row;
      offsets[row] = static_cast<int32_t>(numElements[i]);
      offsets[stride + row] = storageKept[cut] + loggedKept[cut];
      numElements[i] += offsets[stride + row];
    }
    VELOX_CHECK_LE(numElements[i], std::numeric_limits<int32_t>::max());
  }
  // Velox reads offsets and sizes on the host even for device-only elements.
  auto sizesBuffer = metadataArena.allocate<int32_t>(
      std::max<int64_t>(offsetsAndSizes.size(), 1));
  if (!offsetsAndSizes.empty()) {
    stream.hostToDeviceAsync(
        sizesBuffer->as<char>(),
        offsetsAndSizes.data(),
        offsetsAndSizes.size() * sizeof(int32_t));
  }

  // The result arrays, the decode of the kept storage events of each trait
  // and the outputs that add the logged events.
  std::vector<std::unique_ptr<WaveVector>> results(loggedType_->size());
  std::vector<ZeroRange> zeroRanges;
  std::vector<MergeOutput> outputs;
  std::vector<WaveBufferPtr> narrowBuffers;
  for (auto i = 0; i < numSequences; ++i) {
    const auto& sequence = config_.sequences[i];
    const auto& plan = plans_[i];
    for (auto t = 0; t < sequence.traits.size(); ++t) {
      const auto field = sequence.traits[t].first;
      const auto& elementType = loggedType_->childAt(field)->childAt(0);
      const int32_t elementBytes =
          elementType->kind() == TypeKind::INTEGER ? 4 : 8;
      auto result = std::make_unique<WaveVector>(
          loggedType_->childAt(field), resultArena);
      int64_t sizesOffset =
          static_cast<int64_t>(2 * stride * i) * sizeof(int32_t);
      result->resize(numRows, false, &sizesBuffer, &sizesOffset);
      auto elements = std::make_unique<WaveVector>(elementType, resultArena);
      elements->resize(static_cast<int32_t>(numElements[i]), false);
      char* elementData = elements->values<char>();
      // An INTEGER trait in a BIGINT result is decoded to 32 bits and
      // widened.
      const bool widen =
          plan.traits[t].kind == TypeKind::INTEGER && elementBytes == 8;
      char* storageData = elementData;
      int32_t storageBytes = elementBytes;
      if (widen) {
        narrowBuffers.push_back(
            deviceArena().allocate<int32_t>(
                std::max<int64_t>(numElements[i], 1)));
        storageData = narrowBuffers.back()->as<char>();
        storageBytes = 4;
      }
      for (auto row = 0; row < numRows; ++row) {
        const auto cut = i * numRows + row;
        addStorageRanges(
            *sequences.at(i),
            row,
            t,
            storageEnd[cut] - storageKept[cut],
            storageEnd[cut],
            plan.traits[t].kind,
            storageData +
                static_cast<int64_t>(offsetsAndSizes[2 * stride * i + row]) *
                    storageBytes,
            storageBytes,
            decoder,
            zeroRanges);
      }
      outputs.push_back(
          MergeOutput{
              .logged = input.logged[field],
              .offsets = result->offsets(),
              .sizes = result->sizes(),
              .loggedKept = deviceKept + i * numRows,
              .elements = elementData,
              .narrowStorage = widen
                  ? reinterpret_cast<const int32_t*>(storageData)
                  : nullptr,
              .elementBytes = elementBytes});
      std::vector<std::unique_ptr<WaveVector>> children;
      children.push_back(std::move(elements));
      result->setChildren(std::move(children));
      results[field] = std::move(result);
    }
  }
  decoder.launch(stream);
  auto zeroBuffer = toDevice(zeroRanges, stream);
  launchZeroRanges(
      zeroBuffer->as<ZeroRange>(),
      static_cast<int32_t>(zeroRanges.size()),
      stream);
  auto outputBuffer = toDevice(outputs, stream);
  launchMergeOutputs(
      outputBuffer->as<MergeOutput>(),
      static_cast<int32_t>(outputs.size()),
      numRows,
      stream);
  stream.wait();
  return results;
}

} // namespace facebook::velox::fb_dpp
