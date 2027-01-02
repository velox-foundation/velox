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

#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoder.h"

#include <atomic>
#include <chrono>
#include <optional>

#include <folly/Synchronized.h>
#include <folly/container/F14Set.h>

#include <cstring>
#include <limits>

#include <folly/futures/Future.h>
#include <gflags/gflags.h>
#include <glog/logging.h>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/experimental/wave/common/ResultStaging.h"
#include "velox/experimental/wave/dwio/decode/DecodeStep.h"
#include "velox/experimental/wave/dwio/decode/ReaderKernel.h"
#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoderKernels.h"
#include "velox/experimental/wave/exec/Wave.h"

// NOLINTNEXTLINE(facebook-hte-PreventUseOfDeclareGflag)
DECLARE_int32(staging_bytes_per_thread);

DEFINE_bool(
    blob_device_parse,
    true,
    "Parse the encoding headers of the streams of a NimbleBlobDecoder on the "
    "device");

DEFINE_bool(
    blob_device_parse_check,
    false,
    "Also parse every stream of a NimbleBlobDecoder on the host and check the "
    "nodes that the device made");

namespace facebook::velox::wave {

uint32_t splitSerializedStreams(
    std::string_view batch,
    nimble::serde::StreamDataParser& parser,
    std::vector<std::string_view>& streams) {
  streams.clear();
  const auto numRows = parser.initialize(batch);
  parser.iterateStreams([&](uint32_t offset, std::string_view data) {
    if (offset >= streams.size()) {
      streams.resize(offset + 1);
    }
    streams[offset] = data;
  });
  return numRows;
}

namespace {

// Returns the bytes of a value of 'type', a 4 or 8 byte integer. 0 for other
// types.
size_t fixedIntegerWidth(nimble::DataType type) {
  switch (type) { // NOLINT(clang-diagnostic-switch-enum)
    case nimble::DataType::Int32:
    case nimble::DataType::Uint32:
      return 4;
    case nimble::DataType::Int64:
    case nimble::DataType::Uint64:
      return 8;
    default:
      return 0;
  }
}

template <typename T>
int64_t loadInteger(const void* value) {
  T result;
  std::memcpy(&result, value, sizeof(T));
  return static_cast<int64_t>(result);
}

// Returns the integer of 'type' at 'value', which does not have to be aligned.
int64_t loadInteger(nimble::DataType type, const void* value) {
  switch (type) { // NOLINT(clang-diagnostic-switch-enum)
    case nimble::DataType::Int8:
      return loadInteger<int8_t>(value);
    case nimble::DataType::Uint8:
      return loadInteger<uint8_t>(value);
    case nimble::DataType::Int16:
      return loadInteger<int16_t>(value);
    case nimble::DataType::Uint16:
      return loadInteger<uint16_t>(value);
    case nimble::DataType::Int32:
      return loadInteger<int32_t>(value);
    case nimble::DataType::Uint32:
      return loadInteger<uint32_t>(value);
    case nimble::DataType::Int64:
    case nimble::DataType::Uint64:
      return loadInteger<int64_t>(value);
    default:
      VELOX_FAIL(
          "Nimble stream of a single value must have integers: {}",
          nimble::toString(type));
  }
}

bool isInteger(nimble::DataType type) {
  switch (type) { // NOLINT(clang-diagnostic-switch-enum)
    case nimble::DataType::Int8:
    case nimble::DataType::Uint8:
    case nimble::DataType::Int16:
    case nimble::DataType::Uint16:
    case nimble::DataType::Int32:
    case nimble::DataType::Uint32:
    case nimble::DataType::Int64:
    case nimble::DataType::Uint64:
      return true;
    default:
      return false;
  }
}

} // namespace

int64_t decodeSingleValue(std::string_view stream, memory::MemoryPool& pool) {
  if (stream.empty()) {
    return 0;
  }
  // One row is mostly a Constant encoding, whose value is after the prefix.
  // Reading it here saves making an Encoding for each stream.
  auto body = stream;
  const auto prefix = nimble::EncodingPrefix::consume(body, /*useVarint=*/true);
  const auto dataType = nimble::EncodingPrefix::dataType(prefix);
  if (nimble::EncodingPrefix::encodingType(prefix) ==
          nimble::EncodingType::Constant &&
      body.size() == fixedIntegerWidth(dataType)) {
    VELOX_CHECK_EQ(
        nimble::EncodingPrefix::readRowCount(prefix, /*useVarint=*/true), 1);
    return loadInteger(dataType, body.data());
  }
  VELOX_CHECK(
      isInteger(dataType),
      "Nimble stream of a single value must have integers: {}",
      nimble::toString(dataType));
  nimble::Encoding::Options options;
  options.useVarintRowCount = true;
  nimble::EncodingFactory factory(options);
  auto encoding = factory.create(pool, stream, nullptr);
  VELOX_CHECK_EQ(encoding->rowCount(), 1);
  // materialize() writes a value of the type of the stream.
  uint64_t value = 0;
  encoding->materialize(1, &value);
  return loadInteger(dataType, &value);
}

namespace {

// Readers may read a few bytes past the end of a stream.
constexpr int32_t kStreamPadding = 16;

// The rows per thread of a decode op are 16 bits.
constexpr int32_t kMaxRangeRows =
    std::numeric_limits<uint16_t>::max() * kBlockSize;

} // namespace

NimbleBlobDecoder::NimbleBlobDecoder(
    memory::MemoryPool& pool,
    GpuArena& deviceArena,
    GpuArena& pinnedArena)
    : pool_(pool), deviceArena_(deviceArena), pinnedArena_(pinnedArena) {}

NimbleBlobDecoder::~NimbleBlobDecoder() {
  for (auto& event : enqueued_) {
    try {
      event->wait();
    } catch (const std::exception& e) {
      LOG(ERROR) << "Error in waiting for a NimbleBlobDecoder: " << e.what();
    }
  }
}

void NimbleBlobDecoder::recordEnqueued(Stream& stream) {
  enqueued_.emplace_back(std::make_unique<Event>())->record(stream);
}

namespace {
std::atomic<int64_t> stagedStreams{0};
std::atomic<int64_t> addedRanges{0};
std::atomic<int64_t> prepareOps{0};
std::atomic<int64_t> launches{0};
std::atomic<int64_t> launchedOps{0};
folly::Synchronized<folly::F14FastSet<int32_t>> accessorIds;
std::atomic<int64_t> numNodes{0};
std::atomic<int64_t> numPrepareFunctions{0};
std::atomic<int64_t> numStagedBytes{0};
std::atomic<int64_t> stageNanos{0};
std::atomic<int64_t> toDeviceNanos{0};
std::atomic<int64_t> addNanos{0};
std::atomic<int64_t> launchNanos{0};
std::atomic<int64_t> deviceParsedStreams{0};
std::atomic<int64_t> hostParsedStreams{0};
std::atomic<int64_t> deviceParseFallbacks{0};

// The accessors and prepare functions of a shape of encoding tree, from a host
// parse of its first stream.
struct ShapeInfo {
  int32_t accessorsId;
  // The prepare nodes and the accessors id of their prepare functions.
  std::vector<std::pair<int32_t, int32_t>> prepares;
};

folly::Synchronized<folly::F14FastMap<uint64_t, ShapeInfo>>& shapeRegistry() {
  static auto* shapes =
      new folly::Synchronized<folly::F14FastMap<uint64_t, ShapeInfo>>();
  return *shapes;
}

// Adds the nanoseconds since its construction to 'total'.
class NanoTimer {
 public:
  explicit NanoTimer(std::atomic<int64_t>& total)
      : total_(total), start_(std::chrono::steady_clock::now()) {}
  ~NanoTimer() {
    total_ += std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - start_)
                  .count();
  }

 private:
  std::atomic<int64_t>& total_;
  const std::chrono::steady_clock::time_point start_;
};

folly::Synchronized<std::vector<DecodeSignature>>& launchedSignatures() {
  static auto* signatures =
      new folly::Synchronized<std::vector<DecodeSignature>>();
  return *signatures;
}
} // namespace

// static
NimbleBlobDecoder::Stats NimbleBlobDecoder::stats() {
  return Stats{
      .stagedStreams = stagedStreams,
      .ranges = addedRanges,
      .prepareOps = prepareOps,
      .launches = launches,
      .ops = launchedOps,
      .distinctAccessors = static_cast<int64_t>(accessorIds.rlock()->size()),
      .nodes = numNodes,
      .prepareFunctions = numPrepareFunctions,
      .stagedBytes = numStagedBytes,
      .stageNanos = stageNanos,
      .toDeviceNanos = toDeviceNanos,
      .addNanos = addNanos,
      .launchNanos = launchNanos,
      .deviceParsedStreams = deviceParsedStreams,
      .hostParsedStreams = hostParsedStreams,
      .deviceParseFallbacks = deviceParseFallbacks,
      .shapes = static_cast<int64_t>(shapeRegistry().rlock()->size())};
}

int32_t NimbleBlobDecoder::stage(std::string_view data) {
  NanoTimer timer(stageNanos);
  ++stagedStreams;
  VELOX_CHECK_NULL(data_, "Call stage() before toDevice()");
  VELOX_CHECK(!data.empty(), "Serialized Nimble stream must not be empty");
  StagedStream staged;
  staged.data = data;
  staged_.push_back(std::move(staged));
  return static_cast<int32_t>(staged_.size() - 1);
}

void NimbleBlobDecoder::toDevice(Stream& stream) {
  VELOX_CHECK_NULL(data_, "toDevice() must be called only once");
  NanoTimer timer(toDeviceNanos);
  if (FLAGS_blob_device_parse && toDeviceParsed(stream)) {
    return;
  }
  toDeviceHostParsed(stream);
}

bool NimbleBlobDecoder::toDeviceParsed(Stream& stream) {
  const auto numStreams = static_cast<int32_t>(staged_.size());
  if (numStreams == 0) {
    return false;
  }
  // The stream bytes, then a fixed size slot for the chunk and nodes of each.
  std::vector<blob::ParseSlot> slots(numStreams);
  int64_t fill = 0;
  for (auto i = 0; i < numStreams; ++i) {
    auto& staged = staged_[i];
    staged.dataOffset = fill;
    slots[i].dataOffset = fill;
    slots[i].size = static_cast<int64_t>(staged.data.size());
    fill += bits::roundUp(staged.data.size() + kStreamPadding, sizeof(int64_t));
  }
  const int64_t dataBytes = fill;
  for (auto i = 0; i < numStreams; ++i) {
    staged_[i].descriptorOffset = fill;
    slots[i].descriptorOffset = fill;
    fill += bits::roundUp(blob::kParsedDescriptorBytes, sizeof(int64_t));
  }
  numStagedBytes += dataBytes;
  pinned_ = pinnedArena_.allocateBytes(dataBytes);
  copyStreams(pinned_->as<char>());
  data_ = deviceArena_.allocateBytes(fill);
  stream.hostToDeviceAsync(data_->as<char>(), pinned_->as<char>(), dataBytes);
  auto deviceSlots = deviceArena_.allocate<blob::ParseSlot>(numStreams);
  stream.hostToDeviceAsync(
      deviceSlots->as<char>(),
      slots.data(),
      numStreams * sizeof(blob::ParseSlot));
  auto deviceHeaders =
      deviceArena_.allocate<nimble_header::ParsedHeader>(numStreams);
  blob::parseHeaders(
      blob::ParseParams{
          .slots = deviceSlots->as<blob::ParseSlot>(),
          .numStreams = numStreams,
          .data = data_->as<char>(),
          .results = deviceHeaders->as<nimble_header::ParsedHeader>()},
      stream);
  std::vector<nimble_header::ParsedHeader> headers(numStreams);
  stream.deviceToHostAsync(
      headers.data(),
      deviceHeaders->as<char>(),
      numStreams * sizeof(nimble_header::ParsedHeader));
  stream.wait();
  for (const auto& header : headers) {
    if (header.status != nimble_header::kOk) {
      ++deviceParseFallbacks;
      return false;
    }
  }
  if (FLAGS_blob_device_parse_check) {
    checkDeviceParse(slots, stream);
  }
  int64_t auxFill = 0;
  for (auto i = 0; i < numStreams; ++i) {
    const auto& header = headers[i];
    const auto& shape = shapeOf(i, header);
    auto& staged = staged_[i];
    staged.accessorsId = shape.accessorsId;
    staged.numRows = header.numRows;
    staged.auxOffset = auxFill;
    streams_.push_back(
        blob::StreamDesc{
            .dataOffset = staged.dataOffset,
            .descriptorOffset = staged.descriptorOffset,
            .auxOffset = auxFill,
            .firstPrepare = shape.firstPrepare,
            .numPrepare = shape.numPrepare});
    auxFill += header.auxBytes;
    numNodes += header.numNodes;
  }
  deviceParsedStreams += numStreams;
  aux_ = deviceArena_.allocateBytes(std::max<int64_t>(auxFill, 8));
  uploadStreams(stream);
  return true;
}

const NimbleBlobDecoder::DecoderShape& NimbleBlobDecoder::shapeOf(
    int32_t index,
    const nimble_header::ParsedHeader& header) {
  if (auto it = shapes_.find(header.shapeKey); it != shapes_.end()) {
    return it->second;
  }
  std::optional<ShapeInfo> info;
  shapeRegistry().withRLock([&](const auto& shapes) {
    if (auto it = shapes.find(header.shapeKey); it != shapes.end()) {
      info = it->second;
    }
  });
  if (!info.has_value()) {
    // The first stream of a shape gives the accessors and prepare functions
    // that the kernel is compiled with.
    EncodedStream parsed;
    NimbleStream::parseSerialized(staged_[index].data, &pool_, parsed);
    ++hostParsedStreams;
    const auto hostKey = nimble_header::HeaderParser::shapeKey(
        parsed.nodes.data(),
        static_cast<int32_t>(parsed.nodes.size()),
        parsed.prepareNodes.data(),
        static_cast<int32_t>(parsed.prepareNodes.size()));
    VELOX_CHECK_EQ(
        hostKey,
        header.shapeKey,
        "The device parse of a Nimble stream differs from the host parse: {}",
        parsed.accessorList());
    info = ShapeInfo{.accessorsId = accessorListId(parsed.accessorList())};
    for (auto nodeIdx : parsed.prepareNodes) {
      info->prepares.emplace_back(
          nodeIdx, accessorListId(parsed.prepareFunction(nodeIdx)));
    }
    numPrepareFunctions += parsed.prepareNodes.size();
    shapeRegistry().wlock()->emplace(header.shapeKey, *info);
  }
  DecoderShape shape{
      .accessorsId = info->accessorsId,
      .firstPrepare = static_cast<int32_t>(prepares_.size()),
      .numPrepare = static_cast<int32_t>(info->prepares.size())};
  for (const auto& [nodeIdx, accessorsId] : info->prepares) {
    prepares_.push_back(
        {nodeIdx, templateFor(DecodeStep::kEncodedPrepare, accessorsId)});
  }
  return shapes_.emplace(header.shapeKey, shape).first->second;
}

void NimbleBlobDecoder::checkDeviceParse(
    const std::vector<blob::ParseSlot>& slots,
    Stream& stream) const {
  const int64_t begin = slots.front().descriptorOffset;
  const int64_t slotBytes =
      bits::roundUp(blob::kParsedDescriptorBytes, sizeof(int64_t));
  std::vector<char> descriptors(slots.size() * slotBytes);
  stream.deviceToHostAsync(
      descriptors.data(), data_->as<char>() + begin, descriptors.size());
  stream.wait();
  for (size_t i = 0; i < slots.size(); ++i) {
    EncodedStream parsed;
    NimbleStream::parseSerialized(staged_[i].data, &pool_, parsed);
    int32_t streamAux = 0;
    for (auto nodeIdx : parsed.prepareNodes) {
      auto& node = parsed.nodes[nodeIdx];
      node.aux = streamAux;
      streamAux += bits::roundUp(parsed.auxBytes(node), sizeof(int64_t));
    }
    const char* descriptor = descriptors.data() + i * slotBytes;
    const auto* chunk = reinterpret_cast<const ChunkDesc*>(descriptor);
    VELOX_CHECK_EQ(chunk->root, parsed.chunks[0].root);
    VELOX_CHECK_EQ(
        std::memcmp(
            descriptor + sizeof(ChunkDesc),
            parsed.nodes.data(),
            parsed.nodes.size() * sizeof(EncodingNode)),
        0,
        "Nodes parsed on the device differ from the host parse: stream {}, {}",
        i,
        parsed.accessorList());
  }
}

void NimbleBlobDecoder::toDeviceHostParsed(Stream& stream) {
  hostParsed_.resize(staged_.size());
  for (size_t i = 0; i < staged_.size(); ++i) {
    NimbleStream::parseSerialized(staged_[i].data, &pool_, hostParsed_[i]);
    VELOX_USER_CHECK(
        !hostParsed_[i].hasNulls,
        "NimbleBlobDecoder does not support streams with nulls");
    staged_[i].numRows = hostParsed_[i].numRows;
  }
  hostParsedStreams += staged_.size();
  int64_t fill = 0;
  int64_t auxFill = 0;
  for (size_t i = 0; i < staged_.size(); ++i) {
    staged_[i].dataOffset = fill;
    fill += static_cast<int64_t>(bits::roundUp(
        hostParsed_[i].decompressedOffset() +
            hostParsed_[i].decompressed.size() + kStreamPadding,
        sizeof(int64_t)));
  }
  for (size_t i = 0; i < staged_.size(); ++i) {
    auto& staged = staged_[i];
    auto& parsed = hostParsed_[i];
    staged.descriptorOffset = fill;
    fill += static_cast<int64_t>(
        sizeof(ChunkDesc) + parsed.nodes.size() * sizeof(EncodingNode));
    staged.auxOffset = auxFill;
    int32_t streamAux = 0;
    for (auto nodeIdx : parsed.prepareNodes) {
      auto& node = parsed.nodes[nodeIdx];
      node.aux = streamAux;
      streamAux += bits::roundUp(parsed.auxBytes(node), sizeof(int64_t));
    }
    auxFill += streamAux;
    staged.accessorsId = accessorListId(parsed.accessorList());
    blob::StreamDesc desc{
        .dataOffset = staged.dataOffset,
        .descriptorOffset = staged.descriptorOffset,
        .auxOffset = staged.auxOffset,
        .firstPrepare = static_cast<int32_t>(prepares_.size()),
        .numPrepare = static_cast<int32_t>(parsed.prepareNodes.size())};
    numNodes += parsed.nodes.size();
    numPrepareFunctions += parsed.prepareNodes.size();
    for (auto nodeIdx : parsed.prepareNodes) {
      prepares_.push_back(
          {nodeIdx,
           templateFor(
               DecodeStep::kEncodedPrepare,
               accessorListId(parsed.prepareFunction(nodeIdx)))});
    }
    streams_.push_back(desc);
  }
  numStagedBytes += fill;
  pinned_ = pinnedArena_.allocateBytes(std::max<int64_t>(fill, 8));
  copyStreams(pinned_->as<char>());
  for (size_t i = 0; i < staged_.size(); ++i) {
    char* descriptor = pinned_->as<char>() + staged_[i].descriptorOffset;
    std::memcpy(descriptor, hostParsed_[i].chunks.data(), sizeof(ChunkDesc));
    std::memcpy(
        descriptor + sizeof(ChunkDesc),
        hostParsed_[i].nodes.data(),
        hostParsed_[i].nodes.size() * sizeof(EncodingNode));
  }
  data_ = deviceArena_.allocateBytes(std::max<int64_t>(fill, 8));
  aux_ = deviceArena_.allocateBytes(std::max<int64_t>(auxFill, 8));
  if (fill > 0) {
    stream.hostToDeviceAsync(data_->as<char>(), pinned_->as<char>(), fill);
  }
  uploadStreams(stream);
}

void NimbleBlobDecoder::uploadStreams(Stream& stream) {
  deviceStreams_ = deviceArena_.allocate<blob::StreamDesc>(
      std::max<int64_t>(streams_.size(), 1));
  devicePrepares_ = deviceArena_.allocate<blob::PrepareRef>(
      std::max<int64_t>(prepares_.size(), 1));
  if (!streams_.empty()) {
    stream.hostToDeviceAsync(
        deviceStreams_->as<char>(),
        streams_.data(),
        streams_.size() * sizeof(blob::StreamDesc));
  }
  if (!prepares_.empty()) {
    stream.hostToDeviceAsync(
        devicePrepares_->as<char>(),
        prepares_.data(),
        prepares_.size() * sizeof(blob::PrepareRef));
  }
  recordEnqueued(stream);
}

void NimbleBlobDecoder::copyStream(int32_t index, char* destination) const {
  const auto& staged = staged_[index];
  char* start = destination + staged.dataOffset;
  std::memcpy(start, staged.data.data(), staged.data.size());
  if (hostParsed_.empty()) {
    // Parsed on the device: the bytes and the padding.
    std::memset(
        start + staged.data.size(),
        0,
        bits::roundUp(staged.data.size() + kStreamPadding, sizeof(int64_t)) -
            staged.data.size());
    return;
  }
  const auto& parsed = hostParsed_[index];
  std::memset(
      start + staged.data.size(),
      0,
      parsed.decompressedOffset() - staged.data.size());
  std::memcpy(
      start + parsed.decompressedOffset(),
      parsed.decompressed.data(),
      parsed.decompressed.size());
  std::memset(
      start + parsed.decompressedOffset() + parsed.decompressed.size(),
      0,
      kStreamPadding);
}

void NimbleBlobDecoder::copyStreams(char* destination) const {
  // The calling thread copies the last shard.
  std::vector<folly::Future<folly::Unit>> futures;
  size_t begin = 0;
  int64_t shardBytes = 0;
  for (size_t i = 0; i < staged_.size(); ++i) {
    shardBytes += static_cast<int64_t>(staged_[i].data.size());
    if (shardBytes < FLAGS_staging_bytes_per_thread && i + 1 < staged_.size()) {
      continue;
    }
    const size_t end = i + 1;
    auto copy = [this, destination, begin, end]() {
      for (auto j = begin; j < end; ++j) {
        copyStream(static_cast<int32_t>(j), destination);
      }
    };
    if (end == staged_.size()) {
      copy();
    } else {
      futures.push_back(folly::via(WaveStream::copyExecutor(), copy));
    }
    begin = end;
    shardBytes = 0;
  }
  // All copies must be done before an error is thrown, since they use 'this'.
  for (auto& result : folly::collectAll(std::move(futures)).get()) {
    result.throwUnlessValue();
  }
}

void NimbleBlobDecoder::add(
    int32_t index,
    int32_t first,
    int32_t count,
    TypeKind kind,
    void* result) {
  NanoTimer timer(addNanos);
  VELOX_CHECK_NOT_NULL(data_, "Call toDevice() before add()");
  VELOX_CHECK(kind == TypeKind::INTEGER || kind == TypeKind::BIGINT);
  VELOX_CHECK_GE(index, 0);
  VELOX_CHECK_LT(index, staged_.size());
  VELOX_CHECK_GE(first, 0);
  VELOX_CHECK_GE(count, 0);
  VELOX_CHECK_LE(static_cast<int64_t>(first) + count, numRows(index));
  VELOX_CHECK_LE(count, kMaxRangeRows);
  const auto& staged = staged_[index];
  ++addedRanges;
  prepareOps += streams_[index].numPrepare;
  launchedOps += streams_[index].numPrepare + 1;
  ranges_.push_back(
      {index,
       first,
       count,
       templateFor(
           kind == TypeKind::INTEGER ? DecodeStep::kSelective32
                                     : DecodeStep::kSelective64,
           staged.accessorsId),
       result});
}

int32_t NimbleBlobDecoder::templateFor(DecodeStep step, int32_t accessorsId) {
  const auto key =
      (static_cast<int64_t>(step) << 32) | static_cast<uint32_t>(accessorsId);
  auto [it, inserted] = templateIds_.try_emplace(key, templates_.size());
  if (!inserted) {
    return it->second;
  }
  auto& op = templates_.emplace_back();
  op.step = step;
  op.encoding = DecodeStep::kEncoded;
  op.nullMode = NullMode::kDenseNonNull;
  op.filterKind = WaveFilterKind::kAlwaysTrue;
  if (step == DecodeStep::kSelective32) {
    op.dataType = WaveTypeKind::INTEGER;
  } else if (step == DecodeStep::kSelective64) {
    op.dataType = WaveTypeKind::BIGINT;
  }
  auto& nimble = op.data.encoded;
  nimble.column.numChunks = 1;
  nimble.column.numLevels = 0;
  nimble.column.elementRows = nullptr;
  nimble.column.accessorsId = accessorsId;
  accessorIds.wlock()->insert(accessorsId);
  return it->second;
}

// static
std::vector<DecodeSignature> NimbleBlobDecoder::knownSignatures() {
  return launchedSignatures().copy();
}

// static
void NimbleBlobDecoder::recordSignatures(
    const std::vector<DecodeSignature>& signatures) {
  launchedSignatures().withWLock([&](auto& all) {
    for (const auto& signature : signatures) {
      if (std::find(all.begin(), all.end(), signature) == all.end()) {
        all.push_back(signature);
      }
    }
  });
}

void NimbleBlobDecoder::addSignatures(
    std::vector<DecodeSignature>& signatures) const {
  for (const auto& op : templates_) {
    const auto signature = decodeSignature(op);
    if (std::find(signatures.begin(), signatures.end(), signature) ==
        signatures.end()) {
      signatures.push_back(signature);
    }
  }
}

void NimbleBlobDecoder::launch(
    Stream& stream,
    std::vector<DecodeSignature>* signatures) {
  if (ranges_.empty()) {
    return;
  }
  NanoTimer timer(launchNanos);
  ++launches;
  // The kernel and the opcodes of the templates. Each launch has another mix
  // of the encodings of the streams. The kernel covers all signatures given or
  // launched so far, so that it is compiled once and again only for a new
  // signature, not for every new mix.
  std::vector<GpuDecode*> templatePointers;
  templatePointers.reserve(templates_.size());
  for (auto& op : templates_) {
    templatePointers.push_back(&op);
  }
  std::vector<DecodeSignature> launched;
  auto* include = signatures;
  if (include == nullptr) {
    launched = launchedSignatures().copy();
    include = &launched;
  }
  const auto numIncluded = include->size();
  const auto key = makeReaderKernelKey(templatePointers, kBlockSize, include);
  if (signatures == nullptr && launched.size() > numIncluded) {
    // Adds to the list, since other decoders may have added to it after the
    // copy.
    recordSignatures(launched);
  }
  auto readerKernel = getReaderKernel(key);

  // The program of each range is its prepare ops and its decode op, made on
  // the device into the program layout of GpuDecodeParams: the end of each
  // program, then the ops.
  const auto numRanges = static_cast<int32_t>(ranges_.size());
  std::vector<int32_t> opStarts(numRanges);
  int64_t numOps = 0;
  for (auto r = 0; r < numRanges; ++r) {
    opStarts[r] = static_cast<int32_t>(numOps);
    numOps += streams_[ranges_[r].stream].numPrepare + 1;
  }
  VELOX_CHECK_LE(numOps, std::numeric_limits<int32_t>::max());
  const int64_t headerBytes = offsetof(GpuDecodeParams, ends) +
      bits::roundUp(numRanges, 4) * sizeof(int32_t);
  std::vector<int32_t> header(headerBytes / sizeof(int32_t), 0);
  auto* ends =
      header.data() + offsetof(GpuDecodeParams, ends) / sizeof(int32_t);
  for (auto r = 0; r < numRanges; ++r) {
    ends[r] =
        r + 1 < numRanges ? opStarts[r + 1] : static_cast<int32_t>(numOps);
  }
  // Copies of the buffer pointers: the uploads below add to 'launchBuffers_'.
  auto params =
      deviceArena_.allocateBytes(headerBytes + numOps * sizeof(GpuDecode));
  launchBuffers_.push_back(params);
  stream.hostToDeviceAsync(params->as<char>(), header.data(), headerBytes);
  auto upload = [&](const void* data, int64_t bytes) {
    auto buffer = deviceArena_.allocateBytes(std::max<int64_t>(bytes, 8));
    launchBuffers_.push_back(buffer);
    if (bytes > 0) {
      stream.hostToDeviceAsync(buffer->as<char>(), data, bytes);
    }
    return buffer->as<char>();
  };
  const int32_t tempSize = GpuDecode{}.tempSize();
  auto temp =
      deviceArena_.allocateBytes(static_cast<int64_t>(numRanges) * tempSize);
  launchBuffers_.push_back(temp);
  blob::ExpandParams expand{
      .ranges = reinterpret_cast<const blob::RangeDesc*>(
          upload(ranges_.data(), ranges_.size() * sizeof(blob::RangeDesc))),
      .opStarts = reinterpret_cast<const int32_t*>(
          upload(opStarts.data(), opStarts.size() * sizeof(int32_t))),
      .numRanges = numRanges,
      .streams = deviceStreams_->as<blob::StreamDesc>(),
      .prepares = devicePrepares_->as<blob::PrepareRef>(),
      .templates = reinterpret_cast<const GpuDecode*>(
          upload(templates_.data(), templates_.size() * sizeof(GpuDecode))),
      .ops = reinterpret_cast<GpuDecode*>(params->as<char>() + headerBytes),
      .data = data_->as<char>(),
      .aux = aux_->as<char>(),
      .temp = temp->as<char>(),
      .tempSize = tempSize};
  blob::expandDecodeOps(expand, stream);
  GpuDecodeParams localParams;
  localParams.external = params->as<GpuDecodeParams>();
  void* args[] = {&localParams};
  readerKernel.kernel->launch(
      static_cast<int32_t>(ReaderEntry::kPrograms),
      numRanges,
      kBlockSize,
      key.sharedMemorySize(),
      &stream,
      args);
  recordEnqueued(stream);
  ranges_.clear();
}

} // namespace facebook::velox::wave
