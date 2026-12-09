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

#include <cstring>

#include <folly/futures/Future.h>
#include <gflags/gflags.h>

#include "velox/common/base/BitUtil.h"
#include "velox/common/base/Exceptions.h"
#include "velox/dwio/nimble/encodings/common/EncodingFactory.h"
#include "velox/dwio/nimble/serializer/StreamDataParser.h"
#include "velox/experimental/wave/common/ResultStaging.h"
#include "velox/experimental/wave/dwio/decode/DecodeStep.h"
#include "velox/experimental/wave/dwio/decode/ReaderKernel.h"
#include "velox/experimental/wave/exec/Wave.h"

DECLARE_int32(staging_bytes_per_thread);

namespace facebook::velox::wave {

uint32_t splitSerializedStreams(
    std::string_view batch,
    memory::MemoryPool& pool,
    std::vector<std::string_view>& streams) {
  streams.clear();
  nimble::serde::StreamDataParser parser(&pool);
  const auto numRows = parser.initialize(batch);
  parser.iterateStreams([&](uint32_t offset, std::string_view data) {
    if (offset >= streams.size()) {
      streams.resize(offset + 1);
    }
    streams[offset] = data;
  });
  return numRows;
}

int64_t decodeSingleValue(std::string_view stream, memory::MemoryPool& pool) {
  if (stream.empty()) {
    return 0;
  }
  nimble::Encoding::Options options;
  options.useVarintRowCount = true;
  nimble::EncodingFactory factory(options);
  auto encoding = factory.create(pool, stream, nullptr);
  VELOX_USER_CHECK_EQ(encoding->rowCount(), 1);
  uint64_t value = 0;
  encoding->materialize(1, &value);
  return static_cast<int64_t>(value);
}

namespace {

// Readers may read a few bytes past the end of a stream.
constexpr int32_t kStreamPadding = 16;

} // namespace

NimbleBlobDecoder::NimbleBlobDecoder(
    memory::MemoryPool& pool,
    GpuArena& deviceArena,
    GpuArena& pinnedArena)
    : pool_(pool),
      deviceArena_(deviceArena),
      pinnedArena_(pinnedArena),
      programs_(std::make_unique<DecodePrograms>()) {}

NimbleBlobDecoder::~NimbleBlobDecoder() = default;

int32_t NimbleBlobDecoder::stage(std::string_view data) {
  VELOX_USER_CHECK(!data.empty(), "Serialized Nimble stream must not be empty");
  StagedStream staged;
  staged.data = data;
  NimbleStream::parseSerialized(data, &pool_, staged.parsed);
  VELOX_USER_CHECK(
      !staged.parsed.hasNulls,
      "NimbleBlobDecoder does not support streams with nulls");
  staged_.push_back(std::move(staged));
  return static_cast<int32_t>(staged_.size() - 1);
}

void NimbleBlobDecoder::toDevice(Stream& stream) {
  int64_t fill = 0;
  int64_t auxFill = 0;
  for (auto& staged : staged_) {
    staged.dataOffset = fill;
    fill += bits::roundUp(
        staged.parsed.decompressedOffset() + staged.parsed.decompressed.size() +
            kStreamPadding,
        sizeof(int64_t));
  }
  for (auto& staged : staged_) {
    auto& parsed = staged.parsed;
    staged.descriptorOffset = fill;
    fill += sizeof(ChunkDesc) + parsed.nodes.size() * sizeof(NimbleNode);
    staged.auxOffset = auxFill;
    int32_t streamAux = 0;
    for (auto nodeIdx : parsed.prepareNodes) {
      auto& node = parsed.nodes[nodeIdx];
      node.aux = streamAux;
      streamAux += bits::roundUp(parsed.auxBytes(node), sizeof(int64_t));
    }
    auxFill += streamAux;
    staged.accessorsId = accessorListId(parsed.accessorList());
  }
  pinned_ = pinnedArena_.allocateBytes(std::max<int64_t>(fill, 8));
  copyStreams(pinned_->as<char>());
  for (const auto& staged : staged_) {
    char* descriptor = pinned_->as<char>() + staged.descriptorOffset;
    std::memcpy(descriptor, staged.parsed.chunks.data(), sizeof(ChunkDesc));
    std::memcpy(
        descriptor + sizeof(ChunkDesc),
        staged.parsed.nodes.data(),
        staged.parsed.nodes.size() * sizeof(NimbleNode));
  }
  data_ = deviceArena_.allocateBytes(std::max<int64_t>(fill, 8));
  aux_ = deviceArena_.allocateBytes(std::max<int64_t>(auxFill, 8));
  if (fill > 0) {
    stream.hostToDeviceAsync(data_->as<char>(), pinned_->as<char>(), fill);
  }
}

void NimbleBlobDecoder::copyStream(
    const StagedStream& staged,
    char* destination) const {
  char* start = destination + staged.dataOffset;
  std::memcpy(start, staged.data.data(), staged.data.size());
  const auto& parsed = staged.parsed;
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
    shardBytes += staged_[i].data.size();
    if (shardBytes < FLAGS_staging_bytes_per_thread && i + 1 < staged_.size()) {
      continue;
    }
    const size_t end = i + 1;
    auto copy = [this, destination, begin, end]() {
      for (auto j = begin; j < end; ++j) {
        copyStream(staged_[j], destination);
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
  folly::collectAll(std::move(futures)).get();
}

void NimbleBlobDecoder::add(
    int32_t index,
    int32_t first,
    int32_t count,
    TypeKind kind,
    void* result) {
  VELOX_CHECK_NOT_NULL(data_, "Call toDevice() before add()");
  VELOX_CHECK(kind == TypeKind::INTEGER || kind == TypeKind::BIGINT);
  const auto& staged = staged_[index];
  auto& program = programs_->programs.emplace_back();
  for (auto nodeIdx : staged.parsed.prepareNodes) {
    auto op = makeOp(staged);
    op->step = DecodeStep::kNimblePrepare;
    op->data.nimble.column.accessorsId =
        accessorListId(staged.parsed.prepareFunction(nodeIdx));
    op->data.nimble.node = nodeIdx;
    program.push_back(std::move(op));
  }
  auto op = makeOp(staged);
  op->step = kind == TypeKind::INTEGER ? DecodeStep::kSelective32
                                       : DecodeStep::kSelective64;
  op->dataType =
      kind == TypeKind::INTEGER ? WaveTypeKind::INTEGER : WaveTypeKind::BIGINT;
  op->baseRow = first;
  op->maxRow = first + count;
  op->numRowsPerThread =
      static_cast<uint16_t>(bits::divRoundUp(count, kBlockSize));
  op->gridNumRowsPerThread = op->numRowsPerThread;
  op->result = result;
  op->data.nimble.column.accessorsId = staged.accessorsId;
  op->data.nimble.node = 0;
  program.push_back(std::move(op));
}

void NimbleBlobDecoder::launch(Stream& stream) {
  if (programs_->programs.empty()) {
    return;
  }
  const int32_t tempSize = GpuDecode{}.tempSize();
  auto& temp = temps_.emplace_back(deviceArena_.allocateBytes(
      static_cast<int64_t>(programs_->programs.size()) * tempSize));
  for (size_t i = 0; i < programs_->programs.size(); ++i) {
    for (auto& op : programs_->programs[i]) {
      op->temp = reinterpret_cast<int32_t*>(temp->as<char>() + i * tempSize);
    }
  }
  auto& params =
      launchParams_.emplace_back(std::make_unique<LaunchParams>(deviceArena_));
  launchDecode(*programs_, *params, &stream);
  programs_ = std::make_unique<DecodePrograms>();
}

std::unique_ptr<GpuDecode> NimbleBlobDecoder::makeOp(
    const StagedStream& staged) const {
  auto op = std::make_unique<GpuDecode>();
  op->encoding = DecodeStep::kNimble;
  op->nullMode = NullMode::kDenseNonNull;
  op->filterKind = WaveFilterKind::kAlwaysTrue;
  auto& nimble = op->data.nimble;
  char* data = data_->as<char>();
  nimble.column.base = data + staged.dataOffset;
  nimble.column.chunks =
      reinterpret_cast<const ChunkDesc*>(data + staged.descriptorOffset);
  nimble.nodes = reinterpret_cast<const NimbleNode*>(
      data + staged.descriptorOffset + sizeof(ChunkDesc));
  nimble.column.aux = aux_->as<char>() + staged.auxOffset;
  nimble.column.numChunks = 1;
  nimble.column.numLevels = 0;
  nimble.column.elementRows = nullptr;
  return op;
}

} // namespace facebook::velox::wave
