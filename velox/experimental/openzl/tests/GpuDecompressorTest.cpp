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

#include "velox/experimental/openzl/GpuDecompressor.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "openzl/openzl.hpp"
#include "velox/common/base/Exceptions.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/experimental/openzl/FrameHeader.h"
#include "velox/experimental/openzl/PieceSize.h"
#include "velox/experimental/openzl/ShapeBuilder.h"

namespace facebook::velox::openzl {
namespace {

// The codec graphs of the test frames, like those of Nimble files.
enum class Graph {
  kFieldLz,
  kDeltaFieldLz,
  kTokenizeFieldLz,
  kZstd,
  kDeltaStore,
  kTokenizeStore,
  kTokenizeStructStore,
  kBitpack,
  kTransposeStore,
  kQuantizeStore,
  kConstant,
  kFieldLzStore,
  kHuffman,
  kFse,
  kFlatpack,
  kLz4,
};

const char* graphName(Graph graph) {
  switch (graph) {
    case Graph::kFieldLz:
      return "field_lz";
    case Graph::kDeltaFieldLz:
      return "delta/field_lz";
    case Graph::kTokenizeFieldLz:
      return "tokenize/field_lz";
    case Graph::kZstd:
      return "zstd";
    case Graph::kDeltaStore:
      return "delta/store";
    case Graph::kTokenizeStore:
      return "tokenize/store";
    case Graph::kTokenizeStructStore:
      return "tokenize_struct/store";
    case Graph::kBitpack:
      return "bitpack";
    case Graph::kTransposeStore:
      return "transpose/store";
    case Graph::kQuantizeStore:
      return "quantize/store";
    case Graph::kConstant:
      return "constant";
    case Graph::kFieldLzStore:
      return "field_lz/store";
    case Graph::kHuffman:
      return "huffman";
    case Graph::kFse:
      return "fse";
    case Graph::kFlatpack:
      return "flatpack";
    case Graph::kLz4:
      return "lz4";
  }
  return "?";
}

template <typename T>
std::string bytesOf(const std::vector<T>& values) {
  std::string bytes(values.size() * sizeof(T), '\0');
  if (!values.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

// Small indexes are much more frequent.
size_t skewedIndex(std::mt19937_64& rng, size_t vocabulary) {
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const double u = uniform(rng);
  return std::min<size_t>(
      vocabulary - 1,
      static_cast<size_t>(
          std::pow(static_cast<double>(vocabulary), u * u * u)));
}

// Lists of ids that repeat, like Nimble's id list streams.
std::string makeIds(size_t numElts, std::mt19937_64& rng) {
  std::vector<uint64_t> vocabulary(1 << 14);
  for (auto& id : vocabulary) {
    id = rng();
  }
  std::vector<uint64_t> values;
  while (values.size() < numElts) {
    const size_t length = 1 + rng() % 24;
    const bool repeat = values.size() > length && rng() % 4 == 0;
    const size_t start = values.size() - (repeat ? length : 0);
    for (size_t i = 0; i < length && values.size() < numElts; ++i) {
      values.push_back(
          repeat ? values[start + i]
                 : vocabulary[skewedIndex(rng, vocabulary.size())]);
    }
  }
  return bytesOf(values);
}

std::string makeSortedIds(size_t numElts, std::mt19937_64& rng) {
  std::vector<uint64_t> values(numElts);
  uint64_t value = rng() >> 8;
  for (auto& v : values) {
    value += 1 + rng() % 64;
    v = value;
  }
  return bytesOf(values);
}

std::string makeFloats(size_t numElts, std::mt19937_64& rng) {
  std::vector<float> levels(200);
  for (auto& level : levels) {
    level = static_cast<float>(rng() % 100000) / 1000.0f;
  }
  std::vector<float> values(numElts);
  for (auto& v : values) {
    v = rng() % 10 < 4 ? 0.0f : levels[skewedIndex(rng, levels.size())];
  }
  return bytesOf(values);
}

std::string makeLengths(size_t numElts, std::mt19937_64& rng) {
  std::vector<uint32_t> values(numElts);
  for (auto& v : values) {
    v = static_cast<uint32_t>(skewedIndex(rng, 64));
  }
  return bytesOf(values);
}

// The input of one test frame: bytes of elements of a width.
struct Leaf {
  std::string bytes;
  int width;
};

// Kinds of test data: ids, sorted ids, floats, lengths, constant.
constexpr int kIds = 0;
constexpr int kSortedIds = 1;
constexpr int kFloats = 2;
constexpr int kLengths = 3;
constexpr int kConstant = 4;

Leaf makeLeaf(int kind, size_t numElts, uint64_t seed) {
  std::mt19937_64 rng(seed);
  switch (kind) {
    case kIds:
      return {makeIds(numElts, rng), 8};
    case kSortedIds:
      return {makeSortedIds(numElts, rng), 8};
    case kFloats:
      return {makeFloats(numElts, rng), 4};
    case kLengths:
      return {makeLengths(numElts, rng), 4};
    default:
      return {bytesOf(std::vector<uint32_t>(numElts, 0x5eed1234u)), 4};
  }
}

::openzl::GraphID numericInput(
    ::openzl::Compressor& compressor,
    int width,
    ::openzl::GraphID next) {
  return ::openzl::nodes::ConvertSerialToNumLE{width}(compressor, next);
}

::openzl::GraphID
buildGraph(::openzl::Compressor& compressor, Graph graph, int width) {
  namespace graphs = ::openzl::graphs;
  namespace nodes = ::openzl::nodes;
  switch (graph) {
    case Graph::kFieldLz:
      return numericInput(compressor, width, graphs::FieldLz{}(compressor));
    case Graph::kDeltaFieldLz:
      return numericInput(
          compressor,
          width,
          nodes::DeltaInt{}(compressor, graphs::FieldLz{}(compressor)));
    case Graph::kTokenizeFieldLz: {
      const auto fieldLz = graphs::FieldLz{}(compressor);
      return numericInput(
          compressor,
          width,
          nodes::TokenizeNumeric{false}(compressor, fieldLz, fieldLz));
    }
    case Graph::kZstd:
      return ZL_GRAPH_ZSTD;
    case Graph::kDeltaStore:
      return numericInput(
          compressor, width, nodes::DeltaInt{}(compressor, ZL_GRAPH_STORE));
    case Graph::kTokenizeStore:
      return numericInput(
          compressor,
          width,
          nodes::TokenizeNumeric{false}(
              compressor, ZL_GRAPH_STORE, ZL_GRAPH_STORE));
    case Graph::kTokenizeStructStore:
      return nodes::ConvertSerialToStruct{width}(
          compressor,
          nodes::TokenizeStruct{}(compressor, ZL_GRAPH_STORE, ZL_GRAPH_STORE));
    case Graph::kBitpack:
      return numericInput(compressor, width, ZL_GRAPH_BITPACK);
    case Graph::kTransposeStore:
      return nodes::ConvertSerialToStruct{width}(
          compressor, nodes::TransposeSplit{}(compressor, ZL_GRAPH_STORE));
    case Graph::kQuantizeStore:
      return numericInput(
          compressor,
          width,
          nodes::QuantizeLengths{}(compressor, ZL_GRAPH_STORE, ZL_GRAPH_STORE));
    case Graph::kConstant:
      return numericInput(compressor, width, ZL_GRAPH_CONSTANT);
    case Graph::kFieldLzStore:
      return numericInput(
          compressor,
          width,
          graphs::FieldLz{graphs::FieldLz::Parameters{
              .compressionLevel = {},
              .literalsGraph = ZL_GRAPH_STORE,
              .tokensGraph = ZL_GRAPH_STORE,
              .offsetsGraph = ZL_GRAPH_STORE,
              .extraLiteralLengthsGraph = ZL_GRAPH_STORE,
              .extraMatchLengthsGraph = ZL_GRAPH_STORE,
          }}(compressor));
    case Graph::kHuffman:
      return ZL_GRAPH_HUFFMAN;
    case Graph::kFse:
      return ZL_GRAPH_FSE;
    case Graph::kFlatpack:
      return ZL_GRAPH_FLATPACK;
    case Graph::kLz4:
      return ZL_GRAPH_LZ4;
  }
  return ZL_GRAPH_STORE;
}

// Compresses @p raw with @p graph at @p formatVersion. Graphs that end in
// STORE keep their codec even when STORE alone would be smaller.
std::string
compress(const std::string& raw, Graph graph, int width, int formatVersion) {
  ::openzl::Compressor compressor;
  compressor.selectStartingGraph(buildGraph(compressor, graph, width));
  ::openzl::CCtx cctx;
  cctx.refCompressor(compressor);
  cctx.setParameter(::openzl::CParam::FormatVersion, formatVersion);
  cctx.setParameter(::openzl::CParam::CompressionLevel, 4);
  cctx.setParameter(::openzl::CParam::DecompressionLevel, 2);
  if (graph >= Graph::kDeltaStore) {
    cctx.setParameter(
        ::openzl::CParam::StoreOnExpansion, ZL_TernaryParam_disable);
    cctx.setParameter(::openzl::CParam::MinStreamSize, -1);
  }
  // Without StoreOnExpansion a frame may be larger than compressBound.
  std::string frame(2 * raw.size() + 65536, '\0');
  frame.resize(cctx.compressSerial(frame, raw));
  return frame;
}

void checkCuda(cudaError_t err) {
  ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
}

struct TestFrame {
  std::string label;
  std::string raw;
  std::string frame;
};

// Prints the GPU the tests run on, or that there is none, so that a test log
// shows whether the GPU tests ran or skipped.
class GpuPrinter : public testing::Environment {
 public:
  void SetUp() override {
    int numDevices{0};
    if (cudaGetDeviceCount(&numDevices) != cudaSuccess || numDevices == 0) {
      std::cout << "OpenZL GPU: none" << std::endl;
      return;
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
      std::cout << "OpenZL GPU: none" << std::endl;
      return;
    }
    std::cout << "OpenZL GPU: " << properties.name << ", sm_"
              << properties.major << properties.minor << ", "
              << (properties.totalGlobalMem >> 20) << " MB" << std::endl;
  }
};

[[maybe_unused]] const auto* const gpuPrinter =
    testing::AddGlobalTestEnvironment(new GpuPrinter());

class GpuDecompressorTest : public testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "No GPU";
    }
    checkCuda(cudaStreamCreate(&stream_));
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
    const auto* info = testing::UnitTest::GetInstance()->current_test_info();
    std::cout << "OpenZL GPU frames in " << info->name() << ": "
              << numGpuFrames_ << std::endl;
  }

  // Decodes @p frames in one call, with or without host copies, and checks
  // that each output equals its raw bytes.
  void decodeAndCheck(
      GpuDecompressor& decompressor,
      const std::vector<TestFrame>& frames,
      bool hostCopies) {
    size_t srcBytes = 0;
    size_t dstBytes = 0;
    for (const auto& f : frames) {
      srcBytes += f.frame.size();
      dstBytes += f.raw.size() + 64;
    }
    void* src = nullptr;
    void* dst = nullptr;
    checkCuda(cudaMalloc(&src, srcBytes));
    checkCuda(cudaMalloc(&dst, dstBytes));
    checkCuda(cudaMemset(dst, 0xAB, dstBytes));
    std::vector<GpuFrame> gpuFrames(frames.size());
    size_t srcAt = 0;
    size_t dstAt = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& f = frames[i];
      checkCuda(cudaMemcpy(
          static_cast<char*>(src) + srcAt,
          f.frame.data(),
          f.frame.size(),
          cudaMemcpyHostToDevice));
      gpuFrames[i] = {
          .src_d = static_cast<char*>(src) + srcAt,
          .src_h = hostCopies ? f.frame.data() : nullptr,
          .srcSize = f.frame.size(),
          .dst_d = static_cast<char*>(dst) + dstAt,
          .dstCapacity = f.raw.size() + 64};
      srcAt += f.frame.size();
      dstAt += f.raw.size() + 64;
    }
    std::vector<size_t> sizes(frames.size(), 0);
    const auto numGpuFramesBefore = decompressor.stats().gpuFrames;
    decompressor.decompress(gpuFrames, sizes, stream_);
    checkCuda(cudaStreamSynchronize(stream_));
    numGpuFrames_ += decompressor.stats().gpuFrames - numGpuFramesBefore;
    std::string out;
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& f = frames[i];
      ASSERT_EQ(sizes[i], f.raw.size()) << f.label;
      out.resize(f.raw.size());
      checkCuda(cudaMemcpy(
          out.data(), gpuFrames[i].dst_d, out.size(), cudaMemcpyDeviceToHost));
      if (out != f.raw) {
        size_t first = 0;
        while (out[first] == f.raw[first]) {
          ++first;
        }
        size_t last = out.size() - 1;
        while (out[last] == f.raw[last]) {
          --last;
        }
        FAIL() << f.label << " differs from byte " << first << " to " << last
               << " of " << out.size();
      }
    }
    cudaFree(src);
    cudaFree(dst);
  }

  cudaStream_t stream_{nullptr};
  // Frames this test decoded on the GPU path.
  uint64_t numGpuFrames_{0};
};

std::vector<TestFrame> makeFrames(
    const std::vector<Graph>& graphs,
    const std::vector<int>& formatVersions,
    const std::vector<size_t>& sizes,
    const std::vector<int>& kinds = {kIds, kSortedIds, kFloats, kLengths}) {
  std::vector<TestFrame> frames;
  uint64_t seed = 1;
  for (const int version : formatVersions) {
    for (const Graph graph : graphs) {
      for (const size_t numElts : sizes) {
        for (const int kind : kinds) {
          Leaf leaf = makeLeaf(kind, numElts, seed++);
          TestFrame frame;
          frame.label = std::string(graphName(graph)) + "/v" +
              std::to_string(version) + "/kind " + std::to_string(kind) +
              "/n " + std::to_string(numElts);
          frame.frame = compress(leaf.bytes, graph, leaf.width, version);
          frame.raw = std::move(leaf.bytes);
          frames.push_back(std::move(frame));
        }
      }
    }
  }
  return frames;
}

TEST_F(GpuDecompressorTest, fieldLzAndZstdLikeNimble) {
  // Nimble's leaf frames: field_lz graphs at format 11 and zstd at 20.
  auto frames = makeFrames(
      {Graph::kFieldLz, Graph::kDeltaFieldLz, Graph::kTokenizeFieldLz},
      {11},
      {1, 1000, 100000});
  const auto zstd = makeFrames({Graph::kZstd}, {20}, {10, 3000, 200000});
  frames.insert(frames.end(), zstd.begin(), zstd.end());
  GpuDecompressor decompressor;
  decodeAndCheck(decompressor, frames, false);
  // The second call finds every shape in the table.
  decodeAndCheck(decompressor, frames, true);
  const auto& stats = decompressor.stats();
  EXPECT_EQ(stats.calls, 2);
  EXPECT_EQ(stats.cpuFrames, 0);
  EXPECT_EQ(stats.gpuShapes, stats.shapes);
  EXPECT_EQ(stats.setupRetries, 1);
}

TEST_F(GpuDecompressorTest, eachCodec) {
  // Each graph on data it takes; STORE keeps the codec's outputs as they are.
  const std::vector<std::pair<Graph, std::vector<int>>> cases = {
      {Graph::kDeltaStore, {kSortedIds, kLengths}},
      {Graph::kTokenizeStore, {kIds, kFloats}},
      {Graph::kTokenizeStructStore, {kIds, kFloats}},
      {Graph::kBitpack, {kLengths}},
      {Graph::kTransposeStore, {kIds, kFloats}},
      {Graph::kQuantizeStore, {kLengths}},
      {Graph::kConstant, {kConstant}},
      {Graph::kFieldLzStore, {kIds, kLengths}},
  };
  std::vector<TestFrame> frames;
  for (const auto& [graph, kinds] : cases) {
    const auto some = makeFrames({graph}, {11, 20}, {1, 5000}, kinds);
    frames.insert(frames.end(), some.begin(), some.end());
  }
  GpuDecompressor decompressor;
  decodeAndCheck(decompressor, frames, true);
  decodeAndCheck(decompressor, frames, false);
  EXPECT_EQ(decompressor.stats().gpuShapes, decompressor.stats().shapes);
}

TEST_F(GpuDecompressorTest, entropyV2AndFlatpack) {
  // huffman_v2, fse_ncount + fse_v2 and flatpack, from format 15 on, as
  // Nimble's newer frames have them.
  const auto frames = makeFrames(
      {Graph::kHuffman, Graph::kFse, Graph::kFlatpack},
      {20, 21},
      {3, 100, 5000, 60000},
      {kLengths, kFloats, kConstant});
  GpuDecompressor decompressor;
  decodeAndCheck(decompressor, frames, false);
  decodeAndCheck(decompressor, frames, true);
  const auto& stats = decompressor.stats();
  EXPECT_EQ(stats.cpuFrames, 0);
  EXPECT_EQ(stats.gpuShapes, stats.shapes);
}

TEST_F(GpuDecompressorTest, cpuFallback) {
  // The GPU path does not decode lz4; those frames are decoded on the CPU, in
  // the same call as the others.
  auto frames = makeFrames({Graph::kLz4}, {23}, {20000});
  const auto zstd = makeFrames({Graph::kZstd}, {20}, {20000});
  frames.insert(frames.end(), zstd.begin(), zstd.end());
  GpuDecompressor decompressor;
  decodeAndCheck(decompressor, frames, false);
  decodeAndCheck(decompressor, frames, true);
  const auto& stats = decompressor.stats();
  EXPECT_GT(stats.cpuFrames, 0);
  EXPECT_GT(stats.gpuFrames, 0);
  EXPECT_LT(stats.gpuShapes, stats.shapes);
}

TEST_F(GpuDecompressorTest, outputTooSmall) {
  const auto frames = makeFrames({Graph::kZstd}, {20}, {1000});
  void* src = nullptr;
  void* dst = nullptr;
  checkCuda(cudaMalloc(&src, frames[0].frame.size()));
  checkCuda(cudaMalloc(&dst, frames[0].raw.size()));
  checkCuda(cudaMemcpy(
      src,
      frames[0].frame.data(),
      frames[0].frame.size(),
      cudaMemcpyHostToDevice));
  const GpuFrame frame{
      .src_d = src,
      .srcSize = frames[0].frame.size(),
      .dst_d = dst,
      .dstCapacity = frames[0].raw.size() - 1};
  std::vector<size_t> sizes(1);
  GpuDecompressor decompressor;
  VELOX_ASSERT_THROW(
      decompressor.decompress({&frame, 1}, sizes, stream_),
      "OpenZL frame decompresses to more bytes than its destination holds");
  cudaFree(src);
  cudaFree(dst);
}

TEST_F(GpuDecompressorTest, failedCallDrainsStream) {
  const std::string raw(20'000, 'a');
  const std::string compressed = compress(raw, Graph::kLz4, 1, 23);
  void* source = nullptr;
  void* destination = nullptr;
  checkCuda(cudaMalloc(&source, compressed.size()));
  checkCuda(cudaMalloc(&destination, raw.size()));
  checkCuda(cudaMemcpy(
      source, compressed.data(), compressed.size(), cudaMemcpyHostToDevice));
  const GpuFrame frame{
      .src_d = source,
      .src_h = compressed.data(),
      .srcSize = compressed.size(),
      .dst_d = destination,
      .dstCapacity = raw.size()};

  GpuDecompressor decompressor({
      .configureCpuContext =
          [&](ZL_DCtx_s*) {
            checkCuda(cudaLaunchHostFunc(
                stream_,
                [](void*) {
                  // Keep the stream busy long enough to detect a missing drain.
                  std::this_thread::sleep_for(std::chrono::seconds(1));
                },
                nullptr));
            VELOX_FAIL("Injected CPU context failure");
          },
  });
  std::vector<size_t> sizes(1);
  const auto expectFailure = [&] {
    VELOX_ASSERT_THROW(
        decompressor.decompress({&frame, 1}, sizes, stream_),
        "Injected CPU context failure");
  };
  expectFailure();
  const auto streamStatus = cudaStreamQuery(stream_);
  checkCuda(cudaStreamSynchronize(stream_));
  EXPECT_EQ(streamStatus, cudaSuccess);
  checkCuda(cudaFree(source));
  checkCuda(cudaFree(destination));
}

TEST_F(GpuDecompressorTest, rejectsCorruptZstdPayload) {
  const std::string raw(10'000, 'a');
  std::string compressed = compress(raw, Graph::kZstd, 1, 20);
  const auto* const begin = reinterpret_cast<const uint8_t*>(compressed.data());
  const auto* const end = begin + compressed.size();
  setup::HeaderParse header{};
  setup::HashSink sink;
  ASSERT_EQ(
      setup::parseHeaders(begin, compressed.size(), sink, nullptr, header),
      setup::FrameStatus::Ok);
  const auto* payload =
      begin + header.chunkOffset + header.chunkHeaderSize + header.totalTHSize;
  bool valid = true;
  ASSERT_EQ(setup::readVarint(payload, end, valid), 1);
  ASSERT_TRUE(valid);
  ASSERT_LT(payload, end);
  // The encoder emits a single-segment, dictionary-free zstd frame here.
  const uint8_t descriptor = *payload++;
  ASSERT_EQ(descriptor & 0x23, 0x20);
  const size_t blockOffset = payload - begin + (size_t{1} << (descriptor >> 6));
  ASSERT_LT(blockOffset, compressed.size());
  // Make the first block type invalid without changing the frame sizes.
  compressed[blockOffset] |= 0x06;

  void* src = nullptr;
  void* dst = nullptr;
  checkCuda(cudaMalloc(&src, compressed.size()));
  checkCuda(cudaMalloc(&dst, raw.size()));
  checkCuda(cudaMemcpy(
      src, compressed.data(), compressed.size(), cudaMemcpyHostToDevice));
  const GpuFrame frame{
      .src_d = src,
      .src_h = compressed.data(),
      .srcSize = compressed.size(),
      .dst_d = dst,
      .dstCapacity = raw.size()};
  std::vector<size_t> sizes(1);
  GpuDecompressor decompressor;
  VELOX_ASSERT_THROW(
      decompressor.decompress({&frame, 1}, sizes, stream_),
      "OpenZL GPU zstd decode failed");
  cudaFree(src);
  cudaFree(dst);
}

TEST_F(GpuDecompressorTest, shapeOfZstdFrame) {
  const std::string raw(10000, 'a');
  const std::string frame = compress(raw, Graph::kZstd, 1, 20);
  std::vector<uint32_t> key;
  ASSERT_EQ(
      setup::shapeKeyOf(
          reinterpret_cast<const uint8_t*>(frame.data()), frame.size(), key),
      setup::FrameStatus::Ok);
  setup::ShapeProgram program{};
  std::string why;
  ASSERT_TRUE(setup::buildShape(key, program, &why)) << why;
  EXPECT_EQ(program.numZstd, 1);
  EXPECT_EQ(program.numFused, 0);
}

TEST_F(GpuDecompressorTest, pieceSizeFromHeader) {
  for (const int version : {11, 20}) {
    const auto frames = makeFrames({Graph::kFieldLz}, {version}, {777});
    for (const auto& f : frames) {
      uint64_t size = 0;
      EXPECT_EQ(
          pieceDecompressedSize(
              reinterpret_cast<const uint8_t*>(f.frame.data()),
              f.frame.size(),
              size),
          PieceSizeStatus::kOk);
      EXPECT_EQ(size, f.raw.size()) << f.label;
    }
  }
  const uint8_t notAFrame[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  uint64_t size = 0;
  EXPECT_EQ(
      pieceDecompressedSize(notAFrame, sizeof(notAFrame), size),
      PieceSizeStatus::kUnknownMagic);
}

} // namespace
} // namespace facebook::velox::openzl
