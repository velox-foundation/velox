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

#include <cstdint>

#include "velox/experimental/wave/dwio/decode/DecodeOp.h"

#ifdef __CUDACC__
#define VELOX_WAVE_HD __host__ __device__
#else
#define VELOX_WAVE_HD
#endif

/// Parses the encoding headers of one stream of a Nimble serializer batch
/// into the EncodingNode tree that the Wave decode ops walk, on the device or
/// the host. Produces the nodes, in the same order and with the same fields,
/// and the same prepare nodes as NimbleStream::parseSerialized() for the
/// encodings it supports. Streams with other encodings, nulls or compressed
/// payloads get a status other than kOk and are parsed on the host.
namespace facebook::velox::wave::nimble_header {

/// Most nodes and prepare nodes of a stream parsed here.
constexpr int32_t kMaxNodes = 16;
constexpr int32_t kMaxPrepare = 8;

enum Status : int32_t {
  kOk = 0,
  kUnsupported = 1,
  kTruncated = 2,
  kTooManyNodes = 3,
};

/// What the parse of a stream gives besides its nodes.
struct ParsedHeader {
  /// Identifies the accessors and prepare functions of the stream's tree: the
  /// same for streams with the same encodings, types and tree.
  uint64_t shapeKey;
  /// Number of nodes in the tree.
  int32_t numNodes;
  /// Number of nodes that need a prepare op.
  int32_t numPrepare;
  /// Bytes of the aux data of the prepare ops, each rounded to 8.
  int32_t auxBytes;
  /// Number of rows of the stream.
  int32_t numRows;
  /// A Status. The other fields are 0 if this is not kOk.
  int32_t status;
  /// Position of the root in the nodes.
  int32_t root;
};

// The Nimble encoding and data type codes, which the Wave codes equal.
enum class Code : uint8_t {
  kTrivial = 0,
  kRle = 1,
  kDictionary = 2,
  kFixedBitWidth = 3,
  kNullable = 5,
  kSparseBool = 6,
  kVarint = 7,
  kDelta = 8,
  kConstant = 9,
  kMainlyConstant = 10,
  kSimdForBitpack = 14,
  kBlockBitPacking = 15,
  kDeltaBlock = 21,
  kBlockBitPackingV2 = 28,
};

constexpr uint8_t kInt8 = 1;
constexpr uint8_t kUint8 = 2;
constexpr uint8_t kInt16 = 3;
constexpr uint8_t kUint16 = 4;
constexpr uint8_t kInt32 = 5;
constexpr uint8_t kUint32 = 6;
constexpr uint8_t kInt64 = 7;
constexpr uint8_t kUint64 = 8;
constexpr uint8_t kFloat = 9;
constexpr uint8_t kDouble = 10;
constexpr uint8_t kBool = 11;
constexpr uint8_t kString = 12;

// Offset of the varint row count in an encoding prefix.
constexpr int32_t kRowCountOffset = 2;

/// Parses the encoding headers of one stream into EncodingNodes. Used once per
/// stream.
class HeaderParser {
 public:
  VELOX_WAVE_HD
  HeaderParser(const uint8_t* stream, int64_t size, EncodingNode* nodes)
      : stream_(stream), size_(size), nodes_(nodes) {}

  /// Parses the stream and returns the result. The nodes are written to the
  /// array given to the constructor.
  VELOX_WAVE_HD ParsedHeader parseStream() {
    ParsedHeader result{};
    root_ = parse(0, size_);
    if (status_ == kOk) {
      const uint8_t columnType = nodes_[root_].dataType;
      if (columnType == kInt8 || columnType == kInt16 || columnType == kInt32 ||
          columnType == kInt64 || columnType == kFloat ||
          columnType == kDouble) {
        setValueType(root_, columnType);
      }
      if (nodes_[root_].encoding == static_cast<uint8_t>(Code::kNullable)) {
        status_ = kUnsupported;
      }
    }
    result.status = status_;
    if (status_ != kOk) {
      return result;
    }
    result.root = root_;
    result.numNodes = numNodes_;
    result.numPrepare = numPrepare_;
    result.numRows = nodes_[root_].numRows;
    result.auxBytes = assignAux();
    result.shapeKey = shapeKey(nodes_, numNodes_, prepare_, numPrepare_);
    return result;
  }

  /// The prepare nodes in the order of their ops.
  VELOX_WAVE_HD const int32_t* prepareNodes() const {
    return prepare_;
  }

  /// Returns the shape key of a tree of 'numNodes' nodes with the prepare
  /// nodes 'prepare'. Covers what the accessors and prepare functions depend
  /// on, not the row counts, values or offsets.
  static VELOX_WAVE_HD uint64_t shapeKey(
      const EncodingNode* nodes,
      int32_t numNodes,
      const int32_t* prepare,
      int32_t numPrepare) {
    uint64_t hash = 14'695'981'039'346'656'037ULL;
    auto add = [&](uint64_t value) {
      hash ^= value;
      hash *= 1'099'511'628'211ULL;
    };
    add(numNodes);
    for (auto i = 0; i < numNodes; ++i) {
      const auto& node = nodes[i];
      add(node.encoding | (node.dataType << 8) | (node.flags << 16));
      add(static_cast<uint32_t>(node.children[0]));
      add(static_cast<uint32_t>(node.children[1]));
      if (isBlockBitPacking(node.encoding)) {
        add(static_cast<uint32_t>(node.extra));
      }
    }
    add(numPrepare);
    for (auto i = 0; i < numPrepare; ++i) {
      add(static_cast<uint32_t>(prepare[i]));
    }
    return hash;
  }

  /// Size of the aux data of a Nullable or MainlyConstant node of 'numRows'
  /// rows, as EncodedStream::rankBitmapSize().
  static VELOX_WAVE_HD int32_t rankBitmapSize(int32_t numRows) {
    constexpr int32_t kWindow = 256;
    const int32_t numWindows = (numRows + kWindow - 1) / kWindow;
    return roundUp8(numWindows * 4) + numWindows * kWindow / 8;
  }

 private:
  static VELOX_WAVE_HD int32_t roundUp8(int64_t value) {
    return static_cast<int32_t>((value + 7) & ~int64_t{7});
  }

  static VELOX_WAVE_HD bool isBlockBitPacking(uint8_t encoding) {
    return encoding == static_cast<uint8_t>(Code::kBlockBitPacking) ||
        encoding == static_cast<uint8_t>(Code::kBlockBitPackingV2);
  }

  // Bits of the physical type of 'dataType', 0 if not supported.
  static VELOX_WAVE_HD int32_t physicalBits(uint8_t dataType) {
    switch (dataType) {
      case kInt8:
      case kUint8:
        return 8;
      case kInt16:
      case kUint16:
        return 16;
      case kInt32:
      case kUint32:
      case kFloat:
        return 32;
      case kInt64:
      case kUint64:
      case kDouble:
        return 64;
      default:
        return 0;
    }
  }

  VELOX_WAVE_HD bool fail(Status status) {
    if (status_ == kOk) {
      status_ = status;
    }
    return false;
  }

  // Reads 'bytes' little endian bytes at 'pos' of the encoding at
  // [offset, offset + size).
  VELOX_WAVE_HD uint64_t
  readAt(int64_t offset, int64_t size, int64_t pos, int32_t bytes) {
    if (pos < 0 || pos + bytes > size) {
      fail(kTruncated);
      return 0;
    }
    uint64_t value = 0;
    for (auto i = 0; i < bytes; ++i) {
      value |= static_cast<uint64_t>(stream_[offset + pos + i]) << (8 * i);
    }
    return value;
  }

  VELOX_WAVE_HD uint32_t u32(int64_t offset, int64_t size, int64_t pos) {
    return static_cast<uint32_t>(readAt(offset, size, pos, 4));
  }

  VELOX_WAVE_HD uint8_t u8(int64_t offset, int64_t size, int64_t pos) {
    return static_cast<uint8_t>(readAt(offset, size, pos, 1));
  }

  // Reads the physical value of 'bits' at 'pos', zero extended.
  VELOX_WAVE_HD int64_t
  readPhysical(int64_t offset, int64_t size, int64_t pos, int32_t bits) {
    return static_cast<int64_t>(readAt(offset, size, pos, bits / 8));
  }

  // Reads the varint of up to 32 bits at 'pos' and advances 'pos'.
  VELOX_WAVE_HD uint32_t varint(int64_t offset, int64_t size, int64_t& pos) {
    uint32_t value = 0;
    for (int32_t shift = 0; shift < 35; shift += 7) {
      if (pos >= size) {
        fail(kTruncated);
        return 0;
      }
      const uint8_t byte = stream_[offset + pos++];
      value |= static_cast<uint32_t>(byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) {
        return value;
      }
    }
    fail(kTruncated);
    return 0;
  }

  // Checks that an encoding of 'size' bytes at 'offset' fits in the stream
  // and has a prefix.
  VELOX_WAVE_HD bool encodingAt(int64_t offset, int64_t size) {
    if (size < kRowCountOffset + 1 || offset < 0 || offset + size > size_) {
      return fail(kTruncated);
    }
    return true;
  }

  VELOX_WAVE_HD uint8_t encodingType(int64_t offset) const {
    return stream_[offset];
  }

  VELOX_WAVE_HD uint8_t dataType(int64_t offset) const {
    return stream_[offset + 1];
  }

  VELOX_WAVE_HD int64_t prefixSize(int64_t offset, int64_t size) {
    int64_t pos = kRowCountOffset;
    varint(offset, size, pos);
    return pos;
  }

  VELOX_WAVE_HD EncodingNode makeNode(int64_t offset, int64_t size) {
    EncodingNode node{};
    node.encoding = encodingType(offset);
    node.dataType = dataType(offset);
    int64_t pos = kRowCountOffset;
    node.numRows = static_cast<int32_t>(varint(offset, size, pos));
    node.children[0] = -1;
    node.children[1] = -1;
    node.aux = -1;
    node.extra = -1;
    return node;
  }

  VELOX_WAVE_HD int32_t addNode(const EncodingNode& node) {
    if (numNodes_ >= kMaxNodes) {
      fail(kTooManyNodes);
      return 0;
    }
    nodes_[numNodes_] = node;
    return numNodes_++;
  }

  VELOX_WAVE_HD void addPrepare(int32_t nodeIdx) {
    if (numPrepare_ >= kMaxPrepare) {
      fail(kTooManyNodes);
      return;
    }
    prepare_[numPrepare_++] = nodeIdx;
  }

  // Returns the offset of the payload at 'payloadPos'. Only uncompressed
  // payloads are supported.
  VELOX_WAVE_HD int64_t
  payloadOffset(int64_t offset, int64_t size, int64_t payloadPos) {
    if (u8(offset, size, prefixSize(offset, size)) != 0) {
      fail(kUnsupported);
    }
    return offset + payloadPos;
  }

  // As TreeParser::parse().
  VELOX_WAVE_HD int32_t parse(int64_t offset, int64_t size) {
    if (status_ != kOk || !encodingAt(offset, size)) {
      return 0;
    }
    const auto encoding = static_cast<Code>(encodingType(offset));
    const auto type = dataType(offset);
    if (type == kBool && encoding != Code::kNullable) {
      return parseBoolValues(offset, size);
    }
    if (type == kString) {
      fail(kUnsupported);
      return 0;
    }
    EncodingNode node = makeNode(offset, size);
    const int32_t nodeIdx = addNode(node);
    const int64_t pos = prefixSize(offset, size);
    switch (encoding) {
      case Code::kTrivial:
      case Code::kFixedBitWidth:
      case Code::kConstant:
      case Code::kVarint:
      case Code::kSimdForBitpack:
      case Code::kBlockBitPacking:
      case Code::kBlockBitPackingV2:
        setLeaf(offset, size, nodeIdx, node);
        break;
      case Code::kDictionary: {
        checkValueType(type);
        const auto alphabetSize = u32(offset, size, pos);
        const auto alphabet = parse(offset + pos + 4, alphabetSize);
        const int64_t indicesOffset = pos + 4 + alphabetSize;
        const auto indices =
            parse(offset + indicesOffset, size - indicesOffset);
        node.children[0] = alphabet;
        node.children[1] = indices;
        break;
      }
      case Code::kRle: {
        checkValueType(type);
        const auto lengthsSize = u32(offset, size, pos);
        node.children[0] = parse(offset + pos + 4, lengthsSize);
        const int64_t valuesOffset = pos + 4 + lengthsSize;
        node.children[1] = parse(offset + valuesOffset, size - valuesOffset);
        addPrepare(nodeIdx);
        break;
      }
      case Code::kMainlyConstant: {
        const auto isCommonSize = u32(offset, size, pos);
        node.children[0] = parseBool(offset + pos + 4, isCommonSize);
        const int64_t othersOffset = pos + 4 + isCommonSize;
        const auto othersSize = u32(offset, size, othersOffset);
        node.children[1] = parse(offset + othersOffset + 4, othersSize);
        const int64_t commonOffset = othersOffset + 4 + othersSize;
        node.value =
            readPhysical(offset, size, commonOffset, physicalBits(type));
        if (physicalBits(type) == 0) {
          fail(kUnsupported);
        }
        addPrepare(nodeIdx);
        break;
      }
      default:
        // Nullable, Delta, DeltaBlock and others go to the host parser.
        fail(kUnsupported);
        return 0;
    }
    if (status_ == kOk) {
      nodes_[nodeIdx] = node;
    }
    return nodeIdx;
  }

  VELOX_WAVE_HD void checkValueType(uint8_t type) {
    if (physicalBits(type) == 0) {
      fail(kUnsupported);
    }
  }

  // As TreeParser::setLeaf().
  VELOX_WAVE_HD void
  setLeaf(int64_t offset, int64_t size, int32_t nodeIdx, EncodingNode& node) {
    const int64_t pos = prefixSize(offset, size);
    const auto bits = physicalBits(dataType(offset));
    if (bits == 0) {
      fail(kUnsupported);
      return;
    }
    switch (static_cast<Code>(encodingType(offset))) {
      case Code::kTrivial:
        node.bitWidth = bits;
        node.dataOffset = payloadOffset(offset, size, pos + 1);
        break;
      case Code::kFixedBitWidth:
        node.value = readPhysical(offset, size, pos + 1, bits);
        node.bitWidth = u8(offset, size, pos + 1 + bits / 8);
        node.dataOffset = payloadOffset(offset, size, pos + 2 + bits / 8);
        break;
      case Code::kConstant:
        node.value = readPhysical(offset, size, pos, bits);
        break;
      case Code::kVarint: {
        node.value = readPhysical(offset, size, pos, bits);
        const int64_t payload = pos + bits / 8;
        if (payload > size) {
          fail(kTruncated);
          return;
        }
        node.dataOffset = offset + payload;
        node.extra = static_cast<int32_t>(size - payload);
        addPrepare(nodeIdx);
        break;
      }
      case Code::kSimdForBitpack: {
        node.value = readPhysical(offset, size, pos, bits);
        node.bitWidth = u8(offset, size, pos + bits / 8);
        int64_t payload = pos + bits / 8 + 1;
        node.extra = static_cast<int32_t>(varint(offset, size, payload));
        node.dataOffset = offset + payload;
        break;
      }
      case Code::kBlockBitPacking:
      case Code::kBlockBitPackingV2:
        setBlockBits(offset, size, node);
        break;
      default:
        fail(kUnsupported);
    }
  }

  // As TreeParser::setBlockBits().
  VELOX_WAVE_HD void
  setBlockBits(int64_t offset, int64_t size, EncodingNode& node) {
    int64_t pos = prefixSize(offset, size) + 1;
    const auto blockSize = varint(offset, size, pos);
    varint(offset, size, pos);
    if (blockSize == 0) {
      fail(kUnsupported);
      return;
    }
    int32_t metadataNodes[3];
    for (auto& metadataNode : metadataNodes) {
      const auto metadataSize = varint(offset, size, pos);
      metadataNode = parseLeaf(offset + pos, metadataSize, false);
      pos += metadataSize;
    }
    uint32_t firstBlockRows = blockSize;
    if (encodingType(offset) == static_cast<uint8_t>(Code::kBlockBitPacking)) {
      firstBlockRows = varint(offset, size, pos);
    }
    node.children[0] = metadataNodes[0];
    node.children[1] = metadataNodes[1];
    node.extra = metadataNodes[2];
    node.value = static_cast<int64_t>(blockSize) |
        (static_cast<int64_t>(firstBlockRows) << 32);
    node.bitWidth = physicalBits(dataType(offset));
    node.dataOffset = payloadOffset(offset, size, pos);
  }

  // As TreeParser::parseLeaf().
  VELOX_WAVE_HD int32_t
  parseLeaf(int64_t offset, int64_t size, bool allowBlockBits) {
    if (status_ != kOk || !encodingAt(offset, size)) {
      return 0;
    }
    const auto encoding = static_cast<Code>(encodingType(offset));
    if (encoding == Code::kDictionary) {
      return parseDictionaryLeaf(offset, size, allowBlockBits);
    }
    if (encoding == Code::kDelta || encoding == Code::kDeltaBlock ||
        encoding == Code::kVarint) {
      return parse(offset, size);
    }
    if (!allowBlockBits && isBlockBitPacking(static_cast<uint8_t>(encoding))) {
      fail(kUnsupported);
      return 0;
    }
    EncodingNode node = makeNode(offset, size);
    const int32_t nodeIdx = addNode(node);
    setLeaf(offset, size, nodeIdx, node);
    if (status_ == kOk) {
      nodes_[nodeIdx] = node;
    }
    return nodeIdx;
  }

  // As TreeParser::parseDictionaryLeaf().
  VELOX_WAVE_HD int32_t
  parseDictionaryLeaf(int64_t offset, int64_t size, bool allowBlockBits) {
    if (!allowBlockBits) {
      fail(kUnsupported);
      return 0;
    }
    EncodingNode node = makeNode(offset, size);
    const int32_t nodeIdx = addNode(node);
    const int64_t pos = prefixSize(offset, size);
    const auto alphabetSize = u32(offset, size, pos);
    const int64_t indicesOffset = pos + 4 + alphabetSize;
    node.children[0] = parseLeaf(offset + pos + 4, alphabetSize, true);
    node.children[1] =
        parseLeaf(offset + indicesOffset, size - indicesOffset, true);
    if (status_ != kOk) {
      return nodeIdx;
    }
    for (const auto child : node.children) {
      if (nodes_[child].encoding == static_cast<uint8_t>(Code::kDictionary)) {
        fail(kUnsupported);
      }
    }
    nodes_[nodeIdx] = node;
    return nodeIdx;
  }

  // As TreeParser::parseBoolValues().
  VELOX_WAVE_HD int32_t parseBoolValues(int64_t offset, int64_t size) {
    const auto nodeIdx = parseBool(offset, size);
    if (status_ == kOk &&
        nodes_[nodeIdx].encoding == static_cast<uint8_t>(Code::kRle)) {
      addPrepare(nodeIdx);
    }
    return nodeIdx;
  }

  // As TreeParser::parseBool().
  VELOX_WAVE_HD int32_t parseBool(int64_t offset, int64_t size) {
    if (status_ != kOk || !encodingAt(offset, size)) {
      return 0;
    }
    if (dataType(offset) != kBool) {
      fail(kUnsupported);
      return 0;
    }
    EncodingNode node = makeNode(offset, size);
    const int32_t nodeIdx = addNode(node);
    const int64_t pos = prefixSize(offset, size);
    switch (static_cast<Code>(encodingType(offset))) {
      case Code::kTrivial:
        node.bitWidth = 1;
        node.dataOffset = payloadOffset(offset, size, pos + 1);
        break;
      case Code::kConstant:
        node.value = u8(offset, size, pos);
        break;
      case Code::kSparseBool:
        node.value = u8(offset, size, pos);
        node.children[0] = parseLeaf(
            offset + pos + 1, size - pos - 1, /*allowBlockBits=*/true);
        break;
      case Code::kRle: {
        const auto lengthsSize = u32(offset, size, pos);
        node.children[0] =
            parseLeaf(offset + pos + 4, lengthsSize, /*allowBlockBits=*/true);
        node.value = u8(offset, size, pos + 4 + lengthsSize);
        break;
      }
      default:
        fail(kUnsupported);
        return 0;
    }
    if (status_ == kOk) {
      nodes_[nodeIdx] = node;
    }
    return nodeIdx;
  }

  // As setValueType() of NimbleStream.cpp.
  VELOX_WAVE_HD void setValueType(int32_t nodeIdx, uint8_t columnType) {
    while (nodeIdx >= 0) {
      auto& node = nodes_[nodeIdx];
      if (physicalBits(node.dataType) == physicalBits(columnType)) {
        node.dataType = columnType;
      }
      switch (static_cast<Code>(node.encoding)) {
        case Code::kNullable:
        case Code::kDictionary:
          nodeIdx = node.children[0];
          break;
        case Code::kRle:
        case Code::kMainlyConstant:
          nodeIdx = node.children[1];
          break;
        default:
          nodeIdx = -1;
      }
    }
  }

  // Sets the aux offset of each prepare node relative to the stream's aux
  // area, as NimbleBlobDecoder::toDevice(), and returns the total.
  VELOX_WAVE_HD int32_t assignAux() {
    int32_t total = 0;
    for (auto i = 0; i < numPrepare_; ++i) {
      auto& node = nodes_[prepare_[i]];
      node.aux = total;
      total += roundUp8(auxBytes(node));
    }
    return total;
  }

  // As EncodedStream::auxBytes() for the prepare nodes parsed here.
  VELOX_WAVE_HD int32_t auxBytes(const EncodingNode& node) const {
    switch (static_cast<Code>(node.encoding)) {
      case Code::kRle:
        return roundUp8(nodes_[node.children[0]].numRows * 4);
      case Code::kVarint:
        return node.numRows * 4;
      default:
        return rankBitmapSize(node.numRows);
    }
  }

  const uint8_t* const stream_;
  const int64_t size_;
  EncodingNode* const nodes_;
  int32_t numNodes_{0};
  int32_t prepare_[kMaxPrepare];
  int32_t numPrepare_{0};
  int32_t root_{0};
  int32_t status_{kOk};
};

} // namespace facebook::velox::wave::nimble_header
