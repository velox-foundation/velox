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

#include "velox/experimental/wave/exec/ToVelox.h"

#include <atomic>
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/common/ResultStaging.h"
#include "velox/experimental/wave/exec/ToVeloxKernel.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::wave {
namespace {

std::atomic<int64_t> numTransfers{0};
std::atomic<int64_t> numTransferColumns{0};
std::atomic<int64_t> numTransferBytes{0};

// Staging buffers and parameters on the device.
GpuArena& deviceArena() {
  static auto* arena =
      new GpuArena(64UL << 20, getDeviceAllocator(getDevice()), 64UL << 20);
  return *arena;
}

// Destinations of transfers. Velox vectors keep their allocation.
GpuArena& pinnedArena() {
  static auto* arena =
      new GpuArena(64UL << 20, getHostAllocator(getDevice()), 64UL << 20);
  return *arena;
}

constexpr int64_t kRegionAlignment = 64;

int32_t valueWidth(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::TINYINT:
      return 1;
    case TypeKind::SMALLINT:
      return 2;
    case TypeKind::INTEGER:
    case TypeKind::REAL:
      return 4;
    case TypeKind::BIGINT:
    case TypeKind::DOUBLE:
      return 8;
    case TypeKind::TIMESTAMP:
    case TypeKind::HUGEINT:
      return 16;
    default:
      return 0;
  }
}

bool isSupportedKind(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BOOLEAN:
    case TypeKind::VARCHAR:
    case TypeKind::VARBINARY:
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
      return true;
    default:
      return valueWidth(kind) > 0;
  }
}

bool isArrayOrMap(TypeKind kind) {
  return kind == TypeKind::ARRAY || kind == TypeKind::MAP;
}

// Appends the nodes of a column's type in preorder with the children of a node
// next to each other. Node indices are relative to the column's first node.
class NodeBuilder {
 public:
  explicit NodeBuilder(std::vector<TransferNode>& nodes)
      : nodes_(nodes), base_(static_cast<int32_t>(nodes.size())) {}

  // Returns false if the type has a kind that cannot be transferred or is
  // nested too deep.
  bool build(const Type& type) {
    nodes_.emplace_back();
    return fill(0, type, 0);
  }

  int32_t numCounters() const {
    return numCounters_;
  }

 private:
  // 'depth' is the number of kernel calls above 'type'.
  bool fill(int32_t index, const Type& type, int32_t depth) {
    depth += isArrayOrMap(type.kind()) ? 2 : 1;
    if (!isSupportedKind(type.kind()) || depth > kMaxTransferDepth) {
      return false;
    }
    TransferNode node{};
    node.kind = static_cast<int32_t>(type.kind());
    node.width = valueWidth(type.kind());
    node.nullCounter = numCounters_++;
    node.bytesCounter =
        type.kind() == TypeKind::VARCHAR || type.kind() == TypeKind::VARBINARY
        ? numCounters_++
        : -1;
    node.elementCounter = isArrayOrMap(type.kind()) ? numCounters_++ : -1;
    const bool nested = isArrayOrMap(type.kind()) || type.isRow();
    node.numChildren = nested ? static_cast<int32_t>(type.size()) : 0;
    node.firstChild = static_cast<int32_t>(nodes_.size()) - base_;
    node.nulls = -1;
    node.values = -1;
    node.sizes = -1;
    node.bytes = -1;
    nodes_.resize(nodes_.size() + node.numChildren);
    bool flat = !isArrayOrMap(type.kind());
    for (auto i = 0; i < node.numChildren; ++i) {
      if (!fill(node.firstChild + i, *type.childAt(i), depth)) {
        return false;
      }
      flat = flat && nodes_[base_ + node.firstChild + i].flat;
    }
    node.flat = flat;
    nodes_[base_ + index] = node;
    return true;
  }

  std::vector<TransferNode>& nodes_;
  const int32_t base_;
  int32_t numCounters_{0};
};

// Checks the host side Operands of a vector before the kernels follow them.
bool isCompleteOperand(const Type& type, const Operand& operand) {
  if (operand.indexMask == 0) {
    // A constant, read as row 0 for every row.
    return !isArrayOrMap(type.kind()) && !type.isRow();
  }
  if (type.isRow()) {
    if (operand.children == nullptr) {
      return false;
    }
    for (auto i = 0; i < type.size(); ++i) {
      if (!isCompleteOperand(*type.childAt(i), operand.children[i])) {
        return false;
      }
    }
    return true;
  }
  if (operand.size == 0) {
    return true;
  }
  if (isArrayOrMap(type.kind()) && operand.sizes == nullptr) {
    return false;
  }
  return operand.base != nullptr;
}

// A column of a transfer on the host.
struct ColumnPlan {
  const WaveVector* vector;
  int32_t* const* indices;
  int32_t firstNode;
  int32_t numCounters;
  std::vector<int32_t> blockRows;
  std::vector<int32_t> blockFirstRow;
  int32_t numRows{0};
  // Offsets in the parameter block.
  int64_t operand;
  int64_t blockRowsOffset;
  int64_t blockFirstRowOffset;
  int64_t blockStartOffset;
  // Offsets in the device scratch, in int64_t units.
  int64_t blockCounts;
  int64_t warpCounts;

  int32_t numBlocks() const {
    return static_cast<int32_t>(blockRows.size());
  }
};

ColumnPlan makeColumnPlan(
    const TransferSource& source,
    int32_t numBlocks,
    const BlockStatus* status,
    std::vector<TransferNode>& nodes) {
  ColumnPlan column{};
  column.vector = source.vector;
  column.indices = source.indices;
  column.firstNode = static_cast<int32_t>(nodes.size());
  NodeBuilder builder(nodes);
  VELOX_CHECK(builder.build(*source.vector->type()));
  column.numCounters = builder.numCounters();
  const int32_t size = source.vector->size();
  if (status == nullptr) {
    numBlocks = bits::divRoundUp(size, kBlockSize);
  } else if (source.indices != nullptr) {
    // A wrap references rows of the vector only.
    numBlocks = std::min(numBlocks, bits::divRoundUp(size, kBlockSize));
  }
  for (auto block = 0; block < numBlocks; ++block) {
    const int32_t rows = status != nullptr
        ? status[block].numRows
        : std::min(kBlockSize, size - block * kBlockSize);
    column.blockFirstRow.push_back(column.numRows);
    column.blockRows.push_back(rows);
    column.numRows += rows;
  }
  return column;
}

// Host and device copies of the parameters of a transfer.
class ParamBlock {
 public:
  int64_t reserve(int64_t bytes) {
    const int64_t offset = size_;
    size_ = bits::roundUp(size_ + bytes, 16);
    return offset;
  }

  void allocate() {
    host_ = getSmallTransferArena().allocateBytes(size_);
    device_ = deviceArena().allocateBytes(size_);
  }

  template <typename T>
  T* host(int64_t offset) const {
    return reinterpret_cast<T*>(host_->as<char>() + offset);
  }

  template <typename T>
  T* device(int64_t offset) const {
    return reinterpret_cast<T*>(device_->as<char>() + offset);
  }

  int64_t deviceOffset() const {
    return device_->as<char>() - host_->as<char>();
  }

  void toDevice(Stream& stream) const {
    stream.hostToDeviceAsync(device_->as<char>(), host_->as<char>(), size_);
  }

 private:
  int64_t size_{0};
  WaveBufferPtr host_;
  WaveBufferPtr device_;
};

// Lays out the output regions of the nodes of 'column' from the totals of its
// counters. Returns the end of the regions.
int64_t layoutColumn(
    const ColumnPlan& column,
    const std::vector<int64_t>& totals,
    TransferNode* nodes,
    std::vector<int64_t>& nodeRows,
    int64_t offset) {
  auto region = [&](int64_t bytes) {
    const int64_t start = bits::roundUp(offset, kRegionAlignment);
    offset = start + bytes;
    return start;
  };
  const auto numNodes = static_cast<int32_t>(nodeRows.size());
  nodeRows[0] = column.numRows;
  for (auto i = 0; i < numNodes; ++i) {
    auto& node = nodes[i];
    const int64_t rows = nodeRows[i];
    const auto kind = static_cast<TypeKind>(node.kind);
    const int64_t bitmapBytes = bits::nwords(rows) * sizeof(uint64_t);
    if (totals[node.nullCounter] > 0) {
      node.nulls = region(bitmapBytes);
    }
    if (kind == TypeKind::BOOLEAN) {
      node.values = region(bitmapBytes);
    } else if (node.width > 0) {
      node.values = region(rows * node.width);
    } else if (node.bytesCounter >= 0) {
      node.values = region(rows * sizeof(StringView));
      node.bytes = region(totals[node.bytesCounter]);
    } else if (isArrayOrMap(kind)) {
      node.values = region(rows * sizeof(int32_t));
      node.sizes = region(rows * sizeof(int32_t));
    }
    const int64_t childRows =
        isArrayOrMap(kind) ? totals[node.elementCounter] : rows;
    for (auto child = 0; child < node.numChildren; ++child) {
      nodeRows[node.firstChild + child] = childRows;
    }
  }
  return offset;
}

// Builds the Velox vector of node 'index' on views of 'pinned'.
class VectorBuilder {
 public:
  VectorBuilder(
      const TransferNode* nodes,
      const std::vector<int64_t>& nodeRows,
      const std::vector<int64_t>& stringBytes,
      const WaveBufferPtr& pinned,
      memory::MemoryPool& pool)
      : nodes_(nodes),
        nodeRows_(nodeRows),
        stringBytes_(stringBytes),
        pinned_(pinned),
        pool_(pool) {}

  VectorPtr build(const TypePtr& type, int32_t index) const {
    const auto& node = nodes_[index];
    const auto rows = static_cast<vector_size_t>(nodeRows_[index]);
    if (rows == 0) {
      return BaseVector::create(type, 0, &pool_);
    }
    auto nulls = view(node.nulls, bits::nbytes(rows));
    switch (type->kind()) { // NOLINT(clang-diagnostic-switch-enum)
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY: {
        std::vector<BufferPtr> stringBuffers;
        const int64_t bytes = stringBytes_[index];
        if (bytes > 0) {
          stringBuffers.push_back(view(node.bytes, bytes));
        }
        return std::make_shared<FlatVector<velox::StringView>>(
            &pool_,
            type,
            std::move(nulls),
            rows,
            view(node.values, rows * sizeof(StringView)),
            std::move(stringBuffers));
      }
      case TypeKind::ARRAY:
        return std::make_shared<ArrayVector>(
            &pool_,
            type,
            std::move(nulls),
            rows,
            view(node.values, rows * sizeof(int32_t)),
            view(node.sizes, rows * sizeof(int32_t)),
            build(type->childAt(0), node.firstChild));
      case TypeKind::MAP:
        return std::make_shared<MapVector>(
            &pool_,
            type,
            std::move(nulls),
            rows,
            view(node.values, rows * sizeof(int32_t)),
            view(node.sizes, rows * sizeof(int32_t)),
            build(type->childAt(0), node.firstChild),
            build(type->childAt(1), node.firstChild + 1));
      case TypeKind::ROW: {
        std::vector<VectorPtr> fields;
        for (auto i = 0; i < node.numChildren; ++i) {
          fields.push_back(build(type->childAt(i), node.firstChild + i));
        }
        return std::make_shared<RowVector>(
            &pool_, type, std::move(nulls), rows, std::move(fields));
      }
      default:
        return VELOX_DYNAMIC_SCALAR_TYPE_DISPATCH_ALL(
            makeFlat, type->kind(), type, std::move(nulls), rows, node);
    }
  }

 private:
  BufferPtr view(int64_t offset, int64_t bytes) const {
    if (offset < 0) {
      return nullptr;
    }
    return VeloxWaveBufferView::create(
        pinned_, offset, static_cast<int32_t>(bytes));
  }

  template <TypeKind Kind>
  VectorPtr makeFlat(
      const TypePtr& type,
      BufferPtr nulls,
      vector_size_t rows,
      const TransferNode& node) const {
    using T = typename TypeTraits<Kind>::NativeType;
    const int64_t bytes = Kind == TypeKind::BOOLEAN
        ? bits::nbytes(rows)
        : static_cast<int64_t>(rows) * node.width;
    return std::make_shared<FlatVector<T>>(
        &pool_,
        type,
        std::move(nulls),
        rows,
        view(node.values, bytes),
        std::vector<BufferPtr>());
  }

  const TransferNode* nodes_;
  const std::vector<int64_t>& nodeRows_;
  // Bytes of non-inline strings of each node.
  const std::vector<int64_t>& stringBytes_;
  const WaveBufferPtr& pinned_;
  memory::MemoryPool& pool_;
};

// The state of one call of VeloxTransfer::transfer().
class Transfer {
 public:
  Transfer(
      const std::vector<TransferSource>& sources,
      int32_t numBlocks,
      const BlockStatus* status,
      memory::MemoryPool& pool,
      Stream& stream)
      : pool_(pool), stream_(stream) {
    for (const auto& source : sources) {
      columns_.push_back(makeColumnPlan(source, numBlocks, status, nodes_));
    }
  }

  std::vector<VectorPtr> run() {
    setupParams();
    if (numGridBlocks_ > 0) {
      size();
      layout();
      gather();
    }
    return makeVectors();
  }

 private:
  void setupParams() {
    const int64_t paramsOffset = params_.reserve(sizeof(TransferParams));
    const int64_t columnsOffset =
        params_.reserve(sizeof(TransferColumn) * columns_.size());
    nodesOffset_ = params_.reserve(sizeof(TransferNode) * nodes_.size());
    int64_t scratchSize = 0;
    for (auto& column : columns_) {
      const auto numBlocks = column.numBlocks();
      column.operand = params_.reserve(
          sizeof(Operand) *
          (1 + WaveVector::numChildOperands(*column.vector->type())));
      column.blockRowsOffset = params_.reserve(sizeof(int32_t) * numBlocks);
      column.blockFirstRowOffset = params_.reserve(sizeof(int32_t) * numBlocks);
      column.blockStartOffset =
          params_.reserve(sizeof(int64_t) * column.numCounters * numBlocks);
      column.blockCounts = scratchSize;
      scratchSize += static_cast<int64_t>(column.numCounters) * numBlocks;
    }
    // The block counts of all columns come first, for one copy to host.
    numBlockCounts_ = scratchSize;
    for (auto& column : columns_) {
      column.warpCounts = scratchSize;
      scratchSize += static_cast<int64_t>(column.numCounters) *
          column.numBlocks() * kTransferWarps;
    }
    params_.allocate();
    scratch_ =
        deviceArena().allocate<int64_t>(std::max<int64_t>(1, scratchSize));
    auto* params = params_.host<TransferParams>(paramsOffset);
    params->columns = params_.device<TransferColumn>(columnsOffset);
    params->numColumns = static_cast<int32_t>(columns_.size());
    params->nodes = params_.device<TransferNode>(nodesOffset_);
    hostParams_ = params;
    std::copy(
        nodes_.begin(), nodes_.end(), params_.host<TransferNode>(nodesOffset_));
    auto* hostColumns = params_.host<TransferColumn>(columnsOffset);
    for (auto i = 0; i < columns_.size(); ++i) {
      setupColumn(columns_[i], hostColumns[i]);
    }
    params->numGridBlocks = numGridBlocks_;
  }

  void setupColumn(const ColumnPlan& plan, TransferColumn& column) {
    auto* operand = params_.host<Operand>(plan.operand);
    auto* children = operand + 1;
    plan.vector->toOperand(operand, &children, params_.deviceOffset());
    operand->indices = nullptr;
    std::copy(
        plan.blockRows.begin(),
        plan.blockRows.end(),
        params_.host<int32_t>(plan.blockRowsOffset));
    std::copy(
        plan.blockFirstRow.begin(),
        plan.blockFirstRow.end(),
        params_.host<int32_t>(plan.blockFirstRowOffset));
    column.operand = params_.device<Operand>(plan.operand);
    column.indices = plan.indices;
    column.blockRows = params_.device<int32_t>(plan.blockRowsOffset);
    column.blockFirstRow = params_.device<int32_t>(plan.blockFirstRowOffset);
    column.numBlocks = plan.numBlocks();
    column.firstGridBlock = numGridBlocks_;
    column.firstNode = plan.firstNode;
    column.numCounters = plan.numCounters;
    column.warpCounts = scratch_->as<int64_t>() + plan.warpCounts;
    column.blockCounts = scratch_->as<int64_t>() + plan.blockCounts;
    column.blockStart = params_.device<int64_t>(plan.blockStartOffset);
    numGridBlocks_ += plan.numBlocks();
  }

  // Runs the sizing kernel and copies the block counts to host.
  void size() {
    params_.toDevice(stream_);
    launchTransferSizing(
        params_.device<TransferParams>(0), numGridBlocks_, stream_);
    blockCounts_ = getSmallTransferArena().allocate<int64_t>(
        std::max<int64_t>(1, numBlockCounts_));
    stream_.deviceToHostAsync(
        blockCounts_->as<int64_t>(),
        scratch_->as<int64_t>(),
        numBlockCounts_ * sizeof(int64_t));
    stream_.wait();
  }

  // Sets the block starts and the output regions from the block counts.
  void layout() {
    auto* nodes = params_.host<TransferNode>(nodesOffset_);
    stringBytes_.assign(nodes_.size(), 0);
    nodeRows_.assign(nodes_.size(), 0);
    int64_t offset = 0;
    for (auto& column : columns_) {
      const auto numBlocks = column.numBlocks();
      const auto* counts = blockCounts_->as<int64_t>() + column.blockCounts;
      auto* starts = params_.host<int64_t>(column.blockStartOffset);
      std::vector<int64_t> totals(column.numCounters);
      for (auto counter = 0; counter < column.numCounters; ++counter) {
        int64_t sum = 0;
        for (auto block = 0; block < numBlocks; ++block) {
          starts[counter * numBlocks + block] = sum;
          sum += counts[counter * numBlocks + block];
        }
        totals[counter] = sum;
      }
      const auto numNodes = nodeEnd(column) - column.firstNode;
      std::vector<int64_t> rows(numNodes);
      offset =
          layoutColumn(column, totals, nodes + column.firstNode, rows, offset);
      for (auto i = 0; i < numNodes; ++i) {
        const auto& node = nodes[column.firstNode + i];
        nodeRows_[column.firstNode + i] = rows[i];
        if (node.bytesCounter >= 0) {
          stringBytes_[column.firstNode + i] = totals[node.bytesCounter];
        }
      }
    }
    std::copy(nodes, nodes + nodes_.size(), nodes_.begin());
    stagingBytes_ = std::max<int64_t>(kRegionAlignment, offset);
  }

  // Runs the gather kernel and copies the staging buffer to pinned memory.
  void gather() {
    auto staging = deviceArena().allocateBytes(stagingBytes_);
    pinned_ = pinnedArena().allocateBytes(stagingBytes_);
    hostParams_->staging = staging->as<char>();
    hostParams_->host = pinned_->as<char>();
    stream_.memset(staging->as<char>(), 0, stagingBytes_);
    params_.toDevice(stream_);
    launchTransferGather(
        params_.device<TransferParams>(0), numGridBlocks_, stream_);
    stream_.deviceToHostAsync(
        pinned_->as<char>(), staging->as<char>(), stagingBytes_);
    stream_.wait();
    numTransferBytes += stagingBytes_;
  }

  int32_t nodeEnd(const ColumnPlan& column) const {
    const auto index = &column - columns_.data();
    return index + 1 < columns_.size() ? columns_[index + 1].firstNode
                                       : static_cast<int32_t>(nodes_.size());
  }

  std::vector<VectorPtr> makeVectors() {
    ++numTransfers;
    numTransferColumns += static_cast<int64_t>(columns_.size());
    std::vector<VectorPtr> result;
    result.reserve(columns_.size());
    for (const auto& column : columns_) {
      const auto& type = column.vector->type();
      if (column.numRows == 0) {
        result.push_back(BaseVector::create(type, 0, &pool_));
        continue;
      }
      const auto numNodes = nodeEnd(column) - column.firstNode;
      std::vector<int64_t> rows(
          nodeRows_.begin() + column.firstNode,
          nodeRows_.begin() + column.firstNode + numNodes);
      const std::vector<int64_t> stringBytes(
          stringBytes_.begin() + column.firstNode,
          stringBytes_.begin() + column.firstNode + numNodes);
      result.push_back(VectorBuilder(
                           nodes_.data() + column.firstNode,
                           rows,
                           stringBytes,
                           pinned_,
                           pool_)
                           .build(type, 0));
    }
    return result;
  }

  memory::MemoryPool& pool_;
  Stream& stream_;
  std::vector<TransferNode> nodes_;
  std::vector<ColumnPlan> columns_;
  ParamBlock params_;
  TransferParams* hostParams_{nullptr};
  int64_t nodesOffset_{0};
  int32_t numGridBlocks_{0};
  int64_t numBlockCounts_{0};
  WaveBufferPtr scratch_;
  WaveBufferPtr blockCounts_;
  std::vector<int64_t> nodeRows_;
  std::vector<int64_t> stringBytes_;
  int64_t stagingBytes_{0};
  WaveBufferPtr pinned_;
};

} // namespace

// static
bool VeloxTransfer::canTransfer(const WaveVector& vector) {
  std::vector<TransferNode> nodes;
  NodeBuilder builder(nodes);
  if (!builder.build(*vector.type()) ||
      builder.numCounters() > kMaxTransferCounters) {
    return false;
  }
  std::vector<Operand> operands(
      1 + WaveVector::numChildOperands(*vector.type()));
  auto* children = operands.data() + 1;
  vector.toOperand(operands.data(), &children, 0);
  return isCompleteOperand(*vector.type(), operands[0]);
}

// static
std::vector<VectorPtr> VeloxTransfer::transfer(
    const std::vector<TransferSource>& sources,
    int32_t numBlocks,
    const BlockStatus* status,
    memory::MemoryPool& pool,
    Stream& stream) {
  return Transfer(sources, numBlocks, status, pool, stream).run();
}

// static
TransferStats VeloxTransfer::stats() {
  return {numTransfers, numTransferColumns, numTransferBytes};
}

} // namespace facebook::velox::wave
