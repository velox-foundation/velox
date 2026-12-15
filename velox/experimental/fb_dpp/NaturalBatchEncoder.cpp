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

#include "velox/experimental/fb_dpp/NaturalBatchEncoder.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/experimental/fb_dpp/TensorKernels.h"

namespace facebook::velox::fb_dpp {

namespace encoder = a11::encoder;

namespace {

enum class ColumnKind {
  kDense,
  kJagged,
  kWeighted,
  kEvent,
  kKeyedJagged,
};

std::optional<at::ScalarType> scalarType(TypeKind kind) {
  switch (kind) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::BIGINT:
      return at::kLong;
    case TypeKind::INTEGER:
      return at::kInt;
    case TypeKind::REAL:
      return at::kFloat;
    case TypeKind::DOUBLE:
      return at::kDouble;
    default:
      return std::nullopt;
  }
}

bool isScalarDense(
    const encoder::FeatureValueEncoding& encoding,
    encoder::DenseFeatureType featureType) {
  if (!encoding.dense()) {
    return false;
  }
  const auto& dense = *encoding.dense();
  return *dense.featureType() == featureType && !dense.valueType().has_value();
}

encoder::NullHandling nullHandlingOf(
    const encoder::FeatureValueEncoding& encoding) {
  return *encoding.dense()->nullHandling();
}

// The encoding of a jagged column's values, or nullptr if 'encoding' is not a
// jagged encoding the encoder supports.
const encoder::FeatureValueEncoding* jaggedValues(
    const encoder::FeatureValueEncoding& encoding) {
  if (!encoding.jagged()) {
    return nullptr;
  }
  const auto& jagged = *encoding.jagged();
  if (*jagged.maskShortFeatures() ||
      jagged.deduplicateFeatureIds().has_value() ||
      !jagged.valueEncoding().has_value()) {
    return nullptr;
  }
  return &*jagged.valueEncoding();
}

// The scalar encoding at the bottom of a column's metadata.
const encoder::FeatureValueEncoding& leafEncoding(
    const encoder::FeatureValueEncoding& encoding) {
  const auto* values = jaggedValues(encoding);
  return values == nullptr ? encoding : leafEncoding(*values);
}

bool isScalarArray(const Type& type) {
  return type.isArray() && scalarType(type.childAt(0)->kind()).has_value();
}

std::optional<ColumnKind> classifyCombined(
    const encoder::FeatureValueEncoding& encoding,
    const Type& type,
    std::string& reason) {
  const auto& values = *jaggedValues(encoding);
  const auto& jagged = *encoding.jagged();
  if (!type.isRow() || type.size() == 0 ||
      *jagged.indexType() != encoder::KjtIndexType::INT64 ||
      *jagged.boundaryRepr() != encoder::BoundaryRepr::LENGTHS ||
      !isScalarDense(values, encoder::DenseFeatureType::SCALAR) ||
      nullHandlingOf(values) != encoder::NullHandling::SKIP) {
    reason =
        "COMBINED jagged columns must be SKIP with LENGTHS and INT64 index type";
    return std::nullopt;
  }
  for (const auto& child : type.asRow().children()) {
    if (!child->isArray() || child->childAt(0)->kind() != TypeKind::BIGINT) {
      reason = "COMBINED jagged columns must be ROW of ARRAY(BIGINT)";
      return std::nullopt;
    }
  }
  return ColumnKind::kKeyedJagged;
}

std::optional<ColumnKind> classifySingleJagged(
    const encoder::FeatureValueEncoding& values,
    const Type& type,
    std::string& reason) {
  if (isScalarDense(values, encoder::DenseFeatureType::SCALAR) &&
      isScalarArray(type)) {
    return ColumnKind::kJagged;
  }
  if (isScalarDense(values, encoder::DenseFeatureType::WEIGHTED) &&
      nullHandlingOf(values) == encoder::NullHandling::SKIP && type.isMap() &&
      type.childAt(0)->kind() == TypeKind::BIGINT &&
      type.childAt(1)->kind() == TypeKind::REAL) {
    return ColumnKind::kWeighted;
  }
  if (const auto* inner = jaggedValues(values)) {
    if (isScalarDense(*inner, encoder::DenseFeatureType::SCALAR) &&
        type.isArray() && isScalarArray(*type.childAt(0))) {
      return ColumnKind::kEvent;
    }
  }
  reason =
      "jagged SINGLE columns must be ARRAY, MAP(BIGINT, REAL) or ARRAY(ARRAY) "
      "of BIGINT, INTEGER, REAL or DOUBLE";
  return std::nullopt;
}

// Returns the kind of a column, or std::nullopt with 'reason' set.
std::optional<ColumnKind> classify(
    const encoder::ColumnMetadata& column,
    const Type& type,
    std::string& reason) {
  if (column.featureIds().has_value()) {
    reason = "featureIds are not supported";
    return std::nullopt;
  }
  const auto format = *column.outputFormat();
  const auto& encoding = *column.encoding();
  if (isScalarDense(encoding, encoder::DenseFeatureType::SCALAR)) {
    if ((format == encoder::FeatureOutputFormat::SINGLE ||
         format == encoder::FeatureOutputFormat::COMBINED) &&
        scalarType(type.kind()).has_value() &&
        nullHandlingOf(encoding) != encoder::NullHandling::SKIP) {
      return ColumnKind::kDense;
    }
    reason =
        "dense columns must be SINGLE or COMBINED BIGINT, INTEGER, REAL or "
        "DOUBLE";
    return std::nullopt;
  }
  const auto* values = jaggedValues(encoding);
  if (values == nullptr) {
    reason = "only scalar dense and plain jagged encodings are supported";
    return std::nullopt;
  }
  if (format == encoder::FeatureOutputFormat::COMBINED) {
    return classifyCombined(encoding, type, reason);
  }
  if (format != encoder::FeatureOutputFormat::SINGLE) {
    reason = "jagged columns must be SINGLE or COMBINED";
    return std::nullopt;
  }
  return classifySingleJagged(*values, type, reason);
}

bool isDeviceAccessible(const void* pointer) {
  cudaPointerAttributes attributes;
  if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attributes.type == cudaMemoryTypeDevice ||
      attributes.type == cudaMemoryTypeManaged;
}

// Returns a buffer of the rows of 'vector' or of its descendants, nullptr if
// none has rows.
const void* anyBuffer(wave::WaveVector& vector) {
  if (vector.size() > 0) {
    if (vector.type()->kind() != TypeKind::ROW) {
      return vector.values<char>();
    }
    if (vector.nulls() != nullptr) {
      return vector.nulls();
    }
  }
  for (int32_t i = 0; i < vector.numChildren(); ++i) {
    if (const auto* buffer = anyBuffer(vector.childAt(i))) {
      return buffer;
    }
  }
  return nullptr;
}

bool isInHostMemory(wave::WaveVector& vector) {
  const auto* buffer = anyBuffer(vector);
  return buffer != nullptr && !isDeviceAccessible(buffer);
}

DeviceNulls nullsOf(wave::WaveVector& vector) {
  return {.flags = vector.size() > 0 ? vector.nulls() : nullptr};
}

wave::WaveVector& childOf(wave::WaveVector& vector, int32_t index) {
  VELOX_CHECK_LT(
      index,
      vector.numChildren(),
      "Wave vector has no child vector: {}",
      vector.type()->toString());
  return vector.childAt(index);
}

// One level of arrays: the offsets and sizes of the arrays and the null flags
// of their elements.
struct Level {
  DeviceArrayBase base;
  DeviceNulls elementNulls;
};

Level levelOf(wave::WaveVector& arrays, wave::WaveVector& elements) {
  Level level{.elementNulls = nullsOf(elements)};
  if (arrays.size() > 0) {
    level.base = {.offsets = arrays.offsets(), .sizes = arrays.sizes()};
  }
  return level;
}

// The scalar values a chain ends in.
struct Leaf {
  const void* values{nullptr};
  int32_t width{0};
  at::ScalarType dtype;
  DeviceNulls nulls;
};

Leaf leafOf(wave::WaveVector& vector) {
  const auto& type = *vector.type();
  return {
      .values = vector.size() > 0 ? vector.values<char>() : nullptr,
      .width = static_cast<int32_t>(type.cppSizeInBytes()),
      .dtype = scalarType(type.kind()).value(),
      .nulls = nullsOf(vector)};
}

// The nested arrays of one feature, from the rows down to the scalar leaves.
// Levels are expanded one at a time: each level's lengths, exclusive prefix
// sums and element positions.
struct Chain {
  int64_t numRows{0};
  // Positions in the top vector, empty for rows 0..numRows-1. Set by
  // KeyedJagged columns to the rows of the ROW vector.
  at::Tensor topPositions;
  // Null flags of the top vector. Only used when 'levels' is not empty;
  // otherwise the leaves are the top vector.
  DeviceNulls top;
  std::vector<Level> levels;
  // One leaf, or the keys and the values of a map.
  std::vector<Leaf> leaves;
  bool skipNullLeaves{false};
  bool addMask{false};

  // Results, per level.
  std::vector<at::Tensor> lengths;
  std::vector<at::Tensor> starts;
  // Per level, the number of positions at the level below.
  std::vector<int64_t> numElements;
  at::Tensor positions;

  // Results, per leaf.
  std::vector<at::Tensor> values;
  std::vector<at::Tensor> masks;
};

at::Tensor emptyLong(int64_t size, c10::Device device) {
  return at::empty({size}, at::TensorOptions().dtype(at::kLong).device(device));
}

const int64_t* longPointer(const at::Tensor& tensor) {
  return tensor.defined() ? tensor.const_data_ptr<int64_t>() : nullptr;
}

DeviceSkipFilter skipFilter(const Chain& chain) {
  DeviceSkipFilter filter;
  if (!chain.skipNullLeaves) {
    return filter;
  }
  for (const auto& leaf : chain.leaves) {
    filter.nulls[filter.numNulls++] = leaf.nulls;
  }
  return filter;
}

class ChainRunner {
 public:
  ChainRunner(
      std::vector<Chain*> chains,
      c10::Device device,
      cudaStream_t stream)
      : chains_{std::move(chains)}, device_{device}, stream_{stream} {}

  void run() {
    for (auto* chain : chains_) {
      startChain(*chain);
    }
    size_t maxLevels{0};
    for (const auto* chain : chains_) {
      maxLevels = std::max(maxLevels, chain->levels.size());
    }
    for (size_t level = 0; level < maxLevels; ++level) {
      runLevel(level);
    }
    for (auto* chain : chains_) {
      gatherLeaves(*chain);
    }
  }

 private:
  void startChain(Chain& chain) {
    if (chain.levels.empty()) {
      chain.positions = chain.topPositions;
      return;
    }
    chain.positions = emptyLong(chain.numRows, device_);
    resolvePositions(
        chain.numRows,
        longPointer(chain.topPositions),
        chain.top,
        chain.positions.data_ptr<int64_t>(),
        stream_);
  }

  void runLevel(size_t level) {
    std::vector<Chain*> active;
    std::vector<at::Tensor> lastSums;
    for (auto* chain : chains_) {
      if (level < chain->levels.size()) {
        active.push_back(chain);
        lastSums.push_back(launchLengths(*chain, level));
      }
    }
    const auto totals = at::cat(lastSums).cpu();
    for (size_t i = 0; i < active.size(); ++i) {
      expand(*active[i], level, totals.const_data_ptr<int64_t>()[i]);
    }
  }

  // Launches the lengths and prefix sums of 'level'. Returns the total as a
  // one element device tensor.
  at::Tensor launchLengths(Chain& chain, size_t level) {
    const auto numPositions = chain.positions.size(0);
    const bool lastLevel = level + 1 == chain.levels.size();
    auto lengths = emptyLong(numPositions, device_);
    arrayLengths(
        numPositions,
        chain.positions.const_data_ptr<int64_t>(),
        chain.levels[level].base,
        lastLevel ? skipFilter(chain) : DeviceSkipFilter{},
        lengths.data_ptr<int64_t>(),
        stream_);
    const auto inclusive = at::cumsum(lengths, 0);
    chain.starts.push_back(inclusive - lengths);
    chain.lengths.push_back(std::move(lengths));
    if (numPositions == 0) {
      return at::zeros({1}, inclusive.options());
    }
    return inclusive.narrow(0, numPositions - 1, 1);
  }

  void expand(Chain& chain, size_t level, int64_t numElements) {
    const bool lastLevel = level + 1 == chain.levels.size();
    const auto& arrays = chain.levels[level];
    auto elements = emptyLong(numElements, device_);
    expandArrays(
        chain.positions.size(0),
        chain.positions.const_data_ptr<int64_t>(),
        arrays.base,
        lastLevel ? skipFilter(chain) : DeviceSkipFilter{},
        chain.starts.back().const_data_ptr<int64_t>(),
        elements.data_ptr<int64_t>(),
        stream_);
    chain.numElements.push_back(numElements);
    if (lastLevel) {
      chain.positions = std::move(elements);
      return;
    }
    chain.positions = emptyLong(numElements, device_);
    resolvePositions(
        numElements,
        elements.const_data_ptr<int64_t>(),
        arrays.elementNulls,
        chain.positions.data_ptr<int64_t>(),
        stream_);
  }

  void gatherLeaves(Chain& chain) {
    const auto numValues =
        chain.levels.empty() ? chain.numRows : chain.numElements.back();
    for (const auto& leaf : chain.leaves) {
      auto positions = emptyLong(numValues, device_);
      resolvePositions(
          numValues,
          longPointer(chain.positions),
          leaf.nulls,
          positions.data_ptr<int64_t>(),
          stream_);
      auto values = at::empty(
          {numValues}, at::TensorOptions().dtype(leaf.dtype).device(device_));
      at::Tensor mask;
      if (chain.addMask) {
        mask = at::empty(
            {numValues}, at::TensorOptions().dtype(at::kBool).device(device_));
      }
      gatherValues(
          numValues,
          positions.const_data_ptr<int64_t>(),
          leaf.values,
          leaf.width,
          values.data_ptr(),
          mask.defined() ? mask.data_ptr<bool>() : nullptr,
          stream_);
      chain.values.push_back(std::move(values));
      chain.masks.push_back(std::move(mask));
    }
  }

  const std::vector<Chain*> chains_;
  const c10::Device device_;
  const cudaStream_t stream_;
};

a11::TensorPtr denseLeaf(const Chain& chain) {
  if (chain.addMask) {
    return std::make_shared<a11::DenseMaskedTensor>(
        chain.values[0], chain.masks[0], 0);
  }
  return std::make_shared<a11::DenseTensor>(chain.values[0], 0);
}

} // namespace

struct NaturalBatchEncoder::Column {
  std::string name;
  column_index_t channel;
  const encoder::ColumnMetadata* metadata;
  ColumnKind kind;
  encoder::NullHandling nullHandling;
  a11::JaggedRepr repr{a11::JaggedRepr::Offsets};
  std::vector<std::string> keys;

  // The chains of this column in the current encode().
  std::vector<Chain> chains;
  // Null flags of the ROW vector of a KeyedJagged column.
  DeviceNulls rows;

  void stage(wave::WaveVector& vector);

  a11::TensorPtr assemble() const;

  at::Tensor boundaries(const Chain& chain, size_t level) const {
    return repr == a11::JaggedRepr::Lengths ? chain.lengths[level]
                                            : chain.starts[level];
  }
};

void NaturalBatchEncoder::Column::stage(wave::WaveVector& vector) {
  chains.clear();
  const auto numRows = static_cast<int64_t>(vector.size());
  auto newChain = [&]() -> Chain& {
    auto& chain = chains.emplace_back();
    chain.numRows = numRows;
    chain.skipNullLeaves = nullHandling == encoder::NullHandling::SKIP;
    chain.addMask = nullHandling == encoder::NullHandling::ADD_MASK;
    return chain;
  };
  // A chain over arrays (or maps) 'arrays' whose elements are the leaves.
  auto newArrayChain = [&](wave::WaveVector& arrays) -> Chain& {
    auto& chain = newChain();
    chain.top = nullsOf(arrays);
    auto& elements = childOf(arrays, 0);
    chain.levels.push_back(levelOf(arrays, elements));
    chain.leaves.push_back(leafOf(elements));
    return chain;
  };
  switch (kind) {
    case ColumnKind::kDense:
      newChain().leaves.push_back(leafOf(vector));
      break;
    case ColumnKind::kJagged:
      newArrayChain(vector);
      break;
    case ColumnKind::kWeighted:
      newArrayChain(vector).leaves.push_back(leafOf(childOf(vector, 1)));
      break;
    case ColumnKind::kEvent: {
      auto& chain = newChain();
      chain.top = nullsOf(vector);
      auto& inner = childOf(vector, 0);
      auto& values = childOf(inner, 0);
      chain.levels.push_back(levelOf(vector, inner));
      chain.levels.push_back(levelOf(inner, values));
      chain.leaves.push_back(leafOf(values));
      break;
    }
    case ColumnKind::kKeyedJagged:
      rows = nullsOf(vector);
      for (int32_t i = 0; i < keys.size(); ++i) {
        newArrayChain(childOf(vector, i));
      }
      break;
  }
}

a11::TensorPtr NaturalBatchEncoder::Column::assemble() const {
  switch (kind) {
    case ColumnKind::kDense:
      return denseLeaf(chains[0]);
    case ColumnKind::kJagged:
      return std::make_shared<a11::JaggedTensor>(
          denseLeaf(chains[0]), boundaries(chains[0], 0), repr);
    case ColumnKind::kWeighted: {
      const auto& chain = chains[0];
      return std::make_shared<a11::JaggedTensor>(
          std::make_shared<a11::DenseWeightedTensor>(
              chain.values[0], chain.values[1], 0),
          boundaries(chain, 0),
          repr);
    }
    case ColumnKind::kEvent: {
      const auto& chain = chains[0];
      auto inner = std::make_shared<a11::JaggedTensor>(
          denseLeaf(chain), boundaries(chain, 1), repr);
      return std::make_shared<a11::JaggedTensor>(
          std::move(inner), boundaries(chain, 0), repr);
    }
    case ColumnKind::kKeyedJagged: {
      std::vector<at::Tensor> lengths;
      std::vector<at::Tensor> values;
      for (const auto& chain : chains) {
        lengths.push_back(chain.lengths[0]);
        values.push_back(chain.values[0]);
      }
      return std::make_shared<a11::KeyedJaggedTensor>(
          keys,
          at::stack(lengths),
          std::make_shared<a11::DenseTensor>(at::cat(values), 0));
    }
  }
  VELOX_UNREACHABLE();
}

NaturalBatchEncoder::NaturalBatchEncoder(
    std::shared_ptr<const encoder::TensorEncodingMetadata> metadata,
    const RowTypePtr& inputType,
    c10::Device device,
    memory::MemoryPool& pool)
    : metadata_{std::move(metadata)},
      device_{device},
      pool_{pool},
      numInputColumns_{static_cast<column_index_t>(inputType->size())} {
  VELOX_CHECK(device_.is_cuda(), "NaturalBatchEncoder needs a CUDA device");
  const auto& columns = *metadata_->columns();
  for (column_index_t channel = 0; channel < inputType->size(); ++channel) {
    const auto& name = inputType->nameOf(channel);
    const auto it = columns.find(name);
    if (it == columns.end()) {
      continue;
    }
    std::string reason;
    const auto kind =
        classify(it->second, *inputType->childAt(channel), reason);
    VELOX_USER_CHECK(
        kind.has_value(),
        "Column cannot be encoded on the GPU: {}: {}",
        name,
        reason);
    auto column = std::make_unique<Column>();
    column->name = name;
    column->channel = channel;
    column->metadata = &it->second;
    column->kind = kind.value();
    column->nullHandling = nullHandlingOf(leafEncoding(*it->second.encoding()));
    if (const auto& jagged = it->second.encoding()->jagged()) {
      column->repr = *jagged->boundaryRepr() == encoder::BoundaryRepr::LENGTHS
          ? a11::JaggedRepr::Lengths
          : a11::JaggedRepr::Offsets;
    }
    if (column->kind == ColumnKind::kKeyedJagged) {
      column->keys = inputType->childAt(channel)->asRow().names();
    }
    columns_.push_back(std::move(column));
  }
  VELOX_USER_CHECK_EQ(
      columns_.size(),
      columns.size(),
      "Encoding metadata has columns absent from the input type");
}

NaturalBatchEncoder::~NaturalBatchEncoder() = default;

std::string NaturalBatchEncoder::unsupportedReason(
    const encoder::TensorEncodingMetadata& metadata,
    const RowType& inputType) {
  for (const auto& [name, column] : *metadata.columns()) {
    const auto channel = inputType.getChildIdxIfExists(name);
    if (!channel.has_value()) {
      return fmt::format("Column is absent from the input type: {}", name);
    }
    std::string reason;
    if (!classify(column, *inputType.childAt(channel.value()), reason)) {
      return fmt::format("{}: {}", name, reason);
    }
  }
  return "";
}

std::vector<std::string> NaturalBatchEncoder::columnNames() const {
  std::vector<std::string> names;
  names.reserve(columns_.size());
  for (const auto& column : columns_) {
    names.push_back(column->name);
  }
  return names;
}

std::vector<a11::TensorPtr> NaturalBatchEncoder::encode(
    const std::vector<wave::WaveVector*>& input) {
  VELOX_CHECK_EQ(input.size(), numInputColumns_);
  const c10::cuda::CUDAGuard guard(device_);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index()).stream();
  std::vector<a11::TensorPtr> result(columns_.size());
  std::vector<Chain*> chains;
  for (size_t i = 0; i < columns_.size(); ++i) {
    auto& column = *columns_[i];
    auto& vector = *input[column.channel];
    VELOX_CHECK_EQ(vector.size(), input[columns_[0]->channel]->size());
    if (isInHostMemory(vector)) {
      result[i] = a11::encode(vector.toVelox(&pool_), column.metadata);
      continue;
    }
    column.stage(vector);
    if (column.kind == ColumnKind::kKeyedJagged) {
      auto rowPositions = emptyLong(vector.size(), device_);
      resolvePositions(
          vector.size(),
          nullptr,
          column.rows,
          rowPositions.data_ptr<int64_t>(),
          stream);
      for (auto& chain : column.chains) {
        chain.topPositions = rowPositions;
      }
    }
    for (auto& chain : column.chains) {
      chains.push_back(&chain);
    }
  }
  ChainRunner(std::move(chains), device_, stream).run();

  for (size_t i = 0; i < columns_.size(); ++i) {
    auto& column = *columns_[i];
    if (result[i] == nullptr) {
      result[i] = column.assemble();
    }
    column.chains.clear();
    column.rows = {};
  }
  return result;
}

} // namespace facebook::velox::fb_dpp
