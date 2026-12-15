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

#include "velox/experimental/fb_dpp/SequenceMergeFunction.h"

#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>

#include "velox/experimental/fb_dpp/SequenceMerge.h"
#include "velox/experimental/wave/common/GpuArena.h"
#include "velox/expression/DecodedArgs.h"
#include "velox/expression/VectorFunction.h"

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;
namespace {

folly::Synchronized<folly::F14FastMap<std::string, std::string>>&
namedConfigs() {
  static folly::Synchronized<folly::F14FastMap<std::string, std::string>>
      configs;
  return configs;
}

// Returns the JSON of the config argument 'config', a JSON object or a name
// given to registerSequenceMergeConfig().
std::string configJson(std::string_view config) {
  if (!config.empty() && config.front() == '{') {
    return std::string(config);
  }
  return namedConfigs().withRLock([&](const auto& configs) {
    auto it = configs.find(std::string(config));
    VELOX_USER_CHECK(
        it != configs.end(), "Unknown seq_merge config: {}", config);
    return it->second;
  });
}

// Device memory for copies of arguments that are not device data.
GpuArena& argumentArena() {
  static auto* arena =
      new GpuArena(1 << 26, getDeviceAllocator(getDevice()), 1UL << 30);
  return *arena;
}

// Unified memory for results, which Velox operators on the host read.
GpuArena& unifiedResultArena() {
  static auto* arena = new GpuArena(1 << 26, getAllocator(getDevice()));
  return *arena;
}

// Device memory for results that a consumer on the device reads.
GpuArena& deviceResultArena() {
  static auto* arena =
      new GpuArena(1 << 26, getDeviceAllocator(getDevice()), 1UL << 30);
  return *arena;
}

// An array argument as a DeviceArray and the device memory it uses.
struct DeviceArgument {
  DeviceArray array;
  std::unique_ptr<WaveVector> vector;
  WaveBufferPtr rows;
};

// Copies 'values' to device memory from argumentArena(). Waits for the copy,
// since 'values' may go away after the return.
template <typename T>
WaveBufferPtr copyToDevice(const std::vector<T>& values, Stream& stream) {
  auto buffer = argumentArena().allocate<T>(
      std::max<int64_t>(static_cast<int64_t>(values.size()), 1));
  if (!values.empty()) {
    stream.hostToDeviceAsync(
        buffer->template as<char>(), values.data(), values.size() * sizeof(T));
    stream.wait();
  }
  return buffer;
}

// Returns the device view of 'field', a child of the base of 'row', an array
// of INTEGER or BIGINT, for the rows of 'row'. The base of 'field' is used in
// place if it is device data. The wrappings of 'row' and 'field' become the
// rows of the DeviceArray.
DeviceArgument deviceArgument(
    const DecodedVector& row,
    const VectorPtr& field,
    int32_t numRows,
    Stream& stream) {
  SelectivityVector allRows(field->size());
  DecodedVector decoded(*field, allRows);
  DeviceArgument result;
  result.vector =
      WaveVector::fromVelox(*decoded.base(), argumentArena(), stream);
  auto& elements = result.vector->childAt(0);
  result.array = DeviceArray{
      .offsets = result.vector->offsets(),
      .sizes = result.vector->sizes(),
      .elements = elements.values<char>(),
      .rows = nullptr,
      .elementBytes = elements.type()->kind() == TypeKind::INTEGER ? 4 : 8,
      .nulls = result.vector->nulls()};
  if (row.isIdentityMapping() && decoded.isIdentityMapping()) {
    return result;
  }
  std::vector<int32_t> indices(numRows);
  for (auto i = 0; i < numRows; ++i) {
    indices[i] = decoded.index(row.index(i));
  }
  result.rows = copyToDevice(indices, stream);
  result.array.rows = result.rows->as<int32_t>();
  return result;
}

// The query time argument as a DeviceColumn and the device memory it uses.
struct QueryTimeArgument {
  DeviceColumn column;
  std::unique_ptr<WaveVector> vector;
  WaveBufferPtr rows;
};

// Returns the device view of 'queryTimes', a BIGINT argument, for 'numRows'
// rows. A flat base is used in place if it is device data, e.g. a value
// computed by Wave from the scan. Other encodings are copied.
QueryTimeArgument queryTimeArgument(
    const VectorPtr& queryTimes,
    const SelectivityVector& rows,
    int32_t numRows,
    Stream& stream,
    memory::MemoryPool* pool) {
  DecodedVector decoded(*queryTimes, rows);
  QueryTimeArgument result;
  if (decoded.base()->encoding() != VectorEncoding::Simple::FLAT) {
    auto flat =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), numRows, pool);
    rows.applyToSelected([&](auto row) {
      if (decoded.isNullAt(row)) {
        flat->setNull(row, true);
      } else {
        flat->set(row, decoded.valueAt<int64_t>(row));
      }
    });
    result.vector = WaveVector::fromVelox(*flat, argumentArena(), stream);
  } else {
    result.vector =
        WaveVector::fromVelox(*decoded.base(), argumentArena(), stream);
    if (!decoded.isIdentityMapping()) {
      std::vector<int32_t> indices(numRows);
      rows.applyToSelected(
          [&](auto row) { indices[row] = decoded.index(row); });
      result.rows = copyToDevice(indices, stream);
    }
  }
  result.column = DeviceColumn{
      .values = result.vector->values<int64_t>(),
      .rows = result.rows ? result.rows->as<int32_t>() : nullptr,
      .nulls = result.vector->nulls()};
  return result;
}

// Returns field 'field' of 'row' for the rows of 'row' without a copy.
VectorPtr wrapField(
    const DecodedVector& row,
    const VectorPtr& field,
    int32_t numRows,
    memory::MemoryPool* pool) {
  if (row.isIdentityMapping()) {
    return field;
  }
  auto indices = allocateIndices(numRows, pool);
  auto* rawIndices = indices->asMutable<vector_size_t>();
  for (auto i = 0; i < numRows; ++i) {
    rawIndices[i] = row.index(i);
  }
  return BaseVector::wrapInDictionary(nullptr, indices, numRows, field);
}

class SequenceMergeFunction : public exec::VectorFunction {
 public:
  SequenceMergeFunction(SequenceMergeConfig config, RowTypePtr loggedType)
      : config_(config), merger_(std::move(config), std::move(loggedType)) {}

  static constexpr int32_t kQueryTimeArg = 3;

  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto numRows = rows.end();
    SequenceMerger::Input input;
    input.numRows = numRows;
    exec::LocalDecodedVector windows(context, *args[0], rows);
    const auto* windowRows = windows->base()->asUnchecked<RowVector>();
    for (const auto& sequence : config_.sequences) {
      auto& rowWindows = input.windows.emplace_back(numRows);
      addWindows(
          *windows,
          windowRows->childAt(sequence.windowsField),
          rows,
          rowWindows);
    }
    Stream stream;
    exec::LocalDecodedVector logged(context, *args[1], rows);
    const auto* loggedRows = logged->base()->asUnchecked<RowVector>();
    std::vector<DeviceArgument> arguments;
    for (const auto& field : loggedRows->children()) {
      arguments.push_back(deviceArgument(*logged, field, numRows, stream));
      input.logged.push_back(arguments.back().array);
    }
    WaveBufferPtr loggedNulls;
    if (logged->mayHaveNulls()) {
      std::vector<uint8_t> flags(numRows, kNotNull);
      rows.applyToSelected([&](auto row) {
        flags[row] = logged->isNullAt(row) ? kNull : kNotNull;
      });
      loggedNulls = copyToDevice(flags, stream);
      input.loggedNulls = loggedNulls->as<uint8_t>();
    }
    std::optional<QueryTimeArgument> queryTimes;
    if (args.size() > kQueryTimeArg) {
      queryTimes = queryTimeArgument(
          args[kQueryTimeArg], rows, numRows, stream, context.pool());
      input.queryTimes = queryTimes->column;
    }
    auto merged = merger_.merge(
        input,
        config_.deviceResult ? deviceResultArena() : unifiedResultArena(),
        unifiedResultArena(),
        stream,
        *context.pool());
    std::vector<VectorPtr> fields;
    for (auto i = 0; i < merged.size(); ++i) {
      fields.push_back(
          merged[i]
              ? merged[i]->toVelox(context.pool())
              : wrapField(
                    *logged, loggedRows->childAt(i), numRows, context.pool()));
    }
    context.moveOrCopyResult(
        std::make_shared<RowVector>(
            context.pool(), outputType, nullptr, numRows, std::move(fields)),
        rows,
        result);
  }

 private:
  // Sets the windows of each row of 'rows' from field 'field' of the windows
  // ROW, an ARRAY(VARBINARY).
  static void addWindows(
      const DecodedVector& windows,
      const VectorPtr& field,
      const SelectivityVector& rows,
      std::vector<std::vector<std::string_view>>& rowWindows) {
    if (field->isConstantEncoding() && field->isNullAt(0)) {
      return;
    }
    SelectivityVector allRows(field->size());
    DecodedVector arrays(*field, allRows);
    const auto* base = arrays.base()->asUnchecked<ArrayVector>();
    SelectivityVector allElements(base->elements()->size());
    DecodedVector values(*base->elements(), allElements);
    rows.applyToSelected([&](auto row) {
      if (windows.isNullAt(row)) {
        return;
      }
      const auto index = windows.index(row);
      if (arrays.isNullAt(index)) {
        return;
      }
      const auto arrayIndex = arrays.index(index);
      const auto offset = base->offsetAt(arrayIndex);
      for (auto i = 0; i < base->sizeAt(arrayIndex); ++i) {
        const auto value = values.valueAt<StringView>(offset + i);
        rowWindows[row].emplace_back(value.data(), value.size());
      }
    });
  }

  const SequenceMergeConfig config_;
  const SequenceMerger merger_;
};

std::vector<exec::FunctionSignaturePtr> signatures() {
  return {
      exec::FunctionSignatureBuilder()
          .typeVariable("W")
          .typeVariable("L")
          .returnType("L")
          .argumentType("W")
          .argumentType("L")
          .constantArgumentType("varchar")
          .build(),
      exec::FunctionSignatureBuilder()
          .typeVariable("W")
          .typeVariable("L")
          .returnType("L")
          .argumentType("W")
          .argumentType("L")
          .constantArgumentType("varchar")
          .argumentType("bigint")
          .build()};
}

std::shared_ptr<exec::VectorFunction> makeSequenceMerge(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& /*config*/) {
  VELOX_USER_CHECK(
      inputArgs.size() == 3 || inputArgs.size() == 4,
      "{} takes 3 or 4 arguments",
      name);
  const auto& windowsType = inputArgs[0].type;
  const auto& loggedType = inputArgs[1].type;
  VELOX_USER_CHECK(windowsType->isRow(), "{} takes the windows as a ROW", name);
  VELOX_USER_CHECK(
      loggedType->isRow(), "{} takes the logged events as a ROW", name);
  const auto& config = inputArgs[2].constantValue;
  VELOX_USER_CHECK_NOT_NULL(config, "{} needs a constant config", name);
  const auto json = config->as<ConstantVector<StringView>>()->valueAt(0);
  auto mergeConfig = SequenceMergeConfig::parse(
      configJson(std::string_view(json.data(), json.size())),
      windowsType->asRow(),
      loggedType->asRow());
  VELOX_USER_CHECK(
      !mergeConfig.needsQueryTime() || inputArgs.size() == 4,
      "{} with a history window takes the query time as the 4th argument",
      name);
  return std::make_shared<SequenceMergeFunction>(
      std::move(mergeConfig), asRowType(loggedType));
}

} // namespace

void registerSequenceMergeFunction(const std::string& name) {
  // A null 'windows', e.g. from an index lookup without a match, merges the
  // logged events alone.
  exec::registerStatefulVectorFunction(
      name,
      signatures(),
      makeSequenceMerge,
      exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build());
}

void registerSequenceMergeConfig(const std::string& name, std::string json) {
  namedConfigs().wlock()->insert_or_assign(name, std::move(json));
}

} // namespace facebook::velox::fb_dpp
