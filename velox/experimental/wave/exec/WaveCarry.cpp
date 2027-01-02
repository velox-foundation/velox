/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include "velox/experimental/wave/exec/WaveCarry.h"

#include <atomic>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>
#include <folly/container/F14Set.h>

#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/experimental/wave/common/Gather.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/expression/Expr.h"
#include "velox/expression/ExprConstants.h"
#include "velox/expression/VectorFunction.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::wave {

namespace {

struct RegisteredCarry {
  // The node of the plan that the carry is for. Gone when the plan is.
  std::weak_ptr<const core::PlanNode> hostStart;
  WaveCarryInfo info;
};

folly::Synchronized<folly::F14FastMap<std::string, RegisteredCarry>>&
carryInfos() {
  static folly::Synchronized<folly::F14FastMap<std::string, RegisteredCarry>>
      infos;
  return infos;
}

} // namespace

void registerWaveCarry(const core::PlanNodePtr& hostStart, WaveCarryInfo info) {
  auto infos = carryInfos().wlock();
  folly::erase_if(*infos, [](const auto& entry) {
    return entry.second.hostStart.expired();
  });
  infos->insert_or_assign(
      hostStart->id(), RegisteredCarry{hostStart, std::move(info)});
}

std::optional<WaveCarryInfo> waveCarryInfo(
    const core::PlanNodeId& hostStartId) {
  auto infos = carryInfos().rlock();
  auto it = infos->find(hostStartId);
  if (it == infos->end() || it->second.hostStart.expired()) {
    return std::nullopt;
  }
  return it->second.info;
}

namespace {

// The first host project reads the sequence from its Wave input batch.
class WaveCarryBatch final : public RowVector {
 public:
  WaveCarryBatch(
      memory::MemoryPool* pool,
      const RowTypePtr& type,
      vector_size_t numRows,
      std::vector<VectorPtr> children,
      int64_t sequence,
      int64_t bridgeId)
      : RowVector(pool, type, nullptr, numRows, std::move(children)),
        sequence(sequence),
        bridgeId(bridgeId) {}

  const int64_t sequence;
  const int64_t bridgeId;
};

} // namespace

RowVectorPtr makeWaveCarryBatch(
    memory::MemoryPool* pool,
    const RowTypePtr& type,
    vector_size_t numRows,
    std::vector<VectorPtr> children,
    int64_t sequence,
    int64_t bridgeId) {
  return std::make_shared<WaveCarryBatch>(
      pool, type, numRows, std::move(children), sequence, bridgeId);
}

namespace {

folly::Synchronized<folly::F14FastMap<int64_t, std::weak_ptr<WaveCarryBridge>>>&
bridges() {
  static folly::Synchronized<
      folly::F14FastMap<int64_t, std::weak_ptr<WaveCarryBridge>>>
      bridges;
  return bridges;
}

int64_t newBridgeId() {
  static std::atomic<int64_t> counter{0};
  return ++counter;
}

} // namespace

WaveCarryBridge::WaveCarryBridge(std::vector<column_index_t> channels)
    : channels_(std::move(channels)), id_(newBridgeId()) {}

WaveCarryBridge::~WaveCarryBridge() {
  bridges().wlock()->erase(id_);
}

void WaveCarryBridge::registerBridge(
    const std::shared_ptr<WaveCarryBridge>& bridge) {
  bridges().wlock()->insert_or_assign(bridge->id(), bridge);
}

std::shared_ptr<WaveCarryBridge> WaveCarryBridge::find(int64_t id) {
  auto locked = bridges().rlock();
  auto it = locked->find(id);
  return it == locked->end() ? nullptr : it->second.lock();
}

namespace {

folly::Synchronized<folly::F14FastMap<std::string, WaveDeviceFunction>>&
deviceFunctions() {
  static folly::Synchronized<folly::F14FastMap<std::string, WaveDeviceFunction>>
      functions;
  return functions;
}

} // namespace

void registerWaveDeviceFunction(
    const std::string& name,
    WaveDeviceFunction function) {
  deviceFunctions().wlock()->insert_or_assign(name, std::move(function));
}

std::optional<WaveDeviceFunction> waveDeviceFunction(const std::string& name) {
  auto functions = deviceFunctions().rlock();
  auto it = functions->find(name);
  if (it == functions->end()) {
    return std::nullopt;
  }
  return it->second;
}

namespace {

std::atomic<int64_t> deviceArgumentLoads{0};

// Memory for the rows of WaveDeviceArguments on the way to the host.
GpuArena& loadArena() {
  static auto* arena = new GpuArena(1 << 26, getAllocator(getDevice()));
  return *arena;
}

// Copies the rows of a WaveDeviceArgument to a host Velox vector.
class WaveDeviceArgumentLoader : public VectorLoader {
 public:
  WaveDeviceArgumentLoader(
      memory::MemoryPool* pool,
      TypePtr type,
      std::shared_ptr<const WaveDeviceArgument::Parts> parts)
      : pool_(pool), type_(std::move(type)), parts_(std::move(parts)) {}

 private:
  void loadInternal(
      RowSet /*rows*/,
      ValueHook* hook,
      vector_size_t resultSize,
      VectorPtr* result) override {
    VELOX_CHECK_NULL(hook);
    ++deviceArgumentLoads;
    // Only the rows of the call are read: others, e.g. dropped by a filter, may
    // never have been written.
    auto parts = *parts_;
    VELOX_CHECK(!parts.empty());
    for (vector_size_t row = 0; row < resultSize; ++row) {
      const bool isSkipped =
          std::all_of(parts.begin(), parts.end(), [&](const auto& part) {
            return part.indices[row] == kGatherSkip;
          });
      if (isSkipped) {
        parts[0].indices[row] = kGatherZero;
      }
    }
    for (auto& part : parts) {
      part.indices.resize(resultSize);
    }
    Stream stream;
    auto gathered = WaveVector::gather(parts, resultSize, loadArena(), stream);
    *result = gathered->toVelox(pool_);
  }

  memory::MemoryPool* const pool_;
  const TypePtr type_;
  const std::shared_ptr<const WaveDeviceArgument::Parts> parts_;
};

} // namespace

WaveDeviceArgument::WaveDeviceArgument(
    memory::MemoryPool* pool,
    TypePtr type,
    vector_size_t size,
    std::shared_ptr<const Parts> parts)
    : LazyVector(
          pool,
          type,
          size,
          std::make_unique<WaveDeviceArgumentLoader>(pool, type, parts)),
      parts_(std::move(parts)) {}

const WaveDeviceArgument* FOLLY_NULLABLE
WaveDeviceArgument::from(const BaseVector& vector) {
  auto* argument = dynamic_cast<const WaveDeviceArgument*>(&vector);
  return argument != nullptr && !argument->isLoaded() ? argument : nullptr;
}

int64_t WaveDeviceArgument::numLoads() {
  return deviceArgumentLoads;
}

int64_t WaveCarryBridge::push(std::vector<WaveStream::TakenOutput> columns) {
  VELOX_CHECK_EQ(columns.size(), channels_.size());
  const auto sequence = nextSequence_++;
  batches_.push_back({sequence, std::move(columns)});
  maxHeld = std::max<int64_t>(maxHeld, numHeld());
  return sequence;
}

const WaveCarryBridge::Batch& WaveCarryBridge::batch(int64_t sequence) const {
  VELOX_CHECK_LE(sequence, lastSequence());
  VELOX_CHECK_GE(
      sequence,
      batches_.front().sequence,
      "Carried Wave batch is no longer held: the Velox operators between the "
      "Wave segments emitted rows of a batch after they asked for the next");
  return batches_[sequence - batches_.front().sequence];
}

int64_t WaveCarryBridge::lastSequence() const {
  VELOX_CHECK(!batches_.empty(), "No carried Wave batch is held");
  return batches_.back().sequence;
}

namespace {

using NodeChain = std::vector<core::PlanNodePtr>;

// The nodes of 'plan' from its leaf to its root, or empty if 'plan' is not a
// chain of TableScan, Values, Filter and Project nodes.
NodeChain planChain(const core::PlanNodePtr& plan) {
  NodeChain chain;
  for (auto node = plan; node != nullptr;) {
    const bool isLeaf = dynamic_cast<const core::TableScanNode*>(node.get()) ||
        dynamic_cast<const core::ValuesNode*>(node.get());
    const bool isChainNode =
        dynamic_cast<const core::FilterNode*>(node.get()) ||
        dynamic_cast<const core::ProjectNode*>(node.get());
    if (!isLeaf && !isChainNode) {
      return {};
    }
    chain.push_back(node);
    node = isLeaf ? nullptr : node->sources()[0];
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
}

// The input column 'expr' passes through, if it is one.
const core::FieldAccessTypedExpr* inputColumn(const core::TypedExprPtr& expr) {
  auto* field = dynamic_cast<const core::FieldAccessTypedExpr*>(expr.get());
  return field != nullptr && field->isInputColumn() ? field : nullptr;
}

// True if input 'index' of 'expr' is a device argument of a
// WaveDeviceFunction.
bool isDeviceArgument(const core::ITypedExpr& expr, int32_t index) {
  auto* call = dynamic_cast<const core::CallTypedExpr*>(&expr);
  if (call == nullptr) {
    return false;
  }
  const auto function = waveDeviceFunction(call->name());
  return function.has_value() &&
      std::find(
          function->deviceArguments.begin(),
          function->deviceArguments.end(),
          index) != function->deviceArguments.end();
}

// True if 'expr' makes a ROW of its inputs. A device argument that does has
// its fields as device arguments.
bool isRowConstructor(const core::ITypedExpr& expr) {
  auto* call = dynamic_cast<const core::CallTypedExpr*>(&expr);
  return call != nullptr && call->name() == expression::kRowConstructor;
}

// Adds to 'names' the columns that 'expr' reads and to 'deviceUses' the
// columns that are device arguments of WaveDeviceFunctions in 'expr'.
void addFieldNames(
    const core::TypedExprPtr& expr,
    folly::F14FastSet<std::string>& names,
    folly::F14FastSet<std::string>& deviceUses) {
  if (auto* field = inputColumn(expr)) {
    names.insert(field->name());
    return;
  }
  auto addDeviceUse = [&](const core::TypedExprPtr& input) {
    if (auto* field = inputColumn(input)) {
      deviceUses.insert(field->name());
    } else {
      addFieldNames(input, names, deviceUses);
    }
  };
  for (auto i = 0; i < expr->inputs().size(); ++i) {
    const auto& input = expr->inputs()[i];
    if (!isDeviceArgument(*expr, i)) {
      addFieldNames(input, names, deviceUses);
    } else if (isRowConstructor(*input)) {
      for (const auto& rowField : input->inputs()) {
        addDeviceUse(rowField);
      }
    } else {
      addDeviceUse(input);
    }
  }
}

// The columns of the output of a Wave node that skip a run of host nodes.
struct CarriedColumns {
  // Columns that the run only passes through, unchanged and under their own
  // names, to its end.
  std::vector<std::string> carried;

  // Columns that the run only reads as device arguments.
  std::vector<std::string> deviceOnly;

  // True if a column in 'carried' or 'deviceOnly' is a device argument.
  bool hasDeviceArguments{false};
};

CarriedColumns carriedColumns(
    const core::PlanNode& lastWave,
    folly::Range<const core::PlanNodePtr*> run) {
  folly::F14FastSet<std::string> notCarried;
  folly::F14FastSet<std::string> deviceUses;
  for (const auto& node : run) {
    if (auto* filter = dynamic_cast<const core::FilterNode*>(node.get())) {
      addFieldNames(filter->filter(), notCarried, deviceUses);
      continue;
    }
    auto* project = dynamic_cast<const core::ProjectNode*>(node.get());
    for (auto i = 0; i < project->projections().size(); ++i) {
      const auto& expr = project->projections()[i];
      const auto& name = project->names()[i];
      auto* field = inputColumn(expr);
      if (field == nullptr || field->name() != name) {
        addFieldNames(expr, notCarried, deviceUses);
        notCarried.insert(name);
      }
    }
  }
  const auto& outputType = run.back()->outputType();
  CarriedColumns result;
  for (const auto& name : lastWave.outputType()->names()) {
    // A struct passed through a Wave project has its fields in the vectors
    // of other operands, so it is not carried.
    if (notCarried.contains(name) || name == kWaveRowNumber ||
        lastWave.outputType()->findChild(name)->isRow()) {
      continue;
    }
    if (outputType->containsChild(name)) {
      result.carried.push_back(name);
    } else if (deviceUses.contains(name)) {
      result.deviceOnly.push_back(name);
    } else {
      continue;
    }
    result.hasDeviceArguments =
        result.hasDeviceArguments || deviceUses.contains(name);
  }
  return result;
}

core::PlanNodeId newNodeId() {
  static std::atomic<int64_t> counter{0};
  return fmt::format("wave_carry_{}", counter++);
}

core::TypedExprPtr field(const TypePtr& type, const std::string& name) {
  return std::make_shared<core::FieldAccessTypedExpr>(type, name);
}

// A Project over 'source' of the columns of 'source' that are not in
// 'carried', followed by kWaveRowNumber = wave_batch_row() and, if
// 'withHandle', kWaveCarryHandle = wave_carry_handle().
core::PlanNodePtr rowNumberProject(
    const core::PlanNodePtr& source,
    const folly::F14FastSet<std::string>& carried,
    bool withHandle) {
  std::vector<std::string> names;
  std::vector<core::TypedExprPtr> projections;
  const auto& type = source->outputType();
  for (auto i = 0; i < type->size(); ++i) {
    if (!carried.contains(type->nameOf(i))) {
      names.push_back(type->nameOf(i));
      projections.push_back(field(type->childAt(i), type->nameOf(i)));
    }
  }
  names.emplace_back(kWaveRowNumber);
  projections.push_back(
      std::make_shared<core::CallTypedExpr>(
          BIGINT(), std::vector<core::TypedExprPtr>{}, "wave_batch_row"));
  if (withHandle) {
    names.emplace_back(kWaveCarryHandle);
    projections.push_back(
        std::make_shared<core::CallTypedExpr>(
            BIGINT(), std::vector<core::TypedExprPtr>{}, "wave_carry_handle"));
  }
  return std::make_shared<core::ProjectNode>(
      newNodeId(), std::move(names), std::move(projections), source);
}

std::string carryColumnName(const TypePtr& type);

// 'expr' with each device argument of a WaveDeviceFunction that is a column
// in 'slots', or each such field if the argument is a row constructor,
// replaced by wave_carry_column(kWaveCarryHandle, kWaveRowNumber, slot).
core::TypedExprPtr withDeviceArguments(
    const core::TypedExprPtr& expr,
    const folly::F14FastMap<std::string, int32_t>& slots) {
  if (slots.empty() || expr->inputs().empty()) {
    return expr;
  }
  auto deviceArgument =
      [&](const core::TypedExprPtr& input) -> core::TypedExprPtr {
    auto* column = inputColumn(input);
    auto it = column != nullptr ? slots.find(column->name()) : slots.end();
    if (it == slots.end()) {
      return withDeviceArguments(input, slots);
    }
    return std::make_shared<core::CallTypedExpr>(
        input->type(),
        std::vector<core::TypedExprPtr>{
            field(BIGINT(), kWaveCarryHandle),
            field(BIGINT(), kWaveRowNumber),
            std::make_shared<core::ConstantTypedExpr>(
                INTEGER(), Variant(it->second))},
        carryColumnName(input->type()));
  };
  // 'parent' with 'func' applied to its inputs, 'parent' if none changes.
  auto withMappedInputs = [](const core::TypedExprPtr& parent,
                             const auto& func) -> core::TypedExprPtr {
    std::vector<core::TypedExprPtr> inputs;
    bool changed = false;
    for (auto i = 0; i < parent->inputs().size(); ++i) {
      inputs.push_back(func(parent->inputs()[i], i));
      changed = changed || inputs.back() != parent->inputs()[i];
    }
    return changed ? parent->withInputs(std::move(inputs)) : parent;
  };
  return withMappedInputs(
      expr,
      [&](const core::TypedExprPtr& input,
          int32_t index) -> core::TypedExprPtr {
        if (!isDeviceArgument(*expr, index)) {
          return withDeviceArguments(input, slots);
        }
        if (!isRowConstructor(*input)) {
          return deviceArgument(input);
        }
        return withMappedInputs(
            input, [&](const core::TypedExprPtr& rowField, int32_t /*index*/) {
              return deviceArgument(rowField);
            });
      });
}

// 'node' of the run over 'source', without the carried columns and passing
// kWaveRowNumber, and kWaveCarryHandle if 'slots' is not empty. The device
// arguments of the columns in 'slots' are taken from the carry.
core::PlanNodePtr withoutCarried(
    const core::PlanNode& node,
    const core::PlanNodePtr& source,
    const folly::F14FastSet<std::string>& carried,
    const folly::F14FastMap<std::string, int32_t>& slots) {
  if (auto* filter = dynamic_cast<const core::FilterNode*>(&node)) {
    return std::make_shared<core::FilterNode>(
        filter->id(), withDeviceArguments(filter->filter(), slots), source);
  }
  auto* project = dynamic_cast<const core::ProjectNode*>(&node);
  std::vector<std::string> names;
  std::vector<core::TypedExprPtr> projections;
  for (auto i = 0; i < project->names().size(); ++i) {
    if (!carried.contains(project->names()[i])) {
      names.push_back(project->names()[i]);
      projections.push_back(
          withDeviceArguments(project->projections()[i], slots));
    }
  }
  names.emplace_back(kWaveRowNumber);
  projections.push_back(field(BIGINT(), kWaveRowNumber));
  if (!slots.empty()) {
    names.emplace_back(kWaveCarryHandle);
    projections.push_back(field(BIGINT(), kWaveCarryHandle));
  }
  return std::make_shared<core::ProjectNode>(
      project->id(), std::move(names), std::move(projections), source);
}

// Returns null of its result type for every row. A constant of a complex type
// would be allocated when the Wave driver adapter initializes the operators,
// which the Task does not allow before the drivers run.
class CarryPlaceholderFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    result =
        BaseVector::createNullConstant(outputType, rows.end(), context.pool());
  }
};

// 'type' in the syntax of function signatures, e.g. array(bigint).
std::string signatureType(const Type& type) {
  std::vector<std::string> children;
  children.reserve(type.size());
  for (auto i = 0; i < type.size(); ++i) {
    children.push_back(signatureType(*type.childAt(i)));
  }
  switch (type.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case TypeKind::ARRAY:
      return fmt::format("array({})", fmt::join(children, ","));
    case TypeKind::MAP:
      return fmt::format("map({})", fmt::join(children, ","));
    case TypeKind::ROW:
      return fmt::format("row({})", fmt::join(children, ","));
    default: {
      auto name = type.toString();
      std::erase(name, ' ');
      std::transform(name.begin(), name.end(), name.begin(), ::tolower);
      return name;
    }
  }
}

// The name of a function of the row numbers that returns null of 'type'.
// Registers the function on first use.
std::string carryPlaceholderName(const TypePtr& type) {
  static folly::Synchronized<folly::F14FastSet<std::string>> registered;
  const auto signature = signatureType(*type);
  auto name = fmt::format(
      "wave_carry_placeholder_{:x}", std::hash<std::string>{}(signature));
  // Held while registering, so that no caller gets a name before its function
  // is registered.
  auto locked = registered.wlock();
  if (locked->insert(name).second) {
    exec::registerVectorFunction(
        name,
        {exec::FunctionSignatureBuilder()
             .returnType(signature)
             .argumentType("bigint")
             .build()},
        std::make_unique<CarryPlaceholderFunction>(),
        exec::VectorFunctionMetadataBuilder()
            .deterministic(false)
            .defaultNullBehavior(false)
            .build());
  }
  return name;
}

std::shared_ptr<WaveCarryBridge> findBridge(int64_t id) {
  auto bridge = WaveCarryBridge::find(id);
  VELOX_CHECK_NOT_NULL(bridge, "The Wave carry bridge {} is gone", id);
  return bridge;
}

// wave_carry_column(handle, row_numbers, slot): the column 'slot' of the
// bridge 'handle' for the rows in 'row_numbers', as a WaveDeviceArgument.
// Deterministic, so that a call with it as an argument stays a common
// subexpression if it was one.
class CarryColumnFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    VELOX_CHECK_EQ(args.size(), 3);
    DecodedVector handle(*args[0], rows);
    DecodedVector rowNumbers(*args[1], rows);
    DecodedVector slotVector(*args[2], rows);
    const auto bridge = findBridge(handle.valueAt<int64_t>(rows.begin()));
    const auto slot = slotVector.valueAt<int32_t>(rows.begin());
    VELOX_CHECK_LT(slot, bridge->numCarried());
    const auto size = rows.end();
    auto parts = std::make_shared<WaveDeviceArgument::Parts>();
    folly::F14FastMap<int64_t, int32_t> partOfBatch;
    std::vector<vector_size_t> nullRows;
    rows.applyToSelected([&](vector_size_t row) {
      if (rowNumbers.isNullAt(row)) {
        nullRows.push_back(row);
        return;
      }
      const auto rowNumber = rowNumbers.valueAt<int64_t>(row);
      const auto sequence = rowNumber >> 32;
      const auto sourceRow = static_cast<int32_t>(rowNumber & 0xffffffff);
      const auto& taken = bridge->batch(sequence).columns[slot];
      VELOX_CHECK_LT(sourceRow, taken.numRows);
      auto [it, inserted] = partOfBatch.emplace(sequence, parts->size());
      if (inserted) {
        parts->push_back(
            {taken.vector, std::vector<int32_t>(size, kGatherSkip)});
      }
      (*parts)[it->second].indices[row] =
          taken.rows.empty() ? sourceRow : taken.rows[sourceRow];
    });
    if (parts->empty()) {
      result = BaseVector::createNullConstant(outputType, size, context.pool());
      return;
    }
    for (auto row : nullRows) {
      (*parts)[0].indices[row] = kGatherZero;
    }
    result = std::make_shared<WaveDeviceArgument>(
        context.pool(), outputType, size, std::move(parts));
  }
};

std::string carryColumnName(const TypePtr& type) {
  static folly::Synchronized<folly::F14FastSet<std::string>> registered;
  const auto signature = signatureType(*type);
  auto name = fmt::format(
      "wave_carry_column_{:x}", std::hash<std::string>{}(signature));
  // Held while registering, so that no caller gets a name before its function
  // is registered.
  auto locked = registered.wlock();
  if (locked->insert(name).second) {
    exec::registerVectorFunction(
        name,
        {exec::FunctionSignatureBuilder()
             .returnType(signature)
             .argumentType("bigint")
             .argumentType("bigint")
             .constantArgumentType("integer")
             .build()},
        std::make_unique<CarryColumnFunction>(),
        exec::VectorFunctionMetadataBuilder()
            .defaultNullBehavior(false)
            .build());
  }
  return name;
}

// A Project over 'source' that makes 'outputType', with null placeholders of
// the carried columns, followed by kWaveRowNumber.
core::PlanNodePtr placeholderProject(
    const core::PlanNodePtr& source,
    const RowTypePtr& outputType,
    const folly::F14FastSet<std::string>& carried) {
  std::vector<std::string> names;
  std::vector<core::TypedExprPtr> projections;
  for (auto i = 0; i < outputType->size(); ++i) {
    const auto& name = outputType->nameOf(i);
    const auto& type = outputType->childAt(i);
    names.push_back(name);
    if (carried.contains(name)) {
      projections.push_back(
          std::make_shared<core::CallTypedExpr>(
              type,
              std::vector<core::TypedExprPtr>{field(BIGINT(), kWaveRowNumber)},
              carryPlaceholderName(type)));
    } else {
      projections.push_back(field(type, name));
    }
  }
  names.emplace_back(kWaveRowNumber);
  projections.push_back(field(BIGINT(), kWaveRowNumber));
  return std::make_shared<core::ProjectNode>(
      newNodeId(), std::move(names), std::move(projections), source);
}

// 'node', a Filter or Project, over 'source'.
core::PlanNodePtr withSource(
    const core::PlanNode& node,
    const core::PlanNodePtr& source) {
  if (auto* filter = dynamic_cast<const core::FilterNode*>(&node)) {
    return std::make_shared<core::FilterNode>(
        filter->id(), filter->filter(), source);
  }
  auto* project = dynamic_cast<const core::ProjectNode*>(&node);
  return std::make_shared<core::ProjectNode>(
      project->id(), project->names(), project->projections(), source);
}

// Inserts the carry of the first host run of 'plan' at or after the node with
// id 'resumeNodeId', or from the leaf if it is not set. Sets 'resumeNodeId' to
// the node where Wave resumes after the run. Returns nullptr if there is no
// such run or nothing to carry.
core::PlanNodePtr insertNextCarry(
    const core::PlanNodePtr& plan,
    const std::function<bool(const core::PlanNode&)>& onWave,
    std::optional<core::PlanNodeId>& resumeNodeId) {
  const auto chain = planChain(plan);
  // The Wave nodes before the host run end at 'runStart', the run is
  // [runStart, runEnd).
  int32_t runStart = 0;
  if (resumeNodeId.has_value()) {
    while (runStart < chain.size() && chain[runStart]->id() != *resumeNodeId) {
      ++runStart;
    }
  }
  while (runStart < chain.size() && onWave(*chain[runStart])) {
    ++runStart;
  }
  int32_t runEnd = runStart;
  while (runEnd < chain.size() && !onWave(*chain[runEnd])) {
    ++runEnd;
  }
  if (runStart == 0 || runStart == chain.size() || runEnd == chain.size() ||
      !dynamic_cast<const core::ProjectNode*>(chain[runEnd].get())) {
    return nullptr;
  }
  folly::Range<const core::PlanNodePtr*> run(
      chain.data() + runStart, chain.data() + runEnd);
  auto columns = carriedColumns(*chain[runStart - 1], run);
  if (columns.carried.empty() && columns.deviceOnly.empty()) {
    return nullptr;
  }
  // The slot of a column is its index in the bridge: the carried columns,
  // then the device-only ones.
  folly::F14FastMap<std::string, int32_t> slots;
  if (columns.hasDeviceArguments) {
    for (const auto& name : columns.carried) {
      slots.emplace(name, slots.size());
    }
    for (const auto& name : columns.deviceOnly) {
      slots.emplace(name, slots.size());
    }
  }
  folly::F14FastSet<std::string> dropped(
      columns.carried.begin(), columns.carried.end());
  dropped.insert(columns.deviceOnly.begin(), columns.deviceOnly.end());
  auto node = rowNumberProject(chain[runStart - 1], dropped, !slots.empty());
  const auto hostStart = node;
  for (const auto& runNode : run) {
    node = withoutCarried(*runNode, node, dropped, slots);
  }
  const folly::F14FastSet<std::string> carried(
      columns.carried.begin(), columns.carried.end());
  node = placeholderProject(node, run.back()->outputType(), carried);
  for (auto i = runEnd; i < chain.size(); ++i) {
    node = withSource(*chain[i], node);
  }
  resumeNodeId = chain[runEnd]->id();
  registerWaveCarry(
      hostStart,
      {.resumeNodeId = *resumeNodeId,
       .carried = std::move(columns.carried),
       .deviceOnly = std::move(columns.deviceOnly)});
  return node;
}

} // namespace

core::PlanNodePtr insertWaveCarry(
    const core::PlanNodePtr& plan,
    const std::function<bool(const core::PlanNode&)>& onWave) {
  auto result = plan;
  std::optional<core::PlanNodeId> resumeNodeId;
  while (auto next = insertNextCarry(result, onWave, resumeNodeId)) {
    result = std::move(next);
  }
  return result;
}

bool isWaveRunnable(const core::PlanNode& node, memory::MemoryPool& pool) {
  if (dynamic_cast<const core::TableScanNode*>(&node) ||
      dynamic_cast<const core::ValuesNode*>(&node)) {
    return true;
  }
  std::vector<core::TypedExprPtr> exprs;
  if (auto* project = dynamic_cast<const core::ProjectNode*>(&node)) {
    exprs = project->projections();
  } else if (auto* filter = dynamic_cast<const core::FilterNode*>(&node)) {
    exprs = {filter->filter()};
  } else {
    return false;
  }
  auto queryCtx = core::QueryCtx::create();
  core::ExecCtx execCtx(&pool, queryCtx.get());
  exec::ExprSet exprSet(exprs, &execCtx);
  for (const auto& expr : exprSet.exprs()) {
    if (!isWaveSupported(*expr)) {
      return false;
    }
  }
  return true;
}

namespace {

class WaveBatchRowFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto* inputBatch = dynamic_cast<const WaveCarryBatch*>(context.row());
    VELOX_CHECK_NOT_NULL(inputBatch, "Wave carry requires a Wave input batch");
    const auto batch = inputBatch->sequence << 32;
    context.ensureWritable(rows, outputType, result);
    auto* flat = result->asUnchecked<FlatVector<int64_t>>();
    rows.applyToSelected(
        [&](vector_size_t row) { flat->set(row, batch | row); });
  }
};

class WaveCarryHandleFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto* inputBatch = dynamic_cast<const WaveCarryBatch*>(context.row());
    VELOX_CHECK_NOT_NULL(inputBatch, "Wave carry requires a Wave input batch");
    result = BaseVector::createConstant(
        BIGINT(), Variant(inputBatch->bridgeId), rows.end(), context.pool());
  }
};

} // namespace

void registerWaveBatchRow() {
  exec::registerVectorFunction(
      "wave_batch_row",
      {exec::FunctionSignatureBuilder().returnType("bigint").build()},
      std::make_unique<WaveBatchRowFunction>(),
      exec::VectorFunctionMetadataBuilder().deterministic(false).build());
  exec::registerVectorFunction(
      "wave_carry_handle",
      {exec::FunctionSignatureBuilder().returnType("bigint").build()},
      std::make_unique<WaveCarryHandleFunction>(),
      exec::VectorFunctionMetadataBuilder().deterministic(false).build());
}

} // namespace facebook::velox::wave
