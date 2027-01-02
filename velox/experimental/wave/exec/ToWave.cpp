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

#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/exec/FilterProject.h"
#include "velox/experimental/wave/exec/Project.h"
#include "velox/experimental/wave/exec/TableScan.h"
#include "velox/experimental/wave/exec/Values.h"
#include "velox/experimental/wave/exec/WaveCarry.h"
#include "velox/experimental/wave/exec/WaveDriver.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/FieldReference.h"

DEFINE_int64(velox_wave_arena_unit_size, 1 << 30, "Per Driver GPU memory size");

namespace facebook::velox::wave {

using exec::Expr;

WaveRegistry& waveRegistry() {
  static auto registry = std::make_unique<WaveRegistry>();
  return *registry;
}
AggregateRegistry& aggregateRegistry() {
  static auto registry = std::make_unique<AggregateRegistry>();
  return *registry;
}

CompileState::CompileState(
    const exec::DriverFactory& driverFactory,
    exec::Driver& driver)
    : driverFactory_(driverFactory),
      driver_(driver),
      runtime_(std::make_shared<WaveRuntimeObjects>()),
      subfields_(runtime_->subfields),
      operands_(runtime_->operands),
      operatorStates_(runtime_->states) {
  setDevice(getDevice());
  pool_ = driver_.driverCtx()->task->pool();
}

void CompileState::setHostInput(int32_t firstOperator, RowTypePtr inputType) {
  firstOperator_ = firstOperator;
  hostInputType_ = std::move(inputType);
}

common::Subfield* CompileState::toSubfield(const Expr& expr) {
  std::string name = expr.toString();
  return toSubfield(name);
}

common::Subfield* CompileState::toSubfield(const std::string& name) {
  VELOX_CHECK(!namesResolved_);
  auto it = subfields_.find(name);
  if (it == subfields_.end()) {
    auto field = std::make_unique<common::Subfield>(name);
    auto result = field.get();
    subfields_[name] = std::move(field);
    return result;
  }
  return it->second.get();
}

// true if expr translates to Subfield path.
bool isField(const Expr& expr) {
  if (dynamic_cast<const exec::FieldReference*>(&expr)) {
    return (expr.inputs().empty());
  }
  return false;
}

Value CompileState::toValue(const Expr& expr) {
  if (isField(expr)) {
    auto* subfield = toSubfield(expr);
    return Value(subfield);
  }
  return Value(&expr);
}

Value CompileState::toValue(const core::FieldAccessTypedExpr& field) {
  auto it = fieldToExpr_.find(field.name());
  exec::Expr* expr;
  if (it != fieldToExpr_.end()) {
    expr = it->second.get();
  } else {
    auto name = field.name();
    static std::vector<exec::ExprPtr> empty;
    exec::ExprPtr newExpr = std::make_shared<exec::FieldReference>(
        field.type(), empty, name, field.tag());
    expr = newExpr.get();
    fieldToExpr_[name] = std::move(newExpr);
  }
  return toValue(*expr);
}

AbstractOperand* CompileState::newOperand(AbstractOperand& other) {
  auto newOp = std::make_unique<AbstractOperand>(other, operandCounter_++);
  newOp->definingSegment = segments_.size() - 1;
  operands_.push_back(std::move(newOp));
  return operands_.back().get();
}

AbstractOperand* CompileState::newOperand(
    const TypePtr& type,
    const std::string& label) {
  operands_.push_back(
      std::make_unique<AbstractOperand>(operandCounter_++, type, label));
  auto op = operands_.back().get();
  op->definingSegment = segments_.size() - 1;
  return op;
}

AbstractState* CompileState::newState(
    StateKind kind,
    const std::string& idString,
    const std::string& label) {
  operatorStates_.push_back(
      std::make_unique<AbstractState>(stateCounter_++, kind, idString, label));
  auto state = operatorStates_.back().get();
  return state;
}

bool maybeNotNull(const AbstractOperand* op) {
  if (!op) {
    return true;
  }
  if (op->constant) {
    return !op->constant->isNullAt(0);
  }
  return op->conditionalNonNull || op->notNull || op->sourceNullable;
}

void CompileState::addNullableIf(
    const AbstractOperand* op,
    std::vector<OperandId>& nullableIf) {
  if (op->constant || op->notNull) {
    return;
  }
  if (std::find(nullableIf.begin(), nullableIf.end(), op->id) ==
      nullableIf.end()) {
    if (op->sourceNullable) {
      nullableIf.push_back(op->id);
    } else if (op->conditionalNonNull) {
      for (auto& i : op->nullableIf) {
        if (std::find(nullableIf.begin(), nullableIf.end(), i) ==
            nullableIf.end()) {
          nullableIf.push_back(i);
        }
      }
    }
  }
}

void CompileState::setConditionalNullable(AbstractOperand* op) {
  if (op->inputs.empty()) {
    return;
  }
  for (auto* input : op->inputs) {
    if (!maybeNotNull(input)) {
      return;
    }
  }
  op->conditionalNonNull = true;
  for (auto* input : op->inputs) {
    addNullableIf(input, op->nullableIf);
  }
}

bool CompileState::reserveMemory() {
  if (arena_) {
    return true;
  }
  auto* allocator = getAllocator(getDevice());
  arena_ =
      std::make_shared<GpuArena>(FLAGS_velox_wave_arena_unit_size, allocator);
  return true;
}

bool CompileState::compile() {
  auto operators = driver_.operators();

  const int32_t first = firstOperator_;
  int32_t operatorIndex = firstOperator_;
  RowTypePtr outputType;
  // makeSegments() initializes the operators it inspects. The others are
  // initialized when the driver runs: initializing them here would allocate
  // from the Task's pools before the drivers run, which the Task rejects.
  RowTypePtr inputType;
  std::vector<OperandId> resultOrder;
  outputType = makeOperators(operatorIndex, resultOrder);
  if (operators_.empty()) {
    return false;
  }

  for (auto& op : operators_) {
    op->finalize(*this);
  }
  if (!reserveMemory()) {
    VELOX_FAIL("Failed to reserve unified memory for Wave");
  }
  // Values of the result columns that are constants. Kept as Variants, which
  // do not hold memory from the Task's pools.
  std::vector<std::pair<int32_t, Variant>> constantResults;
  for (auto i = 0; i < resultOrder.size(); ++i) {
    auto* op = operandById(resultOrder[i]);
    if (op->constant) {
      constantResults.emplace_back(i, op->constant->variantAt(0));
    }
  }
  // A last operator that takes device batches, e.g. the PartitionedOutput of
  // a Wave shuffle, is replaced by a sink of the WaveDriver.
  std::unique_ptr<WaveOutputSink> outputSink;
  if (operatorIndex + 1 == operators.size()) {
    if (auto* provider =
            dynamic_cast<WaveSinkProvider*>(operators[operatorIndex])) {
      outputSink = provider->makeWaveSink();
      if (outputSink != nullptr) {
        ++operatorIndex;
      }
    }
  }
  auto waveOpUnique = std::make_unique<WaveDriver>(
      driver_.driverCtx(),
      outputType,
      operators[first]->planNodeId(),
      operators[first]->operatorId(),
      std::move(arena_),
      std::move(operators_),
      std::move(resultOrder),
      std::move(constantResults),
      runtime_);
  auto waveOp = waveOpUnique.get();
  waveDriver_ = waveOp;
  waveOp->setOutputSink(std::move(outputSink));
  waveOp->initialize();
  std::vector<std::unique_ptr<exec::Operator>> added;
  added.push_back(std::move(waveOpUnique));
  auto replaced = driverFactory_.replaceOperators(
      driver_, first, operatorIndex, std::move(added));
  // The expressions of a replaced FilterProject hold memory from the Task's
  // pools, e.g. string constants. Generated code and operands no longer
  // reference them.
  // Literals are inlined in the generated code.
  for (auto& operand : operands_) {
    operand->constant = nullptr;
  }
  for (auto& op : replaced) {
    if (op->operatorType() == "FilterProject") {
      op->close();
      op.reset();
    }
  }
  std::erase(replaced, nullptr);
  waveOp->setReplaced(std::move(replaced));
  return true;
}

namespace {

column_index_t channelOf(const RowType& type, const std::string& name) {
  auto index = type.getChildIdxIfExists(name);
  VELOX_CHECK(index.has_value(), "Carried column must be in {}", name);
  return *index;
}

// The output type of the node 'id' of the pipeline of 'factory', nullptr if it
// has no such node.
RowTypePtr planNodeType(
    const exec::DriverFactory& factory,
    const core::PlanNodeId& id) {
  for (const auto& node : factory.planNodes) {
    if (node->id() == id) {
      return node->outputType();
    }
  }
  return nullptr;
}

// Converts the operators after the Velox operators that follow 'first' to a
// WaveDriver whose source takes their output, if they are a host run with a
// carry from insertWaveCarry(). Returns the WaveDriver, nullptr if none.
WaveDriver* resumeAfterHostRun(
    const exec::DriverFactory& factory,
    exec::Driver& driver,
    WaveDriver& first) {
  auto operators = driver.operators();
  const auto it = std::find(operators.begin(), operators.end(), &first);
  const auto hostStart = (it - operators.begin()) + 1;
  if (hostStart >= operators.size()) {
    return nullptr;
  }
  const auto& hostStartId = operators[hostStart]->planNodeId();
  auto info = waveCarryInfo(hostStartId);
  if (!info.has_value()) {
    // Without its carry, the plan would return nulls for the carried columns.
    const auto type = planNodeType(factory, hostStartId);
    VELOX_CHECK(
        type == nullptr || !type->containsChild(kWaveRowNumber),
        "The Wave carry of the plan node is not registered: {}",
        hostStartId);
    return nullptr;
  }
  for (auto i = hostStart + 1; i < operators.size(); ++i) {
    if (operators[i]->planNodeId() != info->resumeNodeId) {
      continue;
    }
    // The input is the output of the Project that makes the placeholders.
    const auto inputType =
        planNodeType(factory, operators[i - 1]->planNodeId());
    VELOX_CHECK_NOT_NULL(inputType);
    CompileState resumed(factory, driver);
    resumed.setHostInput(i, inputType);
    VELOX_CHECK(
        resumed.compile(),
        "Cannot resume Wave after the host run: unsupported operator {}",
        info->resumeNodeId);
    std::vector<column_index_t> outputChannels;
    std::vector<column_index_t> inputChannels;
    for (const auto& name : info->carried) {
      outputChannels.push_back(channelOf(*first.outputType(), name));
      inputChannels.push_back(channelOf(*inputType, name));
    }
    for (const auto& name : info->deviceOnly) {
      outputChannels.push_back(channelOf(*first.outputType(), name));
    }
    auto bridge = std::make_shared<WaveCarryBridge>(std::move(outputChannels));
    first.setCarryOut(bridge);
    resumed.waveDriver()->keepAlive(bridge);
    resumed.waveDriver()->hostInput()->setCarry(
        std::move(bridge),
        std::move(inputChannels),
        channelOf(*inputType, kWaveRowNumber));
    return resumed.waveDriver();
  }
  VELOX_FAIL(
      "Cannot resume Wave after the host run: missing operator {}",
      info->resumeNodeId);
}

} // namespace

bool waveDriverAdapter(
    const exec::DriverFactory& factory,
    exec::Driver& driver) {
  auto state = std::make_shared<CompileState>(factory, driver);
  if (!state->compile()) {
    return false;
  }
  // Each WaveDriver can be followed by another host run.
  auto* waveDriver = state->waveDriver();
  while (waveDriver != nullptr) {
    waveDriver = resumeAfterHostRun(factory, driver, *waveDriver);
  }
  return true;
}

bool AggregateRegistry::registerGenerator(
    std::string aggregateName,
    std::unique_ptr<AggregateGenerator> generator) {
  generators_[aggregateName] = std::move(generator);
  return true;
}

const AggregateGenerator* AggregateRegistry::getGenerator(
    const AggregateUpdate& update) {
  const auto* generator = findGenerator(update.name);
  if (generator == nullptr) {
    VELOX_USER_FAIL("No aggregate {}", update.name);
  }
  return generator;
}

const AggregateGenerator* AggregateRegistry::findGenerator(
    std::string_view name) const {
  auto it = generators_.find(std::string(name));
  return it == generators_.end() ? nullptr : it->second.get();
}

void registerWave() {
  exec::DriverAdapter waveAdapter{"Wave", {}, waveDriverAdapter};
  exec::DriverFactory::registerAdapter(waveAdapter);
  registerWaveFunctions();
  registerWaveBatchRow();
}

std::string planToString(const core::PlanNode* plan) {
  return plan->toString(true, true);
}

} // namespace facebook::velox::wave
