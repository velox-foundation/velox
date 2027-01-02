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

#include <gflags/gflags.h>

#include "velox/connectors/common/FileTableHandle.h"
#include "velox/exec/Operator.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveSplitReader.h"
#include "velox/expression/ExprToSubfieldFilter.h"
#include "velox/expression/FieldReference.h"

DEFINE_bool(
    wave_delayed_load,
    true,
    "Read scan columns whose first use is after a filter after the filter, for "
    "the rows that pass");
DEFINE_int32(
    wave_min_load_cost,
    8,
    "Minimum cost per row of the columns of a delayed load. Columns that cost "
    "less in total are read with the load before or with the scan. A fixed "
    "width scalar costs 1");

namespace facebook::velox::wave {

namespace {

LoadObserver& loadObserver() {
  static LoadObserver observer;
  return observer;
}

// Returns the cost of reading a value of 'type' relative to a fixed width
// scalar.
int64_t loadCost(const Type& type) {
  if (type.isVarchar() || type.isVarbinary()) {
    return FLAGS_wave_assumed_string_bytes;
  }
  int64_t cost = 0;
  for (auto i = 0; i < type.size(); ++i) {
    cost += loadCost(*type.childAt(i));
  }
  if (type.isArray() || type.isMap()) {
    cost *= FLAGS_wave_assumed_array_size;
  }
  return cost + 1;
}

// A place in the segments of a pipeline where columns can be loaded.
struct LoadPlace {
  int32_t segmentIdx{0};
  bool afterFilter{false};
};

// Columns whose first use is on the rows left by the same filters.
struct LoadGroup {
  std::vector<AbstractOperand*> columns;
  // Place of the first use of a column of the group.
  LoadPlace place;
  // Output of the last filter before 'place'.
  AbstractOperand* filterIndices{nullptr};
  int64_t cost{0};
};

// Collects the first uses of the columns of a scan in plan order.
class FirstUses {
 public:
  explicit FirstUses(const std::vector<AbstractOperand*>& columns)
      : unused_(columns.begin(), columns.end()) {
    groups_.emplace_back();
  }

  // Sets the place of the uses that follow.
  void setPlace(int32_t segmentIdx, bool afterFilter) {
    place_ = {segmentIdx, afterFilter};
  }

  // Starts a new group. The uses that follow see the rows that pass a filter
  // with output 'indices'.
  void addFilter(AbstractOperand* indices) {
    if (!isFixed_) {
      groups_.emplace_back();
      groups_.back().filterIndices = indices;
    }
  }

  // Makes the place and rows of the later uses those of now. Called before a
  // step that can repeat rows.
  void fixPlace() {
    if (!isFixed_) {
      fixedPlace_ = place_;
      isFixed_ = true;
    }
  }

  void addUse(AbstractOperand* op) {
    if (op == nullptr || op->constant || !visited_.insert(op).second) {
      return;
    }
    if (unused_.erase(op) > 0) {
      VELOX_CHECK(!groups_.empty());
      auto& group = groups_.back();
      if (group.columns.empty()) {
        group.place = isFixed_ ? fixedPlace_ : place_;
      }
      group.columns.push_back(op);
      group.cost += loadCost(*op->type);
      return;
    }
    for (auto* input : op->inputs) {
      addUse(input);
    }
  }

  // True if 'op' is a column with no use so far.
  bool isUnused(AbstractOperand* op) const {
    return unused_.contains(op);
  }

  std::vector<LoadGroup>& groups() {
    return groups_;
  }

 private:
  folly::F14FastSet<AbstractOperand*> unused_;
  folly::F14FastSet<AbstractOperand*> visited_;
  // One for the rows of the scan and one for the rows after each filter.
  std::vector<LoadGroup> groups_;
  LoadPlace place_;
  LoadPlace fixedPlace_;
  bool isFixed_{false};
};

// True if the scan filters on 'column', a part of it or a value it is in.
bool hasScanFilter(
    const common::Subfield& column,
    const common::SubfieldFilters& filters) {
  return std::any_of(filters.begin(), filters.end(), [&](const auto& filter) {
    return filter.first == column || filter.first.isPrefix(column) ||
        column.isPrefix(filter.first);
  });
}

// Calls 'visitor' with the operands that a join or aggregation step reads.
void visitStepUses(
    const KernelStep& step,
    const std::function<void(AbstractOperand*)>& visitor) {
  switch (step.kind()) { // NOLINT(clang-diagnostic-switch-enum)
    case StepKind::kJoinBuild: {
      const auto& build = step.as<JoinBuild>();
      std::for_each(build.keys.begin(), build.keys.end(), visitor);
      std::for_each(build.dependent.begin(), build.dependent.end(), visitor);
      break;
    }
    case StepKind::kJoinProbe: {
      const auto& probe = step.as<JoinProbe>();
      std::for_each(probe.keys.begin(), probe.keys.end(), visitor);
      visitor(probe.expand->filter);
      break;
    }
    case StepKind::kAggregateProbe: {
      const auto& probe = step.as<AggregateProbe>();
      std::for_each(probe.keys.begin(), probe.keys.end(), visitor);
      for (const auto* update : probe.updates) {
        std::for_each(update->args.begin(), update->args.end(), visitor);
        visitor(update->condition);
      }
      break;
    }
    default:
      VELOX_FAIL("Unexpected step in a segment: {}", step.toString());
  }
}

} // namespace

void setLoadObserver(LoadObserver observer) {
  loadObserver() = std::move(observer);
}

std::string DelayedLoad::toString() const {
  std::stringstream out;
  out << "DelayedLoad " << loadIdx << " {";
  for (const auto* column : columns) {
    out << column->label << " ";
  }
  out << "}";
  return out.str();
}

bool CompileState::planRemainingFilter(
    exec::Operator* op,
    const core::TableScanNode& node,
    TableScanStep& scan) {
  for (const auto& [output, column] : node.assignments()) {
    scan.columnNames[output] = column->name();
  }
  const auto* handle =
      dynamic_cast<const connector::FileTableHandle*>(node.tableHandle().get());
  if (handle == nullptr) {
    return true;
  }
  // The data source takes filters and a sample rate out of the remaining
  // filter in the same way.
  common::SubfieldFilters filters;
  for (const auto& [subfield, filter] : handle->subfieldFilters()) {
    filters.emplace(subfield.clone(), filter);
  }
  auto* execCtx = op->operatorCtx()->execCtx();
  exec::SimpleExpressionEvaluator evaluator(
      execCtx->queryCtx(), execCtx->pool());
  double sampleRate = handle->sampleRate();
  auto filter = exec::ExprToSubfieldFilterParser::extractFilters(
      handle->remainingFilter(), &evaluator, filters, sampleRate);
  if (sampleRate != 1) {
    return false;
  }
  scanFilters_ = std::move(filters);
  if (filter == nullptr) {
    return true;
  }

  // The filter has the names of the table columns. 'fields' has the name in
  // the plan for each.
  std::unordered_map<std::string, core::TypedExprPtr> fields;
  for (const auto& [output, column] : scan.columnNames) {
    if (auto type = node.outputType()->findChild(output)) {
      fields[column] =
          std::make_shared<core::FieldAccessTypedExpr>(type, output);
    }
  }
  // A column that is only filtered on needs another name if its name is that of
  // an output.
  const exec::ExprSet tableFilter({filter}, execCtx);
  for (const auto* field : tableFilter.exprs()[0]->distinctFields()) {
    const auto& column = field->field();
    if (!fields.contains(column) && node.outputType()->containsChild(column)) {
      const auto name = fmt::format("{}$filter", column);
      fields[column] =
          std::make_shared<core::FieldAccessTypedExpr>(field->type(), name);
      scan.columnNames[name] = column;
    }
  }
  remainingFilter_ = std::make_unique<exec::ExprSet>(
      std::vector<core::TypedExprPtr>{filter->rewriteInputNames(fields)},
      execCtx);
  auto& expr = *remainingFilter_->exprs()[0];
  if (!isWaveSupported(expr)) {
    return false;
  }
  for (const auto* field : expr.distinctFields()) {
    auto* subfield = toSubfield(field->field());
    if (scan.defines.contains(Value(subfield))) {
      continue;
    }
    // A column that is only filtered on.
    auto* column = newOperand(field->type(), field->field());
    column->sourceNullable = true;
    column->needsStore = true;
    scan.defines[Value(subfield)] = column;
    scan.results.push_back(column);
    segments_.back().topLevelDefined.push_back(column);
    topScope_.operandMap[Value(subfield)] = column;
  }
  addFilterSegments(expr, node.outputType());
  return true;
}

void CompileState::setTableColumnNames(TableScanStep& scan) {
  DefinesMap defines;
  for (const auto& [value, column] : scan.defines) {
    auto path = value.subfield->clone();
    if (auto it = scan.columnNames.find(path.baseName());
        it != scan.columnNames.end()) {
      path.path()[0] =
          std::make_unique<common::Subfield::NestedField>(it->second);
    }
    defines[Value(toSubfield(path.toString()))] = column;
  }
  scan.defines = std::move(defines);
}

void CompileState::planDelayedLoads() {
  auto& source = segments_[0];
  if (source.boundary != BoundaryType::kSource || source.steps.empty() ||
      source.steps[0]->kind() != StepKind::kTableScan) {
    return;
  }
  auto& scan = source.steps[0]->as<TableScanStep>();

  std::vector<AbstractOperand*> candidates;
  if (FLAGS_wave_delayed_load) {
    for (const auto& [value, column] : scan.defines) {
      if (!hasScanFilter(*value.subfield, scanFilters_)) {
        candidates.push_back(column);
      }
    }
  }

  FirstUses uses(candidates);
  // A projected column or struct field is a rename and not a use. An
  // expression that a sink computes where it is used has no use where it is
  // projected.
  auto addExprUses = [&](const Segment& segment) {
    for (auto* op : segment.shared) {
      uses.addUse(op);
    }
    for (auto* op : segment.topLevelDefined) {
      if (!uses.isUnused(op) &&
          (!hasSink(segment.ordinal) || !shouldDelay(op, OperandFlags{}))) {
        uses.addUse(op);
      }
    }
  };
  bool endsPipeline = false;
  for (auto i = 1; i < segments_.size() && !endsPipeline; ++i) {
    const auto& segment = segments_[i];
    if (segment.boundary == BoundaryType::kSource) {
      endsPipeline = true;
      break;
    }
    uses.setPlace(i, false);
    if (segment.boundary == BoundaryType::kFilter) {
      const auto& filter = segment.steps[0]->as<Filter>();
      uses.addUse(filter.flag);
      uses.addFilter(filter.indices);
      uses.setPlace(i, true);
    }
    if (segment.boundary == BoundaryType::kExpr ||
        segment.boundary == BoundaryType::kFilter) {
      addExprUses(segment);
      continue;
    }
    if (segment.boundary == BoundaryType::kJoin) {
      uses.fixPlace();
    }
    for (auto* step : segment.steps) {
      visitStepUses(*step, [&](AbstractOperand* op) { uses.addUse(op); });
    }
  }
  if (!endsPipeline) {
    uses.setPlace(static_cast<int32_t>(segments_.size()), false);
    for (const auto id : *resultOrder_) {
      uses.addUse(operandById(id));
    }
  }

  // The columns of a cheap group are read with the load before it, or with
  // the scan, which reads the first group.
  auto& groups = uses.groups();
  VELOX_CHECK(!groups.empty());
  for (auto i = static_cast<int32_t>(groups.size()) - 1; i > 0; --i) {
    auto& group = groups[i];
    if (group.columns.empty() || group.cost >= FLAGS_wave_min_load_cost) {
      continue;
    }
    auto target = i - 1;
    while (target > 0 && groups[target].columns.empty()) {
      --target;
    }
    auto& previous = groups[target];
    previous.columns.insert(
        previous.columns.end(), group.columns.begin(), group.columns.end());
    previous.cost += group.cost;
    group.columns.clear();
  }

  auto& delayed = delayedColumns_;
  AbstractOperand* rowNumbers = nullptr;
  for (auto i = 1; i < groups.size(); ++i) {
    auto& group = groups[i];
    if (group.columns.empty()) {
      continue;
    }
    if (rowNumbers == nullptr) {
      rowNumbers = newOperand(INTEGER(), "$row_number");
      rowNumbers->definingSegment = 0;
      rowNumbers->notNull = true;
      rowNumbers->needsStore = true;
    }
    // The order of the columns does not depend on hashing.
    std::sort(
        group.columns.begin(),
        group.columns.end(),
        [](const auto* left, const auto* right) {
          return left->id < right->id;
        });
    delayed.insert(group.columns.begin(), group.columns.end());
    auto* step = makeStep<DelayedLoad>();
    step->loadIdx = static_cast<int32_t>(delayedLoads_.size());
    step->rowNumbers = rowNumbers;
    step->filterIndices = group.filterIndices;
    step->columns = group.columns;
    delayedLoads_.push_back(
        {step, group.place.segmentIdx, group.place.afterFilter});
  }
  if (rowNumbers != nullptr) {
    std::erase_if(
        scan.results, [&](const auto* op) { return delayed.contains(op); });
    scan.results.push_back(rowNumbers);
    source.topLevelDefined.push_back(rowNumbers);
  }

  if (loadObserver()) {
    std::vector<std::vector<std::string>> names(1);
    for (const auto* op : scan.results) {
      if (op != rowNumbers) {
        names[0].push_back(op->label);
      }
    }
    for (const auto& load : delayedLoads_) {
      names.emplace_back();
      for (const auto* op : load.step->columns) {
        names.back().push_back(op->label);
      }
    }
    loadObserver()(names);
  }
}

void CompileState::placeDelayedLoads(
    PipelineCandidate& candidate,
    int32_t segmentIdx,
    bool afterFilter) {
  for (const auto& load : delayedLoads_) {
    if (load.segmentIdx != segmentIdx || load.afterFilter != afterFilter) {
      continue;
    }
    if (!candidate.currentBox->steps.empty()) {
      newKernel(candidate);
    }
    recordReference(candidate, load.step->rowNumbers);
    const CodePosition position(
        static_cast<int32_t>(candidate.steps.size()) - 1, candidate.boxIdx, 0);
    for (auto* column : load.step->columns) {
      auto& flags = candidate.flags(column);
      flags.definedIn = position;
      flags.needStore = true;
    }
    candidate.currentBox->steps.push_back(load.step);
    newKernel(candidate);
  }
}

std::shared_ptr<const DelayedLoads> CompileState::makeDelayedLoads() const {
  if (delayedLoads_.empty()) {
    return nullptr;
  }
  auto loads = std::make_shared<DelayedLoads>();
  loads->rowNumbers = delayedLoads_[0].step->rowNumbers->id;
  for (const auto& load : delayedLoads_) {
    OperandSet columns;
    for (const auto* column : load.step->columns) {
      columns.add(column->id);
    }
    loads->columns.push_back(std::move(columns));
  }
  return loads;
}

} // namespace facebook::velox::wave
