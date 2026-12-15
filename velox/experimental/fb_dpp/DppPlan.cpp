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

#include "velox/experimental/fb_dpp/DppPlan.h"

#include <fmt/format.h>
#include <folly/container/F14Map.h>

#include "velox/connectors/hive/TableHandle.h"
#include "velox/core/Expressions.h"
#include "velox/expression/ExprConstants.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/SimpleVector.h"

namespace facebook::velox::fb_dpp {

core::TypedExprPtr rewriteTree(
    const core::TypedExprPtr& expr,
    const ExprRewrite& rewrite) {
  std::vector<core::TypedExprPtr> inputs;
  inputs.reserve(expr->inputs().size());
  bool changed = false;
  for (const auto& input : expr->inputs()) {
    inputs.push_back(rewriteTree(input, rewrite));
    changed |= inputs.back() != input;
  }
  if (auto* lambda = dynamic_cast<const core::LambdaTypedExpr*>(expr.get())) {
    auto body = rewriteTree(lambda->body(), rewrite);
    if (body != lambda->body()) {
      return rewrite(
          std::make_shared<core::LambdaTypedExpr>(
              lambda->signature(), std::move(body)));
    }
    return rewrite(expr);
  }
  return rewrite(changed ? expr->withInputs(std::move(inputs)) : expr);
}

std::vector<core::PlanNodePtr> planChain(const core::PlanNodePtr& plan) {
  std::vector<core::PlanNodePtr> chain;
  for (auto node = plan; node != nullptr;
       node = node->sources().empty() ? nullptr : node->sources()[0]) {
    VELOX_CHECK_LE(
        node->sources().size(), 1, "Not a chain: {}", node->toString());
    chain.push_back(node);
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
}

namespace {

// Rebuilds 'node' over 'source' with its expressions passed through 'map'.
core::PlanNodePtr rebuild(
    const core::PlanNodePtr& node,
    const core::PlanNodePtr& source,
    const std::function<core::TypedExprPtr(const core::TypedExprPtr&)>& map) {
  if (auto* project = dynamic_cast<const core::ProjectNode*>(node.get())) {
    std::vector<core::TypedExprPtr> projections;
    for (const auto& projection : project->projections()) {
      projections.push_back(map(projection));
    }
    return std::make_shared<core::ProjectNode>(
        project->id(), project->names(), std::move(projections), source);
  }
  if (auto* filter = dynamic_cast<const core::FilterNode*>(node.get())) {
    return std::make_shared<core::FilterNode>(
        filter->id(), map(filter->filter()), source);
  }
  if (auto* limit = dynamic_cast<const core::LimitNode*>(node.get())) {
    return std::make_shared<core::LimitNode>(
        limit->id(),
        limit->offset(),
        limit->count(),
        limit->isPartial(),
        source);
  }
  VELOX_UNSUPPORTED("DPP plans have no {}", node->name());
}

} // namespace

core::PlanNodePtr rewriteExpressions(
    const core::PlanNodePtr& plan,
    const ExprRewrite& rewrite) {
  auto chain = planChain(plan);
  VELOX_CHECK(
      dynamic_cast<const core::TableScanNode*>(chain[0].get()) ||
          dynamic_cast<const core::ValuesNode*>(chain[0].get()),
      "A DPP plan starts with a scan: {}",
      chain[0]->name());
  core::PlanNodePtr result = chain[0];
  for (auto i = 1; i < chain.size(); ++i) {
    result = rebuild(chain[i], result, [&](const core::TypedExprPtr& expr) {
      return rewriteTree(expr, rewrite);
    });
  }
  return result;
}

core::PlanNodePtr replaceRand(const core::PlanNodePtr& plan, double value) {
  return rewriteExpressions(
      plan, [&](const core::TypedExprPtr& expr) -> core::TypedExprPtr {
        auto* call = dynamic_cast<const core::CallTypedExpr*>(expr.get());
        if (call && call->name() == "rand" && call->inputs().empty() &&
            call->type()->isDouble()) {
          return std::make_shared<core::ConstantTypedExpr>(
              DOUBLE(), Variant(value));
        }
        return expr;
      });
}

core::PlanNodePtr translateKoskiCalls(const core::PlanNodePtr& plan) {
  return rewriteExpressions(
      plan, [](const core::TypedExprPtr& expr) -> core::TypedExprPtr {
        auto* call = dynamic_cast<const core::CallTypedExpr*>(expr.get());
        if (!call || call->name() != "cardinality") {
          return expr;
        }
        auto size = std::make_shared<core::CallTypedExpr>(
            INTEGER(), "cardinality_int", call->inputs());
        if (call->type()->kind() == TypeKind::INTEGER) {
          return size;
        }
        return std::make_shared<core::CallTypedExpr>(
            call->type(),
            "cast_to_bigint",
            std::vector<core::TypedExprPtr>{std::move(size)});
      });
}

core::PlanNodePtr retargetTableScan(
    const core::PlanNodePtr& plan,
    const std::string& connectorId,
    core::PlanNodeId& scanId) {
  auto chain = planChain(plan);
  auto* scan = dynamic_cast<const core::TableScanNode*>(chain[0].get());
  VELOX_CHECK_NOT_NULL(scan, "The plan does not start with a table scan");
  auto* table = dynamic_cast<const connector::hive::HiveTableHandle*>(
      scan->tableHandle().get());
  VELOX_CHECK_NOT_NULL(
      table,
      "Not a Hive table scan: {}. Make the plan with the Velox Hive connector.",
      scan->tableHandle()->toString());
  common::SubfieldFilters filters;
  for (const auto& [subfield, filter] : table->subfieldFilters()) {
    filters.emplace(subfield.clone(), filter->clone());
  }
  auto newTable = std::make_shared<connector::hive::HiveTableHandle>(
      connectorId,
      table->tableName(),
      std::move(filters),
      table->remainingFilter(),
      table->dataColumns(),
      table->indexColumns(),
      table->tableParameters());
  scanId = scan->id();
  core::PlanNodePtr result = std::make_shared<core::TableScanNode>(
      scan->id(), scan->outputType(), newTable, scan->assignments());
  for (auto i = 1; i < chain.size(); ++i) {
    result = rebuild(
        chain[i], result, [](const core::TypedExprPtr& expr) { return expr; });
  }
  return result;
}

namespace {

// A value in flattenRows(): an expression for a value of a type other than
// ROW, or the values of the fields of a ROW.
struct RowValue {
  TypePtr type;
  core::TypedExprPtr leaf;
  std::vector<RowValue> fields;

  bool isLeaf() const {
    return leaf != nullptr;
  }
};

using ColumnValues = folly::F14FastMap<std::string, RowValue>;

// Field access 'index' of 'input' of ROW type 'type'.
core::TypedExprPtr fieldOf(const core::TypedExprPtr& input, uint32_t index) {
  const auto& rowType = asRowType(input->type());
  return std::make_shared<core::FieldAccessTypedExpr>(
      rowType->childAt(index), input, rowType->nameOf(index));
}

// The value of 'expr'. A ROW expression is taken apart into its fields.
RowValue leafValue(const core::TypedExprPtr& expr) {
  RowValue value{.type = expr->type()};
  if (!expr->type()->isRow()) {
    value.leaf = expr;
    return value;
  }
  for (uint32_t i = 0; i < expr->type()->size(); ++i) {
    value.fields.push_back(leafValue(fieldOf(expr, i)));
  }
  return value;
}

// An expression that makes 'value'.
core::TypedExprPtr materialize(const RowValue& value) {
  if (value.isLeaf()) {
    return value.leaf;
  }
  std::vector<core::TypedExprPtr> fields;
  for (const auto& field : value.fields) {
    fields.push_back(materialize(field));
  }
  return std::make_shared<core::CallTypedExpr>(
      value.type, std::move(fields), expression::kRowConstructor);
}

// 'value' as 'type': a cast of the leaves whose type changes. ROW fields
// correspond by position.
RowValue castValue(const RowValue& value, const TypePtr& type) {
  if (value.isLeaf()) {
    if (value.type->equivalent(*type)) {
      return value;
    }
    return leafValue(
        std::make_shared<core::CastTypedExpr>(type, value.leaf, false));
  }
  VELOX_CHECK(type->isRow());
  VELOX_CHECK_EQ(type->size(), value.fields.size());
  RowValue result{.type = type};
  for (auto i = 0; i < value.fields.size(); ++i) {
    result.fields.push_back(castValue(value.fields[i], type->childAt(i)));
  }
  return result;
}

const RowValue& fieldByName(const RowValue& row, const std::string& name) {
  return row.fields.at(asRowType(row.type)->getChildIdx(name));
}

std::vector<std::string> constantStrings(const core::TypedExprPtr& expr) {
  auto* constant = dynamic_cast<const core::ConstantTypedExpr*>(expr.get());
  VELOX_CHECK_NOT_NULL(constant, "Expected a constant: {}", expr->toString());
  std::vector<std::string> strings;
  if (!constant->hasValueVector()) {
    for (const auto& element : constant->value().array()) {
      strings.push_back(element.value<std::string>());
    }
    return strings;
  }
  const auto& vector = constant->valueVector();
  auto* arrays = vector->wrappedVector()->as<ArrayVector>();
  VELOX_CHECK_NOT_NULL(arrays, "Expected an array: {}", expr->toString());
  const auto row = vector->wrappedIndex(0);
  auto* elements = arrays->elements()->as<SimpleVector<StringView>>();
  for (auto i = 0; i < arrays->sizeAt(row); ++i) {
    strings.push_back(elements->valueAt(arrays->offsetAt(row) + i).str());
  }
  return strings;
}

class RowFlattener {
 public:
  explicit RowFlattener(const ColumnValues& inputs) : inputs_{inputs} {}

  RowValue value(const core::TypedExprPtr& expr) {
    if (auto* field =
            dynamic_cast<const core::FieldAccessTypedExpr*>(expr.get())) {
      if (field->isInputColumn()) {
        return inputs_.at(field->name());
      }
      return fieldByName(value(field->inputs()[0]), field->name());
    }
    if (auto* dereference =
            dynamic_cast<const core::DereferenceTypedExpr*>(expr.get())) {
      return value(dereference->inputs()[0]).fields.at(dereference->index());
    }
    if (auto* cast = dynamic_cast<const core::CastTypedExpr*>(expr.get())) {
      if (cast->type()->isRow() && cast->inputs()[0]->type()->isRow()) {
        return castValue(value(cast->inputs()[0]), cast->type());
      }
    }
    if (auto* call = dynamic_cast<const core::CallTypedExpr*>(expr.get())) {
      if (call->name() == expression::kRowConstructor) {
        RowValue row{.type = call->type()};
        for (const auto& input : call->inputs()) {
          row.fields.push_back(value(input));
        }
        return row;
      }
      if (call->name() == "make_row_from_struct" &&
          call->inputs().size() == 3) {
        auto input = value(call->inputs()[0]);
        const auto keys = constantStrings(call->inputs()[1]);
        RowValue row{.type = call->type()};
        for (const auto& key : keys) {
          row.fields.push_back(fieldByName(input, key));
        }
        return castValue(row, call->type());
      }
    }
    if (expr->type()->isRow() &&
        dynamic_cast<const core::ConstantTypedExpr*>(expr.get())) {
      return leafValue(expr);
    }
    return leafValue(rebuild(expr));
  }

 private:
  // 'expr' over the materialized values of its inputs.
  core::TypedExprPtr rebuild(const core::TypedExprPtr& expr) {
    if (auto* lambda = dynamic_cast<const core::LambdaTypedExpr*>(expr.get())) {
      // The arguments of the lambda are columns of the lambda's own scope.
      ColumnValues scope = inputs_;
      for (auto i = 0; i < lambda->signature()->size(); ++i) {
        const auto& name = lambda->signature()->nameOf(i);
        scope[name] = leafValue(
            std::make_shared<core::FieldAccessTypedExpr>(
                lambda->signature()->childAt(i), name));
      }
      RowFlattener inner(scope);
      return std::make_shared<core::LambdaTypedExpr>(
          lambda->signature(), materialize(inner.value(lambda->body())));
    }
    if (expr->inputs().empty()) {
      return expr;
    }
    std::vector<core::TypedExprPtr> inputs;
    for (const auto& input : expr->inputs()) {
      inputs.push_back(materialize(value(input)));
    }
    return expr->withInputs(std::move(inputs));
  }

  const ColumnValues& inputs_;
};

// Projects the leaves of 'value' as columns of 'names' / 'projections' and
// returns 'value' over these columns. A leaf that is a column passes through
// under its name.
RowValue projectLeaves(
    const RowValue& value,
    std::vector<std::string>& names,
    std::vector<core::TypedExprPtr>& projections,
    folly::F14FastMap<std::string, int32_t>& projected,
    int32_t& counter) {
  if (!value.isLeaf()) {
    RowValue row{.type = value.type};
    for (const auto& field : value.fields) {
      row.fields.push_back(
          projectLeaves(field, names, projections, projected, counter));
    }
    return row;
  }
  std::string name;
  auto* field =
      dynamic_cast<const core::FieldAccessTypedExpr*>(value.leaf.get());
  if (field && field->isInputColumn()) {
    name = field->name();
  } else {
    name = fmt::format("dpp_f{}", counter++);
  }
  if (projected.emplace(name, names.size()).second) {
    names.push_back(name);
    projections.push_back(value.leaf);
  }
  return leafValue(
      std::make_shared<core::FieldAccessTypedExpr>(value.type, name));
}

} // namespace

core::PlanNodePtr flattenRows(const core::PlanNodePtr& plan) {
  auto chain = planChain(plan);
  VELOX_CHECK(
      dynamic_cast<const core::TableScanNode*>(chain[0].get()) ||
          dynamic_cast<const core::ValuesNode*>(chain[0].get()),
      "A DPP plan starts with a scan: {}",
      chain[0]->name());
  ColumnValues columns;
  const auto& scanType = chain[0]->outputType();
  for (auto i = 0; i < scanType->size(); ++i) {
    columns[scanType->nameOf(i)] = leafValue(
        std::make_shared<core::FieldAccessTypedExpr>(
            scanType->childAt(i), scanType->nameOf(i)));
  }
  core::PlanNodePtr result = chain[0];
  int32_t counter = 0;
  for (auto i = 1; i < chain.size(); ++i) {
    const auto& node = chain[i];
    if (auto* project = dynamic_cast<const core::ProjectNode*>(node.get())) {
      RowFlattener flattener(columns);
      std::vector<std::string> names;
      std::vector<core::TypedExprPtr> projections;
      folly::F14FastMap<std::string, int32_t> projected;
      ColumnValues outputs;
      for (auto j = 0; j < project->names().size(); ++j) {
        outputs[project->names()[j]] = projectLeaves(
            flattener.value(project->projections()[j]),
            names,
            projections,
            projected,
            counter);
      }
      result = std::make_shared<core::ProjectNode>(
          project->id(), std::move(names), std::move(projections), result);
      columns = std::move(outputs);
    } else if (
        auto* filter = dynamic_cast<const core::FilterNode*>(node.get())) {
      RowFlattener flattener(columns);
      result = std::make_shared<core::FilterNode>(
          filter->id(), materialize(flattener.value(filter->filter())), result);
    } else if (auto* limit = dynamic_cast<const core::LimitNode*>(node.get())) {
      result = std::make_shared<core::LimitNode>(
          limit->id(),
          limit->offset(),
          limit->count(),
          limit->isPartial(),
          result);
    } else {
      VELOX_UNSUPPORTED("DPP plans have no {}", node->name());
    }
  }
  const auto& outputType = plan->outputType();
  std::vector<core::TypedExprPtr> outputs;
  for (const auto& name : outputType->names()) {
    outputs.push_back(materialize(columns.at(name)));
  }
  return std::make_shared<core::ProjectNode>(
      "dpp-rows", outputType->names(), std::move(outputs), result);
}

core::PlanNodePtr limitRows(const core::PlanNodePtr& plan, int64_t maxRows) {
  return std::make_shared<core::LimitNode>(
      "dpp-limit", 0, maxRows, false, plan);
}

} // namespace facebook::velox::fb_dpp
