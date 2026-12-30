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
#include "velox/exec/ParDoRewrite.h"

#include <fmt/format.h>

#include "velox/exec/ParDo.h"

namespace facebook::velox::exec {
namespace {

// Returns the input column 'expr' reads, or nullptr if it is not a plain
// input column.
core::FieldAccessTypedExprPtr asInputColumn(const core::TypedExprPtr& expr) {
  if (!expr->isFieldAccessKind()) {
    return nullptr;
  }
  auto field = std::static_pointer_cast<const core::FieldAccessTypedExpr>(expr);
  return field->isInputColumn() ? field : nullptr;
}

// Returns the projection of 'project' named 'name', or nullptr.
core::TypedExprPtr findProjection(
    const core::ProjectNode& project,
    const std::string& name) {
  const auto& names = project.names();
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) {
      return project.projections()[i];
    }
  }
  return nullptr;
}

bool allInputsAreColumnsOrConstants(const core::CallTypedExpr& call) {
  for (const auto& input : call.inputs()) {
    if (asInputColumn(input) == nullptr && !input->isConstantKind()) {
      return false;
    }
  }
  return true;
}

} // namespace

core::PlanNodePtr rewriteUnnestToParDo(
    const core::PlanNodeId& id,
    const core::FieldAccessTypedExprPtr& unnestVariable,
    const std::vector<std::string>& unnestNames,
    bool splitRowFields,
    const std::vector<core::FieldAccessTypedExprPtr>& replicateVariables,
    const core::PlanNodePtr& source) {
  const auto& arrayType = unnestVariable->type();
  if (!arrayType->isArray() || !arrayType->childAt(0)->isRow()) {
    return nullptr;
  }
  const auto& elementType = arrayType->childAt(0);
  RowTypePtr functionOutputType;
  if (splitRowFields) {
    if (unnestNames.size() != elementType->size()) {
      return nullptr;
    }
    functionOutputType =
        ROW(std::vector<std::string>(unnestNames),
            std::vector<TypePtr>(asRowType(elementType)->children()));
  } else {
    if (unnestNames.size() != 1) {
      return nullptr;
    }
    functionOutputType = ROW(unnestNames[0], elementType);
  }

  const auto project =
      std::dynamic_pointer_cast<const core::ProjectNode>(source);
  if (project == nullptr) {
    return nullptr;
  }
  const auto projection = findProjection(*project, unnestVariable->name());
  if (projection == nullptr || !projection->isCallKind()) {
    return nullptr;
  }
  const auto call =
      std::static_pointer_cast<const core::CallTypedExpr>(projection);
  const auto function = getParDoFunction(call->name());
  if (function == nullptr || !allInputsAreColumnsOrConstants(*call)) {
    return nullptr;
  }
  if (!splitRowFields && !function->canEmitRowColumn) {
    return nullptr;
  }
  // Another overload of the function may have no ParDo version.
  const auto outputTypes = function->outputTypes(call->inputs());
  if (!outputTypes.has_value() ||
      !ROW(std::vector<TypePtr>(*outputTypes))->equivalent(*elementType)) {
    return nullptr;
  }

  std::vector<core::FieldAccessTypedExprPtr> replicateColumns;
  for (const auto& variable : replicateVariables) {
    const auto projected = findProjection(*project, variable->name());
    auto column = projected == nullptr ? nullptr : asInputColumn(projected);
    if (column == nullptr) {
      return nullptr;
    }
    for (const auto& name : unnestNames) {
      if (column->name() == name) {
        return nullptr;
      }
    }
    // ParDo output names are unique, so one column cannot be replicated twice.
    for (const auto& other : replicateColumns) {
      if (other->name() == column->name()) {
        return nullptr;
      }
    }
    replicateColumns.push_back(std::move(column));
  }

  bool sameNames{true};
  for (size_t i = 0; i < replicateColumns.size(); ++i) {
    sameNames &= replicateColumns[i]->name() == replicateVariables[i]->name();
  }
  // The node that replaces the UNNEST keeps its id.
  auto parDo = std::make_shared<core::ParDoNode>(
      sameNames ? id : fmt::format("{}.pardo", id),
      call->name(),
      call->inputs(),
      replicateColumns,
      functionOutputType,
      project->sources()[0]);
  if (sameNames) {
    return parDo;
  }

  // Restores the replicated columns' names from the original project.
  std::vector<std::string> names;
  std::vector<core::TypedExprPtr> projections;
  for (size_t i = 0; i < replicateColumns.size(); ++i) {
    names.push_back(replicateVariables[i]->name());
    projections.push_back(replicateColumns[i]);
  }
  for (size_t i = 0; i < functionOutputType->size(); ++i) {
    names.push_back(functionOutputType->nameOf(i));
    projections.push_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            functionOutputType->childAt(i), functionOutputType->nameOf(i)));
  }
  return std::make_shared<core::ProjectNode>(
      id, std::move(names), std::move(projections), parDo);
}

core::PlanNodePtr rewriteUnnestToParDo(
    const std::shared_ptr<const core::UnnestNode>& unnest) {
  if (unnest->unnestVariables().size() != 1 ||
      unnest->ordinalityName().has_value() ||
      unnest->markerName().has_value()) {
    return unnest;
  }
  const auto& unnestNames = unnest->unnestNames();
  if (unnestNames.size() != 1 || !unnestNames[0].has_value()) {
    return unnest;
  }
  auto parDo = rewriteUnnestToParDo(
      unnest->id(),
      unnest->unnestVariables()[0],
      {unnestNames[0].value()},
      /*splitRowFields=*/false,
      unnest->replicateVariables(),
      unnest->sources()[0]);
  return parDo == nullptr ? unnest : parDo;
}

} // namespace facebook::velox::exec
