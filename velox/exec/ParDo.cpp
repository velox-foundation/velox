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
#include "velox/exec/ParDo.h"

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>

#include "velox/core/QueryCtx.h"
#include "velox/expression/Expr.h"

namespace facebook::velox::exec {
namespace {

using ParDoRegistry =
    folly::F14FastMap<std::string, std::shared_ptr<const ParDoFunctionEntry>>;

folly::Synchronized<ParDoRegistry>& parDoRegistry() {
  static folly::Synchronized<ParDoRegistry> registry;
  return registry;
}

} // namespace

void registerParDoFunction(const std::string& name, ParDoFunctionEntry entry) {
  VELOX_CHECK_NOT_NULL(entry.outputTypes);
  VELOX_CHECK_NOT_NULL(entry.makeOperator);
  parDoRegistry().wlock()->insert_or_assign(
      name, std::make_shared<const ParDoFunctionEntry>(std::move(entry)));
}

std::shared_ptr<const ParDoFunctionEntry> getParDoFunction(
    const std::string& name) {
  auto registry = parDoRegistry().rlock();
  const auto it = registry->find(name);
  return it == registry->end() ? nullptr : it->second;
}

std::shared_ptr<const core::ParDoNode> makeParDoNode(
    const core::PlanNodeId& id,
    std::string_view functionName,
    std::vector<core::TypedExprPtr> inputs,
    const std::vector<std::string>& replicateColumns,
    const std::vector<std::string>& outputNames,
    const core::PlanNodePtr& source,
    memory::MemoryPool* pool) {
  const std::string name{functionName};
  const auto function = getParDoFunction(name);
  VELOX_USER_CHECK_NOT_NULL(
      function, "ParDo function is not registered: {}", name);

  std::shared_ptr<core::QueryCtx> queryCtx;
  std::vector<std::string> inputTypes;
  for (auto& input : inputs) {
    if (!input->isFieldAccessKind() && !input->isConstantKind()) {
      if (queryCtx == nullptr) {
        queryCtx = core::QueryCtx::create();
      }
      if (auto value = tryEvaluateConstantExpression(input, pool, queryCtx)) {
        input = std::make_shared<core::ConstantTypedExpr>(std::move(value));
      }
    }
    inputTypes.push_back(input->type()->toString());
  }

  const auto outputTypes = function->outputTypes(inputs);
  VELOX_USER_CHECK(
      outputTypes.has_value(),
      "ParDo function does not accept these inputs: {}({})",
      name,
      fmt::join(inputTypes, ", "));
  VELOX_USER_CHECK_EQ(
      outputNames.size(),
      outputTypes->size(),
      "Wrong number of ParDo output names: {}",
      name);

  const auto& sourceType = source->outputType();
  std::vector<core::FieldAccessTypedExprPtr> replicateFields;
  replicateFields.reserve(replicateColumns.size());
  for (const auto& column : replicateColumns) {
    replicateFields.push_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            sourceType->findChild(column), column));
  }

  return std::make_shared<core::ParDoNode>(
      id,
      name,
      std::move(inputs),
      std::move(replicateFields),
      ROW(std::vector<std::string>(outputNames),
          std::vector<TypePtr>(*outputTypes)),
      source);
}

namespace detail {

void acquireStringBuffers(BaseVector* vector, const BaseVector* source) {
  if (auto* flat = vector->asFlatVector<StringView>()) {
    flat->acquireSharedStringBuffersRecursive(source);
  } else if (auto* array = vector->as<ArrayVector>()) {
    acquireStringBuffers(array->elements().get(), source);
  } else if (auto* map = vector->as<MapVector>()) {
    acquireStringBuffers(map->mapKeys().get(), source);
    acquireStringBuffers(map->mapValues().get(), source);
  } else if (auto* row = vector->as<RowVector>()) {
    for (const auto& child : row->children()) {
      if (child != nullptr) {
        acquireStringBuffers(child.get(), source);
      }
    }
  }
}

} // namespace detail

} // namespace facebook::velox::exec
