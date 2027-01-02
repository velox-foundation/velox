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
#include "velox/exec/pipeline/Pipeline.h"

#include <limits>

#include <fmt/format.h>
#include <folly/Conv.h>
#include <folly/container/F14Set.h>

#include "velox/exec/ParDo.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/parse/TypeResolver.h"

namespace facebook::velox::exec::pipeline {

namespace detail {
struct PipelineState {
  PipelineState(memory::MemoryPool* pool, const parse::ParseOptions& options)
      : pool{pool}, parser{options} {}

  core::PlanNodeId nextId() {
    return fmt::format("p{}", nextIdNumber++);
  }

  // Moves the next ID past the "p<number>" IDs in 'plan'.
  void skipIdsIn(const core::PlanNode& plan) {
    const auto& id = plan.id();
    if (id.size() > 1 && id[0] == 'p') {
      const auto number = folly::tryTo<int64_t>(std::string_view(id).substr(1));
      if (number.hasValue() && number.value() >= nextIdNumber &&
          number.value() < std::numeric_limits<int64_t>::max()) {
        nextIdNumber = number.value() + 1;
      }
    }
    for (const auto& source : plan.sources()) {
      skipIdsIn(*source);
    }
  }

  memory::MemoryPool* const pool;
  parse::DuckSqlExpressionsParser parser;
  int64_t nextIdNumber{0};
};
} // namespace detail

namespace {

core::TypedExprPtr parseExpr(
    detail::PipelineState& state,
    std::string_view text,
    const RowTypePtr& schema) {
  return core::Expressions::inferTypes(
      state.parser.parseExpr(std::string(text)), schema, state.pool);
}

} // namespace

PCollection::PCollection(
    std::shared_ptr<detail::PipelineState> state,
    core::PlanNodePtr plan)
    : state_{std::move(state)}, plan_{std::move(plan)} {
  VELOX_CHECK_NOT_NULL(state_);
  VELOX_CHECK_NOT_NULL(plan_);
}

const RowTypePtr& PCollection::schema() const {
  return plan_->outputType();
}

PCollection PCollection::filter(std::string_view predicate) const {
  auto typedPredicate = parseExpr(*state_, predicate, schema());
  VELOX_USER_CHECK_EQ(
      typedPredicate->type()->kind(),
      TypeKind::BOOLEAN,
      "Filter must be a boolean expression: {}",
      predicate);
  return PCollection{
      state_,
      std::make_shared<core::FilterNode>(
          state_->nextId(), std::move(typedPredicate), plan_)};
}

PCollection PCollection::map(
    const std::vector<std::string>& projections) const {
  std::vector<std::string> names;
  std::vector<core::TypedExprPtr> expressions;
  folly::F14FastSet<std::string> uniqueNames;
  names.reserve(projections.size());
  expressions.reserve(projections.size());
  for (const auto& projection : projections) {
    const auto untyped = state_->parser.parseExpr(projection);
    expressions.push_back(
        core::Expressions::inferTypes(untyped, schema(), state_->pool));
    if (untyped->alias().has_value()) {
      names.push_back(untyped->alias().value());
    } else if (
        const auto* field = dynamic_cast<const core::FieldAccessTypedExpr*>(
            expressions.back().get())) {
      names.push_back(field->name());
    } else {
      VELOX_USER_FAIL(
          "Map expression needs a name, as in \"<expression> AS <name>\": {}",
          projection);
    }
    VELOX_USER_CHECK(
        uniqueNames.insert(names.back()).second,
        "Map output names must be unique: {}",
        names.back());
  }
  return PCollection{
      state_,
      std::make_shared<core::ProjectNode>(
          state_->nextId(), std::move(names), std::move(expressions), plan_)};
}

PCollection PCollection::parDo(
    std::string_view functionName,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& replicateColumns,
    const std::vector<std::string>& outputNames) const {
  std::vector<core::TypedExprPtr> typedInputs;
  typedInputs.reserve(inputs.size());
  for (const auto& input : inputs) {
    typedInputs.push_back(parseExpr(*state_, input, schema()));
  }
  return PCollection{
      state_,
      makeParDoNode(
          state_->nextId(),
          functionName,
          std::move(typedInputs),
          replicateColumns,
          outputNames,
          plan_,
          state_->pool)};
}

std::string PCollection::explain() const {
  return plan_->toString(/*detailed=*/true, /*recursive=*/true);
}

Pipeline::Pipeline(memory::MemoryPool* pool, const parse::ParseOptions& options)
    : state_{std::make_shared<detail::PipelineState>(pool, options)} {
  VELOX_CHECK_NOT_NULL(pool);
}

PCollection Pipeline::read(const std::vector<RowVectorPtr>& values) {
  VELOX_USER_CHECK(
      !values.empty(), "Pipeline::read must have at least one batch");
  for (const auto& batch : values) {
    VELOX_USER_CHECK_NOT_NULL(batch, "Pipeline::read batches must not be null");
    VELOX_USER_CHECK(
        batch->type()->equivalent(*values[0]->type()),
        "Pipeline::read batches must have the same type: {} vs. {}",
        batch->type()->toString(),
        values[0]->type()->toString());
  }
  return PCollection{
      state_, std::make_shared<core::ValuesNode>(state_->nextId(), values)};
}

PCollection Pipeline::from(core::PlanNodePtr source) {
  VELOX_USER_CHECK_NOT_NULL(source, "Pipeline::from source must not be null");
  state_->skipIdsIn(*source);
  return PCollection{state_, std::move(source)};
}

} // namespace facebook::velox::exec::pipeline
