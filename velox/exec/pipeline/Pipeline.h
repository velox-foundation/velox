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
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "velox/core/PlanNode.h"
#include "velox/parse/ExpressionsParser.h"
#include "velox/vector/ComplexVector.h"

/// Builds a query plan from named datasets and per-row functions:
///
///   Pipeline pipeline{pool};
///   auto impressions = pipeline.read({sequences})
///                          .filter("eligible")
///                          .parDo(
///                              "expand_sequence",
///                              {"events", "10"},
///                              {"user_id"},
///                              {"event", "position"});
///   auto features = impressions.map(
///       {"user_id", "position", "build_features(event) AS features"});
///   core::PlanNodePtr plan = features.plan();
///
/// Each step checks its expressions against the current schema and fails
/// with a user error when they do not apply. Expressions are SQL strings,
/// parsed as PlanBuilder parses them, and resolve functions through the
/// function registry, so register functions and call
/// parse::registerTypeResolver() before building. A ParDo function is named
/// by its registration and takes column names or literals, so the plan carries
/// only names and constant values. The plan runs like any other plan, for
/// example with a Task or a TaskCursor.
namespace facebook::velox::exec::pipeline {

namespace detail {
struct PipelineState;
} // namespace detail

/// A dataset with a known schema: the output of the plan built so far.
/// Immutable; each step returns a new PCollection, and several can extend the
/// same one. The PCollections of one Pipeline share its node ID counter, so
/// build them from one thread.
class PCollection {
 public:
  /// Internal; use Pipeline::read() or Pipeline::from().
  PCollection(
      std::shared_ptr<detail::PipelineState> state,
      core::PlanNodePtr plan);

  /// Returns the columns of the dataset.
  const RowTypePtr& schema() const;

  /// Keeps the rows where 'predicate', a boolean SQL expression over the
  /// columns, is true.
  PCollection filter(std::string_view predicate) const;

  /// Returns one row per input row with columns 'projections', SQL
  /// expressions over the columns. A column reference such as "a" keeps its
  /// name; any other expression needs one, as in "a + 1 AS b". The names must
  /// be unique.
  PCollection map(const std::vector<std::string>& projections) const;

  /// Runs registered ParDo function 'functionName', which turns each row
  /// into zero or more rows. 'inputs' are column names or literals. The
  /// output has the 'replicateColumns' of the input row, then the function's
  /// outputs named 'outputNames'. All output names must be unique.
  PCollection parDo(
      std::string_view functionName,
      const std::vector<std::string>& inputs,
      const std::vector<std::string>& replicateColumns,
      const std::vector<std::string>& outputNames) const;

  /// Returns the plan that produces this dataset.
  const core::PlanNodePtr& plan() const {
    return plan_;
  }

  /// Returns the plan as text, one node per line with its output types.
  std::string explain() const;

 private:
  // Parser, memory pool and node ID counter shared by all datasets of one
  // Pipeline.
  std::shared_ptr<detail::PipelineState> state_;
  // The plan that produces this dataset.
  core::PlanNodePtr plan_;
};

/// Starts datasets. The nodes it adds get IDs "p0", "p1", ..., unique across
/// the datasets of one Pipeline. Not thread-safe.
class Pipeline {
 public:
  /// 'pool' holds constant values that expressions create. It must outlive
  /// the plans built from this Pipeline. 'options' control how expressions
  /// are parsed, for example the prefix of registered function names.
  explicit Pipeline(
      memory::MemoryPool* pool,
      const parse::ParseOptions& options = {});

  /// Returns a dataset of 'values', which must all have the same type.
  PCollection read(const std::vector<RowVectorPtr>& values);

  /// Returns the dataset that 'source' produces, such as a table scan. Nodes
  /// added after this call get IDs other than the "p<number>" IDs in
  /// 'source'.
  PCollection from(core::PlanNodePtr source);

 private:
  // Shared with every PCollection this Pipeline starts.
  std::shared_ptr<detail::PipelineState> state_;
};

} // namespace facebook::velox::exec::pipeline
