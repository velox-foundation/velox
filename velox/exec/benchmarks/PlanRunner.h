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

#include <string_view>

#include "velox/core/PlanNode.h"

namespace facebook::velox::exec {

/// Medians over repeated serial runs of one plan.
struct PlanRunStats {
  /// Wall time of the whole run.
  double wallMs;
  /// Thread CPU of the calling thread, which runs the whole plan serially.
  double cpuMs;
  /// Wall time until the first output batch.
  double firstOutputMs;
  /// Peak bytes of the query memory pool.
  int64_t peakBytes;
  /// Output rows of one run.
  int64_t numRows;
};

/// Runs 'plan' serially once to warm up, then 'repeats' times, and returns
/// the median of each metric.
PlanRunStats measurePlan(const core::PlanNodePtr& plan, int32_t repeats);

/// Prints the column header for printPlanRun().
void printPlanRunHeader();

/// Prints one result row.
void printPlanRun(
    std::string_view scenario,
    std::string_view variant,
    const PlanRunStats& stats);

/// Measures 'unnest', a call of an ARRAY(ROW) function followed by UNNEST, and
/// its rewrite to ParDo, and prints a result row for each. Fails if the
/// function is not registered for ParDo.
void compareUnnestAndParDo(
    std::string_view scenario,
    const core::UnnestNodePtr& unnest,
    int32_t repeats);

} // namespace facebook::velox::exec
