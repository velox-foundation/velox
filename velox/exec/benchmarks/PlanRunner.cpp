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
#include "velox/exec/benchmarks/PlanRunner.h"

#include <time.h>
#include <algorithm>
#include <chrono>
#include <vector>

#include <fmt/format.h>

#include "velox/common/base/Exceptions.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/Cursor.h"
#include "velox/exec/ParDoRewrite.h"

namespace facebook::velox::exec {
namespace {

int64_t threadCpuNanos() {
  timespec ts{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec * 1'000'000'000L + ts.tv_nsec;
}

double millisSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

PlanRunStats runOnce(const core::PlanNodePtr& plan) {
  exec::CursorParameters params;
  params.planNode = plan;
  params.serialExecution = true;
  params.copyResult = false;
  params.queryCtx = core::QueryCtx::create();

  PlanRunStats stats{};
  const auto cpuStart = threadCpuNanos();
  const auto wallStart = std::chrono::steady_clock::now();
  auto cursor = exec::TaskCursor::create(params);
  while (cursor->moveNext()) {
    if (stats.numRows == 0) {
      stats.firstOutputMs = millisSince(wallStart);
    }
    stats.numRows += cursor->current()->size();
  }
  stats.wallMs = millisSince(wallStart);
  stats.cpuMs = static_cast<double>(threadCpuNanos() - cpuStart) / 1e6;
  stats.peakBytes = params.queryCtx->pool()->peakBytes();
  return stats;
}

template <typename Field>
Field medianOf(std::vector<PlanRunStats>& runs, Field PlanRunStats::* field) {
  std::sort(runs.begin(), runs.end(), [&](const auto& lhs, const auto& rhs) {
    return lhs.*field < rhs.*field;
  });
  return runs.at(runs.size() / 2).*field;
}

} // namespace

PlanRunStats measurePlan(const core::PlanNodePtr& plan, int32_t repeats) {
  VELOX_CHECK_GT(repeats, 0);
  runOnce(plan);
  std::vector<PlanRunStats> runs;
  runs.reserve(repeats);
  for (auto i = 0; i < repeats; ++i) {
    runs.push_back(runOnce(plan));
  }
  return {
      .wallMs = medianOf(runs, &PlanRunStats::wallMs),
      .cpuMs = medianOf(runs, &PlanRunStats::cpuMs),
      .firstOutputMs = medianOf(runs, &PlanRunStats::firstOutputMs),
      .peakBytes = medianOf(runs, &PlanRunStats::peakBytes),
      .numRows = runs.at(0).numRows,
  };
}

void printPlanRunHeader() {
  fmt::print(
      "{:<16} {:<16} {:>12} {:>10} {:>10} {:>12} {:>10}\n",
      "scenario",
      "variant",
      "out_rows",
      "wall_ms",
      "cpu_ms",
      "first_ms",
      "peak_mb");
}

void printPlanRun(
    std::string_view scenario,
    std::string_view variant,
    const PlanRunStats& stats) {
  fmt::print(
      "{:<16} {:<16} {:>12} {:>10.1f} {:>10.1f} {:>12.2f} {:>10.1f}\n",
      scenario,
      variant,
      stats.numRows,
      stats.wallMs,
      stats.cpuMs,
      stats.firstOutputMs,
      static_cast<double>(stats.peakBytes) / (1024.0 * 1024.0));
}

void compareUnnestAndParDo(
    std::string_view scenario,
    const core::UnnestNodePtr& unnest,
    int32_t repeats) {
  const auto parDo = rewriteUnnestToParDo(unnest);
  VELOX_CHECK_NOT_NULL(
      std::dynamic_pointer_cast<const core::ParDoNode>(parDo),
      "UNNEST was not rewritten to ParDo; see rewriteUnnestToParDo for when "
      "it applies: {}",
      scenario);
  printPlanRun(scenario, "function+unnest", measurePlan(unnest, repeats));
  printPlanRun(scenario, "pardo", measurePlan(parDo, repeats));
}

} // namespace facebook::velox::exec
