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

// Compares a function that returns ARRAY(ROW) followed by UNNEST against the
// same function run by ParDo, on synthetic wide rows. Each input row has a
// feature map; the function emits one row per candidate that copies the map.
// Each plan runs serially; see PlanRunner for the metrics.

#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <folly/String.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>

#include "velox/common/memory/Memory.h"
#include "velox/exec/ParDo.h"
#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/benchmarks/PlanRunner.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"
#include "velox/parse/TypeResolver.h"
#include "velox/vector/tests/utils/VectorMaker.h"

DEFINE_int32(repeats, 3, "Runs per scenario and variant");
DEFINE_int32(batches, 4, "Input batches per run");
DEFINE_string(rows, "16,256", "Comma-separated input rows per batch");
DEFINE_string(
    candidates,
    "1,8,32",
    "Comma-separated output rows per input row");
DEFINE_string(keys, "250,2500", "Comma-separated feature map keys per row");

using namespace facebook::velox;

namespace {

using CandidateRow = Row<int64_t, Map<int32_t, float>>;

// Emits 'numCandidates' rows (i, features + i).
template <typename TExec>
struct ExpandCandidatesFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void call(
      out_type<Array<CandidateRow>>& out,
      const arg_type<Map<int32_t, float>>& features,
      const int64_t& numCandidates) {
    for (int64_t i = 0; i < numCandidates; ++i) {
      auto& row = out.add_item();
      row.template get_writer_at<0>() = i;
      auto& candidateFeatures = row.template get_writer_at<1>();
      for (const auto& [key, value] : features) {
        auto [keyWriter, valueWriter] = candidateFeatures.add_item();
        keyWriter = key;
        valueWriter = value.value_or(0) + i;
      }
    }
  }
};

template <typename T>
std::vector<T> parseList(std::string_view list) {
  std::vector<T> values;
  folly::split(',', list, values);
  return values;
}

std::vector<RowVectorPtr> makeInput(
    test::VectorMaker& maker,
    vector_size_t numRows,
    int64_t numCandidates,
    int32_t numKeys) {
  std::vector<RowVectorPtr> input;
  input.reserve(FLAGS_batches);
  for (auto batch = 0; batch < FLAGS_batches; ++batch) {
    input.push_back(maker.rowVector(
        {"id", "features", "num_candidates"},
        {
            maker.flatVector<int64_t>(
                numRows, [&](auto row) { return batch * numRows + row; }),
            maker.mapVector<int32_t, float>(
                numRows,
                [&](auto /*row*/) { return numKeys; },
                [&](auto index) { return index % numKeys; },
                [](auto index) { return index * 0.5f; }),
            maker.flatVector<int64_t>(
                numRows, [&](auto /*row*/) { return numCandidates; }),
        }));
  }
  return input;
}

// SQL "SELECT id, c FROM t CROSS JOIN UNNEST(expand_candidates(features,
// num_candidates)) AS u(c)".
std::shared_ptr<const core::UnnestNode> functionPlan(
    const std::vector<RowVectorPtr>& input) {
  return std::dynamic_pointer_cast<const core::UnnestNode>(
      exec::test::PlanBuilder()
          .values(input)
          .project(
              {"id",
               "expand_candidates(features, num_candidates) AS candidates"})
          .unnest(
              {"id"},
              {"candidates"},
              std::vector<std::optional<std::string>>{"candidate"})
          .planNode());
}

} // namespace

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  parse::registerTypeResolver();
  registerFunction<
      ExpandCandidatesFunction,
      Array<CandidateRow>,
      Map<int32_t, float>,
      int64_t>({"expand_candidates"});
  exec::registerArrayFunctionParDo<
      ExpandCandidatesFunction,
      CandidateRow,
      Map<int32_t, float>,
      int64_t>("expand_candidates");

  auto pool = memory::memoryManager()->addLeafPool("par_do_benchmark");
  test::VectorMaker maker{pool.get()};
  exec::printPlanRunHeader();
  for (const auto numKeys : parseList<int32_t>(FLAGS_keys)) {
    for (const auto numRows : parseList<vector_size_t>(FLAGS_rows)) {
      for (const auto numCandidates : parseList<int64_t>(FLAGS_candidates)) {
        const auto input = makeInput(maker, numRows, numCandidates, numKeys);
        const auto unnest = functionPlan(input);
        const auto parDo = exec::rewriteUnnestToParDo(unnest);
        VELOX_CHECK_NOT_NULL(
            std::dynamic_pointer_cast<const core::ParDoNode>(parDo));
        const auto scenario =
            fmt::format("K{}_R{}_C{}", numKeys, numRows, numCandidates);
        exec::printPlanRun(
            scenario,
            "function+unnest",
            exec::measurePlan(unnest, FLAGS_repeats));
        exec::printPlanRun(
            scenario, "pardo", exec::measurePlan(parDo, FLAGS_repeats));
      }
    }
  }
  return 0;
}
