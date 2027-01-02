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
#include "velox/exec/tests/utils/ParDoTestUtil.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

namespace facebook::velox::exec::test {

core::UnnestNodePtr unnestFunctionPlan(
    const std::vector<RowVectorPtr>& input,
    std::string_view call,
    const std::vector<std::string>& replicateColumns) {
  auto projections = replicateColumns;
  projections.push_back(fmt::format("{} AS rows", call));
  return std::dynamic_pointer_cast<const core::UnnestNode>(
      PlanBuilder()
          .values(input)
          .project(projections)
          .unnest(
              replicateColumns,
              {"rows"},
              std::vector<std::optional<std::string>>{"rows"})
          .planNode());
}

void assertParDoMatchesUnnest(
    const std::vector<RowVectorPtr>& input,
    std::string_view call,
    const std::vector<std::string>& replicateColumns,
    const std::vector<vector_size_t>& batchRows,
    memory::MemoryPool* pool) {
  const auto unnest = unnestFunctionPlan(input, call, replicateColumns);
  const auto parDo = rewriteUnnestToParDo(unnest);
  ASSERT_NE(std::dynamic_pointer_cast<const core::ParDoNode>(parDo), nullptr)
      << "UNNEST was not rewritten to ParDo; see rewriteUnnestToParDo for "
         "when it applies: "
      << call;

  const auto expected = AssertQueryBuilder(unnest).copyResults(pool);
  for (const auto rows : batchRows) {
    SCOPED_TRACE(fmt::format("{} with batches of {} rows", call, rows));
    AssertQueryBuilder(parDo)
        .config(core::QueryConfig::kMaxOutputBatchRows, std::to_string(rows))
        .assertResults(expected);
  }
}

} // namespace facebook::velox::exec::test
