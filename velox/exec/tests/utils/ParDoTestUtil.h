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

#include <string>
#include <string_view>
#include <vector>

#include "velox/core/PlanNode.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::exec::test {

/// Returns the plan of "SELECT <replicateColumns>, rows FROM <input> CROSS
/// JOIN UNNEST(<call>) AS u(rows)": a projection that calls an ARRAY(ROW)
/// function, such as "expand(count, label)", followed by UNNEST, which emits
/// each element ROW as one column named 'rows'.
core::UnnestNodePtr unnestFunctionPlan(
    const std::vector<RowVectorPtr>& input,
    std::string_view call,
    const std::vector<std::string>& replicateColumns);

/// Checks that a function registered for ParDo returns the same rows as its
/// scalar ARRAY(ROW) function followed by UNNEST: rewrites
/// unnestFunctionPlan() to ParDo and compares the results, once per maximum
/// output batch size in 'batchRows'. Sizes smaller than one input row's
/// output make a simple ParDo function resume in the middle of a row.
void assertParDoMatchesUnnest(
    const std::vector<RowVectorPtr>& input,
    std::string_view call,
    const std::vector<std::string>& replicateColumns,
    const std::vector<vector_size_t>& batchRows,
    memory::MemoryPool* pool);

} // namespace facebook::velox::exec::test
