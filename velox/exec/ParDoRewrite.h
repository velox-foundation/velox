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

#include "velox/core/PlanNode.h"

namespace facebook::velox::exec {

/// Returns a plan equivalent to 'unnest' that runs the unnested function with
/// ParDo when the function is registered for ParDo (see
/// registerArrayFunctionParDo), so SQL such as
///
///   SELECT t.id, r.* FROM t CROSS JOIN UNNEST(f(t.a, t.b)) AS r(...)
///
/// gets bounded output batches without changes. Returns 'unnest' unchanged
/// unless all of these hold:
///  - it unnests one ARRAY(ROW) column, without ordinality or marker;
///  - its source is a project that computes that column as a call to a
///    ParDo-registered function whose inputs are columns or constants;
///  - every replicated column is a plain column of the project's source.
/// The result is a ParDoNode that emits the unnested ROW column itself, with
/// the same output names and types as 'unnest'; a project restores names when
/// the original project renamed replicated columns. Plan producers call this
/// when they create an UNNEST.
core::PlanNodePtr rewriteUnnestToParDo(
    const std::shared_ptr<const core::UnnestNode>& unnest);

/// Same as above for an UNNEST of one ARRAY(ROW) column given by its parts,
/// without ordinality or marker. With 'splitRowFields', 'unnestNames' has one
/// name per ROW field and the fields become columns, as Presto plans
/// "CROSS JOIN UNNEST(f(...)) AS t(a, b)". Otherwise it has one name, for the
/// element ROW as one column. Returns nullptr when the UNNEST cannot run on
/// ParDo.
core::PlanNodePtr rewriteUnnestToParDo(
    const core::PlanNodeId& id,
    const core::FieldAccessTypedExprPtr& unnestVariable,
    const std::vector<std::string>& unnestNames,
    bool splitRowFields,
    const std::vector<core::FieldAccessTypedExprPtr>& replicateVariables,
    const core::PlanNodePtr& source);

} // namespace facebook::velox::exec
