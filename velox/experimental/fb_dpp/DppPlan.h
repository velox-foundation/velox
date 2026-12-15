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

#include <functional>

#include "velox/core/PlanNode.h"

namespace facebook::velox::fb_dpp {

/// Rewrites of DPP dataframe plans, the chains of TableScan, Filter and
/// Project nodes that the DPP workers run.

using ExprRewrite =
    std::function<core::TypedExprPtr(const core::TypedExprPtr& expr)>;

/// Returns 'expr' with 'rewrite' applied bottom up to every subexpression:
/// each node is rebuilt over its rewritten inputs and then passed to
/// 'rewrite'.
core::TypedExprPtr rewriteTree(
    const core::TypedExprPtr& expr,
    const ExprRewrite& rewrite);

/// Returns 'plan' with rewriteTree() applied to every expression of its
/// Project and Filter nodes. Fails on node types other than TableScan, Filter
/// and Project.
core::PlanNodePtr rewriteExpressions(
    const core::PlanNodePtr& plan,
    const ExprRewrite& rewrite);

/// Returns 'plan' with every call of rand() replaced by 'value'. DPP samples
/// rows with rand(). A constant keeps the same rows in every run, e.g. 0
/// keeps all the rows of filters like rand() < rate.
core::PlanNodePtr replaceRand(const core::PlanNodePtr& plan, double value);

/// Returns 'plan' with cardinality() as cardinality_int(), as Koski
/// translates it for Velox in the DPP workers, where cardinality() is
/// registered with an INTEGER result. A BIGINT cardinality() becomes
/// cast_to_bigint(cardinality_int()).
core::PlanNodePtr translateKoskiCalls(const core::PlanNodePtr& plan);

/// Returns 'plan' with its Hive table scan read through the connector
/// 'connectorId'. Sets 'scanId' to the id of the scan.
core::PlanNodePtr retargetTableScan(
    const core::PlanNodePtr& plan,
    const std::string& connectorId,
    core::PlanNodeId& scanId);

/// Returns 'plan' with the values of ROW type taken apart into their fields,
/// for Wave, which computes no ROW values. Each node outputs the fields of
/// its ROW columns as columns of their own. row_constructor(), casts of ROW
/// values, make_row_from_struct() and field accesses are resolved when
/// planning. A call with a ROW result is taken apart with field accesses, a
/// call with a ROW argument gets the argument made with row_constructor().
/// A last Project makes the ROW columns of the output of 'plan'. The result
/// has the output type of 'plan' and the same rows, except that ROW values
/// in the output are never null.
core::PlanNodePtr flattenRows(const core::PlanNodePtr& plan);

/// Returns 'plan' under a Limit of 'maxRows'.
core::PlanNodePtr limitRows(const core::PlanNodePtr& plan, int64_t maxRows);

/// The ids of the nodes of 'plan', from the leaf up.
std::vector<core::PlanNodePtr> planChain(const core::PlanNodePtr& plan);

} // namespace facebook::velox::fb_dpp
