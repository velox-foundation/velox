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

#include "velox/expression/VectorFunction.h"

namespace facebook::velox::functions::sparksql {

/// Signatures:
///   exists(array(T), function(T, boolean)) -> boolean
///   exists(array(T), function(T, boolean), boolean) -> boolean
///
/// The optional third argument is Spark's 'followThreeValuedLogic' flag
/// (spark.sql.legacy.followThreeValuedLogicInArrayExists) and must be a
/// constant. When true (the default), exists returns NULL if no element
/// matches and the predicate returns NULL for some elements. When false, it
/// returns false instead.
std::vector<std::shared_ptr<exec::FunctionSignature>> existsSignatures();

/// Creates exists for 'inputArgs', which match one of existsSignatures(). A
/// NULL flag gives a function that fails on evaluation.
std::shared_ptr<exec::VectorFunction> makeExists(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& config);

} // namespace facebook::velox::functions::sparksql
