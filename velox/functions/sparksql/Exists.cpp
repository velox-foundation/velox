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

#include "velox/functions/sparksql/Exists.h"

#include "velox/functions/lib/MatchFunction.h"

namespace facebook::velox::functions::sparksql {

std::vector<std::shared_ptr<exec::FunctionSignature>> existsSignatures() {
  return {
      exec::FunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("boolean")
          .argumentType("array(T)")
          .argumentType("function(T, boolean)")
          .build(),
      exec::FunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("boolean")
          .argumentType("array(T)")
          .argumentType("function(T, boolean)")
          .constantArgumentType("boolean")
          .build(),
  };
}

std::shared_ptr<exec::VectorFunction> makeExists(
    const std::string& name,
    const std::vector<exec::VectorFunctionArg>& inputArgs,
    const core::QueryConfig& /*config*/) {
  VELOX_CHECK_GE(inputArgs.size(), 2);
  VELOX_CHECK_LE(inputArgs.size(), 3);
  bool threeValuedLogic = true;
  if (inputArgs.size() == 3) {
    // Velox checks that the argument is constant before calling the factory.
    const auto& flag = inputArgs[2].constantValue;
    // Report a NULL flag only if the function is evaluated, so that TRY and
    // unused conditional branches behave as for other errors.
    try {
      VELOX_USER_CHECK(
          !flag->isNullAt(0),
          "followThreeValuedLogic must not be NULL for {}",
          name);
    } catch (...) {
      return std::make_shared<exec::AlwaysFailingVectorFunction>(
          std::current_exception());
    }
    threeValuedLogic = flag->as<ConstantVector<bool>>()->valueAt(0);
  }
  // True if a predicate result is true. Otherwise, an element error is raised,
  // or NULL if a predicate result is NULL and threeValuedLogic is true, or
  // else false.
  return std::make_shared<ArrayMatchFunction<
      /*initialValue=*/false,
      /*earlyReturn=*/true>>(threeValuedLogic);
}

} // namespace facebook::velox::functions::sparksql
