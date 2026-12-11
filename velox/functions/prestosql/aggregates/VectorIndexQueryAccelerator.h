/*
 * Copyright (c) Meta Platforms, Inc. and its affiliates.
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

#include "velox/common/vectorindex/LocalVectorIndexAccelerator.h"
#include "velox/exec/Driver.h"
#include "velox/exec/Task.h"

namespace facebook::velox::aggregate::prestosql {

// Returns the accelerator of the query whose driver runs on this thread, or
// null if it has none.
inline std::shared_ptr<const common::vectorindex::LocalVectorIndexAccelerator>
queryAccelerator() {
  using common::vectorindex::LocalVectorIndexAccelerator;
  const auto* context = exec::driverThreadContext();
  if (context == nullptr) {
    return nullptr;
  }
  return context->driverCtx()
      ->task->queryCtx()
      ->registry<LocalVectorIndexAccelerator>(
          LocalVectorIndexAccelerator::kRegistryKey);
}

} // namespace facebook::velox::aggregate::prestosql
