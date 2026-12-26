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
#include "velox/exec/ParDo.h"

#include <folly/Synchronized.h>
#include <folly/container/F14Map.h>

namespace facebook::velox::exec {
namespace {

using ParDoRegistry =
    folly::F14FastMap<std::string, std::shared_ptr<const ParDoFunctionEntry>>;

folly::Synchronized<ParDoRegistry>& parDoRegistry() {
  static folly::Synchronized<ParDoRegistry> registry;
  return registry;
}

} // namespace

void registerParDoFunction(const std::string& name, ParDoFunctionEntry entry) {
  VELOX_CHECK_NOT_NULL(entry.outputTypes);
  VELOX_CHECK_NOT_NULL(entry.makeOperator);
  parDoRegistry().wlock()->insert_or_assign(
      name, std::make_shared<const ParDoFunctionEntry>(std::move(entry)));
}

std::shared_ptr<const ParDoFunctionEntry> getParDoFunction(
    const std::string& name) {
  auto registry = parDoRegistry().rlock();
  const auto it = registry->find(name);
  return it == registry->end() ? nullptr : it->second;
}

namespace detail {

void acquireStringBuffers(BaseVector* vector, const BaseVector* source) {
  if (auto* flat = vector->asFlatVector<StringView>()) {
    flat->acquireSharedStringBuffersRecursive(source);
  } else if (auto* array = vector->as<ArrayVector>()) {
    acquireStringBuffers(array->elements().get(), source);
  } else if (auto* map = vector->as<MapVector>()) {
    acquireStringBuffers(map->mapKeys().get(), source);
    acquireStringBuffers(map->mapValues().get(), source);
  } else if (auto* row = vector->as<RowVector>()) {
    for (const auto& child : row->children()) {
      if (child != nullptr) {
        acquireStringBuffers(child.get(), source);
      }
    }
  }
}

} // namespace detail

} // namespace facebook::velox::exec
