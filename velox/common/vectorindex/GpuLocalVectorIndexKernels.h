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

#include <cstdint>

#include <cuda_runtime_api.h>

namespace facebook::velox::common::vectorindex {

// Converts dense positions or cuVS padding to Velox index IDs in place.
void translateSearchLabels(
    int64_t* labels,
    const float* scores,
    int64_t size,
    const int64_t* idMap,
    int64_t indexSize,
    bool translatePadding,
    float paddingScore,
    cudaStream_t stream);

} // namespace facebook::velox::common::vectorindex
