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

#include <cudf/table/table.hpp>

namespace facebook::velox::cudf_velox {

/// Selects up to k rows per bigint partition by float score. Returns rows in
/// partition-key and score order for cudf::merge, or nullptr when the input
/// needs the general cuDF path (e.g. nulls, non-finite scores, or too much
/// padding).
std::unique_ptr<cudf::table> trySelectK(
    cudf::table_view input,
    cudf::size_type partitionKey,
    cudf::size_type scoreKey,
    cudf::size_type k,
    bool selectMin,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

} // namespace facebook::velox::cudf_velox
