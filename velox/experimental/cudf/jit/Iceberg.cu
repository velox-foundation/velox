/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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
#include "velox/experimental/cudf/jit/Iceberg.cuh"

namespace facebook::velox::cudf_velox::connector::hive::iceberg {

// cuDF ABI exports.
#define VELOX_DELETE_ROW(symbol, Predicate) \
  VELOX_CUDF_EXPORT_VOID(                   \
      symbol,                               \
      (cudf::size_type row, void* data),    \
      applyDeleteRow(                       \
          *static_cast<DeleteContext<Predicate> const*>(data), row))

VELOX_DELETE_ROW(velox_apply_bitmap, IsDeletedRow)
VELOX_DELETE_ROW(velox_scatter_dv_matches, Scatter32BitDVMatches)

#undef VELOX_DELETE_ROW

} // namespace facebook::velox::cudf_velox::connector::hive::iceberg
