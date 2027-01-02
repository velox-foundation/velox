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
#include "velox/experimental/cudf/jit/Temporal.cuh"

namespace facebook::velox::cudf_velox {

// cuDF ABI exports.
#define VELOX_YEAR_UDF(T)                 \
  VELOX_CUDF_EXPORT_VALUE(                \
      VELOX_CUDF_MANGLE(velox_year, T),   \
      (int32_t* year, cudf::T timestamp), \
      *year,                              \
      extractYear(timestamp))

VELOX_YEAR_UDF(timestamp_D)
VELOX_YEAR_UDF(timestamp_s)
VELOX_YEAR_UDF(timestamp_ms)
VELOX_YEAR_UDF(timestamp_us)
VELOX_YEAR_UDF(timestamp_ns)

#undef VELOX_YEAR_UDF

VELOX_CUDF_EXPORT_STATUS(
    velox_from_unixtime,
    (int64_t* out, double unixtime, int64_t ticksPerSecond),
    fromUnixtime(*out, unixtime, ticksPerSecond))

VELOX_CUDF_EXPORT_VALUE(
    velox_to_unixtime,
    (double* out, int64_t ticks, int64_t ticksPerSecond),
    *out,
    toUnixtime(ticks, ticksPerSecond))

} // namespace facebook::velox::cudf_velox
