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
#include "velox/experimental/cudf/jit/Casts.cuh"

namespace facebook::velox::cudf_velox {

// cuDF ABI exports.
#define VELOX_INTEGRAL_UDF(T)                        \
  VELOX_CUDF_EXPORT_VALUE(                           \
      VELOX_CUDF_MANGLE(velox_presto_integral, T),   \
      (T * value, bool* valid, cudf::string_view s), \
      *valid,                                        \
      parseIntegral(*value, s))

VELOX_INTEGRAL_UDF(int8_t)
VELOX_INTEGRAL_UDF(int16_t)
VELOX_INTEGRAL_UDF(int32_t)
VELOX_INTEGRAL_UDF(int64_t)

#undef VELOX_INTEGRAL_UDF

VELOX_CUDF_EXPORT_VALUE(
    velox_presto_boolean,
    (bool* value, bool* valid, cudf::string_view s),
    *valid,
    parseBoolean(*value, s))

#define VELOX_FLOATING_UDF(T, token)                     \
  VELOX_CUDF_EXPORT_VALUE(                               \
      VELOX_CUDF_MANGLE(velox_presto_floating, token),   \
      (T * value, bool* valid, cudf::string_view input), \
      *valid,                                            \
      parseFloating(*value, input))

VELOX_FLOATING_UDF(float, float32_t)
VELOX_FLOATING_UDF(double, float64_t)

#undef VELOX_FLOATING_UDF

} // namespace facebook::velox::cudf_velox
