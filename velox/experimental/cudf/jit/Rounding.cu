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
#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include "velox/functions/prestosql/ArithmeticImpl.h"

namespace facebook::velox::cudf_velox {

// cuDF ABI exports.

VELOX_CUDF_EXPORT_VALUE(
    velox_round_double,
    (double* out, double number, int decimals, double factor),
    *out,
    facebook::velox::functions::round(number, decimals, factor))

} // namespace facebook::velox::cudf_velox
