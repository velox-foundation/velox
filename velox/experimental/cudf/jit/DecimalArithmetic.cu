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
#include "velox/experimental/cudf/jit/DecimalArithmetic.cuh"

namespace facebook::velox::cudf_velox {

// cuDF ABI exports.
#define VELOX_DECIMAL_DIVIDE_UDF(L, R, O)               \
  VELOX_CUDF_EXPORT_STATUS(                             \
      VELOX_CUDF_MANGLE(velox_decimal_divide, L, R, O), \
      (DivideArgument<L> lhs,                           \
       DivideArgument<R> rhs,                           \
       numeric::decimal128 factor,                      \
       cudf::size_type row,                             \
       void* output,                                    \
       void* mask,                                      \
       int32_t maskOffset),                             \
      divideTypedValues<O>(                             \
          divideValue<L>(lhs),                          \
          divideValue<R>(rhs),                          \
          factor.value(),                               \
          row,                                          \
          static_cast<O*>(output),                      \
          static_cast<cudf::bitmask_type const*>(mask), \
          maskOffset))

VELOX_DECIMAL_DIVIDE_UDF(int64_t, int64_t, int64_t)
VELOX_DECIMAL_DIVIDE_UDF(int64_t, int64_t, __int128_t)
VELOX_DECIMAL_DIVIDE_UDF(__int128_t, __int128_t, __int128_t)
VELOX_DECIMAL_DIVIDE_UDF(__int128_t, int64_t, int64_t)
VELOX_DECIMAL_DIVIDE_UDF(__int128_t, int64_t, __int128_t)
VELOX_DECIMAL_DIVIDE_UDF(int64_t, __int128_t, int64_t)
VELOX_DECIMAL_DIVIDE_UDF(int64_t, __int128_t, __int128_t)

#undef VELOX_DECIMAL_DIVIDE_UDF

#define VELOX_DECIMAL_ROW_UDF(Functor, L, R, O)    \
  VELOX_CUDF_EXPORT_STATUS(                        \
      VELOX_CUDF_MANGLE(velox_##Functor, L, R, O), \
      (cudf::size_type row, void* context),        \
      evaluateDecimalRow(*static_cast<Functor<L, R, O> const*>(context), row))

#define VELOX_DECIMAL_ROW_OUTPUTS(Functor, L, R) \
  VELOX_DECIMAL_ROW_UDF(Functor, L, R, int64_t)  \
  VELOX_DECIMAL_ROW_UDF(Functor, L, R, __int128_t)

#define VELOX_DECIMAL_ROW_WIDTHS(Functor)                 \
  VELOX_DECIMAL_ROW_OUTPUTS(Functor, int64_t, int64_t)    \
  VELOX_DECIMAL_ROW_OUTPUTS(Functor, int64_t, __int128_t) \
  VELOX_DECIMAL_ROW_OUTPUTS(Functor, __int128_t, int64_t) \
  VELOX_DECIMAL_ROW_OUTPUTS(Functor, __int128_t, __int128_t)

VELOX_DECIMAL_ROW_WIDTHS(DecimalBinaryColColFunctor)
VELOX_DECIMAL_ROW_WIDTHS(DecimalBinaryLhsScalarFunctor)
VELOX_DECIMAL_ROW_WIDTHS(DecimalBinaryRhsScalarFunctor)

#undef VELOX_DECIMAL_ROW_WIDTHS
#undef VELOX_DECIMAL_ROW_OUTPUTS
#undef VELOX_DECIMAL_ROW_UDF

} // namespace facebook::velox::cudf_velox
