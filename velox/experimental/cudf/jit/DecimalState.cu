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
#include "velox/experimental/cudf/jit/DecimalState.cuh"

namespace facebook::velox::cudf_velox {

// cuDF ABI exports.
#define VELOX_STATE_ROW(Functor, ...)                  \
  VELOX_CUDF_EXPORT_VOID(                              \
      VELOX_CUDF_MANGLE(velox_##Functor, __VA_ARGS__), \
      (cudf::size_type row, void* context),            \
      (*static_cast<Functor<__VA_ARGS__> const*>(context))(row))

#define VELOX_VALID_STATE_ROW(Functor, ...)                             \
  VELOX_CUDF_EXPORT_VALUE(                                              \
      VELOX_CUDF_MANGLE(velox_##Functor, __VA_ARGS__),                  \
      (bool* valid, cudf::size_type row, void* context),                \
      *valid,                                                           \
      processValidatedState(                                            \
          *static_cast<ValidatedStateRow<Functor<__VA_ARGS__>> const*>( \
              context),                                                 \
          row))

VELOX_STATE_ROW(FillOffsetsFunctor, int32_t)
VELOX_STATE_ROW(FillOffsetsFunctor, int64_t)

VELOX_VALID_STATE_ROW(AvgRoundFunctor, int64_t)
VELOX_VALID_STATE_ROW(AvgRoundFunctor, __int128_t)

VELOX_VALID_STATE_ROW(PackStateFunctor, int64_t, int32_t)
VELOX_VALID_STATE_ROW(PackStateFunctor, int64_t, int64_t)
VELOX_VALID_STATE_ROW(PackStateFunctor, __int128_t, int32_t)
VELOX_VALID_STATE_ROW(PackStateFunctor, __int128_t, int64_t)

#undef VELOX_STATE_ROW
#undef VELOX_VALID_STATE_ROW

VELOX_CUDF_EXPORT_STATUS(
    velox_unpack_state,
    (cudf::size_type row, void* context),
    (*static_cast<UnpackStateFunctor const*>(context))(row))

} // namespace facebook::velox::cudf_velox
