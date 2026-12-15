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

namespace facebook::velox::fb_dpp {

/// Registers Wave implementations of the DPP functions of the IG ROO
/// preprocessing dataframe (koski df4ai, koski core and torcharrow functions)
/// under their DPP names: array_multiply, array_cast_to_float, concat_array,
/// array_length, cardinality_int, array_repeat, make_array, cast_to_bigint,
/// cast_to_double, torcharrow_not, torcharrow_floordiv, torcharrow_floormod
/// and log_id_list_feature_to_scuba (returns its id list; the Scuba logging is
/// dropped). Each gives the results of its host implementation, which must be
/// registered with Velox for the expressions to compile. The array functions
/// that Presto has are in Wave under their Presto names (cardinality, concat,
/// repeat, array_constructor); the DPP names here use their device code.
/// Idempotent.
void registerDppWaveFunctions();

} // namespace facebook::velox::fb_dpp
