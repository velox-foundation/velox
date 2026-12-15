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

#include <vector>

#include "velox/experimental/wave/vector/WaveVector.h"
#include "velox/vector/ComplexVector.h"

namespace facebook::velox::fb_dpp {

/// Returns a Wave vector with the rows of 'vector' in buffers from 'arena',
/// laid out like the result of a Wave scan: null flags after the values,
/// offsets and sizes for arrays and maps, and struct fields indexed by the
/// rows of the struct. Dictionary and constant encodings are resolved. The
/// child of an array or map holds all elements of its base vector, so it has
/// the natural length of the base elements, e.g. more than the arrays refer
/// to when 'vector' is a slice. The arena may be of device, unified or host
/// memory. The scalars are BIGINT, INTEGER, REAL or DOUBLE.
wave::WaveVectorPtr veloxToWave(const VectorPtr& vector, wave::GpuArena& arena);

/// Returns a Wave vector for each child of 'input'.
std::vector<wave::WaveVectorPtr> veloxToWave(
    const RowVectorPtr& input,
    wave::GpuArena& arena);

/// Returns the vectors of 'vectors' as raw pointers, for
/// NaturalBatchEncoder::encode().
std::vector<wave::WaveVector*> rawPointers(
    const std::vector<wave::WaveVectorPtr>& vectors);

} // namespace facebook::velox::fb_dpp
