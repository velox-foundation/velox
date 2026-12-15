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

#include <gtest/gtest.h>

#include "a11/TensorBase.h"

namespace facebook::velox::fb_dpp {

/// Expects equal dtype, sizes and contents. Either tensor may be on the
/// device.
void expectSameTensor(const at::Tensor& expected, const at::Tensor& actual);

/// Expects the same a11 tensor structure (dense, masked, weighted, jagged and
/// keyed jagged) with the same tensors in it.
void expectSameTensor(
    const a11::TensorBase& expected,
    const a11::TensorBase& actual);

/// Returns the device of the values of 'tensor'.
c10::Device tensorDevice(const a11::TensorBase& tensor);

} // namespace facebook::velox::fb_dpp
