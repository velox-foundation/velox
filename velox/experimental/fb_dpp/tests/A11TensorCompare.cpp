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

#include "velox/experimental/fb_dpp/tests/A11TensorCompare.h"

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "velox/common/base/Exceptions.h"

namespace facebook::velox::fb_dpp {

void expectSameTensor(const at::Tensor& expected, const at::Tensor& actual) {
  ASSERT_EQ(expected.scalar_type(), actual.scalar_type());
  ASSERT_EQ(expected.sizes(), actual.sizes());
  const auto expectedHost = expected.cpu();
  const auto actualHost = actual.cpu();
  EXPECT_TRUE(at::equal(expectedHost, actualHost))
      << "expected " << expectedHost << "\nactual " << actualHost;
}

void expectSameTensor(
    const a11::TensorBase& expected,
    const a11::TensorBase& actual) {
  if (const auto* keyed =
          dynamic_cast<const a11::KeyedJaggedTensor*>(&expected)) {
    const auto* other = dynamic_cast<const a11::KeyedJaggedTensor*>(&actual);
    ASSERT_NE(other, nullptr) << actual.toString();
    EXPECT_EQ(keyed->keys(), other->keys());
    expectSameTensor(keyed->lengths(), other->lengths());
    expectSameTensor(*keyed->values(), *other->values());
    return;
  }
  if (const auto* jagged = dynamic_cast<const a11::JaggedTensor*>(&expected)) {
    const auto* other = dynamic_cast<const a11::JaggedTensor*>(&actual);
    ASSERT_NE(other, nullptr) << actual.toString();
    EXPECT_EQ(jagged->repr(), other->repr());
    expectSameTensor(jagged->boundaries(), other->boundaries());
    expectSameTensor(*jagged->values(), *other->values());
    return;
  }
  if (const auto* masked =
          dynamic_cast<const a11::DenseMaskedTensor*>(&expected)) {
    const auto* other = dynamic_cast<const a11::DenseMaskedTensor*>(&actual);
    ASSERT_NE(other, nullptr) << actual.toString();
    expectSameTensor(masked->tensor(), other->tensor());
    expectSameTensor(masked->mask(), other->mask());
    return;
  }
  if (const auto* weighted =
          dynamic_cast<const a11::DenseWeightedTensor*>(&expected)) {
    const auto* other = dynamic_cast<const a11::DenseWeightedTensor*>(&actual);
    ASSERT_NE(other, nullptr) << actual.toString();
    expectSameTensor(weighted->tensor(), other->tensor());
    expectSameTensor(weighted->weights(), other->weights());
    return;
  }
  const auto* dense = dynamic_cast<const a11::DenseTensor*>(&expected);
  ASSERT_NE(dense, nullptr) << "Unsupported a11 tensor " << expected.toString();
  const auto* other = dynamic_cast<const a11::DenseTensor*>(&actual);
  ASSERT_NE(other, nullptr) << actual.toString();
  expectSameTensor(dense->tensor(), other->tensor());
}

c10::Device tensorDevice(const a11::TensorBase& tensor) {
  if (const auto* keyed =
          dynamic_cast<const a11::KeyedJaggedTensor*>(&tensor)) {
    return tensorDevice(*keyed->values());
  }
  if (const auto* jagged = dynamic_cast<const a11::JaggedTensor*>(&tensor)) {
    return tensorDevice(*jagged->values());
  }
  if (const auto* masked =
          dynamic_cast<const a11::DenseMaskedTensor*>(&tensor)) {
    return masked->tensor().device();
  }
  if (const auto* weighted =
          dynamic_cast<const a11::DenseWeightedTensor*>(&tensor)) {
    return weighted->tensor().device();
  }
  const auto* dense = dynamic_cast<const a11::DenseTensor*>(&tensor);
  VELOX_CHECK_NOT_NULL(dense, "Unsupported a11 tensor: {}", tensor.toString());
  return dense->tensor().device();
}

} // namespace facebook::velox::fb_dpp
