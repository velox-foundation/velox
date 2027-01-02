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
#pragma once

#include "velox_cudf_fragments.hpp"

#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>

#include <rmm/device_scalar.hpp>

#include <memory>
#include <string_view>
#include <vector>

namespace facebook::velox::cudf_velox::jit {

// The descriptor and rtcx-owned bytes outlive cuDF's borrowed fragment span.
template <velox_cudf_fragments::tag_t Fragment>
cudf::transform_udf getUdf(std::string_view symbol) {
  static const cudf::lto_fragment fatbin{
      cudf::lto_binary_type::FATBIN, velox_cudf_fragments::get<Fragment>()};
  return {.symbol = symbol, .fragments = {&fatbin, 1}};
}

// Caller-owned buffers must outlive execution; the context is freed afterward
// on the same stream.
template <typename Context>
std::unique_ptr<cudf::table> runRows(
    const cudf::transform_udf& udf,
    Context context,
    cudf::size_type rows,
    cuda::stream_ref stream,
    cudf::memory_resources mr,
    cudf::type_id output = cudf::type_id::EMPTY) {
  rmm::device_scalar<Context> deviceContext(
      context, stream, mr.get_temporary_mr());
  const cudf::transform_input inputs[] = {
      cudf::row_index{}, cudf::user_data{deviceContext.data()}};
  std::vector<cudf::transform_output> outputs;
  if (output != cudf::type_id::EMPTY) {
    outputs.push_back(
        {cudf::data_type{output}, cudf::output_nullability::ALL_VALID});
  }
  return cudf::transform(udf, inputs, outputs, {}, rows, stream, mr);
}

} // namespace facebook::velox::cudf_velox::jit
