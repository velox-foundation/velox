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

#include "velox/experimental/cudf/CudfConfig.h"
#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/Exceptions.h"
#include "velox/experimental/cudf/exec/VeloxCudfInterop.h"
#include "velox/experimental/cudf/expression/AstUtils.h"
#include "velox/experimental/cudf/expression/prestosql/UnixtimeFunctions.h"
#include "velox/experimental/cudf/jit/Fragments.h"

#include "velox/common/base/Exceptions.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <array>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace facebook::velox::cudf_velox::prestosql {
namespace {

// A cuDF timestamp unit, with the spelling cudf.timestamp_unit takes for it.
struct TimestampUnit {
  cudf::type_id type;
  int64_t ticksPerSecond;
  std::string_view name;
};

constexpr std::array<TimestampUnit, 4> kTimestampUnits{{
    {cudf::type_id::TIMESTAMP_SECONDS, 1, "s"},
    {cudf::type_id::TIMESTAMP_MILLISECONDS, 1'000, "ms"},
    {cudf::type_id::TIMESTAMP_MICROSECONDS, 1'000'000, "us"},
    {cudf::type_id::TIMESTAMP_NANOSECONDS, 1'000'000'000, "ns"},
}};

// Position of a cuDF timestamp type in kTimestampUnits.
size_t unitIndex(cudf::data_type type) {
  const auto unit =
      std::ranges::find(kTimestampUnits, type.id(), &TimestampUnit::type);
  VELOX_CHECK(
      unit != kTimestampUnits.end(),
      "Unsupported cuDF timestamp type: {}",
      static_cast<int32_t>(type.id()));
  return std::ranges::distance(kTimestampUnits.begin(), unit);
}

std::unique_ptr<cudf::numeric_scalar<int64_t>> makeTicksPerSecondScalar(
    int64_t ticksPerSecond) {
  return std::unique_ptr<cudf::numeric_scalar<int64_t>>(
      static_cast<cudf::numeric_scalar<int64_t>*>(
          makeScalarFromValue<int64_t>(BIGINT(), ticksPerSecond, false)
              .release()));
}

// Runs a CUDA UDF of the form f(out, value, ticksPerSecond) over one column,
// with the tick count of one second broadcast as the second argument.
std::unique_ptr<cudf::column> transformWithTicksPerSecond(
    const cudf::transform_udf& udf,
    cudf::column_view input,
    const cudf::numeric_scalar<int64_t>& ticksPerSecond,
    cudf::data_type outputType,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  const cudf::column_view ticksPerSecondView{
      cudf::data_type{cudf::type_id::INT64},
      /*size=*/1,
      ticksPerSecond.data(),
      /*null_mask=*/nullptr,
      /*null_count=*/0};
  const cudf::transform_input transformInputs[] = {
      input,
      cudf::scalar_column_view(ticksPerSecondView),
  };
  const cudf::transform_output transformOutputs[] = {{
      outputType,
      cudf::output_nullability::PRESERVE,
  }};
  auto transformed = cudf::transform(
      udf,
      transformInputs,
      transformOutputs,
      {},
      std::nullopt,
      stream,
      withTempMr(mr));
  return std::move(transformed->release().front());
}

} // namespace

bool FromUnixtimeFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 1 || !expr->type()->isTimestamp()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  return !input->isConstantKind() && input->type()->isDouble();
}

FromUnixtimeFunction::FromUnixtimeFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "from_unixtime expression cannot be evaluated by "
      "prestosql::FromUnixtimeFunction");
  timestampType_ = veloxToCudfDataType(expr->type());
  ticksPerSecond_ = makeTicksPerSecondScalar(
      kTimestampUnits[unitIndex(timestampType_)].ticksPerSecond);
}

ColumnOrView FromUnixtimeFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) const {
  std::unique_ptr<cudf::column> ticks;
  try {
    ticks = transformWithTicksPerSecond(
        jit::getUdf<"temporal">("velox_from_unixtime"),
        asView(inputColumns[0]),
        *ticksPerSecond_,
        cudf::data_type{cudf::type_id::INT64},
        stream,
        mr);
  } catch (const cudf::evaluation_error& error) {
    translateCudfException(
        error,
        {{Status::kOverflow,
          fmt::format(
              "from_unixtime result is out of range for the cuDF timestamp unit "
              "set by {}: {}",
              CudfConfig::kCudfTimestampUnit,
              kTimestampUnits[unitIndex(timestampType_)].name)}});
  }
  // The kernel writes the ticks of timestampType_, so the timestamp column
  // takes over the INT64 buffers as they are.
  const auto numRows = ticks->size();
  const auto nullCount = ticks->null_count();
  auto contents = ticks->release();
  return std::make_unique<cudf::column>(
      timestampType_,
      numRows,
      std::move(*contents.data),
      std::move(*contents.null_mask),
      nullCount);
}

bool ToUnixtimeFunction::canEvaluate(const core::TypedExprPtr& expr) {
  if (expr->inputs().size() != 1 || !expr->type()->isDouble()) {
    return false;
  }
  const auto& input = expr->inputs()[0];
  return !input->isConstantKind() && input->type()->isTimestamp();
}

ToUnixtimeFunction::ToUnixtimeFunction(
    const core::TypedExprPtr& expr,
    memory::MemoryPool* /*pool*/) {
  VELOX_CHECK(
      canEvaluate(expr),
      "to_unixtime expression cannot be evaluated by "
      "prestosql::ToUnixtimeFunction");
  for (size_t unit = 0; unit < kTimestampUnits.size(); ++unit) {
    ticksPerSecond_[unit] =
        makeTicksPerSecondScalar(kTimestampUnits[unit].ticksPerSecond);
  }
}

ColumnOrView ToUnixtimeFunction::eval(
    std::vector<ColumnOrView>& inputColumns,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) const {
  const auto input = asView(inputColumns[0]);
  // A timestamp column that a reader produced can carry a unit other than the
  // configured one, so the tick count of a second follows the column.
  return transformWithTicksPerSecond(
      jit::getUdf<"temporal">("velox_to_unixtime"),
      cudf::bit_cast(input, cudf::data_type{cudf::type_id::INT64}),
      *ticksPerSecond_[unitIndex(input.type())],
      cudf::data_type{cudf::type_id::FLOAT64},
      stream,
      mr);
}

} // namespace facebook::velox::cudf_velox::prestosql
