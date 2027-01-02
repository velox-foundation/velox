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

#include "velox/experimental/cudf/CudfNoDefaults.h"
#include "velox/experimental/cudf/exec/DecimalAggregationDevice.h"
#include "velox/experimental/cudf/jit/DecimalState.cuh"
#include "velox/experimental/cudf/jit/Fragments.h"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/evaluation_error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_scalar.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda/memory_resource>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda_runtime.h>

#include <concepts>
#include <cstdint>
#include <type_traits>

namespace facebook::velox::cudf_velox {
namespace {

// Widens and rescales raw DECIMAL64 values into sum/count pairs, reduces them,
// then splits the result into output columns. A null input contributes zero to
// both sum and count.
struct DecimalSumCount {
  __int128_t sum;
  int64_t count;
};

struct Decimal64ToSumCount {
  int64_t const* values;
  cudf::bitmask_type const* nullMask;
  cudf::size_type offset;
  numeric::scale_type inputScale;
  numeric::scale_type outputScale;

  __device__ DecimalSumCount operator()(cudf::size_type idx) const {
    if (nullMask && !cudf::bit_is_set(nullMask, idx + offset)) {
      return {0, 0};
    }
    auto value = numeric::decimal128{numeric::scaled_integer<__int128_t>{
        static_cast<__int128_t>(values[idx]), inputScale}};
    return {value.rescaled(outputScale).value(), 1};
  }
};

struct AddDecimalSumCount {
  __device__ DecimalSumCount
  operator()(DecimalSumCount lhs, DecimalSumCount rhs) const {
    return {lhs.sum + rhs.sum, lhs.count + rhs.count};
  }
};

struct SplitDecimalSumCount {
  __device__ cuda::std::tuple<__int128_t, int64_t> operator()(
      DecimalSumCount result) const {
    return {result.sum, result.count};
  }
};

template <typename BuildOp>
void launchDeviceFor(
    cudf::size_type size,
    BuildOp buildOp,
    cuda::stream_ref stream) {
  if (size == 0)
    return;
  auto op = buildOp();
  jit::runRows(
      jit::getUdf<"decimal_state">(jit::symbol(op)),
      op,
      size,
      stream,
      tempMrs());
}

} // namespace

namespace detail {

void reduceDecimal64SumCount(
    cudf::column_view input,
    cudf::mutable_column_view sum,
    cudf::mutable_column_view count,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  CUDF_EXPECTS(
      input.type().id() == cudf::type_id::DECIMAL64,
      "Direct decimal reduction requires DECIMAL64 input");
  CUDF_EXPECTS(
      sum.type().id() == cudf::type_id::DECIMAL128 && sum.size() == 1,
      "Direct decimal reduction requires one DECIMAL128 sum output");
  CUDF_EXPECTS(
      count.type().id() == cudf::type_id::INT64 && count.size() == 1,
      "Direct decimal reduction requires one INT64 count output");

  auto indices = cuda::counting_iterator<cudf::size_type>{0};
  auto transform = Decimal64ToSumCount{
      input.data<int64_t>(),
      input.nullable() ? input.null_mask() : nullptr,
      input.offset(),
      numeric::scale_type{input.type().scale()},
      numeric::scale_type{sum.type().scale()}};
  auto output = cuda::transform_output_iterator{
      cuda::make_zip_iterator(sum.data<__int128_t>(), count.data<int64_t>()),
      SplitDecimalSumCount{}};
  size_t tempStorageBytes = 0;
  CUDF_CUDA_TRY(
      cub::DeviceReduce::TransformReduce(
          nullptr,
          tempStorageBytes,
          indices,
          output,
          input.size(),
          AddDecimalSumCount{},
          transform,
          DecimalSumCount{0, 0},
          stream.get()));
  auto tempStorage = rmm::device_buffer(tempStorageBytes, stream, mr);
  CUDF_CUDA_TRY(
      cub::DeviceReduce::TransformReduce(
          tempStorage.data(),
          tempStorageBytes,
          indices,
          output,
          input.size(),
          AddDecimalSumCount{},
          transform,
          DecimalSumCount{0, 0},
          stream.get()));
}

template <typename T>
concept OffsetStorageType =
    std::same_as<T, int32_t> || std::same_as<T, int64_t>;

template <typename T>
concept DecimalSumStorageType =
    std::same_as<T, int64_t> || std::same_as<T, __int128_t>;

template <typename SumT, typename OffsetT>
concept ValidDecimalPackStorageTypes =
    DecimalSumStorageType<SumT> && OffsetStorageType<OffsetT>;

struct fillOffsetsForDecimalSumStateKernel {
  cudf::mutable_column_view offsetsView;
  cudf::size_type numRows;
  cuda::stream_ref stream;

  template <typename OffsetT>
    requires OffsetStorageType<OffsetT>
  void operator()() const {
    launchDeviceFor(
        numRows + 1,
        [&] {
          return FillOffsetsFunctor<OffsetT>{cuda::std::span<OffsetT>{
              offsetsView.data<OffsetT>(), static_cast<size_t>(numRows) + 1}};
        },
        stream);
  }

  template <typename OffsetT>
    requires(!OffsetStorageType<OffsetT>)
  void operator()() const {
    CUDF_FAIL("Invalid offset type for decimal sum state");
  }
};

struct averageRoundDecimalSumKernel {
  cudf::column_view sumCol;
  const int64_t* counts;
  StateValidPredicate valid;
  std::unique_ptr<cudf::table>* result;
  cudf::mutable_column_view outView;
  cudf::size_type numRows;
  cuda::stream_ref stream;

  template <typename SumT>
    requires DecimalSumStorageType<SumT>
  void operator()() const {
    auto const n = static_cast<size_t>(numRows);
    auto operation = AvgRoundFunctor<SumT>{
        cuda::std::span<const SumT>{sumCol.data<SumT>(), n},
        cuda::std::span<const int64_t>{counts, n},
        cuda::std::span<SumT>{outView.data<SumT>(), n}};
    *result = jit::runRows(
        jit::getUdf<"decimal_state">(jit::symbol(operation)),
        ValidatedStateRow<decltype(operation)>{operation, valid},
        numRows,
        stream,
        tempMrs(),
        cudf::type_id::BOOL8);
  }

  template <typename SumT>
    requires(!DecimalSumStorageType<SumT>)
  void operator()() const {
    CUDF_FAIL("Invalid sum type for decimal average");
  }
};

struct packDecimalSumStateKernel {
  cudf::column_view sumCol;
  const int64_t* counts;
  StateValidPredicate valid;
  std::unique_ptr<cudf::table>* result;
  cudf::column_view offsetsView;
  uint8_t* chars;
  cudf::size_type numRows;
  cuda::stream_ref stream;

  template <typename SumT, typename OffsetT>
    requires ValidDecimalPackStorageTypes<SumT, OffsetT>
  void operator()() const {
    auto const n = static_cast<size_t>(numRows);
    auto const sums = sumCol.data<SumT>();
    auto operation = PackStateFunctor<SumT, OffsetT>{
        cuda::std::span<const SumT>{sums, n},
        cuda::std::span<const int64_t>{counts, n},
        cuda::std::span<const OffsetT>{offsetsView.data<OffsetT>(), n},
        chars};
    *result = jit::runRows(
        jit::getUdf<"decimal_state">(jit::symbol(operation)),
        ValidatedStateRow<decltype(operation)>{operation, valid},
        numRows,
        stream,
        tempMrs(),
        cudf::type_id::BOOL8);
  }

  template <typename SumT, typename OffsetT>
    requires(!ValidDecimalPackStorageTypes<SumT, OffsetT>)
  void operator()() const {
    CUDF_FAIL("Invalid types for decimal sum state pack");
  }
};

void fillOffsetsForDecimalSumState(
    cudf::type_id offsetType,
    cudf::mutable_column_view offsetsView,
    cudf::size_type numRows,
    cuda::stream_ref stream) {
  cudf::type_dispatcher(
      cudf::data_type{offsetType},
      fillOffsetsForDecimalSumStateKernel{offsetsView, numRows, stream});
}

bool unpackDecimalSumState(
    cudf::column_view stateCol,
    cudf::mutable_column_view sumView,
    cudf::mutable_column_view countView,
    cuda::stream_ref stream) {
  auto const numRows = stateCol.size();
  auto const n = static_cast<size_t>(numRows);
  auto stateDeviceView =
      cudf::column_device_view::create(stateCol, stream, tempMrs());
  try {
    jit::runRows(
        jit::getUdf<"decimal_state">("velox_unpack_state"),
        UnpackStateFunctor{
            .state = *stateDeviceView,
            .sums = cuda::std::span<__int128_t>{sumView.data<__int128_t>(), n},
            .counts = cuda::std::span<int64_t>{countView.data<int64_t>(), n}},
        numRows,
        stream,
        tempMrs());
  } catch (cudf::evaluation_error const& error) {
    jit::fromCudfException(error, {Status::kInvalidState});
    return false;
  }
  return true;
}

std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type>
averageRoundDecimalSum(
    cudf::type_id sumType,
    cudf::column_view sumCol,
    cudf::column_view countCol,
    cudf::mutable_column_view outView,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  auto sumDevice = cudf::column_device_view::create(sumCol, stream, tempMrs());
  auto countDevice =
      cudf::column_device_view::create(countCol, stream, tempMrs());
  StateValidPredicate valid{*sumDevice, *countDevice};
  std::unique_ptr<cudf::table> result;

  cudf::type_dispatcher<cudf::dispatch_storage_type>(
      cudf::data_type{sumType},
      averageRoundDecimalSumKernel{
          sumCol,
          countCol.data<int64_t>(),
          valid,
          &result,
          outView,
          numRows,
          stream});
  auto [mask, nullCount] =
      cudf::bools_to_mask(result->view().column(0), stream, withTempMr(mr));
  return {std::move(*mask), nullCount};
}

std::pair<cuda::device_buffer<cudf::bitmask_type>, cudf::size_type>
packDecimalSumState(
    cudf::type_id sumType,
    cudf::type_id offsetType,
    cudf::column_view sumCol,
    cudf::column_view countCol,
    cudf::column_view offsetsView,
    uint8_t* chars,
    cudf::size_type numRows,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  auto sumDevice = cudf::column_device_view::create(sumCol, stream, tempMrs());
  auto countDevice =
      cudf::column_device_view::create(countCol, stream, tempMrs());
  StateValidPredicate valid{*sumDevice, *countDevice};
  std::unique_ptr<cudf::table> result;

  cudf::double_type_dispatcher<cudf::dispatch_storage_type>(
      cudf::data_type{sumType},
      cudf::data_type{offsetType},
      packDecimalSumStateKernel{
          sumCol,
          countCol.data<int64_t>(),
          valid,
          &result,
          offsetsView,
          chars,
          numRows,
          stream});
  auto [mask, nullCount] =
      cudf::bools_to_mask(result->view().column(0), stream, withTempMr(mr));
  return {std::move(*mask), nullCount};
}

} // namespace detail
} // namespace facebook::velox::cudf_velox
