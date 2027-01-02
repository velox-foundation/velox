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
#include "velox/experimental/cudf/expression/DecimalExpressionKernelsGpu.h"
#include "velox/experimental/cudf/jit/DecimalArithmetic.cuh"
#include "velox/experimental/cudf/jit/Fragments.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/operators/checked_arithmetic.cuh>
#include <cudf/errc.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/evaluation_error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_scalar.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <concepts>
#include <cstdint>
#include <type_traits>

namespace facebook::velox::cudf_velox {
namespace {

// Present raw storage values at zero offset. The caller's output stencil owns
// row validity, just as it did in the original preallocated-output API.
template <typename T>
cudf::column_view divideStorage(cudf::column_view input) {
  return {
      cudf::data_type{
          std::is_same_v<T, int64_t> ? cudf::type_id::INT64
                                     : cudf::type_id::DECIMAL128},
      input.size(),
      input.data<T>(),
      nullptr,
      0};
}

template <typename Lhs, typename Rhs, typename Out>
Status transformDivision(
    cudf::transform_input lhs,
    cudf::transform_input rhs,
    cudf::mutable_column_view out,
    __int128_t factor,
    cuda::stream_ref stream) {
  if (out.size() == 0)
    return Status::kSuccess;
  int32_t maskOffset = out.offset();
  rmm::device_scalar<__int128_t> deviceFactor(factor, stream, get_temp_mr());
  rmm::device_scalar<int32_t> deviceMaskOffset(
      maskOffset, stream, get_temp_mr());
  const cudf::transform_input inputs[] = {
      lhs,
      rhs,
      cudf::scalar_column_view{cudf::column_view{
          cudf::data_type{cudf::type_id::DECIMAL128},
          1,
          deviceFactor.data(),
          nullptr,
          0}},
      cudf::row_index{},
      cudf::user_data{out.data<Out>()},
      cudf::user_data{const_cast<cudf::bitmask_type*>(out.null_mask())},
      cudf::scalar_column_view{cudf::column_view{
          cudf::data_type{cudf::type_id::INT32},
          1,
          deviceMaskOffset.data(),
          nullptr,
          0}}};
  try {
    cudf::transform(
        jit::getUdf<"decimal_arithmetic">(
            jit::symbol<"velox_decimal_divide", Lhs, Rhs, Out>()),
        inputs,
        {},
        {},
        out.size(),
        stream,
        tempMrs());
  } catch (cudf::evaluation_error const& error) {
    return jit::fromCudfException(
        error, {Status::kDivisionByZero, Status::kOverflow});
  }
  return Status::kSuccess;
}

template <typename BuildOp>
Status launchOverflowChecked(
    cudf::size_type size,
    BuildOp buildOp,
    cuda::stream_ref stream) {
  if (size == 0) {
    return Status::kSuccess;
  }
  auto op = buildOp();
  try {
    jit::runRows(
        jit::getUdf<"decimal_arithmetic">(jit::symbol(op)),
        op,
        size,
        stream,
        tempMrs());
  } catch (cudf::evaluation_error const& error) {
    return jit::fromCudfException(
        error, {Status::kDivisionByZero, Status::kOverflow});
  }
  return Status::kSuccess;
}

} // namespace

namespace detail {

template <typename InT, typename OutT>
concept ValidDecimalDivideStorageTypes =
    (std::same_as<InT, int64_t> &&
     (std::same_as<OutT, int64_t> || std::same_as<OutT, __int128_t>)) ||
    (std::same_as<InT, __int128_t> && std::same_as<OutT, __int128_t>);

struct divideColumnColumnKernel {
  const cudf::column_view& lhs;
  const cudf::column_view& rhs;
  cudf::mutable_column_view out;
  __int128_t rescaleFactor;
  cuda::stream_ref stream;

  template <typename InT, typename OutT>
    requires ValidDecimalDivideStorageTypes<InT, OutT>
  Status operator()() const {
    return transformDivision<InT, InT, OutT>(
        divideStorage<InT>(lhs),
        divideStorage<InT>(rhs),
        out,
        rescaleFactor,
        stream);
  }

  template <typename InT, typename OutT>
    requires(!ValidDecimalDivideStorageTypes<InT, OutT>)
  Status operator()() const {
    CUDF_FAIL("Invalid types for decimal divide");
    return Status::kOverflow;
  }
};

template <bool ScalarOnLeft>
struct divideWithScalarKernel {
  const cudf::column_view& column;
  __int128_t scalarValue;
  cudf::mutable_column_view out;
  __int128_t rescaleFactor;
  cuda::stream_ref stream;

  template <typename InT, typename OutT>
    requires ValidDecimalDivideStorageTypes<InT, OutT>
  Status operator()() const {
    if (out.size() == 0) {
      return Status::kSuccess;
    }
    rmm::device_scalar<__int128_t> scalar(scalarValue, stream, get_temp_mr());
    cudf::scalar_column_view scalarView{cudf::column_view{
        cudf::data_type{cudf::type_id::DECIMAL128},
        1,
        scalar.data(),
        nullptr,
        0}};
    if constexpr (ScalarOnLeft) {
      return transformDivision<__int128_t, InT, OutT>(
          scalarView, divideStorage<InT>(column), out, rescaleFactor, stream);
    } else {
      return transformDivision<InT, __int128_t, OutT>(
          divideStorage<InT>(column), scalarView, out, rescaleFactor, stream);
    }
  }

  template <typename InT, typename OutT>
    requires(!ValidDecimalDivideStorageTypes<InT, OutT>)
  Status operator()() const {
    CUDF_FAIL("Invalid types for decimal divide");
    return Status::kOverflow;
  }
};

using divideColumnScalarKernel = divideWithScalarKernel<false>;
using divideScalarColumnKernel = divideWithScalarKernel<true>;

Status decimalDivideColumnColumn(
    cudf::type_id inType,
    cudf::type_id outType,
    const cudf::column_view& lhs,
    const cudf::column_view& rhs,
    cudf::mutable_column_view out,
    __int128_t rescaleFactor,
    cuda::stream_ref stream) {
  return cudf::double_type_dispatcher<cudf::dispatch_storage_type>(
      cudf::data_type{inType},
      cudf::data_type{outType},
      divideColumnColumnKernel{lhs, rhs, out, rescaleFactor, stream});
}

Status decimalDivideColumnScalar(
    cudf::type_id inType,
    cudf::type_id outType,
    const cudf::column_view& lhs,
    __int128_t rhsValue,
    cudf::mutable_column_view out,
    __int128_t rescaleFactor,
    cuda::stream_ref stream) {
  return cudf::double_type_dispatcher<cudf::dispatch_storage_type>(
      cudf::data_type{inType},
      cudf::data_type{outType},
      divideColumnScalarKernel{lhs, rhsValue, out, rescaleFactor, stream});
}

Status decimalDivideScalarColumn(
    cudf::type_id inType,
    cudf::type_id outType,
    __int128_t lhsValue,
    const cudf::column_view& rhs,
    cudf::mutable_column_view out,
    __int128_t rescaleFactor,
    cuda::stream_ref stream) {
  return cudf::double_type_dispatcher<cudf::dispatch_storage_type>(
      cudf::data_type{inType},
      cudf::data_type{outType},
      divideScalarColumnKernel{rhs, lhsValue, out, rescaleFactor, stream});
}

__int128_t getDecimalScalarValue(
    const cudf::scalar& s,
    cuda::stream_ref stream) {
  if (s.type().id() == cudf::type_id::DECIMAL64) {
    auto const& dec =
        static_cast<cudf::fixed_point_scalar<numeric::decimal64> const&>(s);
    return static_cast<__int128_t>(static_cast<int64_t>(dec.value(stream)));
  }
  auto const& dec =
      static_cast<cudf::fixed_point_scalar<numeric::decimal128> const&>(s);
  return static_cast<__int128_t>(dec.value(stream));
}

} // namespace detail

// ---------------------------------------------------------------------------
// Overflow-checked decimal binary-op kernels (ADD / SUB / MUL / MOD).
// Decimal DIV uses the detail:: kernels above (including division-by-zero);
// this path covers the remaining fixed-point arithmetic. cuDF selects the
// reported error across failing rows.
// ---------------------------------------------------------------------------
namespace {

// The output store narrows the compute type to OutRep behind check_precision,
// which only bounds the value to 10^outPrecision. A precision wider than OutRep
// can hold would therefore truncate silently.

template <typename OutRep>
void checkDecimalOutputPrecision(int32_t outPrecision) {
  CUDF_EXPECTS(
      outPrecision > 0 && outPrecision <= kMaxPrecisionFor<OutRep>,
      "Decimal binop output precision must fit the output storage width");
}

// data<T>() reinterprets column memory without checking T against the runtime
// type, so a kernel instantiated at the wrong width would stride over the
// elements with no diagnostic. The dispatch derives these types from the same
// columns and cannot disagree; this states the contract for callers that
// instantiate the launch directly.
template <typename Rep>
void checkDecimalStorageWidth(cudf::data_type type) {
  CUDF_EXPECTS(
      cudf::size_of(type) == sizeof(Rep),
      "Decimal binop storage width must match its kernel type");
}

template <typename LhsRep, typename RhsRep, typename OutRep>
Status launchDecimalBinaryColColKernel(
    cudf::column_view const& lhs,
    cudf::column_view const& rhs,
    cudf::mutable_column_view out,
    cudf::binary_operator op,
    int32_t outPrecision,
    cuda::stream_ref stream) {
  checkDecimalStorageWidth<LhsRep>(lhs.type());
  checkDecimalStorageWidth<RhsRep>(rhs.type());
  checkDecimalStorageWidth<OutRep>(out.type());
  checkDecimalOutputPrecision<OutRep>(outPrecision);
  auto const lhsScale = numeric::scale_type{lhs.type().scale()};
  auto const rhsScale = numeric::scale_type{rhs.type().scale()};
  auto const outScale = numeric::scale_type{out.type().scale()};
  auto const* nullMask = out.null_mask();
  return launchOverflowChecked(
      lhs.size(),
      [&]() {
        return DecimalBinaryColColFunctor<LhsRep, RhsRep, OutRep>{
            lhs.data<LhsRep>(),
            rhs.data<RhsRep>(),
            out.data<OutRep>(),
            lhsScale,
            rhsScale,
            outScale,
            outPrecision,
            op,
            nullMask};
      },
      stream);
}

template <typename LhsRep, typename RhsRep, typename OutRep>
Status launchDecimalBinaryRhsScalarKernel(
    cudf::column_view const& lhs,
    RhsRep rhsValue,
    numeric::scale_type rhsScale,
    cudf::mutable_column_view out,
    cudf::binary_operator op,
    int32_t outPrecision,
    cuda::stream_ref stream) {
  // rhsValue arrives already decoded at RhsRep, so it needs no width check.
  checkDecimalStorageWidth<LhsRep>(lhs.type());
  checkDecimalStorageWidth<OutRep>(out.type());
  checkDecimalOutputPrecision<OutRep>(outPrecision);
  auto const lhsScale = numeric::scale_type{lhs.type().scale()};
  auto const outScale = numeric::scale_type{out.type().scale()};
  auto const* nullMask = out.null_mask();
  return launchOverflowChecked(
      lhs.size(),
      [&]() {
        return DecimalBinaryRhsScalarFunctor<LhsRep, RhsRep, OutRep>{
            lhs.data<LhsRep>(),
            rhsValue,
            out.data<OutRep>(),
            lhsScale,
            rhsScale,
            outScale,
            outPrecision,
            op,
            nullMask};
      },
      stream);
}

template <typename LhsRep, typename RhsRep, typename OutRep>
Status launchDecimalBinaryLhsScalarKernel(
    LhsRep lhsValue,
    numeric::scale_type lhsScale,
    cudf::column_view const& rhs,
    cudf::mutable_column_view out,
    cudf::binary_operator op,
    int32_t outPrecision,
    cuda::stream_ref stream) {
  // lhsValue arrives already decoded at LhsRep, so it needs no width check.
  checkDecimalStorageWidth<RhsRep>(rhs.type());
  checkDecimalStorageWidth<OutRep>(out.type());
  checkDecimalOutputPrecision<OutRep>(outPrecision);
  auto const rhsScale = numeric::scale_type{rhs.type().scale()};
  auto const outScale = numeric::scale_type{out.type().scale()};
  auto const* nullMask = out.null_mask();
  return launchOverflowChecked(
      rhs.size(),
      [&]() {
        return DecimalBinaryLhsScalarFunctor<LhsRep, RhsRep, OutRep>{
            lhsValue,
            rhs.data<RhsRep>(),
            out.data<OutRep>(),
            lhsScale,
            rhsScale,
            outScale,
            outPrecision,
            op,
            nullMask};
      },
      stream);
}

void validateDecimalBinaryOp(cudf::binary_operator op) {
  CUDF_EXPECTS(
      op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
          op == cudf::binary_operator::MUL || op == cudf::binary_operator::MOD,
      "Unsupported decimal binary operator for overflow-checked execution");
}

template <typename LhsRep, typename RhsRep, typename OutRep>
std::pair<std::unique_ptr<cudf::column>, Status>
decimalBinaryOperationColColImpl(
    cudf::column_view const& lhs,
    cudf::column_view const& rhs,
    cudf::binary_operator op,
    cudf::data_type outputType,
    int32_t outputPrecision,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  CUDF_EXPECTS(lhs.size() == rhs.size(), "Decimal binop requires equal sizes");
  auto [nullMask, nullCount] =
      cudf::bitmask_and(cudf::table_view({lhs, rhs}), stream, withTempMr(mr));
  auto result = cudf::make_fixed_width_column(
      outputType,
      lhs.size(),
      std::move(nullMask),
      nullCount,
      stream,
      withTempMr(mr));

  auto const status = launchDecimalBinaryColColKernel<LhsRep, RhsRep, OutRep>(
      lhs, rhs, result->mutable_view(), op, outputPrecision, stream);
  return {std::move(result), status};
}

// Invokes fn with a value of the storage representation behind `type`, so a
// runtime decimal width selects a kernel template argument.
template <typename Fn>
auto dispatchDecimalRep(cudf::data_type type, Fn&& fn)
    -> decltype(fn(int64_t{})) {
  switch (type.id()) {
    case cudf::type_id::DECIMAL64:
      return fn(int64_t{});
    case cudf::type_id::DECIMAL128:
      return fn(__int128_t{});
    default:
      CUDF_FAIL(
          "Unsupported decimal storage type for overflow-checked execution");
  }
}

// The lhs, rhs and output storage widths vary independently, so all three are
// dispatched on. Velox's modulo result precision is
// min(p1 - s1, p2 - s2) + max(s1, s2), which unlike ADD/SUB/MUL can be narrower
// than an operand, and ExpressionEvaluator only widens operands to the result
// storage when that result is DECIMAL128. A DECIMAL128 operand feeding a
// DECIMAL64 result is therefore reachable, e.g. decimal(20,0) % decimal(5,2).
std::pair<std::unique_ptr<cudf::column>, Status>
dispatchDecimalBinaryOperationColCol(
    cudf::column_view const& lhs,
    cudf::column_view const& rhs,
    cudf::binary_operator op,
    cudf::data_type outputType,
    int32_t outputPrecision,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  return dispatchDecimalRep(lhs.type(), [&](auto lhsRep) {
    return dispatchDecimalRep(rhs.type(), [&](auto rhsRep) {
      return dispatchDecimalRep(outputType, [&](auto outRep) {
        return decimalBinaryOperationColColImpl<
            decltype(lhsRep),
            decltype(rhsRep),
            decltype(outRep)>(
            lhs, rhs, op, outputType, outputPrecision, stream, mr);
      });
    });
  });
}

// Decoding at the scalar's own storage width keeps the narrowing from the
// __int128_t payload exact; the kernel widens to the compute type.
template <typename ScalarRep>
ScalarRep getTypedDecimalScalarValue(
    const cudf::scalar& s,
    cuda::stream_ref stream) {
  return static_cast<ScalarRep>(detail::getDecimalScalarValue(s, stream));
}

Status dispatchDecimalBinaryOperationColScalar(
    cudf::column_view const& lhs,
    cudf::scalar const& rhs,
    cudf::mutable_column_view out,
    cudf::binary_operator op,
    int32_t outputPrecision,
    cuda::stream_ref stream) {
  auto const rhsScale = numeric::scale_type{rhs.type().scale()};
  return dispatchDecimalRep(lhs.type(), [&](auto lhsRep) {
    return dispatchDecimalRep(rhs.type(), [&](auto rhsRep) {
      return dispatchDecimalRep(out.type(), [&](auto outRep) {
        using RhsRep = decltype(rhsRep);
        return launchDecimalBinaryRhsScalarKernel<
            decltype(lhsRep),
            RhsRep,
            decltype(outRep)>(
            lhs,
            getTypedDecimalScalarValue<RhsRep>(rhs, stream),
            rhsScale,
            out,
            op,
            outputPrecision,
            stream);
      });
    });
  });
}

Status dispatchDecimalBinaryOperationScalarCol(
    cudf::scalar const& lhs,
    cudf::column_view const& rhs,
    cudf::mutable_column_view out,
    cudf::binary_operator op,
    int32_t outputPrecision,
    cuda::stream_ref stream) {
  auto const lhsScale = numeric::scale_type{lhs.type().scale()};
  return dispatchDecimalRep(lhs.type(), [&](auto lhsRep) {
    return dispatchDecimalRep(rhs.type(), [&](auto rhsRep) {
      return dispatchDecimalRep(out.type(), [&](auto outRep) {
        using LhsRep = decltype(lhsRep);
        return launchDecimalBinaryLhsScalarKernel<
            LhsRep,
            decltype(rhsRep),
            decltype(outRep)>(
            getTypedDecimalScalarValue<LhsRep>(lhs, stream),
            lhsScale,
            rhs,
            out,
            op,
            outputPrecision,
            stream);
      });
    });
  });
}

} // namespace

std::pair<std::unique_ptr<cudf::column>, Status>
decimalBinaryOperationWithOverflow(
    const cudf::column_view& lhs,
    const cudf::column_view& rhs,
    cudf::binary_operator op,
    cudf::data_type outputType,
    int32_t outputPrecision,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  validateDecimalBinaryOp(op);
  auto [result, status] = dispatchDecimalBinaryOperationColCol(
      lhs, rhs, op, outputType, outputPrecision, stream, mr);
  return {std::move(result), status};
}

std::pair<std::unique_ptr<cudf::column>, Status>
decimalBinaryOperationWithOverflow(
    const cudf::column_view& lhs,
    const cudf::scalar& rhs,
    cudf::binary_operator op,
    cudf::data_type outputType,
    int32_t outputPrecision,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  validateDecimalBinaryOp(op);
  if (!rhs.is_valid(stream)) {
    auto result = cudf::make_fixed_width_column(
        outputType,
        lhs.size(),
        cudf::mask_state::ALL_NULL,
        stream,
        withTempMr(mr));
    return {std::move(result), Status::kSuccess};
  }
  auto nullMask = cudf::copy_bitmask(lhs, stream, withTempMr(mr));
  auto result = cudf::make_fixed_width_column(
      outputType,
      lhs.size(),
      std::move(nullMask),
      lhs.null_count(),
      stream,
      withTempMr(mr));

  auto const status = dispatchDecimalBinaryOperationColScalar(
      lhs, rhs, result->mutable_view(), op, outputPrecision, stream);
  return {std::move(result), status};
}

std::pair<std::unique_ptr<cudf::column>, Status>
decimalBinaryOperationWithOverflow(
    const cudf::scalar& lhs,
    const cudf::column_view& rhs,
    cudf::binary_operator op,
    cudf::data_type outputType,
    int32_t outputPrecision,
    cuda::stream_ref stream,
    cuda::mr::device_resource_ref mr) {
  validateDecimalBinaryOp(op);
  if (!lhs.is_valid(stream)) {
    auto result = cudf::make_fixed_width_column(
        outputType,
        rhs.size(),
        cudf::mask_state::ALL_NULL,
        stream,
        withTempMr(mr));
    return {std::move(result), Status::kSuccess};
  }
  auto nullMask = cudf::copy_bitmask(rhs, stream, withTempMr(mr));
  auto result = cudf::make_fixed_width_column(
      outputType,
      rhs.size(),
      std::move(nullMask),
      rhs.null_count(),
      stream,
      withTempMr(mr));

  auto const status = dispatchDecimalBinaryOperationScalarCol(
      lhs, rhs, result->mutable_view(), op, outputPrecision, stream);
  return {std::move(result), status};
}

} // namespace facebook::velox::cudf_velox
