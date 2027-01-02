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

#include "velox/experimental/cudf/expression/DecimalExpressionKernelsGpu.h"
#include "velox/experimental/cudf/jit/Mangling.h"
#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include <cudf/detail/operators/checked_arithmetic.cuh>
#include <cudf/utilities/bit.hpp>

#include <cuda/std/expected>

#include <cstdint>
#include <type_traits>

namespace facebook::velox::cudf_velox {
// Device-safe int128 bounds (std::numeric_limits is host-only in CUDA).
constexpr unsigned __int128 kUnsigned128Max =
    static_cast<unsigned __int128>(-1);
constexpr unsigned __int128 kInt128MinMagnitude =
    static_cast<unsigned __int128>(1) << 127;
constexpr unsigned __int128 kInt128MaxMagnitude = kInt128MinMagnitude - 1;
// Bit pattern 2^127 maps to INT128_MIN without negating INT128_MIN (UB).
constexpr __int128_t kInt128Min = static_cast<__int128_t>(kInt128MinMagnitude);

// Match DecimalUtil's decimal(38) bounds.
constexpr __int128_t kLongDecimalPowerOfTen38 = 1'000'000'000'000'000'000LL *
    static_cast<__int128_t>(1'000'000'000'000'000'000LL) * 100;
constexpr __int128_t kLongDecimalMax = kLongDecimalPowerOfTen38 - 1;
constexpr __int128_t kLongDecimalMin = -kLongDecimalPowerOfTen38 + 1;

// The host supplies output validity; nullptr means all rows are active.
__device__ inline bool isRowActive(
    cudf::bitmask_type const* nullMask,
    int32_t idx) {
  return nullMask == nullptr || cudf::bit_is_set(nullMask, idx);
}

// Unsigned magnitudes avoid negating INT128_MIN.
__device__ inline unsigned __int128 absToUnsigned(
    __int128_t value,
    bool& negative) {
  if (value < 0) {
    negative = !negative;
    return -static_cast<unsigned __int128>(value);
  }
  return static_cast<unsigned __int128>(value);
}

// Reapply sign after unsigned divide/round. Caller must ensure magnitude fits.
__device__ inline __int128_t signedFromUnsigned(
    unsigned __int128 magnitude,
    bool negative) {
  if (!negative) {
    return static_cast<__int128_t>(magnitude);
  }
  if (magnitude >= kInt128MinMagnitude) {
    return kInt128Min;
  }
  return -static_cast<__int128_t>(magnitude);
}

// Check signed int128 bounds after rounding the unsigned quotient.
__device__ inline bool fitsRepresentableInt128(
    unsigned __int128 magnitude,
    bool negative) {
  if (!negative) {
    return magnitude <= kInt128MaxMagnitude;
  }
  return magnitude <= kInt128MinMagnitude;
}

// Rescale and divide unsigned magnitudes; round ties away from zero.
// Report overflow from multiplication, rounding, or narrowing.
template <typename OutT>
__device__ inline OutT decimalDivideImpl(
    __int128_t numerator,
    __int128_t denom,
    __int128_t rescaleFactor,
    Status& localStatus) {
  bool negative = false;
  unsigned __int128 const uNum = absToUnsigned(numerator, negative);
  unsigned __int128 const uDenom = absToUnsigned(denom, negative);
  // rescaleFactor is DecimalUtil::kPowersOfTen[aRescale] from the host caller.
  unsigned __int128 const uRescaleFactor =
      static_cast<unsigned __int128>(rescaleFactor);

  unsigned __int128 scaled = uNum * uRescaleFactor;
  // Match Velox CPU checkedMultiply on rescale.
  if (uRescaleFactor != 0 && scaled / uRescaleFactor != uNum) {
    localStatus = Status::kOverflow;
    return OutT{0};
  }

  unsigned __int128 quotient = scaled / uDenom;
  unsigned __int128 const remainder = scaled % uDenom;

  // Test 2 * remainder >= denom without overflowing.
  if (remainder > (uDenom - 1) / 2) {
    // Round-up would wrap unsigned quotient; CPU path would overflow too.
    if (quotient >= kUnsigned128Max) {
      localStatus = Status::kOverflow;
      return OutT{0};
    }
    ++quotient;
  }

  if (!fitsRepresentableInt128(quotient, negative)) {
    localStatus = Status::kOverflow;
    return OutT{0};
  }

  __int128_t const result = signedFromUnsigned(quotient, negative);
  // Match Velox CPU DecimalUtil::valueInRange after divide.
  if (result < kLongDecimalMin || result > kLongDecimalMax) {
    localStatus = Status::kOverflow;
    return OutT{0};
  }

  return static_cast<OutT>(result);
}

// Pass typed values directly to avoid per-row column metadata loads.
template <typename T>
using DivideArgument = std::
    conditional_t<std::is_same_v<T, int64_t>, int64_t, numeric::decimal128>;

template <typename T>
__device__ inline __int128_t divideValue(DivideArgument<T> value) {
  if constexpr (std::is_same_v<T, int64_t>)
    return value;
  else
    return value.value();
}

template <typename Out>
__device__ inline Status divideTypedValues(
    __int128_t lhs,
    __int128_t rhs,
    __int128_t factor,
    int32_t row,
    Out* output,
    cudf::bitmask_type const* mask,
    int32_t maskOffset) {
  if (!isRowActive(mask, row + maskOffset))
    return Status::kSuccess;
  auto denominator = rhs;
  if (denominator == 0)
    return Status::kDivisionByZero;
  Status status = Status::kSuccess;
  output[row] = decimalDivideImpl<Out>(lhs, denominator, factor, status);
  return status;
}

template <typename Operation>
__device__ inline Status evaluateDecimalRow(
    Operation const& operation,
    int32_t row) {
  Status status = Status::kSuccess;
  operation(row, status);
  return status;
}

// Maximum precision supported by each Velox decimal storage width.
template <typename Rep>
constexpr int32_t kMaxPrecisionFor = std::is_same_v<Rep, int64_t> ? 18 : 38;

// Compute in int128 unless every operand and output uses DECIMAL64.
template <typename LhsRep, typename RhsRep, typename OutRep>
using ComputeRepFor = std::conditional_t<
    std::is_same_v<LhsRep, int64_t> && std::is_same_v<RhsRep, int64_t> &&
        std::is_same_v<OutRep, int64_t>,
    int64_t,
    __int128_t>;

template <typename Rep>
__device__ inline cuda::std::expected<numeric::decimal<Rep>, Status>
checkedRescale(numeric::decimal<Rep> value, numeric::scale_type targetScale) {
  // cuDF rescaling does not check overflow in its widening multiply.
  auto const growDigits =
      static_cast<int32_t>(value.scale()) - static_cast<int32_t>(targetScale);
  if (growDigits > 0) {
    auto const multiplier =
        numeric::detail::ipow<Rep, numeric::Radix::BASE_10>(growDigits);
    if (numeric::multiplication_overflow<Rep>(value.value(), multiplier)) {
      return cuda::std::unexpected{Status::kOverflow};
    }
  }
  return value.rescaled(targetScale);
}

template <typename Rep>
__device__ inline cuda::std::expected<numeric::decimal<Rep>, Status>
applyCheckedBinOp(
    cudf::binary_operator op,
    numeric::decimal<Rep> lhs,
    numeric::decimal<Rep> rhs) {
  auto convert =
      [](auto result) -> cuda::std::expected<numeric::decimal<Rep>, Status> {
    if (result.has_value()) {
      return result.value();
    }
    return cuda::std::unexpected{
        result.error() == cudf::errc::DIVISION_BY_ZERO ? Status::kDivisionByZero
                                                       : Status::kOverflow};
  };
  switch (op) {
    case cudf::binary_operator::ADD:
      return convert(cudf::detail::ops::add_overflow(lhs, rhs));
    case cudf::binary_operator::SUB:
      return convert(cudf::detail::ops::sub_overflow(lhs, rhs));
    case cudf::binary_operator::MUL:
      return convert(cudf::detail::ops::mul_overflow(lhs, rhs));
    case cudf::binary_operator::MOD:
      return convert(cudf::detail::ops::mod_overflow(lhs, rhs));
    default:
      return cuda::std::unexpected{Status::kOverflow};
  }
}

// On error, report status and clear the output before failing the batch.
template <typename Rep, typename OutRep>
__device__ inline void evalDecimalBinaryRow(
    numeric::decimal<Rep> lhsDec,
    numeric::decimal<Rep> rhsDec,
    cudf::binary_operator op,
    numeric::scale_type outScale,
    int32_t outPrecision,
    OutRep* out,
    int32_t idx,
    Status& localStatus) {
  // Check the divisor before rescaling, matching Velox error precedence.
  if (op == cudf::binary_operator::MOD && rhsDec.value() == Rep{0}) {
    localStatus = Status::kDivisionByZero;
    out[idx] = OutRep{0};
    return;
  }

  // ADD/SUB/MOD need a common scale; check their widening conversions.
  // MUL combines operand scales and rescales its product below.
  if (op == cudf::binary_operator::ADD || op == cudf::binary_operator::SUB ||
      op == cudf::binary_operator::MOD) {
    auto lhsRescaled = checkedRescale<Rep>(lhsDec, outScale);
    auto rhsRescaled = checkedRescale<Rep>(rhsDec, outScale);
    if (!lhsRescaled.has_value() || !rhsRescaled.has_value()) {
      localStatus = Status::kOverflow;
      out[idx] = OutRep{0};
      return;
    }
    lhsDec = lhsRescaled.value();
    rhsDec = rhsRescaled.value();
  }

  // INT128_MIN % -1 is zero; cuDF's quotient-based check would overflow.
  if (op == cudf::binary_operator::MOD && rhsDec.value() == Rep{-1}) {
    out[idx] = OutRep{0};
    return;
  }

  auto opResult = applyCheckedBinOp<Rep>(op, lhsDec, rhsDec);
  if (!opResult.has_value()) {
    localStatus = opResult.error();
    out[idx] = OutRep{0};
    return;
  }

  auto rescaled = checkedRescale<Rep>(opResult.value(), outScale);
  if (!rescaled.has_value()) {
    localStatus = Status::kOverflow;
    out[idx] = OutRep{0};
    return;
  }

  auto precisionChecked =
      cudf::detail::ops::check_precision(rescaled.value(), outPrecision);
  if (!precisionChecked.has_value()) {
    localStatus = Status::kOverflow;
    out[idx] = OutRep{0};
    return;
  }
  out[idx] = static_cast<OutRep>(precisionChecked.value().value());
}

// Load each operand at its storage width before widening.
template <typename LhsRep, typename RhsRep, typename OutRep>
struct DecimalBinaryColColFunctor {
  VELOX_CUDF_SYMBOL(DecimalBinaryColColFunctor, LhsRep, RhsRep, OutRep)

  using Rep = ComputeRepFor<LhsRep, RhsRep, OutRep>;

  const LhsRep* lhs;
  const RhsRep* rhs;
  OutRep* out;
  numeric::scale_type lhsScale;
  numeric::scale_type rhsScale;
  numeric::scale_type outScale;
  int32_t outPrecision;
  cudf::binary_operator op;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(int32_t idx, Status& localStatus) const {
    if (!isRowActive(nullMask, idx)) {
      return;
    }
    evalDecimalBinaryRow<Rep, OutRep>(
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(lhs[idx]), lhsScale}},
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(rhs[idx]), rhsScale}},
        op,
        outScale,
        outPrecision,
        out,
        idx,
        localStatus);
  }
};

template <typename LhsRep, typename RhsRep, typename OutRep>
struct DecimalBinaryLhsScalarFunctor {
  VELOX_CUDF_SYMBOL(DecimalBinaryLhsScalarFunctor, LhsRep, RhsRep, OutRep)

  using Rep = ComputeRepFor<LhsRep, RhsRep, OutRep>;

  LhsRep lhsValue;
  const RhsRep* rhs;
  OutRep* out;
  numeric::scale_type lhsScale;
  numeric::scale_type rhsScale;
  numeric::scale_type outScale;
  int32_t outPrecision;
  cudf::binary_operator op;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(int32_t idx, Status& localStatus) const {
    if (!isRowActive(nullMask, idx)) {
      return;
    }
    evalDecimalBinaryRow<Rep, OutRep>(
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(lhsValue), lhsScale}},
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(rhs[idx]), rhsScale}},
        op,
        outScale,
        outPrecision,
        out,
        idx,
        localStatus);
  }
};

template <typename LhsRep, typename RhsRep, typename OutRep>
struct DecimalBinaryRhsScalarFunctor {
  VELOX_CUDF_SYMBOL(DecimalBinaryRhsScalarFunctor, LhsRep, RhsRep, OutRep)

  using Rep = ComputeRepFor<LhsRep, RhsRep, OutRep>;

  const LhsRep* lhs;
  RhsRep rhsValue;
  OutRep* out;
  numeric::scale_type lhsScale;
  numeric::scale_type rhsScale;
  numeric::scale_type outScale;
  int32_t outPrecision;
  cudf::binary_operator op;
  cudf::bitmask_type const* nullMask;

  __device__ void operator()(int32_t idx, Status& localStatus) const {
    if (!isRowActive(nullMask, idx)) {
      return;
    }
    evalDecimalBinaryRow<Rep, OutRep>(
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(lhs[idx]), lhsScale}},
        numeric::decimal<Rep>{
            numeric::scaled_integer<Rep>{static_cast<Rep>(rhsValue), rhsScale}},
        op,
        outScale,
        outPrecision,
        out,
        idx,
        localStatus);
  }
};
} // namespace facebook::velox::cudf_velox
