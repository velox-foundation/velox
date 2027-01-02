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

#include "velox/experimental/cudf/exec/DecimalAggregationDevice.h"
#include "velox/experimental/cudf/jit/Mangling.h"
#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/strings/string_view.cuh>

#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <cstdint>

namespace facebook::velox::cudf_velox {
// CPU-compatible LongDecimalWithOverflowState layout.
// TODO: Track int128 overflow; the overflow field currently stays zero.
struct DecimalSumState {
  int64_t count; // count of non-null input rows aggregated
  int64_t overflow; // net int128 carries (CPU parity); always 0 on GPU for now
  uint64_t lower; // lower 64 bits of the decimal sum
  int64_t upper; // upper 64 bits of the decimal sum (signed)
};

static_assert(sizeof(DecimalSumState) == detail::kDecimalSumStateSize);

__device__ __forceinline__ void
splitToWords(int64_t value, int64_t& upper, uint64_t& lower) {
  lower = static_cast<uint64_t>(value);
  upper = value < 0 ? -1 : 0;
}

__device__ __forceinline__ void
splitToWords(__int128_t value, int64_t& upper, uint64_t& lower) {
  lower = static_cast<uint64_t>(value);
  upper = static_cast<int64_t>(value >> 64);
}

template <typename OffsetT>
struct FillOffsetsFunctor {
  VELOX_CUDF_SYMBOL(FillOffsetsFunctor, OffsetT)

  cuda::std::span<OffsetT> offsets;

  __device__ void operator()(cudf::size_type idx) const {
    int64_t offset = static_cast<int64_t>(idx) * detail::kDecimalSumStateSize;
    offsets[idx] = static_cast<OffsetT>(offset);
  }
};

template <typename SumT, typename OffsetT>
struct PackStateFunctor {
  VELOX_CUDF_SYMBOL(PackStateFunctor, SumT, OffsetT)

  cuda::std::span<const SumT> sums;
  cuda::std::span<const int64_t> counts;
  cuda::std::span<const OffsetT> offsets;
  uint8_t* chars;

  __device__ void clear(cudf::size_type idx) const {
    auto offset = static_cast<int64_t>(offsets[idx]);
    *reinterpret_cast<DecimalSumState*>(chars + offset) = DecimalSumState{};
  }

  __device__ void operator()(cudf::size_type idx) const {
    int64_t offset = static_cast<int64_t>(offsets[idx]);
    auto* state = reinterpret_cast<DecimalSumState*>(chars + offset);
    int64_t upper;
    uint64_t lower;
    splitToWords(sums[idx], upper, lower);
    state->count = counts[idx];
    state->overflow = 0;
    state->lower = lower;
    state->upper = upper;
  }
};

struct UnpackStateFunctor {
  cudf::column_device_view state;
  cuda::std::span<__int128_t> sums;
  cuda::std::span<int64_t> counts;

  __device__ Status operator()(cudf::size_type idx) const {
    if (state.is_null(idx)) {
      return Status::kSuccess;
    }
    auto const serialized = state.element<cudf::string_view>(idx);
    auto const isAligned = reinterpret_cast<std::uintptr_t>(serialized.data()) %
            alignof(DecimalSumState) ==
        0;
    if (serialized.size_bytes() !=
            static_cast<cudf::size_type>(detail::kDecimalSumStateSize) ||
        !isAligned) {
      return Status::kInvalidState;
    }
    auto const* packed =
        reinterpret_cast<const DecimalSumState*>(serialized.data());
    counts[idx] = packed->count;
    sums[idx] = static_cast<__int128_t>(
        (static_cast<unsigned __int128>(static_cast<uint64_t>(packed->upper))
         << 64) |
        packed->lower);
    return Status::kSuccess;
  }
};

// Half-up sum/count divide for AVG.
template <typename SumT>
struct AvgRoundFunctor {
  VELOX_CUDF_SYMBOL(AvgRoundFunctor, SumT)

  cuda::std::span<const SumT> sums;
  cuda::std::span<const int64_t> counts;
  cuda::std::span<SumT> out;

  __device__ void clear(cudf::size_type idx) const {
    out[idx] = SumT{0};
  }

  __device__ void operator()(cudf::size_type idx) const {
    auto count = counts[idx];
    if (count == 0) {
      out[idx] = SumT{0};
      return;
    }
    auto sum = sums[idx];
    using U = cuda::std::make_unsigned_t<SumT>;
    U absSum = sum < 0 ? -static_cast<U>(sum) : static_cast<U>(sum);
    U half = static_cast<U>(count / 2);
    U rounded = (absSum + half) / static_cast<U>(count);
    // Use `U{0} - rounded` below to avoid signed overflow
    out[idx] = static_cast<SumT>(sum < 0 ? U{0} - rounded : rounded);
  }
};

struct StateValidPredicate {
  cudf::column_device_view sum;
  cudf::column_device_view count;

  __device__ bool operator()(cudf::size_type idx) const {
    if (sum.is_null(idx) || count.is_null(idx)) {
      return false;
    }
    return count.element<int64_t>(idx) != 0;
  }
};

template <typename Operation>
struct ValidatedStateRow {
  Operation operation;
  StateValidPredicate valid;
};
template <typename Operation>
__device__ inline bool processValidatedState(
    ValidatedStateRow<Operation> const& context,
    int32_t row) {
  bool valid = context.valid(row);
  if (valid)
    context.operation(row);
  else
    context.operation.clear(row);
  return valid;
}
} // namespace facebook::velox::cudf_velox
