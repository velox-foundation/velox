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

#include <folly/CPortability.h>

#include "velox/common/base/CompareFlags.h"
#include "velox/common/base/Macros.h"
#include "velox/functions/Macros.h"
#include "velox/type/FloatingPointUtil.h"

namespace facebook::velox::functions {

namespace detail {

template <typename T>
concept ComparableView =
    requires(const T& lhs, const T& rhs, CompareFlags flags) {
      lhs.compare(rhs, flags);
    };

template <ComparableView T>
int32_t compareForOrdering(const T& lhs, const T& rhs) {
  constexpr CompareFlags kFlags{
      .nullHandlingMode = CompareFlags::NullHandlingMode::kNullAsIndeterminate};
  // Ordering throws if a null is encountered before the result is known.
  return lhs.compare(rhs, kFlags).value();
}

} // namespace detail

#define VELOX_GEN_BINARY_EXPR(Name, Op, ExprForFloats)         \
  template <typename T>                                        \
  struct Name {                                                \
    VELOX_DEFINE_FUNCTION_TYPES(T);                            \
    template <typename TInput>                                 \
    VELOX_GPU_COMPATIBLE FOLLY_ALWAYS_INLINE void              \
    call(bool& result, const TInput& lhs, const TInput& rhs) { \
      if constexpr (std::is_floating_point_v<TInput>) {        \
        result = (ExprForFloats);                              \
      } else if constexpr (detail::ComparableView<TInput>) {   \
        result = detail::compareForOrdering(lhs, rhs) Op 0;    \
      } else {                                                 \
        result = lhs Op rhs;                                   \
      }                                                        \
    }                                                          \
  };

VELOX_GEN_BINARY_EXPR(
    LtFunction,
    <,
    util::floating_point::NaNAwareLessThan<TInput>{}(lhs, rhs));
VELOX_GEN_BINARY_EXPR(
    GtFunction,
    >,
    util::floating_point::NaNAwareGreaterThan<TInput>{}(lhs, rhs));
VELOX_GEN_BINARY_EXPR(
    LteFunction,
    <=,
    util::floating_point::NaNAwareLessThanEqual<TInput>{}(lhs, rhs));
VELOX_GEN_BINARY_EXPR(
    GteFunction,
    >=,
    util::floating_point::NaNAwareGreaterThanEqual<TInput>{}(lhs, rhs));

#undef VELOX_GEN_BINARY_EXPR
#undef VELOX_GEN_BINARY_EXPR_TIMESTAMP_WITH_TIME_ZONE

template <typename TExec>
struct DistinctFromFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void callNullable(
      bool& result,
      const arg_type<Generic<T1>>* lhs,
      const arg_type<Generic<T1>>* rhs) {
    if (!lhs and !rhs) {
      // Both nulls -> not distinct.
      result = false;
    } else if (!lhs or !rhs) {
      // Only one is null -> distinct.
      result = true;
    } else { // Both not nulls - use usual comparison.
      static constexpr CompareFlags kCompareFlags =
          CompareFlags::equality(CompareFlags::NullHandlingMode::kNullAsValue);

      result = lhs->compare(*rhs, kCompareFlags).value();
    }
  }
};

template <typename T>
struct EqFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // Used for primitive inputs.
  template <typename TInput>
  VELOX_GPU_COMPATIBLE void
  call(bool& out, const TInput& lhs, const TInput& rhs) {
    if constexpr (std::is_floating_point_v<TInput>) {
      out = util::floating_point::NaNAwareEquals<TInput>{}(lhs, rhs);
      return;
    }
    out = (lhs == rhs);
  }

  // For arbitrary nested complex types. Can return null.
  template <detail::ComparableView TInput>
  bool call(bool& out, const TInput& lhs, const TInput& rhs) {
    static constexpr CompareFlags kFlags = CompareFlags::equality(
        CompareFlags::NullHandlingMode::kNullAsIndeterminate);

    auto result = lhs.compare(rhs, kFlags);
    if (!result.has_value()) {
      return false;
    }
    out = (result.value() == 0);
    return true;
  }
};

template <typename T>
struct NeqFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);

  // Used for primitive inputs.
  template <typename TInput>
  VELOX_GPU_COMPATIBLE void
  call(bool& out, const TInput& lhs, const TInput& rhs) {
    if constexpr (std::is_floating_point_v<TInput>) {
      out = !util::floating_point::NaNAwareEquals<TInput>{}(lhs, rhs);
      return;
    }
    out = (lhs != rhs);
  }

  // For arbitrary nested complex types. Can return null.
  template <detail::ComparableView TInput>
  bool call(bool& out, const TInput& lhs, const TInput& rhs) {
    if (EqFunction<T>().call(out, lhs, rhs)) {
      out = !out;
      return true;
    } else {
      return false;
    }
  }
};

template <typename TExec>
struct BetweenFunction {
  template <typename T>
  VELOX_GPU_COMPATIBLE FOLLY_ALWAYS_INLINE void
  call(bool& result, const T& value, const T& low, const T& high) {
    if constexpr (std::is_floating_point_v<T>) {
      result =
          util::floating_point::NaNAwareGreaterThanEqual<T>{}(value, low) &&
          util::floating_point::NaNAwareLessThanEqual<T>{}(value, high);
    } else if constexpr (detail::ComparableView<T>) {
      result = detail::compareForOrdering(value, low) >= 0 &&
          detail::compareForOrdering(value, high) <= 0;
    } else {
      result = value >= low && value <= high;
    }
  }
};

} // namespace facebook::velox::functions
