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

#include "velox/experimental/cudf/jit/UdfAdapters.cuh"

#include <cudf/strings/detail/convert/string_to_float.cuh>
#include <cudf/strings/string_view.cuh>

#include <cuda/std/limits>

#include <cstdint>

namespace facebook::velox::cudf_velox {

// Casts a string to the integral type T, whose maximum is kMax, with the rules
// of the Presto cast (util::trimWhiteSpace() and folly::tryTo()): after ASCII
// whitespace and control characters, bytes 1 to 32, are dropped from both
// ends, an optional sign and digits whose magnitude is at most kMax, or kMax +
// 1 when negative. A non-ASCII byte anywhere rejects the string, as on the
// CPU, where PrestoCastPolicy::throwOnUnicode fails the cast before
// util::trimWhiteSpace() would drop Unicode whitespace; that is a stopgap
// (https://github.com/facebookincubator/velox/issues/10803) and this function
// must trim Unicode whitespace once the CPU does. Writes the value and returns
// whether the string is one.
template <typename T>
__device__ inline bool parseIntegral(T& value, cudf::string_view s) {
  constexpr auto kMax =
      static_cast<unsigned long long>(cuda::std::numeric_limits<T>::max());
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int n = s.size_bytes();
  int i = 0;
  while (i < n && d[i] >= 1 && d[i] <= 32) {
    ++i;
  }
  while (n > i && d[n - 1] >= 1 && d[n - 1] <= 32) {
    --n;
  }
  bool const negative = i < n && d[i] == '-';
  if (i < n && (d[i] == '+' || d[i] == '-')) {
    ++i;
  }
  unsigned long long const limit = kMax + (negative ? 1ULL : 0ULL);
  unsigned long long magnitude = 0;
  bool ok = i < n;
  for (; ok && i < n; ++i) {
    unsigned char const c = d[i];
    if (c < '0' || c > '9') {
      ok = false;
      break;
    }
    unsigned long long const digit = c - '0';
    if (magnitude > (limit - digit) / 10) {
      ok = false;
      break;
    }
    magnitude = magnitude * 10 + digit;
  }
  value = !ok    ? T{0}
      : negative ? static_cast<T>(0ULL - magnitude)
                 : static_cast<T>(magnitude);
  return ok;
}

// Decides whether a string is a REAL or DOUBLE literal to the Presto cast
// (PrestoCastHooks::doCastToFloatingPoint()): after ASCII whitespace is
// dropped from both ends, an optional sign, then digits with an optional
// fraction or a fraction alone, then an optional exponent with digits; or NaN
// or Infinity in exactly that case.
__device__ inline bool isFloatingPoint(cudf::string_view s) {
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int n = s.size_bytes();
  int i = 0;
  // ASCII whitespace only (stringImpl::isAsciiWhiteSpace()).
  auto isSpace = [](unsigned char c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32);
  };
  while (i < n && isSpace(d[i])) {
    ++i;
  }
  while (n > i && isSpace(d[n - 1])) {
    --n;
  }
  if (i < n && (d[i] == '+' || d[i] == '-')) {
    ++i;
  }
  int const rest = n - i;
  if (rest == 3 && d[i] == 'N' && d[i + 1] == 'a' && d[i + 2] == 'N') {
    return true;
  }
  if (rest == 8 && d[i] == 'I' && d[i + 1] == 'n' && d[i + 2] == 'f' &&
      d[i + 3] == 'i' && d[i + 4] == 'n' && d[i + 5] == 'i' &&
      d[i + 6] == 't' && d[i + 7] == 'y') {
    return true;
  }
  int digits = 0;
  for (; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
    ++digits;
  }
  if (i < n && d[i] == '.') {
    for (++i; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
      ++digits;
    }
  }
  if (digits == 0) {
    return false;
  }
  if (i < n && (d[i] == 'e' || d[i] == 'E')) {
    ++i;
    if (i < n && (d[i] == '+' || d[i] == '-')) {
      ++i;
    }
    int exponentDigits = 0;
    for (; i < n && d[i] >= '0' && d[i] <= '9'; ++i) {
      ++exponentDigits;
    }
    if (exponentDigits == 0) {
      return false;
    }
  }
  return i == n;
}

// Casts a string to BOOLEAN with the rules of the Presto cast
// (util::castToBoolean()): t, f, 1, 0, true and false in any case, with
// nothing trimmed. Writes the value and returns whether the string is one.
__device__ inline bool parseBoolean(bool& value, cudf::string_view s) {
  unsigned char const* d = reinterpret_cast<unsigned char const*>(s.data());
  int const n = s.size_bytes();
  auto lower = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A'))
                                  : c;
  };
  if (n == 1) {
    unsigned char const c = lower(d[0]);
    if (c == 't' || c == '1') {
      value = true;
      return true;
    }
    if (c == 'f' || c == '0') {
      value = false;
      return true;
    }
  } else if (
      n == 4 && lower(d[0]) == 't' && lower(d[1]) == 'r' &&
      lower(d[2]) == 'u' && lower(d[3]) == 'e') {
    value = true;
    return true;
  } else if (
      n == 5 && lower(d[0]) == 'f' && lower(d[1]) == 'a' &&
      lower(d[2]) == 'l' && lower(d[3]) == 's' && lower(d[4]) == 'e') {
    value = false;
    return true;
  }
  value = false;
  return false;
}

// Fuse validation, ASCII trimming, and the same parser used by to_floats.
// It scales the digits by a power of ten in double arithmetic, which is exact
// for a significand of at most 15 digits scaled by at most 10^22 when exp10()
// returns that power exactly, and can differ from the CPU's correctly rounded
// parse in the last bit beyond that; a REAL is rounded through a double.
template <typename T>
__device__ inline bool parseFloating(T& value, cudf::string_view input) {
  if (!isFloatingPoint(input)) {
    value = T{0};
    return false;
  }
  auto space = [](unsigned char c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32);
  };
  auto first = 0;
  auto last = input.size_bytes();
  while (first < last && space(input.data()[first]))
    ++first;
  while (last > first && space(input.data()[last - 1]))
    --last;
  value = static_cast<T>(cudf::strings::detail::stod(
      cudf::string_view{input.data() + first, last - first}));
  return true;
}

} // namespace facebook::velox::cudf_velox
