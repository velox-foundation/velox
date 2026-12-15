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

#include "velox/experimental/fb_dpp/DppWaveFunctions.h"

#include <mutex>

#include <fmt/format.h>

#include "velox/experimental/wave/common/Cuda.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveRegistry.h"
#include "velox/expression/FunctionSignature.h"

namespace facebook::velox::fb_dpp {
namespace {

using wave::FunctionKey;
using wave::FunctionMetadata;
using wave::waveRegistry;

// Device helpers of the functions below. The first line is the name under
// which kernels include it.
constexpr const char* kDeviceHeader =
    R"(velox/experimental/fb_dpp/DppFunctions.cuh
#pragma once

#include "velox/experimental/wave/exec/VarlenFunctions.cuh"

namespace facebook::velox::wave {

template <typename T>
__device__ inline bool dppHasNullElement(const ArrayView<T>& array) {
  if (!array.elements->nulls) {
    return false;
  }
  for (int32_t i = 0; i < array.size; ++i) {
    if (array.isNullAt(i)) {
      return true;
    }
  }
  return false;
}

template <typename R, typename T>
__device__ inline void
dppStore(const ArrayView<R>& result, int32_t index, T value) {
  auto* elements = const_cast<Operand*>(result.elements);
  if (elements->nulls) {
    elements->nulls[result.offset + index] = kNotNull;
  }
  StoreAt<R>::put(elements, result.offset + index, static_cast<R>(value));
}

// array_multiply(array, scalar) of koski df4ai: each element times 'factor'
// in the arithmetic type of the two, converted to the element type. Null if
// an element is null.
template <typename R, typename T, typename S>
__device__ bool dppArrayMultiply(
    VarlenContext& context,
    const ArrayView<T>& array,
    S factor,
    ArrayView<R>& result) {
  if (dppHasNullElement(array)) {
    return false;
  }
  if (!allocateArrayGroup(ThreadGroup(), context, array.size, result)) {
    return true;
  }
  for (int32_t i = 0; i < array.size; ++i) {
    dppStore(result, i, static_cast<T>(array[i] * factor));
  }
  return true;
}

// array_multiply(array, array): element by element. Sets 'sizeMismatch' and
// returns an empty result if the sizes differ.
template <typename R, typename T, typename U>
__device__ bool dppArrayMultiplyArrays(
    VarlenContext& context,
    const ArrayView<T>& array,
    const ArrayView<U>& factors,
    ArrayView<R>& result,
    bool& sizeMismatch) {
  sizeMismatch = array.size != factors.size;
  if (sizeMismatch) {
    return true;
  }
  if (dppHasNullElement(array) || dppHasNullElement(factors)) {
    return false;
  }
  if (!allocateArrayGroup(ThreadGroup(), context, array.size, result)) {
    return true;
  }
  for (int32_t i = 0; i < array.size; ++i) {
    dppStore(result, i, static_cast<T>(array[i] * factors[i]));
  }
  return true;
}

// The elements of 'array' converted with static_cast. Null if an element is
// null.
template <typename R, typename T>
__device__ bool dppArrayCast(
    VarlenContext& context,
    const ArrayView<T>& array,
    ArrayView<R>& result) {
  if (dppHasNullElement(array)) {
    return false;
  }
  if (!allocateArrayGroup(ThreadGroup(), context, array.size, result)) {
    return true;
  }
  for (int32_t i = 0; i < array.size; ++i) {
    dppStore(result, i, array[i]);
  }
  return true;
}

// Integer floor division of torcharrow, computed in float as on the host.
template <typename T>
__device__ inline T dppFloorDivInt(T a, T b) {
  return static_cast<T>(floorf(static_cast<float>(a) / static_cast<float>(b)));
}

template <typename T>
__device__ inline T dppFloorModInt(T a, T b) {
  const float fa = static_cast<float>(a);
  const float fb = static_cast<float>(b);
  return static_cast<T>(fa - floorf(fa / fb) * fb);
}

// Velox's cast of a floating point value to BIGINT: rounds half away from
// zero. Returns false for NaN and for values out of range.
template <typename T>
__device__ inline bool dppRoundToBigint(T x, int64_t& result) {
  if (isnan(x) || !(x > -9223372036854775808.0 && x < 9223372036854775808.0)) {
    return false;
  }
  result = static_cast<int64_t>(round(static_cast<double>(x)));
  return true;
}

} // namespace facebook::velox::wave
)";

constexpr const char* kInclude =
    "#include \"velox/experimental/fb_dpp/DppFunctions.cuh\"";

#define DPP_STATUS_ARGS                                             \
  "WaveShared* shared, ErrorCode& laneStatus, int32_t* errorSink, " \
  "int32_t grid, int32_t block"

// Message codes, above the ones of Wave's functions.
constexpr int32_t kSizeMismatch = 40;
constexpr int32_t kDivisionByZero = 41;
constexpr int32_t kModulusByZero = 42;
constexpr int32_t kNegativeRepeat = 43;
constexpr int32_t kCastOutOfRange = 44;
// Concats above this number of arguments are not registered.
constexpr int32_t kMaxConcatArgs = 32;
constexpr int32_t kMaxMakeArrayArgs = 16;

const std::vector<TypePtr>& integralTypes() {
  static const std::vector<TypePtr> types = {
      TINYINT(), SMALLINT(), INTEGER(), BIGINT()};
  return types;
}

const std::vector<TypePtr>& numericTypes() {
  static const std::vector<TypePtr> types = {
      TINYINT(), SMALLINT(), INTEGER(), BIGINT(), REAL(), DOUBLE()};
  return types;
}

const std::vector<TypePtr>& elementTypes() {
  static const std::vector<TypePtr> types = {
      BOOLEAN(), TINYINT(), SMALLINT(), INTEGER(), BIGINT(), REAL(), DOUBLE()};
  return types;
}

void add(
    const std::string& name,
    const std::vector<TypePtr>& types,
    FunctionMetadata metadata,
    const std::string& text) {
  waveRegistry().registerFunction(
      FunctionKey(name, types), metadata, kInclude, text);
}

void addGeneric(
    const std::string& name,
    exec::FunctionSignaturePtr signature,
    const FunctionMetadata& metadata,
    const std::string& text) {
  waveRegistry().registerGeneric(
      name, std::move(signature), metadata, kInclude, text);
}

FunctionMetadata allocating(bool mayReturnNull, bool maySetStatus) {
  FunctionMetadata metadata(maySetStatus, maySetStatus);
  metadata.allocates = true;
  metadata.mayReturnNull = mayReturnNull;
  metadata.unitsPerRow = 16;
  metadata.costPerElement = 1;
  return metadata;
}

FunctionMetadata withStatus(bool mayReturnNull) {
  FunctionMetadata metadata(true, true);
  metadata.mayReturnNull = mayReturnNull;
  return metadata;
}

// array_multiply as registered by koski df4ai: (element type, factor type).
void registerArrayMultiply() {
  const std::vector<std::pair<TypePtr, TypePtr>> scalarFactors = {
      {DOUBLE(), BIGINT()},
      {DOUBLE(), INTEGER()},
      {DOUBLE(), DOUBLE()},
      {REAL(), REAL()},
      {INTEGER(), BIGINT()},
      {INTEGER(), INTEGER()},
      {BIGINT(), BIGINT()},
      {BIGINT(), INTEGER()}};
  for (const auto& [element, factor] : scalarFactors) {
    add("array_multiply",
        {ARRAY(element), factor},
        allocating(true, false),
        "bool array_multiply(VarlenContext& context, $1$ a, $2$ x, $R$& result) {\n"
        "  return dppArrayMultiply(context, a, x, result);\n"
        "}");
  }
  const std::vector<std::pair<TypePtr, TypePtr>> arrayFactors = {
      {REAL(), REAL()},
      {DOUBLE(), REAL()},
      {REAL(), DOUBLE()},
      {DOUBLE(), DOUBLE()}};
  for (const auto& [element, factor] : arrayFactors) {
    add("array_multiply",
        {ARRAY(element), ARRAY(factor)},
        allocating(true, true),
        fmt::format(
            "bool array_multiply(VarlenContext& context, " DPP_STATUS_ARGS
            ", $1$ a, $2$ b, $R$& result) {{\n"
            "  bool sizeMismatch;\n"
            "  bool notNull = dppArrayMultiplyArrays(context, a, b, result, sizeMismatch);\n"
            "  if (sizeMismatch) {{\n"
            "    setError(shared, laneStatus, errorSink, {});\n"
            "  }}\n"
            "  return notNull;\n"
            "}}",
            kSizeMismatch));
  }
}

void registerArrayFunctions() {
  for (const auto& element : std::vector<TypePtr>{
           INTEGER(), BIGINT(), DOUBLE(), BOOLEAN(), TINYINT(), REAL()}) {
    add("array_cast_to_float",
        {ARRAY(element)},
        allocating(true, false),
        "bool array_cast_to_float(VarlenContext& context, $1$ a, $R$& result) {\n"
        "  return dppArrayCast(context, a, result);\n"
        "}");
  }
  const FunctionMetadata plain;
  addGeneric(
      "array_length",
      exec::FunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("bigint")
          .argumentType("array(T)")
          .build(),
      plain,
      "int64_t array_length($1$ a) { return a.size; }");
  addGeneric(
      "cardinality_int",
      exec::FunctionSignatureBuilder()
          .typeVariable("T")
          .returnType("integer")
          .argumentType("array(T)")
          .build(),
      plain,
      "int32_t cardinality_int($1$ a) { return a.size; }");
  addGeneric(
      "cardinality_int",
      exec::FunctionSignatureBuilder()
          .typeVariable("K")
          .typeVariable("V")
          .returnType("integer")
          .argumentType("map(K,V)")
          .build(),
      plain,
      "int32_t cardinality_int($1$ m) { return m.size; }");
  // The array functions that Presto has (cardinality, concat, repeat,
  // array_constructor) are Wave's. These are their DPP names, whose
  // signatures and null handling differ. concat_array is Velox's concat of
  // arrays; koski's concat_array fails on null arrays where this gives null.
  for (auto numArgs = 2; numArgs <= kMaxConcatArgs; ++numArgs) {
    exec::FunctionSignatureBuilder builder;
    builder.typeVariable("T").returnType("array(T)");
    std::string params;
    std::string parts;
    for (auto i = 1; i <= numArgs; ++i) {
      builder.argumentType("array(T)");
      params += fmt::format(", ${}$ a{}", i, i);
      parts += fmt::format("{}a{}", i == 1 ? "" : ", ", i);
    }
    addGeneric(
        "concat_array",
        builder.build(),
        allocating(false, false),
        fmt::format(
            "$R$ concat_array(VarlenContext& context{}) {{\n"
            "  $R$ result{{nullptr, 0, 0}};\n"
            "  $1$ parts[] = {{{}}};\n"
            "  arrayConcat(ThreadGroup(), context, parts, {}, result);\n"
            "  return result;\n"
            "}}",
            params,
            parts,
            numArgs));
  }
  for (const auto& element : elementTypes()) {
    for (const auto& count : std::vector<TypePtr>{INTEGER(), BIGINT()}) {
      add("array_repeat",
          {element, count},
          allocating(false, true),
          fmt::format(
              "$R$ array_repeat(VarlenContext& context, " DPP_STATUS_ARGS
              ", $1$ x, $2$ n) {{\n"
              "  $R$ result{{nullptr, 0, 0}};\n"
              "  if (n < 0 || n > 2147483647) {{\n"
              "    setError(shared, laneStatus, errorSink, {});\n"
              "    return result;\n"
              "  }}\n"
              "  arrayRepeat(ThreadGroup(), context, x, false, static_cast<int32_t>(n), result);\n"
              "  return result;\n"
              "}}",
              kNegativeRepeat));
    }
    // make_array keeps null arguments as null elements.
    for (auto numArgs = 1; numArgs <= kMaxMakeArrayArgs; ++numArgs) {
      std::vector<TypePtr> types(numArgs, element);
      std::string params;
      std::string stores;
      auto metadata = allocating(false, false);
      for (auto i = 1; i <= numArgs; ++i) {
        params += fmt::format(", ${}$ x{}, bool null{}", i, i, i);
        stores += fmt::format(
            "  storeElement(result, {}, x{}, null{});\n", i - 1, i, i);
        metadata.nullableArguments.push_back(i - 1);
      }
      add("make_array",
          types,
          metadata,
          fmt::format(
              "$R$ make_array(VarlenContext& context{}) {{\n"
              "  $R$ result{{nullptr, 0, 0}};\n"
              "  if (!allocateArrayGroup(ThreadGroup(), context, {}, result)) {{\n"
              "    return result;\n"
              "  }}\n"
              "{}"
              "  return result;\n"
              "}}",
              params,
              numArgs,
              stores));
    }
  }
}

void registerTorchArrowFunctions() {
  const FunctionMetadata plain;
  add("torcharrow_not",
      {BOOLEAN()},
      plain,
      "bool torcharrow_not(bool x) { return !x; }");
  for (const auto& type : integralTypes()) {
    add("torcharrow_not",
        {type},
        plain,
        "$R$ torcharrow_not($1$ x) { return ~x; }");
    add("torcharrow_floordiv",
        {type, type},
        withStatus(false),
        fmt::format(
            "$R$ torcharrow_floordiv(" DPP_STATUS_ARGS ", $1$ a, $2$ b) {{\n"
            "  if (b == 0) {{\n"
            "    setError(shared, laneStatus, errorSink, {});\n"
            "    return 0;\n"
            "  }}\n"
            "  return dppFloorDivInt(a, b);\n"
            "}}",
            kDivisionByZero));
    add("torcharrow_floormod",
        {type, type},
        withStatus(false),
        fmt::format(
            "$R$ torcharrow_floormod(" DPP_STATUS_ARGS ", $1$ a, $2$ b) {{\n"
            "  if (b == 0) {{\n"
            "    setError(shared, laneStatus, errorSink, {});\n"
            "    return 0;\n"
            "  }}\n"
            "  return dppFloorModInt(a, b);\n"
            "}}",
            kModulusByZero));
  }
  add("torcharrow_floordiv",
      {REAL(), REAL()},
      plain,
      "float torcharrow_floordiv(float a, float b) { return floorf(a / b); }");
  add("torcharrow_floordiv",
      {DOUBLE(), DOUBLE()},
      plain,
      "double torcharrow_floordiv(double a, double b) { return floor(a / b); }");
  add("torcharrow_floormod",
      {REAL(), REAL()},
      plain,
      "float torcharrow_floormod(float a, float b) { return a - floorf(a / b) * b; }");
  add("torcharrow_floormod",
      {DOUBLE(), DOUBLE()},
      plain,
      "double torcharrow_floormod(double a, double b) { return a - floor(a / b) * b; }");
}

void registerCasts() {
  const FunctionMetadata plain;
  for (const auto& type : numericTypes()) {
    add("cast_to_double",
        {type},
        plain,
        "double cast_to_double($1$ x) { return static_cast<double>(x); }");
  }
  for (const auto& type : integralTypes()) {
    add("cast_to_bigint",
        {type},
        plain,
        "int64_t cast_to_bigint($1$ x) { return x; }");
  }
  for (const auto& type : std::vector<TypePtr>{REAL(), DOUBLE()}) {
    add("cast_to_bigint",
        {type},
        withStatus(false),
        fmt::format(
            "int64_t cast_to_bigint(" DPP_STATUS_ARGS ", $1$ x) {{\n"
            "  int64_t result = 0;\n"
            "  if (!dppRoundToBigint(x, result)) {{\n"
            "    setError(shared, laneStatus, errorSink, {});\n"
            "  }}\n"
            "  return result;\n"
            "}}",
            kCastOutOfRange));
  }
}

// log_id_list_feature_to_scuba(user rid, query time, id list, client id,
// feature name, Scuba table, sample rate[, request id, viewer id]) returns
// the id list. The sampled Scuba logging is a host side effect left out.
void registerScubaLogging() {
  const std::vector<TypePtr> base = {
      ARRAY(BIGINT()),
      ARRAY(BIGINT()),
      ARRAY(BIGINT()),
      VARCHAR(),
      VARCHAR(),
      VARCHAR(),
      INTEGER()};
  auto withExtra = base;
  withExtra.push_back(VARCHAR());
  withExtra.push_back(BIGINT());
  const FunctionMetadata plain;
  for (const auto& types : {base, withExtra}) {
    std::string params;
    for (auto i = 1; i <= types.size(); ++i) {
      params += fmt::format("{}${}$ a{}", i == 1 ? "" : ", ", i, i);
    }
    add("log_id_list_feature_to_scuba",
        types,
        plain,
        fmt::format(
            "$R$ log_id_list_feature_to_scuba({}) {{ return a3; }}", params));
  }
}

void registerMessages() {
  waveRegistry().registerMessage(
      kSizeMismatch, "inputArray size doesn't match with multiplyArray size");
  waveRegistry().registerMessage(kDivisionByZero, "division by zero");
  waveRegistry().registerMessage(kModulusByZero, "Cannot divide by 0");
  waveRegistry().registerMessage(
      kNegativeRepeat, "array_repeat count must be nonnegative");
  waveRegistry().registerMessage(
      kCastOutOfRange, "Cannot cast to BIGINT: value out of range");
}

} // namespace

void registerDppWaveFunctions() {
  static std::once_flag once;
  std::call_once(once, []() {
    wave::registerHeader(kDeviceHeader);
    registerArrayMultiply();
    registerArrayFunctions();
    registerTorchArrowFunctions();
    registerCasts();
    registerScubaLogging();
    registerMessages();
  });
}

} // namespace facebook::velox::fb_dpp
