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

#include "velox/functions/lib/MatchFunction.h"

namespace facebook::velox::functions {
namespace {

class AllMatchFunction : public ArrayMatchFunction<true, false> {};
class AnyMatchFunction : public ArrayMatchFunction<false, true> {};
class NoneMatchFunction : public ArrayMatchFunction<true, true> {};

template <bool initialValue, bool earlyReturn>
class MapKeysMatchFunction
    : public MatchFunction<MapVector, initialValue, earlyReturn> {
 protected:
  MapVectorPtr flattenContainer(
      const SelectivityVector& rows,
      const VectorPtr& input,
      DecodedVector& decodedInput) const override {
    return flattenMap(rows, input, decodedInput);
  }

  const VectorPtr& lambdaArgument(
      const MapVectorPtr& flatContainer) const override {
    return flatContainer->mapKeys();
  }
};

class AllKeysMatchFunction : public MapKeysMatchFunction<true, false> {};
class AnyKeysMatchFunction : public MapKeysMatchFunction<false, true> {};
class NoKeysMatchFunction : public MapKeysMatchFunction<true, true> {};

template <bool initialValue, bool earlyReturn>
class MapValuesMatchFunction
    : public MatchFunction<MapVector, initialValue, earlyReturn> {
 protected:
  MapVectorPtr flattenContainer(
      const SelectivityVector& rows,
      const VectorPtr& input,
      DecodedVector& decodedInput) const override {
    return flattenMap(rows, input, decodedInput);
  }

  const VectorPtr& lambdaArgument(
      const MapVectorPtr& flatContainer) const override {
    return flatContainer->mapValues();
  }
};

class AllValuesMatchFunction : public MapValuesMatchFunction<true, false> {};
class AnyValuesMatchFunction : public MapValuesMatchFunction<false, true> {};
class NoValuesMatchFunction : public MapValuesMatchFunction<true, true> {};

std::vector<std::shared_ptr<exec::FunctionSignature>> signatures() {
  // array(T), function(T) -> boolean
  return {exec::FunctionSignatureBuilder()
              .typeVariable("T")
              .returnType("boolean")
              .argumentType("array(T)")
              .argumentType("function(T, boolean)")
              .build()};
}

std::vector<std::shared_ptr<exec::FunctionSignature>> keysSignatures() {
  // map(K, V), function(K) -> boolean
  return {exec::FunctionSignatureBuilder()
              .typeVariable("K")
              .typeVariable("V")
              .returnType("boolean")
              .argumentType("map(K,V)")
              .argumentType("function(K, boolean)")
              .build()};
}

std::vector<std::shared_ptr<exec::FunctionSignature>> valuesSignatures() {
  // map(K, V), function(V) -> boolean
  return {exec::FunctionSignatureBuilder()
              .typeVariable("K")
              .typeVariable("V")
              .returnType("boolean")
              .argumentType("map(K,V)")
              .argumentType("function(V, boolean)")
              .build()};
}

} // namespace

/// Match functions are null preserving for the array/map argument, but
/// predicate expression may use other fields and may not preserve nulls in
/// these.
///
/// For example, all_match(array[1, 2, 3], x -> x > coalesce(a, 0)) should
/// not return null when 'a' is null.

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_all_match,
    signatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AllMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_any_match,
    signatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AnyMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_none_match,
    signatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<NoneMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_all_keys_match,
    keysSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AllKeysMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_any_keys_match,
    keysSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AnyKeysMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_no_keys_match,
    keysSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<NoKeysMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_any_values_match,
    valuesSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AnyValuesMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_no_values_match,
    valuesSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<NoValuesMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_map_values_all_match,
    valuesSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AllValuesMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_map_values_any_match,
    valuesSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<AnyValuesMatchFunction>());

VELOX_DECLARE_VECTOR_FUNCTION_WITH_METADATA(
    udf_map_values_none_match,
    valuesSignatures(),
    exec::VectorFunctionMetadataBuilder().defaultNullBehavior(false).build(),
    std::make_unique<NoValuesMatchFunction>());

} // namespace facebook::velox::functions
