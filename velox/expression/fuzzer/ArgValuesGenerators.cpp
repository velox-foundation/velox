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

#include "velox/expression/fuzzer/ArgValuesGenerators.h"

#include <algorithm>
#include <cmath>

#include "velox/common/fuzzer/ConstrainedGenerators.h"
#include "velox/common/fuzzer/Utils.h"
#include "velox/core/Expressions.h"
#include "velox/functions/prestosql/S2CellOperations.h"
#include "velox/functions/prestosql/types/JsonType.h"
#include "velox/vector/fuzzer/VectorFuzzer.h"

namespace facebook::velox::fuzzer {

namespace {

const std::vector<TypePtr>& jsonScalarTypes() {
  static const std::vector<TypePtr> kScalarTypes{
      BOOLEAN(),
      TINYINT(),
      SMALLINT(),
      INTEGER(),
      BIGINT(),
      REAL(),
      DOUBLE(),
      VARCHAR(),
      VARBINARY(),
      TIMESTAMP(),
  };
  return kScalarTypes;
}

} // namespace

std::vector<core::TypedExprPtr> JsonParseArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);

  // Populate state.customInputGenerators_ for the argument that requires custom
  // generation. A nullptr should be added at state.customInputGenerators_[i] if
  // the i-th argument does not require custom input generation.
  const auto representedType =
      facebook::velox::randType(rng, jsonScalarTypes(), 3);
  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;
  state.customInputGenerators_.emplace_back(
      std::make_shared<fuzzer::JsonInputGenerator>(
          seed,
          signature.args[0],
          nullRatio,
          fuzzer::getRandomInputGenerator(seed, representedType, nullRatio),
          true));

  // Populate inputExpressions_ for the argument that requires custom
  // generation. A nullptr should be added at inputExpressions[i] if the i-th
  // argument does not require custom input generation.
  std::vector<core::TypedExprPtr> inputExpressions{
      signature.args.size(), nullptr};
  inputExpressions[0] = std::make_shared<core::FieldAccessTypedExpr>(
      signature.args[0], state.inputRowNames_.back());
  return inputExpressions;
};

std::vector<core::TypedExprPtr> StringEscapeArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);

  const auto representedType = facebook::velox::randType(rng, 0);
  const auto seed = static_cast<size_t>(rand<uint32_t>(rng));
  const auto nullRatio = options.nullRatio;

  state.customInputGenerators_.emplace_back(
      std::make_shared<RandomInputGenerator<StringView>>(
          seed,
          signature.args[0],
          nullRatio,
          20,
          std::vector<UTF8CharList>{
              UTF8CharList::ASCII,
              UTF8CharList::UNICODE_CASE_SENSITIVE,
              UTF8CharList::EXTENDED_UNICODE,
              UTF8CharList::MATHEMATICAL_SYMBOLS},
          RandomStrVariationOptions{
              0.5, // controlCharacterProbability
              0.5, // escapeStringProbability
              0.1, // truncateProbability
          }));

  // Populate inputExpressions_ for the argument that requires custom
  // generation. A nullptr should be added at inputExpressions[i] if the i-th
  // argument does not require custom input generation.
  std::vector<core::TypedExprPtr> inputExpressions{
      signature.args.size(), nullptr};
  inputExpressions[0] = std::make_shared<core::FieldAccessTypedExpr>(
      signature.args[0], state.inputRowNames_.back());
  return inputExpressions;
};

std::vector<core::TypedExprPtr> PhoneNumberArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  populateInputTypesAndNames(signature, state);

  const auto representedType = facebook::velox::randType(rng, 0);
  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;
  std::vector<core::TypedExprPtr> inputExpressions;

  if (functionName_ == "fb_phone_region_code") {
    // Populate state.customInputGenerators_ and inputExpressions with custom
    // input generator for required phone number string field
    VELOX_CHECK_GE(signature.args.size(), 1);
    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::PhoneNumberInputGenerator>(
            seed, signature.args[0], nullRatio));

    VELOX_CHECK_GE(state.inputRowNames_.size(), 1);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0],
            signature.args.size() == 1
                ? state.inputRowNames_.back()
                : state.inputRowNames_[state.inputRowNames_.size() - 2]));

    //  Populate state.customInputGenerators_ and inputExpressions with nullptr
    //  for inputs that do not require custom input generators
    if (signature.args.size() == 2) {
      state.customInputGenerators_.emplace_back(nullptr);
      inputExpressions.emplace_back(nullptr);
    }
  } else if (functionName_ == "fb_canonicalize_phone_number") {
    VELOX_CHECK_GE(signature.args.size(), 1);
    // Populate state.customInputGenerators_ and inputExpressions with custom
    // input generator for required phone number string field
    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::PhoneNumberInputGenerator>(
            seed, signature.args[0], nullRatio));

    VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size());
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0],
            signature.args.size() == 1
                ? state.inputRowNames_.back()
                : state.inputRowNames_
                      [state.inputRowNames_.size() - signature.args.size()]));

    for (int i = 1; i < signature.args.size(); i++) {
      if (i == 1) {
        // For country code, use a random string generator with ASCII, UTF8
        // specifying max length to be greater than 2 (max length of country
        // code)
        state.customInputGenerators_.emplace_back(
            std::make_shared<RandomInputGenerator<StringView>>(
                seed,
                signature.args[i],
                nullRatio,
                4,
                std::vector<UTF8CharList>{
                    UTF8CharList::ASCII,
                    UTF8CharList::UNICODE_CASE_SENSITIVE}));
      } else {
        // For phoneFormat, use a random string generator with ASCII, UTF8,
        // MATHEMATICAL_SYMBOLS. Specify max length to be greater than 12 to
        // have enough randomization yet not too long
        state.customInputGenerators_.emplace_back(
            std::make_shared<RandomInputGenerator<StringView>>(
                seed,
                signature.args[i],
                nullRatio,
                12,
                std::vector<UTF8CharList>{
                    UTF8CharList::ASCII,
                    UTF8CharList::UNICODE_CASE_SENSITIVE,
                    UTF8CharList::EXTENDED_UNICODE,
                    UTF8CharList::MATHEMATICAL_SYMBOLS}));
      }
      VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size() - i);
      inputExpressions.emplace_back(
          std::make_shared<core::FieldAccessTypedExpr>(
              signature.args[i],
              state.inputRowNames_
                  [state.inputRowNames_.size() + i - signature.args.size()]));
    }
  }
  return inputExpressions;
}

std::vector<core::TypedExprPtr> JsonExtractArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 2);
  std::vector<core::TypedExprPtr> inputExpressions;

  for (auto i = 0; i < signature.args.size(); ++i) {
    state.inputRowTypes_.emplace_back(signature.args[i]);
    state.inputRowNames_.emplace_back(
        fmt::format("c{}", state.inputRowTypes_.size() - 1));
    inputExpressions.push_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[i], state.inputRowNames_.back()));
  }

  const auto nullRatio = options.nullRatio;
  const auto seed = rand<uint32_t>(rng);
  const auto maxContainerSize = rand<uint32_t>(rng, 0, 10);
  TypePtr representedType;
  std::vector<variant> mapKeys;
  // 60% of times generate VARCHAR map keys, otherwise generate BIGINT map keys.
  if (coinToss(rng, 0.6)) {
    representedType = facebook::velox::fuzzer::randType(
        rng, jsonScalarTypes(), 3, {VARCHAR()});
    RandomInputGenerator<StringView> mapKeyGenerator{seed, VARCHAR(), 0.0, 10};
    for (auto i = 0; i < maxContainerSize + 2; ++i) {
      mapKeys.push_back(mapKeyGenerator.generate());
    }
  } else {
    representedType = facebook::velox::fuzzer::randType(
        rng, jsonScalarTypes(), 3, {BIGINT()});
    RandomInputGenerator<int64_t> mapKeyGenerator{seed, BIGINT(), 0.0};
    for (auto i = 0; i < maxContainerSize + 2; ++i) {
      mapKeys.push_back(mapKeyGenerator.generate());
    }
  }

  state.customInputGenerators_.emplace_back(
      std::make_shared<fuzzer::JsonInputGenerator>(
          seed,
          signature.args[0],
          nullRatio,
          fuzzer::getRandomInputGenerator(
              seed, representedType, nullRatio, mapKeys, maxContainerSize),
          true));
  state.customInputGenerators_.emplace_back(
      std::make_shared<fuzzer::JsonPathGenerator>(
          seed,
          signature.args[1],
          nullRatio,
          representedType,
          mapKeys,
          maxContainerSize,
          true));
  return inputExpressions;
}

std::vector<core::TypedExprPtr> CastVarcharAndJsonArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);
  std::vector<core::TypedExprPtr> inputExpressions;

  // Use default input generation for non-varchar inputs.
  if (signature.args[0]->kind() != TypeKind::VARCHAR) {
    state.customInputGenerators_.emplace_back(nullptr);
    inputExpressions.emplace_back(nullptr);
  }
  // Use custom input generation for varchar.
  // This will be used to test casting to primitive and complex types.
  else {
    const auto seed = rand<uint32_t>(rng);
    const auto nullRatio = options.nullRatio;

    // Populate state.customInputGenerators_ and inputExpressions for inputs
    // that require custom input generators. Casting to complex type should
    // require JSON as input.
    if (isJsonType(signature.args[0])) {
      state.customInputGenerators_.emplace_back(
          std::make_shared<fuzzer::JsonInputGenerator>(
              seed,
              signature.args[0],
              nullRatio,
              fuzzer::getRandomInputGenerator(
                  seed, signature.returnType, nullRatio),
              true));
    } else {
      VELOX_CHECK(signature.args[0]->isPrimitiveType());
      state.customInputGenerators_.emplace_back(
          std::make_shared<fuzzer::CastVarcharInputGenerator>(
              seed, signature.args[0], nullRatio, signature.returnType));
    }

    VELOX_CHECK_GE(signature.args.size(), 1);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0], state.inputRowNames_.back()));
  }

  return inputExpressions;
}

std::vector<core::TypedExprPtr> QDigestArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  populateInputTypesAndNames(signature, state);
  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;
  std::vector<core::TypedExprPtr> inputExpressions;
  VELOX_CHECK_GE(signature.args.size(), 2);
  const std::vector<std::string> functionNames = {
      "value_at_quantile",
      "values_at_quantiles",
      "quantile_at_value",
      "scale_qdigest",
      "fb_truncated_mean"};
  if (std::find(functionNames.begin(), functionNames.end(), functionName_) ==
      functionNames.end()) {
    return inputExpressions;
  }
  VELOX_CHECK_GE(state.inputRowNames_.size(), 2);

  const auto& qDigestType = [&signature]() -> TypePtr {
    const auto& typeStr = signature.args[0]->toString();
    if (typeStr.find("QDIGEST(BIGINT)") != std::string::npos) {
      return BIGINT();
    } else if (typeStr.find("QDIGEST(DOUBLE)") != std::string::npos) {
      return DOUBLE();
    } else if (typeStr.find("QDIGEST(REAL)") != std::string::npos) {
      return REAL();
    }
    VELOX_UNREACHABLE("Unsupported QDigest type: {}", typeStr);
  };

  state.customInputGenerators_.emplace_back(
      std::make_shared<fuzzer::QDigestInputGenerator>(
          seed, signature.args[0], nullRatio, qDigestType()));
  VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size());
  inputExpressions.emplace_back(
      std::make_shared<core::FieldAccessTypedExpr>(
          signature.args[0],
          signature.args.size() == 1
              ? state.inputRowNames_.back()
              : state.inputRowNames_
                    [state.inputRowNames_.size() - signature.args.size()]));

  // Add null generators for remaining arguments
  for (size_t i = 1; i < signature.args.size(); i++) {
    state.customInputGenerators_.emplace_back(nullptr);
    VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size() - i);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[i],
            state.inputRowNames_
                [state.inputRowNames_.size() + i - signature.args.size()]));
  }
  return inputExpressions;
}

std::vector<core::TypedExprPtr> URLArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);
  std::vector<core::TypedExprPtr> inputExpressions;

  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;

  // Only URL part of input should have URL input generation.
  state.customInputGenerators_.emplace_back(
      std::make_shared<fuzzer::URLInputGenerator>(
          seed,
          signature.args[0],
          nullRatio,
          signature.name,
          std::vector<std::string>(
              {"url_extract_query",
               "url_extract_path",
               "url_extract_host",
               "url_extract_protocol"}),
          std::vector<std::string>(
              {"url_extract_path",
               "url_extract_fragment",
               "url_extract_query",
               "url_extract_protocol",
               "url_extract_host"})));

  VELOX_CHECK_GE(signature.args.size(), 1);
  inputExpressions.emplace_back(
      std::make_shared<core::FieldAccessTypedExpr>(
          signature.args[0], state.inputRowNames_.back()));

  // Add null generators for remaining arguments
  for (size_t i = 1; i < signature.args.size(); i++) {
    state.customInputGenerators_.emplace_back(nullptr);
    VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size() - i);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[i],
            state.inputRowNames_
                [state.inputRowNames_.size() + i - signature.args.size()]));
  }

  return inputExpressions;
}

std::vector<core::TypedExprPtr> TDigestArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);
  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;
  std::vector<core::TypedExprPtr> inputExpressions;
  const std::vector<std::string> functionNames = {
      "value_at_quantile",
      "values_at_quantiles",
      "scale_tdigest",
      "quantile_at_value",
      "quantiles_at_values",
      "destructure_tdigest",
      "trimmed_mean"};
  if (std::find(functionNames.begin(), functionNames.end(), functionName_) !=
      functionNames.end()) {
    // Handle first argument (TDigest)
    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::TDigestInputGenerator>(
            seed, signature.args[0], nullRatio));
    VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size());
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0],
            signature.args.size() == 1
                ? state.inputRowNames_.back()
                : state.inputRowNames_
                      [state.inputRowNames_.size() - signature.args.size()]));
    // Add null generators for remaining arguments
    for (size_t i = 1; i < signature.args.size(); i++) {
      state.customInputGenerators_.emplace_back(nullptr);
      VELOX_CHECK_GE(state.inputRowNames_.size(), signature.args.size() - i);
      inputExpressions.emplace_back(
          std::make_shared<core::FieldAccessTypedExpr>(
              signature.args[i],
              state.inputRowNames_
                  [state.inputRowNames_.size() + i - signature.args.size()]));
    }
  }
  return inputExpressions;
}

std::vector<core::TypedExprPtr> UnifiedDigestArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 1);
  const auto& argType = signature.args[0];

  if (argType->toString().find("TDIGEST") != std::string::npos) {
    return tdigestGenerator_.generate(signature, options, rng, state);

  } else if (argType->toString().find("QDIGEST") != std::string::npos) {
    return qdigestGenerator_.generate(signature, options, rng, state);
  }

  VELOX_UNREACHABLE("Unsupported digest type");
}

std::vector<core::TypedExprPtr>
FbDedupNormalizeTextArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_LE(signature.args.size(), 2);
  populateInputTypesAndNames(signature, state);

  const auto seed = static_cast<size_t>(rand<uint32_t>(rng));
  const auto nullRatio = options.nullRatio;

  // Add custom input generator for the first argument (text)
  state.customInputGenerators_.emplace_back(
      std::make_shared<RandomInputGenerator<StringView>>(
          seed,
          signature.args[0],
          nullRatio,
          20,
          std::vector<UTF8CharList>{
              UTF8CharList::ASCII,
              UTF8CharList::UNICODE_CASE_SENSITIVE,
              UTF8CharList::EXTENDED_UNICODE,
              UTF8CharList::MATHEMATICAL_SYMBOLS},
          RandomStrVariationOptions{
              /*controlCharacterProbability=*/0.5,
              /*escapeStringProbability=*/0.5,
              /*truncateProbability=*/0.2,
          }));

  // Populate inputExpressions_ for the argument that requires custom
  // generation. A nullptr should be added at inputExpressions[i] if the i-th
  // argument does not require custom input generation.
  std::vector<core::TypedExprPtr> inputExpressions{
      signature.args.size(), nullptr};

  // First argument (text) - use FieldAccessTypedExpr
  inputExpressions[0] = std::make_shared<core::FieldAccessTypedExpr>(
      signature.args[0], state.inputRowNames_.back());

  // Second argument (normalization form) - Add an INVALID form
  if (signature.args.size() > 1) {
    // Add null generator for second argument if it exists
    state.customInputGenerators_.emplace_back(nullptr);

    static const std::vector<std::string> testForms = {
        "NFC", "NFD", "NFKC", "NFKD", "INVALID"};

    auto index = rand<uint64_t>(rng, 0, testForms.size() - 1);
    inputExpressions[1] = std::make_shared<core::ConstantTypedExpr>(
        VARCHAR(), variant(testForms[index]));
  }

  return inputExpressions;
}

std::vector<core::TypedExprPtr> AtTimezoneArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 2);
  populateInputTypesAndNames(signature, state);

  std::vector<core::TypedExprPtr> inputExpressions{
      signature.args.size(), nullptr};

  // First argument - use default generation (TIMESTAMP, TIMESTAMP WITH TIME
  // ZONE or TIME WITH TIME ZONE).
  state.customInputGenerators_.emplace_back(nullptr);
  inputExpressions[0] = std::make_shared<core::FieldAccessTypedExpr>(
      signature.args[0], state.inputRowNames_[state.inputRowNames_.size() - 2]);

  // Second argument - constrain to valid timezone offset formats
  // Valid formats: "+HH:mm" or "-HH:mm" (Presto-compatible)
  // Offset range: -14:00 to +14:00
  // Uses shared timezone generation utility (25% frequently used, 75% random)
  state.customInputGenerators_.emplace_back(nullptr);

  // Generate random timezone offset and convert to string
  int16_t offsetMinutes = generateRandomTimezoneOffset(rng);
  std::string timezoneString = timezoneOffsetToString(offsetMinutes);
  inputExpressions[1] = std::make_shared<core::ConstantTypedExpr>(
      VARCHAR(), variant(timezoneString));

  return inputExpressions;
}

std::vector<core::TypedExprPtr> SetDigestArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  populateInputTypesAndNames(signature, state);
  const auto seed = rand<uint32_t>(rng);
  const auto nullRatio = options.nullRatio;
  std::vector<core::TypedExprPtr> inputExpressions;

  VELOX_CHECK_GE(signature.args.size(), 1);
  VELOX_CHECK_LE(signature.args.size(), 2);

  const std::vector<std::string> singleArgFunctions = {
      "hash_counts", "cardinality"};
  const std::vector<std::string> twoArgFunctions = {
      "jaccard_index", "intersection_cardinality"};

  if (std::find(
          singleArgFunctions.begin(),
          singleArgFunctions.end(),
          functionName_) != singleArgFunctions.end()) {
    // Functions with one SetDigest input
    VELOX_CHECK_EQ(signature.args.size(), 1);

    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::SetDigestInputGenerator>(
            seed, signature.args[0], nullRatio));

    VELOX_CHECK_GE(state.inputRowNames_.size(), 1);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0], state.inputRowNames_.back()));
  } else if (
      std::find(
          twoArgFunctions.begin(), twoArgFunctions.end(), functionName_) !=
      twoArgFunctions.end()) {
    // Functions with two SetDigest inputs
    VELOX_CHECK_EQ(signature.args.size(), 2);

    // First SetDigest input
    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::SetDigestInputGenerator>(
            seed, signature.args[0], nullRatio));

    VELOX_CHECK_GE(state.inputRowNames_.size(), 2);
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[0],
            state.inputRowNames_[state.inputRowNames_.size() - 2]));

    // Second SetDigest input
    state.customInputGenerators_.emplace_back(
        std::make_shared<fuzzer::SetDigestInputGenerator>(
            seed + 1, signature.args[1], nullRatio));

    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[1],
            state.inputRowNames_[state.inputRowNames_.size() - 1]));
  }
  return inputExpressions;
}

#ifdef VELOX_ENABLE_GEO
namespace {

// Generates a random valid S2 cell ID.
// Picks random face (0-5), level (0-30), and Hilbert curve position.
// S2CellId::FromFacePosLevel clamps the position, so any uint64_t is safe.
int64_t randomS2CellId(FuzzerGenerator& rng) {
  auto face = static_cast<int>(rand<uint64_t>(rng, 0, 5));
  auto level = static_cast<int>(rand<uint64_t>(rng, 0, 30));
  auto position = rand<uint64_t>(rng);
  return functions::S2CellOp::cellIdFromFacePositionLevel(
      face, position, level);
}

} // namespace

std::vector<core::TypedExprPtr> S2CellIdArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& /*options*/,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);

  std::vector<core::TypedExprPtr> inputExpressions{
      signature.args.size(), nullptr};
  VELOX_CHECK(!inputExpressions.empty());

  // Generate valid constants for each argument based on type:
  // BIGINT arguments are cell IDs, INTEGER arguments are levels (0-30).
  for (size_t i = 0; i < inputExpressions.size(); ++i) {
    state.customInputGenerators_.emplace_back(nullptr);
    if (signature.args.at(i)->kind() == TypeKind::BIGINT) {
      inputExpressions[i] = std::make_shared<core::ConstantTypedExpr>(
          BIGINT(), variant(randomS2CellId(rng)));
    } else if (signature.args.at(i)->kind() == TypeKind::INTEGER) {
      auto level = static_cast<int32_t>(rand<uint64_t>(rng, 0, 30));
      inputExpressions[i] =
          std::make_shared<core::ConstantTypedExpr>(INTEGER(), variant(level));
    }
  }

  return inputExpressions;
}

std::vector<core::TypedExprPtr> S2CellTokenArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& /*options*/,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 1);
  populateInputTypesAndNames(signature, state);

  std::vector<core::TypedExprPtr> inputExpressions{1, nullptr};

  // Generate a random valid cell ID, then convert to token.
  auto token = functions::S2CellOp::toToken(randomS2CellId(rng));
  state.customInputGenerators_.emplace_back(nullptr);
  inputExpressions[0] =
      std::make_shared<core::ConstantTypedExpr>(VARCHAR(), variant(token));

  return inputExpressions;
}
#endif // VELOX_ENABLE_GEO

std::vector<core::TypedExprPtr> InverseFCdfArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_EQ(signature.args.size(), 3);
  populateInputTypesAndNames(signature, state);

  // Draw the upper bound of the degrees of freedom from the powers of ten up
  // to 1e6. A single uniform range up to 1e6 would almost never produce the
  // small values that real queries use.
  const auto maxDegreesOfFreedom = std::pow(10.0, rand<int32_t>(rng, 0, 6));
  const std::vector<double> maxValues{
      maxDegreesOfFreedom,
      maxDegreesOfFreedom,
      1.0,
  };

  const auto firstColumn = state.inputRowNames_.size() - signature.args.size();
  std::vector<core::TypedExprPtr> inputExpressions;
  for (size_t i = 0; i < signature.args.size(); ++i) {
    state.customInputGenerators_.emplace_back(
        std::make_shared<RangeConstrainedGenerator<double>>(
            rand<uint32_t>(rng),
            signature.args[i],
            options.nullRatio,
            0.0,
            maxValues[i]));
    inputExpressions.emplace_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            signature.args[i], state.inputRowNames_[firstColumn + i]));
  }
  return inputExpressions;
}

std::vector<core::TypedExprPtr> LevenshteinArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 2);
  VELOX_CHECK_LE(signature.args.size(), 3);
  populateInputTypesAndNames(signature, state);

  // Keeps the product of the two lengths within 1,000,000, the combined size
  // that Presto's levenshtein_distance accepts.
  static constexpr size_t kMaxLength = 1'000;

  const auto firstColumn = state.inputRowNames_.size() - signature.args.size();
  const auto column = [&](size_t index) {
    return std::make_shared<core::FieldAccessTypedExpr>(
        signature.args[index], state.inputRowNames_[firstColumn + index]);
  };
  const auto boundedString = [&](size_t index) {
    return std::make_shared<RandomInputGenerator<StringView>>(
        rand<uint32_t>(rng),
        signature.args[index],
        options.nullRatio,
        kMaxLength);
  };

  state.customInputGenerators_.emplace_back(boundedString(0));
  state.customInputGenerators_.emplace_back(boundedString(1));
  std::vector<core::TypedExprPtr> inputExpressions{column(0), column(1)};

  // The optional threshold does not affect the cost, so it keeps the default
  // random values.
  if (signature.args.size() == 3) {
    state.customInputGenerators_.emplace_back(nullptr);
    inputExpressions.emplace_back(column(2));
  }
  return inputExpressions;
}

namespace {
constexpr size_t kPatternPoolSize = 4;
const std::vector<variant>& regexPatterns() {
  static const std::vector<variant> patterns{
      "[a-z]+", "[0-9]+", "abc", "a", "^abc", "c$", "(ab)+", "a|b"};
  return patterns;
}
} // namespace

RegexArgValuesGenerator::RegexArgValuesGenerator(uint64_t maxCompiledRegexes) {
  VELOX_CHECK_GE(
      maxCompiledRegexes,
      kPatternPoolSize,
      "Regex cache must fit the pattern pool");
}

void RegexArgValuesGenerator::constrainLambdaArguments(
    std::vector<core::TypedExprPtr>& inputs,
    FuzzerGenerator& rng,
    double /*nullRatio*/) const {
  const auto& patterns = regexPatterns();
  inputs.at(1) = std::make_shared<core::ConstantTypedExpr>(
      VARCHAR(), patterns[rand<size_t>(rng, 0, patterns.size() - 1)]);
}

std::vector<core::TypedExprPtr> RegexArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  VELOX_CHECK_GE(signature.args.size(), 2);
  VELOX_CHECK_LE(signature.args.size(), 4);

  std::vector<core::TypedExprPtr> inputs;
  const auto addColumn = [&](const std::vector<variant>& values) {
    const auto& type = signature.args[inputs.size()];
    state.inputRowNames_.push_back(
        fmt::format("c{}", state.inputRowTypes_.size()));
    state.inputRowTypes_.push_back(type);
    state.customInputGenerators_.push_back(
        std::make_shared<SetConstrainedGenerator>(
            rand<uint32_t>(rng), type, values, options.nullRatio));
    inputs.push_back(
        std::make_shared<core::FieldAccessTypedExpr>(
            type, state.inputRowNames_.back()));
  };

  if (coinToss(rng, 0.5)) {
    inputs.push_back(nullptr);
  } else {
    addColumn({"!abc123", "!!!", "éabc", "abc abc", "123", ""});
  }
  auto patterns = regexPatterns();
  const bool literal = coinToss(rng, 0.5);
  const auto count = literal ? 1 : kPatternPoolSize;
  // Sample without replacement using the fuzzer RNG so replay is independent
  // of the standard library's shuffle implementation.
  for (size_t i = 0; i < count; ++i) {
    std::swap(patterns[i], patterns[rand<size_t>(rng, i, patterns.size() - 1)]);
  }
  if (literal) {
    inputs.push_back(
        std::make_shared<core::ConstantTypedExpr>(
            signature.args[1], patterns.front()));
  } else {
    // Both batches sample from the same bounded pool.
    patterns.resize(count);
    if (coinToss(rng, 0.1)) {
      // An unmatched bracket deliberately triggers a row error under TRY.
      patterns.back() = variant("[");
    }
    addColumn(patterns);
  }
  if (signature.args.size() >= 3) {
    if (coinToss(rng, 0.5)) {
      inputs.push_back(nullptr);
    } else {
      addColumn({"X", ""});
    }
  }
  if (signature.args.size() == 4) {
    // Spark positions start at one. Include zero to exercise errors under TRY.
    addColumn(
        coinToss(rng, 0.1) ? std::vector<variant>{0, 1, 2, 4, 10}
                           : std::vector<variant>{1, 2, 4, 10});
  }
  return inputs;
}

namespace {

// Include both optimized patterns and patterns that need the regex cache.
// Escaped wildcards are valid with either escape character.
const std::vector<variant> kLikePatterns{
    "",
    "%",
    "_",
    "abc",
    "a%",
    "%é%",
    "a%b",
    "a_b",
    "a!%b",
    "a#_b"};
const std::vector<variant> kLikeEscapes{"!", "#"};

void setLikeConstants(
    std::vector<core::TypedExprPtr>& inputs,
    FuzzerGenerator& rng,
    double nullRatio) {
  // Constant arguments bypass LikeGeneric's cache. Exercise arbitrary
  // strings and invalid escapes here without expanding the dynamic domain.
  const auto literal = [](variant value) {
    return std::make_shared<core::ConstantTypedExpr>(
        VARCHAR(), std::move(value));
  };
  const auto pick = [&](const std::vector<variant>& values) {
    if (coinToss(rng, 0.2)) {
      return literal(
          RandomInputGenerator<StringView>(rand<uint32_t>(rng), VARCHAR(), 0.0)
              .generate());
    }
    return literal(values[rand<size_t>(rng, 0, values.size() - 1)]);
  };
  const bool nullPattern = coinToss(rng, nullRatio);
  const bool nullEscape = inputs.size() == 3 && coinToss(rng, nullRatio);
  if (inputs.size() == 3 && !nullPattern && !nullEscape &&
      coinToss(rng, 0.25)) {
    // Exercise a dangling escape or an invalid length on non-null pairs.
    inputs[1] = literal("a!");
    inputs[2] = literal(coinToss(rng, 0.5) ? "!" : "!!");
    return;
  }
  inputs[1] = nullPattern ? literal(variant::null(TypeKind::VARCHAR))
                          : pick(kLikePatterns);
  if (inputs.size() == 3) {
    inputs[2] = nullEscape ? literal(variant::null(TypeKind::VARCHAR))
                           : pick(kLikeEscapes);
  }
}

} // namespace

void LikeArgValuesGenerator::constrainLambdaArguments(
    std::vector<core::TypedExprPtr>& inputs,
    FuzzerGenerator& rng,
    double nullRatio) const {
  setLikeConstants(inputs, rng, nullRatio);
}

std::vector<core::TypedExprPtr> LikeArgValuesGenerator::generate(
    const CallableSignature& signature,
    const VectorFuzzer::Options& options,
    FuzzerGenerator& rng,
    ExpressionFuzzerState& state) {
  const auto arity = signature.args.size();
  VELOX_CHECK(arity == 2 || arity == 3);
  // Leave the subject to ExpressionFuzzer, including nested expressions.
  std::vector<core::TypedExprPtr> inputs(arity);
  const bool literalPattern = maxCompiledRegexes_ == 0 || coinToss(rng, 0.5);
  const bool literalEscape =
      arity == 2 || maxCompiledRegexes_ == 0 || coinToss(rng, 0.5);
  if (literalPattern && literalEscape) {
    setLikeConstants(inputs, rng, options.nullRatio);
    return inputs;
  }

  const auto addColumn = [&](const std::vector<variant>& values) {
    auto name = fmt::format("c{}", state.inputRowTypes_.size());
    state.inputRowNames_.push_back(name);
    state.inputRowTypes_.push_back(VARCHAR());
    state.customInputGenerators_.push_back(
        std::make_shared<SetConstrainedGenerator>(
            rand<uint32_t>(rng), VARCHAR(), values, options.nullRatio));
    return std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), name);
  };

  // LikeGeneric caches (pattern, escape) across batches. Bound the Cartesian
  // product once per call so peeling cannot change which rows hit the limit.
  const auto numEscapes = !literalEscape
      ? std::min<uint64_t>(kLikeEscapes.size(), maxCompiledRegexes_)
      : 1;
  auto patterns = kLikePatterns;
  // Use the same Boost distribution on all platforms for the shared RNG.
  for (size_t i = patterns.size(); i > 1; --i) {
    std::swap(patterns[i - 1], patterns[rand<size_t>(rng, 0, i - 1)]);
  }
  patterns.resize(
      std::min<uint64_t>(patterns.size(), maxCompiledRegexes_ / numEscapes));
  const auto argument = [&](const std::vector<variant>& values,
                            bool literal) -> core::TypedExprPtr {
    if (!literal) {
      return addColumn(values);
    }
    return std::make_shared<core::ConstantTypedExpr>(
        VARCHAR(),
        coinToss(rng, options.nullRatio)
            ? variant::null(TypeKind::VARCHAR)
            : values[rand<size_t>(rng, 0, values.size() - 1)]);
  };
  inputs[1] = argument(patterns, literalPattern);
  if (arity == 3) {
    auto escapes = kLikeEscapes;
    if (!literalEscape) {
      escapes.resize(numEscapes);
    }
    // Choose once per call so some batches compare values without TRY.
    // LikeGeneric rejects invalid lengths before looking up a cache key.
    if (!literalEscape && coinToss(rng, 0.5)) {
      escapes.emplace_back("!!");
    }
    inputs[2] = argument(escapes, literalEscape);
  }
  return inputs;
}

} // namespace facebook::velox::fuzzer
