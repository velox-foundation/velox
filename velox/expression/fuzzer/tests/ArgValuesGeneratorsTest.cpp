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

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>

#include "velox/core/Expressions.h"
#include "velox/expression/fuzzer/ArgValuesGenerators.h"

namespace facebook::velox::fuzzer::test {
namespace {

TEST(ArgValuesGeneratorsTest, inverseFCdf) {
  const CallableSignature signature{
      .name = "inverse_f_cdf",
      .args = {DOUBLE(), DOUBLE(), DOUBLE()},
      .returnType = DOUBLE(),
      .constantArgs = {false, false, false},
  };
  VectorFuzzer::Options options;
  options.nullRatio = 0;

  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  InverseFCdfArgValuesGenerator generator;

  for (auto i = 0; i < 100; ++i) {
    state.reset();
    const auto args = generator.generate(signature, options, rng, state);

    // Every argument must read an input column with a custom generator.
    // Arguments left null would be filled with arbitrary expressions, which
    // can produce degrees of freedom large enough to hang the function.
    ASSERT_EQ(args.size(), 3);
    ASSERT_EQ(state.customInputGenerators_.size(), 3);
    for (auto j = 0; j < 3; ++j) {
      const auto field =
          std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(args[j]);
      ASSERT_NE(field, nullptr);
      EXPECT_EQ(field->name(), state.inputRowNames_[j]);
      ASSERT_NE(state.customInputGenerators_[j], nullptr);
    }

    for (auto j = 0; j < 100; ++j) {
      const auto numerator =
          state.customInputGenerators_[0]->generate().value<double>();
      const auto denominator =
          state.customInputGenerators_[1]->generate().value<double>();
      const auto probability =
          state.customInputGenerators_[2]->generate().value<double>();
      EXPECT_GE(numerator, 0);
      EXPECT_LE(numerator, 1'000'000);
      EXPECT_GE(denominator, 0);
      EXPECT_LE(denominator, 1'000'000);
      EXPECT_GE(probability, 0);
      EXPECT_LE(probability, 1);
    }
  }
}

TEST(ArgValuesGeneratorsTest, round) {
  VectorFuzzer::Options options;
  options.nullRatio = 0;

  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  RoundArgValuesGenerator generator;

  {
    const CallableSignature signature{
        .name = "round",
        .args = {DOUBLE()},
        .returnType = DOUBLE(),
        .constantArgs = {false},
    };
    state.reset();
    const auto inputs = generator.generate(signature, options, rng, state);
    ASSERT_EQ(inputs.size(), 1);
    EXPECT_EQ(inputs[0], nullptr);
    EXPECT_TRUE(state.inputRowNames_.empty());
  }

  const CallableSignature signature{
      .name = "round",
      .args = {DOUBLE(), INTEGER()},
      .returnType = DOUBLE(),
      .constantArgs = {false, false},
  };
  constexpr int kNumScales = 1'000;
  int numSmallScales = 0;
  int32_t minScale = std::numeric_limits<int32_t>::max();
  int32_t maxScale = std::numeric_limits<int32_t>::min();
  for (auto i = 0; i < kNumScales; ++i) {
    state.reset();
    const auto inputs = generator.generate(signature, options, rng, state);

    ASSERT_EQ(inputs.size(), 2);
    EXPECT_EQ(inputs[0], nullptr);
    EXPECT_TRUE(state.inputRowNames_.empty());
    const auto constant =
        std::dynamic_pointer_cast<const core::ConstantTypedExpr>(inputs[1]);
    ASSERT_NE(constant, nullptr);
    ASSERT_EQ(constant->type()->kind(), TypeKind::INTEGER);
    ASSERT_FALSE(constant->value().isNull());
    const auto scale = constant->value().value<int32_t>();
    EXPECT_GE(scale, -1'000);
    EXPECT_LE(scale, 1'000);
    numSmallScales += scale >= -10 && scale <= 10;
    minScale = std::min(minScale, scale);
    maxScale = std::max(maxScale, scale);
  }

  EXPECT_GT(numSmallScales, kNumScales * 2 / 5);
  // Covers coarse negative scales and positive scales beyond the 308 decimal
  // digits that 10^scale can represent as a DOUBLE.
  EXPECT_LT(minScale, -308);
  EXPECT_GT(maxScale, 308);

  options.nullRatio = 1;
  state.reset();
  const auto inputs = generator.generate(signature, options, rng, state);
  ASSERT_EQ(inputs.size(), 2);
  const auto nullScale =
      std::dynamic_pointer_cast<const core::ConstantTypedExpr>(inputs[1]);
  ASSERT_NE(nullScale, nullptr);
  EXPECT_EQ(nullScale->type()->kind(), TypeKind::INTEGER);
  EXPECT_TRUE(nullScale->value().isNull());
}

TEST(ArgValuesGeneratorsTest, levenshtein) {
  VectorFuzzer::Options options;
  options.nullRatio = 0;

  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  LevenshteinArgValuesGenerator generator;

  for (const auto& args : std::vector<std::vector<TypePtr>>{
           {VARCHAR(), VARCHAR()},
           {VARCHAR(), VARCHAR(), INTEGER()},
       }) {
    const CallableSignature signature{
        .name = "levenshtein",
        .args = args,
        .returnType = INTEGER(),
        .constantArgs = std::vector<bool>(args.size(), false),
    };

    for (auto i = 0; i < 100; ++i) {
      state.reset();
      const auto inputs = generator.generate(signature, options, rng, state);

      // Every argument must read an input column. Arguments left null would be
      // filled with arbitrary expressions, which can produce strings long
      // enough to make the distance computation run for minutes.
      ASSERT_EQ(inputs.size(), args.size());
      ASSERT_EQ(state.customInputGenerators_.size(), args.size());
      for (auto j = 0; j < args.size(); ++j) {
        const auto field =
            std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
                inputs[j]);
        ASSERT_NE(field, nullptr);
        EXPECT_EQ(field->name(), state.inputRowNames_[j]);
      }

      for (auto j = 0; j < 2; ++j) {
        ASSERT_NE(state.customInputGenerators_[j], nullptr);
        for (auto k = 0; k < 20; ++k) {
          const auto value =
              state.customInputGenerators_[j]->generate().value<std::string>();
          const auto numCharacters =
              std::count_if(value.begin(), value.end(), [](char c) {
                return (c & 0xC0) != 0x80;
              });
          EXPECT_LE(numCharacters, 1'000);
        }
      }
    }
  }
}

} // namespace
} // namespace facebook::velox::fuzzer::test
