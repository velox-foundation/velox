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

TEST(ArgValuesGeneratorsTest, bitGet) {
  const std::vector<std::pair<TypePtr, int32_t>> widths{
      {TINYINT(), 8}, {SMALLINT(), 16}, {INTEGER(), 32}, {BIGINT(), 64}};
  VectorFuzzer::Options options;
  options.nullRatio = 0;
  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  BitGetArgValuesGenerator generator;

  for (const auto& [type, width] : widths) {
    SCOPED_TRACE(type->toString());
    const CallableSignature signature{
        .name = "bit_get",
        .args = {type, INTEGER()},
        .returnType = TINYINT(),
        .constantArgs = {false, false},
    };

    constexpr int kNumExpressions = 200;
    int numValidExpressions = 0;
    bool sawMixedNegative = false;
    bool sawZero = false;
    bool sawInterior = false;
    bool sawLastBit = false;
    bool sawMixedPastEnd = false;
    for (int i = 0; i < kNumExpressions; ++i) {
      state.reset();
      const auto args = generator.generate(signature, options, rng, state);
      ASSERT_EQ(args.size(), 2);
      EXPECT_EQ(args[0], nullptr);
      const auto positionField =
          std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(args[1]);
      ASSERT_NE(positionField, nullptr);
      ASSERT_EQ(state.inputRowNames_.size(), 1);
      EXPECT_EQ(positionField->name(), state.inputRowNames_.front());
      ASSERT_EQ(state.customInputGenerators_.size(), 1);
      const auto& positions = state.customInputGenerators_.front();
      ASSERT_NE(positions, nullptr);

      bool hasValid = false;
      bool hasNegative = false;
      bool hasPastEnd = false;
      for (int j = 0; j < 20; ++j) {
        const auto position = positions->generate().value<int32_t>();
        EXPECT_GE(position, -1);
        EXPECT_LE(position, width);
        hasValid |= position >= 0 && position < width;
        hasNegative |= position == -1;
        hasPastEnd |= position == width;
        sawZero |= position == 0;
        sawInterior |= position > 0 && position < width - 1;
        sawLastBit |= position == width - 1;
      }
      numValidExpressions += !hasNegative && !hasPastEnd;
      sawMixedNegative |= hasValid && hasNegative;
      sawMixedPastEnd |= hasValid && hasPastEnd;
    }

    EXPECT_GT(numValidExpressions, kNumExpressions * 3 / 4);
    EXPECT_TRUE(sawMixedNegative);
    EXPECT_TRUE(sawZero);
    EXPECT_TRUE(sawInterior);
    EXPECT_TRUE(sawLastBit);
    EXPECT_TRUE(sawMixedPastEnd);
  }
}

} // namespace
} // namespace facebook::velox::fuzzer::test
