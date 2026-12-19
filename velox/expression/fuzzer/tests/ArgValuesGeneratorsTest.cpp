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
#include <unordered_set>

#include "velox/core/Expressions.h"
#include "velox/core/QueryConfig.h"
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

TEST(ArgValuesGeneratorsTest, regex) {
  VectorFuzzer::Options options;
  options.nullRatio = 0;
  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  for (const auto& args : std::vector<std::vector<TypePtr>>{
           {VARCHAR(), VARCHAR()},
           {VARCHAR(), VARCHAR(), VARCHAR()},
           {VARCHAR(), VARCHAR(), VARCHAR(), INTEGER()},
       }) {
    const CallableSignature signature{
        .name = args.size() == 2 ? "regexp_instr" : "regexp_replace",
        .args = args,
        .returnType = args.size() == 2 ? INTEGER() : args.front(),
        .constantArgs = std::vector<bool>(args.size(), false),
    };
    for (auto limit : std::vector<uint64_t>{
             0, 1, 2, 3, 4, core::QueryConfig({}).exprMaxCompiledRegexes()}) {
      SCOPED_TRACE(limit);
      RegexArgValuesGenerator generator(limit);
      bool sawLiteral = false;
      bool sawColumn = false;
      for (int i = 0; i < 20; ++i) {
        state.reset();
        // An existing VARCHAR column must not supply unrestricted patterns.
        state.inputRowNames_.push_back("c0");
        state.inputRowTypes_.push_back(VARCHAR());
        state.customInputGenerators_.push_back(nullptr);
        auto replayRng = rng;
        const auto inputs = generator.generate(signature, options, rng, state);
        ExpressionFuzzerState replay{replayRng, 5};
        const auto replayInputs =
            generator.generate(signature, options, replayRng, replay);
        ASSERT_EQ(inputs.size(), args.size());
        ASSERT_EQ(replayInputs.size(), args.size());
        ASSERT_NE(inputs[1], nullptr);
        ASSERT_NE(replayInputs[1], nullptr);
        ASSERT_EQ(
            inputs[1]->isFieldAccessKind(),
            replayInputs[1]->isFieldAccessKind());

        size_t column = 1;
        for (size_t j = 0; j < inputs.size(); ++j) {
          if (auto literal =
                  std::dynamic_pointer_cast<const core::ConstantTypedExpr>(
                      inputs[j])) {
            ASSERT_EQ(j, 1);
            EXPECT_FALSE(literal->isNull());
            EXPECT_EQ(literal->toString(), replayInputs[j]->toString());
            sawLiteral = true;
            continue;
          }

          const auto field =
              std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(
                  inputs[j]);
          ASSERT_NE(field, nullptr);
          ASSERT_LT(column, state.inputRowNames_.size());
          EXPECT_EQ(field->name(), state.inputRowNames_[column]);
          ASSERT_LT(column, state.customInputGenerators_.size());
          const auto& source = state.customInputGenerators_[column++];
          ASSERT_NE(source, nullptr);
          if (j == 1) {
            sawColumn = true;
            // Consecutive batches share a cache. Count their union.
            std::unordered_set<std::string> patterns;
            for (int batch = 0; batch < 2; ++batch) {
              for (int row = 0; row < 100; ++row) {
                const auto pattern = source->generate().value<std::string>();
                EXPECT_EQ(
                    pattern,
                    replay.customInputGenerators_.at(1)
                        ->generate()
                        .value<std::string>());
                patterns.insert(pattern);
              }
            }
            EXPECT_EQ(patterns.size(), std::min<size_t>(4, limit));
          } else if (j == 3) {
            EXPECT_GT(source->generate().value<int32_t>(), 0);
          }
        }
        EXPECT_EQ(state.inputRowTypes_.size(), column);
        EXPECT_EQ(state.inputRowNames_.size(), column);
        EXPECT_EQ(state.customInputGenerators_.size(), column);
      }
      EXPECT_TRUE(sawLiteral);
      EXPECT_EQ(sawColumn, limit > 0);

      options.nullRatio = 1;
      state.reset();
      generator.generate(signature, options, rng, state);
      for (const auto& source : state.customInputGenerators_) {
        EXPECT_TRUE(source->generate().isNull());
      }
      options.nullRatio = 0;
    }
  }
}

// Control the pattern choice without bypassing column creation or sampling.
class FixedRegexGenerator : public RegexArgValuesGenerator {
 public:
  explicit FixedRegexGenerator(
      std::string pattern,
      LimitCounter counter = nullptr)
      : RegexArgValuesGenerator(1, counter), pattern_(std::move(pattern)) {}

  void setPattern(std::string pattern) {
    pattern_ = std::move(pattern);
  }

 protected:
  PatternSelection selectPatterns(FuzzerGenerator&) const override {
    return {false, {pattern_}};
  }

 private:
  std::string pattern_;
};

TEST(ArgValuesGeneratorsTest, independentRegexPatternColumns) {
  VectorFuzzer::Options options;
  options.nullRatio = 0;
  const CallableSignature instr{
      .name = "regexp_instr",
      .args = {VARCHAR(), VARCHAR()},
      .returnType = INTEGER(),
      .constantArgs = {false, false}};
  const CallableSignature replace{
      .name = "regexp_replace",
      .args = {VARCHAR(), VARCHAR(), VARCHAR()},
      .returnType = VARCHAR(),
      .constantArgs = {false, false, false}};

  FuzzerGenerator rng{0};
  for (const auto& other : {"a", "b"}) {
    SCOPED_TRACE(other);
    ExpressionFuzzerState state{rng, 5};
    FixedRegexGenerator generator("a");
    const auto first = generator.generate(instr, options, rng, state);
    const auto original = state.customInputGenerators_.at(1);
    ASSERT_NE(original, nullptr);
    generator.setPattern(other);
    const auto second = generator.generate(replace, options, rng, state);
    ASSERT_EQ(state.customInputGenerators_.at(1), original);
    const auto next = state.customInputGenerators_.at(3);
    ASSERT_NE(next, nullptr);
    ASSERT_NE(next, original);
    const auto asField = [](const auto& expr) {
      return std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expr);
    };
    ASSERT_NE(asField(first.at(1)), nullptr);
    ASSERT_NE(asField(second.at(1)), nullptr);
    EXPECT_EQ(asField(first[1])->name(), "c1");
    EXPECT_EQ(asField(second[1])->name(), "c3");
    const auto* owner = dynamic_cast<const InputValidator*>(original.get());
    const auto* peer = dynamic_cast<const InputValidator*>(next.get());
    ASSERT_NE(owner, nullptr);
    ASSERT_NE(peer, nullptr);
    const auto call = [&](const auto& args) {
      return std::make_shared<core::CallTypedExpr>(INTEGER(), args, instr.name);
    };
    const auto left = call(first);
    const auto right =
        std::make_shared<core::CallTypedExpr>(VARCHAR(), second, replace.name);
    const auto nested =
        std::make_shared<core::CallTypedExpr>(INTEGER(), "try", left);
    EXPECT_NO_THROW(owner->validatePlan({nested, right, left}));
    EXPECT_NO_THROW(peer->validatePlan({nested, right, left}));

    auto crossed = first;
    crossed[1] = second[1];
    const auto wrong =
        std::make_shared<core::CallTypedExpr>(INTEGER(), "try", call(crossed));
    EXPECT_THROW(owner->validatePlan({wrong, right}), VeloxRuntimeError);
    EXPECT_THROW(peer->validatePlan({left, right, wrong}), VeloxRuntimeError);
    auto swapped = second;
    swapped[1] = first[1];
    const auto wrongRight =
        std::make_shared<core::CallTypedExpr>(VARCHAR(), swapped, replace.name);
    EXPECT_THROW(owner->validatePlan({wrong, wrongRight}), VeloxRuntimeError);
    EXPECT_THROW(peer->validatePlan({wrong, wrongRight}), VeloxRuntimeError);

    for (int batch = 0; batch < 2; ++batch) {
      EXPECT_EQ(original->generate().value<std::string>(), "a");
      EXPECT_EQ(next->generate().value<std::string>(), other);
    }
  }
}

TEST(ArgValuesGeneratorsTest, regexCapacityError) {
  VectorFuzzer::Options options;
  FuzzerGenerator rng{0};
  ExpressionFuzzerState state{rng, 5};
  static thread_local uint64_t count;
  count = 7;
  FixedRegexGenerator("a", [] { return count; })
      .generate(
          {.name = "regexp_instr",
           .args = {VARCHAR(), VARCHAR()},
           .returnType = INTEGER(),
           .constantArgs = {false, false}},
          options,
          rng,
          state);
  const auto* validator = dynamic_cast<const InputValidator*>(
      state.customInputGenerators_.at(1).get());
  ASSERT_NE(validator, nullptr);
  EXPECT_NO_THROW(validator->validateEvaluation());
  ++count;
  try {
    validator->validateEvaluation();
    FAIL() << "Expected a cache limit failure";
  } catch (const VeloxRuntimeError& error) {
    EXPECT_NE(
        error.message().find("compilation limit exceeded"), std::string::npos);
    EXPECT_EQ(error.message().find("c1"), std::string::npos);
  }
}

} // namespace
} // namespace facebook::velox::fuzzer::test
