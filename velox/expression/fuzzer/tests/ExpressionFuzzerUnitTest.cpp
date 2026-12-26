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

#include <set>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/core/QueryCtx.h"
#include "velox/expression/EvalCtx.h"
#include "velox/expression/Expr.h"
#include "velox/expression/fuzzer/ArgValuesGenerators.h"
#include "velox/expression/fuzzer/ExpressionFuzzer.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/functions/prestosql/types/QDigestRegistration.h"
#include "velox/functions/prestosql/types/QDigestType.h"
#include "velox/functions/prestosql/types/SetDigestRegistration.h"
#include "velox/functions/prestosql/types/SetDigestType.h"
#include "velox/functions/prestosql/types/TDigestRegistration.h"
#include "velox/functions/prestosql/types/TDigestType.h"
#include "velox/vector/DecodedVector.h"

namespace facebook::velox::fuzzer::test {
class ExpressionFuzzerUnitTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    registerTDigestType();
    registerQDigestType();
    registerSetDigestType();
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  uint32_t countLevelOfNesting(core::TypedExprPtr expression) {
    if (expression->inputs().empty()) {
      return 0;
    }

    uint32_t maxLevelOfNesting = 1;
    for (const auto& child : expression->inputs()) {
      maxLevelOfNesting =
          std::max(maxLevelOfNesting, 1 + countLevelOfNesting(child));
    }
    return maxLevelOfNesting;
  }

  TypePtr randomType(FuzzerGenerator& seed) {
    static std::vector<TypePtr> kSupportedTypes{
        BOOLEAN(),
        TINYINT(),
        SMALLINT(),
        INTEGER(),
        BIGINT(),
        REAL(),
        DOUBLE(),
        TIMESTAMP(),
        DATE(),
        INTERVAL_DAY_TIME(),
        TDIGEST(DOUBLE()),
        QDIGEST(DOUBLE()),
        QDIGEST(BIGINT()),
        QDIGEST(REAL()),
        SETDIGEST()};
    auto index = folly::Random::rand32(kSupportedTypes.size(), seed);
    return kSupportedTypes[index];
  }
  std::shared_ptr<memory::MemoryPool> pool{
      memory::memoryManager()->addLeafPool()};

  std::shared_ptr<VectorFuzzer> vectorfuzzer{
      std::make_shared<VectorFuzzer>(VectorFuzzer::Options{}, pool.get())};
};

namespace {
auto makeOptionsWithMaxLevelNesting(int32_t value) {
  ExpressionFuzzer::Options options;
  options.maxLevelOfNesting = value;
  return options;
}
} // namespace
TEST_F(ExpressionFuzzerUnitTest, restrictedLevelOfNesting) {
  velox::functions::prestosql::registerAllScalarFunctions();
  FuzzerGenerator seed{0};

  auto testLevelOfNesting = [&](int32_t maxLevelOfNesting) {
    ExpressionFuzzer fuzzer{
        velox::getFunctionSignatures(),
        0,
        vectorfuzzer,
        makeOptionsWithMaxLevelNesting(maxLevelOfNesting),
    };

    for (int i = 0; i < 5000; ++i) {
      auto expression = fuzzer.fuzzExpression().expressions[0];
      EXPECT_LE(countLevelOfNesting(expression), std::max(1, maxLevelOfNesting))
          << fmt::format(
                 "Expression {} exceeds max level of nesting {} (original {})",
                 expression->toString(),
                 std::max(1, maxLevelOfNesting),
                 maxLevelOfNesting);
    }
  };

  testLevelOfNesting(10);

  testLevelOfNesting(5);

  testLevelOfNesting(2);

  testLevelOfNesting(1);

  testLevelOfNesting(0);

  testLevelOfNesting(-1);
}

TEST_F(ExpressionFuzzerUnitTest, reproduceExpressionWithSeed) {
  velox::functions::prestosql::registerAllScalarFunctions();

  // Generate 10 random expressions with the same seed twice and verify they are
  // the same.
  auto generateExpressions = [&]() {
    std::vector<std::string> firstGeneration;
    FuzzerGenerator seed{7654321};
    ExpressionFuzzer fuzzer{
        velox::getFunctionSignatures(),
        1234567,
        vectorfuzzer,
        makeOptionsWithMaxLevelNesting(5)};
    for (auto i = 0; i < 10; ++i) {
      firstGeneration.push_back(
          fuzzer.fuzzExpression().expressions[0]->toString());
    }
    return firstGeneration;
  };

  auto firstGeneration = generateExpressions();
  auto secondGeneration = generateExpressions();
  VELOX_CHECK_EQ(firstGeneration.size(), 10);
  VELOX_CHECK_EQ(secondGeneration.size(), 10);
  for (auto i = 0; i < 10; ++i) {
    VELOX_CHECK_EQ(firstGeneration[i], secondGeneration[i]);
  }
}

TEST_F(ExpressionFuzzerUnitTest, likePatternBudget) {
  functions::prestosql::registerAllScalarFunctions();
  auto options = vectorfuzzer->getOptions();
  options.nullRatio = 0.2;
  vectorfuzzer->setOptions(options);
  vectorfuzzer->reSeed(7824);
  for (const auto limit : {0, 1, 2, 3, 100}) {
    SCOPED_TRACE(limit);
    ExpressionFuzzer fuzzer{
        {{"like", getFunctionSignatures("like")}},
        7824,
        vectorfuzzer,
        std::nullopt,
        {},
        {{"like", std::make_shared<LikeArgValuesGenerator>(limit)}}};
    std::set<size_t> dynamicArities;
    std::set<std::pair<bool, bool>> shapes;
    bool sawLiteral = false;
    bool sawNull = false;
    bool sawMultipleKeys = false;
    bool sawInvalidEscape = false;
    std::set<std::string> escapes;
    for (int i = 0; i < 50; ++i) {
      auto data = fuzzer.fuzzExpressions(ROW({BOOLEAN()}));
      const auto& args = data.expressions[0]->inputs();
      ASSERT_TRUE(args.size() == 2 || args.size() == 3);
      const bool literalPattern = args[1]->isConstantKind();
      const bool literalEscape = args.size() == 2 || args[2]->isConstantKind();
      if (args.size() == 3) {
        shapes.emplace(literalPattern, literalEscape);
      }
      if (literalPattern && literalEscape) {
        sawLiteral = true;
        continue;
      }

      // LikeGeneric retains (pattern, escape) keys across input batches.
      ASSERT_GT(limit, 0);
      dynamicArities.insert(args.size());
      std::set<std::pair<std::string, std::string>> keys;
      for (int batch = 0; batch < 2; ++batch) {
        auto input = vectorfuzzer->fuzzInputRow(
            data.inputType, data.customInputGenerators);
        const auto column = [&](size_t index) {
          if (auto value = core::TypedExprs::asConstant(args[index])) {
            return BaseVector::wrapInConstant(
                input->size(), 0, value->toConstantVector(pool.get()));
          }
          auto field = core::TypedExprs::asFieldAccess(args[index]);
          VELOX_CHECK_NOT_NULL(field);
          return input->childAt(field->name());
        };
        auto patternColumn = column(1);
        DecodedVector pattern(*patternColumn);
        VectorPtr escapeColumn;
        std::optional<DecodedVector> escape;
        if (args.size() == 3) {
          escapeColumn = column(2);
          escape.emplace(*escapeColumn);
        }
        for (int row = 0; row < input->size(); ++row) {
          if (pattern.isNullAt(row) || (escape && escape->isNullAt(row))) {
            sawNull = true;
            continue;
          }
          auto value = escape ? escape->valueAt<StringView>(row).str() : "";
          if (escape) {
            if (value == "!!") {
              sawInvalidEscape = true;
              continue;
            }
            ASSERT_EQ(value.size(), 1);
            escapes.insert(value);
          }
          keys.emplace(pattern.valueAt<StringView>(row).str(), value);
        }
      }
      ASSERT_LE(keys.size(), limit);
      sawMultipleKeys |= keys.size() > 1;
    }
    EXPECT_EQ(shapes.size(), limit == 0 ? 1 : 4);
    EXPECT_TRUE(sawLiteral);
    EXPECT_EQ(sawInvalidEscape, limit > 0);
    EXPECT_EQ(sawNull, limit > 0);
    EXPECT_EQ(sawMultipleKeys, limit > 1);
    if (limit > 1) {
      EXPECT_GT(escapes.size(), 1);
    }
    EXPECT_EQ(dynamicArities.size(), limit == 0 ? 0 : 2);
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeLiteralNullRatio) {
  LikeArgValuesGenerator generator(0);
  auto options = vectorfuzzer->getOptions();
  for (int arity : {2, 3}) {
    SCOPED_TRACE(arity);
    const CallableSignature signature{
        "like", std::vector<TypePtr>(arity, VARCHAR()), false, BOOLEAN(), {}};
    for (double ratio : {0.0, 1.0}) {
      SCOPED_TRACE(ratio);
      options.nullRatio = ratio;
      FuzzerGenerator rng(7824);
      ExpressionFuzzerState state(rng, 1);
      for (int i = 0; i < 256; ++i) {
        auto args = generator.generate(signature, options, rng, state);
        std::vector<core::TypedExprPtr> lambdaArgs(arity);
        generator.constrainLambdaArguments(lambdaArgs, rng, ratio);
        for (int j = 1; j < arity; ++j) {
          for (const auto& arg : {args[j], lambdaArgs[j]}) {
            auto literal = core::TypedExprs::asConstant(arg);
            ASSERT_NE(literal, nullptr);
            ASSERT_EQ(literal->value().isNull(), ratio == 1.0);
          }
        }
      }
    }
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeConstants) {
  auto options = vectorfuzzer->getOptions();
  options.nullRatio = 0.2;
  LikeArgValuesGenerator generator(0);
  const CallableSignature signature{
      "like", {VARCHAR(), VARCHAR(), VARCHAR()}, false, BOOLEAN(), {}};
  for (bool lambda : {false, true}) {
    SCOPED_TRACE(lambda);
    FuzzerGenerator rng(7824);
    ExpressionFuzzerState state(rng, 1);
    // The fixed examples have at most four pattern bytes and two escape
    // bytes, including the invalid cases.
    std::set<std::string> longPatterns;
    std::set<std::string> longEscapes;
    bool nullPattern = false;
    bool nullEscape = false;
    bool invalidLength = false;
    bool invalidUsage = false;
    for (int i = 0; i < 100; ++i) {
      std::vector<core::TypedExprPtr> args(3);
      if (lambda) {
        generator.constrainLambdaArguments(args, rng, options.nullRatio);
      } else {
        args = generator.generate(signature, options, rng, state);
      }
      auto pattern = core::TypedExprs::asConstant(args[1]);
      auto escape = core::TypedExprs::asConstant(args[2]);
      ASSERT_NE(pattern, nullptr);
      ASSERT_NE(escape, nullptr);
      nullPattern |= pattern->value().isNull();
      nullEscape |= escape->value().isNull();
      if (!pattern->value().isNull() && !escape->value().isNull()) {
        const auto& p = pattern->value().value<TypeKind::VARCHAR>();
        const auto& e = escape->value().value<TypeKind::VARCHAR>();
        if (p.size() > 4) {
          longPatterns.insert(p);
        }
        if (e.size() > 2) {
          longEscapes.insert(e);
        }
        invalidLength |= e.size() != 1;
        invalidUsage |= e == "!" && p == "a!";
      }
    }
    EXPECT_TRUE(nullPattern);
    EXPECT_TRUE(nullEscape);
    EXPECT_TRUE(invalidLength);
    EXPECT_TRUE(invalidUsage);
    EXPECT_GT(longPatterns.size(), 1);
    EXPECT_GT(longEscapes.size(), 1);
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeDynamicNullRatio) {
  const CallableSignature signature{
      "like", {VARCHAR(), VARCHAR(), VARCHAR()}, false, BOOLEAN(), {}};
  auto options = vectorfuzzer->getOptions();
  options.nullRatio = 0.2;
  LikeArgValuesGenerator generator(4);
  FuzzerGenerator rng(7824);
  for (int attempt = 0; attempt < 50; ++attempt) {
    ExpressionFuzzerState state(rng, 1);
    const auto args = generator.generate(signature, options, rng, state);
    if (args[1]->isConstantKind() || args[2]->isConstantKind()) {
      continue;
    }
    ASSERT_EQ(state.customInputGenerators_.size(), 2);
    for (const auto& source : state.customInputGenerators_) {
      ASSERT_NE(source, nullptr);
      // Two independent null checks would produce 36% instead of 20%.
      constexpr int kSamples = 4096;
      int nulls = 0;
      for (int i = 0; i < kSamples; ++i) {
        nulls += source->generate().isNull();
      }
      EXPECT_NEAR(
          static_cast<double>(nulls) / kSamples, options.nullRatio, 0.05);
    }
    return;
  }
  FAIL() << "Expected dynamic LIKE pattern and escape columns";
}

TEST_F(ExpressionFuzzerUnitTest, likeDynamicEscapeCoverage) {
  const CallableSignature signature{
      "like", {VARCHAR(), VARCHAR(), VARCHAR()}, false, BOOLEAN(), {}};
  auto options = vectorfuzzer->getOptions();
  options.nullRatio = 0;
  for (int limit : {1, 2, 100}) {
    SCOPED_TRACE(limit);
    LikeArgValuesGenerator generator(limit);
    FuzzerGenerator rng(7824);
    bool sawValidOnly = false;
    bool sawMixed = false;
    for (int i = 0; i < 50; ++i) {
      ExpressionFuzzerState state(rng, 1);
      auto args = generator.generate(signature, options, rng, state);
      if (args[1]->isConstantKind() || args[2]->isConstantKind()) {
        continue;
      }
      ASSERT_EQ(state.customInputGenerators_.size(), 2);
      auto& escape = state.customInputGenerators_[1];
      // A call should keep the same escape domain across batches.
      std::set<std::string> first;
      for (int batch = 0; batch < 2; ++batch) {
        std::set<std::string> domain;
        for (int row = 0; row < 100; ++row) {
          domain.insert(escape->generate().value<TypeKind::VARCHAR>());
        }
        if (batch == 0) {
          first = domain;
        } else {
          EXPECT_EQ(domain, first);
        }
      }
      EXPECT_TRUE(first.count("!"));
      sawMixed |= first.count("!!") != 0;
      sawValidOnly |= first.count("!!") == 0;
    }
    EXPECT_TRUE(sawValidOnly);
    EXPECT_TRUE(sawMixed);
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeAcrossBatches) {
  functions::prestosql::registerAllScalarFunctions();
  constexpr int kLimit = 2;
  LikeArgValuesGenerator generator(kLimit);
  // Find the regex pattern used below with two dynamic arguments.
  FuzzerGenerator rng(157);
  ExpressionFuzzerState state(rng, 1);
  auto options = vectorfuzzer->getOptions();
  options.nullRatio = 0;
  std::vector<core::TypedExprPtr> args;
  bool found = false;
  for (int attempt = 0; attempt < 1000 && !found; ++attempt) {
    state.reset();
    args = generator.generate(
        {"like", {VARCHAR(), VARCHAR(), VARCHAR()}, false, BOOLEAN(), {}},
        options,
        rng,
        state);
    found = state.customInputGenerators_.size() == 2 &&
        state.customInputGenerators_[0]->generate() == variant("a%b");
  }
  ASSERT_TRUE(found);
  ASSERT_EQ(state.customInputGenerators_.size(), 2);
  args[0] = std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "s");
  auto like = std::make_shared<core::CallTypedExpr>(BOOLEAN(), args, "like");
  auto query = core::QueryCtx::create();
  query->testingOverrideConfigUnsafe(
      {{core::QueryConfig::kExprMaxCompiledRegexes, std::to_string(kLimit)},
       {core::QueryConfig::kMinRowsForPeeling, "0"}});
  core::ExecCtx ctx(pool.get(), query.get());
  exec::ExprSet common({like}, &ctx);
  exec::ExprSetSimplified simplified({like}, &ctx);

  // Warm one key, then visit both keys in reverse dictionary order.
  auto indices = allocateIndices(3, pool.get());
  auto* raw = indices->asMutable<vector_size_t>();
  raw[0] = 1;
  raw[1] = 0;
  raw[2] = 1;
  auto& pattern = state.customInputGenerators_[0];
  // Verify the generated domain, then choose an explicit order so the test
  // does not depend on the sequence of escape draws.
  std::set<std::string> domain;
  for (int i = 0; i < 64; ++i) {
    domain.insert(
        state.customInputGenerators_[1]->generate().value<TypeKind::VARCHAR>());
  }
  domain.erase("!!");
  ASSERT_EQ(domain, (std::set<std::string>{"!", "#"}));
  for (int batch = 0; batch < 3; ++batch) {
    SCOPED_TRACE(batch);
    std::vector<variant> patterns{pattern->generate(), pattern->generate()};
    ASSERT_EQ(patterns[0], variant("a%b"));
    ASSERT_EQ(patterns[1], variant("a%b"));
    std::vector<variant> escapes{"#", batch == 0 ? "#" : "!"};
    if (batch == 2) {
      // A third valid key can only overflow if the others were retained.
      escapes = {"@", "@"};
    }
    std::vector<VectorPtr> columns{
        BaseVector::createFromVariants(VARCHAR(), {"ab", "ac"}, pool.get()),
        BaseVector::createFromVariants(VARCHAR(), patterns, pool.get()),
        BaseVector::createFromVariants(VARCHAR(), escapes, pool.get())};
    for (auto& column : columns) {
      column = BaseVector::wrapInDictionary(nullptr, indices, 3, column);
    }
    auto input = std::make_shared<RowVector>(
        pool.get(),
        ROW({"s", "c0", "c1"}, {VARCHAR(), VARCHAR(), VARCHAR()}),
        nullptr,
        3,
        columns);
    auto flat = BaseVector::copy<RowVector>(*input);
    exec::EvalCtx left(&ctx, &common, input.get());
    exec::EvalCtx right(&ctx, &simplified, flat.get());
    SelectivityVector rows(3);
    std::vector<VectorPtr> actual, reference;
    if (batch == 2) {
      VELOX_ASSERT_USER_THROW(
          common.eval(0, 1, true, rows, left, actual),
          "Max number of regex reached");
      VELOX_ASSERT_USER_THROW(
          simplified.eval(0, 1, true, rows, right, reference),
          "Max number of regex reached");
      continue;
    }
    common.eval(0, 1, true, rows, left, actual);
    ASSERT_EQ(actual[0]->encoding(), VectorEncoding::Simple::DICTIONARY);
    simplified.eval(0, 1, true, rows, right, reference);
    for (int row = 0; row < 3; ++row) {
      EXPECT_TRUE(actual[0]->equalValueAt(reference[0].get(), row, row));
      ASSERT_FALSE(actual[0]->isNullAt(row));
      EXPECT_EQ(actual[0]->as<SimpleVector<bool>>()->valueAt(row), row == 1);
    }
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeInvalidDynamicEscape) {
  functions::prestosql::registerAllScalarFunctions();
  auto field = [](const char* name) {
    return std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), name);
  };
  auto like = std::make_shared<core::CallTypedExpr>(
      BOOLEAN(), "like", field("s"), field("p"), field("e"));
  auto expr = std::make_shared<core::CallTypedExpr>(BOOLEAN(), "try", like);
  auto query = core::QueryCtx::create();
  query->testingOverrideConfigUnsafe(
      {{core::QueryConfig::kExprMaxCompiledRegexes, "1"},
       {core::QueryConfig::kMinRowsForPeeling, "0"}});
  core::ExecCtx ctx(pool.get(), query.get());
  exec::ExprSet common({expr}, &ctx);
  exec::ExprSetSimplified simplified({expr}, &ctx);

  // The invalid escape occurs first in base order and twice in the dictionary.
  // Both valid rows must still share the single available cache entry.
  auto indices = allocateIndices(4, pool.get());
  auto* raw = indices->asMutable<vector_size_t>();
  raw[0] = 2;
  raw[1] = 0;
  raw[2] = 1;
  raw[3] = 0;
  std::vector<VectorPtr> columns;
  for (const std::vector<variant>& values : std::vector<std::vector<variant>>{
           {"ab", "ab", "ac"}, {"a%b", "a%b", "a%b"}, {"!!", "!", "!"}}) {
    columns.push_back(
        BaseVector::wrapInDictionary(
            nullptr,
            indices,
            4,
            BaseVector::createFromVariants(VARCHAR(), values, pool.get())));
  }
  auto input = std::make_shared<RowVector>(
      pool.get(),
      ROW({"s", "p", "e"}, {VARCHAR(), VARCHAR(), VARCHAR()}),
      nullptr,
      4,
      columns);
  auto flat = BaseVector::copy<RowVector>(*input);
  exec::EvalCtx left(&ctx, &common, input.get());
  exec::EvalCtx right(&ctx, &simplified, flat.get());
  SelectivityVector rows(4);
  std::vector<VectorPtr> actual, reference;
  common.eval(0, 1, true, rows, left, actual);
  simplified.eval(0, 1, true, rows, right, reference);
  for (int row = 0; row < 4; ++row) {
    EXPECT_TRUE(actual[0]->equalValueAt(reference[0].get(), row, row));
    ASSERT_EQ(actual[0]->isNullAt(row), row == 1 || row == 3);
    if (!actual[0]->isNullAt(row)) {
      EXPECT_EQ(actual[0]->as<SimpleVector<bool>>()->valueAt(row), row == 2);
    }
  }
}

TEST_F(ExpressionFuzzerUnitTest, likeInMapFilter) {
  functions::prestosql::registerAllScalarFunctions();
  // Force the lambda from #7824. Its arguments come from map entries and
  // cannot be bounded by a top-level input column generator.
  auto signature = exec::FunctionSignatureBuilder()
                       .returnType("map(varchar,varchar)")
                       .argumentType("map(varchar,varchar)")
                       .argumentType("function(varchar,varchar,boolean)")
                       .build();
  ExpressionFuzzer::Options options;
  options.enableComplexTypes = true;
  options.maxLevelOfNesting = 1;
  ExpressionFuzzer fuzzer{
      {{"map_filter", {signature.get()}},
       {"like", getFunctionSignatures("like")}},
      7824,
      vectorfuzzer,
      options,
      {},
      {{"like", std::make_shared<LikeArgValuesGenerator>(2)}}};
  auto data = fuzzer.fuzzExpressions(ROW({MAP(VARCHAR(), VARCHAR())}));
  const auto& args = data.expressions[0]->inputs();
  ASSERT_EQ(args.size(), 2);
  auto lambda = core::TypedExprs::asLambda(args[1]);
  ASSERT_NE(lambda, nullptr);
  auto body =
      std::dynamic_pointer_cast<const core::CallTypedExpr>(lambda->body());
  ASSERT_NE(body, nullptr);
  ASSERT_EQ(body->name(), "like");
  EXPECT_TRUE(body->inputs()[0]->isFieldAccessKind());
  ASSERT_TRUE(body->inputs()[1]->isConstantKind());
  EXPECT_FALSE(
      core::TypedExprs::asConstant(body->inputs()[1])->value().isNull());
}

TEST_F(ExpressionFuzzerUnitTest, exprBank) {
  velox::functions::prestosql::registerAllScalarFunctions();
  FuzzerGenerator seed{0};
  int32_t maxLevelOfNesting = 10;
  {
    ExpressionFuzzer fuzzer{
        velox::getFunctionSignatures(),
        0,
        vectorfuzzer,
        makeOptionsWithMaxLevelNesting(maxLevelOfNesting)};
    ExprBank exprBank(seed, maxLevelOfNesting);
    for (int i = 0; i < 5000; ++i) {
      auto expression = fuzzer.fuzzExpression().expressions[0];
      // Verify that if there is a single expression then it is returned
      // successfully.
      exprBank.insert(expression);
      auto returned =
          exprBank.getRandomExpression(expression->type(), maxLevelOfNesting);
      EXPECT_EQ(expression, returned);
      // Verify that if no expressions exist below a max level then no
      // expression is returned.
      if (countLevelOfNesting(expression) > 0) {
        returned = exprBank.getRandomExpression(
            expression->type(), countLevelOfNesting(expression) - 1);
        EXPECT_TRUE(!returned);
      }
      exprBank.reset();
    }
  }

  {
    // Verify that randomly selected expressions do not exceed the requested max
    // nesting level.
    ExpressionFuzzer fuzzer{
        velox::getFunctionSignatures(),
        0,
        vectorfuzzer,
        makeOptionsWithMaxLevelNesting(maxLevelOfNesting)};
    ExprBank exprBank(seed, maxLevelOfNesting);
    for (int i = 0; i < 1000; ++i) {
      auto expression = fuzzer.fuzzExpression().expressions[0];
      exprBank.insert(expression);
    }

    auto testLevelOfNesting = [&](int32_t requestedLevelOfNesting) {
      for (int i = 0; i < 5000; ++i) {
        auto returnType = randomType(seed);
        auto returned =
            exprBank.getRandomExpression(returnType, requestedLevelOfNesting);
        if (!returned) {
          continue;
        }
        EXPECT_LE(countLevelOfNesting(returned), requestedLevelOfNesting)
            << fmt::format(
                   "Expression {} exceeds max level of nesting {}",
                   returned->toString(),
                   requestedLevelOfNesting);
      }
    };
    testLevelOfNesting(10);
    testLevelOfNesting(5);
    testLevelOfNesting(2);
    testLevelOfNesting(1);
  }
}

TEST_F(ExpressionFuzzerUnitTest, regexLambdaDispatch) {
  ExpressionFuzzer::Options options;
  options.enableComplexTypes = true;
  options.maxLevelOfNesting = 1;
  auto generator = std::make_shared<RegexArgValuesGenerator>(100);
  for (bool replace : {false, true}) {
    auto outer = exec::FunctionSignatureBuilder()
                     .returnType("boolean")
                     .argumentType(
                         replace ? "function(varchar,varchar,varchar,varchar)"
                                 : "function(varchar,varchar,integer)")
                     .build();
    exec::FunctionSignatureBuilder innerBuilder;
    innerBuilder.returnType(replace ? "varchar" : "integer")
        .argumentType("varchar")
        .argumentType("varchar");
    if (replace) {
      innerBuilder.argumentType("varchar");
    }
    auto inner = innerBuilder.build();
    const std::string name = replace ? "regexp_replace" : "regexp_instr";
    for (bool useRegex : {false, true}) {
      const std::string candidate = useRegex ? name : "plain";
      SCOPED_TRACE(candidate);
      FunctionSignatureMap signatures{
          {"outer", {outer.get()}}, {candidate, {inner.get()}}};
      ExpressionFuzzer fuzzer{
          signatures, 0, vectorfuzzer, options, {}, {{name, generator}}};
      auto data = fuzzer.fuzzExpressions(ROW({"out"}, {BOOLEAN()}));
      auto call = std::dynamic_pointer_cast<const core::CallTypedExpr>(
          data.expressions.at(0));
      ASSERT_NE(call, nullptr);
      ASSERT_EQ(call->name(), "outer");
      auto lambda = std::dynamic_pointer_cast<const core::LambdaTypedExpr>(
          call->inputs().at(0));
      ASSERT_NE(lambda, nullptr);
      auto body =
          std::dynamic_pointer_cast<const core::CallTypedExpr>(lambda->body());
      ASSERT_NE(body, nullptr);
      ASSERT_EQ(body->name(), candidate);
      EXPECT_TRUE(body->inputs().at(0)->isFieldAccessKind());
      if (useRegex) {
        EXPECT_TRUE(body->inputs().at(1)->isConstantKind());
      } else {
        EXPECT_TRUE(body->inputs().at(1)->isFieldAccessKind());
      }
      if (replace) {
        EXPECT_TRUE(body->inputs().at(2)->isFieldAccessKind());
      }
    }
  }
}

} // namespace facebook::velox::fuzzer::test
