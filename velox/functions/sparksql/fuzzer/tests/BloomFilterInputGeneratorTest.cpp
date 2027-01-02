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

#include "velox/common/memory/Memory.h"
#include "velox/functions/sparksql/fuzzer/BloomFilterInputGenerator.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::functions::sparksql::test {

class BloomFilterInputGeneratorTest : public testing::Test,
                                      public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(BloomFilterInputGeneratorTest, generatesBoundedValues) {
  VectorFuzzer::Options options;
  options.vectorSize = 10;
  VectorFuzzer vectorFuzzer(options, pool(), 0);
  facebook::velox::fuzzer::FuzzerGenerator rng{0};
  fuzzer::BloomFilterAggInputGenerator generator;

  auto inputs = generator.generate({BIGINT()}, vectorFuzzer, rng, pool());
  ASSERT_EQ(inputs.size(), 1);
  EXPECT_TRUE(inputs[0]->type()->equivalent(*BIGINT()));
  EXPECT_EQ(inputs[0]->size(), 10);
  for (auto i = 0; i < inputs[0]->size(); ++i) {
    EXPECT_FALSE(inputs[0]->isNullAt(i));
  }

  auto oneExpectedItems =
      generator.generateConstants({BIGINT()}, vectorFuzzer, rng, pool());
  ASSERT_EQ(oneExpectedItems.size(), 1);
  EXPECT_TRUE(oneExpectedItems[0]->type()->equivalent(*BIGINT()));
  EXPECT_EQ(oneExpectedItems[0]->size(), 1);
  EXPECT_TRUE(oneExpectedItems[0]->isConstantEncoding());
  EXPECT_FALSE(oneExpectedItems[0]->isNullAt(0));
  EXPECT_GE(oneExpectedItems[0]->as<SimpleVector<int64_t>>()->valueAt(0), 1);
  EXPECT_LE(oneExpectedItems[0]->as<SimpleVector<int64_t>>()->valueAt(0), 128);

  for (auto i = 0; i < 100; ++i) {
    auto constants = generator.generateConstants(
        {BIGINT(), BIGINT()}, vectorFuzzer, rng, pool());
    ASSERT_EQ(constants.size(), 2);
    for (const auto& constant : constants) {
      EXPECT_TRUE(constant->type()->equivalent(*BIGINT()));
      EXPECT_EQ(constant->size(), 1);
      EXPECT_TRUE(constant->isConstantEncoding());
      EXPECT_FALSE(constant->isNullAt(0));
    }

    const auto expectedItems =
        constants[0]->as<SimpleVector<int64_t>>()->valueAt(0);
    const auto numBits = constants[1]->as<SimpleVector<int64_t>>()->valueAt(0);
    EXPECT_GE(expectedItems, 1);
    EXPECT_LE(expectedItems, 128);
    EXPECT_GE(numBits, 64);
    EXPECT_LE(numBits, 2'048);
    EXPECT_EQ(numBits & (numBits - 1), 0);
  }
}

TEST_F(BloomFilterInputGeneratorTest, rejectsUnsupportedArguments) {
  VectorFuzzer vectorFuzzer({}, pool(), 0);
  facebook::velox::fuzzer::FuzzerGenerator rng{0};
  fuzzer::BloomFilterAggInputGenerator generator;

  EXPECT_ANY_THROW(
      generator.generate({BIGINT(), BIGINT()}, vectorFuzzer, rng, pool()));
  EXPECT_ANY_THROW(generator.generate({INTEGER()}, vectorFuzzer, rng, pool()));
  EXPECT_ANY_THROW(
      generator.generateConstants({INTEGER()}, vectorFuzzer, rng, pool()));
  EXPECT_ANY_THROW(generator.generateConstants(
      {BIGINT(), BIGINT(), BIGINT()}, vectorFuzzer, rng, pool()));
}

} // namespace facebook::velox::functions::sparksql::test
