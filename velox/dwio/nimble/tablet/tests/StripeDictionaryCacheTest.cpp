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

#include "velox/dwio/nimble/tablet/StripeDictionaryCache.h"

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "velox/dwio/nimble/common/Exceptions.h"
#include "velox/dwio/nimble/common/tests/GTestUtils.h"

namespace facebook::nimble {
namespace {

TEST(StripeDictionaryCacheTest, findReturnsRegisteredEntry) {
  StripeDictionaryCache cache;
  EXPECT_EQ(cache.find(3), nullptr);
  EXPECT_FALSE(cache.contains(3));

  auto entry = cache.registerDictionary(3, [] { return nullptr; });
  EXPECT_NE(entry, nullptr);
  EXPECT_NE(cache.find(3), nullptr);
  EXPECT_TRUE(cache.contains(3));
  EXPECT_EQ(cache.find(4), nullptr);
  EXPECT_FALSE(cache.contains(4));

  NIMBLE_ASSERT_THROW(
      cache.registerDictionary(3, [] { return nullptr; }),
      "Stripe dictionary stream 3 is already registered.");

  cache.clear();
  EXPECT_EQ(cache.find(3), nullptr);
  EXPECT_FALSE(cache.contains(3));
}

TEST(StripeDictionaryCacheTest, entryOutlivesCache) {
  int generatorCalls{0};
  std::shared_ptr<StripeDictionaryCache::Entry> entry;
  {
    StripeDictionaryCache cache;
    entry = cache.registerDictionary(0, [&] {
      ++generatorCalls;
      return nullptr;
    });
  }
  entry->alphabet();
  EXPECT_EQ(generatorCalls, 1);
}

TEST(StripeDictionaryCacheTest, alphabetBuiltOnceAcrossThreads) {
  StripeDictionaryCache cache;
  std::atomic<int> generatorCalls{0};
  auto entry = cache.registerDictionary(0, [&] {
    ++generatorCalls;
    return nullptr;
  });

  constexpr int kThreads = 8;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&] { entry->alphabet(); });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(generatorCalls.load(), 1);
}

TEST(StripeDictionaryCacheTest, failedBuildIsNotRetried) {
  StripeDictionaryCache cache;
  int generatorCalls{0};
  auto entry = cache.registerDictionary(0, [&]() {
    ++generatorCalls;
    throw std::runtime_error("alphabet build failed");
    return std::shared_ptr<const SharedDictionaryAlphabet>{};
  });

  try {
    entry->alphabet();
    FAIL() << "Expected the alphabet build to throw.";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "alphabet build failed");
  }
  NIMBLE_ASSERT_THROW(
      entry->alphabet(), "Stripe dictionary stream 0 failed to load earlier.");
  // The generator may have consumed its input, so it runs only once.
  EXPECT_EQ(generatorCalls, 1);
}

} // namespace
} // namespace facebook::nimble
