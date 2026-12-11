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

#include "velox/experimental/wave/vector/WaveVector.h"

#include <cuda_runtime.h> // @manual
#include <gtest/gtest.h>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::wave {
namespace {

class WaveVectorTest : public testing::Test,
                       public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    arena_ = std::make_unique<GpuArena>(1 << 26, getAllocator(getDevice()));
    stream_ = std::make_unique<Stream>();
  }

  std::unique_ptr<GpuArena> arena_;
  std::unique_ptr<Stream> stream_;
};

TEST_F(WaveVectorTest, fromVeloxCopiesHostData) {
  const auto array = makeNullableArrayVector<int64_t>(
      {{{1, 2}}, std::nullopt, {{3, std::nullopt}}});
  const auto numCopies = WaveVector::numFromVeloxCopies();
  auto waveArray = WaveVector::fromVelox(*array, *arena_, *stream_);
  // The offsets and sizes, and the elements.
  EXPECT_EQ(WaveVector::numFromVeloxCopies() - numCopies, 2);
  velox::test::assertEqualVectors(array, waveArray->toVelox(pool()));
}

TEST_F(WaveVectorTest, fromVeloxIsZeroCopyOnDeviceData) {
  auto waveArray = WaveVector::fromVelox(
      *makeNullableArrayVector<int64_t>({{{1, 2}}, std::nullopt, {{3}}}),
      *arena_,
      *stream_);
  const auto view = waveArray->toVelox(pool());
  const auto numCopies = WaveVector::numFromVeloxCopies();
  auto again = WaveVector::fromVelox(*view, *arena_, *stream_);
  EXPECT_EQ(WaveVector::numFromVeloxCopies(), numCopies);
  EXPECT_EQ(again->offsets(), waveArray->offsets());
  EXPECT_EQ(
      again->childAt(0).values<int64_t>(),
      waveArray->childAt(0).values<int64_t>());
  velox::test::assertEqualVectors(view, again->toVelox(pool()));
}

TEST_F(WaveVectorTest, fromVeloxRejectsBoolean) {
  const auto boolean = BaseVector::create(BOOLEAN(), 0, pool());
  VELOX_ASSERT_THROW(
      WaveVector::fromVelox(*boolean, *arena_, *stream_),
      "fromVelox() does not support bit-packed BOOLEAN values");
}

TEST_F(WaveVectorTest, fromVeloxRejectsDictionaries) {
  const auto dictionary =
      wrapInDictionary(makeIndices({1, 0}), makeFlatVector<int64_t>({1, 2}));
  VELOX_ASSERT_THROW(
      WaveVector::fromVelox(*dictionary, *arena_, *stream_),
      "fromVelox() takes flat vectors, not DICTIONARY");
}

} // namespace
} // namespace facebook::velox::wave
