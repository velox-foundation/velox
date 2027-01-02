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

// The strings of the selected rows of an array and of a map stay valid when the
// memory they were in is overwritten.
TEST_F(WaveVectorTest, copyStrings) {
  constexpr int32_t kNumStrings = 12;
  std::vector<std::string> texts;
  texts.reserve(kNumStrings);
  for (auto i = 0; i < kNumStrings; ++i) {
    // Every third is inline.
    texts.push_back(
        i % 3 == 0
            ? fmt::format("s{}", i)
            : fmt::format("{} is not inline {}", i, std::string(i, 'x')));
  }
  constexpr int32_t kSlot = 64;
  auto bytes = arena_->allocateBytes(kNumStrings * kSlot);
  auto makeStrings = [&]() {
    auto strings = std::make_unique<WaveVector>(VARCHAR(), *arena_);
    strings->resize(kNumStrings, true);
    for (auto i = 0; i < kNumStrings; ++i) {
      auto* text = bytes->as<char>() + i * kSlot;
      memcpy(text, texts[i].data(), texts[i].size());
      strings->values<velox::StringView>()[i] =
          velox::StringView(text, static_cast<int32_t>(texts[i].size()));
      strings->nulls()[i] = i == 7 ? kNull : kNotNull;
    }
    return strings;
  };
  // Rows of 2, 3, 0, 4 and 4 strings. The last row overlaps the one before.
  const std::vector<int32_t> offsets = {0, 2, 5, 5, 8};
  const std::vector<int32_t> sizes = {2, 3, 0, 4, 4};
  auto setRows = [&](WaveVector& vector) {
    vector.resize(5, true);
    for (auto i = 0; i < 5; ++i) {
      vector.offsets()[i] = offsets[i];
      vector.sizes()[i] = sizes[i];
      vector.nulls()[i] = kNotNull;
    }
  };
  std::vector<std::unique_ptr<WaveVector>> elements;
  elements.push_back(makeStrings());
  WaveVector array(ARRAY(VARCHAR()), *arena_, std::move(elements));
  setRows(array);
  std::vector<std::unique_ptr<WaveVector>> entries;
  entries.push_back(
      WaveVector::fromVelox(
          *makeFlatVector<int64_t>(kNumStrings, [](auto i) { return i; }),
          *arena_,
          *stream_));
  entries.push_back(makeStrings());
  WaveVector map(MAP(BIGINT(), VARCHAR()), *arena_, std::move(entries));
  setRows(map);

  const std::vector<bool> selected = {true, false, true, true, true};
  // Made on the host, independent of the vectors under test.
  const auto expectedStrings = makeFlatVector<std::string>(
      kNumStrings,
      [&](auto i) { return texts[i]; },
      [](auto i) { return i == 7; });
  auto toBuffer = [&](const std::vector<int32_t>& values) {
    auto buffer = AlignedBuffer::allocate<vector_size_t>(values.size(), pool());
    std::copy(values.begin(), values.end(), buffer->asMutable<vector_size_t>());
    return buffer;
  };
  const auto expectedArray = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(VARCHAR()),
      nullptr,
      5,
      toBuffer(offsets),
      toBuffer(sizes),
      expectedStrings);
  const auto expectedMap = std::make_shared<MapVector>(
      pool(),
      MAP(BIGINT(), VARCHAR()),
      nullptr,
      5,
      toBuffer(offsets),
      toBuffer(sizes),
      makeFlatVector<int64_t>(kNumStrings, [](auto i) { return i; }),
      expectedStrings);
  // Row 0 is not given: it is always copied.
  auto rows = arena_->allocate<int32_t>(3);
  std::iota(rows->as<int32_t>(), rows->as<int32_t>() + 3, 2);
  for (auto* vector : {&array, &map}) {
    for (auto& buffer : vector->copyStrings(rows->as<int32_t>(), 3, *stream_)) {
      vector->addStringBuffer(std::move(buffer));
    }
  }
  memset(bytes->as<char>(), '?', kNumStrings * kSlot);
  const auto actualArray = array.toVelox(pool());
  const auto actualMap = map.toVelox(pool());
  for (auto i = 0; i < 5; ++i) {
    SCOPED_TRACE(fmt::format("row {}", i));
    EXPECT_EQ(
        expectedArray->equalValueAt(actualArray.get(), i, i), selected[i]);
    EXPECT_EQ(expectedMap->equalValueAt(actualMap.get(), i, i), selected[i]);
  }
  // Nothing to copy without strings.
  EXPECT_TRUE(
      WaveVector::fromVelox(*makeFlatVector<int64_t>({1, 2}), *arena_, *stream_)
          ->copyStrings(nullptr, 2, *stream_)
          .empty());
}

// The fields of a null struct row can have any content and are not read.
TEST_F(WaveVectorTest, copyStringsBelowNullStruct) {
  const std::string text = "a string that is not inline";
  auto bytes = arena_->allocateBytes(static_cast<int64_t>(text.size()));
  memcpy(bytes->as<char>(), text.data(), text.size());
  auto strings = std::make_unique<WaveVector>(VARCHAR(), *arena_);
  strings->resize(2, true);
  auto* views = strings->values<velox::StringView>();
  for (auto i = 0; i < 2; ++i) {
    views[i] =
        velox::StringView(bytes->as<char>(), static_cast<int32_t>(text.size()));
    strings->nulls()[i] = kNotNull;
  }
  std::vector<std::unique_ptr<WaveVector>> fields;
  fields.push_back(std::move(strings));
  WaveVector row(ROW("s", VARCHAR()), *arena_, std::move(fields));
  row.resize(2, true);
  row.nulls()[0] = kNotNull;
  row.nulls()[1] = kNull;

  const auto buffers = row.copyStrings(nullptr, 2, *stream_);
  EXPECT_NE(views[0].data(), bytes->as<char>());
  EXPECT_EQ(views[1].data(), bytes->as<char>());
}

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
  const auto array = makeArrayVector<int64_t>({{1, 2}, {}, {3}});
  auto waveArray = WaveVector::fromVelox(*array, *arena_, *stream_);
  // A Velox vector on the buffers of 'waveArray', e.g. as made by a function
  // that computes its result on the device.
  auto view = [](const auto* data, int32_t size) {
    return BufferView<NoopReleaser>::create(
        reinterpret_cast<const uint8_t*>(data),
        size * sizeof(*data),
        NoopReleaser{});
  };
  auto& elements = waveArray->childAt(0);
  const auto deviceArray = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(BIGINT()),
      nullptr,
      3,
      view(waveArray->offsets(), 3),
      view(waveArray->sizes(), 3),
      std::make_shared<FlatVector<int64_t>>(
          pool(),
          BIGINT(),
          nullptr,
          3,
          view(elements.values<int64_t>(), 3),
          std::vector<BufferPtr>{}));
  const auto numCopies = WaveVector::numFromVeloxCopies();
  auto again = WaveVector::fromVelox(*deviceArray, *arena_, *stream_);
  EXPECT_EQ(WaveVector::numFromVeloxCopies(), numCopies);
  EXPECT_EQ(again->offsets(), waveArray->offsets());
  EXPECT_EQ(again->childAt(0).values<int64_t>(), elements.values<int64_t>());
  velox::test::assertEqualVectors(array, again->toVelox(pool()));
}

TEST_F(WaveVectorTest, fromVeloxRetainsOffsetsAndSizes) {
  // Counts the references to a buffer.
  struct Releaser {
    void addRef() const {
      ++*numReferences;
    }

    void release() const {
      --*numReferences;
    }

    std::shared_ptr<int32_t> numReferences;
  };
  const auto array = makeArrayVector<int64_t>({{1, 2}, {}, {3}});
  auto source = WaveVector::fromVelox(*array, *arena_, *stream_);
  const auto offsetReferences = std::make_shared<int32_t>(0);
  const auto sizeReferences = std::make_shared<int32_t>(0);
  auto view = [](const int32_t* data,
                 const std::shared_ptr<int32_t>& numReferences) {
    return BufferView<Releaser>::create(
        reinterpret_cast<const uint8_t*>(data),
        3 * sizeof(int32_t),
        Releaser{numReferences});
  };
  auto deviceArray = std::make_shared<ArrayVector>(
      pool(),
      ARRAY(BIGINT()),
      nullptr,
      3,
      view(source->offsets(), offsetReferences),
      view(source->sizes(), sizeReferences),
      makeFlatVector<int64_t>({1, 2, 3}));
  auto result = WaveVector::fromVelox(*deviceArray, *arena_, *stream_);
  ASSERT_EQ(result->sizes(), source->sizes());
  deviceArray.reset();
  EXPECT_EQ(*offsetReferences, 1);
  EXPECT_EQ(*sizeReferences, 1);
  result.reset();
  EXPECT_EQ(*offsetReferences, 0);
  EXPECT_EQ(*sizeReferences, 0);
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
