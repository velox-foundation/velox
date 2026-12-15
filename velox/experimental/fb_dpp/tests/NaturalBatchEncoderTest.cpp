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

#include "velox/experimental/fb_dpp/NaturalBatchEncoder.h"

#include <cuda_runtime.h> // @manual
#include <gtest/gtest.h>

#include <unordered_set>

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/encoder/MetadataBuilder.h"
#include "a11/encoder/TensorEncoder.h"
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/experimental/fb_dpp/tests/A11TensorCompare.h"
#include "velox/experimental/fb_dpp/tests/VeloxToWave.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::fb_dpp {
namespace {

namespace encoder = a11::encoder;
using encoder::DenseFeature;
using encoder::EncodingMetadata;
using encoder::JaggedFeature;
using encoder::NullHandling;

class NaturalBatchEncoderTest : public testing::Test,
                                public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  void SetUp() override {
    auto* device = wave::getDevice();
    wave::setDevice(device);
    deviceArena_ = std::make_unique<wave::GpuArena>(
        1 << 26, wave::getDeviceAllocator(device));
    hostArena_ = std::make_unique<wave::GpuArena>(
        1 << 26, wave::getHostAllocator(device));
  }

  // Encodes the Wave vectors of 'input' and expects the tensors of
  // a11::encode() on 'input'. The columns in 'hostColumns' are in host memory
  // and are expected on the CPU, the others in device memory and on the
  // device.
  void assertSameAsCpu(
      const RowVectorPtr& input,
      encoder::TensorEncodingMetadata metadata,
      const std::unordered_set<std::string>& hostColumns = {}) {
    const auto& rowType = asRowType(input->type());
    std::vector<wave::WaveVectorPtr> waveInput;
    for (column_index_t i = 0; i < input->childrenSize(); ++i) {
      auto& arena = hostColumns.contains(rowType->nameOf(i)) ? *hostArena_
                                                             : *deviceArena_;
      waveInput.push_back(veloxToWave(input->childAt(i), arena));
    }
    auto shared =
        std::make_shared<const encoder::TensorEncodingMetadata>(metadata);
    NaturalBatchEncoder gpuEncoder(shared, rowType, kCuda, *pool());
    const auto actual = gpuEncoder.encode(rawPointers(waveInput));
    const auto names = gpuEncoder.columnNames();
    ASSERT_EQ(actual.size(), names.size());
    for (size_t i = 0; i < names.size(); ++i) {
      SCOPED_TRACE(names[i]);
      const auto& column = metadata.columns()->at(names[i]);
      const auto expected = a11::encode(input->childAt(names[i]), &column);
      expectSameTensor(*expected, *actual[i]);
      EXPECT_EQ(
          tensorDevice(*actual[i]).is_cuda(), !hostColumns.contains(names[i]));
    }
  }

  // Rows of each supported column kind, with nulls at each level. The arrays,
  // maps and structs are a slice or a dictionary over vectors with more
  // elements than the rows refer to.
  RowVectorPtr makeNestedBatch(vector_size_t numRows) {
    const auto allLists = makeArrayVector<int32_t>(
        2 * numRows + 3,
        [](auto row) { return row % 9; },
        [](auto index) { return index * 3; },
        [](auto row) { return row % 11 == 0; },
        [](auto index) { return index % 5 == 0; });
    const auto innerEvents = makeArrayVector<double>(
        3 * numRows,
        [](auto row) { return row % 4; },
        [](auto index) { return index * 0.5; },
        [](auto row) { return row % 6 == 0; },
        [](auto index) { return index % 7 == 0; });
    std::vector<vector_size_t> eventOffsets(numRows);
    std::vector<vector_size_t> nullEvents;
    for (vector_size_t row = 0; row < numRows; ++row) {
      eventOffsets[row] = 3 * row;
      if (row % 8 == 3) {
        nullEvents.push_back(row);
      }
    }
    const auto events = makeArrayVector(eventOffsets, innerEvents, nullEvents);
    const auto scores = makeMapVector<int64_t, float>(
        numRows,
        [](auto row) { return row % 6; },
        [](auto index) { return index; },
        [](auto index) { return index / 2.0f; },
        [](auto row) { return row % 9 == 0; },
        [](auto index) { return index % 4 == 0; });
    auto features = makeRowVector(
        {"clicks", "likes"},
        {makeArrayVector<int64_t>(
             numRows,
             [](auto row) { return row % 3; },
             [](auto index) { return index * 7; },
             nullptr,
             [](auto index) { return index % 5 == 1; }),
         makeArrayVector<int64_t>(
             numRows,
             [](auto row) { return (row * 5) % 4; },
             [](auto index) { return index + 100; })});
    for (vector_size_t row = 0; row < numRows; row += 10) {
      features->setNull(row, true);
    }
    return makeRowVector(
        {"ids", "lists", "events", "scores", "features"},
        {makeFlatVector<int64_t>(
             numRows, [](auto row) { return row * 2; }, nullEvery(7)),
         allLists->slice(numRows + 3, numRows),
         wrapInDictionary(reversedIndices(numRows), events),
         scores,
         wrapInDictionary(reversedIndices(numRows), features)});
  }

  static encoder::TensorEncodingMetadata nestedBatchMetadata() {
    return EncodingMetadata()
        .addColumn("ids", DenseFeature().build())
        .addColumn(
            "lists", JaggedFeature().valueEncoding(DenseFeature()).build())
        .addColumn(
            "events",
            JaggedFeature()
                .lengths()
                .valueEncoding(
                    JaggedFeature().valueEncoding(DenseFeature().noMask()))
                .build())
        .addColumn(
            "scores",
            JaggedFeature()
                .valueEncoding(DenseFeature().weighted().skipNulls())
                .build())
        .addColumn(
            "features",
            JaggedFeature()
                .combinedOutput()
                .lengths()
                .valueEncoding(DenseFeature().skipNulls())
                .build())
        .build();
  }

  BufferPtr reversedIndices(vector_size_t numRows) {
    return makeIndices(
        numRows, [numRows](auto row) { return numRows - 1 - row; });
  }

  const c10::Device kCuda{c10::kCUDA, 0};
  std::unique_ptr<wave::GpuArena> deviceArena_;
  std::unique_ptr<wave::GpuArena> hostArena_;
};

TEST_F(NaturalBatchEncoderTest, dense) {
  auto ids = makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, 5});
  auto scores = wrapInDictionary(
      makeIndices({4, 3, 2, 1, 0}),
      makeNullableFlatVector<float>({0.5, std::nullopt, 1.5, 2.5, 3.5}));
  auto counts = makeConstant<int32_t>(7, 5);
  auto ratios = makeFlatVector<double>({0.1, 0.2, 0.3, 0.4, 0.5});
  auto input = makeRowVector(
      {"ids", "scores", "counts", "ratios"}, {ids, scores, counts, ratios});
  assertSameAsCpu(
      input,
      EncodingMetadata()
          .addColumn("ids", DenseFeature().combinedOutput().build())
          .addColumn("scores", DenseFeature().noMask().build())
          .addColumn("counts", DenseFeature().build())
          .addColumn("ratios", DenseFeature().noMask().build())
          .build());
}

TEST_F(NaturalBatchEncoderTest, emptyBatch) {
  auto input = makeRowVector(
      {"ids", "lists"},
      {makeFlatVector<int64_t>({}), makeArrayVector<int64_t>({})});
  assertSameAsCpu(
      input,
      EncodingMetadata()
          .addColumn("ids", DenseFeature().build())
          .addColumn(
              "lists",
              JaggedFeature().valueEncoding(DenseFeature().skipNulls()).build())
          .build());
}

TEST_F(NaturalBatchEncoderTest, jagged) {
  auto lists = makeArrayVectorFromJson<int64_t>(
      {"[1, 2, null]", "null", "[]", "[4]", "[null, 6, 7, 8]"});
  auto floats = wrapInDictionary(
      makeIndices({1, 0, 1, 2, 0}),
      makeArrayVectorFromJson<float>({"[1.5]", "[null, 2.5]", "null"}));
  auto input = makeRowVector({"lists", "floats"}, {lists, floats});
  for (const auto nullHandling :
       {NullHandling::ADD_MASK, NullHandling::NO_MASK, NullHandling::SKIP}) {
    for (const bool lengths : {false, true}) {
      SCOPED_TRACE(
          fmt::format(
              "{} {}",
              static_cast<int>(nullHandling),
              lengths ? "lengths" : ""));
      auto column = [&]() {
        DenseFeature values;
        values.nullHandling(nullHandling);
        JaggedFeature jagged;
        if (lengths) {
          jagged.lengths();
        }
        return jagged.valueEncoding(std::move(values)).build();
      };
      assertSameAsCpu(
          input,
          EncodingMetadata()
              .addColumn("lists", column())
              .addColumn("floats", column())
              .build());
    }
  }
}

TEST_F(NaturalBatchEncoderTest, weighted) {
  auto maps = makeMapVectorFromJson<int64_t, float>(
      {"{1: 0.5, 2: null, 3: 1.5}", "null", "{}", "{4: 2.5}"});
  auto input = makeRowVector({"scores"}, {maps});
  assertSameAsCpu(
      input,
      EncodingMetadata()
          .addColumn(
              "scores",
              JaggedFeature()
                  .valueEncoding(DenseFeature().weighted().skipNulls())
                  .build())
          .build());
}

TEST_F(NaturalBatchEncoderTest, event) {
  auto events = makeNestedArrayVectorFromJson<int64_t>(
      {"[[1, 2], [3]]", "null", "[[4, null, 6], null, []]", "[]"});
  auto input = makeRowVector({"events"}, {events});
  for (const bool lengths : {false, true}) {
    SCOPED_TRACE(lengths ? "lengths" : "offsets");
    JaggedFeature column;
    if (lengths) {
      column.lengths();
    }
    assertSameAsCpu(
        input,
        EncodingMetadata()
            .addColumn(
                "events",
                column
                    .valueEncoding(
                        JaggedFeature().valueEncoding(DenseFeature().noMask()))
                    .build())
            .build());
  }
}

TEST_F(NaturalBatchEncoderTest, keyedJagged) {
  auto features = makeRowVector(
      {"clicks", "likes"},
      {makeArrayVectorFromJson<int64_t>({"[1, 2]", "null", "[3, null]", "[]"}),
       makeArrayVectorFromJson<int64_t>({"[10]", "[11, 12]", "null", "[13]"})});
  features->setNull(3, true);
  auto input = makeRowVector({"features"}, {features});
  assertSameAsCpu(
      input,
      EncodingMetadata()
          .addColumn(
              "features",
              JaggedFeature()
                  .combinedOutput()
                  .lengths()
                  .valueEncoding(DenseFeature().skipNulls())
                  .build())
          .build());
}

// Batches of the sizes a Wave scan gives, below, at and above a thread block
// of rows, with arrays, maps and structs whose elements have their own
// lengths.
TEST_F(NaturalBatchEncoderTest, naturalLengths) {
  for (const vector_size_t numRows : {1, 255, 256, 257, 1'000}) {
    SCOPED_TRACE(fmt::format("{} rows", numRows));
    assertSameAsCpu(makeNestedBatch(numRows), nestedBatchMetadata());
  }
}

// Columns in host memory go to the CPU encoder, the others in the same batch
// to the device.
TEST_F(NaturalBatchEncoderTest, hostMemory) {
  assertSameAsCpu(
      makeNestedBatch(257),
      nestedBatchMetadata(),
      {"ids", "events", "features"});
}

TEST_F(NaturalBatchEncoderTest, unsupported) {
  const auto rowType = ROW({{"names", VARCHAR()}});
  const auto metadata =
      EncodingMetadata().addColumn("names", DenseFeature().build()).build();
  EXPECT_EQ(
      NaturalBatchEncoder::unsupportedReason(metadata, *rowType),
      "names: dense columns must be SINGLE or COMBINED BIGINT, INTEGER, REAL "
      "or DOUBLE");
  VELOX_ASSERT_USER_THROW(
      NaturalBatchEncoder(
          std::make_shared<const encoder::TensorEncodingMetadata>(metadata),
          rowType,
          kCuda,
          *pool()),
      "Column cannot be encoded on the GPU: names");
}

} // namespace
} // namespace facebook::velox::fb_dpp
