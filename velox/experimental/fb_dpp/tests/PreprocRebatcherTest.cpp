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

#include "velox/experimental/fb_dpp/PreprocRebatcher.h"

#include <fmt/format.h>
#include <gtest/gtest.h>
#include <torch/nativert/graph/Graph.h>

#include "a11/DenseTensor.h"
#include "a11/JaggedTensor.h"
#include "a11/KeyedJaggedTensor.h"
#include "a11/encoder/MetadataBuilder.h"
#include "velox/experimental/fb_dpp/NaturalBatchEncoder.h"
#include "velox/experimental/fb_dpp/tests/A11TensorCompare.h"
#include "velox/experimental/fb_dpp/tests/VeloxToWave.h"
#include "velox/experimental/torchwave/Executor.h"
#include "velox/experimental/torchwave/Utils.h"
#include "velox/experimental/torchwave/WaveGraph.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::fb_dpp {
namespace {

namespace encoder = a11::encoder;
using Kind = OutputRebatch::Kind;

const c10::Device kCuda{c10::kCUDA, 0};

// Keeps the ids that are not multiples of 3 and hashes them into 20 bits.
// '%<prefix>v' are the ids and '%<prefix>l' the lengths of the id lists.
// Produces '%<prefix>h', the hashed ids, and '%<prefix>n', the new lengths.
std::string filterAndHash(std::string_view prefix) {
  return fmt::format(
      R"(%{0}rem = torch.ops.aten.remainder.Scalar(self=%{0}v, other=3)
%{0}keep = torch.ops.aten.ne.Scalar(self=%{0}rem, other=0)
%{0}rows = torch.ops.aten.repeat_interleave.Tensor(repeats=%{0}l)
%{0}keepLong = torch.ops.aten.to.dtype(self=%{0}keep, dtype=ScalarType::LONG)
%{0}zeros = torch.ops.aten.zeros_like.default(self=%{0}l)
%{0}n = torch.ops.aten.index_add.default(self=%{0}zeros, dim=0, index=%{0}rows, source=%{0}keepLong)
%{0}kept = torch.ops.aten.masked_select.default(self=%{0}v, mask=%{0}keep)
%{0}shift = torch.ops.aten.__rshift__.Scalar(self=%{0}kept, other=7)
%{0}mix = torch.ops.aten.bitwise_xor.Tensor(self=%{0}kept, other=%{0}shift)
%{0}mul = torch.ops.aten.mul.Scalar(self=%{0}mix, other=1000003)
%{0}h = torch.ops.aten.bitwise_and.Scalar(self=%{0}mul, other=1048575)
)",
      prefix);
}

// A preprocessing graph over the encoder's output: the ids of a
// KeyedJaggedTensor of two features ('k') and of one id list ('h') are
// filtered and hashed, and a dense score is doubled.
class PreprocGraph {
 public:
  PreprocGraph() {
    const auto text = fmt::format(
        "graph(%kv, %kl, %hv, %hl, %score):\n{}{}"
        "%s2 = torch.ops.aten.mul.Scalar(self=%score, other=2.0)\n"
        "return(%kh, %kn, %hh, %hn, %s2)\n",
        filterAndHash("k"),
        filterAndHash("h"));
    auto graph = torch::nativert::stringToGraph(text);
    std::unordered_map<std::string, torch::_export::TensorMeta> meta;
    for (const auto* prefix : {"k", "h"}) {
      for (const auto* name :
           {"v",
            "l",
            "rem",
            "rows",
            "keepLong",
            "zeros",
            "n",
            "kept",
            "shift",
            "mix",
            "mul",
            "h"}) {
        meta[fmt::format("{}{}", prefix, name)] = tensorMeta(c10::kLong);
      }
      meta[fmt::format("{}keep", prefix)] = tensorMeta(c10::kBool);
    }
    meta["score"] = tensorMeta(c10::kFloat);
    meta["s2"] = tensorMeta(c10::kFloat);
    graph->setTensorValuesMeta(meta);
    torch::wave::setGraphDevice(graph.get(), /*isCuda=*/true);
    auto context = std::make_unique<torch::wave::ModelContext>();
    context->weights = std::make_shared<torch::nativert::Weights>(graph.get());
    context->graph = std::move(graph);
    executor_ =
        std::make_unique<torch::wave::WaveGraphExecutor>(std::move(context));
  }

  // The graph inputs taken from the encoder's output.
  static std::vector<at::Tensor> inputsOf(
      const std::vector<a11::TensorPtr>& encoded) {
    const auto& features =
        dynamic_cast<const a11::KeyedJaggedTensor&>(*encoded[0]);
    const auto& history = dynamic_cast<const a11::JaggedTensor&>(*encoded[1]);
    const auto& score = dynamic_cast<const a11::DenseTensor&>(*encoded[2]);
    std::vector<at::Tensor> inputs{
        valuesOf(*features.values()),
        features.lengths().reshape({-1}),
        valuesOf(*history.values()),
        history.lengths(),
        score.tensor()};
    return inputs;
  }

  std::vector<at::Tensor> run(const std::vector<at::Tensor>& inputs) {
    const auto& graph = executor_->graph();
    const auto& names = graph.signature().userInputs();
    auto frame = executor_->getFrame();
    for (size_t i = 0; i < inputs.size(); ++i) {
      frame->setIValue(graph.tryGetValue(names[i])->id(), inputs[i]);
    }
    auto outputs = executor_->executeWithPrefilledFrame(*frame);
    executor_->returnFrame(std::move(frame));
    std::vector<at::Tensor> result;
    result.reserve(outputs.size());
    for (auto& output : outputs) {
      result.push_back(output.toTensor());
    }
    return result;
  }

 private:
  static torch::_export::TensorMeta tensorMeta(c10::ScalarType dtype) {
    torch::_export::TensorMeta meta;
    switch (dtype) { // NOLINT(clang-diagnostic-switch-enum)
      case c10::kLong:
        meta.set_dtype(torch::_export::ScalarType::LONG);
        break;
      case c10::kBool:
        meta.set_dtype(torch::_export::ScalarType::BOOL);
        break;
      default:
        meta.set_dtype(torch::_export::ScalarType::FLOAT);
        break;
    }
    meta.set_layout(torch::_export::Layout::Strided);
    meta.set_requires_grad(false);
    torch::_export::Device device;
    device.set_type("cuda");
    device.set_index(0);
    meta.set_device(std::move(device));
    torch::_export::SymInt zero;
    zero.set_as_int(0);
    meta.set_storage_offset(std::move(zero));
    std::vector<torch::_export::SymInt> sizes(1);
    sizes[0].set_as_int(1);
    meta.set_sizes(std::move(sizes));
    return meta;
  }

  static at::Tensor valuesOf(const a11::TensorBase& values) {
    return dynamic_cast<const a11::DenseTensor&>(values).tensor();
  }

  std::unique_ptr<torch::wave::WaveGraphExecutor> executor_;
};

// The graph's computation in eager ATen.
std::vector<at::Tensor> eagerPreproc(const std::vector<at::Tensor>& inputs) {
  std::vector<at::Tensor> result;
  for (const int32_t list : {0, 2}) {
    const auto& values = inputs[list];
    const auto& lengths = inputs[list + 1];
    const auto keep = values.remainder(3).ne(0);
    const auto kept = values.masked_select(keep);
    result.push_back((kept.bitwise_xor(kept.__rshift__(7)) * 1'000'003)
                         .bitwise_and(1'048'575));
    result.push_back(
        at::zeros_like(lengths).index_add(
            0, at::repeat_interleave(lengths), keep.to(at::kLong)));
  }
  result.push_back(inputs[4] * 2);
  return result;
}

class PreprocRebatcherTest : public testing::Test, public test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    torch::wave::initialize();
  }

  // Rows of id lists with null rows and null ids, and a score.
  RowVectorPtr makeInput(vector_size_t numRows) {
    auto clicks = makeArrayVector<int64_t>(
        numRows,
        [](auto row) { return row % 5; },
        [](auto index) { return index * 7 + 1; },
        [](auto row) { return row % 13 == 0; },
        [](auto index) { return index % 11 == 0; });
    auto likes = makeArrayVector<int64_t>(
        numRows,
        [](auto row) { return (row * 3) % 4; },
        [](auto index) { return index * 5 + 2; });
    auto history = makeArrayVector<int64_t>(
        numRows,
        [](auto row) { return row % 7; },
        [](auto index) { return index * 13 + 3; },
        [](auto row) { return row % 17 == 0; });
    auto score = makeFlatVector<float>(
        numRows, [](auto row) { return static_cast<float>(row) / 4; });
    return makeRowVector(
        {"features", "history", "score"},
        {makeRowVector({"clicks", "likes"}, {clicks, likes}), history, score});
  }

  static encoder::TensorEncodingMetadata metadata() {
    return encoder::EncodingMetadata()
        .addColumn(
            "features",
            encoder::JaggedFeature()
                .combinedOutput()
                .lengths()
                .valueEncoding(encoder::DenseFeature().skipNulls())
                .build())
        .addColumn(
            "history",
            encoder::JaggedFeature()
                .lengths()
                .valueEncoding(encoder::DenseFeature().skipNulls())
                .build())
        .addColumn("score", encoder::DenseFeature().noMask().build())
        .build();
  }

  // How the graph's outputs are concatenated: the hashed ids of the two
  // features key by key, their new lengths as two segments of rows, the hashed
  // history ids as the second row set counted by its new lengths, and the
  // history lengths and the scores by rows.
  static RebatchConfig rebatchConfig(int64_t targetRows) {
    RebatchConfig config{.targetRows = targetRows, .secondaryCountsOutput = 3};
    config.outputs.resize(5);
    config.outputs[0] = {.kind = Kind::kJaggedValues, .lengthsOutput = 1};
    config.outputs[1] = {
        .kind = Kind::kSegments,
        .segments = {{.rowSet = 0}, {.rowSet = 0}},
        .numKeys = 2};
    config.outputs[2] = {.kind = Kind::kRows, .rowSet = 1};
    config.outputs[3] = {.kind = Kind::kRows};
    config.outputs[4] = {.kind = Kind::kRows};
    return config;
  }
};

TEST_F(PreprocRebatcherTest, filterHashAndConcatenate) {
  constexpr int64_t kTargetRows = 50;
  const std::vector<vector_size_t> naturalSizes{50, 37, 120, 5, 64, 1, 90};
  vector_size_t numRows{0};
  for (auto size : naturalSizes) {
    numRows += size;
  }
  const auto input = makeInput(numRows);
  NaturalBatchEncoder tensorEncoder(
      std::make_shared<const encoder::TensorEncodingMetadata>(metadata()),
      asRowType(input->type()),
      kCuda,
      *pool());
  auto* device = wave::getDevice();
  wave::setDevice(device);
  wave::GpuArena arena(1 << 26, wave::getDeviceAllocator(device));
  // The batches as a Wave scan gives them, kept while kernels may read them.
  std::vector<std::vector<wave::WaveVectorPtr>> waveBatches;
  PreprocGraph graph;
  auto preprocInputs = [&](vector_size_t offset, vector_size_t size) {
    waveBatches.push_back(veloxToWave(
        std::dynamic_pointer_cast<RowVector>(input->slice(offset, size)),
        arena));
    return PreprocGraph::inputsOf(
        tensorEncoder.encode(rawPointers(waveBatches.back())));
  };
  auto preproc = [&](vector_size_t offset, vector_size_t size) {
    return graph.run(preprocInputs(offset, size));
  };
  {
    const auto inputs = preprocInputs(0, numRows);
    const auto expected = eagerPreproc(inputs);
    const auto actual = graph.run(inputs);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_GT(expected[0].size(0), 0);
    EXPECT_LT(expected[0].size(0), inputs[0].size(0));
    for (size_t output = 0; output < expected.size(); ++output) {
      SCOPED_TRACE(fmt::format("eager output {}", output));
      expectSameTensor(expected[output], actual[output]);
    }
  }

  PreprocRebatcher rebatcher(rebatchConfig(kTargetRows), kCuda);
  std::vector<std::vector<at::Tensor>> batches;
  vector_size_t offset{0};
  for (auto size : naturalSizes) {
    rebatcher.add(preproc(offset, size), size);
    offset += size;
    while (auto batch = rebatcher.next()) {
      batches.push_back(std::move(batch.value()));
    }
  }
  if (auto batch = rebatcher.flush()) {
    batches.push_back(std::move(batch.value()));
  }
  EXPECT_EQ(rebatcher.bufferedRows(), 0);
  ASSERT_EQ(batches.size(), (numRows + kTargetRows - 1) / kTargetRows);

  for (size_t i = 0; i < batches.size(); ++i) {
    SCOPED_TRACE(fmt::format("batch {}", i));
    const auto first = static_cast<vector_size_t>(i * kTargetRows);
    const auto expected =
        preproc(first, std::min<vector_size_t>(kTargetRows, numRows - first));
    ASSERT_EQ(batches[i].size(), expected.size());
    for (size_t output = 0; output < expected.size(); ++output) {
      SCOPED_TRACE(fmt::format("output {}", output));
      expectSameTensor(expected[output], batches[i][output]);
    }
  }
}

// Rows along dimension 1 and an output without rows.
TEST_F(PreprocRebatcherTest, rowsInSecondDimension) {
  RebatchConfig config{.targetRows = 3};
  config.outputs = {
      {.kind = Kind::kRows, .rowDim = 1},
      {.kind = Kind::kConstant},
  };
  PreprocRebatcher rebatcher(config, kCuda);
  const auto options = at::TensorOptions().dtype(at::kLong).device(kCuda);
  const auto weights = at::arange(4, options);
  auto rows = at::arange(10, options).reshape({2, 5});
  rebatcher.add({rows.narrow(1, 0, 2), weights}, 2);
  rebatcher.add({rows.narrow(1, 2, 3), weights}, 3);

  auto batch = rebatcher.next();
  ASSERT_TRUE(batch.has_value());
  expectSameTensor(rows.narrow(1, 0, 3), batch.value()[0]);
  expectSameTensor(weights, batch.value()[1]);
  EXPECT_FALSE(rebatcher.next().has_value());
  batch = rebatcher.flush();
  ASSERT_TRUE(batch.has_value());
  expectSameTensor(rows.narrow(1, 3, 2), batch.value()[0]);
  EXPECT_FALSE(rebatcher.flush().has_value());
}

} // namespace
} // namespace facebook::velox::fb_dpp
