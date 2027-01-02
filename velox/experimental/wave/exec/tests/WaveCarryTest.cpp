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

#include <cuda_runtime.h> // @manual
#include <folly/ScopeGuard.h>
#include <gflags/gflags.h>
#include <gtest/gtest.h>

#include <numeric>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/common/testutil/TestValue.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/OperatorTestBase.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/experimental/wave/common/Gather.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/Vectors.h"
#include "velox/experimental/wave/exec/WaveCarry.h"
#include "velox/experimental/wave/exec/WaveDriver.h"
#include "velox/experimental/wave/vector/WaveVector.h"
#include "velox/expression/VectorFunction.h"
#include "velox/vector/DecodedVector.h"

DECLARE_bool(wave_check_launches);

namespace facebook::velox::wave {
namespace {

using namespace facebook::velox::exec::test;

// host_mod3(x) = x % 3. A function Wave does not have, so the plan has a host
// run between two Wave segments.
class HostMod3Function : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    context.ensureWritable(rows, outputType, result);
    auto* flat = result->asUnchecked<FlatVector<int64_t>>();
    DecodedVector input(*args[0], rows);
    rows.applyToSelected([&](vector_size_t row) {
      if (input.isNullAt(row)) {
        flat->setNull(row, true);
      } else {
        flat->set(row, input.valueAt<int64_t>(row) % 3);
      }
    });
  }
};

// host_empty_array(x): an empty array for every row, so the elements vector
// has no rows. A function Wave does not have.
class HostEmptyArrayFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& /*args*/,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    auto* pool = context.pool();
    const auto size = rows.end();
    result = std::make_shared<ArrayVector>(
        pool,
        outputType,
        nullptr,
        size,
        allocateOffsets(size, pool),
        allocateSizes(size, pool),
        BaseVector::create(BIGINT(), 0, pool));
  }
};

// host_array_copy(a): a flat copy of the array a. A function Wave does not
// have.
class HostArrayCopyFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    result = BaseVector::create(outputType, rows.end(), context.pool());
    result->copy(args[0].get(), 0, 0, rows.end());
  }
};

// host_wrap(x): the values of the bigint x, which must be in device memory,
// without null flags, in reverse order in a dictionary that has null flags
// but no nulls. A
// Wave result passed through by Velox operators can look like this. A
// function Wave does not have.
class HostWrapFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    auto base = args[0];
    while (base->encoding() == VectorEncoding::Simple::DICTIONARY) {
      base = base->valueVector();
    }
    VELOX_CHECK_EQ(base->encoding(), VectorEncoding::Simple::FLAT);
    const auto size = rows.end();
    auto* pool = context.pool();
    auto values = std::make_shared<FlatVector<int64_t>>(
        pool,
        outputType,
        nullptr,
        size,
        base->asUnchecked<FlatVector<int64_t>>()->values(),
        std::vector<BufferPtr>{});
    // The rows in reverse, so the dictionary is gathered, not taken in place.
    auto indices = allocateIndices(size, pool);
    auto* rawIndices = indices->asMutable<vector_size_t>();
    for (auto i = 0; i < size; ++i) {
      rawIndices[i] = size - 1 - i;
    }
    result = BaseVector::wrapInDictionary(
        allocateNulls(size, pool, bits::kNotNull), indices, size, values);
  }
};

// Copies 'count' values at 'device', in device or managed memory, to host.
template <typename T>
std::vector<T> fromDevice(const T* device, int64_t count) {
  std::vector<T> host(count);
  if (count > 0) {
    VELOX_CHECK_EQ(
        static_cast<int32_t>(cudaMemcpy(
            host.data(), device, count * sizeof(T), cudaMemcpyDefault)),
        static_cast<int32_t>(cudaSuccess));
  }
  return host;
}

// Rows of wave_test_device_sum() that read their array argument from device
// memory.
int64_t deviceSumRows{0};

// wave_test_device_sum(a, x) = x plus the sum of the elements of the bigint
// array a, null if x or a is null. A WaveDeviceFunction whose argument 'a' can
// be a WaveDeviceArgument, which it reads from device memory. 'x' is an
// ordinary argument.
class WaveTestDeviceSumFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    const auto size = rows.end();
    std::vector<std::optional<int64_t>> sums(size);
    if (const auto* device = WaveDeviceArgument::from(*args[0])) {
      for (const auto& part : device->parts()) {
        auto& array = *part.source;
        const auto offsets = fromDevice(array.offsets(), array.size());
        const auto sizes = fromDevice(array.sizes(), array.size());
        const auto nulls = array.mayHaveNulls()
            ? fromDevice(array.nulls(), array.size())
            : std::vector<uint8_t>();
        auto& elements = array.childAt(0);
        const auto values =
            fromDevice(elements.values<int64_t>(), elements.size());
        rows.applyToSelected([&](auto row) {
          const auto index = part.indices[row];
          if (index == kGatherSkip || index == kGatherZero ||
              (!nulls.empty() && nulls[index] == kNull)) {
            return;
          }
          int64_t sum = 0;
          for (auto i = 0; i < sizes[index]; ++i) {
            sum += values[offsets[index] + i];
          }
          sums[row] = sum;
          ++deviceSumRows;
        });
      }
    } else {
      DecodedVector decoded(*args[0], rows);
      auto* arrays = decoded.base()->asUnchecked<ArrayVector>();
      DecodedVector elements(*arrays->elements());
      rows.applyToSelected([&](vector_size_t row) {
        if (decoded.isNullAt(row)) {
          return;
        }
        const auto index = decoded.index(row);
        int64_t sum = 0;
        for (auto i = 0; i < arrays->sizeAt(index); ++i) {
          sum += elements.valueAt<int64_t>(arrays->offsetAt(index) + i);
        }
        sums[row] = sum;
      });
    }
    DecodedVector x(*args[1], rows);
    context.ensureWritable(rows, outputType, result);
    auto* flat = result->asUnchecked<FlatVector<int64_t>>();
    rows.applyToSelected([&](vector_size_t row) {
      if (x.isNullAt(row) || !sums[row].has_value()) {
        flat->setNull(row, true);
      } else {
        flat->set(row, x.valueAt<int64_t>(row) + *sums[row]);
      }
    });
  }
};

// Fields that wave_test_device_row_sum() got as WaveDeviceArguments.
int64_t deviceRowFields{0};

// wave_test_device_row_sum(row(a, b), x) =
// wave_test_device_sum(a, wave_test_device_sum(b, x)) for a ROW of bigint
// arrays, which can have WaveDeviceArguments as fields.
class WaveTestDeviceRowSumFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const override {
    VELOX_CHECK_EQ(args[0]->encoding(), VectorEncoding::Simple::ROW);
    VectorPtr sum = args[1];
    for (const auto& field : args[0]->asUnchecked<RowVector>()->children()) {
      deviceRowFields += WaveDeviceArgument::from(*field) != nullptr;
      std::vector<VectorPtr> fieldArgs{field, sum};
      VectorPtr fieldSum;
      WaveTestDeviceSumFunction().apply(
          rows, fieldArgs, outputType, context, fieldSum);
      sum = fieldSum;
    }
    context.moveOrCopyResult(sum, rows, result);
  }
};

// The carried column that wave_test_device_hold() keeps, and its values when it
// was taken.
std::shared_ptr<WaveVector> heldVector;
std::vector<int64_t> heldValues;
int64_t numHeldChecks{0};

// wave_test_device_hold(a, x) = x. Keeps the device memory of the bigint column
// 'a' of the first batch and checks in the next one that it did not change.
class WaveTestDeviceHoldFunction : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& /*rows*/,
      std::vector<VectorPtr>& args,
      const TypePtr& /*outputType*/,
      exec::EvalCtx& /*context*/,
      VectorPtr& result) const override {
    const auto* device = WaveDeviceArgument::from(*args[0]);
    VELOX_CHECK_NOT_NULL(device);
    if (heldVector != nullptr) {
      VELOX_CHECK(
          fromDevice(heldVector->values<int64_t>(), heldVector->size()) ==
          heldValues);
      ++numHeldChecks;
      heldVector.reset();
    } else if (numHeldChecks == 0) {
      heldVector = device->parts()[0].source;
      heldValues =
          fromDevice(heldVector->values<int64_t>(), heldVector->size());
    }
    result = args[1];
  }
};

class WaveCarryTest : public OperatorTestBase {
 protected:
  void SetUp() override {
    OperatorTestBase::SetUp();
    if (int device; cudaGetDevice(&device) != cudaSuccess) {
      GTEST_SKIP() << "No CUDA detected, skipping all tests";
    }
    wave::registerWave();
    exec::registerVectorFunction(
        "host_mod3",
        {exec::FunctionSignatureBuilder()
             .returnType("bigint")
             .argumentType("bigint")
             .build()},
        std::make_unique<HostMod3Function>());
    exec::registerVectorFunction(
        "host_empty_array",
        {exec::FunctionSignatureBuilder()
             .returnType("array(bigint)")
             .argumentType("bigint")
             .build()},
        std::make_unique<HostEmptyArrayFunction>());
    exec::registerVectorFunction(
        "host_array_copy",
        {exec::FunctionSignatureBuilder()
             .returnType("array(bigint)")
             .argumentType("array(bigint)")
             .build()},
        std::make_unique<HostArrayCopyFunction>());
    exec::registerVectorFunction(
        "host_wrap",
        {exec::FunctionSignatureBuilder()
             .returnType("bigint")
             .argumentType("bigint")
             .build()},
        std::make_unique<HostWrapFunction>());
    for (const auto* name : {"wave_test_device_sum", "host_device_sum"}) {
      exec::registerVectorFunction(
          name,
          {exec::FunctionSignatureBuilder()
               .returnType("bigint")
               .argumentType("array(bigint)")
               .argumentType("bigint")
               .build()},
          std::make_unique<WaveTestDeviceSumFunction>(),
          exec::VectorFunctionMetadataBuilder()
              .defaultNullBehavior(false)
              .build());
    }
    // host_device_sum is the same function without the registration, so it
    // gets its arguments in host memory.
    registerWaveDeviceFunction(
        "wave_test_device_sum", {.deviceArguments = {0}});
    exec::registerVectorFunction(
        "wave_test_device_row_sum",
        {exec::FunctionSignatureBuilder()
             .returnType("bigint")
             .argumentType("row(array(bigint),array(bigint))")
             .argumentType("bigint")
             .build()},
        std::make_unique<WaveTestDeviceRowSumFunction>(),
        exec::VectorFunctionMetadataBuilder()
            .defaultNullBehavior(false)
            .build());
    registerWaveDeviceFunction(
        "wave_test_device_row_sum", {.deviceArguments = {0}});
    exec::registerVectorFunction(
        "wave_test_device_hold",
        {exec::FunctionSignatureBuilder()
             .returnType("bigint")
             .argumentType("bigint")
             .argumentType("bigint")
             .build()},
        std::make_unique<WaveTestDeviceHoldFunction>(),
        exec::VectorFunctionMetadataBuilder()
            .defaultNullBehavior(false)
            .build());
    registerWaveDeviceFunction(
        "wave_test_device_hold", {.deviceArguments = {0}});
    FLAGS_wave_check_launches = true;
  }

  gflags::FlagSaver flagSaver_;

  // Device gathers of the last assertCarried().
  int64_t numGathers_{0};

  // Columns the resumed Wave segment of the last assertCarried() copied from
  // host memory.
  int64_t numHostInputColumns_{0};

  // Runs 'plan' with Velox on CPU, without the Wave driver adapter.
  RowVectorPtr runOnCpu(const core::PlanNodePtr& plan) {
    auto saved = std::move(exec::DriverFactory::adapters);
    exec::DriverFactory::adapters.clear();
    auto guard = folly::makeGuard(
        [&]() { exec::DriverFactory::adapters = std::move(saved); });
    return AssertQueryBuilder(plan).copyResults(pool());
  }

  core::PlanNodePtr withCarry(const core::PlanNodePtr& plan) {
    return insertWaveCarry(plan, [&](const core::PlanNode& node) {
      return isWaveRunnable(node, *pool());
    });
  }

  // Runs 'plan' with a device result consumer and returns the values of its
  // columns, which must be bigint, as the consumer got them. The query itself
  // must give no rows.
  RowVectorPtr runWithConsumer(const core::PlanNodePtr& plan) {
    constexpr const char* kQueryId = "device_result_consumer";
    const auto numColumns = plan->outputType()->size();
    std::vector<std::vector<std::optional<int64_t>>> columns(numColumns);
    WaveDriver::setDeviceResultConsumer(
        kQueryId, [&](const WaveDeviceResult& result) {
          VELOX_CHECK_EQ(result.vectors.size(), numColumns);
          const auto status = fromDevice(result.status, result.numBlocks);
          for (size_t i = 0; i < numColumns; ++i) {
            appendActiveRows(
                *result.vectors[i], result.indices[i], status, columns[i]);
          }
        });
    auto guard = folly::makeGuard(
        [&]() { WaveDriver::setDeviceResultConsumer(kQueryId, nullptr); });
    AssertQueryBuilder(plan)
        .queryCtx(
            core::QueryCtx::Builder()
                .executor(driverExecutor_.get())
                .queryId(kQueryId)
                .build())
        .assertEmptyResults();
    std::vector<VectorPtr> children;
    for (const auto& column : columns) {
      children.push_back(makeNullableFlatVector<int64_t>(column));
    }
    return makeRowVector(children);
  }

  // Appends the active rows of the bigint column 'vector' of a
  // WaveDeviceResult to 'values'.
  static void appendActiveRows(
      WaveVector& vector,
      const int32_t* const* indices,
      const std::vector<BlockStatus>& status,
      std::vector<std::optional<int64_t>>& values) {
    const auto data = fromDevice(vector.values<int64_t>(), vector.size());
    const auto nulls = vector.mayHaveNulls()
        ? fromDevice(vector.nulls(), vector.size())
        : std::vector<uint8_t>();
    const auto blocks = indices == nullptr
        ? std::vector<const int32_t*>(status.size())
        : fromDevice(indices, status.size());
    for (size_t block = 0; block < status.size(); ++block) {
      const auto numRows = status[block].numRows;
      const auto rows = blocks[block] == nullptr
          ? std::vector<int32_t>()
          : fromDevice(blocks[block], numRows);
      for (auto i = 0; i < numRows; ++i) {
        const auto row = rows.empty() ? block * kBlockSize + i : rows[i];
        values.push_back(
            !nulls.empty() && nulls[row] == kNull ? std::nullopt
                                                  : std::optional(data[row]));
      }
    }
  }

  // Batches of c0 = row, c1 = 10 * row (null in every 7th row), c2 = a string
  // of the row and c3 = an array of 0 to 4 elements.
  std::vector<RowVectorPtr> makeData(int32_t numBatches, int32_t batchSize) {
    std::vector<RowVectorPtr> batches;
    for (auto batch = 0; batch < numBatches; ++batch) {
      const int64_t start = batch * batchSize;
      batches.push_back(makeRowVector({
          makeFlatVector<int64_t>(
              batchSize, [&](auto row) { return start + row; }),
          makeFlatVector<int64_t>(
              batchSize,
              [&](auto row) { return 10 * (start + row); },
              nullEvery(7)),
          makeFlatVector<std::string>(
              batchSize,
              [&](auto row) { return fmt::format("row {}", start + row); }),
          makeArrayVector<int64_t>(
              batchSize,
              [&](auto row) { return (start + row) % 5; },
              [&](auto index) { return index; }),
      }));
    }
    return batches;
  }

  using RuntimeStats = std::unordered_map<std::string, RuntimeMetric>;

  // Runs 'plan' with the carry and checks that it gives the CPU result of
  // 'plan', that the run had two Wave operators and that every batch
  // was carried. Returns the runtime stats of the resuming Wave operator.
  RuntimeStats assertCarried(const core::PlanNodePtr& plan) {
    return assertCarriedOverRuns(plan, 1).back();
  }

  // Like assertCarried() for a plan with 'numRuns' host runs, each with a Wave
  // operator before and after it. Returns the runtime stats of all Wave
  // operators.
  std::vector<RuntimeStats> assertCarriedOverRuns(
      const core::PlanNodePtr& plan,
      int32_t numRuns) {
    auto expected = runOnCpu(plan);
    auto carried = withCarry(plan);
    EXPECT_NE(carried, plan) << "No carry inserted";
    std::shared_ptr<exec::Task> task;
    numGathers_ = WaveVector::numGathers();
    numHostInputColumns_ = numHostInputColumns();
    auto result = AssertQueryBuilder(carried).copyResults(pool(), task);
    numGathers_ = WaveVector::numGathers() - numGathers_;
    numHostInputColumns_ = numHostInputColumns() - numHostInputColumns_;
    assertEqualResults({expected}, {result});
    std::vector<RuntimeStats> waveStats;
    for (const auto& pipeline : task->taskStats().pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.operatorType == "Wave") {
          waveStats.push_back(op.runtimeStats);
        }
      }
    }
    VELOX_CHECK_EQ(waveStats.size(), numRuns + 1);
    for (auto i = 1; i < waveStats.size(); ++i) {
      EXPECT_TRUE(waveStats[i].contains("wave.carryBatches"));
      EXPECT_LT(0, waveStats[i]["wave.carryBatches"].max);
    }
    return waveStats;
  }

  // The columns carried around each host run of 'plan', from the leaf.
  static std::vector<std::vector<std::string>> carriedOfRuns(
      const core::PlanNodePtr& plan) {
    std::vector<std::vector<std::string>> runs;
    for (auto node = plan; node != nullptr;
         node = node->sources().empty() ? nullptr : node->sources()[0]) {
      if (const auto info = waveCarryInfo(node->id())) {
        runs.insert(runs.begin(), info->carried);
      }
    }
    return runs;
  }
};

TEST_F(WaveCarryTest, hostFilter) {
  // The host filter drops rows, so the carried columns go through the row
  // numbers.
  auto data = makeData(5, 1'000);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c2", "c3", "c0 + c1 AS s"})
                  .filter("host_mod3(c0) <> 0")
                  .project({"c0", "c2", "c3", "s * 2 AS s2"})
                  .planNode();
  auto stats = assertCarried(plan);
  EXPECT_EQ(stats["wave.carryIdentityBatches"].max, 0);
  // The carried columns read after the filter, c2, c3 and s, were gathered on
  // the device in each batch. c1 is carried but not read.
  EXPECT_GE(numGathers_, 3 * stats["wave.carryBatches"].max);
  // c0, which the filter reads, comes back as a dictionary over the first
  // segment's device memory: nothing comes from host memory.
  EXPECT_EQ(numHostInputColumns_, 0);
}

TEST_F(WaveCarryTest, nestedColumns) {
  // Map and array of string columns cross a filter that drops rows. Their
  // offsets and sizes are gathered on the device, their elements stay.
  constexpr int32_t kBatchSize = 1'000;
  std::vector<RowVectorPtr> data;
  for (auto batch = 0; batch < 4; ++batch) {
    const int64_t start = batch * kBatchSize;
    data.push_back(makeRowVector({
        makeFlatVector<int64_t>(
            kBatchSize, [&](auto row) { return start + row; }),
        makeMapVector<int64_t, int64_t>(
            kBatchSize,
            [&](auto row) { return (start + row) % 4; },
            [&](auto index) { return index; },
            [&](auto index) { return index * 10; },
            nullEvery(9)),
        makeArrayVector<std::string>(
            kBatchSize,
            [&](auto row) { return (start + row) % 3; },
            [&](auto index) {
              return fmt::format("a longer string {}", start + index);
            },
            nullEvery(11)),
    }));
  }
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c2", "c0 * 2 AS d"})
                  .filter("host_mod3(c0) = 1")
                  .project({"c0", "c1", "c2", "d + 1 AS d1"})
                  .planNode();
  auto stats = assertCarried(plan);
  EXPECT_EQ(stats["wave.carryIdentityBatches"].max, 0);
  EXPECT_EQ(numHostInputColumns_, 0);
}

TEST_F(WaveCarryTest, hostProject) {
  // A host projection keeps the rows, so the carried columns are the first
  // Wave segment's output as they are.
  auto data = makeData(5, 1'000);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c2", "c3", "c0 + c1 AS s"})
                  .project({"c0", "c1", "c2", "c3", "s", "host_mod3(c0) AS m"})
                  .project({"c1 + m AS c1m", "c2", "c3", "s"})
                  .planNode();
  auto stats = assertCarried(plan);
  EXPECT_EQ(
      stats["wave.carryIdentityBatches"].max, stats["wave.carryBatches"].max);
  // The carried columns are used in place.
  EXPECT_EQ(numGathers_, 0);
}

TEST_F(WaveCarryTest, hostRewritesColumn) {
  auto data = makeData(2, 100);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c2", "host_mod3(c0) AS c1"})
                  .project({"c2", "c1 + 1 AS result"})
                  .planNode();
  assertCarried(plan);
}

#ifndef NDEBUG
TEST_F(WaveCarryTest, interleavedBatch) {
  SCOPED_TESTVALUE_SET(
      "facebook::velox::exec::Driver::runInternal::addInput",
      std::function<void(exec::Operator*)>([](exec::Operator*) {
        // Simulate another driver publishing its second batch on this thread.
        WaveCarryBridge otherBridge(std::vector<column_index_t>{});
        otherBridge.push({});
        otherBridge.push({});
      }));
  auto data = makeData(2, 100);
  auto plan = PlanBuilder()
                  .values(data)
                  .filter("host_mod3(c0) = 1")
                  .project({"c2", "c1 + 1 AS result"})
                  .planNode();
  assertCarried(plan);
}
#endif

TEST_F(WaveCarryTest, unsupportedResume) {
  auto data = makeData(1, 100);
  auto plan = PlanBuilder()
                  .values(data)
                  .filter("host_mod3(c0) = 1")
                  .project({"host_mod3(c1) AS result"})
                  .planNode();
  auto carried = insertWaveCarry(plan, [&](const core::PlanNode& node) {
    return node.id() == plan->id() || isWaveRunnable(node, *pool());
  });
  ASSERT_NE(carried, plan);
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(carried).copyResults(pool()),
      "Cannot resume Wave after the host run");
}

TEST_F(WaveCarryTest, emptyHostArrays) {
  // The host run makes arrays that are all empty. The resumed Wave segment
  // copies them from host memory, elements without rows included.
  auto data = makeData(3, 500);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c0 + c1 AS s"})
                  .project({"c0", "s", "host_empty_array(c0) AS e"})
                  .project({"s + 1 AS s1", "e"})
                  .planNode();
  assertCarried(plan);
  EXPECT_LT(0, numHostInputColumns_);
}

TEST_F(WaveCarryTest, hostArraysToOutput) {
  // The host run reads an array from the first Wave segment and makes a new
  // one. The resumed Wave segment passes both to its output unchanged.
  auto data = makeData(3, 500);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c3", "c0 + c1 AS s"})
                  .project({"s", "c3", "host_array_copy(c3) AS e"})
                  .project({"s + 1 AS s1", "c3", "e"})
                  .planNode();
  assertCarried(plan);
}

TEST_F(WaveCarryTest, hostInputWithNullFlagsButNoNulls) {
  // The host run gives the resumed Wave segment a dictionary over device
  // memory of the first segment that has null flags but no nulls. The
  // segment must read its rows, not null flags it never wrote.
  auto data = makeData(3, 500);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c0 * 2 AS d", "c0 + c1 AS s"})
                  .project({"s", "host_wrap(d) AS w", "host_mod3(c0) AS m"})
                  .project({"s + m AS sm", "w"})
                  .planNode();
  assertCarried(plan);
}

TEST_F(WaveCarryTest, resultReferencesHostArray) {
  // A function of the resumed Wave segment returns a host array without a
  // copy: its result references the elements of the host input, which is
  // also a result.
  auto data = makeData(3, 500);
  auto plan =
      PlanBuilder()
          .values(data)
          .project({"c0", "c3", "c0 + c1 AS s"})
          .project({"s", "host_array_copy(c3) AS e", "host_mod3(c0) AS m"})
          .project({"s + m AS sm", "e", "if(m >= 0, e, e) AS f"})
          .planNode();
  assertCarried(plan);
}

TEST_F(WaveCarryTest, noCarry) {
  // The host run reads every column, so nothing is carried.
  auto data = makeData(1, 100);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0 + 1 AS c0"})
                  .project({"host_mod3(c0) AS m"})
                  .project({"m + 1 AS m1"})
                  .planNode();
  EXPECT_EQ(withCarry(plan), plan);
}

TEST_F(WaveCarryTest, registrationEndsWithPlan) {
  auto plan = PlanBuilder().values(makeData(1, 10)).planNode();
  const auto id = plan->id();
  registerWaveCarry(plan, {.resumeNodeId = "resume", .carried = {"c0"}});
  auto info = waveCarryInfo(id);
  ASSERT_TRUE(info.has_value());
  EXPECT_EQ(info->resumeNodeId, "resume");

  plan.reset();
  EXPECT_FALSE(waveCarryInfo(id).has_value());
}

TEST_F(WaveCarryTest, planNodeWithoutRegistration) {
  // The plan has the row numbers of a carry but no carry.
  auto plan = PlanBuilder()
                  .values(makeData(1, 10))
                  .project({fmt::format("c0 AS \"{}\"", kWaveRowNumber)})
                  .project({fmt::format(
                      "host_mod3(\"{0}\") AS \"{0}\"", kWaveRowNumber)})
                  .planNode();
  VELOX_ASSERT_THROW(
      AssertQueryBuilder(plan).copyResults(pool()),
      "The Wave carry of the plan node is not registered");
}

TEST_F(WaveCarryTest, heldBatches) {
  WaveCarryBridge bridge(std::vector<column_index_t>{});
  VELOX_ASSERT_THROW(bridge.lastSequence(), "No carried Wave batch is held");
  for (auto i = 0; i < 100; ++i) {
    EXPECT_EQ(bridge.push({}), i);
    EXPECT_EQ(bridge.lastSequence(), i);
    EXPECT_EQ(bridge.batch(i).sequence, i);
  }
  EXPECT_EQ(bridge.batch(0).sequence, 0);
  bridge.clear();
  EXPECT_EQ(bridge.numHeld(), 0);
  EXPECT_EQ(bridge.push({}), 100);
  VELOX_ASSERT_THROW(bridge.batch(99), "Carried Wave batch is no longer held");
}

TEST_F(WaveCarryTest, batchesReleased) {
  // The first segment frees each batch when it continues, also one that the
  // Velox operators drop as a whole.
  const auto data = makeData(10, 500);
  for (const std::string filter :
       {"host_mod3(c0) = 1", "host_mod3(c0) < 3 and c0 >= 4000"}) {
    SCOPED_TRACE(filter);
    const auto stats = assertCarried(
        PlanBuilder()
            .values(data)
            .filter(filter)
            .project({"c2", "c3", "c1 + 1 AS r"})
            .planNode());
    EXPECT_LE(2, stats.at("wave.carryBatches").max);
    EXPECT_EQ(stats.at("wave.carryMaxHeldBatches").max, 1);
  }
}

TEST_F(WaveCarryTest, twoHostRuns) {
  // Three Wave segments with two host runs between them. c2, c3, s and a skip
  // both, so the last segment gets them from the first. t, which the second
  // segment computes, skips the second.
  constexpr int32_t kNumBatches = 6;
  // Batches of different sizes: a later one needs larger vectors.
  auto data = makeData(kNumBatches - 1, 1'000);
  data.push_back(makeData(1, 5'000)[0]);
  auto makePlan = [&](const std::string& firstHost,
                      const std::string& secondHost) {
    PlanBuilder builder;
    builder.values(data).project(
        {"c0",
         "c1",
         "c2",
         "c3",
         "c0 + c1 AS s",
         "c0 * 3 AS d",
         "transform(c3, x -> x + 1) AS a"});
    auto addHost = [&](const std::string& expr,
                       std::vector<std::string> columns,
                       const std::string& result) {
      if (expr.starts_with("filter ")) {
        builder.filter(expr.substr(7));
        columns.push_back("c0 AS " + result);
      } else {
        columns.push_back(expr + " AS " + result);
      }
      return columns;
    };
    auto first =
        addHost(firstHost, {"c0", "c1", "c2", "c3", "s", "d", "a"}, "m");
    builder.project(first).project(
        {"c0", "c2", "c3", "s", "a", "c1 + d + m AS t"});
    auto second = addHost(secondHost, {"c0", "c2", "c3", "s", "a", "t"}, "n");
    return builder.project(second)
        .project({"c2", "c3", "a", "s + n AS s1", "t * 2 AS t2"})
        .planNode();
  };
  struct TestCase {
    std::string firstHost;
    std::string secondHost;
    // True if the resumed segment takes the carried columns as they are.
    bool firstIdentity;
    bool secondIdentity;
    std::string debugString() const {
      return fmt::format("{} / {}", firstHost, secondHost);
    }
  };
  const std::string kFirst = "filter host_mod3(c0) <> 0";
  const std::string kSecond = "filter host_mod3(c0) <> 1";
  const std::string kKeep = "host_mod3(c0)";
  for (const auto& testCase : std::vector<TestCase>{
           {kKeep, kKeep, true, true},
           {kFirst, kSecond, false, false},
           {kKeep, kSecond, true, false},
           {kFirst, kKeep, false, true}}) {
    SCOPED_TRACE(testCase.debugString());
    const auto plan = makePlan(testCase.firstHost, testCase.secondHost);
    const auto withRuns = withCarry(plan);
    const auto runs = carriedOfRuns(withRuns);
    ASSERT_EQ(runs.size(), 2);
    // The columns that go from the first segment to the last.
    for (const std::string name : {"c2", "c3", "s", "a"}) {
      for (const auto& run : runs) {
        EXPECT_NE(std::find(run.begin(), run.end(), name), run.end()) << name;
      }
    }
    EXPECT_EQ(std::find(runs[0].begin(), runs[0].end(), "t"), runs[0].end());
    EXPECT_NE(std::find(runs[1].begin(), runs[1].end(), "t"), runs[1].end());

    auto stats = assertCarriedOverRuns(plan, 2);
    EXPECT_EQ(stats[1]["wave.carryBatches"].max, kNumBatches);
    EXPECT_EQ(
        stats[1]["wave.carryIdentityBatches"].max,
        testCase.firstIdentity ? kNumBatches : 0);
    EXPECT_EQ(stats[2]["wave.carryBatches"].max, kNumBatches);
    EXPECT_EQ(
        stats[2]["wave.carryIdentityBatches"].max,
        testCase.secondIdentity ? kNumBatches : 0);
    // The first segment gets its computed vectors s, d and a back after each
    // batch, the second only t: the others are not its own.
    EXPECT_EQ(stats[0]["wave.carryReturnedVectors"].max, 3 * kNumBatches);
    EXPECT_EQ(stats[1]["wave.carryReturnedVectors"].max, kNumBatches);
  }
}

TEST_F(WaveCarryTest, referencedVectorNotReused) {
  // The host run keeps a carried vector over the next batch of the first
  // segment, which must not write it.
  heldVector.reset();
  numHeldChecks = 0;
  const auto plan =
      PlanBuilder()
          .values(makeData(5, 1'000))
          .project({"c0", "c1", "c0 * 7 AS s"})
          .project({"c1", "s", "wave_test_device_hold(s, c0) AS h"})
          .project({"c1 + h AS r", "s + 1 AS s1"})
          .planNode();
  const auto carried = withCarry(plan);
  ASSERT_NE(carried, plan);
  const auto expected = runOnCpu(
      PlanBuilder()
          .values(makeData(5, 1'000))
          .project({"c1 + c0 AS r", "c0 * 7 + 1 AS s1"})
          .planNode());
  assertEqualResults(
      {expected}, {AssertQueryBuilder(carried).copyResults(pool())});
  EXPECT_EQ(numHeldChecks, 1);
}

TEST_F(WaveCarryTest, nullRowNumbers) {
  // An operator of the host run can make rows that come from no input row.
  // Their carried columns are null.
  const auto plan = PlanBuilder()
                        .values(makeData(3, 100))
                        .filter("host_mod3(c0) <> 0")
                        .project({"c2", "c1 + 1 AS result"})
                        .planNode();
  const auto carried = withCarry(plan);
  ASSERT_NE(carried, plan);
  const auto& resume = dynamic_cast<const core::ProjectNode&>(*carried);
  for (const std::string isNull : {"c0 >= 0", "host_mod3(c0) = 1"}) {
    SCOPED_TRACE(isNull);
    std::vector<std::string> projections;
    for (const auto& name : resume.sources()[0]->outputType()->names()) {
      projections.push_back(
          name == kWaveRowNumber
              ? fmt::format(
                    "if({0}, null::bigint, \"{1}\") AS \"{1}\"", isNull, name)
              : name);
    }
    const auto withNulls = PlanBuilder(
                               resume.sources()[0],
                               std::make_shared<core::PlanNodeIdGenerator>(100),
                               pool())
                               .project(projections)
                               .planNode();
    const auto result =
        AssertQueryBuilder(
            std::make_shared<core::ProjectNode>(
                resume.id(), resume.names(), resume.projections(), withNulls))
            .copyResults(pool());

    const auto expected = runOnCpu(
        PlanBuilder()
            .values(makeData(3, 100))
            .filter("host_mod3(c0) <> 0")
            .project(
                {fmt::format("if({}, null::varchar, c2) AS c2", isNull),
                 fmt::format("if({}, null::bigint, c1 + 1) AS result", isNull)})
            .planNode());
    assertEqualResults({expected}, {result});
  }
}

TEST_F(WaveCarryTest, deviceArgument) {
  // c3 is read only as the device argument of wave_test_device_sum(), so it
  // stays in device memory; x is read on the host and c1 is carried.
  auto data = makeData(5, 1'000);
  auto plan = [&](const std::string& function) {
    return PlanBuilder()
        .values(data)
        .project({"c0", "c1", "c3", "c0 * 2 AS x"})
        .project({"c0", "c1", fmt::format("{}(c3, x) AS s", function)})
        .project({"c0 + s AS r", "c1"})
        .planNode();
  };
  deviceSumRows = 0;
  const auto loads = WaveDeviceArgument::numLoads();
  assertCarried(plan("wave_test_device_sum"));
  EXPECT_EQ(deviceSumRows, 5'000);
  EXPECT_EQ(WaveDeviceArgument::numLoads(), loads);

  // Without the registration the array is converted to Velox for the
  // function.
  deviceSumRows = 0;
  assertCarried(plan("host_device_sum"));
  EXPECT_EQ(deviceSumRows, 0);
}

TEST_F(WaveCarryTest, deviceArgumentAfterFilter) {
  // A host filter drops rows before the function, so the device argument
  // has the rows of the first segment's batch that pass. With a Wave filter
  // in the first segment, these rows are also a selection of the first
  // segment's vectors.
  auto data = makeData(5, 1'000);
  for (const bool waveFilter : {false, true}) {
    SCOPED_TRACE(fmt::format("waveFilter: {}", waveFilter));
    auto builder = PlanBuilder().values(data);
    if (waveFilter) {
      builder.filter("c0 % 4 <> 1");
    }
    auto plan = builder.project({"c0", "c1", "c3", "c0 * 2 AS x"})
                    .filter("host_mod3(c0) <> 0")
                    .project({"c0", "c1", "wave_test_device_sum(c3, x) AS s"})
                    .project({"c0 + s AS r", "c1"})
                    .planNode();
    deviceSumRows = 0;
    const auto loads = WaveDeviceArgument::numLoads();
    assertCarried(plan);
    int64_t passing = 0;
    for (auto row = 0; row < 5'000; ++row) {
      passing += row % 3 != 0 && (!waveFilter || row % 4 != 1);
    }
    EXPECT_EQ(deviceSumRows, passing);
    EXPECT_EQ(WaveDeviceArgument::numLoads(), loads);
  }
}

TEST_F(WaveCarryTest, deviceArgumentRowConstructor) {
  // The fields of a row constructor that is a device argument stay in device
  // memory. With a field that is also read on the host, only the other one
  // does.
  auto data = makeData(5, 1'000);
  for (auto& batch : data) {
    auto columns = batch->children();
    columns.push_back(
        makeArrayVector<int64_t>(
            batch->size(),
            [](auto row) { return row % 3; },
            [](auto index) { return index; }));
    batch = makeRowVector({"c0", "c1", "c2", "c3", "d3"}, columns);
  }
  for (const bool readOnHost : {false, true}) {
    SCOPED_TRACE(fmt::format("readOnHost: {}", readOnHost));
    std::vector<std::string> projections{
        "c0",
        "c1",
        "wave_test_device_row_sum(row_constructor(c3, d3), x) AS s",
        readOnHost ? "host_array_copy(d3) AS d3c" : "x AS d3c"};
    auto plan = PlanBuilder()
                    .values(data)
                    .project({"c0", "c1", "c3", "d3", "c0 * 2 AS x"})
                    .project(projections)
                    .project({"c0 + s AS r", "c1", "d3c"})
                    .planNode();
    deviceSumRows = 0;
    deviceRowFields = 0;
    const auto loads = WaveDeviceArgument::numLoads();
    assertCarried(plan);
    EXPECT_EQ(deviceSumRows, readOnHost ? 5'000 : 10'000);
    EXPECT_LT(0, deviceRowFields);
    EXPECT_EQ(WaveDeviceArgument::numLoads(), loads);
  }
}

TEST_F(WaveCarryTest, deviceArgumentReadOnHost) {
  // c3 is also read by a host function, so it goes to Velox and the device
  // function gets it in host memory.
  auto data = makeData(5, 1'000);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c3", "c0 * 2 AS x"})
                  .project(
                      {"c0",
                       "c1",
                       "wave_test_device_sum(c3, x) AS s",
                       "host_array_copy(c3) AS c3c"})
                  .project({"c0 + s AS r", "c1", "c3c"})
                  .planNode();
  deviceSumRows = 0;
  assertCarried(plan);
  EXPECT_EQ(deviceSumRows, 0);
}

TEST_F(WaveCarryTest, deviceArgumentLoad) {
  // host_array_copy() is not a device function but copies its argument with
  // BaseVector::copy(): a WaveDeviceArgument there is loaded to host memory.
  registerWaveDeviceFunction("host_array_copy", {.deviceArguments = {0}});
  auto guard = folly::makeGuard(
      []() { registerWaveDeviceFunction("host_array_copy", {}); });
  auto data = makeData(5, 1'000);
  // An expression writes the array in installments and only for the rows that
  // pass the filter before it.
  for (const auto* array : {"c3", "reverse(c3)"}) {
    SCOPED_TRACE(array);
    auto plan = PlanBuilder()
                    .values(data)
                    .filter("c0 % 4 <> 1")
                    .project({"c0", "c1", fmt::format("{} AS a", array)})
                    .filter("host_mod3(c0) <> 1")
                    .project({"c0", "c1", "host_array_copy(a) AS ac"})
                    .project({"c0 + 1 AS r", "c1", "ac"})
                    .planNode();
    const auto loads = WaveDeviceArgument::numLoads();
    assertCarried(plan);
    EXPECT_LT(loads, WaveDeviceArgument::numLoads());
  }
}

TEST_F(WaveCarryTest, deviceResultConsumer) {
  auto data = makeData(5, 1'000);
  auto plan = PlanBuilder()
                  .values(data)
                  .filter("c0 % 3 <> 0")
                  .project({"c0 + 1 AS a", "c1 * 2 AS b"})
                  .planNode();
  const auto expected = runOnCpu(plan);
  assertEqualResults({expected}, {runWithConsumer(plan)});

  // The consumer is removed and was only for its query.
  assertEqualResults(
      {expected}, {AssertQueryBuilder(plan).copyResults(pool())});
}

TEST_F(WaveCarryTest, deviceResultConsumerAfterHostRun) {
  // The first Wave segment gives its output to the host filter, not to the
  // consumer.
  auto data = makeData(5, 1'000);
  auto plan = PlanBuilder()
                  .values(data)
                  .project({"c0", "c1", "c0 + c1 AS s"})
                  .filter("host_mod3(c0) <> 0")
                  .project({"c0 + 1 AS a", "c1 + 1 AS b", "s * 2 AS s2"})
                  .planNode();
  auto carried = withCarry(plan);
  ASSERT_NE(carried, plan);
  assertEqualResults({runOnCpu(plan)}, {runWithConsumer(carried)});
}

TEST_F(WaveCarryTest, deviceResultConsumerOfConstant) {
  auto plan = PlanBuilder()
                  .values(makeData(1, 100))
                  .project({"c0 + 1 AS a", "5 AS five"})
                  .planNode();
  VELOX_ASSERT_THROW(
      runWithConsumer(plan),
      "A device result consumer cannot take constant result columns");
}

} // namespace
} // namespace facebook::velox::wave
