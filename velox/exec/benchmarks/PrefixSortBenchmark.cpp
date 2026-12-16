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
#include <folly/Benchmark.h>
#include <folly/init/Init.h>

#include <deque>
#include <random>

#include "velox/common/base/ConcurrentRuntimeStatWriter.h"
#include "velox/exec/PrefixSort.h"
#include "velox/exec/benchmarks/OrderByBenchmarkUtil.h"

using namespace facebook::velox;
using namespace facebook::velox::exec;

DEFINE_bool(
    fixed_width_radix,
    common::PrefixSortConfig{}.enabledRadixSort,
    "Use the fixed-width radix backend for eligible PrefixSort cases.");

DEFINE_bool(
    cancellable_sort,
    false,
    "Pass a live cancellation token without requesting cancellation.");

namespace {

class TestCase {
 public:
  TestCase(memory::MemoryPool* pool, const RowVectorPtr& input, int numKeys)
      : pool_(pool) {
    const auto rowType = input->rowType();
    std::vector<TypePtr> keyTypes;
    std::vector<TypePtr> dependentTypes;
    for (auto i = 0; i < rowType->size(); ++i) {
      if (i < numKeys) {
        keyTypes.push_back(rowType->childAt(i));
      } else {
        dependentTypes.push_back(rowType->childAt(i));
      }
    }
    data_ = std::make_unique<RowContainer>(keyTypes, dependentTypes, pool);
    storeRows(input->size(), input);

    // Initialize CompareFlags, it could be same for each key in benchmark.
    for (int i = 0; i < numKeys; ++i) {
      compareFlags_.push_back(
          {true, true, false, CompareFlags::NullHandlingMode::kNullAsValue});
    }
  }

  auto sort(const common::PrefixSortConfig& config) const {
    std::vector<char*, memory::StlAllocator<char*>> sorted(
        rows_.begin(), rows_.end(), *pool_);
    PrefixSort::sort(data_.get(), compareFlags_, config, pool_, sorted, token_);
    return sorted;
  }

  void checkShortStringSort(const common::PrefixSortConfig& config) const {
    ConcurrentRuntimeStatWriter writer;
    RuntimeStatWriterScopeGuard guard(&writer);
    const auto sorted = sort(config);
    const auto stats = writer.runtimeStats();
    VELOX_CHECK_EQ(stats.at("numPrefixSortKeys").sum, 1);
    // A 12-byte key occupies two words followed by the row pointer.
    VELOX_CHECK_EQ(
        stats.contains("numFixedWidthRadixSortRows"),
        config.enabledRadixSort &&
            sorted.size() >= prefixsort::PrefixSortRunner::minRadixRows(24));
    VELOX_CHECK(
        std::is_sorted(sorted.begin(), sorted.end(), [&](char* a, char* b) {
          return data_->compareRows(a, b, compareFlags_) < 0;
        }));
  }

 private:
  // Store data into the RowContainer to mock the behavior of SortBuffer.
  void storeRows(int numRows, const RowVectorPtr& data) {
    rows_.resize(numRows);
    for (auto row = 0; row < numRows; ++row) {
      rows_[row] = data_->newRow();
    }
    for (auto column = 0; column < data->childrenSize(); ++column) {
      DecodedVector decoded(*data->childAt(column));
      data_->store(decoded, folly::Range(rows_.data(), numRows), column);
    }
  }

  const folly::CancellationSource source_;
  const folly::CancellationToken token_{
      FLAGS_cancellable_sort ? source_.getToken() : folly::CancellationToken{}};
  // Rows address stored in RowContainer
  std::vector<char*> rows_;
  std::unique_ptr<RowContainer> data_;
  memory::MemoryPool* const pool_;
  std::vector<CompareFlags> compareFlags_;
};

// You could config threshold, e.i. 0, to test prefix-sort for small
// dateset.
static const common::PrefixSortConfig kDefaultSortConfig(1024, 100, 50);

// For small dataset, in some test environments, if std-sort is defined in the
// benchmark file, the test results may be strangely regressed. When the
// threshold is particularly large, PrefixSort is actually std-sort, hence, we
// can use this as std-sort benchmark base.
static const common::PrefixSortConfig
    kStdSortConfig(1024, std::numeric_limits<int>::max(), 50);

class PrefixSortBenchmark {
 public:
  PrefixSortBenchmark(memory::MemoryPool* pool) : pool_(pool) {
    config_.enabledRadixSort = FLAGS_fixed_width_radix;
  }

  void addBenchmark(
      const std::string& name,
      size_t numRows,
      int iterations,
      int numKeys,
      std::function<RowVectorPtr()> makeInput,
      bool shortStrings = false) {
    // Only materialize datasets selected by --bm_regex. Both backends share
    // the same stored rows and start from the same pointer order.
    auto* slot = &testCases_.emplace_back();
    auto getCase = [=, this]() -> const TestCase& {
      if (!*slot) {
        folly::BenchmarkSuspender suspended;
        *slot = std::make_unique<TestCase>(pool_, makeInput(), numKeys);
        if (shortStrings) {
          (*slot)->checkShortStringSort(config_);
        }
      }
      return **slot;
    };
    auto add = [&](const std::string& label, common::PrefixSortConfig config) {
      folly::addBenchmark(__FILE__, label, [=]() {
        const auto& testCase = getCase();
        for (int i = 0; i < iterations; ++i) {
          testCase.sort(config);
        }
        return numRows * iterations;
      });
    };
    add("StdSort_" + name, kStdSortConfig);
    add(shortStrings ? "%PrefixSort_" + name : "%PrefixSort", config_);
  }

 private:
  common::PrefixSortConfig config_{kDefaultSortConfig};
  std::deque<std::unique_ptr<TestCase>> testCases_;
  memory::MemoryPool* pool_;
};

RowVectorPtr shortVarcharRows(
    memory::MemoryPool* pool,
    vector_size_t size,
    bool commonPrefix) {
  std::mt19937 rng(19);
  auto strings =
      BaseVector::create<FlatVector<StringView>>(VARCHAR(), size, pool);
  std::string key(12, 'x');
  for (vector_size_t i = 0; i < size; ++i) {
    for (size_t j = commonPrefix ? 8 : 0; j < key.size(); ++j) {
      key[j] = 'a' + rng() % 26;
    }
    strings->set(i, StringView(key));
  }
  return std::make_shared<RowVector>(
      pool, ROW({VARCHAR()}), nullptr, size, std::vector<VectorPtr>{strings});
}

} // namespace

int main(int argc, char** argv) {
  folly::Init init(&argc, &argv);

  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  auto rootPool = memory::memoryManager()->addRootPool();
  auto leafPool = rootPool->addLeafChild("leaf");

  PrefixSortBenchmark bm(leafPool.get());

  OrderByBenchmarkUtil::addBenchmarks([&](const std::string& testName,
                                          size_t numRows,
                                          const RowTypePtr& rowType,
                                          int iterations,
                                          int numKeys) {
    bm.addBenchmark(
        testName,
        numRows,
        iterations,
        numKeys,
        [pool = leafPool.get(), rowType, numRows] {
          return OrderByBenchmarkUtil::fuzzRows(rowType, numRows, pool);
        });
  });

  for (const auto size : {100, 1'000, 10'000, 1'000'000}) {
    for (const bool commonPrefix : {false, true}) {
      const auto name = fmt::format(
          "shortVarchar12_{}_{}", commonPrefix ? "common8" : "random", size);
      bm.addBenchmark(
          name,
          size,
          1,
          1,
          [size, commonPrefix, pool = leafPool.get()] {
            return shortVarcharRows(pool, size, commonPrefix);
          },
          true);
    }
  }
  folly::runBenchmarks();
  return 0;
}
