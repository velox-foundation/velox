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

#include <array>
#include <random>

#include "velox/buffer/Buffer.h"
#include "velox/exec/prefixsort/PrefixSortAlgorithm.h"
#include "velox/exec/prefixsort/tests/utils/EncoderTestUtils.h"

DEFINE_int32(sort_data_seed, 1, "random test data generate seed.");

using namespace facebook::velox;
using namespace facebook::velox::exec;

namespace {

class PrefixSortAlgorithmBenchmark {
 public:
  void seed(int32_t seed) {
    rng_.seed(seed);
  }

  void runQuickSort(std::vector<int64_t> vec) {
    char* start = (char*)vec.data();
    uint32_t entrySize = sizeof(int64_t);
    auto swapBuffer = AlignedBuffer::allocate<char>(entrySize, pool_.get());
    auto sortRunner =
        prefixsort::PrefixSortRunner(entrySize, swapBuffer->asMutable<char>());
    sortRunner.quickSort(
        start, start + entrySize * vec.size(), [&](char* a, char* b) {
          return memcmp(a, b, 8);
        });
  }

  std::vector<int64_t> generateTestVector(int32_t size) {
    std::vector<int64_t> randomTestVec(size);
    std::generate(randomTestVec.begin(), randomTestVec.end(), [&]() {
      return folly::Random::rand64(rng_);
    });
    prefixsort::test::encodeInPlace(randomTestVec);
    return randomTestVec;
  }

 private:
  std::shared_ptr<memory::MemoryPool> pool_{
      memory::memoryManager()->addLeafPool()};
  folly::Random::DefaultGenerator rng_;
};

std::unique_ptr<PrefixSortAlgorithmBenchmark> bm;

std::vector<int64_t> data10k;
std::vector<int64_t> data100k;
std::vector<int64_t> data1000k;
std::vector<int64_t> data10000k;

BENCHMARK(PrefixSort_algorithm_10k) {
  bm->runQuickSort(data10k);
}

BENCHMARK(PrefixSort_algorithm_100k) {
  bm->runQuickSort(data100k);
}

BENCHMARK(PrefixSort_algorithm_1000k) {
  bm->runQuickSort(data1000k);
}

BENCHMARK(PrefixSort_algorithm_10000k) {
  bm->runQuickSort(data10000k);
}

// One or two native-endian key words followed by the row address.
template <size_t kWords>
struct FixedKeyEntry {
  std::array<uint64_t, kWords> key;
  uint64_t row;
};
static_assert(sizeof(FixedKeyEntry<1>) == 16);
static_assert(sizeof(FixedKeyEntry<2>) == 24);

template <size_t kWords, typename MakeKey>
void benchmarkFixedKeys(
    unsigned iterations,
    size_t numRows,
    uint32_t radixBytes,
    MakeKey makeKey) {
  folly::BenchmarkSuspender suspender;
  using Entry = FixedKeyEntry<kWords>;
  std::mt19937_64 rng(FLAGS_sort_data_seed);
  std::vector<Entry> input(numRows);
  for (size_t i = 0; i < numRows; ++i) {
    input[i] = {makeKey(rng), i};
  }
  Entry swap;
  prefixsort::PrefixSortRunner runner(
      sizeof(Entry), reinterpret_cast<char*>(&swap));
  const auto compare = [](const char* lhs, const char* rhs) {
    const auto& a = reinterpret_cast<const Entry*>(lhs)->key;
    const auto& b = reinterpret_cast<const Entry*>(rhs)->key;
    for (size_t i = 0; i < kWords; ++i) {
      if (a[i] != b[i]) {
        return a[i] < b[i] ? -1 : 1;
      }
    }
    return 0;
  };
  for (unsigned i = 0; i < iterations; ++i) {
    auto entries = input;
    auto* begin = reinterpret_cast<char*>(entries.data());
    auto* end = begin + entries.size() * sizeof(Entry);
    suspender.dismiss();
    if (radixBytes == 0) {
      runner.quickSort(begin, end, compare);
    } else {
      runner.radixSort(
          begin, end, radixBytes, compare, radixBytes == sizeof(swap.key));
    }
    suspender.rehire();
    std::vector<bool> seen(numRows);
    for (size_t j = 0; j < numRows; ++j) {
      const auto& entry = entries[j];
      VELOX_CHECK(entry.key == input.at(entry.row).key);
      VELOX_CHECK(!seen[entry.row]);
      seen[entry.row] = true;
      VELOX_CHECK(j == 0 || entries[j - 1].key <= entry.key);
    }
  }
}

void fixedKeys(unsigned iterations, bool commonFirstWord, uint32_t radixBytes) {
  benchmarkFixedKeys<2>(iterations, 1'000'000, radixBytes, [&](auto& rng) {
    const auto first = rng();
    return std::array<uint64_t, 2>{commonFirstWord ? 0 : first, rng()};
  });
}

BENCHMARK_NAMED_PARAM(fixedKeys, randomQuickSort, false, 0);
BENCHMARK_RELATIVE_NAMED_PARAM(fixedKeys, randomRadix8, false, 8);
BENCHMARK_RELATIVE_NAMED_PARAM(fixedKeys, randomRadix16, false, 16);
BENCHMARK_DRAW_LINE();
BENCHMARK_NAMED_PARAM(fixedKeys, commonFirstWordQuickSort, true, 0);
BENCHMARK_RELATIVE_NAMED_PARAM(fixedKeys, commonFirstWordRadix8, true, 8);
BENCHMARK_RELATIVE_NAMED_PARAM(fixedKeys, commonFirstWordRadix16, true, 16);

enum class BigintDistribution { kRandom, kCommonHigh6, kDistinct16 };

void singleBigint(
    unsigned iterations,
    size_t numRows,
    BigintDistribution distribution,
    uint32_t radixBytes) {
  benchmarkFixedKeys<1>(iterations, numRows, radixBytes, [&](auto& rng) {
    uint64_t key = rng();
    if (distribution == BigintDistribution::kCommonHigh6) {
      key &= 0xffff;
    } else if (distribution == BigintDistribution::kDistinct16) {
      // Spread the 16 values over different high-byte buckets.
      key = (key & 15) * 0x1111111111111111ULL;
    }
    return std::array<uint64_t, 1>{key};
  });
}

void addSingleBigintBenchmarks(
    size_t size,
    BigintDistribution distribution,
    std::string_view name) {
  for (const bool radix : {false, true}) {
    const auto label = fmt::format(
        "{}singleBigint_{}_{}_{}",
        radix ? "%" : "",
        name,
        size,
        radix ? "Radix" : "QuickSort");
    folly::addBenchmark(__FILE__, label, [=](unsigned iterations) {
      singleBigint(iterations, size, distribution, radix ? 8 : 0);
      return iterations;
    });
  }
}

} // namespace

int main(int argc, char** argv) {
  folly::Init init(&argc, &argv);
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  bm = std::make_unique<PrefixSortAlgorithmBenchmark>();
  bm->seed(FLAGS_sort_data_seed);
  data10k = bm->generateTestVector(10'000);
  data100k = bm->generateTestVector(100'000);
  data1000k = bm->generateTestVector(1'000'000);
  data10000k = bm->generateTestVector(10'000'000);
  // Cover both top-level cutoffs on every platform. Uniform random inputs of
  // 16,384 and 32,768 rows average 64 and 128 rows per first-byte bucket.
  for (auto size : {63, 64, 65, 127, 128, 129, 16'384, 32'768, 1'000'000}) {
    addSingleBigintBenchmarks(size, BigintDistribution::kRandom, "random");
  }
  addSingleBigintBenchmarks(
      1'000'000, BigintDistribution::kCommonHigh6, "commonHigh6");
  addSingleBigintBenchmarks(
      1'000'000, BigintDistribution::kDistinct16, "distinct16");
  folly::runBenchmarks();
  return 0;
}
