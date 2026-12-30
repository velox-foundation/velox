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

#include "velox/serializers/KeyString.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <folly/Benchmark.h>
#include <folly/Random.h>
#include <folly/init/Init.h>

#include "velox/common/memory/Memory.h"

namespace facebook::velox::serializer::test {
namespace {

constexpr uint32_t kNumStrings{10'000};

// What the cost of a string depends on: its length, how many of its bytes take
// an escape byte, and its sort order.
struct StringSpec {
  uint32_t minLength;
  uint32_t maxLength;
  uint32_t percentEscaped{0};
  bool descending{false};

  std::string name() const {
    return fmt::format(
        "{}_to_{}_bytes{}{}",
        minLength,
        maxLength,
        percentEscaped > 0 ? fmt::format("_{}pct_escaped", percentEscaped) : "",
        descending ? "_descending" : "");
  }
};

// Runs KeyString on random strings, each in a key of its own.
class KeyStringBenchmark {
 public:
  explicit KeyStringBenchmark(const StringSpec& spec)
      : descending_{spec.descending},
        values_{makeValues(spec)},
        pool_{memory::memoryManager()->addLeafPool()} {
    size_t numBytes{0};
    for (const auto& value : values_) {
      numBytes += KeyString::encodedSize(value);
    }
    keyBytes_.resize(numBytes);

    keys_.reserve(values_.size());
    auto* output = keyBytes_.data();
    for (const auto& value : values_) {
      const auto* const key = output;
      output = KeyString::encode(value, descending_, output);
      keys_.emplace_back(key, output - key);
    }
  }

  void encodedSize() const {
    size_t numBytes{0};
    for (const auto& value : values_) {
      numBytes += KeyString::encodedSize(value);
    }
    folly::doNotOptimizeAway(numBytes);
  }

  void encode() {
    auto* output = keyBytes_.data();
    for (const auto& value : values_) {
      output = KeyString::encode(value, descending_, output);
    }
    folly::doNotOptimizeAway(output);
  }

  void decode() {
    for (const auto key : keys_) {
      size_t offset{0};
      folly::doNotOptimizeAway(
          KeyString::decode(
              key, descending_, pool_.get(), offset, decodeBuffer_));
    }
  }

 private:
  static std::vector<std::string> makeValues(const StringSpec& spec) {
    std::mt19937 rng{42};
    std::vector<std::string> values(kNumStrings);
    for (auto& value : values) {
      value.resize(
          folly::Random::rand32(spec.minLength, spec.maxLength + 1, rng));
      for (auto& byte : value) {
        const bool escaped =
            folly::Random::rand32(100, rng) < spec.percentEscaped;
        byte = escaped
            ? '\1'
            : static_cast<char>('a' + folly::Random::rand32(26, rng));
      }
    }
    return values;
  }

  const bool descending_;
  const std::vector<std::string> values_;
  const std::shared_ptr<memory::MemoryPool> pool_;

  // The keys of 'values_', which point into 'keyBytes_'.
  std::vector<std::string_view> keys_;
  std::vector<char> keyBytes_;
  // Holds the strings that decode() copies.
  BufferPtr decodeBuffer_;
};

// Adds a benchmark that reports the time of 'run' per string.
template <typename Run>
void addBenchmark(const std::string& name, const Run& run) {
  folly::addBenchmark(__FILE__, name, [run](unsigned iterations) -> unsigned {
    for (unsigned i = 0; i < iterations; ++i) {
      run();
    }
    return iterations * kNumStrings;
  });
}

// Adds the benchmarks of 'spec'. Returns their strings, which must outlive the
// benchmark runs. The registered benchmarks do not own them, as folly destroys
// those after the memory manager.
[[nodiscard]] std::unique_ptr<KeyStringBenchmark> addBenchmarks(
    const StringSpec& spec) {
  auto owned = std::make_unique<KeyStringBenchmark>(spec);
  auto* const benchmark = owned.get();
  const auto name = spec.name();
  // The size does not depend on the sort order.
  if (!spec.descending) {
    addBenchmark(
        "encodedSize_" + name, [benchmark] { benchmark->encodedSize(); });
  }
  addBenchmark("encode_" + name, [benchmark] { benchmark->encode(); });
  addBenchmark("decode_" + name, [benchmark] { benchmark->decode(); });
  return owned;
}

} // namespace
} // namespace facebook::velox::serializer::test

int main(int argc, char** argv) {
  using namespace facebook::velox;
  using serializer::test::StringSpec;

  const folly::Init init{&argc, &argv};
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  std::vector<std::unique_ptr<serializer::test::KeyStringBenchmark>> benchmarks;
  for (const auto& [minLength, maxLength] :
       std::vector<std::pair<uint32_t, uint32_t>>{
           {0, 7}, {8, 15}, {16, 31}, {32, 32}, {33, 63}, {90, 110}}) {
    for (const auto& spec :
         {StringSpec{.minLength = minLength, .maxLength = maxLength},
          StringSpec{
              .minLength = minLength,
              .maxLength = maxLength,
              .percentEscaped = 2},
          StringSpec{
              .minLength = minLength,
              .maxLength = maxLength,
              .percentEscaped = 100},
          StringSpec{
              .minLength = minLength,
              .maxLength = maxLength,
              .descending = true}}) {
      benchmarks.push_back(serializer::test::addBenchmarks(spec));
    }
    folly::addBenchmark(__FILE__, "-", []() -> unsigned { return 0; });
  }
  folly::runBenchmarks();
  return 0;
}
