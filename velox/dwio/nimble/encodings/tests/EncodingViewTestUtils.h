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
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "fmt/core.h"
#include "velox/common/memory/Memory.h"
#include "velox/dwio/nimble/common/Buffer.h"
#include "velox/dwio/nimble/common/Vector.h"
#include "velox/dwio/nimble/encodings/common/Encoding.h"
#include "velox/dwio/nimble/encodings/common/EncodingPrefix.h"
#include "velox/dwio/nimble/encodings/tests/TestUtils.h"
#include "velox/dwio/nimble/encodings/views/EncodingViewFactory.h"

namespace facebook::nimble::test {

// Names the two instantiations of a view test suite after their cache setting.
inline std::string cacheEncodingViewParamName(
    const ::testing::TestParamInfo<bool>& info) {
  return info.param ? "Cached" : "Uncached";
}

// Runs every test of 'suite' with the structures of a cached view and without
// them.
#define INSTANTIATE_ENCODING_VIEW_TEST_SUITE(suite) \
  INSTANTIATE_TEST_SUITE_P(                         \
      CacheEncodingView,                            \
      suite,                                        \
      ::testing::Bool(),                            \
      facebook::nimble::test::cacheEncodingViewParamName)

// The parameter of a view test is whether the view caches its lookup
// structures, as Encoding::Options::cacheEncodingView does.
class EncodingViewTest : public ::testing::TestWithParam<bool> {
 protected:
  static constexpr uint32_t kConcurrentRows = 1024;

  // Returns whether this run of the test caches the lookup structures.
  bool cacheEncodingView() const {
    return GetParam();
  }

  void SetUp() override {
    pool_ = facebook::velox::memory::deprecatedAddDefaultLeafMemoryPool();
    buffer_ = std::make_unique<nimble::Buffer>(*pool_);
  }

  template <typename T>
  nimble::Vector<T> makeVector(std::initializer_list<T> values) {
    nimble::Vector<T> out{pool_.get()};
    out.insert(out.end(), values.begin(), values.end());
    return out;
  }

  template <typename Encoding>
  void expectReads(
      const nimble::Vector<typename Encoding::cppDataType>& values,
      const std::vector<uint32_t>& positions,
      nimble::Encoding::Options baseOptions = {},
      nimble::CompressionType compressionType =
          nimble::CompressionType::Uncompressed) {
    for (const auto useVarint : {false, true}) {
      SCOPED_TRACE(fmt::format("useVarint={}", useVarint));
      auto options = baseOptions;
      options.useVarintRowCount = useVarint;
      options.cacheEncodingView = cacheEncodingView();
      const auto serialized = nimble::test::Encoder<Encoding>::encode(
          *buffer_, values, compressionType, options);
      expectEncodedReads(serialized, values, positions, options);
    }
  }

  // Checks every read of a view over 'encoded', which holds 'values' encoded
  // with 'options': each row at 'positions', ranges at both ends, and
  // 'positions' as indexed and as selected rows.
  template <typename T>
  void expectEncodedReads(
      std::string_view encoded,
      const nimble::Vector<T>& values,
      const std::vector<uint32_t>& positions,
      const nimble::Encoding::Options& options) {
    auto view = nimble::createEncodingView(encoded, pool_.get(), options);
    ASSERT_NE(view, nullptr);
    expectViewReads(*view, values, positions);
  }

  // A range of rows [begin, end) of a lowerBound() test.
  struct LowerBoundRange {
    uint32_t begin;
    uint32_t end;

    std::string debugString() const {
      return fmt::format("begin {}, end {}", begin, end);
    }
  };

  // Encodes 'values' as Encoding with 'baseOptions', with and without varint
  // row counts, and checks lowerBound() of a view over it on each of 'ranges'
  // with expectViewLowerBounds(). Checks the values in reverse too, whose
  // ranges descend, unless 'ascendingOnly'.
  template <typename Encoding>
  void expectLowerBounds(
      const nimble::Vector<typename Encoding::cppDataType>& values,
      const std::vector<LowerBoundRange>& ranges,
      const nimble::Encoding::Options& baseOptions = {},
      bool ascendingOnly = false) {
    using T = typename Encoding::cppDataType;
    expectOrderedLowerBounds<Encoding>(
        values, ranges, /*descending=*/false, baseOptions);
    if (ascendingOnly) {
      return;
    }
    nimble::Vector<T> reversedValues{pool_.get()};
    reversedValues.reserve(values.size());
    for (auto row = values.size(); row-- > 0;) {
      reversedValues.push_back(values[row]);
    }
    const auto rowCount = static_cast<uint32_t>(values.size());
    std::vector<LowerBoundRange> reversedRanges;
    reversedRanges.reserve(ranges.size());
    for (const auto& range : ranges) {
      reversedRanges.push_back({rowCount - range.end, rowCount - range.begin});
    }
    expectOrderedLowerBounds<Encoding>(
        reversedValues, reversedRanges, /*descending=*/true, baseOptions);
  }

  // Does expectLowerBounds() for ranges that ascend, or that descend when
  // 'descending'.
  template <typename Encoding>
  void expectOrderedLowerBounds(
      const nimble::Vector<typename Encoding::cppDataType>& values,
      const std::vector<LowerBoundRange>& ranges,
      bool descending,
      const nimble::Encoding::Options& baseOptions) {
    for (const auto useVarint : {false, true}) {
      SCOPED_TRACE(
          fmt::format("useVarint={}, descending={}", useVarint, descending));
      auto options = baseOptions;
      options.useVarintRowCount = useVarint;
      options.cacheEncodingView = cacheEncodingView();
      const auto encoded = nimble::test::Encoder<Encoding>::encode(
          *buffer_, values, nimble::CompressionType::Uncompressed, options);
      ASSERT_EQ(
          nimble::EncodingPrefix::encodingType(encoded),
          nimble::test::Encoder<Encoding>::encodingType());
      auto view = nimble::createEncodingView(encoded, pool_.get(), options);
      ASSERT_NE(view, nullptr);
      expectViewLowerBounds(
          dynamic_cast<
              const nimble::TypedEncodingView<typename Encoding::cppDataType>&>(
              *view),
          values,
          ranges,
          descending);
    }
  }

  // Returns the values to search 'range' of 'values' for: each value of the
  // range, the values next to it, and the smallest and the largest value of an
  // integer type. The strings next to a string are the string followed by a
  // zero byte and the string without its last byte.
  template <typename T>
  static auto lowerBoundProbes(
      const nimble::Vector<T>& values,
      const LowerBoundRange& range) {
    if constexpr (std::is_same_v<T, std::string_view>) {
      std::vector<std::string> probes{"", "\xff\xff"};
      for (auto row = range.begin; row < range.end; ++row) {
        const std::string value{values[row]};
        probes.push_back(value);
        probes.push_back(value + '\0');
        if (!value.empty()) {
          probes.push_back(value.substr(0, value.size() - 1));
        }
      }
      return probes;
    } else {
      static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
      std::vector<T> probes{
          std::numeric_limits<T>::min(), std::numeric_limits<T>::max()};
      for (auto row = range.begin; row < range.end; ++row) {
        const auto value = values[row];
        probes.push_back(value);
        if (value > std::numeric_limits<T>::min()) {
          probes.push_back(static_cast<T>(value - 1));
        }
        if (value < std::numeric_limits<T>::max()) {
          probes.push_back(static_cast<T>(value + 1));
        }
      }
      return probes;
    }
  }

  // Checks lowerBound() of 'view', which holds 'values', on each of 'ranges',
  // whose values must be non-decreasing, or non-increasing when 'descending',
  // against std::lower_bound() over 'values' for each of lowerBoundProbes().
  // Checks an empty range at each end of the view too.
  template <typename T>
  void expectViewLowerBounds(
      const nimble::TypedEncodingView<T>& view,
      const nimble::Vector<T>& values,
      const std::vector<LowerBoundRange>& ranges,
      bool descending) {
    const auto rowCount = static_cast<uint32_t>(values.size());
    for (const auto row : {0u, rowCount}) {
      T found{};
      EXPECT_EQ(view.lowerBound(row, row, T{}, descending, found), row);
    }
    const auto before = [&](const T& left, const T& right) {
      return descending ? right < left : left < right;
    };
    for (const auto& range : ranges) {
      SCOPED_TRACE(range.debugString());
      ASSERT_LE(range.begin, range.end);
      ASSERT_LE(range.end, rowCount);
      ASSERT_TRUE(
          std::is_sorted(
              values.begin() + range.begin,
              values.begin() + range.end,
              before));
      for (const auto& probe : lowerBoundProbes(values, range)) {
        SCOPED_TRACE(fmt::format("probe {}", probe));
        const T value{probe};
        const auto expected = static_cast<uint32_t>(
            std::lower_bound(
                values.begin() + range.begin,
                values.begin() + range.end,
                value,
                before) -
            values.begin());
        T found{};
        const auto row =
            view.lowerBound(range.begin, range.end, value, descending, found);
        ASSERT_EQ(row, expected);
        if (row < range.end) {
          ASSERT_EQ(found, values[row]);
        }
      }
    }
  }

  // Returns 'numRuns' runs of non-decreasing values from 'minValue' up to
  // 'maxValue', each of 1 to 'maxRunRows' rows, as the values of a trie level
  // ascend within the children of each parent value only, and appends the
  // range of each run to 'ranges'.
  template <typename T>
  nimble::Vector<T> sortedRuns(
      uint32_t seed,
      uint32_t numRuns,
      uint32_t maxRunRows,
      T minValue,
      T maxValue,
      std::vector<LowerBoundRange>& ranges) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> runRows{1, maxRunRows};
    // uniform_int_distribution takes no 8-bit types.
    using WideType = std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>;
    std::uniform_int_distribution<WideType> value{minValue, maxValue};
    nimble::Vector<T> values{pool_.get()};
    for (uint32_t run = 0; run < numRuns; ++run) {
      const auto begin = static_cast<uint32_t>(values.size());
      const auto numRows = runRows(rng);
      for (uint32_t row = 0; row < numRows; ++row) {
        values.push_back(static_cast<T>(value(rng)));
      }
      std::sort(values.begin() + begin, values.end());
      ranges.push_back({begin, static_cast<uint32_t>(values.size())});
    }
    return values;
  }

  // Appends every non-empty subrange of each of the first 'numRanges' of
  // 'ranges', the one-row ranges included.
  static void addSubRanges(
      size_t numRanges,
      std::vector<LowerBoundRange>& ranges) {
    const auto parents = std::vector<LowerBoundRange>(
        ranges.begin(),
        ranges.begin() +
            static_cast<std::ptrdiff_t>(std::min(numRanges, ranges.size())));
    for (const auto& parent : parents) {
      for (auto begin = parent.begin; begin < parent.end; ++begin) {
        for (auto end = begin + 1; end <= parent.end; ++end) {
          ranges.push_back({begin, end});
        }
      }
    }
  }

  // Checks every read of 'view', which holds 'values': each row at
  // 'positions', ranges at both ends, and 'positions' as indexed and as
  // selected rows.
  template <typename T>
  void expectViewReads(
      const nimble::EncodingView& view,
      const nimble::Vector<T>& values,
      const std::vector<uint32_t>& positions) {
    for (const auto position : positions) {
      SCOPED_TRACE(fmt::format("position={}", position));
      T value;
      view.readAt(position, &value);
      EXPECT_EQ(value, values[position]);
    }
    const auto rowCount = static_cast<uint32_t>(values.size());
    expectRangeRead(view, values, /*offset=*/0, /*length=*/0);
    expectRangeRead(view, values, rowCount, /*length=*/0);
    expectRangeRead(
        view, values, /*offset=*/0, std::min<uint32_t>(rowCount, 3));
    if (rowCount > 0) {
      const auto tailLength = std::min<uint32_t>(rowCount, 3);
      expectRangeRead(view, values, rowCount - tailLength, tailLength);
    }
    expectIndexedRead(view, values, {});
    expectIndexedRead(view, values, positions);
    expectSelectedRead(view, values, {});
    expectSelectedRead(view, values, positions);
  }

  // Encodes each of 'valueSets' as Encoding with 'compressionType', with and
  // without varint row counts, and checks with expectEncodedRebinds() that one
  // view rebinds to each in turn.
  template <typename Encoding>
  void expectRebinds(
      const std::vector<nimble::Vector<typename Encoding::cppDataType>>&
          valueSets,
      nimble::CompressionType compressionType =
          nimble::CompressionType::Uncompressed) {
    for (const auto useVarint : {false, true}) {
      SCOPED_TRACE(fmt::format("useVarint={}", useVarint));
      const nimble::Encoding::Options options{
          .useVarintRowCount = useVarint,
          .cacheEncodingView = cacheEncodingView(),
      };
      std::vector<std::string_view> encodings;
      encodings.reserve(valueSets.size());
      for (const auto& values : valueSets) {
        encodings.push_back(
            nimble::test::Encoder<Encoding>::encode(
                *buffer_, values, compressionType, options));
        ASSERT_EQ(
            nimble::EncodingPrefix::encodingType(encodings.back()),
            nimble::test::Encoder<Encoding>::encodingType());
      }
      expectEncodedRebinds(encodings, valueSets, options);
    }
  }

  // Creates a view over the first of 'encodings' and rebinds it with 'options'
  // to each of the others in turn. Checks that each rebind succeeds, and that
  // the view then reads at every row the values of its encoding, which are at
  // the same position in 'valueSets'.
  template <typename T>
  void expectEncodedRebinds(
      const std::vector<std::string_view>& encodings,
      const std::vector<nimble::Vector<T>>& valueSets,
      const nimble::Encoding::Options& options) {
    ASSERT_EQ(encodings.size(), valueSets.size());
    auto view = nimble::createEncodingView(encodings[0], pool_.get(), options);
    ASSERT_NE(view, nullptr);
    for (size_t i = 0; i < encodings.size(); ++i) {
      SCOPED_TRACE(fmt::format("encodingIndex={}", i));
      if (i > 0) {
        ASSERT_TRUE(view->rebind(encodings[i], options));
      }
      const auto& values = valueSets[i];
      ASSERT_EQ(view->rowCount(), values.size());
      std::vector<uint32_t> rows(values.size());
      std::iota(rows.begin(), rows.end(), 0);
      expectViewReads(*view, values, rows);
    }
  }

  // Runs 'body' on several threads at once, and expects every run to return
  // true. 'body' takes the index of its thread.
  template <typename Body>
  void expectConcurrent(Body body) {
    constexpr auto kThreadCount = 8;
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    for (auto threadIndex = 0; threadIndex < kThreadCount; ++threadIndex) {
      threads.emplace_back([&, threadIndex] {
        if (!body(threadIndex)) {
          failed.store(true, std::memory_order_relaxed);
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    EXPECT_FALSE(failed.load(std::memory_order_relaxed));
  }

  // Reads one view from several threads at once, through every read API that a
  // view has for streams without nulls: one row, a range, and selected rows.
  template <typename Encoding>
  void expectConcurrentReads(
      const nimble::Vector<typename Encoding::cppDataType>& values,
      const std::vector<uint32_t>& positions,
      nimble::Encoding::Options baseOptions = {}) {
    using T = typename Encoding::cppDataType;
    using PhysicalType = typename nimble::TypeTraits<T>::physicalType;
    for (const auto useVarint : {false, true}) {
      {
        SCOPED_TRACE(fmt::format("useVarint={}", useVarint));
        auto options = baseOptions;
        options.useVarintRowCount = useVarint;
        options.cacheEncodingView = cacheEncodingView();
        auto serialized = nimble::test::Encoder<Encoding>::encode(
            *buffer_, values, nimble::CompressionType::Uncompressed, options);
        auto view =
            nimble::createEncodingView(serialized, pool_.get(), options);
        ASSERT_NE(view, nullptr);

        constexpr auto kIterationCount = 64;
        constexpr uint32_t kMaxRangeLength = 64;
        constexpr size_t kNumSelected = 16;
        const auto rowCount = static_cast<uint32_t>(values.size());
        const auto* expected =
            reinterpret_cast<const PhysicalType*>(values.data());
        expectConcurrent([&](int threadIndex) {
          std::mt19937 rng{
              positions[threadIndex % positions.size()] + threadIndex};
          std::uniform_int_distribution<size_t> positionIndex{
              0, positions.size() - 1};
          std::array<PhysicalType, kMaxRangeLength> range{};
          std::array<uint32_t, kNumSelected> selected{};
          std::array<PhysicalType, kNumSelected> selectedValues{};
          for (auto iteration = 0; iteration < kIterationCount; ++iteration) {
            for (size_t read = 0; read < positions.size() / 8; ++read) {
              const auto position = positions[positionIndex(rng)];
              T value;
              view->readAt(position, &value);
              if (value != values[position]) {
                return false;
              }
            }

            const auto length =
                1 +
                static_cast<uint32_t>(
                    rng() % std::min(kMaxRangeLength, rowCount));
            const auto offset =
                static_cast<uint32_t>(rng() % (rowCount - length + 1));
            view->read(offset, length, range.data());
            if (!std::equal(
                    range.begin(), range.begin() + length, expected + offset)) {
              return false;
            }

            for (auto& index : selected) {
              index = positions[positionIndex(rng)];
            }
            view->readAt(
                std::span<const uint32_t>{selected}, selectedValues.data());
            for (size_t i = 0; i < kNumSelected; ++i) {
              if (selectedValues[i] != expected[selected[i]]) {
                return false;
              }
            }
          }
          return true;
        });
      }
    }
  }

  std::vector<uint32_t> randomizedPositions(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> position{0, kConcurrentRows - 1};
    std::vector<uint32_t> positions;
    positions.reserve(4096);
    for (uint32_t i = 0; i < 4096; ++i) {
      positions.push_back(position(rng));
    }
    return positions;
  }

  nimble::Vector<int32_t> constantInt32(int32_t value) {
    nimble::Vector<int32_t> values{pool_.get()};
    values.resize(kConcurrentRows, value);
    return values;
  }

  template <typename T>
  void expectRangeRead(
      const nimble::EncodingView& view,
      const nimble::Vector<T>& values,
      uint32_t offset,
      uint32_t length) {
    SCOPED_TRACE(fmt::format("offset={}, length={}", offset, length));
    using PhysicalType = typename nimble::TypeTraits<T>::physicalType;
    nimble::Vector<PhysicalType> actual{pool_.get(), length};
    view.read(offset, length, actual.data());
    const auto* expected =
        reinterpret_cast<const PhysicalType*>(values.data()) + offset;
    EXPECT_EQ(
        std::vector<PhysicalType>(actual.begin(), actual.end()),
        std::vector<PhysicalType>(expected, expected + length));
  }

  template <typename T>
  void expectIndexedRead(
      const nimble::EncodingView& view,
      const nimble::Vector<T>& values,
      const std::vector<uint32_t>& positions) {
    SCOPED_TRACE(fmt::format("numPositions={}", positions.size()));
    using PhysicalType = typename nimble::TypeTraits<T>::physicalType;
    nimble::Vector<PhysicalType> actual{pool_.get(), positions.size()};
    view.readAt(
        std::span<const uint32_t>{positions.data(), positions.size()},
        actual.data());
    const auto* expected = reinterpret_cast<const PhysicalType*>(values.data());
    for (size_t i = 0; i < positions.size(); ++i) {
      SCOPED_TRACE(
          fmt::format("positionIndex={}, position={}", i, positions[i]));
      EXPECT_EQ(actual[i], expected[positions[i]]);
    }
  }

  template <typename T>
  void expectSelectedRead(
      const nimble::EncodingView& view,
      const nimble::Vector<T>& values,
      const std::vector<uint32_t>& positions) {
    SCOPED_TRACE(fmt::format("numPositions={}", positions.size()));
    using PhysicalType = typename nimble::TypeTraits<T>::physicalType;
    nimble::Vector<PhysicalType> actual{pool_.get(), positions.size()};
    bool setNullCalled{false};
    const auto numNonNulls = view.read(
        std::span<const uint32_t>{positions.data(), positions.size()},
        [&](uint32_t) { setNullCalled = true; },
        /*addStringBuffer=*/nullptr,
        actual.data());
    EXPECT_EQ(numNonNulls, positions.size());
    EXPECT_FALSE(setNullCalled);

    const auto* expected = reinterpret_cast<const PhysicalType*>(values.data());
    std::vector<PhysicalType> expectedValues;
    expectedValues.reserve(positions.size());
    for (const auto position : positions) {
      expectedValues.push_back(expected[position]);
    }
    EXPECT_EQ(
        std::vector<PhysicalType>(actual.begin(), actual.end()),
        expectedValues);
  }

  nimble::Vector<int32_t> randomInt32(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<int32_t> value{-1024, 1024};
    nimble::Vector<int32_t> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back(value(rng));
    }
    return values;
  }

  template <typename T>
  nimble::Vector<T> randomNarrowUnsigned(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> value{0, 63};
    nimble::Vector<T> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back(static_cast<T>(value(rng)));
    }
    return values;
  }

  nimble::Vector<uint32_t> randomPforData(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> narrowValue{0, 31};
    std::uniform_int_distribution<uint32_t> exceptionValue{10000, 12000};
    nimble::Vector<uint32_t> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back(i % 23 == 0 ? exceptionValue(rng) : narrowValue(rng));
    }
    return values;
  }

  template <typename T>
  nimble::Vector<T> randomAlpData(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<int32_t> value{-400, 400};
    nimble::Vector<T> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back(static_cast<T>(value(rng)) / 4);
    }
    return values;
  }

  nimble::Vector<bool> randomBool(uint32_t seed) {
    std::mt19937 rng{seed};
    nimble::Vector<bool> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back((rng() % 5) == 0);
    }
    return values;
  }

  nimble::Vector<int32_t> randomRleInt32(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<int32_t> value{-32, 32};
    std::uniform_int_distribution<uint32_t> runLength{1, 9};
    nimble::Vector<int32_t> values{pool_.get()};
    values.reserve(kConcurrentRows);
    while (values.size() < kConcurrentRows) {
      const auto runValue = value(rng);
      const auto count = std::min<uint32_t>(
          runLength(rng),
          static_cast<uint32_t>(kConcurrentRows - values.size()));
      for (uint32_t i = 0; i < count; ++i) {
        values.push_back(runValue);
      }
    }
    return values;
  }

  nimble::Vector<bool> randomRleBool(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> runLength{1, 9};
    nimble::Vector<bool> values{pool_.get()};
    values.reserve(kConcurrentRows);
    bool value = (rng() % 2) == 0;
    while (values.size() < kConcurrentRows) {
      const auto count = std::min<uint32_t>(
          runLength(rng),
          static_cast<uint32_t>(kConcurrentRows - values.size()));
      for (uint32_t i = 0; i < count; ++i) {
        values.push_back(value);
      }
      value = !value;
    }
    return values;
  }

  nimble::Vector<uint32_t> randomDictionaryUint32(uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> index{0, 15};
    nimble::Vector<uint32_t> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      values.push_back(1000 + index(rng) * 17);
    }
    return values;
  }

  nimble::Vector<std::string_view> randomStringViews(
      std::vector<std::string>& backing,
      uint32_t seed) {
    std::mt19937 rng{seed};
    std::uniform_int_distribution<uint32_t> suffix{0, 31};
    backing.clear();
    backing.reserve(kConcurrentRows);
    nimble::Vector<std::string_view> values{pool_.get()};
    values.reserve(kConcurrentRows);
    for (uint32_t i = 0; i < kConcurrentRows; ++i) {
      backing.push_back(fmt::format("value-{}", suffix(rng)));
      values.push_back(backing.back());
    }
    return values;
  }

  std::shared_ptr<velox::memory::MemoryPool> pool_;
  std::unique_ptr<nimble::Buffer> buffer_;
};

} // namespace facebook::nimble::test
