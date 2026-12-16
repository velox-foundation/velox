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

#include <array>
#include <random>
#include <tuple>

#include <folly/Random.h>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include "velox/exec/prefixsort/PrefixSortAlgorithm.h"
#include "velox/exec/prefixsort/PrefixSortEncoder.h"
#include "velox/exec/prefixsort/tests/utils/EncoderTestUtils.h"
#include "velox/vector/tests/VectorTestUtils.h"

namespace facebook::velox::exec::prefixsort::test {

class PrefixSortAlgorithmTest : public testing::Test,
                                public velox::test::VectorTestBase {
 public:
  void testQuickSort(size_t size) {
    // Data1 will be sorted by quickSort.
    std::vector<int64_t> data1(size);
    std::generate(
        data1.begin(), data1.end(), [&]() { return folly::Random::rand64(); });

    // Data2 will be sorted by std::sort.
    std::vector<int64_t> data2 = data1;

    // Sort data1 with quick-sort.
    {
      char* start = (char*)data1.data();
      char* end = start + sizeof(int64_t) * data1.size();
      uint32_t entrySize = sizeof(int64_t);
      auto swapBuffer = AlignedBuffer::allocate<char>(entrySize, pool());
      PrefixSortRunner sortRunner(entrySize, swapBuffer->asMutable<char>());
      encodeInPlace(data1);
      sortRunner.quickSort(
          start, end, [&](char* a, char* b) { return memcmp(a, b, 8); });
    }

    // Sort data2 with std::sort.
    std::sort(data2.begin(), data2.end());
    decodeInPlace(data1);
    ASSERT_EQ(data1, data2);
  }

 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
};

TEST_F(PrefixSortAlgorithmTest, quickSort) {
  testQuickSort(PrefixSortRunner::kSmallSort - 1);
  testQuickSort(PrefixSortRunner::kSmallSort);
  testQuickSort(PrefixSortRunner::kSmallSort + 1);
  testQuickSort(PrefixSortRunner::kMediumSort);
  // Any number bigger than kMediumSort is sufficient for testing.
  testQuickSort(PrefixSortRunner::kMediumSort + 1000);
}

TEST_F(PrefixSortAlgorithmTest, testingMedian3) {
  // Generate 3 elements randomly as input data.
  std::vector<int64_t> data1(3);
  std::generate(
      data1.begin(), data1.end(), [&]() { return folly::Random::rand64(); });
  std::vector<int64_t> data2(data1);
  encodeInPlace(data1);

  size_t entrySize = sizeof(int64_t);
  auto ptr1 = (char*)data1.data();
  auto ptr2 = ptr1 + entrySize;
  auto ptr3 = ptr2 + entrySize;
  auto medianPtr = PrefixSortRunner::testingMedian3(
      ptr1, ptr2, ptr3, entrySize, [&](char* a, char* b) {
        return memcmp(a, b, entrySize);
      });
  decodeInPlace(data1);
  auto median = *(reinterpret_cast<int64_t*>(medianPtr));
  // Sort the input vector data, the middle element must be equal to the
  // median we calculated.
  std::sort(data2.begin(), data2.end());
  ASSERT_EQ(median, data2[1]);
}

namespace {
using RadixRecord = std::array<uint64_t, 3>;

int compareRadixRecords(char* left, char* right) {
  const auto& a = *reinterpret_cast<const RadixRecord*>(left);
  const auto& b = *reinterpret_cast<const RadixRecord*>(right);
  const auto keysA = std::tie(a[0], a[1]);
  const auto keysB = std::tie(b[0], b[1]);
  return (keysA > keysB) - (keysA < keysB);
}
} // namespace

TEST_F(PrefixSortAlgorithmTest, radixSortRejectsInvalidRanges) {
  std::array<RadixRecord, 2> rows{};
  RadixRecord scratch;
  auto* buffer = reinterpret_cast<char*>(&scratch);
  auto* start = reinterpret_cast<char*>(rows.data());
  auto* end = start + sizeof(rows);
  EXPECT_THROW(
      PrefixSortRunner(0, buffer).radixSort(
          start, start, 8, compareRadixRecords),
      VeloxException);
  EXPECT_THROW(
      PrefixSortRunner(12, buffer)
          .radixSort(start, start + 12, 8, compareRadixRecords),
      VeloxException);
  PrefixSortRunner runner(sizeof(RadixRecord), buffer);
  EXPECT_THROW(
      runner.radixSort(end, start, 8, compareRadixRecords), VeloxException);
  EXPECT_THROW(
      runner.radixSort(start, end - 8, 8, compareRadixRecords), VeloxException);
  EXPECT_THROW(
      runner.radixSort(start, end, 0, compareRadixRecords), VeloxException);
  EXPECT_THROW(
      runner.radixSort(start, end, 17, compareRadixRecords), VeloxException);
  EXPECT_THROW(
      PrefixSortRunner(8, buffer).radixSort(start, end, 9, compareRadixRecords),
      VeloxException);
}

TEST_F(PrefixSortAlgorithmTest, radixSortMatchesWordOrderAndPreservesRows) {
  std::mt19937_64 rng(42);
  for (const auto size : {0, 1, 63, 64, 65, 255, 256, 257, 4096}) {
    for (uint32_t width = 1; width <= 16; ++width) {
      SCOPED_TRACE(
          ::testing::Message() << "width=" << width << " size=" << size);
      // Guard records also check that sorting a subrange leaves its neighbors
      // intact.
      std::vector<RadixRecord> rows(size + 2);
      for (size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows[i];
        for (uint32_t byte = 0; byte < width; ++byte) {
          // Long common prefixes force radix into the second word.
          if (byte == width - 1 || (width % 2 == 0 && byte == 0)) {
            row[byte / 8] |= (rng() & 0xff) << (56 - 8 * (byte % 8));
          }
        }
        row[2] = i;
      }
      const auto original = rows;
      RadixRecord scratch;
      PrefixSortRunner runner(
          sizeof(RadixRecord), reinterpret_cast<char*>(&scratch));
      auto* start = reinterpret_cast<char*>(rows.data() + 1);
      runner.radixSort(
          start,
          start + size * sizeof(RadixRecord),
          width,
          compareRadixRecords);
      EXPECT_EQ(rows.front(), original.front());
      EXPECT_EQ(rows.back(), original.back());
      EXPECT_TRUE(
          std::is_sorted(
              rows.begin() + 1,
              rows.end() - 1,
              [](const auto& a, const auto& b) {
                return std::tie(a[0], a[1]) < std::tie(b[0], b[1]);
              }));
      std::sort(
          rows.begin() + 1, rows.end() - 1, [](const auto& a, const auto& b) {
            return a[2] < b[2];
          });
      ASSERT_EQ(rows, original);
    }
  }
}

TEST_F(PrefixSortAlgorithmTest, radixSortFindsOneDifferingByteInCommonWord) {
  for (uint32_t digit = 1; digit < 16; ++digit) {
    SCOPED_TRACE(digit);
    std::array<RadixRecord, 256> rows{};
    for (auto& row : rows) {
      row[digit / 8] = uint64_t{1} << (56 - 8 * (digit % 8));
    }
    rows.back() = {};
    auto expected = rows;
    std::sort(expected.begin(), expected.end());
    RadixRecord scratch;
    PrefixSortRunner runner(
        sizeof(RadixRecord), reinterpret_cast<char*>(&scratch));
    auto* start = reinterpret_cast<char*>(rows.data());
    runner.radixSort(
        start, start + sizeof(rows), digit + 1, compareRadixRecords);
    EXPECT_EQ(rows, expected);
  }
}

TEST_F(PrefixSortAlgorithmTest, radixSortMovesDifferentEntrySizes) {
  const auto check = []<size_t words>(size_t size) {
    using Record = std::array<uint64_t, words>;
    std::mt19937_64 rng(71);
    std::vector<Record> rows(size);
    for (auto& row : rows) {
      std::generate(row.begin(), row.end(), [&]() { return rng(); });
    }
    auto sorted = rows;
    std::sort(sorted.begin(), sorted.end());
    Record scratch;
    PrefixSortRunner runner(sizeof(Record), reinterpret_cast<char*>(&scratch));
    auto* start = reinterpret_cast<char*>(rows.data());
    runner.radixSort(
        start, start + rows.size() * sizeof(Record), 8, [](char* a, char* b) {
          const auto x = *reinterpret_cast<const uint64_t*>(a);
          const auto y = *reinterpret_cast<const uint64_t*>(b);
          return (x > y) - (x < y);
        });
    EXPECT_EQ(rows, sorted);
  };
  for (auto size : {63, 64, 65, 127, 128, 129, 2048}) {
    check.template operator()<2>(size);
  }
  check.template operator()<4>(2048);
}

TEST_F(PrefixSortAlgorithmTest, radixSortFinishesPartialKeysWithComparator) {
  std::vector<RadixRecord> rows;
  std::mt19937_64 rng(115);
  for (uint64_t i = 0; i < 4096; ++i) {
    rows.push_back({(i % 3) << 56, rng(), i});
  }
  auto expected = rows;
  std::sort(expected.begin(), expected.end());
  RadixRecord scratch;
  PrefixSortRunner runner(
      sizeof(RadixRecord), reinterpret_cast<char*>(&scratch));
  auto* start = reinterpret_cast<char*>(rows.data());
  runner.radixSort(
      start,
      start + rows.size() * sizeof(RadixRecord),
      8,
      compareRadixRecords,
      false);
  EXPECT_EQ(rows, expected);
}

TEST_F(PrefixSortAlgorithmTest, radixSortSkipsConstantDigitsOfCompleteKey) {
  std::array<RadixRecord, 2048> rows{};
  RadixRecord scratch;
  PrefixSortRunner runner(
      sizeof(RadixRecord), reinterpret_cast<char*>(&scratch));
  auto* start = reinterpret_cast<char*>(rows.data());
  size_t comparisons = 0;
  size_t ticks = 0;
  runner.radixSort(
      start,
      start + sizeof(rows),
      16,
      [&](char*, char*) {
        ++comparisons;
        return 0;
      },
      /*completeKey=*/true,
      [&] { ++ticks; });
  EXPECT_EQ(comparisons, 0);
  // Each word needs a histogram and a scan against the first record.
  EXPECT_EQ(ticks, 2 * (rows.size() + rows.size() - 1));
}

} // namespace facebook::velox::exec::prefixsort::test
