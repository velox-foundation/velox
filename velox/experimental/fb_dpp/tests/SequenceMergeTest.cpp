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

#include "velox/experimental/fb_dpp/SequenceMerge.h"

#include <folly/Random.h>
#include <gtest/gtest.h>

#include <cuda_runtime_api.h>
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/dwio/nimble/encodings/selection/EncodingSelectionPolicy.h"
#include "velox/experimental/fb_dpp/tests/SequenceTestData.h"
#include "velox/experimental/wave/common/Cuda.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::fb_dpp {

using namespace facebook::velox::wave;
namespace {

using test::SequenceTestData;
using test::WindowTraits;

// The input of one sequence: the windows and logged arrays of each row, and
// what to merge.
struct SequenceCase {
  // Windows of each row, newest first.
  std::vector<std::vector<WindowTraits>> windows;
  // Logged values of each merged trait, by trait, for each row. The
  // timestamps are the values of 'timestamp'.
  std::map<std::string, std::vector<std::vector<int64_t>>> logged;
  std::string timestamp;
  int32_t cap{0};
  // Cuts the storage events to the query time of each row.
  std::optional<SequenceMergeConfig::HistoryWindow> window;
};

class SequenceMergeTest : public testing::Test,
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

  // Merges all traits of all 'sequences' in one call on the device and
  // compares each result with SequenceTestData::expectedRow(). The logged
  // arrays are BIGINT, so INTEGER traits are widened. 'queryTimes' has the
  // query time of each row, std::nullopt for null, if a sequence has a
  // window.
  void testMerge(
      const std::vector<SequenceCase>& sequences,
      const std::vector<std::optional<int64_t>>& queryTimes,
      const nimble::EncodingSelectionPolicyCreator& policyCreator =
          nimble::defaultEncodingSelectionPolicyCreator()) {
    const auto numRows = static_cast<int32_t>(sequences.front().windows.size());
    SequenceMergeConfig config{.valueType = valueType_};
    std::vector<std::string> loggedNames;
    std::vector<std::vector<std::vector<int64_t>>> loggedValues;
    for (auto i = 0; i < sequences.size(); ++i) {
      const auto& sequence = sequences[i];
      SequenceMergeConfig::Sequence merge{
          .windowsField = i,
          .projected = projected_,
          .timestamp = sequence.timestamp,
          .cap = sequence.cap,
          .window = sequence.window};
      for (const auto& [trait, values] : sequence.logged) {
        const auto field = static_cast<int32_t>(loggedNames.size());
        loggedNames.push_back(fmt::format("s{}_{}", i, field));
        loggedValues.push_back(values);
        merge.traits.emplace_back(field, trait);
        if (trait == sequence.timestamp) {
          merge.loggedTimestamp = field;
        }
      }
      config.sequences.push_back(std::move(merge));
    }
    const auto loggedType =
        ROW(std::vector<std::string>(loggedNames),
            std::vector<TypePtr>(loggedNames.size(), ARRAY(BIGINT())));
    SequenceMerger merger(config, loggedType);

    SequenceMerger::Input input{.numRows = numRows};
    std::vector<std::vector<std::vector<std::string>>> values(sequences.size());
    for (auto i = 0; i < sequences.size(); ++i) {
      auto& rows = input.windows.emplace_back();
      values[i].resize(numRows);
      for (auto row = 0; row < numRows; ++row) {
        for (const auto& window : sequences[i].windows[row]) {
          values[i][row].push_back(
              data_.makeWindow(window, projected_, policyCreator));
        }
        rows.emplace_back(values[i][row].begin(), values[i][row].end());
      }
    }
    std::vector<std::unique_ptr<WaveVector>> logged;
    for (const auto& field : loggedValues) {
      logged.push_back(
          WaveVector::fromVelox(
              *makeArrayVector<int64_t>(field), *arena_, *stream_));
      input.logged.push_back(deviceArray(*logged.back()));
    }
    std::unique_ptr<WaveVector> queryTimeVector;
    if (!queryTimes.empty()) {
      VELOX_CHECK_EQ(queryTimes.size(), numRows);
      queryTimeVector = WaveVector::fromVelox(
          *makeNullableFlatVector<int64_t>(queryTimes), *arena_, *stream_);
      input.queryTimes = DeviceColumn{
          .values = queryTimeVector->values<int64_t>(),
          .nulls = queryTimeVector->nulls()};
    }

    auto results = merger.merge(input, *arena_, *arena_, *stream_, *pool());
    ASSERT_EQ(results.size(), loggedNames.size());
    int32_t field = 0;
    for (const auto& sequence : sequences) {
      const auto& timestamps = sequence.logged.at(sequence.timestamp);
      for (const auto& [trait, traitValues] : sequence.logged) {
        SCOPED_TRACE(trait);
        std::vector<std::vector<int64_t>> expected;
        for (auto row = 0; row < numRows; ++row) {
          std::optional<std::pair<int64_t, int64_t>> window;
          if (sequence.window.has_value()) {
            // A null query time keeps no storage events.
            window = queryTimes[row].has_value()
                ? SequenceTestData::historyWindow(
                      *queryTimes[row], *sequence.window)
                : std::pair<int64_t, int64_t>{0, 0};
          }
          expected.push_back(
              SequenceTestData::expectedRow(
                  sequence.windows[row],
                  timestamps[row],
                  traitValues[row],
                  sequence.timestamp,
                  trait,
                  sequence.cap,
                  window));
        }
        ASSERT_NE(results[field], nullptr);
        velox::test::assertEqualVectors(
            makeArrayVector<int64_t>(expected),
            results[field]->toVelox(pool()));
        ++field;
      }
    }
  }

  // Returns a policy that prefers the bit packing encodings and Varint, as the
  // encoding tables of some Sequence Storage use cases do, with no
  // compression.
  static nimble::EncodingSelectionPolicyCreator bitPackingPolicy() {
    const std::set<nimble::EncodingType> preferred = {
        nimble::EncodingType::SimdForBitpack,
        nimble::EncodingType::BlockBitPacking,
        nimble::EncodingType::Varint,
    };
    std::vector<std::pair<nimble::EncodingType, float>> readFactors;
    for (const auto& [encoding, factor] :
         nimble::ManualEncodingSelectionPolicyFactory::
             defaultEncodingReadFactors()) {
      if (!preferred.contains(encoding)) {
        readFactors.emplace_back(encoding, factor);
      }
    }
    for (auto encoding : preferred) {
      readFactors.emplace_back(encoding, 0.3);
    }
    nimble::ManualEncodingSelectionPolicyFactory factory(
        std::move(readFactors), std::nullopt);
    return [factory](nimble::DataType dataType) {
      return factory.createPolicy(dataType);
    };
  }

  static DeviceArray deviceArray(WaveVector& array) {
    auto& elements = array.childAt(0);
    return DeviceArray{
        .offsets = array.offsets(),
        .sizes = array.sizes(),
        .elements = elements.values<char>(),
        .rows = nullptr,
        .elementBytes = elements.type()->kind() == TypeKind::INTEGER ? 4 : 8,
        .nulls = array.nulls()};
  }

  // Returns 'numEvents' ascending timestamps ending at or before 'end', at
  // most 'maxStep' - 1 apart.
  std::vector<int64_t> times(int64_t end, int32_t numEvents, int32_t maxStep) {
    std::vector<int64_t> result(numEvents);
    int64_t time = end;
    for (auto i = numEvents - 1; i >= 0; --i) {
      time -= folly::Random::rand32(maxStep, rng_);
      result[i] = time;
    }
    return result;
  }

  std::vector<int64_t> randomValues(int32_t size, int64_t range) {
    std::vector<int64_t> result(size);
    for (auto& value : result) {
      value = static_cast<int64_t>(folly::Random::rand64(range, rng_));
    }
    return result;
  }

  // Returns values below 'range' in one of several patterns, so that the
  // writer picks different encodings: random, runs, mostly one value, or few
  // distinct values.
  std::vector<int64_t> patternValues(int32_t size, int64_t range) {
    auto result = randomValues(size, range);
    switch (folly::Random::rand32(4, rng_)) {
      case 0:
        break;
      case 1:
        for (int32_t i = 1; i < size; ++i) {
          if (folly::Random::rand32(20, rng_) != 0) {
            result[i] = result[i - 1];
          }
        }
        break;
      case 2:
        for (int32_t i = 0; i < size; ++i) {
          if (folly::Random::rand32(30, rng_) != 0) {
            result[i] = result[0];
          }
        }
        break;
      default: {
        const auto distinct = randomValues(8, range);
        for (auto& value : result) {
          value = distinct[folly::Random::rand32(distinct.size(), rng_)];
        }
      }
    }
    return result;
  }

  // Returns a sequence of 'numRows' random rows with the traits of
  // 'projected_'. The storage events end at 'end' and the logged events
  // reach past it. Timestamps are at most 'maxStep' - 1 apart.
  SequenceCase randomSequence(
      int32_t numRows,
      int32_t cap,
      int64_t end = 1'000'000,
      int32_t maxStep = 3) {
    SequenceCase sequence{.timestamp = kTime, .cap = cap};
    const auto rowEnd = end;
    for (auto row = 0; row < numRows; ++row) {
      end = rowEnd;
      const auto numLogged = folly::Random::rand32(300, rng_);
      sequence.logged[kTime].push_back(
          times(end + 700 * maxStep, numLogged, maxStep));
      sequence.logged[kIds].push_back(randomValues(numLogged, 1L << 40));
      sequence.logged[kSmall].push_back(randomValues(numLogged, 3));
      sequence.logged[kMedium].push_back(randomValues(numLogged, 1'000));
      auto& windows = sequence.windows.emplace_back();
      const auto numWindows = folly::Random::rand32(8, rng_);
      for (auto i = 0; i < numWindows; ++i) {
        const auto numEvents = 1 + folly::Random::rand32(1'000, rng_);
        auto windowTimes = times(end, numEvents, maxStep);
        end = windowTimes.front();
        windows.push_back(
            {{kTime, windowTimes},
             {kIds, patternValues(numEvents, 1L << 50)},
             {kSmall, patternValues(numEvents, 3)},
             {kMedium, patternValues(numEvents, 1'000)}});
      }
    }
    return sequence;
  }

  static constexpr const char* kTime = "long_traits[\"7\"]";
  static constexpr const char* kIds = "long_traits[\"218\"]";
  static constexpr const char* kSmall = "int_traits[\"149\"]";
  static constexpr const char* kMedium = "int_traits[\"93\"]";

  const RowTypePtr valueType_ =
      ROW({"int_traits", "long_traits"},
          {MAP(BIGINT(), ARRAY(INTEGER())), MAP(BIGINT(), ARRAY(BIGINT()))});
  const std::vector<std::string> projected_{kSmall, kTime, kIds, kMedium};
  const SequenceTestData data_{valueType_, pool()};
  folly::Random::DefaultGenerator rng_{1};
  std::unique_ptr<GpuArena> arena_;
  std::unique_ptr<Stream> stream_;
};

TEST_F(SequenceMergeTest, basic) {
  // Row 0: two windows, logged events overlapping the newest one. Row 1: no
  // history. Row 2: history and no logged events.
  SequenceCase sequence{
      .windows =
          {{{{kTime, {100, 101, 105}}, {kIds, {7, 8, 9}}, {kSmall, {1, 2, 3}}},
            {{kTime, {90, 95}}, {kIds, {5, 6}}, {kSmall, {4, 5}}}},
           {},
           {{{kTime, {10, 20}}, {kIds, {1, 2}}, {kSmall, {6, 7}}}}},
      .logged =
          {{kTime, {{104, 105, 106, 107}, {1, 2}, {}}},
           {kIds, {{40, 41, 42, 43}, {50, 51}, {}}},
           {kSmall, {{-1, -2, -3, -4}, {-5, -6}, {}}}},
      .timestamp = kTime,
      .cap = 100};
  testMerge({sequence}, {});
  sequence.cap = 3;
  testMerge({sequence}, {});
}

TEST_F(SequenceMergeTest, missingTrait) {
  // The second window has no values of trait 218: its part is zeros.
  SequenceCase sequence{
      .windows =
          {{{{kTime, {100, 101}}, {kIds, {7, 8}}}, {{kTime, {90, 95, 96}}}}},
      .logged = {{kTime, {{102}}}, {kIds, {{40}}}},
      .timestamp = kTime,
      .cap = 10};
  testMerge({sequence}, {});
}

TEST_F(SequenceMergeTest, random) {
  // Two sequences with different caps, all traits merged in one call.
  std::vector<SequenceCase> sequences{
      randomSequence(50, 2'500), randomSequence(50, 700)};
  for (const auto& policy :
       {nimble::defaultEncodingSelectionPolicyCreator(), bitPackingPolicy()}) {
    testMerge(sequences, {}, policy);
  }
}

TEST_F(SequenceMergeTest, historyWindow) {
  // Each row keeps the storage events in [queryTime - 1 day, queryTime].
  constexpr int64_t kDay = 86'400;
  constexpr int64_t kQuery = 10 * kDay;
  const SequenceMergeConfig::HistoryWindow window{
      .lookbackDays = 1, .mutableWindowMinutes = 0};
  // Row 0: the window cuts both the newest window and the oldest. Row 1: the
  // window ends before all storage events. Row 2: null query time. Row 3:
  // query time 0, which keeps no storage events with a minute window.
  const std::vector<WindowTraits> history{
      {{kTime, {kQuery - 10, kQuery - 5, kQuery + 5}}, {kIds, {7, 8, 9}}},
      {{kTime, {kQuery - 90'000, kQuery - kDay, kQuery - 100}},
       {kIds, {4, 5, 6}}}};
  SequenceCase sequence{
      .windows = {history, history, history, history},
      .logged =
          {{kTime,
            {{kQuery - 5, kQuery + 1, kQuery + 7}, {1, 2}, {3}, {kQuery}}},
           {kIds, {{40, 41, 42}, {50, 51}, {60}, {70}}}},
      .timestamp = kTime,
      .cap = 100,
      .window = window};
  const std::vector<std::optional<int64_t>> queryTimes{
      kQuery, kQuery - 200'000, std::nullopt, 0};

  // The storage events in the window are 5, 6, 7 and 8. The newest is at
  // kQuery - 5, so the logged events after it are 41 and 42. The logged events
  // are not cut to the query time.
  EXPECT_EQ(
      SequenceTestData::expectedRow(
          history,
          sequence.logged[kTime][0],
          sequence.logged[kIds][0],
          kTime,
          kIds,
          sequence.cap,
          SequenceTestData::historyWindow(kQuery, window)),
      (std::vector<int64_t>{5, 6, 7, 8, 41, 42}));
  testMerge({sequence}, queryTimes);
  sequence.cap = 3;
  testMerge({sequence}, queryTimes);
}

TEST_F(SequenceMergeTest, randomHistoryWindow) {
  // About 2 weeks of history per row. The query times fall in the newest
  // days, so the windows cut the history at both ends.
  constexpr int64_t kDay = 86'400;
  constexpr int64_t kEnd = 100 * kDay;
  constexpr int32_t kNumRows = 60;
  auto byDays = randomSequence(kNumRows, 2'500, kEnd, 400);
  byDays.window =
      SequenceMergeConfig::HistoryWindow{.lookbackDays = 3, .mutableDays = 1};
  auto byMinutes = randomSequence(kNumRows, 700, kEnd, 400);
  byMinutes.window = SequenceMergeConfig::HistoryWindow{
      .lookbackDays = 2, .mutableWindowMinutes = 30};
  std::vector<std::optional<int64_t>> queryTimes;
  for (auto row = 0; row < kNumRows; ++row) {
    switch (row % 10) {
      case 0:
        queryTimes.emplace_back(std::nullopt);
        break;
      case 1:
        queryTimes.emplace_back(0);
        break;
      default:
        queryTimes.emplace_back(
            kEnd - static_cast<int64_t>(folly::Random::rand32(4 * kDay, rng_)));
    }
  }
  testMerge({byDays, byMinutes}, queryTimes);
}

TEST_F(SequenceMergeTest, nullLogged) {
  // Row 0: the logged row is null, so both results are empty. Row 1: the
  // logged ids are null, so their logged part is zeros. Row 2: the logged
  // timestamps are null, so no logged event is kept. The null arrays have
  // elements, which must not be read.
  const SequenceMergeConfig config{
      .valueType = valueType_,
      .sequences = {
          {.windowsField = 0,
           .projected = projected_,
           .timestamp = kTime,
           .loggedTimestamp = 0,
           .cap = 10,
           .traits = {{0, kTime}, {1, kIds}}}}};
  const auto loggedType = ROW({"ts", "ids"}, ARRAY(BIGINT()));
  SequenceMerger merger(config, loggedType);

  const auto window = data_.makeWindow(
      {{kTime, {10, 20}}, {kIds, {1, 2}}, {kSmall, {0, 0}}}, projected_);
  SequenceMerger::Input input{.numRows = 3};
  input.windows.push_back({{window}, {window}, {window}});
  auto timestamps = makeArrayVector<int64_t>({{30, 31}, {30, 31}, {30, 31}});
  timestamps->setNull(2, true);
  auto ids = makeArrayVector<int64_t>({{3, 4}, {3, 4}, {5, 6}});
  ids->setNull(1, true);
  std::vector<std::unique_ptr<WaveVector>> logged;
  for (const auto& field : {timestamps, ids}) {
    logged.push_back(WaveVector::fromVelox(*field, *arena_, *stream_));
    input.logged.push_back(deviceArray(*logged.back()));
  }
  auto loggedNulls = arena_->allocate<uint8_t>(3);
  loggedNulls->as<uint8_t>()[0] = kNull;
  loggedNulls->as<uint8_t>()[1] = kNotNull;
  loggedNulls->as<uint8_t>()[2] = kNotNull;
  input.loggedNulls = loggedNulls->as<uint8_t>();

  auto results = merger.merge(input, *arena_, *arena_, *stream_, *pool());
  velox::test::assertEqualVectors(
      makeArrayVector<int64_t>({{}, {10, 20, 30, 31}, {10, 20}}),
      results[0]->toVelox(pool()));
  velox::test::assertEqualVectors(
      makeArrayVector<int64_t>({{}, {1, 2, 0, 0}, {1, 2}}),
      results[1]->toVelox(pool()));
}

} // namespace
} // namespace facebook::velox::fb_dpp
