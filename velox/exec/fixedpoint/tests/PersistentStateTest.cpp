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
#include "velox/exec/fixedpoint/PersistentState.h"

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "velox/vector/tests/utils/VectorMaker.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::exec {
namespace {

class PersistentStateTest : public testing::Test,
                            public velox::test::VectorTestBase {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  // The pools of a state under 'parent', named as a fixed point names them.
  static PersistentState::Pools makePools(memory::MemoryPool& parent) {
    auto state = parent.addAggregateChild("fixedpoint.state");
    return {
        .state = state,
        .initial = state->addLeafChild("fixedpoint.state.initial"),
        .written =
            {state->addLeafChild("fixedpoint.state.0"),
             state->addLeafChild("fixedpoint.state.1")},
    };
  }

  // 1,000 rows with every kind of buffer a batch holds: nulls, fixed-width
  // values, strings too long to inline, and the offsets and sizes of an ARRAY,
  // also inside a ROW.  'maker' allocates them.
  static RowVectorPtr makeRows(velox::test::VectorMaker& maker) {
    constexpr vector_size_t kNumRows{1'000};
    std::vector<std::string> names;
    names.reserve(kNumRows);
    for (vector_size_t row = 0; row < kNumRows; ++row) {
      names.push_back(fmt::format("vertex number {:010}", row));
    }
    return maker.rowVector(
        {"key", "name", "dsts", "edge"},
        {maker.flatVector<int64_t>(
             kNumRows,
             [](auto row) { return row; },
             velox::test::VectorMaker::nullEvery(7)),
         maker.flatVector(names),
         maker.arrayVector<int64_t>(
             kNumRows,
             [](auto row) { return row % 5; },
             [](auto index) { return index * 3; }),
         maker.rowVector(
             {"weight", "tags"},
             {maker.flatVector<double>(
                  kNumRows, [](auto row) { return row * 0.5; }),
              maker.arrayVector<int32_t>(
                  kNumRows,
                  [](auto row) { return row % 3; },
                  [](auto index) { return index; })})});
  }

  const std::shared_ptr<memory::MemoryPool> parent_{
      rootPool_->addAggregateChild("loop")};
  // Where the batches the tests write from outside the state come from.
  const std::shared_ptr<memory::MemoryPool> sourcePool_{
      rootPool_->addLeafChild("source")};
  velox::test::VectorMaker sourceMaker_{sourcePool_.get()};
};

// A value allocated in its entry's write pool is kept as is.  A replace entry's
// values take turns in the two written pools; an append entry's all go in the
// initial pool.
TEST_F(PersistentStateTest, writePool) {
  const auto pools = makePools(*parent_);
  PersistentState state{pools};
  const auto rowType = asRowType(makeRows(vectorMaker_)->type());
  state.declareVector("rows", rowType, /*append=*/false);
  state.declareVector("deltas", rowType, /*append=*/true);
  state.setVector("rows", {});
  state.setVector("deltas", {});

  std::vector<memory::MemoryPool*> writePools;
  for (int32_t write = 0; write < 3; ++write) {
    SCOPED_TRACE(fmt::format("Write {}", write));
    auto* pool = state.writePool("rows");
    writePools.push_back(pool);
    velox::test::VectorMaker maker{pool};
    const auto value = makeRows(maker);
    const auto writePoolBytes = pool->usedBytes();
    state.writeVector("rows", {value});

    const auto stored = state.getVector("rows");
    ASSERT_EQ(stored.size(), 1);
    EXPECT_EQ(stored[0].get(), value.get());
    EXPECT_EQ(pool->usedBytes(), writePoolBytes);
    velox::test::assertEqualVectors(makeRows(vectorMaker_), stored[0]);
  }
  EXPECT_EQ(
      writePools,
      (std::vector<memory::MemoryPool*>{
          pools.written[0].get(),
          pools.written[1].get(),
          pools.written[0].get()}));
  EXPECT_EQ(state.writePool("deltas"), pools.initial.get());
}

// Writing a value allocated in its write pool reserves no memory, so it cannot
// fail near the query's memory cap.
TEST_F(PersistentStateTest, noReservation) {
  auto capped = memory::memoryManager()->addRootPool("capped", 24 << 20);
  PersistentState state{makePools(*capped)};
  state.declareVector("rows", ROW("key", BIGINT()), /*append=*/false);

  velox::test::VectorMaker maker{state.writePool("rows")};
  const auto value = maker.rowVector(
      {"key"},
      {maker.flatVector<int64_t>(2'000'000, [](auto row) { return row; })});
  const auto reservedBytes = capped->reservedBytes();
  state.writeVector("rows", {value});
  EXPECT_EQ(capped->reservedBytes(), reservedBytes);
}

// An append entry keeps every value in the initial pool: a write appends it to
// the accumulation and makes it the frontier that the next in-loop read sees.
TEST_F(PersistentStateTest, appendEntry) {
  const auto pools = makePools(*parent_);
  PersistentState state{pools};
  state.declareVector("deltas", ROW("key", BIGINT()), /*append=*/true);
  state.setVector(
      "deltas", {makeRowVector({"key"}, {makeFlatVector<int64_t>({1})})});

  ASSERT_EQ(state.writePool("deltas"), pools.initial.get());
  velox::test::VectorMaker maker{state.writePool("deltas")};
  const auto delta = maker.rowVector({"key"}, {maker.flatVector<int64_t>({2})});
  state.writeVector("deltas", {delta});

  const auto frontier = state.readVector("deltas");
  ASSERT_EQ(frontier.size(), 1);
  EXPECT_EQ(frontier[0].get(), delta.get());
  EXPECT_EQ(state.numRows("deltas"), 2);
  EXPECT_EQ(state.writePool("deltas"), pools.initial.get());
}

// While the next value is captured, the state's pool holds both values: the
// one the iteration reads and the one it writes.
TEST_F(PersistentStateTest, peakBytes) {
  PersistentState state{makePools(*parent_)};
  state.declareVector("rows", ROW("key", BIGINT()), /*append=*/false);
  auto writeValue = [&](vector_size_t numRows) {
    velox::test::VectorMaker maker{state.writePool("rows")};
    return maker.rowVector(
        {"key"},
        {maker.flatVector<int64_t>(numRows, [](auto row) { return row; })});
  };
  auto first = writeValue(100'000);
  state.writeVector("rows", {first});
  const auto firstBytes = first->retainedSize();
  first.reset();

  auto second = writeValue(200'000);
  const auto bothBytes = firstBytes + second->retainedSize();
  EXPECT_GE(state.pool()->usedBytes(), bothBytes);
  state.writeVector("rows", {second});
  EXPECT_LT(state.pool()->usedBytes(), bothBytes);
  EXPECT_GE(state.pool()->peakBytes(), bothBytes);
}

// A holder of the state's pool, as each sub-task is, keeps the vectors it took
// from the state valid after the state is destroyed, whichever pool they are
// in.
TEST_F(PersistentStateTest, poolLifetime) {
  auto state = std::make_shared<PersistentState>(makePools(*parent_));
  state->declareVector("rows", ROW("name", VARCHAR()), /*append=*/false);
  for (int32_t write = 0; write < 2; ++write) {
    velox::test::VectorMaker maker{state->writePool("rows")};
    state->writeVector(
        "rows",
        {maker.rowVector(
            {"name"}, {maker.flatVector<std::string>(1'000, [](auto row) {
              return fmt::format("vertex number {:010}", row);
            })})});
  }
  auto pool = state->pool();
  auto value = state->getVector("rows").at(0);
  state.reset();

  EXPECT_GT(pool->usedBytes(), 0);
  EXPECT_EQ(
      value->childAt(0)->asFlatVector<StringView>()->valueAt(999),
      StringView("vertex number 0000000999"));
  value.reset();
  EXPECT_EQ(pool->usedBytes(), 0);
}

// A replace entry's next value, copied from its current value, shares none of
// its string buffers, so replacing the value frees all of them.
TEST_F(PersistentStateTest, stringBuffers) {
  PersistentState state{makePools(*parent_)};
  state.declareVector("rows", ROW("name", VARCHAR()), /*append=*/false);
  velox::test::VectorMaker maker{state.writePool("rows")};
  state.writeVector(
      "rows",
      {maker.rowVector(
          {"name"}, {maker.flatVector<std::string>(1'000, [](auto row) {
            return fmt::format("vertex number {:010}", row);
          })})});

  const auto current = state.getVector("rows");
  ASSERT_EQ(current.size(), 1);
  const auto next =
      BaseVector::copy<RowVector>(*current[0], state.writePool("rows"));
  state.writeVector("rows", {next});

  const auto& buffers =
      current[0]->childAt(0)->asFlatVector<StringView>()->stringBuffers();
  ASSERT_FALSE(buffers.empty());
  for (const auto& buffer : buffers) {
    EXPECT_TRUE(buffer->unique());
  }
}

// A value allocated elsewhere is copied into the entry's write pool, so it
// stays valid after its own pool is destroyed.
TEST_F(PersistentStateTest, copy) {
  PersistentState state{makePools(*parent_)};
  const auto value = makeRows(sourceMaker_);
  state.declareVector("rows", asRowType(value->type()), /*append=*/false);
  auto* writePool = state.writePool("rows");
  const auto sourceBytes = sourcePool_->usedBytes();
  state.writeVector("rows", {value});

  const auto stored = state.getVector("rows");
  ASSERT_EQ(stored.size(), 1);
  EXPECT_NE(stored[0].get(), value.get());
  EXPECT_EQ(stored[0]->pool(), writePool);
  EXPECT_EQ(sourcePool_->usedBytes(), sourceBytes);
  velox::test::assertEqualVectors(makeRows(vectorMaker_), stored[0]);
}

// A state whose pools are all one leaf keeps every value there: a value
// allocated elsewhere is copied into it.
TEST_F(PersistentStateTest, onePool) {
  const auto pool = parent_->addLeafChild("fixedpoint.state");
  PersistentState state{
      {.state = pool, .initial = pool, .written = {pool, pool}}};
  const auto value = makeRows(sourceMaker_);
  state.declareVector("rows", asRowType(value->type()), /*append=*/false);
  EXPECT_EQ(state.writePool("rows"), pool.get());
  state.writeVector("rows", {value});

  const auto stored = state.getVector("rows");
  ASSERT_EQ(stored.size(), 1);
  EXPECT_NE(stored[0].get(), value.get());
  EXPECT_EQ(stored[0]->pool(), pool.get());
  EXPECT_EQ(state.pool().get(), pool.get());
  velox::test::assertEqualVectors(makeRows(vectorMaker_), stored[0]);
}

// A dictionary-wrapped column is copied into a flat one, which keeps only the
// rows it shows, not its whole base.
TEST_F(PersistentStateTest, dictionary) {
  constexpr vector_size_t kNumRows{10};
  auto base =
      sourceMaker_.flatVector<int64_t>(1'000, [](auto row) { return row; });
  auto indices = velox::test::makeIndices(
      kNumRows, [](auto row) { return row * 100; }, sourcePool_.get());
  std::vector<RowVectorPtr> batches{sourceMaker_.rowVector(
      {"key"},
      {BaseVector::wrapInDictionary(
          nullptr, std::move(indices), kNumRows, std::move(base))})};
  PersistentState state{makePools(*parent_)};
  state.declareVector("rows", ROW("key", BIGINT()), /*append=*/false);
  state.writeVector("rows", batches);

  const auto stored = state.getVector("rows");
  ASSERT_EQ(stored.size(), 1);
  const auto& column = stored[0]->childAt(0);
  EXPECT_EQ(column->encoding(), VectorEncoding::Simple::FLAT);
  velox::test::assertEqualVectors(
      makeRowVector(
          {"key"},
          {makeFlatVector<int64_t>(
              kNumRows, [](auto row) { return row * 100; })}),
      stored[0]);
}

// An empty write leaves the entry empty, whether it has no batches or only
// empty ones.
TEST_F(PersistentStateTest, emptyWrite) {
  PersistentState state{makePools(*parent_)};
  state.declareVector("rows", ROW("key", BIGINT()), /*append=*/false);
  state.setVector(
      "rows", {makeRowVector({"key"}, {makeFlatVector<int64_t>({1})})});

  state.writeVector("rows", {});
  EXPECT_TRUE(state.getVector("rows").empty());

  state.writeVector(
      "rows",
      {sourceMaker_.rowVector(
          {"key"},
          {sourceMaker_.flatVector<int64_t>(std::vector<int64_t>{})})});
  EXPECT_TRUE(state.getVector("rows").empty());
  EXPECT_EQ(state.numRows("rows"), 0);
}

} // namespace
} // namespace facebook::velox::exec
