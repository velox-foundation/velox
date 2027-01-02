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
#include <algorithm>
#include <iostream>

#include <folly/init/Init.h>

#include "velox/common/memory/Memory.h"
#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/ParDoSimpleFunction.h"
#include "velox/exec/pipeline/Pipeline.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/TypeResolver.h"

// Test utilities, for convenience and conciseness.
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/ParDoTestUtil.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/vector/tests/utils/VectorMaker.h"

using namespace facebook::velox;

// This file shows a pipeline that turns each user's sequence of viewed items
// into one impression per item, then computes features per impression:
//
//   sequences -> keep eligible users -> expand to impressions -> features
//
// The expansion is custom per-row logic, written once as a simple ParDo
// function. The same function runs from SQL as
//
//   SELECT s.user_id, i.item_id, i.position
//   FROM sequences s
//   CROSS JOIN UNNEST(expand_sequence(s.items, 3)) AS i(item_id, position)
//
// and from the Pipeline API below, which builds the plan in C++.

namespace {

using Impression = Row<int64_t, int64_t>;

// Emits (item_id, position) for the first 'maxImpressions' items, skipping
// null items. Resumes where the last call stopped when the batch fills.
template <typename TExec>
struct ExpandSequenceFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  bool call(
      exec::ParDoOutput<Impression>& out,
      const arg_type<Array<int64_t>>& items,
      const int64_t& maxImpressions) {
    const auto end = static_cast<vector_size_t>(
        std::min<int64_t>(items.size(), maxImpressions));
    for (; next_ < end; ++next_) {
      if (out.full()) {
        return false;
      }
      if (!items[next_].has_value()) {
        continue;
      }
      auto& impression = out.add();
      impression.template get_writer_at<0>() = items[next_].value();
      impression.template get_writer_at<1>() = next_;
    }
    next_ = 0;
    return true;
  }

 private:
  vector_size_t next_{0};
};

// Runs 'plan' with output batches of at most 2 rows and returns the results.
RowVectorPtr run(const core::PlanNodePtr& plan, memory::MemoryPool* pool) {
  return exec::test::AssertQueryBuilder(plan)
      .config(core::QueryConfig::kMaxOutputBatchRows, "2")
      .copyResults(pool);
}

} // namespace

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv, false};
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  functions::prestosql::registerAllScalarFunctions();
  parse::registerTypeResolver();

  // Register the expansion for SQL and for ParDo under the same name.
  registerFunction<
      exec::SimpleParDoArrayFunction<
          ExpandSequenceFunction,
          Impression,
          Array<int64_t>,
          int64_t>::Function,
      Array<Impression>,
      Array<int64_t>,
      int64_t>({"expand_sequence"});
  exec::registerSimpleParDo<
      ExpandSequenceFunction,
      Impression,
      Array<int64_t>,
      int64_t>("expand_sequence");

  auto pool = memory::memoryManager()->addLeafPool();
  test::VectorMaker maker{pool.get()};

  // User 2 is not eligible. User 3 viewed one item, and user 4 none.
  const auto sequences = maker.rowVector(
      {"user_id", "items", "eligible"},
      {
          maker.flatVector<int64_t>({1, 2, 3, 4}),
          maker.arrayVector<int64_t>(
              {{101, 102, 103, 104}, {201, 202}, {301}, {}}),
          maker.flatVector<bool>({true, false, true, true}),
      });

  // Pipeline API: named datasets, each step checked against the schema.
  exec::pipeline::Pipeline pipeline{pool.get()};
  const auto impressions = pipeline.read({sequences})
                               .filter("eligible")
                               .parDo(
                                   "expand_sequence",
                                   {"items", "3"},
                                   {"user_id"},
                                   {"item_id", "position"});
  const auto features = impressions.map(
      {"user_id",
       "item_id",
       "position",
       "item_id % 10 AS bucket",
       "position = 0 AS first_seen"});
  std::cout << features.explain() << std::endl;

  // User 1 gets 3 of 4 items; users 2 and 4 get none.
  const auto expected = maker.rowVector(
      {"user_id", "item_id", "position", "bucket", "first_seen"},
      {
          maker.flatVector<int64_t>({1, 1, 1, 3}),
          maker.flatVector<int64_t>({101, 102, 103, 301}),
          maker.flatVector<int64_t>({0, 1, 2, 0}),
          maker.flatVector<int64_t>({1, 2, 3, 1}),
          maker.flatVector<bool>({true, false, false, true}),
      });
  // Batches of 2 rows split user 1's impressions across batches.
  VELOX_CHECK(
      exec::test::assertEqualResults(
          {expected}, {run(features.plan(), pool.get())}));

  // The SQL form returns the same impressions as ParDo.
  const auto unnest = exec::test::unnestFunctionPlan(
      {sequences}, "expand_sequence(items, 3)", {"user_id"});
  const auto parDo = exec::rewriteUnnestToParDo(unnest);
  VELOX_CHECK_NOT_NULL(std::dynamic_pointer_cast<const core::ParDoNode>(parDo));
  VELOX_CHECK(
      exec::test::assertEqualResults(
          {run(unnest, pool.get())}, {run(parDo, pool.get())}));
  std::cout << "SQL and ParDo return the same impressions." << std::endl;
  return 0;
}
