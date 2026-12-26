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

#include <fmt/format.h>

#include <initializer_list>
#include <limits>
#include <string_view>
#include <type_traits>

#include "velox/benchmarks/ExpressionBenchmarkBuilder.h"
#include "velox/functions/sparksql/registration/Register.h"

using namespace facebook::velox;

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv};
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  functions::sparksql::registerFunctions("");

  ExpressionBenchmarkBuilder builder;
  auto& maker = builder.vectorMaker();
  constexpr vector_size_t kNumRows = 1'024;
  const auto addTypedWorkloads = [&]<typename T>(std::string_view typeName) {
    const auto addWorkload = [&](std::string_view name,
                                 auto valueAt,
                                 std::initializer_list<int32_t> scales) {
      auto values = maker.flatVector<T>(kNumRows, valueAt);
      for (const auto scale : scales) {
        auto input = maker.rowVector(
            {values, maker.flatVector<int32_t>(kNumRows, [scale](auto /*row*/) {
               return scale;
             })});
        builder
            .addBenchmarkSet(
                fmt::format("{}_{}_scale_{}", typeName, name, scale), input)
            .addExpression(
                "constant_scale",
                fmt::format("round(c0, cast({} as integer))", scale))
            .addExpression("column_scale", "round(c0, c1)")
            .withIterations(100);
      }
    };
    addWorkload("integral_small", [](auto row) { return T{16} + row; }, {0, 2});
    addWorkload(
        "integral_large",
        [](auto row) {
          if constexpr (std::is_same_v<T, double>) {
            return 1e16 + 2 * row;
          } else {
            return 1e8f + 8 * row;
          }
        },
        {0, 2, 23, 323});
    addWorkload(
        "integral_extreme",
        [](auto row) {
          return std::numeric_limits<T>::max() / 2 +
              row *
              (std::numeric_limits<T>::max() *
               std::numeric_limits<T>::epsilon());
        },
        {2});
    addWorkload("fractional", [](auto row) { return T{0.0625} + row; }, {2});
    addWorkload("halfway", [](auto row) { return T{0.125} + row; }, {2});
    if constexpr (std::is_same_v<T, float>) {
      addWorkload(
          "wide_scale",
          [](auto row) { return 0x1.5c87fap-84f * (row + 1); },
          {32});
    } else {
      addWorkload(
          "wide_scale", [](auto row) { return 1.26e-24 * (row + 1); }, {24});
      addWorkload(
          "epoch_seconds",
          [](auto row) { return 1'700'000'000.0 + (row + 1) * 0.000'731; },
          {5, 6});
    }
    addWorkload("negative_scale", [](auto row) { return T{25} + row; }, {-1});
    addWorkload(
        "tiny",
        [](auto row) {
          return (row + 1) * std::numeric_limits<T>::denorm_min();
        },
        {323});
    addWorkload(
        "mixed",
        [](auto row) {
          return row % 2 == 0 ? static_cast<T>(row) : T{0.0625} + row;
        },
        {2});
  };
  addTypedWorkloads.template operator()<float>("real");
  addTypedWorkloads.template operator()<double>("double");
  builder.testBenchmarks();
  builder.registerBenchmarks();
  folly::runBenchmarks();
  return 0;
}
