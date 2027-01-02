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
#include "velox/common/memory/Memory.h"
#include "velox/exec/ParDo.h"
#include "velox/exec/ParDoRewrite.h"
#include "velox/exec/tests/utils/PlanBuilder.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"
#include "velox/parse/TypeResolver.h"

// Test utilities, for convenience and conciseness.
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/exec/tests/utils/QueryAssertions.h"
#include "velox/vector/tests/utils/VectorMaker.h"

#include <iostream>

#include <folly/init/Init.h>

using namespace facebook::velox;

// This file shows how to put custom business logic behind ParDo and use it
// from SQL and from a plan builder. The logic is an ordinary simple function
// that returns an array of rows. Registering it for ParDo as well lets a query
// such as
//
//   SELECT s.id, b.invoice
//   FROM subscriptions s
//   CROSS JOIN UNNEST(billing_schedule(
//       s.months, s.monthly_price, s.intro_months, s.intro_price)) AS
//       b(invoice)
//
// run on ParDo, which emits bounded output batches instead of building every
// invoice of an input batch before UNNEST sees any of them. Code that builds
// plans directly can add the same function with PlanBuilder::parDo().
//
// The function expands each subscription into its monthly invoices, with
// these business rules:
//
// - The first 'intro_months' months bill 'intro_price'; later months bill
//   'monthly_price'.
// - Every 12th month is free and gets no invoice.
// - A subscription with no months gets no invoices.

namespace {

constexpr int64_t kFreeMonthInterval{12};

// One invoice: (month, amount).
using Invoice = Row<int64_t, double>;

template <typename TExec>
struct BillingScheduleFunction {
  VELOX_DEFINE_FUNCTION_TYPES(TExec);

  void call(
      out_type<Array<Invoice>>& out,
      const int64_t& months,
      const double& monthlyPrice,
      const int64_t& introMonths,
      const double& introPrice) {
    for (int64_t month = 1; month <= months; ++month) {
      if (month % kFreeMonthInterval == 0) {
        continue;
      }
      auto& invoice = out.add_item();
      invoice.template get_writer_at<0>() = month;
      invoice.template get_writer_at<1>() =
          month <= introMonths ? introPrice : monthlyPrice;
    }
  }
};

} // namespace

int main(int argc, char** argv) {
  folly::Init init{&argc, &argv, false};
  memory::MemoryManager::initialize(memory::MemoryManager::Options{});
  parse::registerTypeResolver();

  // Register the function for SQL, then for ParDo under the same name.
  registerFunction<
      BillingScheduleFunction,
      Array<Invoice>,
      int64_t,
      double,
      int64_t,
      double>({"billing_schedule"});
  exec::registerArrayFunctionParDo<
      BillingScheduleFunction,
      Invoice,
      int64_t,
      double,
      int64_t,
      double>("billing_schedule");

  auto pool = memory::memoryManager()->addLeafPool();
  test::VectorMaker maker{pool.get()};

  // Three subscriptions: 3 months with 1 free intro month, 14 months with 2
  // discounted months, and one with no months.
  auto subscriptions = maker.rowVector(
      {"id", "months", "monthly_price", "intro_months", "intro_price"},
      {
          maker.flatVector<int64_t>({1, 2, 3}),
          maker.flatVector<int64_t>({3, 14, 0}),
          maker.flatVector<double>({10.0, 20.0, 30.0}),
          maker.flatVector<int64_t>({1, 2, 0}),
          maker.flatVector<double>({0.0, 5.0, 0.0}),
      });

  // The plan the query above produces: a project that calls the function,
  // then UNNEST of the returned array.
  auto unnest = std::dynamic_pointer_cast<const core::UnnestNode>(
      exec::test::PlanBuilder()
          .values({subscriptions})
          .project(
              {"id",
               "billing_schedule(months, monthly_price, intro_months, "
               "intro_price) AS invoices"})
          .unnest(
              {"id"},
              {"invoices"},
              std::vector<std::optional<std::string>>{"invoice"})
          .planNode());

  // The plan producer replaces the project and UNNEST with a ParDoNode that
  // runs the same function and has the same output.
  auto parDo = exec::rewriteUnnestToParDo(unnest);
  VELOX_CHECK_NOT_NULL(std::dynamic_pointer_cast<const core::ParDoNode>(parDo));

  // Subscription 2 has no invoice for month 12, and subscription 3 has none.
  auto ids = maker.flatVector<int64_t>(
      {1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
  auto months = maker.flatVector<int64_t>(
      {1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14});
  auto amounts = maker.flatVector<double>({
      0.0,
      10.0,
      10.0,
      5.0,
      5.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
      20.0,
  });
  auto expected = maker.rowVector(
      {"id", "invoice"}, {ids, maker.rowVector({months, amounts})});

  // Both plans give the same invoices, also with output batches of at most 4
  // rows. A batch holds at least one subscription's invoices, since an ARRAY
  // function produces all of a row's elements at once.
  VELOX_CHECK(
      exec::test::assertEqualResults(
          {expected},
          {exec::test::AssertQueryBuilder(unnest).copyResults(pool.get())}));
  VELOX_CHECK(
      exec::test::assertEqualResults(
          {expected},
          {exec::test::AssertQueryBuilder(parDo)
               .config(core::QueryConfig::kMaxOutputBatchRows, "4")
               .copyResults(pool.get())}));

  // Plan builder: add the function directly, naming its output columns.
  auto planned =
      exec::test::PlanBuilder()
          .values({subscriptions})
          .parDo(
              "billing_schedule",
              {"months", "monthly_price", "intro_months", "intro_price"},
              {"id"},
              {"month", "amount"})
          .planNode();
  VELOX_CHECK(
      exec::test::assertEqualResults(
          {maker.rowVector({"id", "month", "amount"}, {ids, months, amounts})},
          {exec::test::AssertQueryBuilder(planned).copyResults(pool.get())}));
  std::cout << "All plans return the expected invoices." << std::endl;
  return 0;
}
