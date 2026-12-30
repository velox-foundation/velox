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
#include "velox/functions/sparksql/types/CalendarInterval.h"

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/expression/CastExpr.h"
#include "velox/expression/SpecialFormRegistry.h"
#include "velox/functions/prestosql/tests/CastBaseTest.h"
#include "velox/functions/sparksql/types/CalendarIntervalRegistration.h"
#include "velox/row/UnsafeRowFast.h"

namespace facebook::velox {
namespace {

class CalendarIntervalInteropTest : public functions::test::CastBaseTest {
 protected:
  static void SetUpTestCase() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    registerCalendarIntervalType();
    exec::registerFunctionCallToSpecialForm(
        "cast", std::make_unique<exec::CastCallToSpecialForm>());
  }

  void testUnsafeRow(const RowVectorPtr& input) {
    row::UnsafeRowFast serializer(input);
    std::vector<std::vector<char>> storage(input->size());
    std::vector<char*> rows;
    for (vector_size_t i = 0; i < input->size(); ++i) {
      storage[i].resize(serializer.rowSize(i), 0);
      EXPECT_EQ(serializer.serialize(i, storage[i].data()), storage[i].size());
      rows.push_back(storage[i].data());
    }
    test::assertEqualVectors(
        input,
        row::UnsafeRowFast::deserialize(
            rows, asRowType(input->type()), pool()));
  }
};

TEST_F(CalendarIntervalInteropTest, customCast) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 0).pack(),
       CalendarInterval(14, 5, 3'723'000'000).pack(),
       CalendarInterval(-14, 0, -1'500'000).pack()},
      CALENDAR_INTERVAL());
  core::ExecCtx execCtx(pool(), nullptr);
  exec::EvalCtx context(&execCtx);
  SelectivityVector rows(values->size());
  VectorPtr result;
  auto cast = getCustomTypeCastOperator("INTERVAL");
  ASSERT_NE(cast, nullptr);
  cast->castFrom(*values, context, rows, VARCHAR(), result);
  test::assertEqualVectors(
      makeFlatVector<std::string>({
          "0 seconds",
          "1 years 2 months 5 days 1 hours 2 minutes 3 seconds",
          "-1 years -2 months -1.5 seconds",
      }),
      result);
  VELOX_ASSERT_RUNTIME_THROW(
      cast->castFrom(*values, context, rows, BIGINT(), result),
      "Unsupported cast from INTERVAL to: BIGINT");
  VELOX_ASSERT_RUNTIME_THROW(
      cast->castTo(*result, context, rows, CALENDAR_INTERVAL(), result),
      "Unsupported cast to INTERVAL from: VARCHAR");
}

TEST_F(CalendarIntervalInteropTest, registeredCast) {
  auto values = makeFlatVector<int128_t>(
      {CalendarInterval(0, 0, 0).pack()}, CALENDAR_INTERVAL());
  VELOX_ASSERT_THROW(
      evaluateCast(CALENDAR_INTERVAL(), BIGINT(), makeRowVector({values})),
      "Cannot cast INTERVAL to BIGINT");
}

TEST_F(CalendarIntervalInteropTest, unsafeRowNestedValues) {
  auto values = makeNullableFlatVector<int128_t>(
      {CalendarInterval(14, 5, 5'400'000'000).pack(),
       CalendarInterval(0, 0, 0).pack(),
       std::nullopt,
       CalendarInterval(-3, -10, -7'200'000'000).pack(),
       CalendarInterval(
           std::numeric_limits<int32_t>::min(),
           std::numeric_limits<int32_t>::max(),
           std::numeric_limits<int64_t>::min())
           .pack()},
      CALENDAR_INTERVAL());
  auto arrays = makeArrayVector({0, 2, 2, 3, 4}, values, {1});
  auto maps = makeMapVector(
      {0, 2, 2, 3, 4}, makeFlatVector<int32_t>({1, 2, 3, 4, 5}), values, {1});
  auto structs = makeRowVector({values});
  structs->setNull(2, true);
  auto nested = makeArrayVector({0, 2, 2, 3, 4}, structs);
  auto decimals = makeNullableFlatVector<int128_t>(
      {123, -456, std::nullopt, 0, DecimalUtil::kLongDecimalMin},
      DECIMAL(38, 0));
  auto decimalArrays = makeArrayVector({0, 2, 2, 3, 4}, decimals);
  testUnsafeRow(makeRowVector({values, arrays, maps, nested, decimalArrays}));
  testUnsafeRow(makeRowVector({
      BaseVector::wrapInDictionary(
          nullptr, makeIndices(5, [](auto i) { return 4 - i; }), 5, values),
  }));
}

TEST_F(CalendarIntervalInteropTest, unsafeRowWireLayout) {
  auto input = makeRowVector({
      makeFlatVector<int128_t>(
          {CalendarInterval(-3, 5, -7'200'000'000).pack()},
          CALENDAR_INTERVAL()),
  });
  row::UnsafeRowFast serializer(input);
  EXPECT_EQ(row::UnsafeRowFast::fixedRowSize(asRowType(input->type())), 32);
  std::vector<char> bytes(serializer.rowSize(0), 0);
  ASSERT_EQ(serializer.serialize(0, bytes.data()), 32);
  uint64_t sizeAndOffset;
  memcpy(&sizeAndOffset, bytes.data() + 8, 8);
  EXPECT_EQ(sizeAndOffset, (uint64_t{16} << 32) | 16);
  int32_t months;
  int32_t days;
  int64_t micros;
  memcpy(&months, bytes.data() + 16, 4);
  memcpy(&days, bytes.data() + 20, 4);
  memcpy(&micros, bytes.data() + 24, 8);
  EXPECT_EQ(months, -3);
  EXPECT_EQ(days, 5);
  EXPECT_EQ(micros, -7'200'000'000);
}

TEST_F(CalendarIntervalInteropTest, unsafeRowIntervalUpdate) {
  auto values = makeNullableFlatVector<int128_t>(
      {std::nullopt,
       CalendarInterval(0, 0, 0).pack(),
       CalendarInterval(-3, 5, -7'200'000'000).pack()},
      CALENDAR_INTERVAL());
  for (const bool dictionary : {false, true}) {
    SCOPED_TRACE(fmt::format("dictionary={}", dictionary));
    auto encoded = dictionary ? BaseVector::wrapInDictionary(
                                    nullptr, makeIndices({2, 1, 0}), 3, values)
                              : values;
    auto input = makeRowVector({
        encoded,
        makeFlatVector<StringView>({"after", "after", "after"}),
    });
    row::UnsafeRowFast serializer(input);
    for (vector_size_t i = 0; i < input->size(); ++i) {
      SCOPED_TRACE(fmt::format("row={}", i));
      ASSERT_EQ(serializer.rowSize(i), 48);
      std::vector<char> bytes(48, 0);
      ASSERT_EQ(serializer.serialize(i, bytes.data()), bytes.size());
      uint64_t slot;
      memcpy(&slot, bytes.data() + 8, sizeof(slot));
      ASSERT_EQ(slot, (uint64_t{24} << 32) | 16);
      uint64_t followingSlot;
      memcpy(&followingSlot, bytes.data() + 16, sizeof(followingSlot));
      ASSERT_EQ(followingSlot, (uint64_t{40} << 32) | 5);

      // Model UnsafeRow.setInterval(): retain the offset and clear the null
      // bit.
      const auto updated = CalendarInterval(
          std::numeric_limits<int32_t>::min(),
          std::numeric_limits<int32_t>::max(),
          std::numeric_limits<int64_t>::min());
      const auto offset = slot >> 32;
      bits::setBit(bytes.data(), 0, false);
      memcpy(bytes.data() + offset, &updated.months, sizeof(updated.months));
      memcpy(bytes.data() + offset + 4, &updated.days, sizeof(updated.days));
      memcpy(
          bytes.data() + offset + 8,
          &updated.microseconds,
          sizeof(updated.microseconds));
      EXPECT_EQ(std::string(bytes.data() + 40, 5), "after");
      test::assertEqualVectors(
          makeRowVector({
              makeFlatVector<int128_t>({updated.pack()}, CALENDAR_INTERVAL()),
              makeFlatVector<StringView>({"after"}),
          }),
          row::UnsafeRowFast::deserialize(
              {bytes.data()}, asRowType(input->type()), pool()));
    }
  }
}

} // namespace
} // namespace facebook::velox
