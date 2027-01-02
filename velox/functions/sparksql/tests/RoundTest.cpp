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

#include <cmath>

#include "velox/common/base/tests/GTestUtils.h"
#include "velox/functions/sparksql/SparkErrorCodes.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

namespace facebook::velox::functions::sparksql::test {
namespace {

using velox::test::assertEqualVectors;

class RoundTest : public SparkFunctionBaseTest,
                  public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    SparkFunctionBaseTest::SetUp();
    setAnsi(GetParam());
  }

  void setAnsi(bool enabled) {
    queryCtx_->testingOverrideConfigUnsafe(
        {{SparkQueryConfig::qualify(SparkQueryConfig::kAnsiEnabled),
          enabled ? "true" : "false"}});
  }

  template <typename T>
  void checkRows(const std::vector<std::tuple<T, int32_t, T>>& rows) {
    assertEqualVectors(
        makeFlatVector<T, 2>(rows),
        evaluate(
            "round(c0, c1)",
            makeRowVector(
                {makeFlatVector<T, 0>(rows),
                 makeFlatVector<int32_t, 1>(rows)})));
  }

  template <typename T>
  void checkFloatingPointRows(
      const std::vector<std::tuple<T, int32_t, T>>& rows) {
    auto input = makeRowVector(
        {makeFlatVector<T, 0>(rows), makeFlatVector<int32_t, 1>(rows)});
    auto expectedValues = makeFlatVector<T, 2>(rows);
    assertEqualVectors(expectedValues, evaluate("round(c0, c1)", input));
    assertEqualVectors(
        expectedValues,
        evaluateSimplified<SimpleVector<T>>("round(c0, c1)", input));
    for (const auto& [value, scale, expected] : rows) {
      SCOPED_TRACE(fmt::format("value {}, scale {}", value, scale));
      EXPECT_EQ(
          (evaluateOnce<T, T>(
              fmt::format("round(c0, cast({} as integer))", scale), value)),
          expected);
    }
  }

  template <typename T>
  void checkCommon() {
    checkRows<T>({
        {25, -1, 30},
        {35, -1, 40},
        {-25, -1, -30},
        {-35, -1, -40},
        {24, -1, 20},
        {26, -1, 30},
        {-24, -1, -20},
        {-26, -1, -30},
        {0, -1, 0},
        {25, -2, 0},
        {-25, 1, -25},
        {25, -100, 0},
    });

    auto values = makeNullableFlatVector<T>(
        {std::numeric_limits<T>::min(),
         std::numeric_limits<T>::max(),
         -25,
         0,
         25,
         std::nullopt});
    auto input = makeRowVector({values});
    for (const auto* expression :
         {"round(c0)",
          "round(c0, cast(0 as integer))",
          "round(c0, cast(2147483647 as integer))"}) {
      assertEqualVectors(values, evaluate(expression, input));
    }
    assertEqualVectors(
        makeNullableFlatVector<T>({30, 0, std::nullopt, std::nullopt, 25}),
        evaluate(
            "round(c0, c1)",
            makeRowVector(
                {makeNullableFlatVector<T>({25, 25, 25, std::nullopt, 25}),
                 makeNullableFlatVector<int32_t>(
                     {-1, -2, std::nullopt, -1, 0})})));
    assertEqualVectors(
        makeNullableFlatVector<T>(
            {std::nullopt,
             std::nullopt,
             std::nullopt,
             std::nullopt,
             std::nullopt,
             std::nullopt}),
        evaluate("round(c0, cast(null as integer))", input));
  }

  template <typename T>
  void checkMinimumScale() {
    auto input = makeRowVector(
        {makeNullableFlatVector<T>(
             {std::numeric_limits<T>::min(),
              std::numeric_limits<T>::max(),
              -25,
              0,
              25,
              std::nullopt}),
         makeFlatVector<int32_t>(
             6, [](auto) { return std::numeric_limits<int32_t>::min(); })});
    auto expected = makeNullableFlatVector<T>({0, 0, 0, 0, 0, std::nullopt});
    assertEqualVectors(
        expected, evaluate("round(c0, cast(-2147483648 as integer))", input));
    assertEqualVectors(expected, evaluate("round(c0, c1)", input));
  }

  template <typename T>
  void checkOverflow(T value, int32_t scale, T wrapped) {
    auto input = makeRowVector(
        {makeFlatVector<T>({value}), makeFlatVector<int32_t>({scale})});
    if (GetParam()) {
      VELOX_ASSERT_USER_THROW_CODE(
          evaluate("round(c0, c1)", input),
          spark_error_code::kArithmeticOverflow,
          "Arithmetic overflow");
    } else {
      assertEqualVectors(
          makeFlatVector<T>({wrapped}), evaluate("round(c0, c1)", input));
    }
  }
};

TEST_P(RoundTest, halfUpAndIdentity) {
  checkCommon<int8_t>();
  checkCommon<int16_t>();
  checkCommon<int32_t>();
  checkCommon<int64_t>();
}

TEST_P(RoundTest, int32MinScale) {
  checkMinimumScale<int8_t>();
  checkMinimumScale<int16_t>();
  checkMinimumScale<int32_t>();
  checkMinimumScale<int64_t>();
}

TEST_P(RoundTest, narrowOverflow) {
  checkOverflow<int8_t>(127, -1, -126);
  checkOverflow<int8_t>(-128, -1, 126);
  checkOverflow<int16_t>(32'767, -1, -32'766);
  checkOverflow<int16_t>(-32'768, -1, 32'766);
  checkOverflow<int32_t>(2'147'483'647, -1, -2'147'483'646);
  checkOverflow<int32_t>(-2'147'483'647 - 1, -1, 2'147'483'646);
  checkOverflow<int64_t>(
      9'223'372'036'854'775'807LL, -1, -9'223'372'036'854'775'806LL);
  checkOverflow<int64_t>(
      -9'223'372'036'854'775'807LL - 1, -1, 9'223'372'036'854'775'806LL);
}

TEST_P(RoundTest, coarseScales) {
  checkRows<int8_t>({
      {127, -2, 100},
      {-128, -2, -100},
      {127, -3, 0},
      {-128, -3, 0},
  });
  checkRows<int16_t>({
      {32'767, -4, 30'000},
      {-32'768, -4, -30'000},
      {32'767, -5, 0},
      {-32'768, -5, 0},
  });
  checkRows<int32_t>({
      {2'147'483'647, -9, 2'000'000'000},
      {-2'147'483'647 - 1, -9, -2'000'000'000},
      {2'147'483'647, -10, 0},
      {-2'147'483'647 - 1, -10, 0},
  });
  checkRows<int64_t>({
      {9'223'372'036'854'775'807LL, -18, 9'000'000'000'000'000'000LL},
      {-9'223'372'036'854'775'807LL - 1, -18, -9'000'000'000'000'000'000LL},
      {4'999'999'999'999'999'999LL, -19, 0},
      {-4'999'999'999'999'999'999LL, -19, 0},
      {9'223'372'036'854'775'807LL, -20, 0},
      {-9'223'372'036'854'775'807LL - 1, -20, 0},
      {9'007'199'254'740'995LL, -1, 9'007'199'254'741'000LL},
      {-9'007'199'254'740'995LL, -1, -9'007'199'254'741'000LL},
  });
  checkOverflow<int64_t>(
      9'223'372'036'854'775'807LL, -19, -8'446'744'073'709'551'616LL);
  checkOverflow<int64_t>(
      -9'223'372'036'854'775'807LL - 1, -19, 8'446'744'073'709'551'616LL);
  checkOverflow<int64_t>(
      5'000'000'000'000'000'000LL, -19, -8'446'744'073'709'551'616LL);
  checkOverflow<int64_t>(
      -5'000'000'000'000'000'000LL, -19, 8'446'744'073'709'551'616LL);
}

TEST_P(RoundTest, floatingPointIntegralIdentity) {
  const auto check = [this]<typename T>() {
    std::vector<std::tuple<T, int32_t, T>> rows;
    for (const int32_t scale :
         {0, 2, 22, 23, 308, 323, std::numeric_limits<int32_t>::max()}) {
      for (const T value :
           {T{1},
            T{25},
            std::ldexp(T{1}, std::numeric_limits<T>::digits - 1),
            static_cast<T>(1e16),
            std::numeric_limits<T>::max()}) {
        rows.emplace_back(value, scale, value);
        rows.emplace_back(-value, scale, -value);
      }
    }
    checkFloatingPointRows(rows);
    const auto integralBoundary =
        std::ldexp(T{1}, std::numeric_limits<T>::digits - 1);
    checkFloatingPointRows<T>({
        {std::nextafter(T{1}, T{0}), 0, T{1}},
        {std::nextafter(T{1}, T{2}), 0, T{1}},
        {std::nextafter(integralBoundary, T{0}), 0, integralBoundary},
        {std::nextafter(-integralBoundary, T{0}), 0, -integralBoundary},
        {T{25}, -1, T{30}},
        {T{-25}, -1, T{-30}},
    });
  };
  check.template operator()<float>();
  check.template operator()<double>();
}

TEST_P(RoundTest, floatingPointScales) {
  const auto checkPositiveScales = [this]<typename T>() {
    checkFloatingPointRows<T>({
        {T{1.25}, 1, static_cast<T>(1.3)},
        {T{-1.25}, 1, static_cast<T>(-1.3)},
        {T{1.125}, 1, static_cast<T>(1.1)},
        {T{-1.125}, 1, static_cast<T>(-1.1)},
        {T{12.125}, 2, static_cast<T>(12.13)},
        {T{-12.125}, 2, static_cast<T>(-12.13)},
    });
  };
  checkPositiveScales.template operator()<float>();
  checkPositiveScales.template operator()<double>();
  checkFloatingPointRows<float>({
      {0x1p-11f, 10, 0x1.000002p-11f},
      {0x1p-12f, 11, 0x1p-12f},
      {33554452.0f, -1, 33554448.0f},
      {1.25f, std::numeric_limits<int32_t>::min(), 0.0f},
      {1.25f, std::numeric_limits<int32_t>::max(), 1.25f},
  });

  const auto maximum = std::numeric_limits<double>::max();
  checkFloatingPointRows<double>({
      {0.575, 2, 0.57},
      {-0.575, 2, -0.57},
      {std::nextafter(0.575, 0.0), 2, 0.57},
      {std::nextafter(-0.575, 0.0), 2, -0.57},
      {-2.0392727294863864, 15, -2.039272729486387},
      {2.0392727294863864, 15, 2.039272729486387},
      // Dividing by an exact 10^19 rounds this non-tie to a tie.
      {2.5749999999999997e21, -19, 258 * std::pow(10.0, 19)},
      {-2.5749999999999997e21, -19, -258 * std::pow(10.0, 19)},
      {1.26e-24, 24, 1 / std::pow(10.0, 24)},
      {-1.26e-24, 24, -1 / std::pow(10.0, 24)},
      {1.26e-50, 50, 1 / std::pow(10.0, 50)},
      {-1.26e-50, 50, -1 / std::pow(10.0, 50)},
      {1.26e-22, 22, 1e-22},
      {1.26e-23, 23, 1e-23},
      {0x1p-23, 22, 0x1.0000000000002p-23},
      {1.26e-308, 308, 1e-308},
      // The scaling product overflows even though the input is fractional.
      {2.5, 308, 2.5},
      {-2.5, 308, -2.5},
      {std::nextafter(25.0, 0.0), -1, 20.0},
      {std::nextafter(-25.0, 0.0), -1, -20.0},
      {std::nextafter(0x1p56, 0.0), -1, std::nextafter(0x1p56, 0.0)},
      {0x1p56, -1, 0x1p56},
      {std::nextafter(0x1p56, maximum), -1, std::nextafter(0x1p56, maximum)},
      // Scaling these inputs before the identity check would overflow.
      {maximum, 1, maximum},
      {-maximum, 1, -maximum},
      {maximum, -6, maximum},
      {-maximum, -6, -maximum},
      {maximum, -308, std::numeric_limits<double>::infinity()},
      {-maximum, -308, -std::numeric_limits<double>::infinity()},
      {maximum, std::numeric_limits<int32_t>::min(), 0.0},
      {1.25, std::numeric_limits<int32_t>::min(), 0.0},
      {1.25, std::numeric_limits<int32_t>::max(), 1.25},
  });
}

TEST_P(RoundTest, floatingPointCoarseScales) {
  // Negative scales divide by 10^-scale, round, then multiply back.
  const std::vector<std::tuple<double, int32_t, double>> cases{
      {std::nextafter(1.35e24, 0.0), -23, 13 * std::pow(10.0, 23)},
      {1.35e24, -23, 13 * std::pow(10.0, 23)},
      {std::nextafter(1.35e24, INFINITY), -23, 14 * std::pow(10.0, 23)},
      {std::nextafter(6.05e210, 0.0), -209, 60 * std::pow(10.0, 209)},
      {6.05e210, -209, 60 * std::pow(10.0, 209)},
      {std::nextafter(6.05e210, INFINITY), -209, 61 * std::pow(10.0, 209)},
      {std::nextafter(4.5e201, 0.0), -201, 4 * std::pow(10.0, 201)},
      {4.5e201, -201, 5 * std::pow(10.0, 201)},
      {std::nextafter(4.5e201, INFINITY), -201, 5 * std::pow(10.0, 201)},
      {2.5e23, -23, 2 * std::pow(10.0, 23)},
      {5e22, -23, 0.0},
      {std::nextafter(5e22, INFINITY), -23, std::pow(10.0, 23)},
      {1e23, -23, std::pow(10.0, 23)},
      {9.5e24, -24, 10 * std::pow(10.0, 24)},
      {9.99e307, -308, std::pow(10.0, 308)},
      {1.75e308, -307, INFINITY},
      {std::numeric_limits<double>::max(), -309, 0.0},
      {std::numeric_limits<double>::max(),
       std::numeric_limits<int32_t>::min(),
       0.0},
      {1.0, -23, 0.0},
  };
  std::vector<std::tuple<double, int32_t, double>> rows;
  for (const auto& [value, scale, expected] : cases) {
    rows.emplace_back(value, scale, expected);
    rows.emplace_back(-value, scale, -expected);
  }
  checkFloatingPointRows(rows);
  checkFloatingPointRows<float>({
      {1.35e24f, -23, 1.4e24f},
      {-1.35e24f, -23, -1.4e24f},
      {std::numeric_limits<float>::max(), -38, 3e38f},
      {std::numeric_limits<float>::max(),
       -35,
       std::numeric_limits<float>::infinity()},
  });
}

TEST_P(RoundTest, floatingPointExtremePositiveScales) {
  const auto check = [this]<typename T>() {
    auto values = makeNullableFlatVector<T>(
        {std::numeric_limits<T>::denorm_min(),
         -std::numeric_limits<T>::denorm_min(),
         T{2.5},
         T{-2.5},
         std::numeric_limits<T>::infinity(),
         -std::numeric_limits<T>::infinity(),
         std::numeric_limits<T>::quiet_NaN(),
         std::nullopt});
    for (const int32_t scale :
         {309, 323, 324, std::numeric_limits<int32_t>::max()}) {
      SCOPED_TRACE(scale);
      auto expected = makeNullableFlatVector<T>(
          {std::numeric_limits<T>::denorm_min(),
           -std::numeric_limits<T>::denorm_min(),
           T{2.5},
           T{-2.5},
           std::numeric_limits<T>::infinity(),
           -std::numeric_limits<T>::infinity(),
           std::numeric_limits<T>::quiet_NaN(),
           std::nullopt});
      assertEqualVectors(
          expected,
          evaluate(
              fmt::format("round(c0, cast({} as integer))", scale),
              makeRowVector({values})));
      assertEqualVectors(
          expected,
          evaluate(
              "round(c0, c1)",
              makeRowVector(
                  {values,
                   makeFlatVector<int32_t>(
                       values->size(), [scale](auto) { return scale; })})));
    }
  };
  check.template operator()<float>();
  check.template operator()<double>();
  checkFloatingPointRows<float>({
      {0x1.5c87fap-84f, 32, 0x1.5c87fap-84f},
      {-0x1.5c87fap-84f, 32, -0x1.5c87fap-84f},
      {std::numeric_limits<float>::denorm_min(), 44, 0.0f},
      {std::numeric_limits<float>::denorm_min(),
       45,
       std::numeric_limits<float>::denorm_min()},
  });
  checkFloatingPointRows<double>({
      {1.26e-310, 311, 1.26e-310},
      {-1.26e-310, 311, -1.26e-310},
      {2.5e-309, 309, 2.5e-309},
      {-2.5e-309, 309, -2.5e-309},
      {std::numeric_limits<double>::denorm_min(),
       323,
       std::numeric_limits<double>::denorm_min()},
      {1.5e-323, 323, 1.5e-323},
      {-1.5e-323, 323, -1.5e-323},
      {5 * std::numeric_limits<double>::denorm_min(),
       323,
       5 * std::numeric_limits<double>::denorm_min()},
      {-5 * std::numeric_limits<double>::denorm_min(),
       323,
       -5 * std::numeric_limits<double>::denorm_min()},
      {std::numeric_limits<double>::denorm_min(),
       324,
       std::numeric_limits<double>::denorm_min()},
      {1e-300, 309, 1e-300},
      {1e-308, 309, 1e-308},
      {std::nextafter(0x1p-970, 0.0), 309, std::nextafter(0x1p-970, 0.0)},
      {0x1p-970, 309, 0x1p-970},
      {0x1p-324, 323, 0x1p-324},
  });
}

TEST_P(RoundTest, floatingPointZeroSigns) {
  const auto checkIntegralZero = [this]<typename T>() {
    for (const int32_t scale :
         {0, 2, 23, 308, 309, 323, 324, std::numeric_limits<int32_t>::max()}) {
      auto input = makeRowVector(
          {makeFlatVector<T>({T{0}, -T{0}}),
           makeFlatVector<int32_t>({scale, scale})});
      for (const auto& expression :
           {std::string{"round(c0, c1)"},
            fmt::format("round(c0, cast({} as integer))", scale)}) {
        for (const auto& result :
             {evaluate<SimpleVector<T>>(expression, input),
              evaluateSimplified<SimpleVector<T>>(expression, input)}) {
          for (vector_size_t row = 0; row < result->size(); ++row) {
            EXPECT_EQ(result->valueAt(row), 0);
            EXPECT_FALSE(std::signbit(result->valueAt(row)));
          }
        }
      }
    }
  };
  checkIntegralZero.template operator()<float>();
  checkIntegralZero.template operator()<double>();

  for (const auto value : {-0.0, -0.1}) {
    const auto result =
        evaluateOnce<double, double>("round(c0)", value).value();
    EXPECT_EQ(result, 0.0);
    EXPECT_FALSE(std::signbit(result));
    const auto realResult =
        evaluateOnce<float, float>("round(c0)", static_cast<float>(value))
            .value();
    EXPECT_EQ(realResult, 0.0f);
    EXPECT_FALSE(std::signbit(realResult));
  }
  for (const auto& [value, scale] : std::vector<std::pair<double, int32_t>>{
           {-5e22, -23}, {-0.0, std::numeric_limits<int32_t>::max()}}) {
    const auto result =
        evaluateOnce<double, double, int32_t>("round(c0, c1)", value, scale)
            .value();
    EXPECT_EQ(result, 0.0);
    EXPECT_FALSE(std::signbit(result));
  }
}

TEST_P(RoundTest, tryAndEncodings) {
  auto values =
      makeNullableFlatVector<int8_t>({25, 127, 35, -128, -25, std::nullopt});
  auto scales = makeFlatVector<int32_t>({-1, -1, -2, -1, 0, -1});
  auto expected = GetParam()
      ? makeNullableFlatVector<int8_t>(
            {30, std::nullopt, 0, std::nullopt, -25, std::nullopt})
      : makeNullableFlatVector<int8_t>({30, -126, 0, 126, -25, std::nullopt});
  auto input = makeRowVector({values, scales});
  assertEqualVectors(expected, evaluate("try(round(c0, c1))", input));

  auto indices = makeIndices({2, 1, 4, 3, 0, 5, 1});
  assertEqualVectors(
      GetParam() ? makeNullableFlatVector<int8_t>(
                       {0,
                        std::nullopt,
                        -25,
                        std::nullopt,
                        30,
                        std::nullopt,
                        std::nullopt})
                 : makeNullableFlatVector<int8_t>(
                       {0, -126, -25, 126, 30, std::nullopt, -126}),
      evaluate(
          "try(round(c0, c1))",
          makeRowVector(
              {wrapInDictionary(indices, 7, values),
               wrapInDictionary(indices, 7, scales)})));
  assertEqualVectors(
      expected,
      evaluate(
          "try(round(c0, c1))",
          makeRowVector(
              {wrapInLazyDictionary(values), wrapInLazyDictionary(scales)})));

  SelectivityVector selected(6, false);
  selected.setValid(0, true);
  selected.setValid(2, true);
  selected.setValid(4, true);
  selected.updateBounds();
  assertEqualVectors(
      expected, evaluate("round(c0, c1)", input, selected), selected);

  assertEqualVectors(
      GetParam() ? makeNullableFlatVector<int8_t>(
                       {std::nullopt, std::nullopt, std::nullopt})
                 : makeFlatVector<int8_t>({-126, -126, -126}),
      evaluate(
          "try(round(c0, c1))",
          makeRowVector(
              {makeConstant<int8_t>(127, 3), makeConstant<int32_t>(-1, 3)})));
}

TEST_P(RoundTest, ansiCapturedAtInitialization) {
  auto input = makeRowVector(
      {makeFlatVector<int8_t>({127, 25}), makeFlatVector<int32_t>({-1, -1})});
  auto expression =
      compileExpression("try(round(c0, c1))", asRowType(input->type()));
  auto expected = GetParam()
      ? makeNullableFlatVector<int8_t>({std::nullopt, 30})
      : makeNullableFlatVector<int8_t>({-126, 30});
  assertEqualVectors(expected, evaluate(*expression, input));
  setAnsi(!GetParam());
  assertEqualVectors(expected, evaluate(*expression, input));
  assertEqualVectors(
      GetParam() ? makeNullableFlatVector<int8_t>({-126, 30})
                 : makeNullableFlatVector<int8_t>({std::nullopt, 30}),
      evaluate("try(round(c0, c1))", input));
}

INSTANTIATE_TEST_SUITE_P(SessionModes, RoundTest, testing::Values(false, true));

} // namespace
} // namespace facebook::velox::functions::sparksql::test
