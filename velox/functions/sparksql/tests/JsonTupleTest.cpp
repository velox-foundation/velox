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
#include "velox/common/base/tests/GTestUtils.h"
#include "velox/core/Expressions.h"
#include "velox/functions/sparksql/tests/SparkFunctionBaseTest.h"

using namespace facebook::velox::test;

namespace facebook::velox::functions::sparksql::test {
namespace {

class JsonTupleTest : public SparkFunctionBaseTest {
 protected:
  // Returns json_tuple(c0, names...) with constant names, where std::nullopt is
  // a NULL name, and 'outputType' as its type.
  static core::TypedExprPtr jsonTuple(
      const std::vector<std::optional<std::string>>& names,
      const TypePtr& outputType) {
    std::vector<core::TypedExprPtr> inputs{
        std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0"),
    };
    for (const auto& name : names) {
      inputs.push_back(
          std::make_shared<core::ConstantTypedExpr>(
              VARCHAR(),
              name.has_value() ? Variant(*name)
                               : Variant::null(TypeKind::VARCHAR)));
    }
    return std::make_shared<core::CallTypedExpr>(
        outputType, std::move(inputs), "json_tuple");
  }

  // Verifies 'expr' on flat, dictionary-encoded and constant 'inputs'. The
  // result row is never NULL, so dictionary nulls are tested separately.
  void testJsonTuple(
      const core::TypedExprPtr& expr,
      const std::vector<VectorPtr>& inputs,
      const RowVectorPtr& expected) {
    SCOPED_TRACE(expr->toString());
    const auto size = inputs[0]->size();
    assertEqualVectors(expected, evaluate(expr, makeRowVector(inputs)));

    const auto indices = makeIndicesInReverse(size);
    std::vector<VectorPtr> encodedInputs;
    for (const auto& input : inputs) {
      encodedInputs.push_back(wrapInDictionary(indices, size, input));
    }
    assertEqualVectors(
        wrapInDictionary(indices, size, expected),
        evaluate(expr, makeRowVector(encodedInputs)));

    for (vector_size_t row = 0; row < size; ++row) {
      std::vector<VectorPtr> constantInputs;
      for (const auto& input : inputs) {
        constantInputs.push_back(BaseVector::wrapInConstant(3, row, input));
      }
      assertEqualVectors(
          BaseVector::wrapInConstant(3, row, expected),
          evaluate(expr, makeRowVector(constantInputs)));
    }
  }

  void testJsonTuple(
      const std::vector<std::optional<std::string>>& json,
      const std::vector<std::optional<std::string>>& names,
      const RowVectorPtr& expected) {
    testJsonTuple(
        jsonTuple(names, expected->type()),
        {makeNullableFlatVector<std::string>(json)},
        expected);
  }

  // Returns a row of 'numFields' all-NULL VARCHAR fields for each of 'size'
  // rows.
  RowVectorPtr makeNullFields(size_t numFields, vector_size_t size) {
    std::vector<VectorPtr> fields;
    for (size_t i = 0; i < numFields; ++i) {
      fields.push_back(makeNullConstant(TypeKind::VARCHAR, size));
    }
    return makeRowVector(fields);
  }
};

TEST_F(JsonTupleTest, basic) {
  testJsonTuple(
      {
          R"({"a":1,"b":"x","c":true,"d":{"e" : [1, null]}})",
          R"({"b":"y"})",
          std::nullopt,
      },
      {"a", "b", "c", "d", "e"},
      makeRowVector({
          makeNullableFlatVector<std::string>(
              {"1", std::nullopt, std::nullopt}),
          makeNullableFlatVector<std::string>({"x", "y", std::nullopt}),
          makeNullableFlatVector<std::string>(
              {"true", std::nullopt, std::nullopt}),
          makeNullableFlatVector<std::string>(
              {R"({"e":[1,null]})", std::nullopt, std::nullopt}),
          makeNullConstant(TypeKind::VARCHAR, 3),
      }));
}

TEST_F(JsonTupleTest, dictionaryNulls) {
  // A NULL added by a dictionary gives a row of NULL fields, not a NULL row.
  auto json = makeFlatVector<std::string>({R"({"a":1})", R"({"a":2})"});
  auto data = makeRowVector({BaseVector::wrapInDictionary(
      makeNulls(3, [](auto row) { return row == 1; }),
      makeIndices({0, 1, 0}),
      3,
      json)});
  assertEqualVectors(
      makeRowVector({
          makeNullableFlatVector<std::string>({"1", std::nullopt, "1"}),
      }),
      evaluate(jsonTuple({"a"}, ROW("c0", VARCHAR())), data));
}

TEST_F(JsonTupleTest, literalNames) {
  // Names are not JSON paths, so a leading space, an empty name, '*' and '$.a'
  // each match only the field with exactly that name.
  testJsonTuple(
      {R"({"":"empty"," a":"space","a":"decoy","*":"star","$.a":"path"})"},
      {"", " a", "*", "$.a"},
      makeRowVector({
          makeFlatVector<std::string>({"empty"}),
          makeFlatVector<std::string>({"space"}),
          makeFlatVector<std::string>({"star"}),
          makeFlatVector<std::string>({"path"}),
      }));
}

TEST_F(JsonTupleTest, strings) {
  testJsonTuple(
      {R"({"a":"x\"y\u00e9\n"})", "{'a':'b'}", R"({"a\u0062":"c"})"},
      {"a", "ab"},
      makeRowVector({
          makeNullableFlatVector<std::string>(
              {"x\"y\u00e9\n", "b", std::nullopt}),
          makeNullableFlatVector<std::string>(
              {std::nullopt, std::nullopt, "c"}),
      }));
}

TEST_F(JsonTupleTest, repeatedNames) {
  // A repeated requested name fills every matching field, and a repeated JSON
  // field keeps its last non-null value.
  testJsonTuple(
      {R"({"a":1,"a":2})", R"({"a":1,"a":null})", R"({"a":null})"},
      {"a", "a"},
      makeRowVector({
          makeNullableFlatVector<std::string>({"2", "1", std::nullopt}),
          makeNullableFlatVector<std::string>({"2", "1", std::nullopt}),
      }));
}

TEST_F(JsonTupleTest, nullNames) {
  testJsonTuple(
      {R"({"a":1,"null":2})"},
      {"a", std::nullopt},
      makeRowVector({
          makeFlatVector<std::string>({"1"}),
          makeNullConstant(TypeKind::VARCHAR, 1),
      }));
}

TEST_F(JsonTupleTest, rowVaryingNames) {
  auto json = makeFlatVector<std::string>(
      {R"({"a":1,"b":2})", R"({"a":1,"b":2})", R"({"a":1,"b":2})"});
  auto names = makeNullableFlatVector<std::string>({"a", "b", std::nullopt});
  auto expected = makeRowVector({
      makeNullableFlatVector<std::string>({"1", "2", std::nullopt}),
  });
  testJsonTuple(
      std::make_shared<core::CallTypedExpr>(
          expected->type(),
          std::vector<core::TypedExprPtr>{
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c0"),
              std::make_shared<core::FieldAccessTypedExpr>(VARCHAR(), "c1"),
          },
          "json_tuple"),
      {json, names},
      expected);
}

TEST_F(JsonTupleTest, malformed) {
  // Spark returns NULL for every field unless the root value is a well-formed
  // object, even if a requested field precedes the error.
  const std::vector<std::optional<std::string>> json{
      "",
      "1",
      R"("a")",
      "[1]",
      "{",
      R"({"a":1)",
      R"({"a":1,"b":01})",
      R"({"a":1,"b":"\q"})",
      R"({"a":1,"b":[1}})",
  };
  testJsonTuple(json, {"a"}, makeNullFields(1, json.size()));
}

TEST_F(JsonTupleTest, textAfterObject) {
  // Spark stops reading at the end of the root object.
  testJsonTuple(
      {R"({"a":1} x)", R"({"a":1} "\q")"},
      {"a"},
      makeRowVector({makeFlatVector<std::string>({"1", "1"})}));
}

TEST_F(JsonTupleTest, invalidSignature) {
  auto data = makeRowVector({makeFlatVector<std::string>({"{}"})});
  VELOX_ASSERT_THROW(
      evaluate(jsonTuple({}, ROW({}, {})), data),
      "json_tuple must have at least two arguments.");
  VELOX_ASSERT_THROW(
      evaluate(jsonTuple({"a", "b"}, ROW("c0", VARCHAR())), data),
      "json_tuple must return one field per name: ROW<c0:VARCHAR>");
  VELOX_ASSERT_THROW(
      evaluate(jsonTuple({"a"}, ROW("c0", BIGINT())), data),
      "json_tuple fields must be VARCHAR: ROW<c0:BIGINT>");
  VELOX_ASSERT_THROW(
      evaluate(jsonTuple({"a"}, VARCHAR()), data),
      "json_tuple must return a ROW: VARCHAR");
}

} // namespace
} // namespace facebook::velox::functions::sparksql::test
