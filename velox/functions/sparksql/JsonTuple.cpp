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
#include "velox/functions/sparksql/JsonTuple.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "velox/expression/DecodedArgs.h"
#include "velox/expression/EvalCtx.h"
#include "velox/expression/StringWriter.h"
#include "velox/expression/VectorWriters.h"
#include "velox/functions/prestosql/json/SIMDJsonUtil.h"
#include "velox/functions/sparksql/GetJsonObject.h"

namespace facebook::velox::functions::sparksql {
namespace {

bool isHexDigit(char character) {
  return (character >= '0' && character <= '9') ||
      (character >= 'a' && character <= 'f') ||
      (character >= 'A' && character <= 'F');
}

// Returns whether every backslash in 'json' starts an escape that Spark's
// Jackson parser accepts. simdjson checks escapes only in the strings it
// unescapes, while Jackson rejects an invalid escape in any skipped value.
bool hasValidEscapes(std::string_view json) {
  for (auto position = json.find('\\'); position != std::string_view::npos;
       position = json.find('\\', position)) {
    if (position + 1 == json.size()) {
      return false;
    }
    switch (json[position + 1]) {
      case '"':
      case '\\':
      case '/':
      case 'b':
      case 'f':
      case 'n':
      case 'r':
      case 't':
        position += 2;
        break;
      case 'u':
        if (position + 6 > json.size()) {
          return false;
        }
        for (auto i = position + 2; i < position + 6; ++i) {
          if (!isHexDigit(json[i])) {
            return false;
          }
        }
        position += 6;
        break;
      default:
        return false;
    }
  }
  return true;
}

bool isName(const std::optional<StringView>& name, std::string_view key) {
  return name.has_value() && std::string_view(*name) == key;
}

// Reads the fields of the root object of 'document', which is known to be
// well formed.
bool findFields(
    simdjson::ondemand::document& document,
    const std::vector<std::optional<StringView>>& names,
    std::vector<std::optional<std::string_view>>& values) {
  simdjson::ondemand::object object;
  if (document.get_object().get(object)) {
    return false;
  }
  for (auto field : object) {
    // Jackson keeps a lone surrogate escape in a name, so it must not make
    // the document malformed.
    std::string_view key;
    if (field.unescaped_key(/*allow_replacement=*/true).get(key)) {
      return false;
    }
    bool requested{false};
    for (const auto& name : names) {
      requested |= isName(name, key);
    }
    if (!requested) {
      continue;
    }

    simdjson::ondemand::value value;
    simdjson::ondemand::json_type type;
    if (field.value().get(value) || value.type().get(type)) {
      return false;
    }
    // A null value does not replace an earlier value of a repeated name.
    if (type == simdjson::ondemand::json_type::null) {
      continue;
    }
    std::string_view rawValue;
    if (type == simdjson::ondemand::json_type::object ||
        type == simdjson::ondemand::json_type::array) {
      if (value.raw_json().get(rawValue)) {
        return false;
      }
    } else {
      rawValue = value.raw_json_token();
    }
    for (size_t i = 0; i < names.size(); ++i) {
      if (isName(names[i], key)) {
        values[i] = rawValue;
      }
    }
  }
  return true;
}

// Finds the values of requested top-level fields in a JSON object, reading the
// document as Spark's json_tuple does.
class FieldFinder {
 public:
  // Sets 'values[i]' to the raw JSON of the last non-null top-level field named
  // 'names[i]', or to std::nullopt if there is none. Returns false, leaving
  // 'values' unspecified, if 'json' is not a well-formed object; Spark returns
  // NULL for every field then. The text after the object is not read. The
  // views in 'values' are valid until the next call.
  bool find(
      std::string_view json,
      const std::vector<std::optional<StringView>>& names,
      std::vector<std::optional<std::string_view>>& values) {
    values.assign(names.size(), std::nullopt);
    std::string_view input{json};
    if (!detail::escapeControlCharacters(input, escapedJson_)) {
      return false;
    }
    if (!escapedJson_.empty()) {
      input = escapedJson_;
    }
    if (detail::normalizeSingleQuotedJson(input, normalizedJson_)) {
      input = normalizedJson_;
    }
    const auto paddedJson = toPaddedStringView(input, paddedJson_);
    simdjson::ondemand::document document;
    if (simdjsonParseIncomplete(paddedJson).get(document)) {
      return false;
    }
    try {
      simdjson::ondemand::value root;
      simdjson::ondemand::json_type type;
      if (document.get_value().get(root) || root.type().get(type) ||
          type != simdjson::ondemand::json_type::object ||
          !detail::isValidJsonValue(root)) {
        return false;
      }
      std::string_view rootObject{paddedJson.data(), paddedJson.length()};
      const char* rootObjectEnd{nullptr};
      if (!document.current_location().get(rootObjectEnd)) {
        rootObject = rootObject.substr(0, rootObjectEnd - paddedJson.data());
      }
      if (!hasValidEscapes(rootObject)) {
        return false;
      }
      document.rewind();
      return findFields(document, names, values);
    } catch (simdjson::simdjson_error&) {
      return false;
    }
  }

 private:
  std::string escapedJson_;
  std::string normalizedJson_;
  std::string paddedJson_;
};

class JsonTupleFunction final : public exec::VectorFunction {
 public:
  void apply(
      const SelectivityVector& rows,
      std::vector<VectorPtr>& args,
      const TypePtr& outputType,
      exec::EvalCtx& context,
      VectorPtr& result) const final {
    const auto numFields = outputType->size();
    std::vector<VectorPtr> fields;
    std::vector<FlatVector<StringView>*> flatFields;
    fields.reserve(numFields);
    flatFields.reserve(numFields);
    for (size_t i = 0; i < numFields; ++i) {
      auto field = BaseVector::create<FlatVector<StringView>>(
          VARCHAR(), rows.end(), context.pool());
      flatFields.push_back(field.get());
      fields.push_back(std::move(field));
    }

    exec::DecodedArgs decodedArgs(rows, args, context);
    const auto* json = decodedArgs.at(0);
    FieldFinder fieldFinder;
    // Spark writes a field value as get_json_object writes the root value.
    static const StringView kRootPath{"$"};
    GetJsonObjectFunction<exec::VectorExec> valueWriter;
    valueWriter.initialize(
        {},
        context.execCtx()->queryCtx()->queryConfig(),
        /*json=*/nullptr,
        &kRootPath);
    std::vector<std::optional<StringView>> names(numFields);
    std::vector<std::optional<std::string_view>> values;

    context.applyToSelectedNoThrow(rows, [&](auto row) {
      for (auto* field : flatFields) {
        field->setNull(row, true);
      }
      if (json->isNullAt(row)) {
        return;
      }
      for (size_t i = 0; i < numFields; ++i) {
        const auto* name = decodedArgs.at(i + 1);
        names[i] = name->isNullAt(row)
            ? std::nullopt
            : std::optional<StringView>(name->valueAt<StringView>(row));
      }
      const auto jsonValue = json->valueAt<StringView>(row);
      if (!fieldFinder.find(jsonValue, names, values)) {
        return;
      }
      for (size_t i = 0; i < numFields; ++i) {
        if (!values[i].has_value()) {
          continue;
        }
        exec::StringWriter writer(flatFields[i], row);
        if (valueWriter.call(writer, StringView(*values[i]), kRootPath)) {
          writer.finalize();
        }
      }
    });

    auto localResult = std::make_shared<RowVector>(
        context.pool(), outputType, nullptr, rows.end(), std::move(fields));
    context.moveOrCopyResult(localResult, rows, result);
  }
};

} // namespace

TypePtr JsonTupleCallToSpecialForm::resolveType(
    const std::vector<TypePtr>& /*argTypes*/) {
  VELOX_FAIL("json_tuple does not support type resolution.");
}

exec::ExprPtr JsonTupleCallToSpecialForm::constructSpecialForm(
    const TypePtr& type,
    std::vector<exec::ExprPtr>&& args,
    bool trackCpuUsage,
    const core::QueryConfig& /*config*/) {
  VELOX_USER_CHECK_GE(
      args.size(), 2, "json_tuple must have at least two arguments.");
  for (const auto& arg : args) {
    VELOX_USER_CHECK(
        arg->type()->isVarchar(),
        "json_tuple arguments must be VARCHAR: {}",
        arg->type()->toString());
  }
  VELOX_USER_CHECK(
      type->isRow(), "json_tuple must return a ROW: {}", type->toString());
  VELOX_USER_CHECK_EQ(
      type->size(),
      args.size() - 1,
      "json_tuple must return one field per name: {}",
      type->toString());
  for (const auto& child : type->asRow().children()) {
    VELOX_USER_CHECK(
        child->isVarchar(),
        "json_tuple fields must be VARCHAR: {}",
        type->toString());
  }

  return std::make_shared<exec::Expr>(
      type,
      std::move(args),
      std::make_shared<JsonTupleFunction>(),
      metadata(),
      kJsonTuple,
      trackCpuUsage);
}

exec::VectorFunctionMetadata JsonTupleCallToSpecialForm::metadata() const {
  return exec::VectorFunctionMetadataBuilder()
      .defaultNullBehavior(false)
      .build();
}

} // namespace facebook::velox::functions::sparksql
