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

#include "velox/experimental/fb_dpp/SequenceBlob.h"

#include "velox/common/base/Exceptions.h"
#include "velox/dwio/nimble/common/SchemaReader.h"
#include "velox/dwio/nimble/common/SchemaUtils.h"
#include "velox/experimental/wave/dwio/nimble/NimbleBlobDecoder.h"
#include "velox/type/Subfield.h"

namespace facebook::velox::fb_dpp {

SequenceBlobSchema::SequenceBlobSchema(
    const RowTypePtr& valueType,
    const std::vector<std::string>& projected) {
  std::vector<common::Subfield> subfields;
  subfields.reserve(projected.size());
  for (const auto& name : projected) {
    subfields.emplace_back(name);
  }
  nimble::ColumnEncodings encodings;
  for (auto i = 0; i < valueType->size(); ++i) {
    if (valueType->childAt(i)->isMap()) {
      encodings.flatMapColumns.insert(valueType->nameOf(i));
    }
  }
  const auto schema =
      nimble::buildProjectedNimbleType(*valueType, subfields, encodings);
  VELOX_CHECK(schema->isRow());
  const auto& root = schema->asRow();
  for (auto column = 0; column < root.childrenCount(); ++column) {
    const auto& child = root.childAt(column);
    if (!child->isFlatMap()) {
      continue;
    }
    const auto& map = child->asFlatMap();
    for (auto key = 0; key < map.childrenCount(); ++key) {
      const auto& array = map.childAt(key)->asArray();
      const auto& elements = array.elements()->asScalar();
      const auto kind = elements.scalarDescriptor().scalarKind();
      VELOX_CHECK(
          kind == nimble::ScalarKind::Int32 ||
              kind == nimble::ScalarKind::Int64,
          "Sequence Storage traits must be INTEGER or BIGINT: {}",
          map.nameAt(key));
      TraitStreams streams{
          .lengths = static_cast<int32_t>(array.lengthsDescriptor().offset()),
          .elements =
              static_cast<int32_t>(elements.scalarDescriptor().offset()),
          .kind = kind == nimble::ScalarKind::Int32 ? TypeKind::INTEGER
                                                    : TypeKind::BIGINT};
      traits_[fmt::format("{}[\"{}\"]", root.nameAt(column), map.nameAt(key))] =
          streams;
    }
  }
}

const SequenceBlobSchema::TraitStreams& SequenceBlobSchema::streams(
    const std::string& subfield) const {
  auto it = traits_.find(subfield);
  VELOX_USER_CHECK(
      it != traits_.end(),
      "Trait is not in the projection of the Sequence Storage values: {}",
      subfield);
  return it->second;
}

void parseSequenceWindow(
    std::string_view value,
    nimble::serde::StreamDataParser& parser,
    std::vector<std::string_view>& streams) {
  VELOX_USER_CHECK(!value.empty(), "Empty Sequence Storage value");
  VELOX_USER_CHECK_EQ(
      static_cast<uint8_t>(value[0]),
      kSequenceStorageNimbleHeader,
      "Sequence Storage value must be uncompressed Nimble");
  const auto numRows =
      wave::splitSerializedStreams(value.substr(1), parser, streams);
  VELOX_USER_CHECK_EQ(numRows, 1, "Sequence Storage value must have one row");
}

} // namespace facebook::velox::fb_dpp
