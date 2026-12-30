/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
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

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "velox/dwio/nimble/common/SchemaTypes.h"

namespace facebook::nimble {
namespace {

TEST(SchemaTypesTest, schemaNodeEquality) {
  const std::vector<std::pair<std::string, std::string>> attributes{
      {"key", "value"}};
  const SchemaNode node{
      Kind::Scalar,
      /*offset=*/1,
      ScalarKind::Int64,
      "a",
      /*childrenCount=*/0,
      attributes};
  EXPECT_EQ(
      node,
      (SchemaNode{Kind::Scalar, 1, ScalarKind::Int64, "a", 0, attributes}));

  // Every field takes part, including the stream offset.
  EXPECT_NE(
      node, (SchemaNode{Kind::Row, 1, ScalarKind::Int64, "a", 0, attributes}));
  EXPECT_NE(
      node,
      (SchemaNode{Kind::Scalar, 2, ScalarKind::Int64, "a", 0, attributes}));
  EXPECT_NE(
      node,
      (SchemaNode{Kind::Scalar, 1, ScalarKind::Int32, "a", 0, attributes}));
  EXPECT_NE(
      node,
      (SchemaNode{
          Kind::Scalar, 1, ScalarKind::Int64, std::nullopt, 0, attributes}));
  EXPECT_NE(
      node,
      (SchemaNode{Kind::Scalar, 1, ScalarKind::Int64, "a", 1, attributes}));
  EXPECT_NE(node, (SchemaNode{Kind::Scalar, 1, ScalarKind::Int64, "a", 0, {}}));
}

} // namespace
} // namespace facebook::nimble
