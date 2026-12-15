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

#pragma once

#include <memory>
#include <string>
#include <vector>

#include <folly/container/F14Map.h>

#include "velox/connectors/Connector.h"

namespace facebook::velox::fb_dpp {

/// Sequence Storage values by lookup key, pre-loaded for a mock of the
/// Sequence Storage index lookup. Each key has the windows of each sequence:
/// one list of Nimble serializer values per column, newest first.
class SequenceBlobStore {
 public:
  /// 'columns' names the sequences, e.g. one column per Sequence Storage use
  /// case.
  explicit SequenceBlobStore(std::vector<std::string> columns)
      : columns_(std::move(columns)) {}

  const std::vector<std::string>& columns() const {
    return columns_;
  }

  /// Sets the windows of 'key' in column 'column'.
  void add(int64_t key, int32_t column, std::vector<std::string> windows);

  /// Returns the windows of 'key' in each column, nullptr if 'key' has none.
  const std::vector<std::vector<std::string>>* find(int64_t key) const;

 private:
  const std::vector<std::string> columns_;
  folly::F14FastMap<int64_t, std::vector<std::vector<std::string>>> values_;
};

/// Table handle of a SequenceBlobStore. The table has the BIGINT key column
/// 'keyColumn' and one ARRAY(VARBINARY) column per column of the store.
class MockSequenceIndexTableHandle : public connector::ConnectorTableHandle {
 public:
  MockSequenceIndexTableHandle(
      std::string connectorId,
      std::shared_ptr<const SequenceBlobStore> store,
      std::string keyColumn)
      : ConnectorTableHandle(std::move(connectorId)),
        store_(std::move(store)),
        keyColumn_(std::move(keyColumn)) {}

  const std::string& name() const override;

  std::string toString() const override;

  bool supportsIndexLookup() const override {
    return true;
  }

  const std::shared_ptr<const SequenceBlobStore>& store() const {
    return store_;
  }

  const std::string& keyColumn() const {
    return keyColumn_;
  }

 private:
  const std::shared_ptr<const SequenceBlobStore> store_;
  const std::string keyColumn_;
};

/// Column handle of a MockSequenceIndexTableHandle column.
class MockSequenceIndexColumnHandle : public connector::ColumnHandle {
 public:
  explicit MockSequenceIndexColumnHandle(std::string name)
      : name_(std::move(name)) {}

  const std::string& name() const override {
    return name_;
  }

 private:
  const std::string name_;
};

/// A connector whose index source looks up the first input column, a BIGINT
/// key, in the SequenceBlobStore of the table handle. A key without values
/// has no match. The values in the result point into the store, which the
/// result vectors keep alive.
class MockSequenceIndexConnector : public connector::Connector {
 public:
  explicit MockSequenceIndexConnector(const std::string& id) : Connector(id) {}

  bool supportsIndexLookup() const override {
    return true;
  }

  std::unique_ptr<connector::DataSource> createDataSource(
      const RowTypePtr& outputType,
      const connector::ConnectorTableHandlePtr& tableHandle,
      const connector::ColumnHandleMap& columnHandles,
      connector::ConnectorQueryCtx* connectorQueryCtx) override;

  std::shared_ptr<connector::IndexSource> createIndexSource(
      const RowTypePtr& inputType,
      const std::vector<std::shared_ptr<core::IndexLookupCondition>>&
          joinConditions,
      const RowTypePtr& outputType,
      const connector::ConnectorTableHandlePtr& tableHandle,
      const connector::ColumnHandleMap& columnHandles,
      connector::ConnectorQueryCtx* connectorQueryCtx) override;

  std::unique_ptr<connector::DataSink> createDataSink(
      RowTypePtr inputType,
      connector::ConnectorInsertTableHandlePtr connectorInsertTableHandle,
      connector::ConnectorQueryCtx* connectorQueryCtx,
      connector::CommitStrategy commitStrategy) override;
};

} // namespace facebook::velox::fb_dpp
