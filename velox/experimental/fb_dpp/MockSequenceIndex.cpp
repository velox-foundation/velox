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

#include "velox/experimental/fb_dpp/MockSequenceIndex.h"

#include <fmt/format.h>

#include "velox/buffer/Buffer.h"
#include "velox/core/PlanNode.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/DecodedVector.h"
#include "velox/vector/FlatVector.h"

namespace facebook::velox::fb_dpp {

void SequenceBlobStore::add(
    int64_t key,
    int32_t column,
    std::vector<std::string> windows) {
  VELOX_CHECK_LT(column, columns_.size());
  auto& entry = values_[key];
  entry.resize(columns_.size());
  entry[column] = std::move(windows);
}

const std::vector<std::vector<std::string>>* SequenceBlobStore::find(
    int64_t key) const {
  auto it = values_.find(key);
  return it == values_.end() ? nullptr : &it->second;
}

const std::string& MockSequenceIndexTableHandle::name() const {
  static const std::string kName{"MockSequenceIndexTableHandle"};
  return kName;
}

std::string MockSequenceIndexTableHandle::toString() const {
  return fmt::format(
      "MockSequenceIndexTableHandle: {} columns", store_->columns().size());
}

namespace {

// Output column position of the key column of the table.
constexpr int32_t kKeyColumn = -1;

// Keeps the store alive while a vector references its values.
struct StoreReleaser {
  void addRef() const {}
  void release() const {}
  std::shared_ptr<const SequenceBlobStore> store;
};

class MockSequenceIndexSource
    : public connector::IndexSource,
      public std::enable_shared_from_this<MockSequenceIndexSource> {
 public:
  MockSequenceIndexSource(
      RowTypePtr outputType,
      std::shared_ptr<const SequenceBlobStore> store,
      std::vector<int32_t> storeColumns,
      memory::MemoryPool* pool)
      : outputType_(std::move(outputType)),
        store_(std::move(store)),
        storeColumns_(std::move(storeColumns)),
        pool_(pool) {}

  std::shared_ptr<ResultIterator> lookup(const Request& request) override {
    return std::make_shared<Iterator>(shared_from_this(), request.input);
  }

  std::unordered_map<std::string, RuntimeMetric> runtimeStats() override {
    return {};
  }

 private:
  // Returns the matches of the input rows [begin, ...) as one result of at
  // most 'maxRows' rows, and sets 'begin' past the input rows covered.
  std::unique_ptr<Result> lookupRows(
      const RowVectorPtr& input,
      vector_size_t& begin,
      vector_size_t maxRows) {
    const auto numInput = input->size();
    SelectivityVector allRows(numInput);
    DecodedVector keys(*input->childAt(0), allRows);
    std::vector<vector_size_t> hits;
    std::vector<const std::vector<std::vector<std::string>>*> matches;
    for (; begin < numInput && hits.size() < maxRows; ++begin) {
      if (keys.isNullAt(begin)) {
        continue;
      }
      if (const auto* entry = store_->find(keys.valueAt<int64_t>(begin))) {
        hits.push_back(begin);
        matches.push_back(entry);
      }
    }
    const auto numHits = static_cast<vector_size_t>(hits.size());
    auto inputHits = allocateIndices(numHits, pool_);
    std::copy(hits.begin(), hits.end(), inputHits->asMutable<vector_size_t>());
    std::vector<VectorPtr> children;
    for (auto column : storeColumns_) {
      if (column == kKeyColumn) {
        auto keyValues =
            BaseVector::create<FlatVector<int64_t>>(BIGINT(), numHits, pool_);
        for (auto i = 0; i < numHits; ++i) {
          keyValues->set(i, keys.valueAt<int64_t>(hits[i]));
        }
        children.push_back(std::move(keyValues));
      } else {
        children.push_back(makeColumn(matches, column));
      }
    }
    auto output = std::make_shared<RowVector>(
        pool_, outputType_, nullptr, numHits, std::move(children));
    return std::make_unique<Result>(std::move(inputHits), std::move(output));
  }

  // Returns an ARRAY(VARBINARY) of the windows of 'column' of each match. The
  // strings point into the store.
  VectorPtr makeColumn(
      const std::vector<const std::vector<std::vector<std::string>>*>& matches,
      int32_t column) const {
    const auto numRows = static_cast<vector_size_t>(matches.size());
    auto offsets = allocateOffsets(numRows, pool_);
    auto sizes = allocateSizes(numRows, pool_);
    auto* rawOffsets = offsets->asMutable<vector_size_t>();
    auto* rawSizes = sizes->asMutable<vector_size_t>();
    vector_size_t numElements = 0;
    for (auto row = 0; row < numRows; ++row) {
      rawOffsets[row] = numElements;
      rawSizes[row] = (*matches[row])[column].size();
      numElements += rawSizes[row];
    }
    auto elements = BaseVector::create<FlatVector<StringView>>(
        VARBINARY(), numElements, pool_);
    for (auto row = 0; row < numRows; ++row) {
      const auto& windows = (*matches[row])[column];
      for (auto i = 0; i < windows.size(); ++i) {
        const StringView window(windows[i].data(), windows[i].size());
        if (!window.isInline()) {
          elements->addStringBuffer(
              BufferView<StoreReleaser>::create(
                  reinterpret_cast<const uint8_t*>(window.data()),
                  window.size(),
                  StoreReleaser{store_}));
        }
        elements->setNoCopy(rawOffsets[row] + i, window);
      }
    }
    return std::make_shared<ArrayVector>(
        pool_,
        ARRAY(VARBINARY()),
        nullptr,
        numRows,
        std::move(offsets),
        std::move(sizes),
        std::move(elements));
  }

  class Iterator : public ResultIterator {
   public:
    Iterator(
        std::shared_ptr<MockSequenceIndexSource> source,
        RowVectorPtr input)
        : source_(std::move(source)), input_(std::move(input)) {}

    bool hasNext() override {
      return next_ < input_->size();
    }

    std::optional<std::unique_ptr<Result>> next(
        vector_size_t size,
        ContinueFuture& /*future*/) override {
      if (!hasNext()) {
        return nullptr;
      }
      return source_->lookupRows(input_, next_, size);
    }

   private:
    const std::shared_ptr<MockSequenceIndexSource> source_;
    const RowVectorPtr input_;
    vector_size_t next_{0};
  };

  const RowTypePtr outputType_;
  const std::shared_ptr<const SequenceBlobStore> store_;
  // Store column of each output column, kKeyColumn for the key.
  const std::vector<int32_t> storeColumns_;
  memory::MemoryPool* const pool_;
};

} // namespace

std::unique_ptr<connector::DataSource>
MockSequenceIndexConnector::createDataSource(
    const RowTypePtr& /*outputType*/,
    const connector::ConnectorTableHandlePtr& /*tableHandle*/,
    const connector::ColumnHandleMap& /*columnHandles*/,
    connector::ConnectorQueryCtx* /*connectorQueryCtx*/) {
  VELOX_UNSUPPORTED("The mock Sequence Storage index only supports lookups");
}

std::shared_ptr<connector::IndexSource>
MockSequenceIndexConnector::createIndexSource(
    const RowTypePtr& inputType,
    const std::vector<std::shared_ptr<core::IndexLookupCondition>>&
        joinConditions,
    const RowTypePtr& outputType,
    const connector::ConnectorTableHandlePtr& tableHandle,
    const connector::ColumnHandleMap& columnHandles,
    connector::ConnectorQueryCtx* connectorQueryCtx) {
  VELOX_USER_CHECK_EQ(
      joinConditions.size(),
      1,
      "The mock Sequence Storage index supports one equal join key");
  auto equal = std::dynamic_pointer_cast<core::EqualIndexLookupCondition>(
      joinConditions[0]);
  VELOX_USER_CHECK(
      equal != nullptr && !equal->isFilter(),
      "The mock Sequence Storage index supports one equal join key");
  VELOX_USER_CHECK_GE(inputType->size(), 1);
  VELOX_USER_CHECK(
      inputType->childAt(0)->isBigint(),
      "The mock Sequence Storage index key must be BIGINT");
  auto handle = std::dynamic_pointer_cast<const MockSequenceIndexTableHandle>(
      tableHandle);
  VELOX_CHECK_NOT_NULL(handle);
  const auto& columns = handle->store()->columns();
  std::vector<int32_t> storeColumns;
  for (const auto& name : outputType->names()) {
    auto it = columnHandles.find(name);
    VELOX_USER_CHECK(it != columnHandles.end(), "No column handle: {}", name);
    if (it->second->name() == handle->keyColumn()) {
      storeColumns.push_back(kKeyColumn);
      continue;
    }
    auto column = std::find(columns.begin(), columns.end(), it->second->name());
    VELOX_USER_CHECK(
        column != columns.end(),
        "Not a column of the Sequence Storage store: {}",
        it->second->name());
    storeColumns.push_back(static_cast<int32_t>(column - columns.begin()));
  }
  return std::make_shared<MockSequenceIndexSource>(
      outputType,
      handle->store(),
      std::move(storeColumns),
      connectorQueryCtx->memoryPool());
}

std::unique_ptr<connector::DataSink> MockSequenceIndexConnector::createDataSink(
    RowTypePtr /*inputType*/,
    connector::ConnectorInsertTableHandlePtr /*connectorInsertTableHandle*/,
    connector::ConnectorQueryCtx* /*connectorQueryCtx*/,
    connector::CommitStrategy /*commitStrategy*/) {
  VELOX_UNSUPPORTED("The mock Sequence Storage index is read only");
}

} // namespace facebook::velox::fb_dpp
