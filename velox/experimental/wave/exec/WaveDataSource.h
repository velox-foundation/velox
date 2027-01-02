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

#include <functional>
#include <optional>

#include <folly/container/F14Set.h>

#include "velox/common/time/Timer.h"
#include "velox/connectors/Connector.h"
#include "velox/exec/Task.h"
#include "velox/experimental/wave/exec/WaveOperator.h"
#include "velox/expression/Expr.h"

namespace facebook::velox::wave {

struct DelayedLoads;
class SharedScanState;
class WaveSplitReader;

/// A delegate produced by a regular Velox connector::DataSource for reading its
/// particular file format on GPU. Same methods, except that Wave schedule() and
/// related are exposed instead of an iterator model.
/// How Wave applies the post processor of a scan column
/// (connector::FileColumnHandle::postProcessor()), a host function on Velox
/// vectors, to columns that stay on the device.
enum class ColumnTransform {
  /// No post processor.
  kNone,
  /// Replaces the nulls of the fields of a struct column, and its null rows,
  /// by the defaults of their types: 0 or false, an empty array or map.
  kPadNullsToDefault,
};

/// Returns the ColumnTransform of a column handle with a post processor, or
/// nullopt if the post processor is not known.
using ColumnTransformResolver = std::function<std::optional<ColumnTransform>(
    const connector::ColumnHandle&)>;

/// Sets the resolver of the post processors of scan columns, e.g. one that
/// knows the null padding of the feature maps of a query engine.
void registerColumnTransformResolver(ColumnTransformResolver resolver);

/// Returns the ColumnTransform of 'handle': kNone if it has no post
/// processor, nullopt if the registered resolver does not know its post
/// processor. A scan with an unknown post processor does not run on Wave.
std::optional<ColumnTransform> columnTransform(
    const connector::ColumnHandle& handle);

/// True if Wave can apply 'transform' to a scan column of 'type'. A scan with
/// a column where it cannot does not run on Wave.
bool isTransformSupported(ColumnTransform transform, const Type& type);

class WaveDataSource : public std::enable_shared_from_this<WaveDataSource> {
 public:
  virtual ~WaveDataSource() = default;

  /// Sets the operand ids of the subfields that are projected out and the
  /// state shared with the data sources of the other drivers of the scan.
  /// 'loads' are the columns to read after later filters, nullptr if none.
  void setOutputOperands(
      const DefinesMap& defines,
      std::shared_ptr<SharedScanState> sharedState,
      std::shared_ptr<const DelayedLoads> loads) {
    defines_ = &defines;
    sharedState_ = std::move(sharedState);
    loads_ = std::move(loads);
  }

  virtual void addDynamicFilter(
      column_index_t outputChannel,
      const std::shared_ptr<common::Filter>& filter) = 0;

  virtual void addSplit(std::shared_ptr<connector::ConnectorSplit> split) = 0;

  virtual int32_t canAdvance(WaveStream& stream) = 0;

  virtual void schedule(WaveStream& stream, int32_t maxRows = 0) = 0;

  virtual bool isFinished() = 0;

  virtual std::shared_ptr<WaveSplitReader> splitReader() = 0;

  virtual uint64_t getCompletedBytes() = 0;

  virtual uint64_t getCompletedRows() = 0;

  virtual std::unordered_map<std::string, RuntimeMetric> getRuntimeStats() = 0;

  virtual void setFromDataSource(std::shared_ptr<WaveDataSource> source) {
    VELOX_UNSUPPORTED();
  }

  /// Sets the top level columns whose nulls are padded to the default of
  /// their type. Call before addSplit().
  virtual void setPadNullColumns(
      const folly::F14FastSet<std::string>& /*columns*/) {
    VELOX_UNSUPPORTED();
  }

 protected:
  const DefinesMap* defines_{nullptr};
  std::shared_ptr<SharedScanState> sharedState_;
  std::shared_ptr<const DelayedLoads> loads_;
};

} // namespace facebook::velox::wave
