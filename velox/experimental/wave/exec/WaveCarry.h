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

#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <deque>

#include "velox/core/PlanNode.h"
#include "velox/experimental/wave/exec/Wave.h"
#include "velox/vector/ComplexVector.h"
#include "velox/vector/LazyVector.h"

namespace facebook::velox::wave {

/// Wave columns can skip a run of Velox operators between two Wave segments.
/// The Velox operators get the row numbers of the first segment's output batch
/// in the column kWaveRowNumber and pass them through like any column, so that
/// their output says which input row each output row comes from, whether they
/// keep, drop or repeat rows. The second segment takes the skipped ('carried')
/// columns from the first segment's output through these row numbers, so the
/// carried data stays where Wave left it, in device memory.

/// The row number column. BIGINT.
inline constexpr const char* kWaveRowNumber = "$wave_rn";

/// The column that identifies the WaveCarryBridge of the run, see
/// WaveCarryBridge::find(). BIGINT. Present if functions in the run take
/// carried columns as device arguments.
inline constexpr const char* kWaveCarryHandle = "$wave_carry";

/// A function that the Velox operators between two Wave segments call and
/// that can take some of its arguments in device memory. insertWaveCarry()
/// keeps a column of the first segment that only such arguments read in
/// device memory, and gives the function a WaveDeviceArgument in place of the
/// column. An argument that is a row_constructor call gets a
/// WaveDeviceArgument in place of each of its fields that is such a column, so
/// the function must decode the ROW without loading lazy vectors. The
/// WaveDeviceArgument can be under a dictionary. The function
/// must also accept ordinary Velox vectors in these positions, e.g. in plans
/// without a carry.
struct WaveDeviceFunction {
  /// The positions of the arguments that can be WaveDeviceArguments.
  std::vector<int32_t> deviceArguments;
};

void registerWaveDeviceFunction(
    const std::string& name,
    WaveDeviceFunction function);

/// The registration of the function 'name', std::nullopt if none.
std::optional<WaveDeviceFunction> waveDeviceFunction(const std::string& name);

/// An argument of a WaveDeviceFunction that is a column of the first Wave
/// segment, still in device memory. It is a LazyVector: loading it, e.g. by
/// DecodedVector, copies its rows to a host Velox vector. A function that
/// knows it reads the device data through parts() instead.
class WaveDeviceArgument : public LazyVector {
 public:
  using Parts = std::vector<WaveVector::GatherPart>;

  WaveDeviceArgument(
      memory::MemoryPool* pool,
      TypePtr type,
      vector_size_t size,
      std::shared_ptr<const Parts> parts);

  /// Where the rows are: row i of 'this' is row parts()[j].indices[i] of
  /// parts()[j].source for the one part j where it is not kGatherSkip, or a
  /// null if it is kGatherZero. Rows not selected in the call are kGatherSkip
  /// in all parts. The parts can be given to WaveVector::gather().
  const Parts& parts() const {
    return *parts_;
  }

  /// 'vector' if it is an unloaded WaveDeviceArgument, else nullptr.
  static const WaveDeviceArgument* FOLLY_NULLABLE
  from(const BaseVector& vector);

  /// Number of WaveDeviceArguments loaded to host memory in the process. For
  /// tests.
  static int64_t numLoads();

 private:
  // See parts(). Shared with the loader.
  const std::shared_ptr<const Parts> parts_;
};

/// The carry of a host run, registered by insertWaveCarry() under the id of
/// the first node of the run.
struct WaveCarryInfo {
  /// The node where Wave resumes after the run.
  core::PlanNodeId resumeNodeId;

  /// The columns of the last Wave node's output that skip the run.
  std::vector<std::string> carried;

  /// The columns of the last Wave node's output that the run reads only as
  /// device arguments of WaveDeviceFunctions. They stay in device memory and
  /// are not in the run's output.
  std::vector<std::string> deviceOnly;
};

/// Registers 'info' under the id of 'hostStart', the first node of a host run.
/// The registration lasts as long as the node.
void registerWaveCarry(const core::PlanNodePtr& hostStart, WaveCarryInfo info);

/// The carry of the host run that starts at the node 'hostStartId',
/// std::nullopt if none or if the node is gone.
std::optional<WaveCarryInfo> waveCarryInfo(const core::PlanNodeId& hostStartId);

/// Holds the carried columns of the output batches of a WaveDriver for the
/// WaveDriver that resumes after the Velox operators. The columns stay on the
/// device: the first WaveDriver detaches them from its streams. When it
/// continues, it takes them back and its next batch writes the same memory,
/// see WaveStream::returnOutputs(). Columns that are still referenced then
/// keep their memory and are freed with the last reference.
/// Each batch has a sequence number. kWaveRowNumber has the sequence number
/// in its upper 32 bits and the row in the lower, so an output batch of the
/// Velox operators can take rows from any held batch, in any order, also from
/// several batches. The Velox operators are Filters and Projects, which are
/// done with a batch when they ask for the next. So the first WaveDriver drops
/// what is held when it continues.
/// Both WaveDrivers run on the thread of their Driver.
class WaveCarryBridge {
 public:
  /// The carried columns of one batch of the first WaveDriver.
  struct Batch {
    /// The sequence number returned by push().
    int64_t sequence{0};

    /// 1:1 to channels().
    std::vector<WaveStream::TakenOutput> columns;
  };

  /// 'channels' are the carried columns in the first WaveDriver's output.
  explicit WaveCarryBridge(std::vector<column_index_t> channels);

  ~WaveCarryBridge();

  WaveCarryBridge(const WaveCarryBridge&) = delete;
  WaveCarryBridge& operator=(const WaveCarryBridge&) = delete;
  WaveCarryBridge(WaveCarryBridge&&) = delete;
  WaveCarryBridge& operator=(WaveCarryBridge&&) = delete;

  /// Makes 'bridge' found by find() until it is destroyed.
  static void registerBridge(const std::shared_ptr<WaveCarryBridge>& bridge);

  /// The registered bridge with id(), nullptr if it is gone.
  static std::shared_ptr<WaveCarryBridge> find(int64_t id);

  /// Process-unique id, the value of kWaveCarryHandle.
  int64_t id() const {
    return id_;
  }

  const std::vector<column_index_t>& channels() const {
    return channels_;
  }

  int32_t numCarried() const {
    return static_cast<int32_t>(channels_.size());
  }

  /// Adds the carried columns of the next batch, 1:1 to channels(), and returns
  /// its sequence number.
  int64_t push(std::vector<WaveStream::TakenOutput> columns);

  /// The batch with 'sequence'. Fails if it is no longer held.
  const Batch& batch(int64_t sequence) const;

  /// The sequence number of the last batch. Fails if no batch is held.
  int64_t lastSequence() const;

  /// Number of batches held.
  int32_t numHeld() const {
    return static_cast<int32_t>(batches_.size());
  }

  /// Returns all batches and holds none.
  std::deque<Batch> takeBatches() {
    return std::exchange(batches_, {});
  }

  /// Drops all batches.
  void clear() {
    batches_.clear();
  }

  /// Keeps 'owner' alive as long as 'this': the memory of the carried
  /// columns, which the resuming WaveDriver's streams can reference after the
  /// first WaveDriver is gone.
  void keepAlive(std::shared_ptr<void> owner) {
    owner_ = std::move(owner);
  }

  /// Number of batches resumed and how many of them took all carried columns
  /// without a gather. For tests.
  int64_t numBatches{0};
  int64_t numIdentityBatches{0};

  /// Number of carried vectors that the first WaveDriver took back to reuse.
  /// For tests and stats.
  int64_t numReturnedVectors{0};

  /// The largest number of batches held at a time. For tests and stats.
  int64_t maxHeld{0};

 private:
  const std::vector<column_index_t> channels_;
  // See id().
  const int64_t id_;
  // Destroyed after 'batches_', whose memory it owns.
  std::shared_ptr<void> owner_;
  std::deque<Batch> batches_;
  int64_t nextSequence_{0};
};

/// Returns 'plan' with Wave columns carried around its runs of nodes that Wave
/// cannot run, if the plan is a chain of TableScan, Values, Filter and Project
/// nodes, starts with nodes that 'onWave' accepts, and the first run of Filter
/// and Project nodes that 'onWave' rejects is followed by a Project that
/// 'onWave' accepts. Else returns 'plan'. Later runs get a carry up to the
/// first one that has no such Project after it or nothing to carry. A column
/// can be carried around several runs. For each run, the rewritten plan:
///  - a Project before the run passes the columns the run needs and adds
///    kWaveRowNumber = wave_batch_row();
///  - the run passes kWaveRowNumber instead of the carried columns, the
///    columns of the last Wave node that the run only passes through;
///  - columns of the last Wave node that the run reads only as device
///    arguments of WaveDeviceFunctions are dropped like the carried columns.
///    Each such argument becomes
///    wave_carry_column(kWaveCarryHandle, kWaveRowNumber, slot), which makes a
///    WaveDeviceArgument, and the first Project adds
///    kWaveCarryHandle = wave_carry_handle();
///  - a Project after the run makes the run's original output, with the
///    carried columns as typed null constants, plus kWaveRowNumber;
///  - the nodes up to the next run are unchanged.
/// The output type of the plan does not change. The carry is registered for
/// the Wave driver adapter, which replaces the null constants with the
/// carried data. Use the original plan for CPU runs.
core::PlanNodePtr insertWaveCarry(
    const core::PlanNodePtr& plan,
    const std::function<bool(const core::PlanNode&)>& onWave);

/// True if Wave can run 'node': a TableScan, a Values, or a Filter or Project
/// whose expressions Wave supports.
bool isWaveRunnable(const core::PlanNode& node, memory::MemoryPool& pool);

/// Creates the first Wave segment's output with the sequence of its carried
/// batch and the id of its bridge attached for the first host project.
RowVectorPtr makeWaveCarryBatch(
    memory::MemoryPool* pool,
    const RowTypePtr& type,
    vector_size_t numRows,
    std::vector<VectorPtr> children,
    int64_t sequence,
    int64_t bridgeId);

/// Registers wave_batch_row(), which encodes the batch sequence and row number
/// in the upper and lower 32 bits, respectively, and wave_carry_handle(), which
/// returns the id of the bridge.
void registerWaveBatchRow();

} // namespace facebook::velox::wave
