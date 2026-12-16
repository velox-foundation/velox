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

#include "velox/exec/NestedLoopJoinBuild.h"
#include "velox/exec/Operator.h"
#include "velox/exec/OperatorUtils.h"
#include "velox/exec/ProbeOperatorState.h"

namespace facebook::velox::exec {

/// Implements a Nested Loop Join (NLJ) between records from the probe (input_)
/// and build (NestedLoopJoinBridge) sides. It supports inner, left, right and
/// full outer joins, as well as left semi (filter and project) and anti joins.
///
/// This class is generally useful to evaluate non-equi-joins (e.g. "k1 >= k2"),
/// when join conditions may need to be evaluated against a full cross product
/// of the input. It can also implement cross-join semantics if joinCondition is
/// nullptr.
///
/// The output follows the order of the probe side rows (for inner and left
/// joins). All build vectors are materialized upfront (check buildData_), but
/// probe batches are processed one-by-one as a stream.
///
/// If the build side spilled, probe batches are instead buffered into a chunk
/// until memory reservation fails or the probe input ends. The build spill
/// files are then replayed once per chunk, joining each build batch with every
/// probe row in the chunk. Probe-side results (left, full, semi and anti) are
/// emitted after the replay. Output then follows the build batch order within
/// a chunk rather than the probe row order.
///
/// To produce output, the operator processes each probe record from probe
/// input, using the following steps:
///
/// 1. Materialize a cross-product batch across probe and build.
/// 2. Evaluate the join condition.
/// 3. Add key matches to the output.
/// 4. Once all build vectors are processed for a particular probe row, check if
///    a probe mismatch is needed (only for left and full outer joins).
/// 5. Once all probe and build inputs are processed, check if build mismatches
///    are needed (only for right and full outer joins).
/// 6. If so, signal other peer operators; only a single operator instance will
///    collect all build matches at the end, and emit any records that haven't
///    been matched by any of the peers.
///
/// There are three different cases for the generation of cross-product across
/// probe and build (#1 above):
///
/// a) If build side has a single row, simply wrap that row as a constant and
/// produce it along with probe batches.
///
/// b) If build side has a single batch, produce a dictionary wrapped across
/// probe and build rows, covering as many probe rows as allowed by
/// `outputBatchSize_` (maximum record to produce per batch).
///
/// c) If build side has multiple vectors, take one probe row are at a time,
/// wrapping it as a constant, and produce it along with build batches.
///
/// If needed, buid-side copies are done lazily; it first accumulates the ranges
/// to be copied, then performs the copies in batch, column-by-column. It
/// produces at most `outputBatchSize_` records, but it may produce fewer since
/// the output needs to follow the probe vector boundaries.
class NestedLoopJoinProbe : public Operator {
 public:
  NestedLoopJoinProbe(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const core::NestedLoopJoinNode>& joinNode);

  void initialize() override;

  void addInput(RowVectorPtr input) override;

  RowVectorPtr getOutput() override;

  bool needsInput() const override {
    return state_ == ProbeOperatorState::kRunning && input_ == nullptr &&
        !processingProbeChunk_ && !noMoreInput_;
  }

  void noMoreInput() override;

  BlockingReason isBlocked(ContinueFuture* future) override;

  bool isFinished() override {
    return state_ == ProbeOperatorState::kFinish;
  }

  bool canReclaim() const override {
    return false;
  }

  void close() override;

 private:
  // TODO: maybe consolidate initializeFilter routine across operators like
  // HashProbe and MergeJoin.
  void initializeFilter(
      const core::TypedExprPtr& filter,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType);

  // Gets build data from nested loop join bridge. Returns whether the data is
  // ready for use. Nested loop join requires the build side to be complete
  // before it can produce output.
  bool getBuildData(ContinueFuture* future);

  // Buffers spilled-build probe input into the current chunk, and starts
  // processing the chunk once memory reservation fails.
  void addProbeChunkInput(RowVectorPtr input);

  // Checks for enough reservation to flatten 'input' and replay build data.
  bool reserveProbeChunk(const RowVector& input);

  // Starts replaying the build spill files for the buffered probe chunk.
  void startProbeChunk();

  // Produces the next output for the probe chunk while the build side is
  // spilled. Returns nullptr when more probe input is needed, or when the
  // probe side has finished.
  RowVectorPtr getSpilledOutput();

  // Joins the current build batch with the next probe rows of the chunk, and
  // advances the chunk and build cursors.
  RowVectorPtr joinProbeChunk();

  // Evaluates the cross product of 'numProbeRows' chunk rows and
  // 'buildVector', records the matched probe and build rows, and returns the
  // number of matched pairs. Leaves the pairs in probeIndices_ and
  // buildIndices_.
  vector_size_t matchProbeChunkRows(
      vector_size_t numProbeRows,
      const RowVectorPtr& buildVector);

  // Generates dictionary mappings for consecutive probe rows crossed with a
  // build batch. Returns the number of pairs.
  vector_size_t prepareCrossProductIndices(
      vector_size_t firstProbeRow,
      vector_size_t numProbeRows,
      vector_size_t numBuildRows);

  // Emits the probe-side result of chunk batch 'index' after the build replay.
  RowVectorPtr getProbeChunkOutput(size_t index);

  // Releases the processed chunk and finishes the probe side after its input
  // ends.
  void finishProbeChunk();

  // Finishes the operator, or starts emitting build mismatches for right and
  // full joins, once all probe input has been processed.
  void finishProbeSide();

  // Generates output from join matches between probe and build sides, as well
  // as probe mismatches (for left and full outer joins). As much as possible,
  // generates outputs `outputBatchSize_` records at a time, but batches may be
  // smaller in some cases - outputs follow the probe side buffer boundaries.
  RowVectorPtr generateOutput();

  // For non cross-join mode, the `output_` can be reused across multible probe
  // rows. If the input_ has remaining rows and the output_ is not fully filled,
  // it returns false here.
  bool readyToProduceOutput();

  // Fill in joined output to `output_` by matching the current probeRow_ and
  // successive build vectors (using getNextCrossProductBatch()). Stops when
  // either all build vectors were matched for the current probeRow (returns
  // true), or if the output is full (returns false). If it returns false, a
  // valid vector with more than zero records will be available at `output_`; if
  // it returns true, either nullptr or zero records may be placed at `output_`.
  // Also if it returns true, it's the caller's responsiblity to decide when to
  // set `output_` size.
  //
  // Also updates `buildMatched_` if the build records that received a match, so
  // that they can be used to implement right and full outer join semantic once
  // all probe data has been processed.
  bool addToOutput();

  // Advances 'probeRow_' and resets required state information. Returns true
  // if there is not more probe data to be processed in the current `input_`
  // (and hence a new probe input is required). False otherwise.
  bool advanceProbe();

  // Ensures a new batch of records is available at `output_` and ready to
  // receive rows. Batches have space for `outputBatchSize_`.
  void prepareOutput();

  // Evaluates and decodes the join condition for the in-memory probe loop.
  void evaluateJoinFilter(const RowVectorPtr& buildVector);

  // Evaluates the join condition over a prepared cross-product batch.
  void evaluateJoinCondition(const RowVectorPtr& filterInput);

  // Checks if the join condition matched for a particular row.
  bool isJoinConditionMatch(vector_size_t i) const {
    const auto& result = filterEvalCtx_.decodedResult;
    return !result.isNullAt(i) && result.valueAt<bool>(i);
  }

  // Processes a decoded filter batch that corresponds to a single probe row.
  // Returns false if output_ filled up and must be produced immediately.
  bool addSingleProbeRowOutput(const RowVectorPtr& buildVector);

  // Processes a decoded filter batch that corresponds to multiple probe rows.
  // This path is used only for small build-side fast paths where a single
  // build row or build vector can be evaluated against multiple probe rows at
  // once. filterResultRow_ is a linear offset within that decoded batch, while
  // filterProbeRow_ stores the first probe row covered by the batch so that the
  // operator can resume correctly after yielding. Returns false if output_
  // filled up and must be produced immediately.
  bool addMultiProbeRowsOutput(const RowVectorPtr& buildVector);

  // Shared implementation for processing filtered join output.
  // `singleProbeRow` indicates whether the filter result covers one probe
  // row or a batch of probe rows.
  bool addFilteredOutput(const RowVectorPtr& buildVector, bool singleProbeRow);

  // Handles output state for a matched filter row. Returns true if processing
  // should stop immediately, e.g. left semi project found a match for the
  // current probe row.
  bool handleMatchedFilterRow(
      vector_size_t filterResultRow,
      vector_size_t buildRowCount,
      bool singleProbeRow);

  // Skips the remaining build rows for the current probe row after an
  // emit-once match (left semi filter/project) or an anti-join match. Shared
  // by all three probe-only short-circuits.
  void shortCircuitProbeRow(
      vector_size_t filterResultRow,
      vector_size_t buildRowCount,
      bool singleProbeRow);

  // Generates the next batch of a cross product between probe and build. It
  // should be used as the entry point, and will internally delegate to one of
  // the three functions below.
  //
  // Output projections can be specified so that this function can be used to
  // generate both filter input and actual output (in case there is no join
  // filter - cross join).
  RowVectorPtr getNextCrossProductBatch(
      const RowVectorPtr& buildVector,
      const RowTypePtr& outputType,
      const std::vector<IdentityProjection>& probeProjections,
      const std::vector<IdentityProjection>& buildProjections);

  // Generates a cross product batch when there is a single build row (probe
  // batch plus build row as a constant).
  RowVectorPtr genCrossProductSingleBuildRow(
      const RowVectorPtr& buildVector,
      const RowTypePtr& outputType,
      const std::vector<IdentityProjection>& probeProjections,
      const std::vector<IdentityProjection>& buildProjections);

  // Generates a cross product batch when there is a single build vector (probe
  // and build batch wrapped in a dictionary).
  RowVectorPtr genCrossProductSingleBuildVector(
      const RowVectorPtr& buildVector,
      const RowTypePtr& outputType,
      const std::vector<IdentityProjection>& probeProjections,
      const std::vector<IdentityProjection>& buildProjections);

  // As a fallback, process the current probe row to as much build data as
  // possible (probe row as constant, and flat copied data for build records).
  RowVectorPtr genCrossProductMultipleBuildVectors(
      const RowVectorPtr& buildVector,
      const RowTypePtr& outputType,
      const std::vector<IdentityProjection>& probeProjections,
      const std::vector<IdentityProjection>& buildProjections);

  // Add a single record to `output_` based on buildRow from buildVector, and
  // the current probeRow and probe vector (input_). Probe side projections are
  // zero-copy (dictionary indices), and build side projections are marked to be
  // copied using `buildCopyRanges_`; they will be copied later on by
  // `copyBuildValues()`.
  void addOutputRow();

  // Checks if it is required to add a probe mismatch row, does it and return
  // true if needed, else return false. The caller needs to ensure there is
  // available space in `output_` for the new record, which has nulled out build
  // projections.
  bool checkProbeMismatchRow();

  // Add a probe mismatch (only for left/full outer joins). The record is based
  // on the current probeRow and vector (input_) and build projections are null.
  void addProbeMismatchRow();

  // Copies the ranges from buildVector specified by `buildCopyRanges_` to
  // `output_`, one projected column at a time. Clears buildCopyRanges_.
  void copyBuildValues(const RowVectorPtr& buildVector);

  // Called when we are done processing the current probe batch, to signal we
  // are ready for the next one.
  //
  // If this is the last probe batch (and this is a right or full outer join),
  // change the operator state to signal peers.
  void finishProbeInput();

  // When doing right/full joins, all but the last probe operator that finished
  // matching probe-side input will turn into kFinish state.
  // The last finishing operator will gather buildMatched from all the other
  // probe operators to emit output for mismatched build side rows.
  void beginBuildMismatch();

  // If this is the operator producing build mismatches (only after producing
  // all matches and probe mismatches).
  bool processingBuildMismatch() const {
    return state_ == ProbeOperatorState::kRunning && input_ == nullptr &&
        noMoreInput_;
  }

  bool isBuildDataSpilled() const {
    return !buildData_->spillFiles.empty();
  }

  // Returns whether the current probe row, probe chunk or unmatched-build scan
  // has exhausted the build input.
  bool hasProbedAllBuildData() const;

  // Whether processing last batch of build data or processed all build data for
  // the current probe row (based on buildIndex_'s value).
  bool isLastBuildIndex() const {
    return buildIndex_ + 1 >= buildData_->vectors.size();
  }

  // Cross joins are translated into NLJ's without a join conditition.
  bool isCrossJoin() const {
    return joinCondition_ == nullptr && !isProbeOnlyJoin(joinType_);
  }

  // If build has a single vector, we can wrap probe and build batches into
  // dictionaries and produce as many combinations of probe and build rows,
  // until `numOutputRows_` is filled.
  bool isSingleBuildVector() const {
    return buildData_->vectors.size() == 1;
  }

  // If there are no incoming records in the build side.
  bool isBuildSideEmpty() const;

  // If build has a single row, we can simply add it as a constant to probe
  // batches.
  bool isSingleBuildRow() const {
    return isSingleBuildVector() && buildData_->vectors.front()->size() == 1;
  }

  // Check if this is a probe-only join (left semi filter/project, anti) with
  // no join condition. Every probe row then trivially matches a non-empty
  // build side.
  bool isProbeOnlyNoCondition() const {
    return joinCondition_ == nullptr && isProbeOnlyJoin(joinType_);
  }

  // Handles a probe-only join (left semi filter/project, anti) with no join
  // condition.
  void handleProbeOnlyNoCondition();

  // Returns the current in-memory or deserialized build batch.
  const RowVectorPtr& currentBuildVector() const;

  // Advances the batch index and loads the next spilled batch, if needed.
  void advanceBuildVector();

  // Rewinds build input for a new probe chunk or unmatched-build output.
  void resetBuildCursor();

  // Releases replay buffers and resets the batch and file indices.
  void clearBuildCursor();

  // Opens spill files one at a time to bound replay memory and file handles.
  void loadNextSpilledBuildVector();

  // Allocates the current batch's match bitmap on first use.
  SelectivityVector& buildMatched(vector_size_t size);

  // Unions peer matches in the shared file and batch order.
  void mergeBuildMatched(const NestedLoopJoinProbe& peer);

  // Wraps rows of 'data' that are not selected in 'matched' and projects
  // to the output according to 'projections'. 'nullProjections' is used to
  // create null column vectors in output for outer join. 'unmatchedMapping' is
  // the reusable buffer to record the mismatched row numbers for output
  // projections.
  RowVectorPtr getMismatchedOutput(
      const RowVectorPtr& data,
      const SelectivityVector& matched,
      BufferPtr& unmatchedMapping,
      const std::vector<IdentityProjection>& projections,
      const std::vector<IdentityProjection>& nullProjections);

  // TODO: Add state transition check.
  void setState(ProbeOperatorState state) {
    state_ = state;
  }

  const core::JoinType joinType_;

  // Output buffer members.

  // Maximum number of rows in the output batch.
  const vector_size_t outputBatchSize_;

  // The current output batch being populated.
  RowVectorPtr output_;

  // Number of output rows in the current output batch.
  vector_size_t numOutputRows_{0};

  // Dictionary indices for probe columns used to generate cross-product.
  BufferPtr probeIndices_;

  // Dictionary indices for probe columns for output vector.
  BufferPtr probeOutputIndices_;
  vector_size_t* rawProbeOutputIndices_;

  // Dictionary indices for build columns.
  BufferPtr buildIndices_;

  // Join condition expression.

  // May be nullptr for a cross join.
  std::unique_ptr<ExprSet> joinCondition_;

  // Input type for the join condition expression.
  RowTypePtr filterInputType_;

  // Join condition evaluation state that need to persisted across the
  // generation of successive output buffers.
  SelectivityVector filterInputRows_;
  VectorPtr filterOutput_;

  // Reuses decoding and selection buffers across filter batches.
  FilterEvalCtx filterEvalCtx_;

  // Join metadata and state.
  std::shared_ptr<const core::NestedLoopJoinNode> joinNode_;

  ProbeOperatorState state_{ProbeOperatorState::kWaitForBuild};
  ContinueFuture future_{ContinueFuture::makeEmpty()};

  // Probe side state.

  // Probe row being currently processed (related to `input_`).
  vector_size_t probeRow_{0};

  // How many probe rows are being processed by the current batch.
  vector_size_t probeRowCount_{1};

  // Whether the current probeRow_ has produces a match. Used for left and full
  // outer joins.
  bool probeRowHasMatch_{false};

  // Controls if this is the operator gathering and producing right/full outer
  // join mismatches. This is only set after all probe and build data has been
  // processed, only for right/full outer joins, and only executed in one single
  // operator (need to wait until all peers are finished).
  bool lastProbe_{false};

  // Indicate if the probe side has empty input or not. For the last probe,
  // this indicates if all the probe sides are empty or not. This flag is used
  // for mismatched output producing.
  bool probeSideEmpty_{true};

  // Buffered probe input, used only when the build side spilled. Copies are
  // charged to this operator's pool.
  std::vector<RowVectorPtr> probeChunk_;

  // Probe rows of each probeChunk_ batch that matched any build row.
  std::vector<SelectivityVector> probeChunkMatched_;

  // Whether probeChunk_ is being joined with the replayed build input.
  bool processingProbeChunk_{false};

  // The probeChunk_ batch being joined, or being emitted after the replay.
  size_t probeChunkBatch_{0};

  // The next probe row to join in the current probeChunk_ batch.
  vector_size_t probeChunkRow_{0};

  // Build side state.

  // Shares completed build input with all probe drivers.
  std::shared_ptr<const NestedLoopJoinBuildData> buildData_;

  // Keeps only the current spill file open during replay.
  std::unique_ptr<SpillReadFile> spillReader_;

  // Spill pages are sized in bytes and may span multiple output batches.
  RowVectorPtr spillPage_;

  // First row of the next batch in spillPage_.
  vector_size_t spillPageOffset_{0};

  // Holds the current batch. Returned output may retain its data.
  RowVectorPtr spilledBuildVector_;

  // Identifies the next spill file to open in buildData_->spillFiles.
  size_t spillFileIndex_{0};

  // Identifies the current build batch, in memory or in the spill file
  // sequence. All probe drivers use the same order to index buildMatched_.
  size_t buildIndex_{0};

  // Row being currently processed from the decoded filter result.
  // For multi-probe fast paths this is a linear offset within one decoded
  // batch, not a buildRow_ for the current probe row.
  vector_size_t filterResultRow_{0};

  // Probe row used to generate the current filter result. This stays
  // fixed while resuming the same decoded filter batch across multiple calls to
  // addToOutput(). probeRow_ advances while emitting rows from that batch, so
  // it cannot be used as the stable batch origin for restoring filterResultRow_
  // after yield.
  vector_size_t filterProbeRow_{0};

  // Identifies the row being processed in the current build batch.
  vector_size_t buildRow_{0};

  // Keep track of the build rows that had matches (only used for right or full
  // outer joins).
  std::vector<SelectivityVector> buildMatched_;

  // Stores the ranges of build values to be copied to the output vector (we
  // batch them and copy once, instead of copying them row-by-row).
  std::vector<BaseVector::CopyRange> buildCopyRanges_;

  // List of output projections from the build side. Note that the list of
  // projections from the probe side is available at `identityProjections_`.
  std::vector<IdentityProjection> buildProjections_;

  // Projections needed as input to the filter to evaluation join filter
  // conditions. Note that if this is a cross-join, filter projections are the
  // same as output projections.
  std::vector<IdentityProjection> filterProbeProjections_;
  std::vector<IdentityProjection> filterBuildProjections_;

  BufferPtr buildOutMapping_;
};

} // namespace facebook::velox::exec
