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
#include "velox/exec/NestedLoopJoinProbe.h"
#include "velox/exec/DriverStats.h"
#include "velox/exec/OperatorType.h"
#include "velox/exec/Task.h"
#include "velox/expression/FieldReference.h"

#include <algorithm>
#include <numeric>

namespace facebook::velox::exec {
namespace {

bool needsProbeMismatch(core::JoinType joinType) {
  return isLeftJoin(joinType) || isFullJoin(joinType) ||
      isLeftSemiProjectJoin(joinType) || isAntiJoin(joinType);
}

bool needsBuildMismatch(core::JoinType joinType) {
  return isRightJoin(joinType) || isFullJoin(joinType);
}

// Returns whether a probe chunk must remember which probe rows matched, since
// their output is decided only after all build batches have been replayed.
bool needsProbeMatches(core::JoinType joinType) {
  return needsProbeMismatch(joinType) || isLeftSemiFilterJoin(joinType);
}

std::vector<IdentityProjection> extractProjections(
    const RowTypePtr& srcType,
    const RowTypePtr& destType) {
  std::vector<IdentityProjection> projections;
  for (auto i = 0; i < srcType->size(); ++i) {
    auto name = srcType->nameOf(i);
    auto outIndex = destType->getChildIdxIfExists(name);
    if (outIndex.has_value()) {
      projections.emplace_back(i, outIndex.value());
    }
  }
  return projections;
}

} // namespace

NestedLoopJoinProbe::NestedLoopJoinProbe(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::NestedLoopJoinNode>& joinNode)
    : Operator(
          driverCtx,
          joinNode->outputType(),
          operatorId,
          joinNode->id(),
          OperatorType::kNestedLoopJoinProbe,
          joinNode->canSpill(driverCtx->queryConfig())
              ? driverCtx->makeSpillConfig(
                    operatorId,
                    OperatorType::kNestedLoopJoinProbe)
              : std::nullopt),
      joinType_(joinNode->joinType()),
      outputBatchSize_{std::min(
          outputBatchRows(),
          driverCtx->queryConfig().maxOutputBatchRows())},
      joinNode_(joinNode) {
  auto probeType = joinNode_->sources()[0]->outputType();
  auto buildType = joinNode_->sources()[1]->outputType();
  identityProjections_ = extractProjections(probeType, outputType_);
  buildProjections_ = extractProjections(buildType, outputType_);
}

void NestedLoopJoinProbe::initialize() {
  Operator::initialize();

  VELOX_CHECK(joinNode_ != nullptr);
  if (joinNode_->joinCondition() != nullptr) {
    initializeFilter(
        joinNode_->joinCondition(),
        joinNode_->sources()[0]->outputType(),
        joinNode_->sources()[1]->outputType());
  }

  joinNode_.reset();
}

void NestedLoopJoinProbe::initializeFilter(
    const core::TypedExprPtr& filter,
    const RowTypePtr& probeType,
    const RowTypePtr& buildType) {
  VELOX_CHECK_NULL(joinCondition_);

  std::vector<core::TypedExprPtr> filters = {filter};
  joinCondition_ =
      std::make_unique<ExprSet>(std::move(filters), operatorCtx_->execCtx());

  column_index_t filterChannel = 0;
  std::vector<std::string> names;
  std::vector<TypePtr> types;
  const auto numFields = joinCondition_->expr(0)->distinctFields().size();
  names.reserve(numFields);
  types.reserve(numFields);

  for (const auto& field : joinCondition_->expr(0)->distinctFields()) {
    const auto& name = field->field();
    auto channel = probeType->getChildIdxIfExists(name);
    if (channel.has_value()) {
      auto channelValue = channel.value();
      filterProbeProjections_.emplace_back(channelValue, filterChannel++);
      names.emplace_back(probeType->nameOf(channelValue));
      types.emplace_back(probeType->childAt(channelValue));
      continue;
    }
    channel = buildType->getChildIdxIfExists(name);
    if (channel.has_value()) {
      auto channelValue = channel.value();
      filterBuildProjections_.emplace_back(channelValue, filterChannel++);
      names.emplace_back(buildType->nameOf(channelValue));
      types.emplace_back(buildType->childAt(channelValue));
      continue;
    }
    VELOX_FAIL(
        "Join filter field {} not in probe or build input, filter: {}",
        field->toString(),
        filter->toString());
  }

  filterInputType_ = ROW(std::move(names), std::move(types));
}

bool NestedLoopJoinProbe::hasProbedAllBuildData() const {
  if (isBuildDataSpilled()) {
    return spilledBuildVector_ == nullptr;
  }
  return buildIndex_ >= buildData_->vectors.size();
}

bool NestedLoopJoinProbe::isBuildSideEmpty() const {
  return buildData_->vectors.empty() && !isBuildDataSpilled();
}

const RowVectorPtr& NestedLoopJoinProbe::currentBuildVector() const {
  if (isBuildDataSpilled()) {
    return spilledBuildVector_;
  }
  return buildData_->vectors[buildIndex_];
}

void NestedLoopJoinProbe::advanceBuildVector() {
  ++buildIndex_;
  if (isBuildDataSpilled()) {
    loadNextSpilledBuildVector();
  }
}

void NestedLoopJoinProbe::resetBuildCursor() {
  clearBuildCursor();
  if (isBuildDataSpilled()) {
    loadNextSpilledBuildVector();
  }
}

void NestedLoopJoinProbe::clearBuildCursor() {
  buildIndex_ = 0;
  spillFileIndex_ = 0;
  spillReader_.reset();
  spillPage_.reset();
  spillPageOffset_ = 0;
  spilledBuildVector_.reset();
}

void NestedLoopJoinProbe::loadNextSpilledBuildVector() {
  // Output can retain the previous batch; deserialize into a fresh vector.
  spilledBuildVector_.reset();
  if (!spillPage_) {
    while (!spillReader_ || !spillReader_->nextBatch(spillPage_)) {
      spillReader_.reset();
      if (spillFileIndex_ == buildData_->spillFiles.size()) {
        return;
      }
      spillReader_ = SpillReadFile::create(
          buildData_->spillFiles[spillFileIndex_++],
          spillConfig()->readBufferSize,
          pool(),
          /*readAheadExecutor=*/nullptr,
          spillStats_.get());
    }
    if (spillPage_->size() <= outputBatchSize_) {
      spilledBuildVector_ = std::move(spillPage_);
      return;
    }
  }
  const auto size =
      std::min(outputBatchSize_, spillPage_->size() - spillPageOffset_);
  spilledBuildVector_ = std::static_pointer_cast<RowVector>(
      spillPage_->slice(spillPageOffset_, size));
  spillPageOffset_ += size;
  if (spillPageOffset_ == spillPage_->size()) {
    spillPage_.reset();
    spillPageOffset_ = 0;
  }
}

SelectivityVector& NestedLoopJoinProbe::buildMatched(vector_size_t size) {
  if (buildMatched_.size() <= buildIndex_) {
    buildMatched_.resize(buildIndex_ + 1);
  }
  auto& matched = buildMatched_[buildIndex_];
  if (matched.size() == 0) {
    matched.resizeFill(size, false);
  }
  return matched;
}

void NestedLoopJoinProbe::mergeBuildMatched(const NestedLoopJoinProbe& peer) {
  if (buildMatched_.size() < peer.buildMatched_.size()) {
    buildMatched_.resize(peer.buildMatched_.size());
  }
  for (size_t i = 0; i < peer.buildMatched_.size(); ++i) {
    buildMatched_[i].select(peer.buildMatched_[i]);
  }
}

BlockingReason NestedLoopJoinProbe::isBlocked(ContinueFuture* future) {
  switch (state_) {
    case ProbeOperatorState::kRunning:
      [[fallthrough]];
    case ProbeOperatorState::kFinish:
      return BlockingReason::kNotBlocked;
    case ProbeOperatorState::kWaitForPeers:
      if (future_.valid()) {
        *future = std::move(future_);
        return BlockingReason::kWaitForJoinProbe;
      }
      setState(ProbeOperatorState::kFinish);
      return BlockingReason::kNotBlocked;
    case ProbeOperatorState::kWaitForBuild: {
      VELOX_CHECK_NULL(buildData_);
      if (!getBuildData(future)) {
        return BlockingReason::kWaitForJoinBuild;
      }
      VELOX_CHECK_NOT_NULL(buildData_);
      setState(ProbeOperatorState::kRunning);
      return BlockingReason::kNotBlocked;
    }
    default:
      VELOX_UNREACHABLE(probeOperatorStateName(state_));
  }
}

void NestedLoopJoinProbe::close() {
  if (joinCondition_ != nullptr) {
    joinCondition_->clear();
  }
  probeChunk_.clear();
  probeChunkMatched_.clear();
  clearBuildCursor();
  buildData_.reset();
  Operator::close();
}

void NestedLoopJoinProbe::addInput(RowVectorPtr input) {
  VELOX_CHECK_NULL(input_);

  // In getOutput(), we are going to wrap input in dictionaries a few rows at a
  // time. Since lazy vectors cannot be wrapped in different dictionaries, we
  // are going to load them here.
  for (auto& child : input->children()) {
    child->loadedVector();
  }
  if (input->size() > 0) {
    probeSideEmpty_ = false;
  }
  if (isBuildDataSpilled() && !isProbeOnlyNoCondition()) {
    addProbeChunkInput(std::move(input));
    return;
  }
  input_ = std::move(input);
  VELOX_CHECK_EQ(buildIndex_, 0);
}

void NestedLoopJoinProbe::addProbeChunkInput(RowVectorPtr input) {
  if (input->size() == 0) {
    return;
  }
  const bool reserved = reserveProbeChunk(*input);
  if (!isCrossJoin() && needsProbeMatches(joinType_)) {
    probeChunkMatched_.emplace_back(input->size(), false);
  }
  // Keep the final batch in its original encoding when there is no room to
  // flatten it. Replay starts immediately, before accepting more input.
  probeChunk_.push_back(
      reserved ? BaseVector::copy<RowVector>(*input, pool())
               : std::move(input));
  if (!reserved) {
    startProbeChunk();
  }
}

bool NestedLoopJoinProbe::reserveProbeChunk(const RowVector& input) {
  const auto currentUsage = pool()->usedBytes();
  const auto* config = spillConfig();
  const auto inputBytes = input.estimateFlatSize();
  // Replay needs a file read buffer and a deserialized page alongside the
  // chunk.
  const auto replayBytes = config->readBufferSize + config->writeBufferSize;
  const auto requiredBytes = std::max<uint64_t>(
      currentUsage * config->minSpillableReservationPct / 100,
      inputBytes + std::max(inputBytes, replayBytes));
  if (pool()->availableReservation() >= requiredBytes) {
    return true;
  }
  return pool()->maybeReserve(
      std::max<uint64_t>(
          requiredBytes,
          currentUsage * config->spillableReservationGrowthPct / 100));
}

void NestedLoopJoinProbe::startProbeChunk() {
  processingProbeChunk_ = true;
  resetBuildCursor();
}

void NestedLoopJoinProbe::noMoreInput() {
  Operator::noMoreInput();
  if (state_ != ProbeOperatorState::kRunning || input_ != nullptr ||
      processingProbeChunk_) {
    return;
  }
  if (!probeChunk_.empty()) {
    startProbeChunk();
    return;
  }
  finishProbeSide();
}

void NestedLoopJoinProbe::finishProbeSide() {
  if (!needsBuildMismatch(joinType_) || isBuildSideEmpty()) {
    setState(ProbeOperatorState::kFinish);
    return;
  }
  beginBuildMismatch();
}

bool NestedLoopJoinProbe::getBuildData(ContinueFuture* future) {
  VELOX_CHECK_NULL(buildData_);

  auto buildData =
      operatorCtx_->task()
          ->getNestedLoopJoinBridge(
              operatorCtx_->driverCtx()->splitGroupId, planNodeId())
          ->dataOrFuture(future);
  if (!buildData.has_value()) {
    return false;
  }

  buildData_ = std::move(*buildData);
  return true;
}

RowVectorPtr NestedLoopJoinProbe::getOutput() {
  if (state_ == ProbeOperatorState::kFinish ||
      state_ == ProbeOperatorState::kWaitForPeers) {
    return nullptr;
  }
  if (processingProbeChunk_) {
    auto output = getSpilledOutput();
    // Finishing the last probe chunk may start unmatched-build output below.
    if (output != nullptr || !lastProbe_) {
      return output;
    }
  }
  RowVectorPtr output{nullptr};
  while (output == nullptr) {
    // If we are done processing all build and probe data, and this is the
    // operator producing build mismatches (only for right a full outer join).
    if (lastProbe_) {
      VELOX_CHECK(processingBuildMismatch());

      // Scans build input producing build mismatches by wrapping dictionaries
      // to build input, and null constant to probe projections.
      while (output == nullptr && !hasProbedAllBuildData()) {
        const auto& buildVector = currentBuildVector();
        output = getMismatchedOutput(
            buildVector,
            buildMatched(buildVector->size()),
            buildOutMapping_,
            buildProjections_,
            identityProjections_);
        advanceBuildVector();
        if (shouldYield()) [[unlikely]] {
          break;
        }
      }
      if (hasProbedAllBuildData()) {
        setState(ProbeOperatorState::kFinish);
      }
      break;
    }

    // Need more input.
    if (input_ == nullptr) {
      break;
    }

    // Generate actual join output by processing probe and build matches, and
    // probe mismaches (for left joins).
    output = generateOutput();

    // generateOutput() can be computationally expensive when
    // processing large build inputs, as it iterates through all build rows for
    // each probe row. The probe moves slowly through the build input, making
    // the numOutputRows_ >= outputBatchSize_ check harder to reach, which can
    // cause driver threads to get stuck in long-running processing loops that
    // exceed their allocated CPU time slice limits, preventing other tasks from
    // being scheduled and degrading overall system responsiveness.
    if (shouldYield()) [[unlikely]] {
      break;
    }
  }
  return output;
}

RowVectorPtr NestedLoopJoinProbe::getSpilledOutput() {
  while (processingProbeChunk_) {
    RowVectorPtr output;
    if (!hasProbedAllBuildData()) {
      output = joinProbeChunk();
    } else if (probeChunkBatch_ < probeChunkMatched_.size()) {
      output = getProbeChunkOutput(probeChunkBatch_++);
    } else {
      finishProbeChunk();
    }
    if (output != nullptr) {
      return output;
    }
    if (shouldYield()) [[unlikely]] {
      break;
    }
  }
  return nullptr;
}

RowVectorPtr NestedLoopJoinProbe::joinProbeChunk() {
  const auto buildVector = currentBuildVector();
  const auto numProbeRows = std::min<vector_size_t>(
      outputBatchSize_ / buildVector->size(),
      probeChunk_[probeChunkBatch_]->size() - probeChunkRow_);
  const auto numMatched = matchProbeChunkRows(numProbeRows, buildVector);
  RowVectorPtr output;
  if (!isProbeOnlyJoin(joinType_) && numMatched > 0) {
    std::vector<VectorPtr> children(outputType_->size());
    projectChildren(
        children,
        probeChunk_[probeChunkBatch_],
        identityProjections_,
        numMatched,
        probeIndices_);
    projectChildren(
        children, buildVector, buildProjections_, numMatched, buildIndices_);
    output = std::make_shared<RowVector>(
        pool(), outputType_, nullptr, numMatched, std::move(children));
  }

  probeChunkRow_ += numProbeRows;
  if (probeChunkRow_ == probeChunk_[probeChunkBatch_]->size()) {
    probeChunkRow_ = 0;
    if (++probeChunkBatch_ == probeChunk_.size()) {
      probeChunkBatch_ = 0;
      advanceBuildVector();
    }
  }
  return output;
}

vector_size_t NestedLoopJoinProbe::prepareCrossProductIndices(
    vector_size_t firstProbeRow,
    vector_size_t numProbeRows,
    vector_size_t numBuildRows) {
  const auto numRows = numProbeRows * numBuildRows;
  auto probe = initializeRowNumberMapping(probeIndices_, numRows, pool());
  auto build = initializeRowNumberMapping(buildIndices_, numRows, pool());
  for (vector_size_t i = 0; i < numProbeRows; ++i) {
    const auto offset = i * numBuildRows;
    std::fill_n(probe.begin() + offset, numBuildRows, firstProbeRow + i);
    std::iota(build.begin() + offset, build.begin() + offset + numBuildRows, 0);
  }
  return numRows;
}

vector_size_t NestedLoopJoinProbe::matchProbeChunkRows(
    vector_size_t numProbeRows,
    const RowVectorPtr& buildVector) {
  const auto numBuildRows = buildVector->size();
  const auto numRows =
      prepareCrossProductIndices(probeChunkRow_, numProbeRows, numBuildRows);
  if (isCrossJoin()) {
    return numRows;
  }

  std::vector<VectorPtr> children(filterInputType_->size());
  projectChildren(
      children,
      probeChunk_[probeChunkBatch_],
      filterProbeProjections_,
      numRows,
      probeIndices_);
  projectChildren(
      children, buildVector, filterBuildProjections_, numRows, buildIndices_);
  evaluateJoinCondition(
      std::make_shared<RowVector>(
          pool(), filterInputType_, nullptr, numRows, std::move(children)));

  const auto numMatched = processFilterResults(
      filterOutput_, filterInputRows_, filterEvalCtx_, pool());
  if (numMatched == 0) {
    return 0;
  }
  if (numMatched < numRows) {
    const auto* selected = filterEvalCtx_.selectedIndices->as<vector_size_t>();
    auto select = [&](BufferPtr& indices) {
      auto result = allocateIndices(numMatched, pool());
      BaseVector::transposeIndices(
          indices->as<vector_size_t>(),
          numMatched,
          selected,
          result->asMutable<vector_size_t>());
      indices = std::move(result);
    };
    select(probeIndices_);
    if (!isProbeOnlyJoin(joinType_)) {
      select(buildIndices_);
    }
  }

  auto recordMatches = [&](SelectivityVector& matched,
                           const BufferPtr& indices) {
    const auto* rows = indices->as<vector_size_t>();
    for (vector_size_t i = 0; i < numMatched; ++i) {
      matched.setValid(rows[i], true);
    }
  };
  if (needsProbeMatches(joinType_)) {
    recordMatches(probeChunkMatched_[probeChunkBatch_], probeIndices_);
  }
  if (needsBuildMismatch(joinType_)) {
    recordMatches(buildMatched(numBuildRows), buildIndices_);
  }
  return numMatched;
}

RowVectorPtr NestedLoopJoinProbe::getProbeChunkOutput(size_t index) {
  const auto& probeVector = probeChunk_[index];
  auto& matched = probeChunkMatched_[index];
  matched.updateBounds();

  if (isLeftSemiProjectJoin(joinType_)) {
    std::vector<VectorPtr> children(outputType_->size());
    projectChildren(
        children,
        probeVector,
        identityProjections_,
        probeVector->size(),
        nullptr);
    auto match = BaseVector::create<FlatVector<bool>>(
        BOOLEAN(), probeVector->size(), pool());
    bits::copyBits(
        matched.allBits(),
        0,
        match->mutableRawValues<uint64_t>(),
        0,
        probeVector->size());
    children.back() = std::move(match);
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, probeVector->size(), std::move(children));
  }

  if (isLeftSemiFilterJoin(joinType_)) {
    const auto numMatched = matched.countSelected();
    if (numMatched == 0) {
      return nullptr;
    }
    auto indices = allocateIndices(numMatched, pool());
    auto* rawIndices = indices->asMutable<vector_size_t>();
    vector_size_t numOutputRows{0};
    matched.applyToSelected(
        [&](auto row) { rawIndices[numOutputRows++] = row; });
    std::vector<VectorPtr> children(outputType_->size());
    projectChildren(
        children, probeVector, identityProjections_, numMatched, indices);
    return std::make_shared<RowVector>(
        pool(), outputType_, nullptr, numMatched, std::move(children));
  }

  // Left, full and anti joins emit unmatched probe rows.
  return getMismatchedOutput(
      probeVector,
      matched,
      buildOutMapping_,
      identityProjections_,
      buildProjections_);
}

void NestedLoopJoinProbe::finishProbeChunk() {
  probeChunk_.clear();
  probeChunkMatched_.clear();
  probeChunkBatch_ = 0;
  processingProbeChunk_ = false;
  clearBuildCursor();
  pool()->release();
  if (noMoreInput_) {
    finishProbeSide();
  }
}

RowVectorPtr NestedLoopJoinProbe::generateOutput() {
  // If addToOutput() returns false, output_ is filled. Need to produce it.
  if (!addToOutput()) {
    VELOX_CHECK_GT(output_->size(), 0);
    return std::move(output_);
  }

  // Try to advance the probe cursor; call finish if no more probe input.
  if (advanceProbe()) {
    finishProbeInput();
    if (numOutputRows_ == 0) {
      // output_ can only be re-used across probe rows within the same input_.
      // Here we have to abandon the emtpy non-null output_ before we advance to
      // the next probe input.
      output_ = nullptr;
    }
  }

  if (!readyToProduceOutput()) {
    return nullptr;
  }

  output_->resize(numOutputRows_);
  return std::move(output_);
}

bool NestedLoopJoinProbe::readyToProduceOutput() {
  if (!output_ || numOutputRows_ == 0) {
    return false;
  }

  // For cross join, output is produced directly
  if (isCrossJoin()) {
    return true;
  }

  // If the input_ has no remaining rows or the output_ is fully filled,
  // it's right time for output.
  return !input_ || numOutputRows_ >= outputBatchSize_;
}

bool NestedLoopJoinProbe::advanceProbe() {
  if (hasProbedAllBuildData()) {
    probeRow_ += probeRowCount_;
    probeRowHasMatch_ = false;
    buildIndex_ = 0;

    // If we finished processing the probe side.
    if (probeRow_ >= input_->size()) {
      return true;
    }
  }
  return false;
}

void NestedLoopJoinProbe::handleProbeOnlyNoCondition() {
  // Reached only with a non-empty build vector, so every probe row matches.
  if (isAntiJoin(joinType_)) {
    // Anti join emits nothing when the probe row matches.
    buildIndex_ = buildData_->vectors.size();
    filterResultRow_ = 0;
    return;
  }

  // Left semi filter and left semi project emit the probe row once.
  rawProbeOutputIndices_[numOutputRows_++] = probeRow_;
  if (isLeftSemiProjectJoin(joinType_)) {
    output_->childAt(outputType_->size() - 1)
        ->asFlatVector<bool>()
        ->set(numOutputRows_ - 1, true);
  }
  buildIndex_ = buildData_->vectors.size();
  filterResultRow_ = 0;
}

bool NestedLoopJoinProbe::addSingleProbeRowOutput(
    const RowVectorPtr& buildVector) {
  return addFilteredOutput(buildVector, true);
}

bool NestedLoopJoinProbe::addMultiProbeRowsOutput(
    const RowVectorPtr& buildVector) {
  return addFilteredOutput(buildVector, false);
}

bool NestedLoopJoinProbe::addFilteredOutput(
    const RowVectorPtr& buildVector,
    bool singleProbeRow) {
  const auto buildRowCount = buildVector->size();
  if (!singleProbeRow && buildRow_ == 0) {
    probeRowHasMatch_ = false;
  }

  for (vector_size_t i = filterResultRow_;
       i < filterEvalCtx_.decodedResult.size();
       ++i) {
    if (singleProbeRow) {
      buildRow_ = i;
    }

    if (!isJoinConditionMatch(i)) {
      if (buildRow_ + 1 == buildRowCount) {
        const auto addedMismatch = checkProbeMismatchRow();
        if (singleProbeRow && !addedMismatch) {
          continue;
        }
      } else if (singleProbeRow) {
        continue;
      }
    } else if (handleMatchedFilterRow(i, buildRowCount, singleProbeRow)) {
      // The emit-once short-circuit (left semi filter/project) advances the
      // probe state past the batch-boundary check below. Honor that boundary
      // here so a full batch is produced instead of overflowing output_.
      if (numOutputRows_ == outputBatchSize_) {
        copyBuildValues(buildVector);
        return false;
      }
      return true;
    }

    if (!singleProbeRow) {
      ++buildRow_;
      if (buildRow_ == buildRowCount) {
        buildRow_ = 0;
        ++probeRow_;
        probeRowHasMatch_ = false;
      }
    }

    if (numOutputRows_ == outputBatchSize_) {
      filterResultRow_ = i + 1;
      copyBuildValues(buildVector);
      return false;
    }
  }

  copyBuildValues(buildVector);
  ++buildIndex_;
  filterResultRow_ = 0;
  buildRow_ = 0;
  if (!singleProbeRow) {
    probeRow_ = filterProbeRow_;
    probeRowHasMatch_ = false;
  }
  return true;
}

bool NestedLoopJoinProbe::handleMatchedFilterRow(
    vector_size_t filterResultRow,
    vector_size_t buildRowCount,
    bool singleProbeRow) {
  if (needsBuildMismatch(joinType_)) {
    buildMatched(buildRowCount).setValid(buildRow_, true);
  }

  // Anti join: a match disqualifies the probe row, so emit nothing and stop
  // scanning the build for this probe row.
  if (isAntiJoin(joinType_)) {
    probeRowHasMatch_ = true;
    shortCircuitProbeRow(filterResultRow, buildRowCount, singleProbeRow);
    return true;
  }

  addOutputRow();
  ++numOutputRows_;
  probeRowHasMatch_ = true;

  // Left semi filter: emit the probe row once and stop scanning the build.
  if (isLeftSemiFilterJoin(joinType_)) {
    shortCircuitProbeRow(filterResultRow, buildRowCount, singleProbeRow);
    return true;
  }

  if (!isLeftSemiProjectJoin(joinType_)) {
    return false;
  }

  // Left semi project: set the match column and stop scanning the build.
  output_->childAt(outputType_->size() - 1)
      ->asFlatVector<bool>()
      ->set(numOutputRows_ - 1, true);
  shortCircuitProbeRow(filterResultRow, buildRowCount, singleProbeRow);
  return true;
}

void NestedLoopJoinProbe::shortCircuitProbeRow(
    vector_size_t filterResultRow,
    vector_size_t buildRowCount,
    bool singleProbeRow) {
  if (singleProbeRow) {
    buildIndex_ = buildData_->vectors.size();
    filterResultRow_ = 0;
    buildRow_ = 0;
  } else {
    filterResultRow_ = filterResultRow + (buildRowCount - buildRow_);
    ++probeRow_;
    buildRow_ = 0;
    probeRowHasMatch_ = false;
  }
}

// Main join loop.
bool NestedLoopJoinProbe::addToOutput() {
  VELOX_CHECK_NOT_NULL(input_);

  // First, create a new output vector. By default, allocate space for
  // outputBatchSize_ rows. The output always generates dictionaries wrapped
  // around the probe vector being processed.
  //
  // Since cross join batches can be returned without filter evaluation, no need
  // to prepare output here.
  if (!isCrossJoin()) {
    prepareOutput();
  }

  // Spill files alone establish that the build is non-empty.
  if (isProbeOnlyNoCondition() && !isBuildSideEmpty()) {
    handleProbeOnlyNoCondition();
    return true;
  }

  while (!hasProbedAllBuildData()) {
    const auto& currentBuild = buildData_->vectors[buildIndex_];

    // Empty build vector; move to the next.
    if (currentBuild->size() == 0) {
      ++buildIndex_;
      filterResultRow_ = 0;
      continue;
    }

    // If this is a cross join, there is no filter to evaluate. We can just
    // return the output vector directly. Also don't need to bother about adding
    // mismatched rows.
    if (isCrossJoin()) {
      output_ = getNextCrossProductBatch(
          currentBuild, outputType_, identityProjections_, buildProjections_);
      numOutputRows_ = output_->size();
      probeRowHasMatch_ = true;
      ++buildIndex_;
      filterResultRow_ = 0;
      return false;
    }

    // Only re-calculate the filter if we have a new build vector.
    if (filterResultRow_ == 0) {
      buildRow_ = 0;
      filterProbeRow_ = probeRow_;
      evaluateJoinFilter(currentBuild);
    }

    if (probeRowCount_ == 1) {
      if (!addSingleProbeRowOutput(currentBuild)) {
        return false;
      }
      continue;
    }

    if (!addMultiProbeRowsOutput(currentBuild)) {
      return false;
    }
  }

  // If build side is empty, need to add mismatch row (for left, left semi and
  // full outer joins)
  if (isBuildSideEmpty()) {
    checkProbeMismatchRow();
  }
  // Signals that all input has been generated for the probeRow and build
  // vectors; safe to move to the next probe record.
  return true;
}

void NestedLoopJoinProbe::prepareOutput() {
  if (output_ != nullptr) {
    return;
  }

  std::vector<VectorPtr> localColumns(outputType_->size());

  probeOutputIndices_ = allocateIndices(outputBatchSize_, pool());
  rawProbeOutputIndices_ = probeOutputIndices_->asMutable<vector_size_t>();

  for (const auto& projection : identityProjections_) {
    localColumns[projection.outputChannel] = BaseVector::wrapInDictionary(
        {},
        probeOutputIndices_,
        outputBatchSize_,
        input_->childAt(projection.inputChannel));
  }

  if (isLeftSemiProjectJoin(joinType_)) {
    // For LeftSemiProjectJoin, only add match column
    localColumns.back() =
        BaseVector::create(BOOLEAN(), outputBatchSize_, pool());
  } else {
    // For other join types, add build side projections
    for (const auto& projection : buildProjections_) {
      localColumns[projection.outputChannel] = BaseVector::create(
          outputType_->childAt(projection.outputChannel),
          outputBatchSize_,
          operatorCtx_->pool());
    }
  }

  numOutputRows_ = 0;
  output_ = std::make_shared<RowVector>(
      pool(), outputType_, nullptr, outputBatchSize_, std::move(localColumns));
}

void NestedLoopJoinProbe::evaluateJoinFilter(const RowVectorPtr& buildVector) {
  // First step to process is to get a batch so we can evaluate the join
  // filter.
  auto filterInput = getNextCrossProductBatch(
      buildVector,
      filterInputType_,
      filterProbeProjections_,
      filterBuildProjections_);
  evaluateJoinCondition(filterInput);
  filterEvalCtx_.decodedResult.decode(*filterOutput_, filterInputRows_);
}

void NestedLoopJoinProbe::evaluateJoinCondition(
    const RowVectorPtr& filterInput) {
  if (filterInputRows_.size() != filterInput->size()) {
    filterInputRows_.resizeFill(filterInput->size(), true);
  }
  VELOX_CHECK(filterInputRows_.isAllSelected());

  std::vector<VectorPtr> filterResult;
  EvalCtx evalCtx(
      operatorCtx_->execCtx(), joinCondition_.get(), filterInput.get());
  joinCondition_->eval(0, 1, true, filterInputRows_, evalCtx, filterResult);
  filterOutput_ = filterResult[0];
}

RowVectorPtr NestedLoopJoinProbe::getNextCrossProductBatch(
    const RowVectorPtr& buildVector,
    const RowTypePtr& outputType,
    const std::vector<IdentityProjection>& probeProjections,
    const std::vector<IdentityProjection>& buildProjections) {
  VELOX_CHECK_GT(buildVector->size(), 0);

  if (isSingleBuildRow()) {
    return genCrossProductSingleBuildRow(
        buildVector, outputType, probeProjections, buildProjections);
  }
  if (isSingleBuildVector()) {
    return genCrossProductSingleBuildVector(
        buildVector, outputType, probeProjections, buildProjections);
  }
  return genCrossProductMultipleBuildVectors(
      buildVector, outputType, probeProjections, buildProjections);
}

RowVectorPtr NestedLoopJoinProbe::genCrossProductSingleBuildRow(
    const RowVectorPtr& buildVector,
    const RowTypePtr& outputType,
    const std::vector<IdentityProjection>& probeProjections,
    const std::vector<IdentityProjection>& buildProjections) {
  VELOX_CHECK(isSingleBuildRow());

  std::vector<VectorPtr> projectedChildren(outputType->size());
  const size_t numOutputRows = input_->size();
  probeRowCount_ = input_->size();

  // Project columns from the probe side.
  projectChildren(
      projectedChildren, input_, probeProjections, numOutputRows, nullptr);

  // Wrap projections from the build side as constants.
  for (const auto [inputChannel, outputChannel] : buildProjections) {
    projectedChildren[outputChannel] = BaseVector::wrapInConstant(
        numOutputRows, 0, buildVector->childAt(inputChannel));
  }
  return std::make_shared<RowVector>(
      pool(), outputType, nullptr, numOutputRows, std::move(projectedChildren));
}

RowVectorPtr NestedLoopJoinProbe::genCrossProductSingleBuildVector(
    const RowVectorPtr& buildVector,
    const RowTypePtr& outputType,
    const std::vector<IdentityProjection>& probeProjections,
    const std::vector<IdentityProjection>& buildProjections) {
  VELOX_CHECK(isSingleBuildVector());
  std::vector<VectorPtr> projectedChildren(outputType->size());
  const auto buildRowCount = buildVector->size();

  // Calculate how many probe rows we can cover without exceeding
  // outputBatchSize_.
  if (buildRowCount > outputBatchSize_) {
    probeRowCount_ = 1;
  } else {
    probeRowCount_ =
        std::min(outputBatchSize_ / buildRowCount, input_->size() - probeRow_);
  }
  const auto numOutputRows =
      prepareCrossProductIndices(probeRow_, probeRowCount_, buildRowCount);

  projectChildren(
      projectedChildren,
      input_,
      probeProjections,
      numOutputRows,
      probeIndices_);
  projectChildren(
      projectedChildren,
      buildVector,
      buildProjections,
      numOutputRows,
      buildIndices_);

  return std::make_shared<RowVector>(
      pool(), outputType, nullptr, numOutputRows, std::move(projectedChildren));
}

RowVectorPtr NestedLoopJoinProbe::genCrossProductMultipleBuildVectors(
    const RowVectorPtr& buildVector,
    const RowTypePtr& outputType,
    const std::vector<IdentityProjection>& probeProjections,
    const std::vector<IdentityProjection>& buildProjections) {
  std::vector<VectorPtr> projectedChildren(outputType->size());
  const size_t numOutputRows = buildVector->size();
  probeRowCount_ = 1;

  // Project columns from the build side.
  projectChildren(
      projectedChildren, buildVector, buildProjections, numOutputRows, nullptr);

  // Wrap projections from the probe side as constants.
  for (const auto [inputChannel, outputChannel] : probeProjections) {
    projectedChildren[outputChannel] = BaseVector::wrapInConstant(
        numOutputRows, probeRow_, input_->childAt(inputChannel));
  }

  return std::make_shared<RowVector>(
      pool(), outputType, nullptr, numOutputRows, std::move(projectedChildren));
}

void NestedLoopJoinProbe::addOutputRow() {
  // Probe side is always a dictionary; just populate the index.
  rawProbeOutputIndices_[numOutputRows_] = probeRow_;

  // For the build side, we accumulate the ranges to copy, then copy all of them
  // at once. Merge adjacent ranges only when both the build source rows and the
  // output target rows are contiguous; mismatch rows may create gaps in the
  // target side even if buildRow_ stays consecutive.
  if (!buildCopyRanges_.empty() &&
      (buildCopyRanges_.back().targetIndex + buildCopyRanges_.back().count) ==
          numOutputRows_ &&
      (buildCopyRanges_.back().sourceIndex + buildCopyRanges_.back().count) ==
          buildRow_) {
    ++buildCopyRanges_.back().count;
  } else {
    buildCopyRanges_.push_back({buildRow_, numOutputRows_, 1});
  }
}

void NestedLoopJoinProbe::copyBuildValues(const RowVectorPtr& buildVector) {
  if (buildCopyRanges_.empty() || isLeftSemiProjectJoin(joinType_)) {
    return;
  }

  for (const auto& projection : buildProjections_) {
    const auto& buildChild = buildVector->childAt(projection.inputChannel);
    const auto& outputChild = output_->childAt(projection.outputChannel);
    outputChild->copyRanges(buildChild.get(), buildCopyRanges_);
  }
  buildCopyRanges_.clear();
}

void NestedLoopJoinProbe::addProbeMismatchRow() {
  // Probe side is always a dictionary; just populate the index.
  rawProbeOutputIndices_[numOutputRows_] = probeRow_;
  if (isLeftSemiProjectJoin(joinType_)) {
    output_->childAt(outputType_->size() - 1)
        ->asFlatVector<bool>()
        ->set(numOutputRows_, false);
    return;
  }

  // Null out build projections.
  for (const auto& projection : buildProjections_) {
    const auto& outputChild = output_->childAt(projection.outputChannel);
    outputChild->setNull(numOutputRows_, true);
  }
}

bool NestedLoopJoinProbe::checkProbeMismatchRow() {
  // If we are processing the last batch of the build side, check if we need
  // to add a probe mismatch record.
  if (needsProbeMismatch(joinType_) && !probeRowHasMatch_ &&
      isLastBuildIndex()) {
    prepareOutput();
    addProbeMismatchRow();
    ++numOutputRows_;
    return true;
  }
  return false;
}

void NestedLoopJoinProbe::finishProbeInput() {
  VELOX_CHECK_NOT_NULL(input_);
  input_.reset();
  buildIndex_ = 0;
  probeRow_ = 0;

  if (!noMoreInput_) {
    return;
  }

  // From now one we finished processing the probe side. Check now if this is a
  // right or full outer join, and hence we may need to start emitting buid
  // mismatch records.
  finishProbeSide();
}

void NestedLoopJoinProbe::beginBuildMismatch() {
  VELOX_CHECK(needsBuildMismatch(joinType_));

  // Check the state of peer operators. Only the last driver (operator) running
  // this code will survive and move on to process build mismatches.
  std::vector<ContinuePromise> promises;
  std::vector<std::shared_ptr<Operator>> peerOperators;
  if (!operatorCtx_->allPeersArrived(&future_, promises, peerOperators)) {
    VELOX_CHECK(future_.valid());
    setState(ProbeOperatorState::kWaitForPeers);
    return;
  }

  VELOX_CHECK_EQ(buildIndex_, 0);

  for (const auto& peer : peerOperators) {
    auto* probe = peer->as<NestedLoopJoinProbe>();
    VELOX_CHECK_NOT_NULL(probe);
    mergeBuildMatched(*probe);
    probeSideEmpty_ &= probe->probeSideEmpty_;
  }
  peerOperators.clear();
  for (auto& matched : buildMatched_) {
    matched.updateBounds();
  }
  for (auto& promise : promises) {
    promise.setValue();
  }
  // A single probe row matches the whole build in a cross join.
  if (isCrossJoin() && !probeSideEmpty_) {
    setState(ProbeOperatorState::kFinish);
    return;
  }
  lastProbe_ = true;
  resetBuildCursor();
}

RowVectorPtr NestedLoopJoinProbe::getMismatchedOutput(
    const RowVectorPtr& data,
    const SelectivityVector& matched,
    BufferPtr& unmatchedMapping,
    const std::vector<IdentityProjection>& projections,
    const std::vector<IdentityProjection>& nullProjections) {
  if (matched.isAllSelected()) {
    return nullptr;
  }

  auto rawMapping =
      initializeRowNumberMapping(unmatchedMapping, data->size(), pool());
  int32_t numUnmatched{0};
  for (auto i = 0; i < data->size(); ++i) {
    if (!matched.isValid(i)) {
      rawMapping[numUnmatched++] = i;
    }
  }
  VELOX_CHECK_GT(numUnmatched, 0);

  std::vector<VectorPtr> projectedChildren(outputType_->size());
  projectChildren(
      projectedChildren, data, projections, numUnmatched, unmatchedMapping);
  for (auto [_, outputChannel] : nullProjections) {
    VELOX_CHECK_GT(projectedChildren.size(), outputChannel);
    projectedChildren[outputChannel] = BaseVector::createNullConstant(
        outputType_->childAt(outputChannel), numUnmatched, pool());
  }
  return std::make_shared<RowVector>(
      pool(), outputType_, nullptr, numUnmatched, std::move(projectedChildren));
}

} // namespace facebook::velox::exec
