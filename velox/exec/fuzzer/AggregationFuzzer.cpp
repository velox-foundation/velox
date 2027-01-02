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
#include "velox/exec/fuzzer/AggregationFuzzer.h"

#include <algorithm>

#include <boost/random/uniform_int_distribution.hpp>

#include "velox/common/base/Portability.h"
#include "velox/connectors/hive/TableHandle.h"
#include "velox/dwio/dwrf/reader/DwrfReader.h"

#include "velox/common/testutil/TempDirectoryPath.h"
#include "velox/exec/tests/utils/PlanBuilder.h"

#include "velox/exec/PartitionFunction.h"
#include "velox/exec/fuzzer/FuzzerUtil.h"
#include "velox/expression/fuzzer/FuzzerToolkit.h"
#include "velox/vector/VectorSaver.h"

DEFINE_bool(
    enable_sorted_aggregations,
    true,
    "When true, generates plans with aggregations over sorted inputs");

DEFINE_bool(
    enable_streaming_aggregations,
    true,
    "When true, generates plans with streaming aggregations");

using facebook::velox::fuzzer::CallableSignature;
using facebook::velox::fuzzer::SignatureTemplate;

namespace facebook::velox::exec::test {

using namespace facebook::velox::common::testutil;

class AggregationFuzzerBase;

namespace {

class AggregationFuzzer : public AggregationFuzzerBase {
 public:
  AggregationFuzzer(
      AggregateFunctionSignatureMap signatureMap,
      size_t seed,
      const AggregationFuzzerOptions& options,
      const std::unordered_map<std::string, DataSpec>& functionDataSpec,
      std::unique_ptr<ReferenceQueryRunner> referenceQueryRunner);

  void go();
  void go(const std::string& planPath);

 private:
  struct Stats : public AggregationFuzzerBase::Stats {
    // Number of iterations using masked aggregation.
    size_t numMask{0};

    // Number of iterations using group-by aggregation.
    size_t numGroupBy{0};

    // Number of iterations using global aggregation.
    size_t numGlobal{0};

    // Number of iterations using distinct aggregation.
    size_t numDistinct{0};

    // Number of iterations using aggregations over distinct inputs.
    size_t numDistinctInputs{0};

    void print(size_t numIterations) const;
  };

  // Return 'true' if query plans failed.
  bool verifyAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::vector<std::string>& aggregates,
      const std::vector<std::string>& masks,
      const std::vector<RowVectorPtr>& input,
      const std::vector<core::ExprPtr>& projections,
      const RowVectorPtr& constantInputs,
      bool customVerification,
      const std::shared_ptr<ResultVerifier>& customVerifier);

  // Return 'true' if query plans failed.
  bool verifySortedAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::string& aggregate,
      const std::vector<std::string>& masks,
      const std::vector<RowVectorPtr>& input,
      const std::vector<core::ExprPtr>& projections,
      const RowVectorPtr& constantInputs,
      bool customVerification,
      const std::shared_ptr<ResultVerifier>& customVerifier);

  void verifyAggregation(const std::vector<PlanWithSplits>& plans);

  // Use the result of the first plan in the plans as the expected result to
  // compare or verify it with the results of other equivalent plans.
  bool compareEquivalentPlanResults(
      const std::vector<PlanWithSplits>& plans,
      bool customVerification,
      const std::shared_ptr<ResultVerifier>& customVerifier,
      int32_t maxDrivers = 2,
      bool testWithSpilling = true);

  void verifyReferenceResult(
      const core::PlanNodePtr& plan,
      const velox::fuzzer::ResultOrError& actual,
      bool customVerification,
      const std::vector<std::shared_ptr<ResultVerifier>>& customVerifiers);

  // Return 'true' if query plans failed.
  bool verifyDistinctAggregation(
      const std::vector<std::string>& groupingKeys,
      const std::string& aggregate,
      const std::vector<std::string>& masks,
      const std::vector<RowVectorPtr>& input,
      const std::vector<core::ExprPtr>& projections,
      const RowVectorPtr& constantInputs,
      bool customVerification,
      const std::shared_ptr<ResultVerifier>& customVerifier);

  static bool hasPartialGroupBy(const core::PlanNodePtr& plan) {
    auto partialAgg = core::PlanNode::findFirstNode(
        plan.get(), [](const core::PlanNode* node) {
          if (auto aggregation =
                  dynamic_cast<const core::AggregationNode*>(node)) {
            return aggregation->step() ==
                core::AggregationNode::Step::kPartial &&
                !aggregation->groupingKeys().empty();
          }

          return false;
        });
    return partialAgg != nullptr;
  }

  void testPlans(
      const std::vector<PlanWithSplits>& plans,
      bool customVerification,
      const std::vector<std::shared_ptr<ResultVerifier>>& customVerifiers,
      const velox::fuzzer::ResultOrError& expected,
      int32_t maxDrivers = 2,
      bool testWithSpilling = true) {
    for (auto i = 0; i < plans.size(); ++i) {
      const auto& planWithSplits = plans[i];

      LOG(INFO) << "Testing plan #" << i;
      testPlan(
          planWithSplits,
          false /*injectSpill*/,
          false /*abandonPartial*/,
          customVerification,
          customVerifiers,
          expected,
          maxDrivers);

      if (testWithSpilling) {
        LOG(INFO) << "Testing plan #" << i << " with spilling";
        testPlan(
            planWithSplits,
            true /*injectSpill*/,
            false /*abandonPartial*/,
            customVerification,
            customVerifiers,
            expected,
            maxDrivers);
      }

      if (hasPartialGroupBy(planWithSplits.plan)) {
        LOG(INFO) << "Testing plan #" << i
                  << " with forced abandon-partial-aggregation";
        testPlan(
            planWithSplits,
            false /*injectSpill*/,
            true /*abandonPartial*/,
            customVerification,
            customVerifiers,
            expected,
            maxDrivers);
      }
    }
  }

  bool mustSortInput(const CallableSignature& signature) const;

  // Returns true if any aggregation is excluded from reference comparison.
  bool isReferenceVerificationSkipped(const core::PlanNodePtr& plan) const;

  Stats stats_;
  std::unordered_set<std::string> skipReferenceFunctions_;
  const std::unordered_map<std::string, DataSpec> functionDataSpec_;
  const std::unordered_set<std::string> functionsRequireSortedInput_;
};
} // namespace

void aggregateFuzzer(
    AggregateFunctionSignatureMap signatureMap,
    size_t seed,
    const AggregationFuzzerOptions& options,
    const std::unordered_map<std::string, DataSpec>& functionDataSpec,
    const std::optional<std::string>& planPath,
    std::unique_ptr<ReferenceQueryRunner> referenceQueryRunner) {
  auto aggregationFuzzer = AggregationFuzzer(
      std::move(signatureMap),
      seed,
      options,
      functionDataSpec,
      std::move(referenceQueryRunner));
  planPath.has_value() ? aggregationFuzzer.go(planPath.value())
                       : aggregationFuzzer.go();
}

namespace {

AggregationFuzzer::AggregationFuzzer(
    AggregateFunctionSignatureMap signatureMap,
    size_t seed,
    const AggregationFuzzerOptions& options,
    const std::unordered_map<std::string, DataSpec>& functionDataSpec,
    std::unique_ptr<ReferenceQueryRunner> referenceQueryRunner)
    : AggregationFuzzerBase{
          seed,
          options.customVerificationFunctions,
          options.customInputGenerators,
          options.timestampPrecision,
          options.queryConfigs,
          options.hiveConfigs,
          options.orderableGroupKeys,
          std::move(referenceQueryRunner)},
      skipReferenceFunctions_{options.skipReferenceFunctions},
      functionDataSpec_{functionDataSpec},
      functionsRequireSortedInput_{options.functionsRequireSortedInput} {
  VELOX_CHECK(!signatureMap.empty(), "No function signatures available.");

  if (persistAndRunOnce_ && reproPersistPath_.empty()) {
    std::cout
        << "--repro_persist_path must be specified if --persist_and_run_once is specified"
        << std::endl;
    exit(1);
  }

  addAggregationSignatures(signatureMap);
  printStats(functionsStats);

  sortCallableSignatures(signatures_);
  sortSignatureTemplates(signatureTemplates_);

  signatureStats_.resize(signatures_.size() + signatureTemplates_.size());
}

void AggregationFuzzer::go(const std::string& planPath) {
  Type::registerSerDe();
  connector::hive::HiveConnector::registerSerDe();
  core::ITypedExpr::registerSerDe();
  core::PlanNode::registerSerDe();
  registerPartitionFunctionSerDe();

  LOG(INFO) << "Attempting to use serialized plan at: " << planPath;
  auto planString = restoreStringFromFile(planPath.c_str());
  auto parsedPlans = folly::parseJson(planString);
  for (const auto& obj : parsedPlans) {
    if (obj.count("skipReferenceFunctions") == 0) {
      continue;
    }
    VELOX_CHECK(obj["skipReferenceFunctions"].isArray());
    for (const auto& function : obj["skipReferenceFunctions"]) {
      skipReferenceFunctions_.insert(function.asString());
    }
  }
  std::vector<PlanWithSplits> plans(parsedPlans.size());
  std::transform(
      parsedPlans.begin(),
      parsedPlans.end(),
      plans.begin(),
      [&](const folly::dynamic& obj) { return deserialize(obj); });

  verifyAggregation(plans);
}

// Returns true if specified aggregate function can be applied to sorted inputs,
// i.e. function takes at least one non-constant argument and these arguments
// are orderable (no maps).
bool canSortInputs(const CallableSignature& signature) {
  bool hasInputColumn = false;
  for (auto i = 0; i < signature.args.size(); ++i) {
    if (signature.constantArgs[i]) {
      continue;
    }
    hasInputColumn = true;
    if (!signature.args[i]->isOrderable()) {
      return false;
    }
  }

  return hasInputColumn;
}

// Returns true if specified aggregate function can be applied to distinct
// inputs. If 'orderableGroupKeys' is true the argument type must be orderable,
// otherwise it must be comparable.
bool supportsDistinctInputs(
    const CallableSignature& signature,
    bool orderableGroupKeys) {
  bool hasInputColumn = false;
  for (auto i = 0; i < signature.args.size(); ++i) {
    if (signature.constantArgs[i]) {
      continue;
    }
    hasInputColumn = true;
    if (orderableGroupKeys ? !signature.args[i]->isOrderable()
                           : !signature.args[i]->isComparable()) {
      return false;
    }
  }
  return hasInputColumn;
}

bool AggregationFuzzer::mustSortInput(
    const CallableSignature& signature) const {
  return functionsRequireSortedInput_.count(signature.name) > 0;
}

void AggregationFuzzer::go() {
  VELOX_CHECK(
      FLAGS_steps > 0 || FLAGS_duration_sec > 0,
      "Either --steps or --duration_sec needs to be greater than zero.");

  auto startTime = std::chrono::system_clock::now();
  size_t iteration = 0;

  auto vectorOptions = vectorFuzzer_.getOptions();
  while (!isDone(iteration, startTime)) {
    LOG(INFO) << "==============================> Started iteration "
              << iteration << " (seed: " << currentSeed_ << ")";

    // 10% of times test distinct aggregation.
    if (vectorFuzzer_.coinToss(0.1)) {
      ++stats_.numDistinct;

      std::vector<TypePtr> types;
      std::vector<std::string> names;

      auto groupingKeys = generateKeys("g", names, types);
      auto input = generateInputData(names, types, std::nullopt, groupingKeys);
      auto [convertedInput, projections] =
          referenceQueryRunner_->inputProjections(input);

      logVectors(convertedInput);

      verifyAggregation(
          groupingKeys,
          {},
          {},
          convertedInput,
          projections,
          nullptr,
          false,
          {});
    } else {
      // Pick a random signature.
      auto signatureWithStats = pickSignature();
      auto signature = signatureWithStats.first;
      if (mustSortInput(signature) &&
          !(FLAGS_enable_sorted_aggregations && canSortInputs(signature))) {
        continue;
      }
      signatureWithStats.second.numRuns++;
      stats_.functionNames.insert(signature.name);

      if (functionDataSpec_.count(signatureWithStats.first.name) > 0) {
        vectorOptions.dataSpec =
            functionDataSpec_.at(signatureWithStats.first.name);

      } else {
        vectorOptions.dataSpec = {true, true};
      }
      vectorFuzzer_.setOptions(vectorOptions);

      const bool sortedInputs = mustSortInput(signature) ||
          (FLAGS_enable_sorted_aggregations && canSortInputs(signature) &&
           vectorFuzzer_.coinToss(0.2));

      // Exclude approx_xxx aggregations since their verifiers may not be able
      // to verify the results. The approx_percentile verifier would discard
      // the distinct property when calculating the expected result, say the
      // expected result of the verifier would be approx_percentile(x), which
      // may be different from the actual result of approx_percentile(distinct
      // x).
      const bool distinctInputs = !sortedInputs &&
          (signature.name.find("approx_") == std::string::npos) &&
          supportsDistinctInputs(signature, orderableGroupKeys_) &&
          vectorFuzzer_.coinToss(0.2);

      const auto constantInputs = generateConstantInputs(signature);
      std::vector<TypePtr> argTypes;
      std::vector<std::string> argNames;
      std::vector<std::string> sortingKeys;
      auto callArguments = makeNames(signature.args.size());
      for (auto i = 0; i < signature.args.size(); ++i) {
        if (signature.constantArgs[i]) {
          callArguments[i] =
              fmt::format("__complex_constant({})", callArguments[i]);
        } else {
          argTypes.push_back(signature.args[i]);
          argNames.push_back(callArguments[i]);
          sortingKeys.push_back(callArguments[i]);
        }
      }
      auto call = makeFunctionCall(
          signature.name,
          callArguments,
          sortedInputs,
          distinctInputs,
          false,
          sortingKeys);

      // 20% of times use mask.
      std::vector<std::string> masks;
      if (vectorFuzzer_.coinToss(0.2)) {
        ++stats_.numMask;

        masks.push_back("m0");
        argTypes.push_back(BOOLEAN());
        argNames.push_back(masks.back());
      }

      // 10% of times use global aggregation (no grouping keys).
      std::vector<std::string> groupingKeys;
      if (vectorFuzzer_.coinToss(0.1)) {
        ++stats_.numGlobal;
      } else {
        ++stats_.numGroupBy;
        groupingKeys = generateKeys("g", argNames, argTypes);
      }

      if (argTypes.empty()) {
        argNames.push_back("fuzzer_row");
        argTypes.push_back(BIGINT());
      }
      auto input =
          generateInputData(argNames, argTypes, signature, groupingKeys);
      auto [convertedInput, projections] =
          referenceQueryRunner_->inputProjections(input);

      logVectors(convertedInput);

      const bool customVerification =
          customVerificationFunctions_.count(signature.name) != 0;
      std::shared_ptr<ResultVerifier> customVerifier;
      if (customVerification) {
        customVerifier = customVerificationFunctions_.at(signature.name);
      }

      if (sortedInputs) {
        ++stats_.numSortedInputs;
        bool failed = verifySortedAggregation(
            groupingKeys,
            call,
            masks,
            convertedInput,
            projections,
            constantInputs,
            customVerification,
            customVerifier);
        if (failed) {
          signatureWithStats.second.numFailed++;
        }
      } else if (distinctInputs) {
        ++stats_.numDistinctInputs;
        bool failed = verifyDistinctAggregation(
            groupingKeys,
            call,
            masks,
            convertedInput,
            projections,
            constantInputs,
            customVerification,
            customVerifier);
        if (failed) {
          signatureWithStats.second.numFailed++;
        }
      } else {
        bool failed = verifyAggregation(
            groupingKeys,
            {call},
            masks,
            convertedInput,
            projections,
            constantInputs,
            customVerification,
            customVerifier);
        if (failed) {
          signatureWithStats.second.numFailed++;
        }
      }
    }
    LOG(INFO) << "==============================> Done with iteration "
              << iteration;

    if (persistAndRunOnce_) {
      LOG(WARNING)
          << "Iteration succeeded with --persist_and_run_once flag enabled "
             "(expecting crash failure)";
      exit(0);
    }

    reSeed();
    ++iteration;
  }

  stats_.print(iteration);

  printSignatureStats();
}

void makeAlternativePlansWithValues(
    const std::vector<std::string>& groupingKeys,
    const std::vector<std::string>& aggregates,
    const std::vector<std::string>& masks,
    const std::vector<RowVectorPtr>& inputVectors,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    std::vector<core::PlanNodePtr>& plans) {
  // Partial -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(inputVectors)
          .projectExpressions(projections)
          .partialAggregation(groupingKeys, aggregates, masks)
          .finalAggregation()
          .planNode());

  // Partial -> intermediate -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(inputVectors)
          .projectExpressions(projections)
          .partialAggregation(groupingKeys, aggregates, masks)
          .intermediateAggregation()
          .finalAggregation()
          .planNode());

  // Partial -> local exchange -> final aggregation plan.
  auto numSources = std::min<size_t>(4, inputVectors.size());
  std::vector<std::vector<RowVectorPtr>> sourceInputs(numSources);
  for (auto i = 0; i < inputVectors.size(); ++i) {
    sourceInputs[i % numSources].push_back(inputVectors[i]);
  }

  PlanBuilder builder;
  builder.setComplexConstants(constantInputs);
  std::vector<core::PlanNodePtr> sources;
  for (const auto& sourceInput : sourceInputs) {
    sources.push_back(builder.newPlan()
                          .values(sourceInput)
                          .projectExpressions(projections)
                          .partialAggregation(groupingKeys, aggregates, masks)
                          .planNode());
  }

// There is a known issue where LocalPartition will send DictionaryVectors
// with the same underlying base Vector to multiple threads.  This triggers
// TSAN to report data races, particularly if that base Vector is from the
// TableScan and reused.  Don't run these tests when TSAN is enabled to avoid
// the false negatives.
#ifndef TSAN_BUILD
  plans.push_back(builder.newPlan()
                      .localPartition(groupingKeys, sources)
                      .finalAggregation()
                      .planNode());
#endif
}

void makeAlternativePlansWithTableScan(
    const std::vector<std::string>& groupingKeys,
    const std::vector<std::string>& aggregates,
    const std::vector<std::string>& masks,
    const RowTypePtr& inputRowType,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    std::vector<core::PlanNodePtr>& plans) {
// There is a known issue where LocalPartition will send DictionaryVectors
// with the same underlying base Vector to multiple threads.  This triggers
// TSAN to report data races, particularly if that base Vector is from the
// TableScan and reused.  Don't run these tests when TSAN is enabled to avoid
// the false negatives.
#ifndef TSAN_BUILD
  // Partial -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .partialAggregation(groupingKeys, aggregates, masks)
          .localPartition(groupingKeys)
          .finalAggregation()
          .planNode());

  // Partial -> intermediate -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .partialAggregation(groupingKeys, aggregates, masks)
          .localPartition(groupingKeys)
          .intermediateAggregation()
          .finalAggregation()
          .planNode());
#endif
}

void makeStreamingPlansWithValues(
    const std::vector<std::string>& groupingKeys,
    const std::vector<std::string>& aggregates,
    const std::vector<std::string>& masks,
    const std::vector<RowVectorPtr>& inputVectors,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    std::vector<core::PlanNodePtr>& plans) {
  // Single aggregation.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(inputVectors)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .streamingAggregation(
              groupingKeys,
              aggregates,
              masks,
              core::AggregationNode::Step::kSingle,
              false)
          .planNode());

  // Partial -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(inputVectors)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .partialStreamingAggregation(groupingKeys, aggregates, masks)
          .finalAggregation()
          .planNode());

  // Partial -> intermediate -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(inputVectors)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .partialStreamingAggregation(groupingKeys, aggregates, masks)
          .intermediateAggregation()
          .finalAggregation()
          .planNode());

  // Partial -> local merge -> final aggregation plan.
  auto numSources = std::min<size_t>(4, inputVectors.size());
  std::vector<std::vector<RowVectorPtr>> sourceInputs(numSources);
  for (auto i = 0; i < inputVectors.size(); ++i) {
    sourceInputs[i % numSources].push_back(inputVectors[i]);
  }

  PlanBuilder builder;
  builder.setComplexConstants(constantInputs);
  std::vector<core::PlanNodePtr> sources;
  for (const auto& sourceInput : sourceInputs) {
    sources.push_back(
        builder.newPlan()
            .values(sourceInput)
            .projectExpressions(projections)
            .orderBy(groupingKeys, false)
            .partialStreamingAggregation(groupingKeys, aggregates, masks)
            .planNode());
  }
  plans.push_back(builder.newPlan()
                      .localMerge(groupingKeys, sources)
                      .finalAggregation()
                      .planNode());
}

void makeStreamingPlansWithTableScan(
    const std::vector<std::string>& groupingKeys,
    const std::vector<std::string>& aggregates,
    const std::vector<std::string>& masks,
    const RowTypePtr& inputRowType,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    std::vector<core::PlanNodePtr>& plans) {
  // Single aggregation.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .streamingAggregation(
              groupingKeys,
              aggregates,
              masks,
              core::AggregationNode::Step::kSingle,
              false)
          .planNode());

  // Partial -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .partialStreamingAggregation(groupingKeys, aggregates, masks)
          .finalAggregation()
          .planNode());

  // Partial -> intermediate -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .orderBy(groupingKeys, false)
          .partialStreamingAggregation(groupingKeys, aggregates, masks)
          .intermediateAggregation()
          .finalAggregation()
          .planNode());

  // Partial -> local merge -> final aggregation plan.
  plans.push_back(
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .tableScan(inputRowType)
          .projectExpressions(projections)
          .orderBy(groupingKeys, true)
          .partialStreamingAggregation(groupingKeys, aggregates, masks)
          .localMerge(groupingKeys)
          .finalAggregation()
          .planNode());
}

bool AggregationFuzzer::verifyAggregation(
    const std::vector<std::string>& groupingKeys,
    const std::vector<std::string>& aggregates,
    const std::vector<std::string>& masks,
    const std::vector<RowVectorPtr>& input,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    bool customVerification,
    const std::shared_ptr<ResultVerifier>& customVerifier) {
  auto firstPlan = PlanBuilder()
                       .setComplexConstants(constantInputs)
                       .values(input)
                       .projectExpressions(projections)
                       .singleAggregation(groupingKeys, aggregates, masks)
                       .planNode();

  if (customVerification && customVerifier != nullptr) {
    const auto& aggregationNode =
        std::dynamic_pointer_cast<const core::AggregationNode>(firstPlan);

    customVerifier->initialize(
        input,
        projections,
        groupingKeys,
        aggregationNode->aggregates()[0],
        aggregationNode->aggregateNames()[0]);
  }

  SCOPE_EXIT {
    if (customVerification && customVerifier != nullptr) {
      customVerifier->reset();
    }
  };

  // Create all the plans upfront.
  std::vector<PlanWithSplits> plans;
  plans.push_back({firstPlan, {}});

  auto directory = TempDirectoryPath::create();

  // Alternate between using Values and TableScan node.

  const auto inputRowType = input[0]->rowType();
  if (isTableScanSupported(inputRowType) && vectorFuzzer_.coinToss(0.5)) {
    auto splits = makeSplits(input, directory->getPath(), writerPool_);

    std::vector<core::PlanNodePtr> tableScanPlans;
    makeAlternativePlansWithTableScan(
        groupingKeys,
        aggregates,
        masks,
        inputRowType,
        projections,
        constantInputs,
        tableScanPlans);

    if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
      // Use OrderBy + StreamingAggregation on original input.
      makeStreamingPlansWithTableScan(
          groupingKeys,
          aggregates,
          masks,
          inputRowType,
          projections,
          constantInputs,
          tableScanPlans);
    }

    for (const auto& plan : tableScanPlans) {
      plans.push_back({plan, splits});
    }
  } else {
    std::vector<core::PlanNodePtr> valuesPlans;
    makeAlternativePlansWithValues(
        groupingKeys,
        aggregates,
        masks,
        input,
        projections,
        constantInputs,
        valuesPlans);

    // Evaluate same plans on flat inputs.
    std::vector<RowVectorPtr> flatInput;
    for (const auto& vector : input) {
      auto flat = BaseVector::create<RowVector>(
          vector->type(), vector->size(), vector->pool());
      flat->copy(vector.get(), 0, 0, vector->size());
      flatInput.push_back(flat);
    }

    makeAlternativePlansWithValues(
        groupingKeys,
        aggregates,
        masks,
        flatInput,
        projections,
        constantInputs,
        valuesPlans);

    if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
      // Use OrderBy + StreamingAggregation on original input.
      makeStreamingPlansWithValues(
          groupingKeys,
          aggregates,
          masks,
          input,
          projections,
          constantInputs,
          valuesPlans);

      // Use OrderBy + StreamingAggregation on flattened input.
      makeStreamingPlansWithValues(
          groupingKeys,
          aggregates,
          masks,
          flatInput,
          projections,
          constantInputs,
          valuesPlans);
    }

    for (const auto& plan : valuesPlans) {
      plans.push_back({plan, {}});
    }
  }

  if (persistAndRunOnce_) {
    persistReproInfo(plans, reproPersistPath_, skipReferenceFunctions_);
  }

  return compareEquivalentPlanResults(
      plans, customVerification, customVerifier);
}

bool AggregationFuzzer::verifySortedAggregation(
    const std::vector<std::string>& groupingKeys,
    const std::string& aggregate,
    const std::vector<std::string>& masks,
    const std::vector<RowVectorPtr>& input,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    bool customVerification,
    const std::shared_ptr<ResultVerifier>& customVerifier) {
  auto firstPlan = PlanBuilder()
                       .setComplexConstants(constantInputs)
                       .values(input)
                       .projectExpressions(projections)
                       .singleAggregation(groupingKeys, {aggregate}, masks)
                       .planNode();

  bool aggregateOrderSensitive = false;

  if (customVerification && customVerifier != nullptr) {
    const auto& aggregationNode =
        std::dynamic_pointer_cast<const core::AggregationNode>(firstPlan);
    const auto& aggregateFunctionCall = aggregationNode->aggregates()[0];
    const std::string& aggregateFunctionName =
        aggregateFunctionCall.call->name();

    customVerifier->initialize(
        input,
        projections,
        groupingKeys,
        aggregateFunctionCall,
        aggregationNode->aggregateNames()[0]);

    auto* aggregateFunctionEntry =
        getAggregateFunctionEntry(aggregateFunctionName);
    aggregateOrderSensitive = aggregateFunctionEntry->metadata.orderSensitive;
  }

  SCOPE_EXIT {
    if (customVerification && customVerifier != nullptr) {
      customVerifier->reset();
    }
  };

  std::vector<PlanWithSplits> plans;
  plans.push_back({firstPlan, {}});

  if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
    plans.push_back(
        {PlanBuilder()
             .setComplexConstants(constantInputs)
             .values(input)
             .projectExpressions(projections)
             .orderBy(groupingKeys, false)
             .streamingAggregation(
                 groupingKeys,
                 {aggregate},
                 masks,
                 core::AggregationNode::Step::kSingle,
                 false)
             .planNode(),
         {}});
  }

  std::shared_ptr<TempDirectoryPath> directory;
  const auto inputRowType = input[0]->rowType();
  if (isTableScanSupported(inputRowType)) {
    directory = TempDirectoryPath::create();
    auto splits = makeSplits(input, directory->getPath(), writerPool_);

    plans.push_back(
        {PlanBuilder()
             .setComplexConstants(constantInputs)
             .tableScan(inputRowType)
             .projectExpressions(projections)
             .singleAggregation(groupingKeys, {aggregate}, masks)
             .planNode(),
         splits});

    if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
      plans.push_back(
          {PlanBuilder()
               .setComplexConstants(constantInputs)
               .tableScan(inputRowType)
               .projectExpressions(projections)
               .orderBy(groupingKeys, false)
               .streamingAggregation(
                   groupingKeys,
                   {aggregate},
                   masks,
                   core::AggregationNode::Step::kSingle,
                   false)
               .planNode(),
           splits});
    }
  }

  if (customVerification &&
      (!aggregateOrderSensitive || customVerifier == nullptr ||
       customVerifier->supportsVerify() || customVerifier->supportsCompare())) {
    // We have custom verification enabled and:
    // 1) the aggregate function is not order sensitive (sorting the input won't
    //    have an effect on the output) or
    // 2) the custom verifier is null (we've deliberately turned off
    //    verification of this aggregation) or
    // 3) the custom verifier supports verification (it can't compare the
    //    results of the aggregation with the reference DB)
    // 4) the custom verifier supports compare.
    // keep the custom verifier enabled.
    return compareEquivalentPlanResults(
        plans, customVerification, customVerifier, 1);
  } else {
    // If custom verification is not enabled, then compare the results directly.
    return compareEquivalentPlanResults(plans, false, nullptr, 1);
  }
}

// verifyAggregation(std::vector<core::PlanNodePtr> plans) is tied to plan
// created by previous verifyAggregation function. Changes in nodes there will
// require corresponding changes here.
void AggregationFuzzer::verifyAggregation(
    const std::vector<PlanWithSplits>& plans) {
  VELOX_CHECK_GT(plans.size(), 0);
  const auto& plan = plans.front().plan;

  const auto node = dynamic_cast<const core::AggregationNode*>(plan.get());
  VELOX_CHECK_NOT_NULL(node);

  const bool hasDistinctAggregate = std::any_of(
      node->aggregates().begin(),
      node->aggregates().end(),
      [](const auto& aggregate) { return aggregate.distinct; });
  // Match the single-driver, no-spill mode used to verify distinct aggregates.
  const int32_t maxDrivers = hasDistinctAggregate ? 1 : 2;
  const bool testWithSpilling = !hasDistinctAggregate;

  auto resultOrError = execute(plan, {}, false, false, maxDrivers);
  if (resultOrError.exceptionPtr) {
    ++stats_.numFailed;
  }

  bool customVerification = false;
  std::vector<std::shared_ptr<ResultVerifier>> customVerifiers;
  customVerifiers.reserve(node->aggregates().size());
  for (const auto& aggregate : node->aggregates()) {
    auto it = customVerificationFunctions_.find(aggregate.call->name());
    if (it != customVerificationFunctions_.end()) {
      customVerification = true;
      customVerifiers.push_back(it->second);
    } else {
      customVerifiers.push_back(nullptr);
    }
  }

  std::vector<RowVectorPtr> verifierInput;
  std::vector<core::ExprPtr> verifierProjections;
  std::vector<std::string> groupingKeyNames;
  std::vector<std::shared_ptr<ResultVerifier>> initializedVerifiers;
  SCOPE_EXIT {
    for (const auto& verifier : initializedVerifiers) {
      verifier->reset();
    }
  };
  if (!FLAGS_enable_oom_injection && resultOrError.result != nullptr &&
      std::any_of(
          customVerifiers.begin(),
          customVerifiers.end(),
          [](const auto& verifier) { return verifier != nullptr; })) {
    const auto& source = node->sources().front();
    if (const auto* values =
            dynamic_cast<const core::ValuesNode*>(source.get());
        values != nullptr && !values->values().empty()) {
      verifierInput = values->values();
    } else {
      // Reuse persisted typed projections without parsing them back into SQL.
      verifierInput = {AssertQueryBuilder(source)
                           .configs(queryConfigs_)
                           .copyResults(pool_.get())};
    }
    for (const auto& name : source->outputType()->names()) {
      verifierProjections.push_back(
          std::make_shared<core::FieldAccessExpr>(name, std::nullopt));
    }
    for (const auto& key : node->groupingKeys()) {
      groupingKeyNames.push_back(key->name());
    }
    for (size_t i = 0; i < customVerifiers.size(); ++i) {
      const auto& verifier = customVerifiers[i];
      if (verifier == nullptr) {
        continue;
      }
      VELOX_CHECK(
          std::find(
              initializedVerifiers.begin(),
              initializedVerifiers.end(),
              verifier) == initializedVerifiers.end(),
          "A repro plan cannot reuse a custom verifier for multiple aggregations");
      initializedVerifiers.push_back(verifier);
      verifier->initialize(
          verifierInput,
          verifierProjections,
          groupingKeyNames,
          node->aggregates()[i],
          node->aggregateNames()[i]);
    }
  }

  verifyReferenceResult(
      plan, resultOrError, customVerification, customVerifiers);

  // Test all plans.
  testPlans(
      plans,
      customVerification,
      customVerifiers,
      resultOrError,
      maxDrivers,
      testWithSpilling);
  if (!initializedVerifiers.empty()) {
    ++stats_.numCustomVerified;
  }
}

void AggregationFuzzer::Stats::print(size_t numIterations) const {
  LOG(ERROR) << "Total masked aggregations: "
             << printPercentageStat(numMask, numIterations);
  LOG(ERROR) << "Total global aggregations: "
             << printPercentageStat(numGlobal, numIterations);
  LOG(ERROR) << "Total group-by aggregations: "
             << printPercentageStat(numGroupBy, numIterations);
  LOG(ERROR) << "Total distinct aggregations: "
             << printPercentageStat(numDistinct, numIterations);
  LOG(ERROR) << "Total aggregations over distinct inputs: "
             << printPercentageStat(numDistinctInputs, numIterations);
  AggregationFuzzerBase::Stats::print(numIterations);
}

bool AggregationFuzzer::isReferenceVerificationSkipped(
    const core::PlanNodePtr& plan) const {
  if (skipReferenceFunctions_.empty()) {
    return false;
  }

  std::string excludedFunction;
  const auto* excluded = core::PlanNode::findFirstNode(
      plan.get(), [&](const core::PlanNode* node) {
        const auto* aggregation =
            dynamic_cast<const core::AggregationNode*>(node);
        if (aggregation == nullptr) {
          return false;
        }
        for (const auto& aggregate : aggregation->aggregates()) {
          if (skipReferenceFunctions_.count(aggregate.call->name()) > 0) {
            excludedFunction = aggregate.call->name();
            return true;
          }
        }
        return false;
      });
  if (excluded != nullptr) {
    LOG(INFO) << "Skipping reference verification by fuzzer configuration: "
              << excludedFunction;
    return true;
  }
  return false;
}

void AggregationFuzzer::verifyReferenceResult(
    const core::PlanNodePtr& plan,
    const velox::fuzzer::ResultOrError& actual,
    bool customVerification,
    const std::vector<std::shared_ptr<ResultVerifier>>& customVerifiers) {
  if (actual.result == nullptr) {
    return;
  }
  if (isReferenceVerificationSkipped(plan)) {
    ++stats_.numReferenceVerificationExcluded;
    return;
  }
  if (!customVerification) {
    auto [expected, errorCode] =
        computeReferenceResults(plan, referenceQueryRunner_.get());
    stats_.updateReferenceQueryStats(errorCode);
    if (expected) {
      VELOX_CHECK(
          assertEqualResults(*expected, plan->outputType(), {actual.result}),
          "Velox and reference DB results don't match, plan: {}",
          plan->toString(true, true));
      ++stats_.numVerified;
      LOG(INFO) << "Verified results against reference DB";
    }
    return;
  }
  if (!referenceQueryRunner_->supportsVeloxVectorResults() ||
      !isSupportedType(plan->outputType())) {
    return;
  }

  // The runner materializes the Values inputs before applying projections.
  const auto* unsupportedInput = core::PlanNode::findFirstNode(
      plan.get(), [this](const core::PlanNode* node) {
        return dynamic_cast<const core::ValuesNode*>(node) != nullptr &&
            !isSupportedType(node->outputType());
      });
  if (unsupportedInput != nullptr) {
    return;
  }

  auto [referenceResult, errorCode] =
      computeReferenceResultsAsVector(plan, referenceQueryRunner_.get());
  stats_.updateReferenceQueryStats(errorCode);
  if (!referenceResult || referenceResult->empty()) {
    return;
  }

  velox::fuzzer::ResultOrError expected;
  expected.result = fuzzer::mergeRowVectors(*referenceResult, pool_.get());
  compare(actual, customVerification, customVerifiers, expected);
  if (!FLAGS_enable_oom_injection &&
      std::any_of(
          customVerifiers.begin(),
          customVerifiers.end(),
          [](const auto& verifier) {
            return verifier != nullptr && verifier->supportsCompare();
          })) {
    ++stats_.numVerified;
    LOG(INFO) << "Verified results against reference DB";
  }
}

bool AggregationFuzzer::compareEquivalentPlanResults(
    const std::vector<PlanWithSplits>& plans,
    bool customVerification,
    const std::shared_ptr<ResultVerifier>& customVerifier,
    int32_t maxDrivers,
    bool testWithSpilling) {
  try {
    auto firstPlan = plans.at(0).plan;
    auto resultOrError = execute(firstPlan);
    if (resultOrError.exceptionPtr) {
      ++stats_.numFailed;
    }

    const std::vector<std::shared_ptr<ResultVerifier>> customVerifiers{
        customVerifier};
    verifyReferenceResult(
        firstPlan, resultOrError, customVerification, customVerifiers);
    testPlans(
        plans,
        customVerification,
        customVerifiers,
        resultOrError,
        maxDrivers,
        testWithSpilling);
    if (!FLAGS_enable_oom_injection && resultOrError.result != nullptr &&
        customVerification && customVerifier != nullptr) {
      ++stats_.numCustomVerified;
    }

    return resultOrError.exceptionPtr != nullptr;
  } catch (...) {
    if (!reproPersistPath_.empty()) {
      persistReproInfo(plans, reproPersistPath_, skipReferenceFunctions_);
    }
    throw;
  }
}

bool AggregationFuzzer::verifyDistinctAggregation(
    const std::vector<std::string>& groupingKeys,
    const std::string& aggregate,
    const std::vector<std::string>& masks,
    const std::vector<RowVectorPtr>& input,
    const std::vector<core::ExprPtr>& projections,
    const RowVectorPtr& constantInputs,
    bool customVerification,
    const std::shared_ptr<ResultVerifier>& customVerifier) {
  const auto firstPlan =
      PlanBuilder()
          .setComplexConstants(constantInputs)
          .values(input)
          .projectExpressions(projections)
          .singleAggregation(groupingKeys, {aggregate}, masks)
          .planNode();

  if (customVerification) {
    if (customVerification && customVerifier != nullptr) {
      const auto& aggregationNode =
          std::dynamic_pointer_cast<const core::AggregationNode>(firstPlan);

      customVerifier->initialize(
          input,
          projections,
          groupingKeys,
          aggregationNode->aggregates()[0],
          aggregationNode->aggregateNames()[0]);
    }
  }

  SCOPE_EXIT {
    if (customVerification && customVerifier != nullptr) {
      customVerifier->reset();
    }
  };

  // Create all the plans upfront.
  std::vector<PlanWithSplits> plans;
  plans.push_back({firstPlan, {}});

  if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
    plans.push_back(
        {PlanBuilder()
             .setComplexConstants(constantInputs)
             .values(input)
             .projectExpressions(projections)
             .orderBy(groupingKeys, false)
             .streamingAggregation(
                 groupingKeys,
                 {aggregate},
                 masks,
                 core::AggregationNode::Step::kSingle,
                 false)
             .planNode(),
         {}});
  }

  // Alternate between using Values and TableScan node.

  std::shared_ptr<TempDirectoryPath> directory;
  const auto inputRowType = input[0]->rowType();
  if (isTableScanSupported(inputRowType) && vectorFuzzer_.coinToss(0.5)) {
    directory = TempDirectoryPath::create();
    auto splits = makeSplits(input, directory->getPath(), writerPool_);

    plans.push_back(
        {PlanBuilder()
             .setComplexConstants(constantInputs)
             .tableScan(inputRowType)
             .projectExpressions(projections)
             .singleAggregation(groupingKeys, {aggregate}, masks)
             .planNode(),
         splits});

    if (FLAGS_enable_streaming_aggregations && !groupingKeys.empty()) {
      plans.push_back(
          {PlanBuilder()
               .setComplexConstants(constantInputs)
               .tableScan(inputRowType)
               .projectExpressions(projections)
               .orderBy(groupingKeys, false)
               .streamingAggregation(
                   groupingKeys,
                   {aggregate},
                   masks,
                   core::AggregationNode::Step::kSingle,
                   false)
               .planNode(),
           splits});
    }
  }

  if (persistAndRunOnce_) {
    persistReproInfo(plans, reproPersistPath_, skipReferenceFunctions_);
  }

  // Distinct aggregation must run single-threaded or data must be partitioned
  // on group-by keys among threads.
  return compareEquivalentPlanResults(
      plans, customVerification, customVerifier, 1, false);
}

} // namespace
} // namespace facebook::velox::exec::test
