// (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

// Runs a DPP dataframe, e.g. the IG ROO preprocessing of the IG Reels e2e
// trainer, on local copies of its source files, once with Velox on the host
// and once with Velox Wave on the GPU, and compares the results with each
// other and with the output of DPP for the same files. Sequence Storage is
// answered from a recording of the DPP run (lookups.bin).
//
//   dpp_wave_check --dpp_session_id=<id> --plan_only
//       The Velox plan of the dataframe and which of its nodes Wave can run.
//       Reads no data.
//   dpp_wave_check --dataframe_json=df.json --input_files=a.nimble,b.nimble
//       --lookups=lookups.bin --reference_dir=ref [--max_rows=N]
//       Runs the dataframe with the recorded Sequence Storage results on host
//       and on Wave, and compares both with the DPP output in 'ref'.
//   --write_reference_dir=dir writes the host output in the format that
//       --reference_dir reads (one VectorSaver file per batch).

#include <filesystem>
#include <fstream>
#include <iostream>

#include <fmt/format.h>
#include <folly/String.h>
#include <gflags/gflags.h>

#include "common/init/Init.h"
#include "data_preproc/koski/UdfRegistry.h"
#include "datainfra/sequence/common/DppUtils.h"
#include "datainfra/sequence/common/VeloxUtils.h"
#include "koski/core/QueryConfigKeys.h"
#include "koski/core/SessionCtx.h"
#include "koski/cpp_dataframe/CoreDataframe.h"
#include "koski/udf/core/CoreFunctions.h"
#include "koski/velox/PlanConversion.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/connectors/hive/HiveConnectorSplit.h"
#include "velox/core/QueryCtx.h"
#include "velox/exec/tests/utils/AssertQueryBuilder.h"
#include "velox/experimental/fb_dpp/DppCompare.h"
#include "velox/experimental/fb_dpp/DppPlan.h"
#include "velox/experimental/fb_dpp/DppWaveFunctions.h"
#include "velox/experimental/fb_dpp/SequenceReplay.h"
#include "velox/experimental/wave/dwio/nimble/NimbleSplitReader.h"
#include "velox/experimental/wave/exec/ToWave.h"
#include "velox/experimental/wave/exec/WaveHiveDataSource.h"
#include "velox/expression/ConstantExpr.h"
#include "velox/expression/Expr.h"
#include "velox/vector/VectorSaver.h"

DEFINE_string(dpp_session_id, "", "DPP session of the dataframe");
DEFINE_string(
    dataframe_json,
    "",
    "The dataframe as JSON, as written by --save_dataframe_json");
DEFINE_string(
    save_dataframe_json,
    "",
    "Writes the dataframe of --dpp_session_id to this file, so that later "
    "runs do not depend on the session");
DEFINE_string(
    input_files,
    "",
    "Comma separated local Nimble files of the dataframe's source table");
DEFINE_string(
    lookups,
    "",
    "Sequence Storage recording (lookups.bin) to answer from. Empty for live "
    "Sequence Storage");
DEFINE_string(
    reference_dir,
    "",
    "Directory of the DPP output of the input files to compare with");
DEFINE_string(
    write_reference_dir,
    "",
    "Writes the output of the host run to this directory");
DEFINE_int64(max_rows, 1'000, "Rows of output to compare; 0 for all");
DEFINE_double(
    rand_value,
    0,
    "Value of rand() in both runs, so that they sample the same rows");
DEFINE_bool(keep_rand, false, "Keeps rand() as in DPP");
DEFINE_string(
    key_columns,
    "",
    "Comma separated output columns that identify a row; empty to match rows "
    "by all values");
DEFINE_bool(
    flatten_rows,
    true,
    "Takes the ROW values of the plan apart into columns, so that Wave can "
    "run the nodes that make and read them");
DEFINE_bool(plan_only, false, "Prints the plan and the Wave coverage only");
DEFINE_bool(print_plan, false, "Prints the Velox plan");
DEFINE_bool(
    print_values,
    false,
    "Prints the values of differing rows. These are training data");
DEFINE_string(mode, "both", "host, wave or both");

namespace facebook::velox::fb_dpp {

void registerCpuNimbleReader();

namespace {

constexpr const char* kConnectorId = "dpp-hive";

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  VELOX_USER_CHECK(in.good(), "Cannot read {}", path);
  return std::string(
      std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::shared_ptr<const koski::Dataframe> loadDataframe() {
  if (!FLAGS_dataframe_json.empty()) {
    return datainfra::sequence::common::DppUtils::deserializeDataframe(
        readFile(FLAGS_dataframe_json));
  }
  VELOX_USER_CHECK(
      !FLAGS_dpp_session_id.empty(),
      "Give --dpp_session_id or --dataframe_json");
  auto df = datainfra::sequence::common::DppUtils::getSessionDataframe(
      FLAGS_dpp_session_id);
  if (!FLAGS_save_dataframe_json.empty()) {
    std::ofstream(FLAGS_save_dataframe_json)
        << datainfra::sequence::common::DppUtils::serializeAsDataset(df);
  }
  return df;
}

core::PlanNodePtr toVeloxPlan(
    const koski::Dataframe& df,
    memory::MemoryPool& pool) {
  // As in the DPP workers: Velox evaluation, which translates the Koski
  // functions to their Velox forms, and the Velox Hive connector for the scan.
  df.getCtx()->setConfigOverrides(
      {{koski::core::kUseVeloxEval, "true"},
       {koski::core::kUseVeloxHiveConnector, "true"}});
  auto optimized = df.getOptimizedOp(&pool);
  std::unordered_map<koski::core::TypedOpPtr, core::PlanNodePtr> sources;
  std::unordered_map<int64_t, std::vector<core::PlanNodeId>> nodeIds;
  return koski::toVeloxPlanNode(
      pool,
      1,
      optimized,
      /*useHiveConnector=*/true,
      sources,
      nodeIds,
      /*testOnlyDeterministicMode=*/false,
      /*requireBarrierSupport=*/false);
}

void registerConnector() {
  registerCpuNimbleReader();
  connector::hive::HiveConnectorFactory factory;
  connector::ConnectorRegistry::global().insert(
      kConnectorId,
      factory.newConnector(
          kConnectorId,
          std::make_shared<config::ConfigBase>(
              std::unordered_map<std::string, std::string>()),
          nullptr));
  wave::WaveHiveDataSource::registerConnector();
  wave::NimbleSplitReader::registerFactory();
}

// Adds to 'names' the calls under 'expr' that Wave cannot run although it
// can run their arguments, and the unsupported special forms and constants.
void unsupportedParts(
    const exec::Expr& expr,
    std::map<std::string, int32_t>& names) {
  if (wave::isWaveSupported(expr)) {
    return;
  }
  bool inputsSupported = true;
  for (const auto& input : expr.inputs()) {
    if (!wave::isWaveSupported(*input)) {
      inputsSupported = false;
      unsupportedParts(*input, names);
    }
  }
  if (inputsSupported) {
    if (dynamic_cast<const exec::ConstantExpr*>(&expr)) {
      ++names["constant " + expr.type()->toString().substr(0, 40)];
    } else {
      ++names[expr.name()];
    }
  }
}

// Prints for each Filter and Project node of 'plan' how many of its
// expressions Wave can run, and what it cannot run.
void printWaveCoverage(
    const core::PlanNodePtr& plan,
    memory::MemoryPool& pool) {
  auto queryCtx = core::QueryCtx::create();
  core::ExecCtx execCtx(&pool, queryCtx.get());
  bool prefix = true;
  int32_t numOnWave = 0;
  for (const auto& node : planChain(plan)) {
    std::vector<core::TypedExprPtr> exprs;
    if (auto* project = dynamic_cast<const core::ProjectNode*>(node.get())) {
      exprs = project->projections();
    } else if (
        auto* filter = dynamic_cast<const core::FilterNode*>(node.get())) {
      exprs = {filter->filter()};
    } else {
      std::cout << fmt::format("{:<12} {}\n", node->id(), node->name());
      continue;
    }
    exec::ExprSet exprSet(exprs, &execCtx);
    int32_t supported = 0;
    std::map<std::string, int32_t> unsupported;
    for (const auto& expr : exprSet.exprs()) {
      if (wave::isWaveSupported(*expr)) {
        ++supported;
      } else {
        unsupportedParts(*expr, unsupported);
      }
    }
    const bool all = supported == exprSet.exprs().size();
    prefix = prefix && all;
    numOnWave += prefix;
    std::string missing;
    for (const auto& [name, count] : unsupported) {
      missing += fmt::format(" {}x{}", name, count);
    }
    std::cout << fmt::format(
        "{:<12} {:<8} {}/{} on Wave{}{}\n",
        node->id(),
        node->name(),
        supported,
        exprSet.exprs().size(),
        missing.empty() ? "" : ", not:",
        missing);
  }
  std::cout << fmt::format(
      "Wave can run the scan and the first {} Filter/Project nodes\n",
      numOnWave);
}

std::vector<std::shared_ptr<connector::ConnectorSplit>> makeSplits() {
  std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
  std::vector<std::string> files;
  folly::split(',', FLAGS_input_files, files, true);
  VELOX_USER_CHECK(!files.empty(), "Give --input_files");
  for (const auto& file : files) {
    splits.push_back(
        connector::hive::HiveConnectorSplitBuilder(file)
            .connectorId(kConnectorId)
            .fileFormat(dwio::common::FileFormat::NIMBLE)
            .build());
  }
  return splits;
}

struct RunResult {
  std::vector<RowVectorPtr> batches;
  std::shared_ptr<exec::Task> task;
  double seconds{0};
};

RunResult run(
    const core::PlanNodePtr& plan,
    const core::PlanNodeId& scanId,
    bool withWave) {
  auto adapters = exec::DriverFactory::adapters;
  if (!withWave) {
    exec::DriverFactory::adapters.clear();
  }
  SCOPE_EXIT {
    exec::DriverFactory::adapters = adapters;
  };
  RunResult result;
  const auto start = std::chrono::steady_clock::now();
  result.batches = exec::test::AssertQueryBuilder(plan)
                       .splits(scanId, makeSplits())
                       .results(result.task);
  result.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  return result;
}

// Prints the operators that ran on the host after the Wave part.
void printOperators(const exec::Task& task) {
  for (const auto& pipeline : task.taskStats().pipelineStats) {
    std::vector<std::string> operators;
    for (const auto& op : pipeline.operatorStats) {
      operators.push_back(fmt::format("{}:{}", op.operatorType, op.planNodeId));
    }
    std::cout << "operators: " << folly::join(" ", operators) << "\n";
  }
}

void writeReference(const std::vector<RowVectorPtr>& batches) {
  std::filesystem::create_directories(FLAGS_write_reference_dir);
  for (auto i = 0; i < batches.size(); ++i) {
    saveVectorToFile(
        batches[i].get(),
        fmt::format("{}/ref_{:05d}.vec", FLAGS_write_reference_dir, i).c_str());
  }
}

std::vector<RowVectorPtr> readReference(memory::MemoryPool& pool) {
  std::vector<std::string> paths;
  for (const auto& entry :
       std::filesystem::directory_iterator(FLAGS_reference_dir)) {
    if (entry.path().extension() == ".vec") {
      paths.push_back(entry.path());
    }
  }
  std::sort(paths.begin(), paths.end());
  std::vector<RowVectorPtr> batches;
  for (const auto& path : paths) {
    batches.push_back(
        std::dynamic_pointer_cast<RowVector>(
            restoreVectorFromFile(path.c_str(), &pool)));
  }
  return batches;
}

// Compares 'actual' with 'expected'. With 'allowExtra', 'actual' may have
// rows that 'expected' does not. With 'allowMissing', 'expected' may have rows
// that 'actual' does not.
bool report(
    const std::string& title,
    const std::vector<RowVectorPtr>& expected,
    const std::vector<RowVectorPtr>& actual,
    bool allowExtra,
    bool allowMissing = false) {
  CompareOptions options;
  folly::split(',', FLAGS_key_columns, options.keyColumns, true);
  options.printValues = FLAGS_print_values;
  auto comparison = compareRows(expected, actual, options);
  const bool equal = comparison.numMismatchedValues() == 0 &&
      (allowExtra || comparison.extra == 0) &&
      (allowMissing || comparison.missing == 0);
  std::cout << fmt::format(
      "{}: {}\n  {}\n",
      title,
      equal ? "MATCH" : "DIFFER",
      comparison.toString());
  return equal;
}

int32_t runCheck() {
  datainfra::sequence::common::initVelox();
  koski::core::initKoskiCore();
  // The core functions with their translations for Velox, e.g. of
  // make_named_row() to row_constructor().
  koski::udf::registerCoreFunctions();
  data_preproc::registerAllKoskiUdfs();
  wave::registerWave();
  registerDppWaveFunctions();
  auto pool = memory::memoryManager()->addLeafPool("dpp_wave_check");

  auto plan = toVeloxPlan(*loadDataframe(), *pool);
  core::PlanNodeId scanId;
  plan = retargetTableScan(plan, kConnectorId, scanId);
  if (!FLAGS_keep_rand) {
    plan = replaceRand(plan, FLAGS_rand_value);
  }
  if (FLAGS_flatten_rows) {
    plan = flattenRows(plan);
  }
  if (FLAGS_print_plan || FLAGS_plan_only) {
    std::cout << plan->toString(true, true) << "\n";
  }
  printWaveCoverage(plan, *pool);
  if (FLAGS_plan_only) {
    return 0;
  }
  if (FLAGS_max_rows > 0) {
    plan = limitRows(plan, FLAGS_max_rows);
  }
  registerConnector();
  std::shared_ptr<ReplayStats> replayStats;
  if (!FLAGS_lookups.empty()) {
    auto recording = std::make_shared<LookupRecording>(FLAGS_lookups);
    std::cout << fmt::format(
        "recording: {} scans, {} gets\n",
        recording->numScans(),
        recording->numGets());
    replayStats = installSequenceReplay(std::move(recording));
  }

  bool ok = true;
  RunResult host;
  RunResult gpu;
  if (FLAGS_mode != "wave") {
    host = run(plan, scanId, false);
    std::cout << fmt::format("host: {:.2f} s\n", host.seconds);
    if (!FLAGS_write_reference_dir.empty()) {
      writeReference(host.batches);
    }
  }
  if (FLAGS_mode != "host") {
    gpu = run(plan, scanId, true);
    std::cout << fmt::format("wave: {:.2f} s\n", gpu.seconds);
    printOperators(*gpu.task);
  }
  if (replayStats) {
    std::cout << fmt::format(
        "replayed scans {} (not recorded {}), gets {} (not recorded {})\n",
        replayStats->scans.load(),
        replayStats->scanMisses.load(),
        replayStats->gets.load(),
        replayStats->getMisses.load());
  }
  if (FLAGS_mode == "both") {
    ok &= report("wave vs host", host.batches, gpu.batches, false);
  }
  if (!FLAGS_reference_dir.empty()) {
    auto reference = readReference(*pool);
    // DPP sampled with rand(), the runs here with a constant, so the runs
    // may have rows that DPP dropped. Runs cut at --max_rows miss rows of
    // the reference.
    const bool allowExtra = !FLAGS_keep_rand || FLAGS_max_rows > 0;
    const bool allowMissing = FLAGS_max_rows > 0;
    if (FLAGS_mode != "wave") {
      ok &= report(
          "host vs DPP", reference, host.batches, allowExtra, allowMissing);
    }
    if (FLAGS_mode != "host") {
      ok &= report(
          "wave vs DPP", reference, gpu.batches, allowExtra, allowMissing);
    }
  }
  return ok ? 0 : 1;
}

} // namespace
} // namespace facebook::velox::fb_dpp

int main(int argc, char** argv) {
  facebook::initFacebook(&argc, &argv);
  return facebook::velox::fb_dpp::runCheck();
}
