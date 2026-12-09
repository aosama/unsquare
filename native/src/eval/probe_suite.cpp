#include "mixbench/probe_suite.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <memory>
#include <vector>

#include "mixbench/induction_probe.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/mqar_probe.hpp"
#include "mixbench/position_loss_probe.hpp"
#include "mixbench/probe_report.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/report_file.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// References are plain softmax attention (pretrained or a control checkpoint). They are built from an
// empty methods map so that a re-learned-softmax subject's `methods.softmax` section cannot re-initialize them.
std::vector<ProbeReferenceModel> load_references(const ExperimentConfig& experiment,
                                                 const PositionLossProbeConfig& position_loss) {
  const std::shared_ptr<const TokenMixer> softmax_mixer = make_token_mixer("softmax", {});
  std::vector<ProbeReferenceModel> references;
  for (const ReferenceModelConfig& reference : position_loss.references) {
    // Load reference weights on CPU/unified memory so multi-reference probes fit
    // on low-VRAM CUDA GPUs without changing GPU forward/KL execution.
    LoadedModel model = load_model(experiment, softmax_mixer, reference.checkpoint_path, mx::Device::cpu);
    references.push_back({reference.label, std::move(model.spec), std::move(model.parameters)});
  }
  return references;
}

// Heartbeats stay on stdout; the Markdown is appended to `outcome` and printed once at the end.
void run_induction_section(const ProbeSuiteConfig& suite, const LoadedModel& subject,
                           const std::filesystem::path& output_directory, std::ostream& output,
                           mx::StreamOrDevice stream, ProbeSuiteOutcome& outcome) {
  const std::vector<InductionResult> induction_rows =
      run_induction_probe(subject.spec, subject.parameters, *suite.induction, suite.seed, output, stream);
  write_report_file(output_directory / "induction.csv", induction_csv(induction_rows));
  if (!suite.induction->control) {
    outcome.markdown += induction_markdown(induction_rows, nullptr) + "\n";
    return;
  }
  const InductionControlVerdict verdict = check_induction_control(induction_rows, *suite.induction->control);
  outcome.induction_control_held = verdict.control_held;
  outcome.markdown += induction_markdown(induction_rows, &verdict) + "\n";
}

// The gate asks whether MQAR on GPT-2 can measure recall at all, so only the pretrained teacher's
// accuracy answers it (#25); applied to a converted model, a low score would wrongly blame the probe.
void run_mqar_section(const ExperimentConfig& experiment, const ProbeSuiteConfig& suite,
                      const LoadedModel& subject, const std::filesystem::path& output_directory,
                      std::ostream& output, mx::StreamOrDevice stream, ProbeSuiteOutcome& outcome) {
  const std::vector<MqarResult> mqar_rows =
      run_mqar_probe(subject.spec, subject.parameters, *suite.mqar, suite.seed, output, stream);
  if (probe_subject_is_pretrained_teacher(suite, experiment.method_sections)) {
    outcome.mqar_informative = mqar_is_informative(mqar_rows, *suite.mqar);
  }
  write_report_file(output_directory / "mqar.csv", mqar_csv(mqar_rows));
  outcome.markdown += mqar_markdown(mqar_rows, *suite.mqar, outcome.mqar_informative) + "\n";
}

void run_position_loss_section(const ExperimentConfig& experiment, const ProbeSuiteConfig& suite,
                               const LoadedModel& subject, const std::filesystem::path& output_directory,
                               std::ostream& output, mx::StreamOrDevice stream, ProbeSuiteOutcome& outcome) {
  const PositionLossProbeConfig& position_loss = *suite.position_loss;
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  const mx::array& split_blocks = select_token_split(blocks, position_loss.split);
  const std::vector<ProbeReferenceModel> references = load_references(experiment, position_loss);
  const PositionLossReport report =
      measure_position_loss(subject.spec, subject.parameters, references, split_blocks,
                            std::min(position_loss.block_count, split_blocks.shape(0)), position_loss.micro_batch,
                            output, stream);
  write_report_file(output_directory / "position_loss.csv", position_loss_csv(report));
  outcome.markdown += position_loss_markdown(report, position_loss.bucket_edges) + "\n";
}

}  // namespace

bool probe_subject_is_pretrained_teacher(const ProbeSuiteConfig& suite, const MethodSections& method_sections) {
  return suite.mixer_name == "softmax" && suite.checkpoint_path.empty() && !method_sections.contains("softmax");
}

ProbeSuiteOutcome run_probe_suite(const ExperimentConfig& experiment, std::ostream& output) {
  apply_compute_config(experiment);
  const mx::Device device = device_of(experiment);
  const ProbeSuiteConfig& suite = require_probes(experiment);
  const std::filesystem::path output_directory(suite.output_directory);
  std::filesystem::create_directories(output_directory);
  const LoadedModel subject =
      load_model(experiment, mixer_for_experiment(experiment, suite.mixer_name), suite.checkpoint_path, device);
  ProbeSuiteOutcome outcome;
  const std::string weights_description = suite.checkpoint_path.empty() ? "pretrained weights" : suite.checkpoint_path;
  outcome.markdown = "# Probes: " + suite.mixer_name + " (" + weights_description + ")\n\n";
  if (suite.induction) {
    run_induction_section(suite, subject, output_directory, output, device, outcome);
  }
  if (suite.mqar) {
    run_mqar_section(experiment, suite, subject, output_directory, output, device, outcome);
  }
  if (suite.position_loss) {
    mx::clear_cache();
    run_position_loss_section(experiment, suite, subject, output_directory, output, device, outcome);
  }
  write_report_file(output_directory / "probes.md", outcome.markdown);
  write_progress_line(output, outcome.markdown);
  return outcome;
}

}  // namespace mixbench
