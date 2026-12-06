#include "mixbench/generation_run.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>

#include "mixbench/generation_models.hpp"
#include "mixbench/generation_report.hpp"
#include "mixbench/gpt2_detokenizer.hpp"
#include "mixbench/gpt2_tokenizer.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/report_file.hpp"
#include "mixbench/text_generation.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// Progress is counted in planned tokens (models x prompts x max_new_tokens). A continuation that stops
// early at the context limit is topped up to its planned share, so the fraction reaches 1 exactly.
class GenerationProgressTracker : public GenerationProgressObserver {
 public:
  GenerationProgressTracker(ProgressReporter& reporter, std::int64_t planned_token_count)
      : reporter_(reporter), planned_token_count_(planned_token_count) {}

  void begin_continuation(const std::string& model_name, int prompt_number, int max_new_tokens) {
    continuation_label_ = model_name + ", prompt " + std::to_string(prompt_number);
    continuation_end_count_ = finished_token_count_ + max_new_tokens;
  }

  void on_token_generated() override {
    ++finished_token_count_;
    report();
  }

  void finish_continuation() {
    finished_token_count_ = continuation_end_count_;
    report();
  }

 private:
  void report() {
    if (planned_token_count_ <= 0) {
      return;
    }
    reporter_.update(static_cast<double>(finished_token_count_) / static_cast<double>(planned_token_count_),
                     continuation_label_ + ", tokens " + std::to_string(finished_token_count_) + "/" +
                         std::to_string(planned_token_count_));
  }

  ProgressReporter& reporter_;
  std::int64_t planned_token_count_;
  std::int64_t finished_token_count_ = 0;
  std::int64_t continuation_end_count_ = 0;
  std::string continuation_label_;
};

// The setup list says how the text was made, so a reader of the file alone can tell the models apart.
std::vector<std::string> setup_lines(const ExperimentConfig& experiment, const GenerationConfig& generation) {
  std::vector<std::string> setup_description_lines;
  setup_description_lines.push_back(
      "Sampling: " + sampling_description(generation.sampling, generation.max_new_tokens, generation.seed));
  setup_description_lines.push_back(std::string("Device: ") +
                                    (experiment.compute.device == ComputeDeviceKind::Gpu ? "gpu" : "cpu"));
  for (const GenerationModelConfig& model_config : generation.models) {
    setup_description_lines.push_back("**" + escape_markdown_text(model_config.display_name) +
                                      "**: " + model_description(model_config));
  }
  return setup_description_lines;
}

std::vector<std::vector<std::int32_t>> encode_prompts(Gpt2Tokenizer& tokenizer, const GenerationConfig& generation) {
  std::vector<std::vector<std::int32_t>> prompt_token_ids;
  for (const std::string& prompt_text : generation.prompts) {
    prompt_token_ids.push_back(tokenizer.encode(prompt_text));
  }
  return prompt_token_ids;
}

struct PromptDecodeMetrics {
  double decode_seconds = 0.0;
  std::size_t max_state_bytes = 0;
  int generated_tokens = 0;
};

ModelContinuation continue_prompt(const GenerationModel& model, const GenerationConfig& generation,
                                  const std::vector<std::int32_t>& prompt_token_ids, int prompt_index,
                                  const Gpt2Detokenizer& detokenizer, GenerationProgressTracker& progress_tracker,
                                  PromptDecodeMetrics& metrics, mx::StreamOrDevice stream) {
  NextTokenSampler sampler(generation.sampling, sampling_seed_for_prompt(generation.seed, prompt_index));
  const GeneratedContinuation continuation = generate_continuation(
      model.spec, model.parameters, prompt_token_ids, generation.max_new_tokens, sampler, &progress_tracker, stream);
  progress_tracker.finish_continuation();
  metrics.decode_seconds += continuation.decode_seconds;
  metrics.max_state_bytes = std::max(metrics.max_state_bytes, continuation.state_bytes);
  metrics.generated_tokens += static_cast<int>(continuation.token_ids.size());
  ModelContinuation model_continuation;
  model_continuation.continuation_text = replace_invalid_utf8(detokenizer.decode_bytes(continuation.token_ids));
  model_continuation.generated_token_count = static_cast<int>(continuation.token_ids.size());
  model_continuation.stopped_at_context_limit = continuation.stop_reason == GenerationStopReason::ContextFull;
  return model_continuation;
}

std::string format_decode_telemetry(const std::string& display_name, const PromptDecodeMetrics& model_decode_metrics) {
  const double tokens_per_second = model_decode_metrics.decode_seconds > 0.0
                                       ? static_cast<double>(model_decode_metrics.generated_tokens) /
                                             model_decode_metrics.decode_seconds
                                       : 0.0;
  const double state_mib = static_cast<double>(model_decode_metrics.max_state_bytes) / (1024.0 * 1024.0);
  std::ostringstream telemetry_stream;
  telemetry_stream << "decode " << display_name << ": " << model_decode_metrics.generated_tokens
                   << " generated tokens in " << std::fixed << std::setprecision(2)
                   << model_decode_metrics.decode_seconds << "s prefill+decode (" << std::setprecision(1)
                   << tokens_per_second << " tok/s), peak state " << std::setprecision(2) << state_mib << " MiB";
  return telemetry_stream.str();
}

// One model is loaded at a time and released before the next, so the comparison needs the memory of a
// single GPT-2, whatever the number of models.
void run_every_model(const ExperimentConfig& experiment, const GenerationConfig& generation,
                     const std::vector<std::vector<std::int32_t>>& prompt_token_ids, const Gpt2Detokenizer& detokenizer,
                     GenerationProgressTracker& progress_tracker, GenerationReport& report, std::ostream& output) {
  const mx::Device device = device_of(experiment);
  for (const GenerationModelConfig& model_config : generation.models) {
    const GenerationModel model = load_generation_model(experiment, model_config, device);
    PromptDecodeMetrics model_decode_metrics;
    for (std::size_t prompt_index = 0; prompt_index < prompt_token_ids.size(); ++prompt_index) {
      progress_tracker.begin_continuation(model_config.display_name, static_cast<int>(prompt_index) + 1,
                                          generation.max_new_tokens);
      ModelContinuation model_continuation =
          continue_prompt(model, generation, prompt_token_ids[prompt_index], static_cast<int>(prompt_index),
                          detokenizer, progress_tracker, model_decode_metrics, device);
      model_continuation.model_name = model_config.display_name;
      report.prompt_comparisons[prompt_index].continuations.push_back(std::move(model_continuation));
    }
    write_progress_line(output, format_decode_telemetry(model_config.display_name, model_decode_metrics));
  }
}

}  // namespace

std::string run_text_generation(const ExperimentConfig& experiment, std::ostream& output) {
  apply_compute_config(experiment);
  const GenerationConfig& generation = require_generation(experiment);
  require_gpt2_source(experiment);
  const Gpt2TokenIdBySymbol token_id_by_symbol = load_gpt2_vocabulary(generation.vocabulary_path);
  Gpt2Tokenizer tokenizer(token_id_by_symbol, load_gpt2_merges(generation.merges_path));
  const Gpt2Detokenizer detokenizer(token_id_by_symbol);
  const std::vector<std::vector<std::int32_t>> prompt_token_ids = encode_prompts(tokenizer, generation);

  GenerationReport report;
  report.setup_lines = setup_lines(experiment, generation);
  for (const std::string& prompt_text : generation.prompts) {
    report.prompt_comparisons.push_back(PromptComparison{prompt_text, {}});
  }
  const std::int64_t planned_token_count = static_cast<std::int64_t>(generation.models.size()) *
                                           static_cast<std::int64_t>(generation.prompts.size()) *
                                           generation.max_new_tokens;
  ProgressReporter reporter("generate", output, true);
  GenerationProgressTracker progress_tracker(reporter, planned_token_count);
  run_every_model(experiment, generation, prompt_token_ids, detokenizer, progress_tracker, report, output);

  const std::string markdown = generation_markdown(report);
  const std::filesystem::path output_path(generation.output_path);
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }
  write_report_file(output_path, markdown);
  write_progress_line(output, markdown);
  write_progress_line(output, "wrote " + output_path.string());
  return markdown;
}

}  // namespace mixbench
