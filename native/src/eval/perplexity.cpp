#include "mixbench/perplexity.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/host_reduction.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/progress_reporter.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

double next_token_negative_log_likelihood(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                          const mx::array& token_ids, mx::StreamOrDevice stream,
                                          mx::Dtype compute_dtype) {
  Gpt2ForwardOptions options;
  options.compute_dtype = compute_dtype;
  const mx::array logits = gpt2_logits(spec, parameters, token_ids, options, stream);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const mx::array next_logits = mx::slice(
      logits, {0, 0, 0}, {batch_size, sequence_length - 1, spec.architecture.vocabulary_size}, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  return host_sum(mx::astype(mx::fast::cross_entropy(next_logits, next_tokens, stream), mx::float32, stream), stream);
}

}  // namespace

PerplexityMeasurement measure_perplexity(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mx::array& token_blocks, int micro_batch, std::ostream& output,
                                         mx::StreamOrDevice stream, mx::Dtype compute_dtype) {
  if (micro_batch < 1) {
    throw std::invalid_argument("micro_batch must be positive");
  }
  if (token_blocks.ndim() != 2 || token_blocks.dtype() != mx::int32 || token_blocks.shape(0) < 1 ||
      token_blocks.shape(1) < 2) {
    throw std::invalid_argument("perplexity expects int32 blocks of shape (block_count, sequence >= 2)");
  }
  const int block_count = token_blocks.shape(0);
  const int predicted_tokens_per_block = token_blocks.shape(1) - 1;
  ProgressReporter reporter("eval", output, true);
  double negative_log_likelihood_sum = 0.0;
  for (int block_start = 0; block_start < block_count; block_start += micro_batch) {
    const int batch_count = std::min(micro_batch, block_count - block_start);
    std::vector<int> block_indices(static_cast<std::size_t>(batch_count));
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
      block_indices[static_cast<std::size_t>(batch_index)] = block_start + batch_index;
    }
    const mx::array token_ids = gather_token_blocks(token_blocks, block_indices, stream);
    negative_log_likelihood_sum +=
        next_token_negative_log_likelihood(spec, parameters, token_ids, stream, compute_dtype);
    const int blocks_finished = block_start + batch_count;
    reporter.update(static_cast<double>(blocks_finished) / static_cast<double>(block_count),
                    "blocks " + std::to_string(blocks_finished) + "/" + std::to_string(block_count));
  }
  if (!std::isfinite(negative_log_likelihood_sum)) {
    throw std::runtime_error("perplexity sum is not finite");
  }
  PerplexityMeasurement measurement;
  measurement.predicted_token_count = static_cast<std::int64_t>(block_count) * predicted_tokens_per_block;
  measurement.mean_negative_log_likelihood =
      negative_log_likelihood_sum / static_cast<double>(measurement.predicted_token_count);
  measurement.perplexity = std::exp(measurement.mean_negative_log_likelihood);
  return measurement;
}

PerplexityMeasurement run_evaluation(const ExperimentConfig& experiment, std::ostream& output) {
  apply_compute_config(experiment);
  const mx::Device device = device_of(experiment);
  const EvaluationConfig& evaluation = require_evaluation(experiment);
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  const LoadedModel model =
      load_model(experiment, mixer_for_experiment(experiment, evaluation.mixer_name), evaluation.checkpoint_path, device);
  const PerplexityMeasurement measurement =
      measure_perplexity(model.spec, model.parameters, select_token_split(blocks, evaluation.split),
                         evaluation.micro_batch, output, device, compute_dtype_of(experiment));
  std::ostringstream summary_line;
  summary_line << evaluation.split << " mean nll " << measurement.mean_negative_log_likelihood << " perplexity "
               << measurement.perplexity << " tokens " << measurement.predicted_token_count;
  write_progress_line(output, summary_line.str());
  return measurement;
}

}  // namespace mixbench
