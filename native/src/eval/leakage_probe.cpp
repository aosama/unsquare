#include "mixbench/leakage_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/checkpoint.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// Test B averages the losses of the first 64 predictions, as the Python probe does.
constexpr int kFirstPositionsForTestB = 64;

// Each block takes one forward pass for the original tokens, one for the
// shuffled tail, one for the primary random tail, one per extra split position,
// and one per prefix length.
int forward_passes_per_block(const LeakageProbeSettings& settings) {
  return 3 + static_cast<int>(settings.extra_split_positions.size()) +
         static_cast<int>(settings.prefix_lengths.size());
}

// Preserves non-finite readings instead of letting std::max(0.0, NaN) drop NaN.
double max_preserving_non_finite(double current_maximum, double candidate_delta) {
  if (!std::isfinite(current_maximum)) {
    return current_maximum;
  }
  if (!std::isfinite(candidate_delta)) {
    return candidate_delta;
  }
  return std::max(current_maximum, candidate_delta);
}

void validate_probe_inputs(const mx::array& token_blocks, const LeakageProbeSettings& settings) {
  if (token_blocks.ndim() != 2 || token_blocks.dtype() != mx::int32 || token_blocks.shape(0) < 1) {
    throw std::invalid_argument("the leakage probe expects int32 blocks of shape (block_count >= 1, block_length)");
  }
  const int block_length = token_blocks.shape(1);
  if (block_length <= kFirstPositionsForTestB || settings.split_position < 1 ||
      settings.split_position >= block_length) {
    throw std::invalid_argument("split_position must be in [1, block_length) and blocks longer than 64 tokens");
  }
  for (const int extra_split : settings.extra_split_positions) {
    if (extra_split < 1 || extra_split >= block_length) {
      throw std::invalid_argument("every extra split position must be in [1, block_length), got " +
                                  std::to_string(extra_split));
    }
  }
  if (settings.prefix_lengths.empty()) {
    throw std::invalid_argument("the leakage probe needs at least one prefix length");
  }
  for (const int prefix_length : settings.prefix_lengths) {
    if (prefix_length < 1 || prefix_length >= block_length) {
      throw std::invalid_argument("every prefix length must be in [1, block_length), got " +
                                  std::to_string(prefix_length));
    }
  }
}

std::vector<int32_t> host_token_ids(const mx::array& token_ids) {
  mx::array contiguous_ids = mx::contiguous(mx::astype(token_ids, mx::int32));
  mx::eval(contiguous_ids);
  return std::vector<int32_t>(contiguous_ids.data<int32_t>(), contiguous_ids.data<int32_t>() + contiguous_ids.size());
}

mx::array device_token_ids(const std::vector<int32_t>& token_ids, int block_length, mx::StreamOrDevice stream) {
  return mx::copy(mx::array(token_ids.begin(), {1, block_length}, mx::int32), stream);
}

// Test C input: the tokens after split_position in an order shared by every
// block (one seeded permutation, like the Python probe's single randperm).
std::vector<int32_t> with_shuffled_tail(std::vector<int32_t> token_ids, const std::vector<int>& tail_order,
                                        int split_position) {
  const std::vector<int32_t> original_tail(token_ids.begin() + split_position, token_ids.end());
  for (std::size_t tail_index = 0; tail_index < tail_order.size(); ++tail_index) {
    token_ids[static_cast<std::size_t>(split_position) + tail_index] =
        original_tail[static_cast<std::size_t>(tail_order[tail_index])];
  }
  return token_ids;
}

// Test D input: every token from split_position on replaced by a random id.
std::vector<int32_t> with_random_tail(std::vector<int32_t> token_ids, int split_position, int vocabulary_size,
                                      std::mt19937& generator) {
  std::uniform_int_distribution<int32_t> random_token(0, vocabulary_size - 1);
  for (std::size_t position = static_cast<std::size_t>(split_position); position < token_ids.size(); ++position) {
    token_ids[position] = random_token(generator);
  }
  return token_ids;
}

// Loss of predicting token t + 1 at each position t < position_count, for one block.
std::vector<double> loss_by_position(const mx::array& logits, const mx::array& token_ids, int position_count,
                                     mx::StreamOrDevice stream) {
  const int vocabulary_size = logits.shape(2);
  const mx::array predicting_logits = mx::slice(logits, {0, 0, 0}, {1, position_count, vocabulary_size}, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {1, position_count + 1}, stream);
  mx::array losses = mx::contiguous(mx::fast::cross_entropy(predicting_logits, next_tokens, stream), false, stream);
  mx::eval(losses);
  return std::vector<double>(losses.data<float>(), losses.data<float>() + losses.size());
}

double largest_change(const mx::array& first_logits, const mx::array& second_logits, int position_count,
                      mx::StreamOrDevice stream) {
  const int vocabulary_size = first_logits.shape(2);
  const mx::Shape window_end{1, position_count, vocabulary_size};
  const mx::array difference = mx::subtract(mx::slice(first_logits, {0, 0, 0}, window_end, stream),
                                            mx::slice(second_logits, {0, 0, 0}, window_end, stream), stream);
  mx::array largest = mx::max(mx::abs(difference, stream), stream);
  mx::eval(largest);
  return static_cast<double>(largest.item<float>());
}

struct BlockLosses {
  std::vector<double> original_by_position;  // positions [0, split)
  std::vector<double> shuffled_by_position;  // positions [0, split)
  double future_logit_change = 0;
  double prefix_logit_change = 0;
};

// One reporter tick per forward pass, so the ETA moves even for one big block.
struct ProbeProgress {
  ProgressReporter* reporter = nullptr;
  int completed_passes = 0;
  int total_passes = 0;

  void tick(const std::string& detail) {
    ++completed_passes;
    reporter->update(static_cast<double>(completed_passes) / static_cast<double>(total_passes), detail);
  }
};

mx::array forward(const Gpt2ModelSpec& spec, const NamedParameters& parameters, const mx::array& token_ids,
                  mx::StreamOrDevice stream) {
  return gpt2_logits(spec, parameters, token_ids, Gpt2ForwardOptions{}, stream);
}

double prefix_logit_change(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                           const std::vector<int32_t>& token_ids, const mx::array& full_logits,
                           const LeakageProbeSettings& settings, ProbeProgress& progress, mx::StreamOrDevice stream) {
  double largest_prefix_change = 0.0;
  for (const int prefix_length : settings.prefix_lengths) {
    const std::vector<int32_t> prefix_ids(token_ids.begin(), token_ids.begin() + prefix_length);
    const mx::array prefix_logits = forward(spec, parameters, device_token_ids(prefix_ids, prefix_length, stream), stream);
    largest_prefix_change =
        max_preserving_non_finite(largest_prefix_change, largest_change(prefix_logits, full_logits, prefix_length, stream));
    progress.tick("test E prefix " + std::to_string(prefix_length));
  }
  return largest_prefix_change;
}

BlockLosses measure_block(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                          const std::vector<int32_t>& token_ids, const std::vector<int>& tail_order,
                          const LeakageProbeSettings& settings, std::mt19937& tail_generator, ProbeProgress& progress,
                          mx::StreamOrDevice stream) {
  const int block_length = static_cast<int>(token_ids.size());
  const int split = settings.split_position;
  BlockLosses block;
  const mx::array original_ids = device_token_ids(token_ids, block_length, stream);
  const mx::array original_logits = forward(spec, parameters, original_ids, stream);
  block.original_by_position = loss_by_position(original_logits, original_ids, split, stream);
  progress.tick("tests A-C original");

  const mx::array shuffled_ids = device_token_ids(with_shuffled_tail(token_ids, tail_order, split), block_length, stream);
  block.shuffled_by_position =
      loss_by_position(forward(spec, parameters, shuffled_ids, stream), shuffled_ids, split, stream);
  progress.tick("test C shuffled tail");

  const mx::array random_tail_ids = device_token_ids(
      with_random_tail(token_ids, split, spec.architecture.vocabulary_size, tail_generator), block_length, stream);
  block.future_logit_change =
      largest_change(forward(spec, parameters, random_tail_ids, stream), original_logits, split, stream);
  progress.tick("test D random tail");

  for (const int extra_split : settings.extra_split_positions) {
    const mx::array extra_tail_ids = device_token_ids(
        with_random_tail(token_ids, extra_split, spec.architecture.vocabulary_size, tail_generator), block_length,
        stream);
    const double extra_delta =
        largest_change(forward(spec, parameters, extra_tail_ids, stream), original_logits, extra_split, stream);
    block.future_logit_change = max_preserving_non_finite(block.future_logit_change, extra_delta);
    progress.tick("test D random tail split " + std::to_string(extra_split));
  }

  block.prefix_logit_change = prefix_logit_change(spec, parameters, token_ids, original_logits, settings, progress, stream);
  return block;
}

double mean_of_range(const std::vector<double>& values, std::size_t value_count) {
  double sum_of_values = 0.0;
  for (std::size_t value_index = 0; value_index < value_count; ++value_index) {
    sum_of_values += values[value_index];
  }
  return sum_of_values / static_cast<double>(value_count);
}

// Accumulates per-position losses across blocks; the report averages over blocks first, as Python does.
void add_block(LeakageReport& report, std::vector<double>& original_sum, std::vector<double>& shuffled_sum,
               const BlockLosses& block) {
  for (std::size_t position = 0; position < original_sum.size(); ++position) {
    original_sum[position] += block.original_by_position[position];
    shuffled_sum[position] += block.shuffled_by_position[position];
  }
  report.future_logit_change = max_preserving_non_finite(report.future_logit_change, block.future_logit_change);
  report.prefix_logit_change = max_preserving_non_finite(report.prefix_logit_change, block.prefix_logit_change);
  ++report.block_count;
}

void finish_report(LeakageReport& report, std::vector<double> original_sum, std::vector<double> shuffled_sum) {
  for (std::size_t position = 0; position < original_sum.size(); ++position) {
    original_sum[position] /= static_cast<double>(report.block_count);
    shuffled_sum[position] /= static_cast<double>(report.block_count);
  }
  report.position0_loss = original_sum[0];
  report.first64_loss = mean_of_range(original_sum, std::min<std::size_t>(kFirstPositionsForTestB, original_sum.size()));
  report.original_loss_before_split = mean_of_range(original_sum, original_sum.size());
  report.shuffled_loss_before_split = mean_of_range(shuffled_sum, shuffled_sum.size());
}

}  // namespace

LeakageVerdict classify_leakage(const LeakageReport& report, const LeakageThresholds& thresholds) {
  const bool all_metrics_finite = std::isfinite(report.future_logit_change) && std::isfinite(report.position0_loss) &&
                                  std::isfinite(report.prefix_logit_change) && std::isfinite(report.first64_loss) &&
                                  std::isfinite(report.original_loss_before_split) &&
                                  std::isfinite(report.shuffled_loss_before_split);
  if (!all_metrics_finite) {
    return LeakageVerdict::NonFiniteOutput;
  }
  if (report.future_logit_change > thresholds.future_change_tolerance) {
    return LeakageVerdict::FutureTailMovesPast;
  }
  if (report.position0_loss < thresholds.honest_position0_loss_floor) {
    return LeakageVerdict::ReadsFutureAtPositionZero;
  }
  if (report.prefix_logit_change > thresholds.prefix_change_tolerance) {
    return LeakageVerdict::NotPrefixConsistent;
  }
  return LeakageVerdict::CausalConsistent;
}

std::string leakage_verdict(const LeakageReport& report, const LeakageThresholds& thresholds) {
  std::ostringstream verdict;
  verdict << std::fixed << std::setprecision(4);
  switch (classify_leakage(report, thresholds)) {
    case LeakageVerdict::NonFiniteOutput:
      verdict << "NON-FINITE (probe encountered NaN or Inf output)";
      break;
    case LeakageVerdict::FutureTailMovesPast:
      verdict << "LEAKS (future tail moves past logits by " << report.future_logit_change << ")";
      break;
    case LeakageVerdict::ReadsFutureAtPositionZero:
      verdict << "LEAKS (reads future)";
      break;
    case LeakageVerdict::NotPrefixConsistent:
      verdict << "NOT PREFIX-CONSISTENT (logits depend on total length, delta " << report.prefix_logit_change << ")";
      break;
    case LeakageVerdict::CausalConsistent:
      verdict << "causal-consistent";
      break;
  }
  return verdict.str();
}

bool is_causal_consistent(const LeakageReport& report, const LeakageThresholds& thresholds) {
  return classify_leakage(report, thresholds) == LeakageVerdict::CausalConsistent;
}

LeakageReport probe_leakage(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                            const mx::array& token_blocks, const LeakageProbeSettings& settings, std::ostream& output,
                            mx::StreamOrDevice stream) {
  validate_probe_inputs(token_blocks, settings);
  const int block_count = token_blocks.shape(0);
  const int block_length = token_blocks.shape(1);
  const std::vector<int> tail_order = seeded_block_order(block_length - settings.split_position, settings.shuffle_seed);
  std::mt19937 tail_generator(settings.tail_seed);
  ProgressReporter reporter("leakage", output, true);
  ProbeProgress progress{&reporter, 0, block_count * forward_passes_per_block(settings)};
  LeakageReport report;
  std::vector<double> original_sum(static_cast<std::size_t>(settings.split_position), 0.0);
  std::vector<double> shuffled_sum(original_sum.size(), 0.0);
  for (int block_index = 0; block_index < block_count; ++block_index) {
    const std::vector<int32_t> token_ids = host_token_ids(gather_token_blocks(token_blocks, {block_index}, stream));
    add_block(report, original_sum, shuffled_sum,
              measure_block(spec, parameters, token_ids, tail_order, settings, tail_generator, progress, stream));
  }
  finish_report(report, std::move(original_sum), std::move(shuffled_sum));
  return report;
}

std::string format_leakage_report(const std::string& model_name, const LeakageReport& report,
                                  const LeakageThresholds& thresholds) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(4) << model_name << " (" << report.block_count << " blocks):\n"
       << "  A. loss at position 0 (no context; honest ~6-8): " << report.position0_loss << "\n"
       << "  B. mean loss, first 64 positions:                 " << report.first64_loss << "\n"
       << "  C. loss before split, orig vs future-shuffled:    " << report.original_loss_before_split << " vs "
       << report.shuffled_loss_before_split << " (delta "
       << (report.shuffled_loss_before_split - report.original_loss_before_split) << ")\n"
       << std::setprecision(6)
       << "  D. past-logit change when tail randomized:        " << report.future_logit_change
       << " (strictly causal: 0)\n"
       << "  E. logit change when only a prefix is given:      " << report.prefix_logit_change
       << " (prefix-consistent: ~0)\n"
       << "  -> " << leakage_verdict(report, thresholds);
  return text.str();
}

LeakageReport run_leakage_probe(const ExperimentConfig& experiment, std::ostream& output) {
  apply_compute_config(experiment);
  const mx::Device device = device_of(experiment);
  const LeakageProbeConfig& leakage = require_leakage(experiment);
  const std::shared_ptr<const TokenMixer> mixer = mixer_for_experiment(experiment, leakage.mixer_name);
  ImportedGpt2 model;
  if (leakage.checkpoint_path.empty()) {
    model = load_gpt2_with_mixer(experiment, *mixer, device);
  } else {
    model.parameters = load_training_checkpoint(leakage.checkpoint_path).parameters;
    model.architecture = read_gpt2_architecture(model.parameters, require_gpt2_source(experiment).head_count);
  }
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  const mx::array& split_blocks = leakage.split == "train"        ? blocks.train
                                  : leakage.split == "validation" ? blocks.validation
                                                                  : blocks.test;
  if (leakage.block_count > split_blocks.shape(0)) {
    throw std::invalid_argument("leakage block_count exceeds the " + leakage.split + " split");
  }
  const mx::array probed_blocks = mx::slice(split_blocks, {0, 0}, {leakage.block_count, split_blocks.shape(1)}, device);
  LeakageProbeSettings settings;
  settings.split_position = leakage.split_position;
  settings.prefix_lengths = leakage.prefix_lengths;
  const LeakageReport report =
      probe_leakage(Gpt2ModelSpec{model.architecture, mixer}, model.parameters, probed_blocks, settings, output, device);
  // Without a checkpoint the model is GPT-2's pretrained weights warm-started into the
  // mixer: pretrained for softmax attention, an all-pass (untrained) gate for SPECTRE.
  const std::string weights_label =
      leakage.checkpoint_path.empty() ? " (Hugging Face GPT-2 weights)" : " (" + leakage.checkpoint_path + ")";
  write_progress_line(output, format_leakage_report(mixer->name() + weights_label, report));
  return report;
}

}  // namespace mixbench
