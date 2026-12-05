#include "mixbench/position_loss_probe.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "mixbench/logit_divergence.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// Per-position sums over the batch axis, added into `sums` on the host in double so a long split does
// not collapse into float32 adds.
void add_batch_sums(std::vector<double>& sums, const mx::array& per_position, mx::StreamOrDevice stream) {
  mx::array column_sums = mx::contiguous(mx::sum(mx::astype(per_position, mx::float32, stream), 0, false, stream));
  mx::eval(column_sums);
  const float* host_sums = column_sums.data<float>();
  for (std::size_t position = 0; position < sums.size(); ++position) {
    sums[position] += static_cast<double>(host_sums[position]);
  }
}

// (batch, tokens - 1, vocabulary): the logits that predict a next token, without the last position.
mx::array predicting_logits(const mx::array& logits, mx::StreamOrDevice stream) {
  return mx::slice(logits, {0, 0, 0}, {logits.shape(0), logits.shape(1) - 1, logits.shape(2)}, stream);
}

std::vector<double> means_of(const std::vector<double>& sums, int block_count) {
  std::vector<double> means(sums.size());
  for (std::size_t position = 0; position < sums.size(); ++position) {
    means[position] = sums[position] / static_cast<double>(block_count);
  }
  return means;
}

void validate_position_loss_inputs(const mx::array& token_blocks, int block_count, int micro_batch) {
  if (token_blocks.ndim() != 2 || token_blocks.dtype() != mx::int32 || token_blocks.shape(1) < 2 ||
      block_count < 1 || micro_batch < 1 || block_count > token_blocks.shape(0)) {
    throw std::invalid_argument(
        "position loss expects int32 blocks (rows >= block_count, length >= 2) and positive counts");
  }
}

// The shared KL accepts any (..., vocabulary) rank; the probe keeps its own (batch, tokens, vocabulary)
// check because its per-position sums assume exactly one batch axis before the positions.
mx::array reference_kl_by_position(const mx::array& reference_logits, const mx::array& subject_logits,
                                   mx::StreamOrDevice stream) {
  if (reference_logits.ndim() != 3 || subject_logits.ndim() != 3) {
    throw std::invalid_argument("the position-loss KL needs (batch, tokens, vocabulary) logits");
  }
  return teacher_student_kl_per_position_inference(predicting_logits(reference_logits, stream),
                                                   predicting_logits(subject_logits, stream), stream);
}

std::string bucket_label(int first_position, int stop_position) {
  return std::to_string(first_position) + "-" + std::to_string(stop_position - 1);
}

}  // namespace

PositionLossReport measure_position_loss(const Gpt2ModelSpec& subject_spec, const NamedParameters& subject_parameters,
                                         const std::vector<ProbeReferenceModel>& references,
                                         const mx::array& token_blocks, int block_count, int micro_batch,
                                         std::ostream& output, mx::StreamOrDevice stream) {
  validate_position_loss_inputs(token_blocks, block_count, micro_batch);
  const std::size_t position_count = static_cast<std::size_t>(token_blocks.shape(1) - 1);
  std::vector<double> nll_sums(position_count, 0.0);
  std::vector<std::vector<double>> kl_sums(references.size(), std::vector<double>(position_count, 0.0));
  ProgressReporter reporter("position-loss", output, true);
  for (int first_block = 0; first_block < block_count; first_block += micro_batch) {
    const int batch_count = std::min(micro_batch, block_count - first_block);
    std::vector<int> block_indices(static_cast<std::size_t>(batch_count));
    for (int batch_index = 0; batch_index < batch_count; ++batch_index) {
      block_indices[static_cast<std::size_t>(batch_index)] = first_block + batch_index;
    }
    const mx::array token_ids = gather_token_blocks(token_blocks, block_indices, stream);
    const mx::array subject_logits = gpt2_logits(subject_spec, subject_parameters, token_ids, Gpt2ForwardOptions{}, stream);
    const mx::array targets = mx::slice(token_ids, {0, 1}, {batch_count, token_ids.shape(1)}, stream);
    add_batch_sums(nll_sums, mx::fast::cross_entropy(predicting_logits(subject_logits, stream), targets, stream), stream);
    for (std::size_t reference_index = 0; reference_index < references.size(); ++reference_index) {
      const ProbeReferenceModel& reference = references[reference_index];
      const mx::array reference_logits =
          gpt2_logits(reference.spec, reference.parameters, token_ids, Gpt2ForwardOptions{}, stream);
      add_batch_sums(kl_sums[reference_index], reference_kl_by_position(reference_logits, subject_logits, stream),
                     stream);
    }
    const int blocks_finished = first_block + batch_count;
    reporter.update(static_cast<double>(blocks_finished) / block_count,
                    "blocks " + std::to_string(blocks_finished) + "/" + std::to_string(block_count));
  }
  PositionLossReport report;
  report.block_count = block_count;
  report.mean_nll_by_position = means_of(nll_sums, block_count);
  for (std::size_t reference_index = 0; reference_index < references.size(); ++reference_index) {
    report.reference_divergences.push_back(
        {references[reference_index].label, means_of(kl_sums[reference_index], block_count)});
  }
  return report;
}

std::vector<PositionBucket> bucket_position_means(const std::vector<double>& mean_by_position,
                                                  const std::vector<int>& bucket_edges) {
  if (mean_by_position.empty() || bucket_edges.empty()) {
    throw std::invalid_argument("bucketing needs a non-empty series and at least one edge");
  }
  const int position_count = static_cast<int>(mean_by_position.size());
  std::vector<PositionBucket> buckets;
  int first_position = 0;
  for (const int edge : bucket_edges) {
    if (edge <= first_position) {
      throw std::invalid_argument("bucket edges must be positive and strictly increasing");
    }
    const int stop_position = std::min(edge, position_count);
    if (first_position < position_count) {
      double sum_of_means = 0.0;
      for (int position = first_position; position < stop_position; ++position) {
        sum_of_means += mean_by_position[static_cast<std::size_t>(position)];
      }
      buckets.push_back({bucket_label(first_position, stop_position), first_position, stop_position,
                         sum_of_means / static_cast<double>(stop_position - first_position)});
    }
    first_position = edge;
  }
  return buckets;
}

std::string position_loss_csv(const PositionLossReport& report) {
  std::ostringstream document;
  document << std::setprecision(9) << "position,mean_nll";
  for (const ReferenceDivergence& divergence : report.reference_divergences) {
    document << ",kl_to_" << divergence.label;
  }
  document << '\n';
  for (std::size_t position = 0; position < report.mean_nll_by_position.size(); ++position) {
    document << position << ',' << report.mean_nll_by_position[position];
    for (const ReferenceDivergence& divergence : report.reference_divergences) {
      document << ',' << divergence.mean_kl_by_position[position];
    }
    document << '\n';
  }
  return document.str();
}

}  // namespace mixbench
