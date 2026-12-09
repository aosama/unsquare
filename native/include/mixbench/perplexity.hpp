#pragma once

#include <cstdint>
#include <ostream>

#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/token_blocks.hpp"

namespace mixbench {

// Token-level perplexity is exp(mean next-token negative log likelihood).
// The sum is accumulated in double on the host so a long split does not
// collapse into one float32 add.
struct PerplexityMeasurement {
  double mean_negative_log_likelihood = 0;
  double perplexity = 0;
  std::int64_t predicted_token_count = 0;
};

// token_blocks is (block_count, block_length) int32. The last partial batch is
// included. Prints percent, elapsed and ETA at least every five seconds.
PerplexityMeasurement measure_perplexity(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mlx::core::array& token_blocks, int micro_batch, std::ostream& output,
                                         mlx::core::StreamOrDevice stream = {},
                                         mlx::core::Dtype compute_dtype = mlx::core::float32);

// Applies the compute section (device and matmul precision), loads the config's
// weights (a checkpoint, or Hugging Face weights transplanted to the configured
// mixer) and measures the requested split.
PerplexityMeasurement run_evaluation(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
