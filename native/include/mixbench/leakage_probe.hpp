#pragma once

#include <ostream>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// The causality probe (Issue #5, T4.1), a port of research/spectre_research/leakage.py
// that works for any TokenMixer. Every attention replacement must pass it before
// its perplexity is compared: the SPECTRE paper's own math looked excellent
// because it read future tokens.
//
//   A. Loss at position 0. A causal model sees one token and pays near-unigram
//      cost; a score near 0 means token 1 is being read from somewhere.
//   B. Mean loss over the first 64 positions, where an honest model is worst.
//   C. Loss on tokens 1..split with every token after `split` shuffled. Catches
//      broad-window leakage; blind to pure one-step copying.
//   D. Future invariance: replace every token from `split` on with random ones
//      and take the largest logit change at positions < split. Strictly causal is 0.
//   E. Prefix consistency: model(x[:, :k]) against model(x)[:, :k] for each k.
//      Catches a layout that depends on the total length, which A-D cannot see.
struct LeakageProbeSettings {
  int split_position = 256;
  // Additional split positions checked by Test D (e.g. non-power-of-two splits
  // that fall inside a chunk boundary so intra-chunk leakage cannot hide).
  std::vector<int> extra_split_positions;
  // Not multiples of 256 on purpose: cutting inside a chunk is where a
  // length-relative layout shows up.
  std::vector<int> prefix_lengths{300, 600, 777};
  unsigned shuffle_seed = 7;
  unsigned tail_seed = 11;
  mlx::core::Dtype compute_dtype = mlx::core::float32;
};

// Verdict thresholds. Test D stays at the Python probe's 1e-4: on stock GPT-2
// that change is 0 on CPU and GPU, so a nonzero tail really is a future read.
// Test E is wider. A GPU float32 GEMM for some row counts does not match the
// slice of a longer product, and twelve GPT-2 layers turn a ~1e-5 matmul gap
// into a ~6e-3 logit gap. The length-relative chunk layout this test exists
// to catch moved logits by ~2. 1e-1 sits between those, so rounding does not
// block a causal mixer and a layout bug still fails.
struct LeakageThresholds {
  double future_change_tolerance = 1e-4;
  double prefix_change_tolerance = 1e-1;
  // Below this the model predicts token 1 from token 0 alone better than any causal model can.
  double honest_position0_loss_floor = 1.0;
};

struct LeakageReport {
  int block_count = 0;
  double position0_loss = 0;
  double first64_loss = 0;
  double original_loss_before_split = 0;
  double shuffled_loss_before_split = 0;
  double future_logit_change = 0;
  double prefix_logit_change = 0;
};

// What the probe concluded, checked in order: non-finite outputs fail first so
// NaN/Inf logits can never slip through threshold comparisons as causal-consistent,
// followed by the Python order (tail test, position 0, prefix consistency).
enum class LeakageVerdict {
  CausalConsistent,
  NonFiniteOutput,
  FutureTailMovesPast,
  ReadsFutureAtPositionZero,
  NotPrefixConsistent
};

LeakageVerdict classify_leakage(const LeakageReport& report, const LeakageThresholds& thresholds = {});

// The printed form: "LEAKS (...)", "NOT PREFIX-CONSISTENT (...)" or "causal-consistent".
std::string leakage_verdict(const LeakageReport& report, const LeakageThresholds& thresholds = {});

bool is_causal_consistent(const LeakageReport& report, const LeakageThresholds& thresholds = {});

// token_blocks (block_count, block_length) int32 with block_length > split_position
// and > every prefix length, and at least 65 positions so test B is defined.
// One block at a time, so memory stays one block's logits. Prints progress,
// elapsed and ETA at least every five seconds. Throws std::invalid_argument for
// settings the blocks cannot satisfy.
LeakageReport probe_leakage(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                            const mlx::core::array& token_blocks, const LeakageProbeSettings& settings,
                            std::ostream& output, mlx::core::StreamOrDevice stream = {});

// The app entry point: applies the compute section, loads the model named by the
// `leakage` section (a checkpoint, or Hugging Face weights transplanted to the
// mixer), probes the first block_count blocks of the split and prints the report.
LeakageReport run_leakage_probe(const ExperimentConfig& experiment, std::ostream& output);

// The report as the Python probe printed it, for logs and docs.
std::string format_leakage_report(const std::string& model_name, const LeakageReport& report,
                                  const LeakageThresholds& thresholds = {});

}  // namespace mixbench
