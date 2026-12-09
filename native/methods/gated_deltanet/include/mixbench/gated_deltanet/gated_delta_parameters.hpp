#pragma once

#include <string>

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/gated_delta_settings.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench::gated_deltanet {

// The tensors Gated DeltaNet adds to GPT-2's own q/k/v/output projections, which the mixer keeps
// under their softmax names (mixer.qkv_weight and friends). Paper symbols in brackets.
struct GatedDeltaParameters {
  mlx::core::array decay_gate_weight;   // (d_model, heads)   [W_a]
  mlx::core::array decay_gate_bias;     // (heads)            [dt_bias]
  mlx::core::array decay_rate_log;      // (heads)            [A_log]
  mlx::core::array write_gate_weight;   // (d_model, heads)   [W_b]
  mlx::core::array write_gate_bias;     // (heads)            [b_beta, our addition]
  mlx::core::array readout_scale;       // (heads): multiplies the unit-length query
  mlx::core::array output_gate_weight;  // (d_model, d_model) [W_g]: output * 2 sigmoid(x W_g)
  // Present only when window_size > 0 (intra-layer SlidingWindowWithSinks + Gated DeltaNet, #34).
  bool has_window_gate = false;
  mlx::core::array window_gate_logit = mlx::core::array(0.0f);  // (heads)
};

// Leaf names under "blocks.{i}.mixer.". The shared prefixes let a distillation group select the
// new tensors with globs such as "blocks.*.mixer.decay_gate_*".
constexpr const char* kDecayGateWeightName = "decay_gate_weight";
constexpr const char* kDecayGateBiasName = "decay_gate_bias";
constexpr const char* kDecayRateLogName = "decay_rate_log";
constexpr const char* kWriteGateWeightName = "write_gate_weight";
constexpr const char* kWriteGateBiasName = "write_gate_bias";
constexpr const char* kReadoutScaleName = "readout_scale";
constexpr const char* kOutputGateWeightName = "output_gate_weight";
constexpr const char* kWindowGateLogitName = "window_gate_logit";

// Half-life in tokens of head head_index: log-uniform from the shortest to the longest across the
// heads (the geometric mean for a single head). Throws std::invalid_argument for a bad index.
double initial_half_life_tokens(const GatedDeltaSettings& settings, int head_index, int head_count);

// Fresh tensors: W_a, W_b and W_g zero; A_log = 0 (A = 1) and dt_bias = softplus^-1(ln 2 / half-life),
// so alpha^half-life = 1/2 exactly at init; b_beta = logit(initial_write_strength); readout scale
// initial_readout_scale. Deterministic, so it needs no seed.
GatedDeltaParameters make_gated_delta_parameters(const GatedDeltaSettings& settings, int d_model, int head_count,
                                                 mlx::core::StreamOrDevice stream = {});

// Reads the seven tensors (plus window_gate_logit when expect_window_gate is true) under `prefix`.
// Throws std::invalid_argument naming a missing or misshapen tensor.
GatedDeltaParameters read_gated_delta_parameters(const NamedParameters& parameters, const std::string& prefix,
                                                 int d_model, int head_count, bool expect_window_gate = false);

// LIGER-style key-reused decay-gate initialization from pretrained qkv_weight (d_model, 3*d_model):
// averages each head's key projection columns and scales each column to RMS 0.1 / sqrt(d_model).
mlx::core::array initialize_key_reused_decay_gate(const mlx::core::array& query_key_value_weight, int head_count,
                                                  mlx::core::StreamOrDevice stream = {});

// Adds the seven tensors to `destination` under `prefix`; throws on a duplicate name.
void add_gated_delta_parameters(NamedParameters& destination, const std::string& prefix,
                                const GatedDeltaParameters& gate_parameters);

}  // namespace mixbench::gated_deltanet
