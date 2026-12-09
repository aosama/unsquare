#pragma once

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"
#include "mixbench/sliding_window_sinks.hpp"

namespace mixbench::hedgehog_linear_attention {

// Token-by-token decoding of one Hedgehog layer's heads, backed by the shared
// RingSinkKvCache primitive plus running linear state S (d_phi x d) and z (d_phi).
// Reproduces hedgehog_attention at every position in O(w * d + d_phi * d) per token.
class HedgehogDecodeState {
 public:
  // Throws std::invalid_argument for window_size < 1, sink_token_count < 0, a non-positive batch
  // size or head width, or parameters whose shapes do not match head_width.
  HedgehogDecodeState(const HedgehogHeadParameters& head_parameters, int window_size, int sink_token_count,
                      int batch_size, int head_width, mlx::core::StreamOrDevice stream = {});

  // query, key, value (B, H, head_width) of the next position -> output (B, H, head_width).
  // Throws std::invalid_argument for a wrong shape.
  mlx::core::array step(const mlx::core::array& query, const mlx::core::array& key, const mlx::core::array& value);

  int tokens_seen() const { return cache_.tokens_seen(); }

 private:
  void fold_evicted_into_linear_state(const RingSinkKvCache::EvictedEntry& evicted);

  HedgehogHeadParameters head_parameters_;
  RingSinkKvCache cache_;
  mlx::core::StreamOrDevice stream_;
  mlx::core::array window_gate_;   // (1, H, 1, 1): cached sigmoid(window_gate_logit)
  mlx::core::array linear_state_;  // (B, H, d_phi, d): S
  mlx::core::array linear_norm_;   // (B, H, d_phi): z
};

}  // namespace mixbench::hedgehog_linear_attention
