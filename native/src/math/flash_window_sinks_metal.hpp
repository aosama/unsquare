#pragma once

#include <mlx/mlx.h>

#include "mixbench/sliding_window_sinks.hpp"

namespace mixbench {

// True when the fused Flash sliding-window + sinks Metal path supports these inputs.
bool can_use_flash_window_sinks_metal(const mlx::core::array& queries, const mlx::core::array& keys,
                                      const mlx::core::array& values, int window_size, int visible_sink_count,
                                      mlx::core::StreamOrDevice stream);

// Fused Metal Flash sliding-window + sinks softmax attention (forward + custom VJP backward).
// Computes O_i = sum_{j in W(i)} softmax(q_i . k_j * scale) v_j without materializing score tiles.
mlx::core::array flash_window_softmax_attention_metal(const mlx::core::array& queries, const mlx::core::array& keys,
                                                      const mlx::core::array& values, int window_size,
                                                      int visible_sink_count, float logit_scale,
                                                      mlx::core::StreamOrDevice stream);

// Fused Metal Flash sliding-window + sinks shifted-exponential sums (forward + custom VJP backward)
// for hybrid mixers like Hedgehog. Returns numerator (B, H, N, d) and denominator (B, H, N, 1).
WindowedAttentionSums flash_window_shifted_sums_metal(const mlx::core::array& queries, const mlx::core::array& keys,
                                                      const mlx::core::array& values, int window_size,
                                                      int visible_sink_count, float logit_scale,
                                                      mlx::core::StreamOrDevice stream);

}  // namespace mixbench
