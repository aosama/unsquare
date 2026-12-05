#pragma once

#include <mlx/mlx.h>

#include "mixbench/sliding_window_sinks.hpp"

namespace mixbench::sliding_window_attention {

// Token-by-token decoding of one sliding-window layer's heads (#30), backed by
// the shared RingSinkKvCache primitive. Reproduces banded_causal_attention at
// every position with a bounded cache of at most w + s keys and values per head.
class SlidingWindowDecodeState {
 public:
  // Throws std::invalid_argument for a window below 1, a negative sink count, or a non-positive
  // batch size, head count or head width.
  SlidingWindowDecodeState(int window_size, int sink_token_count, int batch_size, int head_count, int head_width,
                           mlx::core::StreamOrDevice stream = {});

  // query, key, value (B, H, head_width) of the next position -> output (B, H, head_width).
  // Throws std::invalid_argument for a wrong shape, before the state changes.
  mlx::core::array step(const mlx::core::array& query, const mlx::core::array& key, const mlx::core::array& value);

  int tokens_seen() const { return cache_.tokens_seen(); }

 private:
  RingSinkKvCache cache_;
  mlx::core::StreamOrDevice stream_;
};

}  // namespace mixbench::sliding_window_attention
