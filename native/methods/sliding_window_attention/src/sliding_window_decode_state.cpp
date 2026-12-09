#include "mixbench/sliding_window_attention/sliding_window_decode_state.hpp"

#include <cmath>
#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

SlidingWindowDecodeState::SlidingWindowDecodeState(int window_size, int sink_token_count, int batch_size,
                                                   int head_count, int head_width, mx::StreamOrDevice stream)
    : cache_(window_size, sink_token_count, batch_size, head_count, head_width, stream), stream_(stream) {}

mx::array SlidingWindowDecodeState::step(const mx::array& query, const mx::array& key, const mx::array& value) {
  const mx::Shape expected_shape{cache_.batch_size(), cache_.head_count(), cache_.head_width()};
  if (query.shape() != expected_shape || key.shape() != expected_shape || value.shape() != expected_shape) {
    throw std::invalid_argument("a decode step takes query, key and value of shape (B, H, head_width)");
  }
  cache_.append(key, value);
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(cache_.head_width()));
  const mx::array query_row = mx::expand_dims(query, 2, stream_);
  const mx::array output = mx::squeeze(cache_.attend_softmax(query_row, score_scaling_factor), 2, stream_);
  cache_.evaluate_state(output);
  return output;
}

}  // namespace mixbench::sliding_window_attention
