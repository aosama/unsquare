#include "mixbench/sliding_window_attention/banded_attention.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "mixbench/sliding_window_sinks.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

void validate_span(int window_size, int sink_token_count) {
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1, got " + std::to_string(window_size));
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("sink_token_count must be >= 0, got " + std::to_string(sink_token_count));
  }
}

}  // namespace

mx::array banded_tile_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                int sink_token_count, float attention_dropout_probability, bool is_training,
                                mx::StreamOrDevice stream) {
  validate_span(window_size, sink_token_count);
  const int token_count = attention_heads.queries.shape(2);
  const int head_width = attention_heads.queries.shape(3);
  const int visible_sink_count = std::min(sink_token_count, token_count);
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(head_width));
  const mx::array query_tiles = cut_into_tiles(attention_heads.queries, window_size, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(attention_heads.keys, window_size, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(attention_heads.values, window_size, stream), stream);
  const mx::array mixed_tiles = tiled_window_softmax_attention(
      query_tiles, attention_heads.keys, attention_heads.values, key_band, value_band, window_size, visible_sink_count,
      score_scaling_factor, attention_dropout_probability, is_training, stream);
  return untile_sequence(mixed_tiles, token_count, stream);
}

mx::array banded_causal_attention(const softmax_attention::AttentionHeads& attention_heads, int window_size,
                                  int sink_token_count, float attention_dropout_probability, bool is_training,
                                  mx::StreamOrDevice stream) {
  validate_span(window_size, sink_token_count);
  // Query i sees [i - w + 1, i] and [0, s - 1], which covers [0, i] for every i < n exactly when
  // s >= n - w. Taking the softmax mixer's own code makes w = 1024 on 1024-token blocks bit-identical.
  if (static_cast<long long>(window_size) + sink_token_count >= attention_heads.queries.shape(2)) {
    return softmax_attention::causal_attention_over_heads(attention_heads, attention_dropout_probability, is_training,
                                                          stream);
  }
  return banded_tile_attention(attention_heads, window_size, sink_token_count, attention_dropout_probability,
                               is_training, stream);
}

}  // namespace mixbench::sliding_window_attention
