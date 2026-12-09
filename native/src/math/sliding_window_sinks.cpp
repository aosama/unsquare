#include "mixbench/sliding_window_sinks.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mixbench/dropout.hpp"
#include "mixbench/tiled_sequence.hpp"
#include "flash_window_sinks_metal.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

mx::array scaled_dot_scores(const mx::array& query_tiles, const mx::array& key_columns, float logit_scale,
                            mx::StreamOrDevice stream) {
  const mx::array scores = mx::matmul(query_tiles, mx::swapaxes(key_columns, -1, -2, stream), stream);
  return mx::multiply(scores, mx::array(logit_scale, scores.dtype()), stream);
}

mx::array masked_scores(const mx::array& scores, const mx::array& may_read, mx::StreamOrDevice stream) {
  const float masked_score_floor = static_cast<float>(mx::finfo(scores.dtype()).min);
  return mx::where(may_read, scores, mx::array(masked_score_floor, scores.dtype()), stream);
}

mx::array shifted_exponentials(const mx::array& scores, const mx::array& may_read, mx::StreamOrDevice stream) {
  const mx::array float_scores = scores.dtype() == mx::float32 ? scores : mx::astype(scores, mx::float32, stream);
  const mx::array kept_scores = masked_scores(float_scores, may_read, stream);
  const mx::array row_maximum = mx::max(kept_scores, -1, /*keepdims=*/true, stream);
  return mx::exp(mx::subtract(kept_scores, row_maximum, stream), stream);
}

mx::array first_token_rows(const mx::array& head_states, int row_count, mx::StreamOrDevice stream) {
  return mx::slice(head_states, {0, 0, 0, 0},
                   {head_states.shape(0), head_states.shape(1), row_count, head_states.shape(3)}, stream);
}

int validate_cache_dimensions(int window_size, int sink_token_count, int batch_size, int head_count, int head_width) {
  if (window_size < 1 || sink_token_count < 0) {
    throw std::invalid_argument("decoding needs a window >= 1 and a sink count >= 0, got window " +
                                std::to_string(window_size) + " and " + std::to_string(sink_token_count) + " sinks");
  }
  if (batch_size < 1 || head_count < 1 || head_width < 1) {
    throw std::invalid_argument("decoding needs a positive batch size, head count and head width");
  }
  return window_size;
}

}  // namespace

mx::array sink_prefix_rows(const mx::array& head_states, int visible_sink_count, mx::StreamOrDevice stream) {
  const mx::Shape sink_stop{head_states.shape(0), head_states.shape(1), visible_sink_count, head_states.shape(3)};
  return mx::expand_dims(mx::slice(head_states, {0, 0, 0, 0}, sink_stop, stream), 2, stream);
}

mx::array window_band_visibility_mask(int tile_count, int tile_length, int window_size, mx::StreamOrDevice stream) {
  const mx::array query_row = mx::reshape(mx::arange(tile_length, mx::int32, stream), {tile_length, 1}, stream);
  const mx::array key_column =
      mx::reshape(mx::arange(2 * tile_length, mx::int32, stream), {1, 2 * tile_length}, stream);
  // Column c sits at distance (tile_length + query_row - c) behind the query.
  const mx::array distance = mx::subtract(mx::add(query_row, mx::array(tile_length), stream), key_column, stream);
  const mx::array inside_window = mx::logical_and(mx::greater_equal(distance, mx::array(0), stream),
                                                  mx::less(distance, mx::array(window_size), stream), stream);
  const mx::array tile_index = mx::reshape(mx::arange(tile_count, mx::int32, stream), {tile_count, 1, 1}, stream);
  const mx::array has_previous_tile = mx::greater(tile_index, mx::array(0), stream);
  const mx::array is_current_tile_column = mx::greater_equal(
      mx::reshape(mx::arange(2 * tile_length, mx::int32, stream), {1, 1, 2 * tile_length}, stream),
      mx::array(tile_length), stream);
  const mx::array key_exists = mx::logical_or(has_previous_tile, is_current_tile_column, stream);
  return mx::logical_and(mx::expand_dims(inside_window, 0, stream), key_exists, stream);
}

mx::array window_sink_visibility_mask(int tile_count, int tile_length, int window_size, int visible_sink_count,
                                      mx::StreamOrDevice stream) {
  const mx::array tile_start =
      mx::reshape(mx::multiply(mx::arange(tile_count, mx::int32, stream), mx::array(tile_length), stream),
                  {tile_count, 1, 1}, stream);
  const mx::array query_position =
      mx::add(tile_start, mx::reshape(mx::arange(tile_length, mx::int32, stream), {1, tile_length, 1}, stream), stream);
  const mx::array sink_position =
      mx::reshape(mx::arange(visible_sink_count, mx::int32, stream), {1, 1, visible_sink_count}, stream);
  return mx::greater_equal(mx::subtract(query_position, sink_position, stream), mx::array(window_size), stream);
}

void validate_window_attention_inputs(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                      int window_size, int visible_sink_count) {
  if (queries.ndim() != 4 || keys.ndim() != 4 || values.ndim() != 4) {
    throw std::invalid_argument("window attention expects rank-4 (B, H, N, d) queries, keys, and values");
  }
  if (queries.shape(0) != keys.shape(0) || queries.shape(0) != values.shape(0) ||
      queries.shape(1) != keys.shape(1) || queries.shape(1) != values.shape(1) ||
      queries.shape(2) != keys.shape(2) || queries.shape(2) != values.shape(2) ||
      queries.shape(3) != keys.shape(3) || queries.shape(2) < 1) {
    throw std::invalid_argument("window attention requires matching (B, H, N >= 1) and equal query/key widths");
  }
  if (window_size < 1) {
    throw std::invalid_argument("window_size must be >= 1, got " + std::to_string(window_size));
  }
  if (visible_sink_count < 0 || visible_sink_count > queries.shape(2)) {
    throw std::invalid_argument("visible_sink_count must be in [0, token_count], got " +
                                std::to_string(visible_sink_count));
  }
}

mx::array window_softmax_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                   int window_size, int visible_sink_count, float logit_scale,
                                   float attention_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  validate_window_attention_inputs(queries, keys, values, window_size, visible_sink_count);
  const bool has_active_dropout = is_training && attention_dropout_probability > 0.0f;
  if (!has_active_dropout &&
      can_use_flash_window_sinks_metal(queries, keys, values, window_size, visible_sink_count, stream)) {
    return flash_window_softmax_attention_metal(queries, keys, values, window_size, visible_sink_count, logit_scale,
                                                stream);
  }
  const int token_count = queries.shape(2);
  // Tile by window_size (matching pre-sink banded_tile_attention bit-identically;
  // callers with window_size + sinks >= token_count short-circuit to causal SDPA).
  const mx::array query_tiles = cut_into_tiles(queries, window_size, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(keys, window_size, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(values, window_size, stream), stream);
  const mx::array mixed_tiles = tiled_window_softmax_attention(
      query_tiles, keys, values, key_band, value_band, window_size, visible_sink_count, logit_scale,
      attention_dropout_probability, is_training, stream);
  return untile_sequence(mixed_tiles, token_count, stream);
}

WindowedAttentionSums window_shifted_sums(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                          int window_size, int visible_sink_count, float logit_scale,
                                          mx::StreamOrDevice stream) {
  validate_window_attention_inputs(queries, keys, values, window_size, visible_sink_count);
  if (can_use_flash_window_sinks_metal(queries, keys, values, window_size, visible_sink_count, stream)) {
    return flash_window_shifted_sums_metal(queries, keys, values, window_size, visible_sink_count, logit_scale, stream);
  }
  const int token_count = queries.shape(2);
  const int chunk_length = std::min(window_size, token_count);
  const mx::array query_tiles = cut_into_tiles(queries, chunk_length, stream);
  const mx::array key_band = with_previous_tile(cut_into_tiles(keys, chunk_length, stream), stream);
  const mx::array value_band = with_previous_tile(cut_into_tiles(values, chunk_length, stream), stream);
  const WindowedAttentionSums tiled_sums = tiled_window_shifted_sums(
      query_tiles, keys, values, key_band, value_band, window_size, visible_sink_count, logit_scale, stream);
  return WindowedAttentionSums{untile_sequence(tiled_sums.numerator, token_count, stream),
                               untile_sequence(tiled_sums.denominator, token_count, stream)};
}

WindowedAttentionSums tiled_window_shifted_sums(const mx::array& query_tiles, const mx::array& keys,
                                                const mx::array& values, const mx::array& key_band,
                                                const mx::array& value_band, int window_size, int visible_sink_count,
                                                float logit_scale, mx::StreamOrDevice stream) {
  const int tile_count = query_tiles.shape(2);
  const int tile_length = query_tiles.shape(3);
  const mx::array band_scores = scaled_dot_scores(query_tiles, key_band, logit_scale, stream);
  const mx::array band_mask = window_band_visibility_mask(tile_count, tile_length, window_size, stream);
  const mx::array float_value_band =
      value_band.dtype() == mx::float32 ? value_band : mx::astype(value_band, mx::float32, stream);
  if (visible_sink_count == 0) {
    const mx::array weights = shifted_exponentials(band_scores, band_mask, stream);
    return WindowedAttentionSums{mx::matmul(weights, float_value_band, stream),
                                 mx::sum(weights, -1, /*keepdims=*/true, stream)};
  }
  const mx::array sink_scores =
      scaled_dot_scores(query_tiles, sink_prefix_rows(keys, visible_sink_count, stream), logit_scale, stream);
  const mx::array combined_scores = mx::concatenate({sink_scores, band_scores}, -1, stream);
  const mx::array combined_mask = mx::concatenate(
      {window_sink_visibility_mask(tile_count, tile_length, window_size, visible_sink_count, stream), band_mask}, -1,
      stream);
  const mx::array weights = shifted_exponentials(combined_scores, combined_mask, stream);
  const std::vector<mx::array> sink_and_band_weights = mx::split(weights, mx::Shape{visible_sink_count}, -1, stream);
  const mx::array raw_sink_values = sink_prefix_rows(values, visible_sink_count, stream);
  const mx::array float_sink_values =
      raw_sink_values.dtype() == mx::float32 ? raw_sink_values : mx::astype(raw_sink_values, mx::float32, stream);
  const mx::array numerator =
      mx::add(mx::matmul(sink_and_band_weights[0], float_sink_values, stream),
              mx::matmul(sink_and_band_weights[1], float_value_band, stream), stream);
  return WindowedAttentionSums{numerator, mx::sum(weights, -1, /*keepdims=*/true, stream)};
}

mx::array tiled_window_softmax_attention(const mx::array& query_tiles, const mx::array& keys, const mx::array& values,
                                         const mx::array& key_band, const mx::array& value_band, int window_size,
                                         int visible_sink_count, float logit_scale, float attention_dropout_probability,
                                         bool is_training, mx::StreamOrDevice stream) {
  const int tile_count = query_tiles.shape(2);
  const int tile_length = query_tiles.shape(3);
  const mx::array band_scores = scaled_dot_scores(query_tiles, key_band, logit_scale, stream);
  const mx::array band_mask = window_band_visibility_mask(tile_count, tile_length, window_size, stream);
  if (visible_sink_count == 0) {
    const mx::array float_band_scores =
        band_scores.dtype() == mx::float32 ? band_scores : mx::astype(band_scores, mx::float32, stream);
    const mx::array weights = apply_dropout(
        mx::astype(mx::softmax(masked_scores(float_band_scores, band_mask, stream), -1, /*precise=*/true, stream),
                   value_band.dtype(), stream),
        attention_dropout_probability, is_training, stream);
    return mx::matmul(weights, value_band, stream);
  }
  const mx::array sink_scores =
      scaled_dot_scores(query_tiles, sink_prefix_rows(keys, visible_sink_count, stream), logit_scale, stream);
  const mx::array combined_scores = mx::concatenate({sink_scores, band_scores}, -1, stream);
  const mx::array float_combined_scores =
      combined_scores.dtype() == mx::float32 ? combined_scores : mx::astype(combined_scores, mx::float32, stream);
  const mx::array combined_mask = mx::concatenate(
      {window_sink_visibility_mask(tile_count, tile_length, window_size, visible_sink_count, stream), band_mask}, -1,
      stream);
  const mx::array weights = apply_dropout(
      mx::astype(mx::softmax(masked_scores(float_combined_scores, combined_mask, stream), -1, /*precise=*/true, stream),
                 value_band.dtype(), stream),
      attention_dropout_probability, is_training, stream);
  const std::vector<mx::array> sink_and_band_weights = mx::split(weights, mx::Shape{visible_sink_count}, -1, stream);
  const mx::array sink_mixed =
      mx::matmul(sink_and_band_weights[0], sink_prefix_rows(values, visible_sink_count, stream), stream);
  return mx::add(sink_mixed, mx::matmul(sink_and_band_weights[1], value_band, stream), stream);
}

RingSinkKvCache::RingSinkKvCache(int window_size, int sink_token_count, int batch_size, int head_count, int head_width,
                                 mx::StreamOrDevice stream)
    : window_size_(validate_cache_dimensions(window_size, sink_token_count, batch_size, head_count, head_width)),
      sink_token_count_(sink_token_count),
      batch_size_(batch_size),
      head_count_(head_count),
      head_width_(head_width),
      stream_(stream),
      key_ring_(mx::zeros({batch_size, head_count, window_size, head_width}, mx::float32, stream)),
      value_ring_(mx::zeros({batch_size, head_count, window_size, head_width}, mx::float32, stream)),
      sink_keys_(mx::zeros({batch_size, head_count, sink_token_count, head_width}, mx::float32, stream)),
      sink_values_(mx::zeros({batch_size, head_count, sink_token_count, head_width}, mx::float32, stream)) {
  mx::eval(key_ring_, value_ring_, sink_keys_, sink_values_);
}

std::optional<RingSinkKvCache::EvictedEntry> RingSinkKvCache::append(const mx::array& key, const mx::array& value) {
  const int ring_slot = tokens_seen_ % window_size_;
  const mx::Shape slot_start{0, 0, ring_slot, 0};
  const mx::Shape slot_stop{batch_size_, head_count_, ring_slot + 1, head_width_};
  std::optional<EvictedEntry> evicted;
  if (tokens_seen_ - window_size_ >= sink_token_count_) {
    evicted = EvictedEntry{mx::slice(key_ring_, slot_start, slot_stop, stream_),
                           mx::slice(value_ring_, slot_start, slot_stop, stream_)};
  }
  const mx::array key_row = mx::expand_dims(key, 2, stream_);
  const mx::array value_row = mx::expand_dims(value, 2, stream_);
  key_ring_ = mx::slice_update(key_ring_, key_row, slot_start, slot_stop, stream_);
  value_ring_ = mx::slice_update(value_ring_, value_row, slot_start, slot_stop, stream_);
  if (tokens_seen_ < sink_token_count_) {
    const mx::Shape sink_start{0, 0, tokens_seen_, 0};
    const mx::Shape sink_stop{batch_size_, head_count_, tokens_seen_ + 1, head_width_};
    sink_keys_ = mx::slice_update(sink_keys_, key_row, sink_start, sink_stop, stream_);
    sink_values_ = mx::slice_update(sink_values_, value_row, sink_start, sink_stop, stream_);
  }
  ++tokens_seen_;
  return evicted;
}

RingSinkKvCache::VisibleEntries RingSinkKvCache::visible_entries() const {
  const int filled_slots = std::min(tokens_seen_, window_size_);
  const int evicted_sink_count = std::clamp(tokens_seen_ - window_size_, 0, sink_token_count_);
  mx::array visible_keys = first_token_rows(key_ring_, filled_slots, stream_);
  mx::array visible_values = first_token_rows(value_ring_, filled_slots, stream_);
  if (evicted_sink_count > 0) {
    visible_keys = mx::concatenate({first_token_rows(sink_keys_, evicted_sink_count, stream_), visible_keys}, 2, stream_);
    visible_values =
        mx::concatenate({first_token_rows(sink_values_, evicted_sink_count, stream_), visible_values}, 2, stream_);
  }
  return VisibleEntries{visible_keys, visible_values};
}

mx::array RingSinkKvCache::attend_softmax(const mx::array& query_row, float logit_scale) const {
  if (tokens_seen_ == 0) {
    throw std::invalid_argument("RingSinkKvCache::attend_softmax requires at least one appended token");
  }
  const VisibleEntries visible_entries = this->visible_entries();
  const mx::array scores = scaled_dot_scores(query_row, visible_entries.keys, logit_scale, stream_);
  const mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream_);
  return mx::matmul(weights, visible_entries.values, stream_);
}

WindowedAttentionSums RingSinkKvCache::attend_shifted_sums(const mx::array& query_row, float logit_scale) const {
  if (tokens_seen_ == 0) {
    throw std::invalid_argument("RingSinkKvCache::attend_shifted_sums requires at least one appended token");
  }
  const VisibleEntries visible_entries = this->visible_entries();
  const mx::array scores = scaled_dot_scores(query_row, visible_entries.keys, logit_scale, stream_);
  const mx::array weights =
      mx::exp(mx::subtract(scores, mx::max(scores, -1, /*keepdims=*/true, stream_), stream_), stream_);
  return WindowedAttentionSums{mx::matmul(weights, visible_entries.values, stream_),
                               mx::sum(weights, -1, /*keepdims=*/true, stream_)};
}

void RingSinkKvCache::evaluate_state(const mx::array& extra_output) {
  mx::eval(extra_output, key_ring_, value_ring_, sink_keys_, sink_values_);
}

std::vector<mx::array> RingSinkKvCache::state_tensors() const {
  return {key_ring_, value_ring_, sink_keys_, sink_values_};
}

}  // namespace mixbench
