#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"
#include "mixbench/sliding_window_sinks.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

// Chunk length is the window, except for a sequence shorter than the window:
// then one chunk of N tokens already holds every key any query may see, and
// padding up to w would only add w^2 - N^2 wasted scores.
struct HybridChunkLayout {
  int batch_size;
  int head_count;
  int token_count;
  int window_size;
  int chunk_length;
  int chunk_count;
  // min(sink_tokens, N): sinks past the end of the sequence do not exist.
  int visible_sink_count;
};

HybridChunkLayout make_chunk_layout(const mx::array& queries, int window_size, int sink_token_count) {
  const int token_count = queries.shape(2);
  const int chunk_length = std::min(window_size, token_count);
  return HybridChunkLayout{queries.shape(0), queries.shape(1), token_count, window_size, chunk_length,
                           tile_count_for(token_count, chunk_length), std::min(sink_token_count, token_count)};
}

void validate_inputs(const mx::array& queries, const mx::array& keys, const mx::array& values,
                     const mx::array& query_features, const mx::array& key_features, const mx::array& window_gate,
                     int window_size, int sink_token_count) {
  if (window_size < 1) {
    throw std::invalid_argument("the attention window must hold at least one token, got " +
                                std::to_string(window_size));
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("the sink count must be >= 0, got " + std::to_string(sink_token_count));
  }
  for (const mx::array* tensor : {&queries, &keys, &values, &query_features, &key_features}) {
    if (tensor->ndim() != 4 || tensor->shape(0) != queries.shape(0) || tensor->shape(1) != queries.shape(1) ||
        tensor->shape(2) != queries.shape(2) || tensor->shape(2) < 1) {
      throw std::invalid_argument("q, k, v and both feature tensors must be (B, H, N, width) with equal B, H, N >= 1");
    }
  }
  if (queries.shape(3) != keys.shape(3) || query_features.shape(3) != key_features.shape(3)) {
    throw std::invalid_argument("queries and keys, and the two feature maps, must have equal widths");
  }
  if (window_gate.ndim() != 1 || window_gate.shape(0) != queries.shape(1)) {
    throw std::invalid_argument("window_gate must hold one gamma per head");
  }
}

struct LinearMasks {
  mx::array previous_chunk_linear;  // (T, w, w): chunk t-1 keys with n - i >= window_size
  mx::array has_linear_keys;        // (T, w, 1): n >= window_size + visible_sink_count
};

LinearMasks make_linear_masks(const HybridChunkLayout& layout, mx::StreamOrDevice stream) {
  const int chunk_length = layout.chunk_length;
  const mx::array chunk_start = mx::reshape(mx::arange(layout.chunk_count, mx::int32, stream) * chunk_length,
                                            {layout.chunk_count, 1, 1}, stream);
  const mx::array query_position =
      mx::add(chunk_start, mx::reshape(mx::arange(chunk_length, mx::int32, stream), {1, chunk_length, 1}), stream);
  // Keys in chunk t-1 sit at positions [chunk_start - chunk_length, chunk_start).
  // Keys in chunk t itself always satisfy n - i < w, so they are never in the linear set.
  const mx::array previous_key_position = mx::add(
      mx::subtract(chunk_start, mx::array(chunk_length), stream),
      mx::reshape(mx::arange(chunk_length, mx::int32, stream), {1, 1, chunk_length}), stream);
  const mx::array key_exists = mx::greater_equal(previous_key_position, mx::array(0), stream);
  const mx::array beyond_window =
      mx::greater_equal(mx::subtract(query_position, previous_key_position, stream), mx::array(layout.window_size), stream);
  const std::int64_t first_linear_query =
      static_cast<std::int64_t>(layout.window_size) + layout.visible_sink_count;
  const mx::array has_linear =
      mx::greater_equal(mx::astype(query_position, mx::int64, stream), mx::array(first_linear_query, mx::int64), stream);
  return LinearMasks{mx::logical_and(beyond_window, key_exists, stream), has_linear};
}

// Keys in chunk t-1 that query n in chunk t has already left (n - i >= w), through
// phi(q) . phi(k) directly: only chunk t-1 (width w, never 2w) can satisfy n - i >= w.
WindowedAttentionSums linear_pair_branch(const mx::array& query_feature_chunks,
                                         const mx::array& previous_key_feature_chunks,
                                         const mx::array& previous_value_chunks, const mx::array& previous_chunk_mask,
                                         mx::StreamOrDevice stream) {
  const mx::array float_queries =
      query_feature_chunks.dtype() == mx::float32 ? query_feature_chunks : mx::astype(query_feature_chunks, mx::float32, stream);
  const mx::array float_keys =
      previous_key_feature_chunks.dtype() == mx::float32 ? previous_key_feature_chunks : mx::astype(previous_key_feature_chunks, mx::float32, stream);
  const mx::array float_values =
      previous_value_chunks.dtype() == mx::float32 ? previous_value_chunks : mx::astype(previous_value_chunks, mx::float32, stream);
  const mx::array affinity =
      mx::matmul(float_queries, mx::swapaxes(float_keys, -1, -2, stream), stream);
  const mx::array kept_affinity = mx::where(previous_chunk_mask, affinity, mx::array(0.0f, mx::float32), stream);
  return WindowedAttentionSums{mx::matmul(kept_affinity, float_values, stream),
                               mx::sum(kept_affinity, -1, /*keepdims=*/true, stream)};
}

// Running sum over chunks <= t-2. Computes chunk states only for the leading
// (chunk_count - 2) chunks whose sums are actually read, skipping the last two chunks.
WindowedAttentionSums prefix_branch(const mx::array& query_feature_chunks, const mx::array& key_feature_chunks,
                                    const mx::array& value_chunks, mx::StreamOrDevice stream) {
  constexpr int kChunksBack = 2;
  const int chunk_count = key_feature_chunks.shape(2);
  const mx::Shape output_shape{query_feature_chunks.shape(0), query_feature_chunks.shape(1), chunk_count,
                               query_feature_chunks.shape(3), value_chunks.shape(4)};
  const mx::Shape norm_shape{query_feature_chunks.shape(0), query_feature_chunks.shape(1), chunk_count,
                             query_feature_chunks.shape(3), 1};
  if (chunk_count <= kChunksBack) {
    return WindowedAttentionSums{mx::zeros(output_shape, mx::float32, stream),
                                 mx::zeros(norm_shape, mx::float32, stream)};
  }
  const int active_chunks = chunk_count - kChunksBack;
  const mx::array active_key_features = mx::astype(
      mx::slice(key_feature_chunks, {0, 0, 0, 0, 0},
                {key_feature_chunks.shape(0), key_feature_chunks.shape(1), active_chunks, key_feature_chunks.shape(3),
                 key_feature_chunks.shape(4)},
                stream),
      mx::float32, stream);
  const mx::array active_values = mx::astype(
      mx::slice(value_chunks, {0, 0, 0, 0, 0},
                {value_chunks.shape(0), value_chunks.shape(1), active_chunks, value_chunks.shape(3),
                 value_chunks.shape(4)},
                stream),
      mx::float32, stream);
  const mx::array chunk_states =
      mx::matmul(mx::swapaxes(active_key_features, -1, -2, stream), active_values, stream);  // (B, H, T-2, d_phi, d)
  const mx::array chunk_norms =
      mx::swapaxes(mx::sum(active_key_features, 3, /*keepdims=*/true, stream), -1, -2, stream);  // (B, H, T-2, d_phi, 1)
  const mx::array prefix_states = mx::cumsum(chunk_states, 2, false, true, std::nullopt, stream);
  const mx::array prefix_norms = mx::cumsum(chunk_norms, 2, false, true, std::nullopt, stream);
  const mx::array trailing_queries = mx::astype(
      mx::slice(query_feature_chunks, {0, 0, kChunksBack, 0, 0},
                {query_feature_chunks.shape(0), query_feature_chunks.shape(1), chunk_count,
                 query_feature_chunks.shape(3), query_feature_chunks.shape(4)},
                stream),
      mx::float32, stream);
  const mx::array lead_outputs =
      mx::zeros({output_shape[0], output_shape[1], kChunksBack, output_shape[3], output_shape[4]}, mx::float32, stream);
  const mx::array lead_norms =
      mx::zeros({norm_shape[0], norm_shape[1], kChunksBack, norm_shape[3], 1}, mx::float32, stream);
  return WindowedAttentionSums{
      mx::concatenate({lead_outputs, mx::matmul(trailing_queries, prefix_states, stream)}, 2, stream),
      mx::concatenate({lead_norms, mx::matmul(trailing_queries, prefix_norms, stream)}, 2, stream)};
}

// Sinks belong exclusively to the softmax branch, so their phi(k) is zeroed before either linear part sees it.
mx::array linear_key_features(const mx::array& key_features, const HybridChunkLayout& layout, mx::StreamOrDevice stream) {
  if (layout.visible_sink_count == 0) {
    return key_features;
  }
  const mx::array token_position =
      mx::reshape(mx::arange(layout.token_count, mx::int32, stream), {1, 1, layout.token_count, 1}, stream);
  const mx::array is_sink = mx::less(token_position, mx::array(layout.visible_sink_count), stream);
  return mx::where(is_sink, mx::array(0.0f, key_features.dtype()), key_features, stream);
}

// gamma only applies where the linear set is non-empty (position >= w + s); elsewhere it
// cancels mathematically, so substituting 1 keeps w + s >= N exact and yields zero gradient for gamma.
mx::array effective_window_gate_sequence(const mx::array& window_gate, const HybridChunkLayout& layout,
                                         mx::StreamOrDevice stream) {
  const std::int64_t first_linear_query =
      static_cast<std::int64_t>(layout.window_size) + layout.visible_sink_count;
  const mx::array token_position = mx::reshape(
      mx::astype(mx::arange(layout.token_count, mx::int32, stream), mx::int64, stream), {1, 1, layout.token_count, 1},
      stream);
  const mx::array has_linear =
      mx::greater_equal(token_position, mx::array(first_linear_query, mx::int64), stream);
  const mx::array gate_by_head = mx::reshape(window_gate, {1, layout.head_count, 1, 1}, stream);
  return mx::where(has_linear, gate_by_head, mx::array(1.0f, gate_by_head.dtype()), stream);
}

}  // namespace

mx::array chunkwise_hybrid_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                     const mx::array& query_features, const mx::array& key_features,
                                     const mx::array& window_gate, int window_size, int sink_token_count,
                                     float window_logit_scale, mx::StreamOrDevice stream) {
  validate_inputs(queries, keys, values, query_features, key_features, window_gate, window_size, sink_token_count);
  const HybridChunkLayout layout = make_chunk_layout(queries, window_size, sink_token_count);
  const WindowedAttentionSums window = window_shifted_sums(
      queries, keys, values, layout.window_size, layout.visible_sink_count, window_logit_scale, stream);
  // Short-circuit the linear branch when every query's entire past fits inside window + sinks.
  if (static_cast<std::int64_t>(layout.window_size) + layout.visible_sink_count >= layout.token_count) {
    const mx::array combined = mx::divide(window.numerator, window.denominator, stream);
    return combined.dtype() == values.dtype() ? combined : mx::astype(combined, values.dtype(), stream);
  }
  const LinearMasks masks = make_linear_masks(layout, stream);
  const mx::array value_chunks = cut_into_tiles(values, layout.chunk_length, stream);
  const mx::array query_feature_chunks = cut_into_tiles(query_features, layout.chunk_length, stream);
  const mx::array key_feature_chunks =
      cut_into_tiles(linear_key_features(key_features, layout, stream), layout.chunk_length, stream);
  const WindowedAttentionSums pair_part = linear_pair_branch(
      query_feature_chunks, shift_tiles_forward_by_one(key_feature_chunks, stream),
      shift_tiles_forward_by_one(value_chunks, stream), masks.previous_chunk_linear, stream);
  const WindowedAttentionSums prefix_part =
      prefix_branch(query_feature_chunks, key_feature_chunks, value_chunks, stream);
  const mx::array gate = effective_window_gate_sequence(window_gate, layout, stream);
  const mx::array pair_numerator = untile_sequence(pair_part.numerator, layout.token_count, stream);
  const mx::array prefix_numerator = untile_sequence(prefix_part.numerator, layout.token_count, stream);
  const mx::array pair_denominator = untile_sequence(pair_part.denominator, layout.token_count, stream);
  const mx::array prefix_denominator = untile_sequence(prefix_part.denominator, layout.token_count, stream);
  const mx::array numerator =
      mx::add(mx::add(mx::multiply(gate, window.numerator, stream), pair_numerator, stream), prefix_numerator, stream);
  const mx::array denominator = mx::add(
      mx::add(mx::multiply(gate, window.denominator, stream), pair_denominator, stream), prefix_denominator, stream);
  const mx::array combined = mx::divide(numerator, denominator, stream);
  return combined.dtype() == values.dtype() ? combined : mx::astype(combined, values.dtype(), stream);
}

mx::array hedgehog_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                             const HedgehogHeadParameters& head_parameters, int window_size, int sink_token_count,
                             mx::StreamOrDevice stream) {
  if (queries.ndim() != 4) {
    throw std::invalid_argument("hedgehog attention expects per-head tensors (B, H, N, d)");
  }
  // Only the window branch is scaled: phi takes raw q and k, as in the LoLCATs code.
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(queries.shape(3)));
  const mx::array query_features = hedgehog_feature_map(queries, head_parameters.query_feature_map_weight, stream);
  const mx::array key_features = hedgehog_feature_map(keys, head_parameters.key_feature_map_weight, stream);
  const mx::array window_gate = mx::sigmoid(head_parameters.window_gate_logit, stream);
  return chunkwise_hybrid_attention(queries, keys, values, query_features, key_features, window_gate, window_size,
                                    sink_token_count, window_logit_scale, stream);
}

}  // namespace mixbench::hedgehog_linear_attention
