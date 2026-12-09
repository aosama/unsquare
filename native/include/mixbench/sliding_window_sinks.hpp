#pragma once

#include <optional>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Shared block-banded sliding-window + attention-sink primitive and its recurrent
// ring+sink KV cache (#25, #30, #31). Used by both sliding_window_attention and
// hedgehog_linear_attention so window masking, sink deduplication, and ring-buffer
// eviction live in one place.

// Unnormalized shifted-exponential window contributions:
//   numerator   = sum_{j in W(n)} exp(a_nj - c_n) v_j,  shape (..., tile_len, d_v)
//   denominator = sum_{j in W(n)} exp(a_nj - c_n),      shape (..., tile_len, 1)
// where c_n = max_{j in W(n)} a_nj keeps every exponent <= 0.
struct WindowedAttentionSums {
  mlx::core::array numerator;
  mlx::core::array denominator;
};

// First visible_sink_count rows of (B, H, N, d) reshaped to (B, H, 1, s, d) so
// matmul broadcasts over tiles without copying sink rows per tile.
mlx::core::array sink_prefix_rows(const mlx::core::array& head_states, int visible_sink_count,
                                  mlx::core::StreamOrDevice stream = {});

// (tiles, tile_length, 2 * tile_length): true where key column c is inside [0, window_size)
// behind query row i and is not a padding slot of tile 0.
mlx::core::array window_band_visibility_mask(int tile_count, int tile_length, int window_size,
                                             mlx::core::StreamOrDevice stream = {});

// (tiles, tile_length, visible_sink_count): true where query_pos - sink_pos >= window_size,
// preventing sinks already inside the local band from being counted twice and preserving causality.
mlx::core::array window_sink_visibility_mask(int tile_count, int tile_length, int window_size, int visible_sink_count,
                                             mlx::core::StreamOrDevice stream = {});

// Sequence-level sliding window + optional sinks returning normalized softmax attention
// (B, H, N, d). Uses the fused Flash Metal kernel on GPU when no training dropout is active,
// falling back to the tiled implementation otherwise.
mlx::core::array window_softmax_attention(const mlx::core::array& queries, const mlx::core::array& keys,
                                          const mlx::core::array& values, int window_size, int visible_sink_count,
                                          float logit_scale, float attention_dropout_probability, bool is_training,
                                          mlx::core::StreamOrDevice stream = {});

// Sequence-level sliding window + optional sinks returning unnormalized shifted-exponential
// sums (B, H, N, d) and (B, H, N, 1) for hybrid mixers like Hedgehog. Uses the fused Flash
// Metal kernel on GPU when supported, falling back to the tiled implementation otherwise.
WindowedAttentionSums window_shifted_sums(const mlx::core::array& queries, const mlx::core::array& keys,
                                          const mlx::core::array& values, int window_size, int visible_sink_count,
                                          float logit_scale, mlx::core::StreamOrDevice stream = {});

// Block-banded sliding window + optional sinks returning unnormalized shifted-exponential
// sums over each tile (for hybrid mixers like Hedgehog Eq. 6).
WindowedAttentionSums tiled_window_shifted_sums(const mlx::core::array& query_tiles, const mlx::core::array& keys,
                                                const mlx::core::array& values, const mlx::core::array& key_band,
                                                const mlx::core::array& value_band, int window_size,
                                                int visible_sink_count, float logit_scale,
                                                mlx::core::StreamOrDevice stream = {});

// Block-banded sliding window + optional sinks returning normalized softmax attention
// outputs over each tile (for sliding_window_attention).
mlx::core::array tiled_window_softmax_attention(const mlx::core::array& query_tiles, const mlx::core::array& keys,
                                                const mlx::core::array& values, const mlx::core::array& key_band,
                                                const mlx::core::array& value_band, int window_size,
                                                int visible_sink_count, float logit_scale,
                                                float attention_dropout_probability, bool is_training,
                                                mlx::core::StreamOrDevice stream = {});

// Bounded ring-buffer + permanent attention-sink KV cache for token-by-token decoding.
// Capacity is O(window_size + sink_token_count) per head, independent of sequence length.
class RingSinkKvCache {
 public:
  struct EvictedEntry {
    mlx::core::array key;    // (B, H, 1, d)
    mlx::core::array value;  // (B, H, 1, d)
  };

  struct VisibleEntries {
    mlx::core::array keys;    // (B, H, visible_count, d)
    mlx::core::array values;  // (B, H, visible_count, d)
  };

  RingSinkKvCache(int window_size, int sink_token_count, int batch_size, int head_count, int head_width,
                  mlx::core::StreamOrDevice stream = {});

  // Appends (key, value) each shaped (B, H, d). Returns the evicted (key, value) when a
  // non-sink token leaves the ring (tokens_seen - window_size >= sink_token_count), so
  // hybrid decoders like Hedgehog can fold it into their linear state.
  std::optional<EvictedEntry> append(const mlx::core::array& key, const mlx::core::array& value);

  // Visible keys and values for the most recently appended token: all filled ring slots
  // plus all sink rows already evicted from the ring.
  VisibleEntries visible_entries() const;

  // Normalized softmax attention for query_row (B, H, 1, d) -> (B, H, 1, d).
  mlx::core::array attend_softmax(const mlx::core::array& query_row, float logit_scale) const;

  // Unnormalized shifted-exponential sums for query_row (B, H, 1, d).
  WindowedAttentionSums attend_shifted_sums(const mlx::core::array& query_row, float logit_scale) const;

  // Evaluates the internal ring and sink tensors to keep the lazy graph bounded across steps.
  void evaluate_state(const mlx::core::array& extra_output);
  std::vector<mlx::core::array> state_tensors() const;

  int window_size() const { return window_size_; }
  int sink_token_count() const { return sink_token_count_; }
  int batch_size() const { return batch_size_; }
  int head_count() const { return head_count_; }
  int head_width() const { return head_width_; }
  int tokens_seen() const { return tokens_seen_; }

 private:
  int window_size_;
  int sink_token_count_;
  int batch_size_;
  int head_count_;
  int head_width_;
  mlx::core::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mlx::core::array key_ring_;
  mlx::core::array value_ring_;
  mlx::core::array sink_keys_;
  mlx::core::array sink_values_;
};

}  // namespace mixbench
