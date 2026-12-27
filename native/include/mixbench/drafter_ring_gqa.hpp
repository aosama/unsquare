#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Fixed-capacity in-place circular KV cache and fused 8:1 GQA sliding-window Flash kernel
// for block-drafted speculative drafters (Issue #47; DFlash2 geometry: H_q=16, H_kv=2, D=256,
// retained_capacity=2047, block_size=8, causal or bidirectional intra-block mask).
class DrafterRingGqaCache {
 public:
  DrafterRingGqaCache(int window_capacity, int query_head_count, int kv_head_count, int head_width,
                      mlx::core::Dtype dtype = mlx::core::bfloat16,
                      mlx::core::StreamOrDevice stream = {});

  // Appends newly committed target-tap context KV rows [context_rows, H_kv, D] into the circular
  // buffer in-place via slice_update without reallocating or copying the retained window.
  void append_committed_context(const mlx::core::array& context_keys,
                                const mlx::core::array& context_values);

  // Evaluates draft block attention for block_queries [Q, H_q, D] against all retained ring context
  // rows plus live [block_keys, block_values] [Q, H_kv, D], returning [Q, H_q, D].
  // When block_is_causal is false (DFlash2 bidirectional block), every block row sees all Q block rows;
  // when true, block row r sees only block rows 0..r.
  mlx::core::array attend_draft_block(const mlx::core::array& block_queries,
                                      const mlx::core::array& block_keys,
                                      const mlx::core::array& block_values,
                                      bool block_is_causal,
                                      float logit_scale) const;

  int window_capacity() const { return window_capacity_; }
  int filled_count() const { return filled_count_; }
  int write_cursor() const { return write_cursor_; }
  int total_committed() const { return total_committed_; }

 private:
  int window_capacity_;
  int query_head_count_;
  int kv_head_count_;
  int head_width_;
  mlx::core::Dtype dtype_;
  mlx::core::StreamOrDevice stream_;
  int filled_count_ = 0;
  int write_cursor_ = 0;
  int total_committed_ = 0;
  mlx::core::array key_ring_;   // [window_capacity, H_kv, D]
  mlx::core::array value_ring_; // [window_capacity, H_kv, D]
};

// Baseline composed path reproducing per-round KV slice/concatenation + materialized [Q, filled + Q]
// additive mask + generic GQA SDPA, used for numerical parity verification and A-B-A benchmarking (#47).
class DrafterConcatMaskedBaseline {
 public:
  DrafterConcatMaskedBaseline(int window_capacity, int query_head_count, int kv_head_count, int head_width,
                              mlx::core::Dtype dtype = mlx::core::bfloat16,
                              mlx::core::StreamOrDevice stream = {});

  void append_committed_context(const mlx::core::array& context_keys,
                                const mlx::core::array& context_values);

  mlx::core::array attend_draft_block(const mlx::core::array& block_queries,
                                      const mlx::core::array& block_keys,
                                      const mlx::core::array& block_values,
                                      bool block_is_causal,
                                      float logit_scale) const;

 private:
  int window_capacity_;
  int query_head_count_;
  int kv_head_count_;
  int head_width_;
  mlx::core::Dtype dtype_;
  mlx::core::StreamOrDevice stream_;
  int filled_count_ = 0;
  mlx::core::array retained_keys_;   // [1, H_kv, filled, D]
  mlx::core::array retained_values_; // [1, H_kv, filled, D]
};

}  // namespace mixbench
