#include "mixbench/gated_deltanet/draft_tree_verification.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr int kMaxDfsSavedSlotCapacity = 16;
constexpr int kMetalSupportedKeyWidth = 128;
constexpr int kMetalValueRowBlock = 4;
constexpr int kMetalSimdThreads = 32;

int require_positive_dim(int dimension, const char* dimension_label) {
  if (dimension < 1) {
    throw std::invalid_argument(std::string("draft tree verification requires positive ") + dimension_label);
  }
  return dimension;
}

int bucket_saved_slot_capacity(int peak_slots) {
  if (peak_slots <= 0) {
    return 0;
  }
  // Fine-grained 1- and 2-slot buckets keep 32-thread TG SRAM at 512 B / 1 KiB so typical
  // binary/ternary draft trees never hit Apple GPU's 32 KiB threadgroup-memory occupancy cap.
  if (peak_slots == 1) {
    return 1;
  }
  if (peak_slots <= 2) {
    return 2;
  }
  if (peak_slots <= 4) {
    return 4;
  }
  if (peak_slots <= 8) {
    return 8;
  }
  if (peak_slots <= kMaxDfsSavedSlotCapacity) {
    return kMaxDfsSavedSlotCapacity;
  }
  throw std::invalid_argument("draft tree branching depth exceeds 16 threadgroup SRAM save slots");
}

int compute_subtree_sizes(int node_index, const std::vector<std::vector<int>>& children_by_node,
                          std::vector<int>& visit_state, std::vector<int>& subtree_sizes) {
  if (visit_state[node_index] == 1) {
    throw std::invalid_argument("draft tree parent_rows contains a cycle");
  }
  if (visit_state[node_index] == 2) {
    return subtree_sizes[node_index];
  }
  visit_state[node_index] = 1;
  int total_nodes = 1;
  for (int child_node : children_by_node[node_index]) {
    total_nodes += compute_subtree_sizes(child_node, children_by_node, visit_state, subtree_sizes);
  }
  visit_state[node_index] = 2;
  subtree_sizes[node_index] = total_nodes;
  return total_nodes;
}

struct DfsScheduleBuilder {
  const std::vector<std::vector<int>>& children_by_node;
  std::vector<int> free_slots;
  int next_fresh_slot = 0;
  int peak_slot_count = 0;
  DraftTreeDfsSchedule schedule;

  int acquire_slot() {
    if (!free_slots.empty()) {
      const int reused_slot = free_slots.back();
      free_slots.pop_back();
      return reused_slot;
    }
    const int allocated_slot = next_fresh_slot++;
    peak_slot_count = std::max(peak_slot_count, next_fresh_slot);
    return allocated_slot;
  }

  void visit_node(int node_index, int incoming_load_slot) {
    const std::vector<int>& children = children_by_node[node_index];
    const int saved_slot = (children.size() >= 2) ? acquire_slot() : -1;
    schedule.dfs_rows.push_back(static_cast<std::int32_t>(node_index));
    schedule.load_slots.push_back(static_cast<std::int32_t>(incoming_load_slot));
    schedule.save_slots.push_back(static_cast<std::int32_t>(saved_slot));
    if (children.empty()) {
      return;
    }
    // First child continues directly from the parent's live register state (-1).
    visit_node(children[0], -1);
    for (std::size_t child_pos = 1; child_pos < children.size(); ++child_pos) {
      const bool is_last_child = (child_pos + 1 == children.size());
      if (is_last_child && saved_slot >= 0) {
        // Releasing before recursing allows the largest subtree to reuse this slot immediately.
        free_slots.push_back(saved_slot);
      }
      visit_node(children[child_pos], saved_slot);
    }
  }
};

void validate_round_inputs(const DraftTreeRoundInputs& round_inputs, int key_head_count, int value_head_count,
                           int key_width, int value_width, int expected_rows) {
  const mx::Dtype qkv_dtype = round_inputs.queries.dtype();
  if (qkv_dtype != mx::float32 && qkv_dtype != mx::bfloat16) {
    throw std::invalid_argument("draft tree queries/keys/values must be float32 or bfloat16");
  }
  if (round_inputs.keys.dtype() != qkv_dtype || round_inputs.values.dtype() != qkv_dtype) {
    throw std::invalid_argument("draft tree queries, keys, and values must share the same dtype");
  }
  if (round_inputs.decays.dtype() != mx::float32 || round_inputs.update_rates.dtype() != mx::float32) {
    throw std::invalid_argument("draft tree decays and update_rates must be float32");
  }
  const mx::Shape expected_qk{expected_rows, key_head_count, key_width};
  const mx::Shape expected_v{expected_rows, value_head_count, value_width};
  const mx::Shape expected_gates{expected_rows, value_head_count};
  if (round_inputs.queries.shape() != expected_qk || round_inputs.keys.shape() != expected_qk ||
      round_inputs.values.shape() != expected_v || round_inputs.decays.shape() != expected_gates ||
      round_inputs.update_rates.shape() != expected_gates) {
    throw std::invalid_argument("draft tree round input shapes do not match configured head geometry");
  }
}

void validate_kept_rows(const std::vector<std::int32_t>& kept_rows, int row_count) {
  if (kept_rows.empty()) {
    throw std::invalid_argument("kept_rows must contain at least one accepted row");
  }
  for (std::int32_t row_index : kept_rows) {
    if (row_index < 0 || row_index >= row_count) {
      throw std::invalid_argument("kept_rows entry is outside [0, row_count)");
    }
  }
}

bool can_use_metal_tree_kernels(int key_width, int value_width, mx::StreamOrDevice stream) {
  return mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
         key_width == kMetalSupportedKeyWidth && (value_width % kMetalValueRowBlock == 0);
}

// Shared MSL text for 8-lane cooperative Gated DeltaNet row stepping with explicit scalar
// float4 registers (state_0..state_3) so Metal Clang emits zero stack alloca instructions.
constexpr const char* kTreeStepMetalHeader = R"METAL(
template <typename InT, typename KeyPtr>
inline void load_four_key_segments(KeyPtr key_row, int key_segment_index,
                                   thread float4& k0, thread float4& k1,
                                   thread float4& k2, thread float4& k3) {
  k0 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 0)));
  k1 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 8)));
  k2 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 16)));
  k3 = float4(*(const device vec<InT, 4>*)(key_row + 4 * (key_segment_index + 24)));
}

inline float decay_and_recall_row(float current_decay,
                                  float4 k0, float4 k1, float4 k2, float4 k3,
                                  thread float4& s0, thread float4& s1,
                                  thread float4& s2, thread float4& s3) {
  // Keep explicit multiply before fma so rounding matches sequential replay bit-for-bit (0 ULP).
  s0 *= current_decay;
  s1 *= current_decay;
  s2 *= current_decay;
  s3 *= current_decay;
  float2 dot_partials = 0.0f;
  dot_partials = metal::fma(s0.xy, k0.xy, dot_partials);
  dot_partials = metal::fma(s0.zw, k0.zw, dot_partials);
  dot_partials = metal::fma(s1.xy, k1.xy, dot_partials);
  dot_partials = metal::fma(s1.zw, k1.zw, dot_partials);
  dot_partials = metal::fma(s2.xy, k2.xy, dot_partials);
  dot_partials = metal::fma(s2.zw, k2.zw, dot_partials);
  dot_partials = metal::fma(s3.xy, k3.xy, dot_partials);
  dot_partials = metal::fma(s3.zw, k3.zw, dot_partials);
  float remembered = dot_partials.x + dot_partials.y;
  remembered += metal::simd_shuffle_xor(remembered, 4);
  remembered += metal::simd_shuffle_xor(remembered, 2);
  remembered += metal::simd_shuffle_xor(remembered, 1);
  return remembered;
}

inline void apply_rank1_delta_row(float prediction_delta,
                                  float4 k0, float4 k1, float4 k2, float4 k3,
                                  thread float4& s0, thread float4& s1,
                                  thread float4& s2, thread float4& s3) {
  const float4 delta_vec = float4(prediction_delta);
  s0 = metal::fma(k0, delta_vec, s0);
  s1 = metal::fma(k1, delta_vec, s1);
  s2 = metal::fma(k2, delta_vec, s2);
  s3 = metal::fma(k3, delta_vec, s3);
}

inline float query_updated_state_row(float4 q0, float4 q1, float4 q2, float4 q3,
                                     float4 s0, float4 s1, float4 s2, float4 s3) {
  float2 q_partials = 0.0f;
  q_partials = metal::fma(s0.xy, q0.xy, q_partials);
  q_partials = metal::fma(s0.zw, q0.zw, q_partials);
  q_partials = metal::fma(s1.xy, q1.xy, q_partials);
  q_partials = metal::fma(s1.zw, q1.zw, q_partials);
  q_partials = metal::fma(s2.xy, q2.xy, q_partials);
  q_partials = metal::fma(s2.zw, q2.zw, q_partials);
  q_partials = metal::fma(s3.xy, q3.xy, q_partials);
  q_partials = metal::fma(s3.zw, q3.zw, q_partials);
  float reduced_q = q_partials.x + q_partials.y;
  reduced_q += metal::simd_shuffle_down(reduced_q, 4);
  reduced_q += metal::simd_shuffle_down(reduced_q, 2);
  reduced_q += metal::simd_shuffle_down(reduced_q, 1);
  return reduced_q;
}
)METAL";

// Baseline Pass 1: tree walk only (discards register state, emits outputs).
const mx::fast::CustomKernelFunction& baseline_tree_only_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_gdn_tree_baseline",
      {"queries", "keys", "values", "decays", "update_rates", "recurrent_state",
       "dfs_rows", "load_slots", "save_slots"},
      {"outputs"},
      R"METAL(
        const int thread_index = int(thread_position_in_threadgroup.x);
        const int value_head_index = int(threadgroup_position_in_grid.y);
        const int key_head_index = value_head_index / (Hv / Hk);
        const int value_row = int(threadgroup_position_in_grid.x) * 4 + (thread_index / 8);
        const int key_segment_index = thread_index % 8;
        const int tree_row_count = int(dfs_rows_shape[0]);
        const device float4* input_state =
            (const device float4*)(recurrent_state + ((size_t)value_head_index * Dv + value_row) * 128ul);

        float4 s0 = input_state[key_segment_index + 0];
        float4 s1 = input_state[key_segment_index + 8];
        float4 s2 = input_state[key_segment_index + 16];
        float4 s3 = input_state[key_segment_index + 24];

        threadgroup float4 saved_states[(SAVED_SLOTS > 0 ? SAVED_SLOTS : 1) * 32 * 4];

        for (int step_index = 0; step_index < tree_row_count; ++step_index) {
          const int row_index = dfs_rows[step_index];
          const int load_slot = load_slots[step_index];
          if (load_slot == -2) {
            s0 = input_state[key_segment_index + 0];
            s1 = input_state[key_segment_index + 8];
            s2 = input_state[key_segment_index + 16];
            s3 = input_state[key_segment_index + 24];
          } else if constexpr (SAVED_SLOTS > 0) {
            if (load_slot >= 0) {
              const int slot_base = (load_slot * 32 + thread_index) * 4;
              s0 = saved_states[slot_base + 0];
              s1 = saved_states[slot_base + 1];
              s2 = saved_states[slot_base + 2];
              s3 = saved_states[slot_base + 3];
            }
          }
          const device InT* key_row = keys + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 k0, k1, k2, k3;
          load_four_key_segments<InT>(key_row, key_segment_index, k0, k1, k2, k3);

          const float current_decay = float(decays[(size_t)row_index * Hv + value_head_index]);
          const float current_rate = float(update_rates[(size_t)row_index * Hv + value_head_index]);
          const float current_val = float(values[((size_t)row_index * Hv + value_head_index) * Dv + value_row]);

          const float remembered = decay_and_recall_row(current_decay, k0, k1, k2, k3, s0, s1, s2, s3);
          const float prediction_delta = (current_val - remembered) * current_rate;
          apply_rank1_delta_row(prediction_delta, k0, k1, k2, k3, s0, s1, s2, s3);
          const device InT* query_row = queries + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 q0, q1, q2, q3;
          load_four_key_segments<InT>(query_row, key_segment_index, q0, q1, q2, q3);
          const float out_scalar = query_updated_state_row(q0, q1, q2, q3, s0, s1, s2, s3);

          if (key_segment_index == 0) {
            outputs[((size_t)row_index * Hv + value_head_index) * Dv + value_row] = InT(out_scalar);
          }
          if constexpr (SAVED_SLOTS > 0) {
            const int save_slot = save_slots[step_index];
            if (save_slot >= 0) {
              const int slot_base = (save_slot * 32 + thread_index) * 4;
              saved_states[slot_base + 0] = s0;
              saved_states[slot_base + 1] = s1;
              saved_states[slot_base + 2] = s2;
              saved_states[slot_base + 3] = s3;
            }
          }
        }
      )METAL",
      kTreeStepMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Baseline Pass 2: re-reads recurrent_state and replays kept_rows with 8-lane shuffle reductions.
const mx::fast::CustomKernelFunction& baseline_replay_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_gdn_tree_replay_baseline",
      {"keys", "values", "decays", "update_rates", "recurrent_state", "kept_rows"},
      {"next_recurrent_state"},
      R"METAL(
        const int thread_index = int(thread_position_in_threadgroup.x);
        const int value_head_index = int(threadgroup_position_in_grid.y);
        const int key_head_index = value_head_index / (Hv / Hk);
        const int value_row = int(threadgroup_position_in_grid.x) * 16 + (thread_index / 8);
        const int key_segment_index = thread_index % 8;
        const int kept_count = int(kept_rows_shape[0]);
        const size_t state_offset = ((size_t)value_head_index * Dv + value_row) * 128ul;
        const device float4* input_state = (const device float4*)(recurrent_state + state_offset);

        float4 s0 = input_state[key_segment_index + 0];
        float4 s1 = input_state[key_segment_index + 8];
        float4 s2 = input_state[key_segment_index + 16];
        float4 s3 = input_state[key_segment_index + 24];

        for (int kept_step = 0; kept_step < kept_count; ++kept_step) {
          const int row_index = kept_rows[kept_step];
          const device InT* key_row = keys + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 k0, k1, k2, k3;
          load_four_key_segments<InT>(key_row, key_segment_index, k0, k1, k2, k3);
          const float current_decay = float(decays[(size_t)row_index * Hv + value_head_index]);
          const float current_rate = float(update_rates[(size_t)row_index * Hv + value_head_index]);
          const float current_val = float(values[((size_t)row_index * Hv + value_head_index) * Dv + value_row]);
          const float remembered = decay_and_recall_row(current_decay, k0, k1, k2, k3, s0, s1, s2, s3);
          const float4 delta_vec = float4((current_val - remembered) * current_rate);
          s0 = metal::fma(k0, delta_vec, s0);
          s1 = metal::fma(k1, delta_vec, s1);
          s2 = metal::fma(k2, delta_vec, s2);
          s3 = metal::fma(k3, delta_vec, s3);
        }

        device float4* output_state = (device float4*)(next_recurrent_state + state_offset);
        output_state[key_segment_index + 0] = s0;
        output_state[key_segment_index + 8] = s1;
        output_state[key_segment_index + 16] = s2;
        output_state[key_segment_index + 24] = s3;
      )METAL",
      kTreeStepMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Round-0 / post-flush lazy tree walk (no pending commit): emits outputs + compact round_deltas.
const mx::fast::CustomKernelFunction& lazy_tree_no_pending_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_gdn_lazy_tree_initial",
      {"queries", "keys", "values", "decays", "update_rates", "recurrent_state",
       "dfs_rows", "load_slots", "save_slots"},
      {"outputs", "round_deltas"},
      R"METAL(
        // Keep 32-thread (1-simdgroup, 4-value-row) threadgroups rather than 128-thread TGs:
        // each thread holds 16 state floats + 16 q/k floats in GPRs, so 128-thread TGs cross the
        // per-core register/SRAM occupancy cliff (halving active threads/core and losing ~30%).
        const int thread_index = int(thread_position_in_threadgroup.x);
        const int value_head_index = int(threadgroup_position_in_grid.y);
        const int key_head_index = value_head_index / (Hv / Hk);
        const int value_row = int(threadgroup_position_in_grid.x) * 4 + (thread_index / 8);
        const int key_segment_index = thread_index % 8;
        const int tree_row_count = int(dfs_rows_shape[0]);
        const device float4* input_state =
            (const device float4*)(recurrent_state + ((size_t)value_head_index * Dv + value_row) * 128ul);

        float4 s0 = input_state[key_segment_index + 0];
        float4 s1 = input_state[key_segment_index + 8];
        float4 s2 = input_state[key_segment_index + 16];
        float4 s3 = input_state[key_segment_index + 24];

        threadgroup float4 saved_states[(SAVED_SLOTS > 0 ? SAVED_SLOTS : 1) * 32 * 4];

        for (int step_index = 0; step_index < tree_row_count; ++step_index) {
          const int row_index = dfs_rows[step_index];
          if constexpr (MULTI_ROOT != 0 || SAVED_SLOTS > 0) {
            const int load_slot = load_slots[step_index];
            if constexpr (MULTI_ROOT != 0) {
              if (load_slot == -2) {
                s0 = input_state[key_segment_index + 0];
                s1 = input_state[key_segment_index + 8];
                s2 = input_state[key_segment_index + 16];
                s3 = input_state[key_segment_index + 24];
              }
            }
            if constexpr (SAVED_SLOTS > 0) {
              if (load_slot >= 0) {
                const int slot_base = (load_slot * 32 + thread_index) * 4;
                s0 = saved_states[slot_base + 0];
                s1 = saved_states[slot_base + 1];
                s2 = saved_states[slot_base + 2];
                s3 = saved_states[slot_base + 3];
              }
            }
          }
          // Retire k0..k3 before loading q0..q3 so live float4 vectors stay at 32 floats (s + k/q)
          // instead of 48 floats (s + k + q), preserving high SIMD-group occupancy on Apple GPUs.
          const device InT* key_row = keys + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 k0, k1, k2, k3;
          load_four_key_segments<InT>(key_row, key_segment_index, k0, k1, k2, k3);

          const float current_decay = float(decays[(size_t)row_index * Hv + value_head_index]);
          const float current_rate = float(update_rates[(size_t)row_index * Hv + value_head_index]);
          const size_t val_offset = ((size_t)row_index * Hv + value_head_index) * Dv + value_row;
          const float current_val = float(values[val_offset]);

          const float remembered = decay_and_recall_row(current_decay, k0, k1, k2, k3, s0, s1, s2, s3);
          const float prediction_delta = (current_val - remembered) * current_rate;
          apply_rank1_delta_row(prediction_delta, k0, k1, k2, k3, s0, s1, s2, s3);

          const device InT* query_row = queries + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 q0, q1, q2, q3;
          load_four_key_segments<InT>(query_row, key_segment_index, q0, q1, q2, q3);
          const float out_scalar = query_updated_state_row(q0, q1, q2, q3, s0, s1, s2, s3);

          if (key_segment_index == 0) {
            outputs[val_offset] = InT(out_scalar);
            round_deltas[val_offset] = prediction_delta;
          }
          if constexpr (SAVED_SLOTS > 0) {
            const int save_slot = save_slots[step_index];
            if (save_slot >= 0) {
              const int slot_base = (save_slot * 32 + thread_index) * 4;
              saved_states[slot_base + 0] = s0;
              saved_states[slot_base + 1] = s1;
              saved_states[slot_base + 2] = s2;
              saved_states[slot_base + 3] = s3;
            }
          }
        }
      )METAL",
      kTreeStepMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Prologue-fused lazy commit + tree walk (#44 Option A):
// Loads S^{(t-1)} once, applies Round (t-1)'s kept rank-a delta updates in registers with zero
// warp reductions, writes committed S^{(t)} once, and immediately walks Round t's DFS tree.
const mx::fast::CustomKernelFunction& lazy_tree_fused_prologue_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_gdn_lazy_tree_fused_prologue",
      {"queries", "keys", "values", "decays", "update_rates", "recurrent_state",
       "dfs_rows", "load_slots", "save_slots",
       "prev_keys", "prev_decays", "prev_deltas", "pending_kept_rows"},
      {"outputs", "round_deltas", "committed_base_state"},
      R"METAL(
        const int thread_index = int(thread_position_in_threadgroup.x);
        const int value_head_index = int(threadgroup_position_in_grid.y);
        const int key_head_index = value_head_index / (Hv / Hk);
        const int value_row = int(threadgroup_position_in_grid.x) * 4 + (thread_index / 8);
        const int key_segment_index = thread_index % 8;
        const int tree_row_count = int(dfs_rows_shape[0]);
        const int pending_kept_count = int(pending_kept_rows_shape[0]);
        const size_t state_offset = ((size_t)value_head_index * Dv + value_row) * 128ul;
        const device float4* input_state = (const device float4*)(recurrent_state + state_offset);

        // Evolve s0..s3 directly in place (avoiding a second 16-float base_s0..base_s3 live range
        // across the DFS loop, which would cross the 32-GPR occupancy cliff on Apple GPUs).
        float4 s0 = input_state[key_segment_index + 0];
        float4 s1 = input_state[key_segment_index + 8];
        float4 s2 = input_state[key_segment_index + 16];
        float4 s3 = input_state[key_segment_index + 24];

        for (int kept_step = 0; kept_step < pending_kept_count; ++kept_step) {
          const int prev_row = pending_kept_rows[kept_step];
          const device PrevInT* prev_key_row = prev_keys + ((size_t)prev_row * Hk + key_head_index) * 128ul;
          float4 pk0, pk1, pk2, pk3;
          load_four_key_segments<PrevInT>(prev_key_row, key_segment_index, pk0, pk1, pk2, pk3);
          const float prev_decay = float(prev_decays[(size_t)prev_row * Hv + value_head_index]);
          const float prev_delta = prev_deltas[((size_t)prev_row * Hv + value_head_index) * Dv + value_row];
          const float4 delta_vec = float4(prev_delta);
          s0 *= prev_decay;
          s1 *= prev_decay;
          s2 *= prev_decay;
          s3 *= prev_decay;
          s0 = metal::fma(pk0, delta_vec, s0);
          s1 = metal::fma(pk1, delta_vec, s1);
          s2 = metal::fma(pk2, delta_vec, s2);
          s3 = metal::fma(pk3, delta_vec, s3);
        }

        device float4* committed_out = (device float4*)(committed_base_state + state_offset);
        committed_out[key_segment_index + 0] = s0;
        committed_out[key_segment_index + 8] = s1;
        committed_out[key_segment_index + 16] = s2;
        committed_out[key_segment_index + 24] = s3;

        threadgroup float4 saved_states[(SAVED_SLOTS > 0 ? SAVED_SLOTS : 1) * 32 * 4];

        for (int step_index = 0; step_index < tree_row_count; ++step_index) {
          const int row_index = dfs_rows[step_index];
          if constexpr (MULTI_ROOT != 0 || SAVED_SLOTS > 0) {
            const int load_slot = load_slots[step_index];
            if constexpr (MULTI_ROOT != 0) {
              if (load_slot == -2) {
                s0 = committed_out[key_segment_index + 0];
                s1 = committed_out[key_segment_index + 8];
                s2 = committed_out[key_segment_index + 16];
                s3 = committed_out[key_segment_index + 24];
              }
            }
            if constexpr (SAVED_SLOTS > 0) {
              if (load_slot >= 0) {
                const int slot_base = (load_slot * 32 + thread_index) * 4;
                s0 = saved_states[slot_base + 0];
                s1 = saved_states[slot_base + 1];
                s2 = saved_states[slot_base + 2];
                s3 = saved_states[slot_base + 3];
              }
            }
          }
          const device InT* key_row = keys + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 k0, k1, k2, k3;
          load_four_key_segments<InT>(key_row, key_segment_index, k0, k1, k2, k3);

          const float current_decay = float(decays[(size_t)row_index * Hv + value_head_index]);
          const float current_rate = float(update_rates[(size_t)row_index * Hv + value_head_index]);
          const size_t val_offset = ((size_t)row_index * Hv + value_head_index) * Dv + value_row;
          const float current_val = float(values[val_offset]);

          const float remembered = decay_and_recall_row(current_decay, k0, k1, k2, k3, s0, s1, s2, s3);
          const float prediction_delta = (current_val - remembered) * current_rate;
          apply_rank1_delta_row(prediction_delta, k0, k1, k2, k3, s0, s1, s2, s3);
          const device InT* query_row = queries + ((size_t)row_index * Hk + key_head_index) * 128ul;
          float4 q0, q1, q2, q3;
          load_four_key_segments<InT>(query_row, key_segment_index, q0, q1, q2, q3);
          const float out_scalar = query_updated_state_row(q0, q1, q2, q3, s0, s1, s2, s3);

          if (key_segment_index == 0) {
            outputs[val_offset] = InT(out_scalar);
            round_deltas[val_offset] = prediction_delta;
          }
          if constexpr (SAVED_SLOTS > 0) {
            const int save_slot = save_slots[step_index];
            if (save_slot >= 0) {
              const int slot_base = (save_slot * 32 + thread_index) * 4;
              saved_states[slot_base + 0] = s0;
              saved_states[slot_base + 1] = s1;
              saved_states[slot_base + 2] = s2;
              saved_states[slot_base + 3] = s3;
            }
          }
        }
      )METAL",
      kTreeStepMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Lightweight zero-shuffle rank-a flush kernel for turn completion / checkpoint boundaries.
const mx::fast::CustomKernelFunction& lazy_flush_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_gdn_lazy_flush",
      {"prev_keys", "prev_decays", "prev_deltas", "recurrent_state", "pending_kept_rows"},
      {"committed_state"},
      R"METAL(
        const int thread_index = int(thread_position_in_threadgroup.x);
        const int value_head_index = int(threadgroup_position_in_grid.y);
        const int key_head_index = value_head_index / (Hv / Hk);
        const int value_row = int(threadgroup_position_in_grid.x) * 16 + (thread_index / 8);
        const int key_segment_index = thread_index % 8;
        const int pending_kept_count = int(pending_kept_rows_shape[0]);
        const size_t state_offset = ((size_t)value_head_index * Dv + value_row) * 128ul;
        const device float4* input_state = (const device float4*)(recurrent_state + state_offset);

        float4 s0 = input_state[key_segment_index + 0];
        float4 s1 = input_state[key_segment_index + 8];
        float4 s2 = input_state[key_segment_index + 16];
        float4 s3 = input_state[key_segment_index + 24];

        for (int kept_step = 0; kept_step < pending_kept_count; ++kept_step) {
          const int prev_row = pending_kept_rows[kept_step];
          const device PrevInT* prev_key_row = prev_keys + ((size_t)prev_row * Hk + key_head_index) * 128ul;
          float4 pk0, pk1, pk2, pk3;
          load_four_key_segments<PrevInT>(prev_key_row, key_segment_index, pk0, pk1, pk2, pk3);
          const float prev_decay = float(prev_decays[(size_t)prev_row * Hv + value_head_index]);
          const float prev_delta = prev_deltas[((size_t)prev_row * Hv + value_head_index) * Dv + value_row];
          const float4 delta_vec = float4(prev_delta);
          s0 *= prev_decay;
          s1 *= prev_decay;
          s2 *= prev_decay;
          s3 *= prev_decay;
          s0 = metal::fma(pk0, delta_vec, s0);
          s1 = metal::fma(pk1, delta_vec, s1);
          s2 = metal::fma(pk2, delta_vec, s2);
          s3 = metal::fma(pk3, delta_vec, s3);
        }

        device float4* out_state = (device float4*)(committed_state + state_offset);
        out_state[key_segment_index + 0] = s0;
        out_state[key_segment_index + 8] = s1;
        out_state[key_segment_index + 16] = s2;
        out_state[key_segment_index + 24] = s3;
      )METAL",
      kTreeStepMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

mx::array repeat_key_heads_to_value_heads(const mx::array& key_head_tensor, int key_head_count, int value_head_count,
                                          mx::StreamOrDevice stream) {
  const int group_ratio = value_head_count / key_head_count;
  if (group_ratio == 1) {
    return mx::astype(key_head_tensor, mx::float32, stream);
  }
  const int key_width = key_head_tensor.shape(-1);
  const mx::array expanded = mx::expand_dims(mx::astype(key_head_tensor, mx::float32, stream), 1, stream);
  const mx::array tiled = mx::broadcast_to(expanded, {key_head_count, group_ratio, key_width}, stream);
  return mx::reshape(tiled, {value_head_count, key_width}, stream);
}

// Portable MLX array fallback for CPU and arbitrary non-128 widths.
std::pair<mx::array, mx::array> run_tree_walk_fallback(const DraftTreeRoundInputs& round_inputs,
                                                       const mx::array& base_state,
                                                       const DraftTreeDfsSchedule& schedule,
                                                       int key_head_count, int value_head_count,
                                                       mx::StreamOrDevice stream) {
  const int row_count = round_inputs.queries.shape(0);
  const int key_width = round_inputs.queries.shape(2);
  const int value_width = round_inputs.values.shape(2);
  std::vector<mx::array> saved_slots(static_cast<std::size_t>(std::max(1, schedule.saved_slot_capacity)), base_state);
  std::vector<mx::array> row_outputs(static_cast<std::size_t>(row_count),
                                     mx::zeros({value_head_count, value_width}, round_inputs.queries.dtype(), stream));
  std::vector<mx::array> row_deltas(static_cast<std::size_t>(row_count),
                                    mx::zeros({value_head_count, value_width}, mx::float32, stream));
  mx::array active_state = base_state;

  for (std::size_t step_pos = 0; step_pos < schedule.dfs_rows.size(); ++step_pos) {
    const int row_index = schedule.dfs_rows[step_pos];
    const int load_slot = schedule.load_slots[step_pos];
    if (load_slot == -2) {
      active_state = base_state;
    } else if (load_slot >= 0) {
      active_state = saved_slots[static_cast<std::size_t>(load_slot)];
    }
    const mx::Shape row_start{row_index, 0, 0};
    const mx::array key_row = repeat_key_heads_to_value_heads(
        mx::squeeze(mx::slice(round_inputs.keys, row_start, {row_index + 1, key_head_count, key_width}, stream), 0,
                    stream),
        key_head_count, value_head_count, stream);
    const mx::array query_row = repeat_key_heads_to_value_heads(
        mx::squeeze(mx::slice(round_inputs.queries, row_start, {row_index + 1, key_head_count, key_width}, stream), 0,
                    stream),
        key_head_count, value_head_count, stream);
    const mx::array value_row = mx::astype(
        mx::squeeze(mx::slice(round_inputs.values, row_start, {row_index + 1, value_head_count, value_width}, stream),
                    0, stream),
        mx::float32, stream);
    const mx::array decay_row =
        mx::reshape(mx::slice(round_inputs.decays, {row_index, 0}, {row_index + 1, value_head_count}, stream),
                    {value_head_count, 1, 1}, stream);
    const mx::array rate_row =
        mx::reshape(mx::slice(round_inputs.update_rates, {row_index, 0}, {row_index + 1, value_head_count}, stream),
                    {value_head_count, 1}, stream);

    const mx::array decayed_state = mx::multiply(active_state, decay_row, stream);
    const mx::array remembered =
        mx::squeeze(mx::matmul(decayed_state, mx::expand_dims(key_row, -1, stream), stream), -1, stream);
    const mx::array prediction_delta = mx::multiply(mx::subtract(value_row, remembered, stream), rate_row, stream);
    active_state = mx::add(decayed_state,
                           mx::matmul(mx::expand_dims(prediction_delta, -1, stream),
                                      mx::expand_dims(key_row, 1, stream), stream),
                           stream);
    const mx::array out_f32 =
        mx::squeeze(mx::matmul(active_state, mx::expand_dims(query_row, -1, stream), stream), -1, stream);
    row_outputs[static_cast<std::size_t>(row_index)] = mx::astype(out_f32, round_inputs.queries.dtype(), stream);
    row_deltas[static_cast<std::size_t>(row_index)] = prediction_delta;

    const int save_slot = schedule.save_slots[step_pos];
    if (save_slot >= 0) {
      saved_slots[static_cast<std::size_t>(save_slot)] = active_state;
    }
  }
  return {mx::stack(row_outputs, 0, stream), mx::stack(row_deltas, 0, stream)};
}

mx::array fold_pending_deltas_fallback(const mx::array& base_state, const mx::array& prev_keys,
                                       const mx::array& prev_decays, const mx::array& prev_deltas,
                                       const std::vector<std::int32_t>& kept_rows,
                                       int key_head_count, int value_head_count, mx::StreamOrDevice stream) {
  const int key_width = prev_keys.shape(2);
  const int value_width = prev_deltas.shape(2);
  mx::array state = base_state;
  for (std::int32_t row_index : kept_rows) {
    const mx::array key_row = repeat_key_heads_to_value_heads(
        mx::squeeze(mx::slice(prev_keys, {row_index, 0, 0}, {row_index + 1, key_head_count, key_width}, stream), 0,
                    stream),
        key_head_count, value_head_count, stream);
    const mx::array decay_row =
        mx::reshape(mx::slice(prev_decays, {row_index, 0}, {row_index + 1, value_head_count}, stream),
                    {value_head_count, 1, 1}, stream);
    const mx::array delta_row = mx::squeeze(
        mx::slice(prev_deltas, {row_index, 0, 0}, {row_index + 1, value_head_count, value_width}, stream), 0, stream);
    state = mx::add(mx::multiply(state, decay_row, stream),
                    mx::matmul(mx::expand_dims(delta_row, -1, stream), mx::expand_dims(key_row, 1, stream), stream),
                    stream);
  }
  return state;
}

}  // namespace

DraftTreeDfsSchedule build_draft_tree_dfs_schedule(const std::vector<int>& parent_rows) {
  if (parent_rows.empty()) {
    throw std::invalid_argument("draft tree parent_rows must not be empty");
  }
  const int node_count = static_cast<int>(parent_rows.size());
  std::vector<std::vector<int>> children_by_node(static_cast<std::size_t>(node_count));
  std::vector<int> roots;
  for (int node_index = 0; node_index < node_count; ++node_index) {
    const int parent_index = parent_rows[static_cast<std::size_t>(node_index)];
    if (parent_index == -1) {
      roots.push_back(node_index);
    } else if (parent_index >= 0 && parent_index < node_count && parent_index != node_index) {
      children_by_node[static_cast<std::size_t>(parent_index)].push_back(node_index);
    } else {
      throw std::invalid_argument("draft tree parent_rows contains an out-of-range or self-parented node");
    }
  }
  if (roots.empty()) {
    throw std::invalid_argument("draft tree parent_rows contains a cycle with no root");
  }
  std::vector<int> visit_state(static_cast<std::size_t>(node_count), 0);
  std::vector<int> subtree_sizes(static_cast<std::size_t>(node_count), 0);
  int reachable_count = 0;
  for (int root_node : roots) {
    reachable_count += compute_subtree_sizes(root_node, children_by_node, visit_state, subtree_sizes);
  }
  if (reachable_count != node_count) {
    throw std::invalid_argument("draft tree parent_rows contains a disconnected cycle");
  }
  for (std::vector<int>& children : children_by_node) {
    std::stable_sort(children.begin(), children.end(),
                     [&](int lhs, int rhs) { return subtree_sizes[lhs] < subtree_sizes[rhs]; });
  }
  DfsScheduleBuilder builder{children_by_node, {}, 0, 0, {}};
  for (std::size_t root_pos = 0; root_pos < roots.size(); ++root_pos) {
    builder.visit_node(roots[root_pos], root_pos == 0 ? -1 : -2);
  }
  builder.schedule.saved_slot_capacity = bucket_saved_slot_capacity(builder.peak_slot_count);
  return builder.schedule;
}

DraftTreeDfsSchedule materialize_schedule_on_device(DraftTreeDfsSchedule schedule, mx::StreamOrDevice stream) {
  const mx::Device device = mx::to_stream(stream).device;
  const int row_count = static_cast<int>(schedule.dfs_rows.size());
  schedule.device_dfs_rows = mx::copy(mx::array(schedule.dfs_rows.data(), {row_count}, mx::int32), device);
  schedule.device_load_slots = mx::copy(mx::array(schedule.load_slots.data(), {row_count}, mx::int32), device);
  schedule.device_save_slots = mx::copy(mx::array(schedule.save_slots.data(), {row_count}, mx::int32), device);
  mx::eval({*schedule.device_dfs_rows, *schedule.device_load_slots, *schedule.device_save_slots});
  return schedule;
}

TwoPassTreeVerifyResult verify_and_replay_draft_tree_two_pass(
    const DraftTreeRoundInputs& round_inputs,
    const mx::array& recurrent_state,
    const DraftTreeDfsSchedule& schedule,
    const std::vector<std::int32_t>& kept_rows,
    mx::StreamOrDevice stream) {
  if (recurrent_state.ndim() != 3 || recurrent_state.dtype() != mx::float32) {
    throw std::invalid_argument("recurrent_state must be rank-3 float32 [Hv, Dv, Dk]");
  }
  const int row_count = static_cast<int>(schedule.dfs_rows.size());
  const int key_head_count = round_inputs.queries.ndim() == 3 ? round_inputs.queries.shape(1) : 0;
  const int value_head_count = recurrent_state.shape(0);
  const int value_width = recurrent_state.shape(1);
  const int key_width = recurrent_state.shape(2);
  if (key_head_count < 1 || (value_head_count % key_head_count) != 0) {
    throw std::invalid_argument("value_head_count must be a positive multiple of key_head_count");
  }
  validate_round_inputs(round_inputs, key_head_count, value_head_count, key_width, value_width, row_count);
  validate_kept_rows(kept_rows, row_count);

  if (can_use_metal_tree_kernels(key_width, value_width, stream) && (value_width % 16 == 0)) {
    const mx::Device device = mx::to_stream(stream).device;
    const mx::array dfs_arr = schedule.device_dfs_rows.has_value()
                                  ? *schedule.device_dfs_rows
                                  : mx::copy(mx::array(schedule.dfs_rows.data(), {row_count}, mx::int32), device);
    const mx::array load_arr = schedule.device_load_slots.has_value()
                                   ? *schedule.device_load_slots
                                   : mx::copy(mx::array(schedule.load_slots.data(), {row_count}, mx::int32), device);
    const mx::array save_arr = schedule.device_save_slots.has_value()
                                   ? *schedule.device_save_slots
                                   : mx::copy(mx::array(schedule.save_slots.data(), {row_count}, mx::int32), device);
    const mx::array kept_arr = mx::array(kept_rows.data(), {static_cast<int>(kept_rows.size())}, mx::int32);

    const mx::array outputs = baseline_tree_only_metal_kernel()(
        {round_inputs.queries, round_inputs.keys, round_inputs.values, round_inputs.decays,
         round_inputs.update_rates, recurrent_state, dfs_arr, load_arr, save_arr},
        {{row_count, value_head_count, value_width}},
        {round_inputs.queries.dtype()},
        {(value_width / kMetalValueRowBlock) * kMetalSimdThreads, value_head_count, 1},
        {kMetalSimdThreads, 1, 1},
        {{"InT", round_inputs.queries.dtype()},
         {"Hk", key_head_count},
         {"Hv", value_head_count},
         {"Dv", value_width},
         {"SAVED_SLOTS", schedule.saved_slot_capacity}},
        std::nullopt, false, stream)[0];

    const mx::array next_state = baseline_replay_metal_kernel()(
        {round_inputs.keys, round_inputs.values, round_inputs.decays, round_inputs.update_rates,
         recurrent_state, kept_arr},
        {recurrent_state.shape()},
        {mx::float32},
        {(value_width / 16) * 128, value_head_count, 1},
        {128, 1, 1},
        {{"InT", round_inputs.keys.dtype()},
         {"Hk", key_head_count},
         {"Hv", value_head_count},
         {"Dv", value_width}},
        std::nullopt, false, stream)[0];
    return {outputs, next_state};
  }

  const auto [outputs, deltas] =
      run_tree_walk_fallback(round_inputs, recurrent_state, schedule, key_head_count, value_head_count, stream);
  const mx::array next_state = fold_pending_deltas_fallback(
      recurrent_state, round_inputs.keys, round_inputs.decays, deltas, kept_rows, key_head_count, value_head_count,
      stream);
  return {outputs, next_state};
}

LazyDraftTreeVerifier::LazyDraftTreeVerifier(int key_head_count, int value_head_count, int key_width, int value_width,
                                             mx::StreamOrDevice stream)
    : LazyDraftTreeVerifier(
          key_head_count, value_head_count, key_width, value_width,
          mx::zeros({require_positive_dim(value_head_count, "value_head_count"),
                     require_positive_dim(value_width, "value_width"),
                     require_positive_dim(key_width, "key_width")},
                    mx::float32, stream),
          stream) {}

LazyDraftTreeVerifier::LazyDraftTreeVerifier(int key_head_count, int value_head_count, int key_width, int value_width,
                                             mx::array initial_state, mx::StreamOrDevice stream)
    : key_head_count_(require_positive_dim(key_head_count, "key_head_count")),
      value_head_count_(require_positive_dim(value_head_count, "value_head_count")),
      key_width_(require_positive_dim(key_width, "key_width")),
      value_width_(require_positive_dim(value_width, "value_width")),
      stream_(stream),
      recurrent_state_(std::move(initial_state)) {
  if ((value_head_count_ % key_head_count_) != 0) {
    throw std::invalid_argument("value_head_count must be divisible by key_head_count");
  }
  if (recurrent_state_.dtype() != mx::float32 ||
      recurrent_state_.shape() != mx::Shape{value_head_count_, value_width_, key_width_}) {
    throw std::invalid_argument("initial_state must be float32 shaped [Hv, Dv, Dk]");
  }
  mx::eval(recurrent_state_);
}

mx::array LazyDraftTreeVerifier::verify_round(const DraftTreeRoundInputs& round_inputs,
                                              const DraftTreeDfsSchedule& schedule) {
  const int row_count = static_cast<int>(schedule.dfs_rows.size());
  if (row_count < 1) {
    throw std::invalid_argument("schedule must contain at least one tree row");
  }
  validate_round_inputs(round_inputs, key_head_count_, value_head_count_, key_width_, value_width_, row_count);

  if (can_use_metal_tree_kernels(key_width_, value_width_, stream_)) {
    const mx::Device device = mx::to_stream(stream_).device;
    const mx::array dfs_arr = schedule.device_dfs_rows.has_value()
                                  ? *schedule.device_dfs_rows
                                  : mx::copy(mx::array(schedule.dfs_rows.data(), {row_count}, mx::int32), device);
    const mx::array load_arr = schedule.device_load_slots.has_value()
                                   ? *schedule.device_load_slots
                                   : mx::copy(mx::array(schedule.load_slots.data(), {row_count}, mx::int32), device);
    const mx::array save_arr = schedule.device_save_slots.has_value()
                                   ? *schedule.device_save_slots
                                   : mx::copy(mx::array(schedule.save_slots.data(), {row_count}, mx::int32), device);
    const int grid_x = (value_width_ / kMetalValueRowBlock) * kMetalSimdThreads;
    const bool has_multi_root =
        std::find(schedule.load_slots.begin(), schedule.load_slots.end(), -2) != schedule.load_slots.end();
    const int multi_root_flag = has_multi_root ? 1 : 0;

    if (!pending_commit_.has_value()) {
      const std::vector<mx::array> kernel_outs = lazy_tree_no_pending_metal_kernel()(
          {round_inputs.queries, round_inputs.keys, round_inputs.values, round_inputs.decays,
           round_inputs.update_rates, recurrent_state_, dfs_arr, load_arr, save_arr},
          {{row_count, value_head_count_, value_width_}, {row_count, value_head_count_, value_width_}},
          {round_inputs.queries.dtype(), mx::float32},
          {grid_x, value_head_count_, 1},
          {kMetalSimdThreads, 1, 1},
          {{"InT", round_inputs.queries.dtype()},
           {"Hk", key_head_count_},
           {"Hv", value_head_count_},
           {"Dv", value_width_},
           {"MULTI_ROOT", multi_root_flag},
           {"SAVED_SLOTS", schedule.saved_slot_capacity}},
          std::nullopt, false, stream_);
      active_round_ = UncommittedRound{round_inputs.keys, round_inputs.decays, kernel_outs[1], row_count};
      return kernel_outs[0];
    }

    const mx::array kept_arr =
        mx::array(pending_commit_->kept_rows.data(), {static_cast<int>(pending_commit_->kept_rows.size())}, mx::int32);
    const std::vector<mx::array> kernel_outs = lazy_tree_fused_prologue_metal_kernel()(
        {round_inputs.queries, round_inputs.keys, round_inputs.values, round_inputs.decays,
         round_inputs.update_rates, recurrent_state_, dfs_arr, load_arr, save_arr,
         pending_commit_->keys, pending_commit_->decays, pending_commit_->deltas, kept_arr},
        {{row_count, value_head_count_, value_width_},
         {row_count, value_head_count_, value_width_},
         recurrent_state_.shape()},
        {round_inputs.queries.dtype(), mx::float32, mx::float32},
        {grid_x, value_head_count_, 1},
        {kMetalSimdThreads, 1, 1},
        {{"InT", round_inputs.queries.dtype()},
         {"PrevInT", pending_commit_->keys.dtype()},
         {"Hk", key_head_count_},
         {"Hv", value_head_count_},
         {"Dv", value_width_},
         {"MULTI_ROOT", multi_root_flag},
         {"SAVED_SLOTS", schedule.saved_slot_capacity}},
        std::nullopt, false, stream_);
    recurrent_state_ = kernel_outs[2];
    pending_commit_.reset();
    active_round_ = UncommittedRound{round_inputs.keys, round_inputs.decays, kernel_outs[1], row_count};
    return kernel_outs[0];
  }

  if (pending_commit_.has_value()) {
    recurrent_state_ = fold_pending_deltas_fallback(
        recurrent_state_, pending_commit_->keys, pending_commit_->decays, pending_commit_->deltas,
        pending_commit_->kept_rows, key_head_count_, value_head_count_, stream_);
    pending_commit_.reset();
  }
  const auto [outputs, deltas] =
      run_tree_walk_fallback(round_inputs, recurrent_state_, schedule, key_head_count_, value_head_count_, stream_);
  active_round_ = UncommittedRound{round_inputs.keys, round_inputs.decays, deltas, row_count};
  return outputs;
}

void LazyDraftTreeVerifier::commit_kept_rows(const std::vector<std::int32_t>& kept_rows) {
  if (!active_round_.has_value()) {
    throw std::invalid_argument("commit_kept_rows requires a preceding verify_round call");
  }
  validate_kept_rows(kept_rows, active_round_->row_count);
  // If an earlier round was committed without an intervening verify_round, fold it before staging the new one.
  if (pending_commit_.has_value()) {
    flush();
  }
  committed_tokens_ += static_cast<int>(kept_rows.size());
  pending_commit_ = PendingCommit{
      std::move(active_round_->keys), std::move(active_round_->decays), std::move(active_round_->deltas), kept_rows};
  active_round_.reset();
}

const mx::array& LazyDraftTreeVerifier::flush() {
  if (!pending_commit_.has_value()) {
    return recurrent_state_;
  }
  if (can_use_metal_tree_kernels(key_width_, value_width_, stream_) && (value_width_ % 16 == 0)) {
    const mx::Device device = mx::to_stream(stream_).device;
    const mx::array kept_arr = mx::copy(
        mx::array(pending_commit_->kept_rows.data(), {static_cast<int>(pending_commit_->kept_rows.size())}, mx::int32),
        device);
    recurrent_state_ = lazy_flush_metal_kernel()(
        {pending_commit_->keys, pending_commit_->decays, pending_commit_->deltas, recurrent_state_, kept_arr},
        {recurrent_state_.shape()},
        {mx::float32},
        {(value_width_ / 16) * 128, value_head_count_, 1},
        {128, 1, 1},
        {{"PrevInT", pending_commit_->keys.dtype()},
         {"Hk", key_head_count_},
         {"Hv", value_head_count_},
         {"Dv", value_width_}},
        std::nullopt, false, stream_)[0];
  } else {
    recurrent_state_ = fold_pending_deltas_fallback(
        recurrent_state_, pending_commit_->keys, pending_commit_->decays, pending_commit_->deltas,
        pending_commit_->kept_rows, key_head_count_, value_head_count_, stream_);
  }
  mx::eval(recurrent_state_);
  pending_commit_.reset();
  return recurrent_state_;
}

}  // namespace mixbench::gated_deltanet
