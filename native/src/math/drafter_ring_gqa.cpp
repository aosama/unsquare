#include "mixbench/drafter_ring_gqa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr int kMetalDrafterGqaRatio = 8;
constexpr int kMetalDrafterHeadDim = 256;
constexpr int kMetalKvSplits = 8;

int require_positive_drafter_arg(int val, const char* name) {
  if (val < 1) {
    throw std::invalid_argument(std::string("DrafterRingGqaCache requires positive ") + name);
  }
  return val;
}

void validate_drafter_dtype(mx::Dtype dtype) {
  if (dtype != mx::float32 && dtype != mx::bfloat16) {
    throw std::invalid_argument("DrafterRingGqaCache supports float32 and bfloat16");
  }
}

void validate_context_kv(const mx::array& keys, const mx::array& values, int kv_heads, int head_width,
                         mx::Dtype expected_dtype) {
  if (keys.ndim() != 3 || values.ndim() != 3 || keys.shape() != values.shape()) {
    throw std::invalid_argument("context keys and values must share rank-3 shape [S, H_kv, D]");
  }
  if (keys.dtype() != expected_dtype || values.dtype() != expected_dtype) {
    throw std::invalid_argument("context keys/values dtype mismatch");
  }
  if (keys.shape(0) < 1 || keys.shape(1) != kv_heads || keys.shape(2) != head_width) {
    throw std::invalid_argument("context keys/values head geometry mismatch");
  }
}

void validate_block_qkv(const mx::array& block_q, const mx::array& block_k, const mx::array& block_v,
                        int q_heads, int kv_heads, int head_width, mx::Dtype expected_dtype) {
  if (block_q.ndim() != 3 || block_k.ndim() != 3 || block_v.ndim() != 3) {
    throw std::invalid_argument("draft block Q/K/V must be rank-3 [Q, H, D]");
  }
  if (block_q.dtype() != expected_dtype || block_k.dtype() != expected_dtype || block_v.dtype() != expected_dtype) {
    throw std::invalid_argument("draft block Q/K/V dtype mismatch");
  }
  const int q_rows = block_q.shape(0);
  if (q_rows < 1 || block_q.shape(1) != q_heads || block_q.shape(2) != head_width ||
      block_k.shape() != mx::Shape{q_rows, kv_heads, head_width} ||
      block_v.shape() != mx::Shape{q_rows, kv_heads, head_width}) {
    throw std::invalid_argument("draft block Q/K/V shape mismatch");
  }
}

bool can_use_drafter_ring_metal(int q_heads, int kv_heads, int head_width, mx::StreamOrDevice stream) {
  return mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
         (q_heads / kv_heads) == kMetalDrafterGqaRatio && head_width == kMetalDrafterHeadDim;
}

// Pass 1: Zero-SRAM, zero-barrier, zero-alloca split-KV 8:1 GQA head_dim=256 online-softmax kernel.
// Each 32-lane simdgroup owns 4 of the 8 GQA query heads for one block query row (half_gqa in {0, 1}),
// sharing every ring/block K and V load across all 4 heads in registers with 10-shuffle butterfly dots.
const mx::fast::CustomKernelFunction& drafter_ring_gqa_partials_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_drafter_ring_gqa_partials",
      {"block_queries", "ring_keys", "ring_values", "block_keys", "block_values", "meta_ints", "scale_arr"},
      {"out_partials", "max_partials", "sum_partials"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint split_idx = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y;
        const uint q_and_half = threadgroup_position_in_grid.z;
        const uint q_row = q_and_half >> 1u;
        const uint half_gqa = q_and_half & 1u;

        const uint q_rows = uint(block_queries_shape[0]);
        const uint q_heads = uint(block_queries_shape[1]);
        const uint kv_heads = uint(ring_keys_shape[1]);
        const uint cap = uint(ring_keys_shape[0]);
        const uint filled = uint(meta_ints[0]);
        const uint write_cursor = uint(meta_ints[1]);
        const bool block_is_causal = (meta_ints[2] != 0);
        const float scale = scale_arr[0];

        const uint q_head_base = kv_head * 8u + half_gqa * 4u;
        const ulong q_row_base = (ulong(q_row) * ulong(q_heads) + ulong(q_head_base)) * 256ul;
        const uint col_lo = lane * 4u;
        const uint col_hi = 128u + lane * 4u;

        const float4 q0_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 0ul * 256ul + col_lo));
        const float4 q0_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 0ul * 256ul + col_hi));
        const float4 q1_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 1ul * 256ul + col_lo));
        const float4 q1_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 1ul * 256ul + col_hi));
        const float4 q2_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 2ul * 256ul + col_lo));
        const float4 q2_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 2ul * 256ul + col_hi));
        const float4 q3_lo = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 3ul * 256ul + col_lo));
        const float4 q3_hi = float4(*(const device vec<InT, 4>*)(block_queries + q_row_base + 3ul * 256ul + col_hi));

        float4 o0_lo = 0.0f, o0_hi = 0.0f;
        float4 o1_lo = 0.0f, o1_hi = 0.0f;
        float4 o2_lo = 0.0f, o2_hi = 0.0f;
        float4 o3_lo = 0.0f, o3_hi = 0.0f;
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;

        const uint visible_block_cols = block_is_causal ? (q_row + 1u) : q_rows;
        const uint total_kv = filled + visible_block_cols;
        const uint per_split = (total_kv + uint(SPLITS) - 1u) / uint(SPLITS);
        const uint kv_start = split_idx * per_split;
        const uint kv_end = metal::min(kv_start + per_split, total_kv);

        for (uint kv_pos = kv_start; kv_pos < kv_end; ++kv_pos) {
          const device InT* k_ptr = nullptr;
          const device InT* v_ptr = nullptr;
          if (kv_pos < filled) {
            uint slot = (filled < cap) ? kv_pos : (write_cursor + kv_pos);
            if (slot >= cap) slot -= cap;
            const ulong ring_off = (ulong(slot) * ulong(kv_heads) + ulong(kv_head)) * 256ul;
            k_ptr = ring_keys + ring_off;
            v_ptr = ring_values + ring_off;
          } else {
            const uint blk_col = kv_pos - filled;
            const ulong blk_off = (ulong(blk_col) * ulong(kv_heads) + ulong(kv_head)) * 256ul;
            k_ptr = block_keys + blk_off;
            v_ptr = block_values + blk_off;
          }

          const float4 k_lo = float4(*(const device vec<InT, 4>*)(k_ptr + col_lo));
          const float4 k_hi = float4(*(const device vec<InT, 4>*)(k_ptr + col_hi));

          const float d0 = metal::dot(q0_lo, k_lo) + metal::dot(q0_hi, k_hi);
          const float d1 = metal::dot(q1_lo, k_lo) + metal::dot(q1_hi, k_hi);
          const float d2 = metal::dot(q2_lo, k_lo) + metal::dot(q2_hi, k_hi);
          const float d3 = metal::dot(q3_lo, k_lo) + metal::dot(q3_hi, k_hi);

          const bool hi16 = (lane & 16u) != 0u;
          const bool hi8 = (lane & 8u) != 0u;
          float p0 = hi16 ? d2 : d0;
          float p1 = hi16 ? d3 : d1;
          p0 += metal::simd_shuffle_xor(hi16 ? d0 : d2, 16u);
          p1 += metal::simd_shuffle_xor(hi16 ? d1 : d3, 16u);
          float ph = hi8 ? p1 : p0;
          ph += metal::simd_shuffle_xor(hi8 ? p0 : p1, 8u);
          ph += metal::simd_shuffle_xor(ph, 4u);
          ph += metal::simd_shuffle_xor(ph, 2u);
          ph += metal::simd_shuffle_xor(ph, 1u);
          const float scaled_ph = ph * scale;

          const float sc0 = metal::simd_shuffle(scaled_ph, 0u);
          const float sc1 = metal::simd_shuffle(scaled_ph, 8u);
          const float sc2 = metal::simd_shuffle(scaled_ph, 16u);
          const float sc3 = metal::simd_shuffle(scaled_ph, 24u);

          const float4 v_lo = float4(*(const device vec<InT, 4>*)(v_ptr + col_lo));
          const float4 v_hi = float4(*(const device vec<InT, 4>*)(v_ptr + col_hi));

          const float nm0 = metal::max(m0, sc0);
          const float a0 = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - nm0);
          const float w0 = metal::exp(sc0 - nm0);
          z0 = metal::fma(z0, a0, w0); m0 = nm0;
          o0_lo = metal::fma(v_lo, float4(w0), o0_lo * a0);
          o0_hi = metal::fma(v_hi, float4(w0), o0_hi * a0);

          const float nm1 = metal::max(m1, sc1);
          const float a1 = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - nm1);
          const float w1 = metal::exp(sc1 - nm1);
          z1 = metal::fma(z1, a1, w1); m1 = nm1;
          o1_lo = metal::fma(v_lo, float4(w1), o1_lo * a1);
          o1_hi = metal::fma(v_hi, float4(w1), o1_hi * a1);

          const float nm2 = metal::max(m2, sc2);
          const float a2 = (m2 == -INFINITY) ? 0.0f : metal::exp(m2 - nm2);
          const float w2 = metal::exp(sc2 - nm2);
          z2 = metal::fma(z2, a2, w2); m2 = nm2;
          o2_lo = metal::fma(v_lo, float4(w2), o2_lo * a2);
          o2_hi = metal::fma(v_hi, float4(w2), o2_hi * a2);

          const float nm3 = metal::max(m3, sc3);
          const float a3 = (m3 == -INFINITY) ? 0.0f : metal::exp(m3 - nm3);
          const float w3 = metal::exp(sc3 - nm3);
          z3 = metal::fma(z3, a3, w3); m3 = nm3;
          o3_lo = metal::fma(v_lo, float4(w3), o3_lo * a3);
          o3_hi = metal::fma(v_hi, float4(w3), o3_hi * a3);
        }

        const ulong split_head_base =
            (ulong(split_idx) * ulong(q_rows) + ulong(q_row)) * ulong(q_heads) + ulong(q_head_base);
        const ulong out_base = split_head_base * 256ul;
        *(device float4*)(out_partials + out_base + 0ul * 256ul + col_lo) = o0_lo;
        *(device float4*)(out_partials + out_base + 0ul * 256ul + col_hi) = o0_hi;
        *(device float4*)(out_partials + out_base + 1ul * 256ul + col_lo) = o1_lo;
        *(device float4*)(out_partials + out_base + 1ul * 256ul + col_hi) = o1_hi;
        *(device float4*)(out_partials + out_base + 2ul * 256ul + col_lo) = o2_lo;
        *(device float4*)(out_partials + out_base + 2ul * 256ul + col_hi) = o2_hi;
        *(device float4*)(out_partials + out_base + 3ul * 256ul + col_lo) = o3_lo;
        *(device float4*)(out_partials + out_base + 3ul * 256ul + col_hi) = o3_hi;

        if (lane == 0u) {
          max_partials[split_head_base + 0ul] = m0;
          max_partials[split_head_base + 1ul] = m1;
          max_partials[split_head_base + 2ul] = m2;
          max_partials[split_head_base + 3ul] = m3;
          sum_partials[split_head_base + 0ul] = z0;
          sum_partials[split_head_base + 1ul] = z1;
          sum_partials[split_head_base + 2ul] = z2;
          sum_partials[split_head_base + 3ul] = z3;
        }
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Pass 2: Merges the 8 KV splits in registers (1 simdgroup per (q_row, q_head), 2 float4s per lane).
const mx::fast::CustomKernelFunction& drafter_ring_gqa_merge_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_drafter_ring_gqa_merge",
      {"out_partials", "max_partials", "sum_partials"},
      {"outputs"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint q_head = threadgroup_position_in_grid.x;
        const uint q_row = threadgroup_position_in_grid.y;
        const uint q_rows = uint(out_partials_shape[1]);
        const uint q_heads = uint(out_partials_shape[2]);
        const ulong stride_qh = ulong(q_rows) * ulong(q_heads);
        const ulong qh_idx = ulong(q_row) * ulong(q_heads) + ulong(q_head);

        const uint col_lo = lane * 4u;
        const uint col_hi = 128u + lane * 4u;

        float global_max = -INFINITY;
        for (uint s = 0u; s < uint(SPLITS); ++s) {
          global_max = metal::max(global_max, max_partials[ulong(s) * stride_qh + qh_idx]);
        }

        float total_sum = 0.0f;
        float4 acc_lo = 0.0f;
        float4 acc_hi = 0.0f;
        for (uint s = 0u; s < uint(SPLITS); ++s) {
          const ulong s_qh = ulong(s) * stride_qh + qh_idx;
          const float ms = max_partials[s_qh];
          const float zs = sum_partials[s_qh];
          if (zs > 0.0f && ms > -INFINITY && global_max > -INFINITY) {
            const float rescale = metal::exp(ms - global_max);
            total_sum = metal::fma(zs, rescale, total_sum);
            const device float* p_ptr = out_partials + s_qh * 256ul;
            acc_lo = metal::fma(*(const device float4*)(p_ptr + col_lo), float4(rescale), acc_lo);
            acc_hi = metal::fma(*(const device float4*)(p_ptr + col_hi), float4(rescale), acc_hi);
          }
        }

        const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        const float4 norm_lo = acc_lo * inv_sum;
        const float4 norm_hi = acc_hi * inv_sum;
        device InT* dst = outputs + qh_idx * 256ul;
        *(device vec<InT, 4>*)(dst + col_lo) = vec<InT, 4>(InT(norm_lo.x), InT(norm_lo.y), InT(norm_lo.z), InT(norm_lo.w));
        *(device vec<InT, 4>*)(dst + col_hi) = vec<InT, 4>(InT(norm_hi.x), InT(norm_hi.y), InT(norm_hi.z), InT(norm_hi.w));
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

mx::array build_additive_drafter_mask(int filled_context, int block_rows, bool block_is_causal,
                                      mx::Dtype dtype, mx::StreamOrDevice stream) {
  const int total_kv = filled_context + block_rows;
  std::vector<float> mask_host(static_cast<std::size_t>(block_rows * total_kv), 0.0f);
  if (block_is_causal) {
    for (int qr = 0; qr < block_rows; ++qr) {
      for (int kc = filled_context + qr + 1; kc < total_kv; ++kc) {
        mask_host[static_cast<std::size_t>(qr * total_kv + kc)] = -INFINITY;
      }
    }
  }
  const mx::Device device = mx::to_stream(stream).device;
  return mx::astype(mx::copy(mx::array(mask_host.data(), {1, 1, block_rows, total_kv}, mx::float32), device),
                    dtype, stream);
}

}  // namespace

DrafterRingGqaCache::DrafterRingGqaCache(int window_capacity, int query_head_count, int kv_head_count, int head_width,
                                         mx::Dtype dtype, mx::StreamOrDevice stream)
    : window_capacity_(require_positive_drafter_arg(window_capacity, "window_capacity")),
      query_head_count_(require_positive_drafter_arg(query_head_count, "query_head_count")),
      kv_head_count_(require_positive_drafter_arg(kv_head_count, "kv_head_count")),
      head_width_(require_positive_drafter_arg(head_width, "head_width")),
      dtype_(dtype),
      stream_(stream),
      key_ring_(mx::zeros({window_capacity_, kv_head_count_, head_width_}, dtype, stream)),
      value_ring_(mx::zeros({window_capacity_, kv_head_count_, head_width_}, dtype, stream)) {
  validate_drafter_dtype(dtype_);
  if ((query_head_count_ % kv_head_count_) != 0) {
    throw std::invalid_argument("query_head_count must be a multiple of kv_head_count");
  }
  mx::eval({key_ring_, value_ring_});
}

void DrafterRingGqaCache::append_committed_context(const mx::array& context_keys, const mx::array& context_values) {
  validate_context_kv(context_keys, context_values, kv_head_count_, head_width_, dtype_);
  int incoming_rows = context_keys.shape(0);
  mx::array keys_to_write = context_keys;
  mx::array vals_to_write = context_values;

  if (incoming_rows >= window_capacity_) {
    const int start_row = incoming_rows - window_capacity_;
    keys_to_write = mx::slice(context_keys, {start_row, 0, 0}, {incoming_rows, kv_head_count_, head_width_}, stream_);
    vals_to_write = mx::slice(context_values, {start_row, 0, 0}, {incoming_rows, kv_head_count_, head_width_}, stream_);
    key_ring_ = mx::contiguous(keys_to_write, false, stream_);
    value_ring_ = mx::contiguous(vals_to_write, false, stream_);
    filled_count_ = window_capacity_;
    write_cursor_ = 0;
    total_committed_ += incoming_rows;
    mx::eval({key_ring_, value_ring_});
    return;
  }

  const int first_span = std::min(incoming_rows, window_capacity_ - write_cursor_);
  const int second_span = incoming_rows - first_span;
  if (second_span == 0) {
    key_ring_ = mx::slice_update(key_ring_, keys_to_write, {write_cursor_, 0, 0},
                                 {write_cursor_ + first_span, kv_head_count_, head_width_}, stream_);
    value_ring_ = mx::slice_update(value_ring_, vals_to_write, {write_cursor_, 0, 0},
                                   {write_cursor_ + first_span, kv_head_count_, head_width_}, stream_);
  } else {
    const mx::array k_part1 = mx::slice(keys_to_write, {0, 0, 0}, {first_span, kv_head_count_, head_width_}, stream_);
    const mx::array v_part1 = mx::slice(vals_to_write, {0, 0, 0}, {first_span, kv_head_count_, head_width_}, stream_);
    const mx::array k_part2 =
        mx::slice(keys_to_write, {first_span, 0, 0}, {incoming_rows, kv_head_count_, head_width_}, stream_);
    const mx::array v_part2 =
        mx::slice(vals_to_write, {first_span, 0, 0}, {incoming_rows, kv_head_count_, head_width_}, stream_);
    key_ring_ = mx::slice_update(key_ring_, k_part1, {write_cursor_, 0, 0},
                                 {window_capacity_, kv_head_count_, head_width_}, stream_);
    key_ring_ = mx::slice_update(key_ring_, k_part2, {0, 0, 0}, {second_span, kv_head_count_, head_width_}, stream_);
    value_ring_ = mx::slice_update(value_ring_, v_part1, {write_cursor_, 0, 0},
                                   {window_capacity_, kv_head_count_, head_width_}, stream_);
    value_ring_ = mx::slice_update(value_ring_, v_part2, {0, 0, 0}, {second_span, kv_head_count_, head_width_},
                                   stream_);
  }
  write_cursor_ = (write_cursor_ + incoming_rows) % window_capacity_;
  filled_count_ = std::min(window_capacity_, filled_count_ + incoming_rows);
  total_committed_ += incoming_rows;
  mx::eval({key_ring_, value_ring_});
}

mx::array DrafterRingGqaCache::attend_draft_block(const mx::array& block_queries, const mx::array& block_keys,
                                                  const mx::array& block_values, bool block_is_causal,
                                                  float logit_scale) const {
  validate_block_qkv(block_queries, block_keys, block_values, query_head_count_, kv_head_count_, head_width_, dtype_);
  const int q_rows = block_queries.shape(0);

  if (can_use_drafter_ring_metal(query_head_count_, kv_head_count_, head_width_, stream_)) {
    const mx::Device device = mx::to_stream(stream_).device;
    const std::vector<std::int32_t> meta_host = {filled_count_, write_cursor_, block_is_causal ? 1 : 0};
    const mx::array meta_arr = mx::copy(mx::array(meta_host.data(), {3}, mx::int32), device);
    const mx::array scale_arr = mx::copy(mx::array({logit_scale}, {1}, mx::float32), device);

    const std::vector<mx::array> partials = drafter_ring_gqa_partials_metal_kernel()(
        {block_queries, key_ring_, value_ring_, block_keys, block_values, meta_arr, scale_arr},
        {{kMetalKvSplits, q_rows, query_head_count_, head_width_},
         {kMetalKvSplits, q_rows, query_head_count_},
         {kMetalKvSplits, q_rows, query_head_count_}},
        {mx::float32, mx::float32, mx::float32},
        {kMetalKvSplits * 32, kv_head_count_, q_rows * 2},
        {32, 1, 1},
        {{"InT", dtype_}, {"SPLITS", kMetalKvSplits}},
        std::nullopt, false, stream_);

    return drafter_ring_gqa_merge_metal_kernel()(
        {partials[0], partials[1], partials[2]},
        {{q_rows, query_head_count_, head_width_}},
        {dtype_},
        {query_head_count_ * 32, q_rows, 1},
        {32, 1, 1},
        {{"InT", dtype_}, {"SPLITS", kMetalKvSplits}},
        std::nullopt, false, stream_)[0];
  }

  // Portable MLX array fallback for CPU and arbitrary head widths / GQA ratios:
  // reconstructs chronological ring order and evaluates exact float32 softmax GQA.
  mx::array active_k = block_keys;
  mx::array active_v = block_values;
  if (filled_count_ > 0) {
    mx::array ordered_ring_k =
        (filled_count_ < window_capacity_)
            ? mx::slice(key_ring_, {0, 0, 0}, {filled_count_, kv_head_count_, head_width_}, stream_)
            : (write_cursor_ == 0
                   ? key_ring_
                   : mx::concatenate({mx::slice(key_ring_, {write_cursor_, 0, 0},
                                                {window_capacity_, kv_head_count_, head_width_}, stream_),
                                      mx::slice(key_ring_, {0, 0, 0}, {write_cursor_, kv_head_count_, head_width_},
                                                stream_)},
                                     0, stream_));
    mx::array ordered_ring_v =
        (filled_count_ < window_capacity_)
            ? mx::slice(value_ring_, {0, 0, 0}, {filled_count_, kv_head_count_, head_width_}, stream_)
            : (write_cursor_ == 0
                   ? value_ring_
                   : mx::concatenate({mx::slice(value_ring_, {write_cursor_, 0, 0},
                                                {window_capacity_, kv_head_count_, head_width_}, stream_),
                                      mx::slice(value_ring_, {0, 0, 0}, {write_cursor_, kv_head_count_, head_width_},
                                                stream_)},
                                     0, stream_));
    active_k = mx::concatenate({ordered_ring_k, block_keys}, 0, stream_);
    active_v = mx::concatenate({ordered_ring_v, block_values}, 0, stream_);
  }

  // Transpose [T, H, D] -> [1, H, T, D] and run float32 SDPA for numerical fidelity.
  const mx::array q_4d = mx::expand_dims(mx::astype(mx::swapaxes(block_queries, 0, 1, stream_), mx::float32, stream_),
                                         0, stream_);
  const mx::array k_4d = mx::expand_dims(mx::astype(mx::swapaxes(active_k, 0, 1, stream_), mx::float32, stream_), 0,
                                         stream_);
  const mx::array v_4d = mx::expand_dims(mx::astype(mx::swapaxes(active_v, 0, 1, stream_), mx::float32, stream_), 0,
                                         stream_);
  const mx::array mask = build_additive_drafter_mask(filled_count_, q_rows, block_is_causal, mx::float32, stream_);
  const mx::array attended = mx::fast::scaled_dot_product_attention(q_4d, k_4d, v_4d, logit_scale, -1, "", mask,
                                                                    std::nullopt, false, stream_);
  return mx::astype(mx::swapaxes(mx::squeeze(attended, 0, stream_), 0, 1, stream_), dtype_, stream_);
}

DrafterConcatMaskedBaseline::DrafterConcatMaskedBaseline(int window_capacity, int query_head_count, int kv_head_count,
                                                         int head_width, mx::Dtype dtype, mx::StreamOrDevice stream)
    : window_capacity_(require_positive_drafter_arg(window_capacity, "window_capacity")),
      query_head_count_(require_positive_drafter_arg(query_head_count, "query_head_count")),
      kv_head_count_(require_positive_drafter_arg(kv_head_count, "kv_head_count")),
      head_width_(require_positive_drafter_arg(head_width, "head_width")),
      dtype_(dtype),
      stream_(stream),
      retained_keys_(mx::zeros({1, kv_head_count_, 0, head_width_}, dtype, stream)),
      retained_values_(mx::zeros({1, kv_head_count_, 0, head_width_}, dtype, stream)) {
  validate_drafter_dtype(dtype_);
}

void DrafterConcatMaskedBaseline::append_committed_context(const mx::array& context_keys,
                                                           const mx::array& context_values) {
  validate_context_kv(context_keys, context_values, kv_head_count_, head_width_, dtype_);
  const mx::array k_4d = mx::expand_dims(mx::swapaxes(context_keys, 0, 1, stream_), 0, stream_);
  const mx::array v_4d = mx::expand_dims(mx::swapaxes(context_values, 0, 1, stream_), 0, stream_);
  mx::array combined_k = (filled_count_ == 0) ? k_4d : mx::concatenate({retained_keys_, k_4d}, 2, stream_);
  mx::array combined_v = (filled_count_ == 0) ? v_4d : mx::concatenate({retained_values_, v_4d}, 2, stream_);
  const int total_rows = combined_k.shape(2);
  if (total_rows > window_capacity_) {
    const int drop = total_rows - window_capacity_;
    combined_k = mx::slice(combined_k, {0, 0, drop, 0}, {1, kv_head_count_, total_rows, head_width_}, stream_);
    combined_v = mx::slice(combined_v, {0, 0, drop, 0}, {1, kv_head_count_, total_rows, head_width_}, stream_);
  }
  retained_keys_ = mx::contiguous(combined_k, false, stream_);
  retained_values_ = mx::contiguous(combined_v, false, stream_);
  filled_count_ = retained_keys_.shape(2);
  mx::eval({retained_keys_, retained_values_});
}

mx::array DrafterConcatMaskedBaseline::attend_draft_block(const mx::array& block_queries, const mx::array& block_keys,
                                                          const mx::array& block_values, bool block_is_causal,
                                                          float logit_scale) const {
  validate_block_qkv(block_queries, block_keys, block_values, query_head_count_, kv_head_count_, head_width_, dtype_);
  const int q_rows = block_queries.shape(0);
  const mx::array q_4d = mx::expand_dims(mx::swapaxes(block_queries, 0, 1, stream_), 0, stream_);
  const mx::array bk_4d = mx::expand_dims(mx::swapaxes(block_keys, 0, 1, stream_), 0, stream_);
  const mx::array bv_4d = mx::expand_dims(mx::swapaxes(block_values, 0, 1, stream_), 0, stream_);
  const mx::array full_k = (filled_count_ == 0) ? bk_4d : mx::concatenate({retained_keys_, bk_4d}, 2, stream_);
  const mx::array full_v = (filled_count_ == 0) ? bv_4d : mx::concatenate({retained_values_, bv_4d}, 2, stream_);
  const mx::array mask = build_additive_drafter_mask(filled_count_, q_rows, block_is_causal, dtype_, stream_);
  const mx::array attended = mx::fast::scaled_dot_product_attention(q_4d, full_k, full_v, logit_scale, -1, "", mask,
                                                                    std::nullopt, false, stream_);
  return mx::swapaxes(mx::squeeze(attended, 0, stream_), 0, 1, stream_);
}

}  // namespace mixbench
