#include "flash_window_sinks_metal.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr int kSimdWidth = 32;
constexpr int kFlashSimdHeadDim = 64;
constexpr int kFlashSimdBlock = 32;        // 4 SIMD groups x 8 rows per threadgroup.
constexpr int kThreadsPerGroup = 128;      // 4 SIMD groups x 32 lanes.
constexpr int kSinkBackwardBlock = 256;

// Tiled simdgroup_float8x8 Flash sliding-window + sinks forward kernel for float32, head_dim == 64,
// token_count % 32 == 0, sink_count <= 32. Each of the 4 SIMD groups independently owns 8 queries
// (zero threadgroup_barrier, 12 KiB shared memory total) and runs both Q@K^T and P@V on hardware
// 8x8 matrix units directly from L1 cache, avoiding O(N * (2w + s)) score-tile materialization.
// Records row_argmax (int32) so NORM==0 backward routes the max gradient by exact integer index
// rather than fragile float score == row_max comparisons across kernels.
const mx::fast::CustomKernelFunction& flash_window_forward_simd_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_flash_window_sinks_fwd_simd",
      {"queries", "keys", "values", "meta", "scale_arr"},
      {"output", "row_max", "row_denom", "row_argmax"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint q_sg = threadgroup_position_in_grid.x * 32u + sg * 8u;
        uint token_count = uint(queries_shape[1]);
        uint window_size = uint(meta[0]);
        uint sink_count = uint(meta[1]);
        float scale = scale_arr[0];

        ulong bh_base = bh * ulong(token_count) * 64ul;
        device const float* q_ptr = queries + bh_base + ulong(q_sg) * 64ul;
        device const float* k_base_all = keys + bh_base;
        device const float* v_base_all = values + bh_base;

        simdgroup_float8x8 q_mat[8];
        for (uint d8 = 0u; d8 < 8u; ++d8) {
          simdgroup_load(q_mat[d8], q_ptr + d8 * 8u, 64u);
        }

        threadgroup float s_tile[4][8 * 32];
        threadgroup float o_tile[4][8 * 64];
        for (uint idx = lane; idx < 8u * 64u; idx += 32u) {
          o_tile[sg][idx] = 0.0f;
        }
        float m_row[8];
        float z_row[8];
        int argmax_row[8];
        for (uint rr = 0u; rr < 8u; ++rr) {
          m_row[rr] = -INFINITY;
          z_row[rr] = 0.0f;
          argmax_row[rr] = -1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool need_sinks = (sink_count > 0u) && ((q_sg + 7u) >= window_size);
        uint first_k = (q_sg + 1u > window_size) ? (q_sg + 1u - window_size) : 0u;
        uint first_block = first_k & ~31u;
        uint last_block = (q_sg + 7u) & ~31u;
        uint total_steps = ((last_block - first_block) >> 5u) + 1u + (need_sinks ? 1u : 0u);

        for (uint step = 0u; step < total_steps; ++step) {
          bool is_sink_step = need_sinks && (step == 0u);
          uint k_base = is_sink_step ? 0u : (first_block + (step - (need_sinks ? 1u : 0u)) * 32u);
          device const float* k_blk = k_base_all + k_base * 64u;
          device const float* v_blk = v_base_all + k_base * 64u;

          simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 k0, k1, k2, k3;
            simdgroup_load(k0, k_blk + 0u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k1, k_blk + 8u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k2, k_blk + 16u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k3, k_blk + 24u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, q_mat[d8], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[d8], k1, s1);
            simdgroup_multiply_accumulate(s2, q_mat[d8], k2, s2);
            simdgroup_multiply_accumulate(s3, q_mat[d8], k3, s3);
          }
          simdgroup_store(s0, &s_tile[sg][0], 32u);
          simdgroup_store(s1, &s_tile[sg][8], 32u);
          simdgroup_store(s2, &s_tile[sg][16], 32u);
          simdgroup_store(s3, &s_tile[sg][24], 32u);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          uint k_pos = k_base + lane;
          for (uint rr = 0u; rr < 8u; ++rr) {
            uint q_pos = q_sg + rr;
            bool valid = is_sink_step ? (k_pos < sink_count && q_pos >= k_pos + window_size)
                                      : (k_pos <= q_pos && (q_pos - k_pos) < window_size);
            float sc = valid ? (s_tile[sg][rr * 32u + lane] * scale) : -INFINITY;
            float block_max = simd_max(sc);
            if (block_max > m_row[rr]) {
              uint win_lane = simd_min((valid && sc == block_max) ? lane : 32u);
              argmax_row[rr] = int(k_base + win_lane);
            }
            float new_m = max(m_row[rr], block_max);
            float alpha = (m_row[rr] == -INFINITY || new_m == -INFINITY) ? 0.0f : exp(m_row[rr] - new_m);
            float w = (valid && new_m != -INFINITY) ? exp(sc - new_m) : 0.0f;
            float block_z = simd_sum(w);
            z_row[rr] = fma(z_row[rr], alpha, block_z);
            m_row[rr] = new_m;
            s_tile[sg][rr * 32u + lane] = w;
            if (alpha != 1.0f) {
              o_tile[sg][rr * 64u + lane] *= alpha;
              o_tile[sg][rr * 64u + lane + 32u] *= alpha;
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          simdgroup_float8x8 p0, p1, p2, p3;
          simdgroup_load(p0, &s_tile[sg][0], 32u);
          simdgroup_load(p1, &s_tile[sg][8], 32u);
          simdgroup_load(p2, &s_tile[sg][16], 32u);
          simdgroup_load(p3, &s_tile[sg][24], 32u);
          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 o_mat, v0, v1, v2, v3;
            simdgroup_load(o_mat, &o_tile[sg][d8 * 8u], 64u);
            simdgroup_load(v0, v_blk + 0u * 64u + d8 * 8u, 64u);
            simdgroup_load(v1, v_blk + 8u * 64u + d8 * 8u, 64u);
            simdgroup_load(v2, v_blk + 16u * 64u + d8 * 8u, 64u);
            simdgroup_load(v3, v_blk + 24u * 64u + d8 * 8u, 64u);
            simdgroup_multiply_accumulate(o_mat, p0, v0, o_mat);
            simdgroup_multiply_accumulate(o_mat, p1, v1, o_mat);
            simdgroup_multiply_accumulate(o_mat, p2, v2, o_mat);
            simdgroup_multiply_accumulate(o_mat, p3, v3, o_mat);
            simdgroup_store(o_mat, &o_tile[sg][d8 * 8u], 64u);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float* out_ptr = output + bh_base + ulong(q_sg) * 64ul;
        for (uint rr = 0u; rr < 8u; ++rr) {
          float inv_z = (NORM == 1) ? (1.0f / z_row[rr]) : 1.0f;
          out_ptr[rr * 64u + lane] = o_tile[sg][rr * 64u + lane] * inv_z;
          out_ptr[rr * 64u + lane + 32u] = o_tile[sg][rr * 64u + lane + 32u] * inv_z;
        }
        if (lane == 0u) {
          ulong row_base = bh * ulong(token_count) + ulong(q_sg);
          for (uint rr = 0u; rr < 8u; ++rr) {
            row_max[row_base + rr] = m_row[rr];
            row_denom[row_base + rr] = z_row[rr];
            row_argmax[row_base + rr] = argmax_row[rr];
          }
        }
      )METAL",
      "#include <metal_simdgroup_matrix>\n",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Tiled simdgroup_float8x8 backward dQ + per-query D_i (zero atomics).
const mx::fast::CustomKernelFunction& flash_window_backward_dq_simd_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_flash_window_sinks_bwd_dq_simd",
      {"queries", "keys", "values", "output", "row_max", "row_denom", "row_argmax", "grad_out", "grad_denom", "meta",
       "scale_arr"},
      {"grad_q", "row_d"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint q_sg = threadgroup_position_in_grid.x * 32u + sg * 8u;
        uint token_count = uint(queries_shape[1]);
        uint window_size = uint(meta[0]);
        uint sink_count = uint(meta[1]);
        float scale = scale_arr[0];

        ulong bh_base = bh * ulong(token_count) * 64ul;
        ulong row_base = bh * ulong(token_count) + ulong(q_sg);
        device const float* q_ptr = queries + bh_base + ulong(q_sg) * 64ul;
        device const float* o_ptr = output + bh_base + ulong(q_sg) * 64ul;
        device const float* go_ptr = grad_out + bh_base + ulong(q_sg) * 64ul;
        device const float* k_base_all = keys + bh_base;
        device const float* v_base_all = values + bh_base;

        float m_row[8];
        float inv_z_row[8];
        float g_z_row[8];
        float d_row[8];
        int argmax_row[8];
        for (uint rr = 0u; rr < 8u; ++rr) {
          m_row[rr] = row_max[row_base + rr];
          float z_val = row_denom[row_base + rr];
          inv_z_row[rr] = (NORM == 1) ? (1.0f / z_val) : 1.0f;
          g_z_row[rr] = (NORM == 0) ? grad_denom[row_base + rr] : 0.0f;
          argmax_row[rr] = row_argmax[row_base + rr];
          float dot = fma(go_ptr[rr * 64u + lane], o_ptr[rr * 64u + lane],
                          go_ptr[rr * 64u + lane + 32u] * o_ptr[rr * 64u + lane + 32u]);
          d_row[rr] = simd_sum(dot) + ((NORM == 0) ? (g_z_row[rr] * z_val) : 0.0f);
        }

        simdgroup_float8x8 q_mat[8];
        simdgroup_float8x8 go_mat[8];
        for (uint d8 = 0u; d8 < 8u; ++d8) {
          simdgroup_load(q_mat[d8], q_ptr + d8 * 8u, 64u);
          simdgroup_load(go_mat[d8], go_ptr + d8 * 8u, 64u);
        }

        threadgroup float s_tile[4][8 * 32];
        threadgroup float dp_tile[4][8 * 32];
        threadgroup float dq_tile[4][8 * 64];
        for (uint idx = lane; idx < 8u * 64u; idx += 32u) {
          dq_tile[sg][idx] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool need_sinks = (sink_count > 0u) && ((q_sg + 7u) >= window_size);
        uint first_k = (q_sg + 1u > window_size) ? (q_sg + 1u - window_size) : 0u;
        uint first_block = first_k & ~31u;
        uint last_block = (q_sg + 7u) & ~31u;
        uint total_steps = ((last_block - first_block) >> 5u) + 1u + (need_sinks ? 1u : 0u);

        for (uint step = 0u; step < total_steps; ++step) {
          bool is_sink_step = need_sinks && (step == 0u);
          uint k_base = is_sink_step ? 0u : (first_block + (step - (need_sinks ? 1u : 0u)) * 32u);
          device const float* k_blk = k_base_all + k_base * 64u;
          device const float* v_blk = v_base_all + k_base * 64u;

          simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 p0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 p1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 p2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 p3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 k0, k1, k2, k3;
            simdgroup_load(k0, k_blk + 0u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k1, k_blk + 8u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k2, k_blk + 16u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(k3, k_blk + 24u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_multiply_accumulate(s0, q_mat[d8], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[d8], k1, s1);
            simdgroup_multiply_accumulate(s2, q_mat[d8], k2, s2);
            simdgroup_multiply_accumulate(s3, q_mat[d8], k3, s3);

            simdgroup_float8x8 v0, v1, v2, v3;
            simdgroup_load(v0, v_blk + 0u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(v1, v_blk + 8u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(v2, v_blk + 16u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(v3, v_blk + 24u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_multiply_accumulate(p0, go_mat[d8], v0, p0);
            simdgroup_multiply_accumulate(p1, go_mat[d8], v1, p1);
            simdgroup_multiply_accumulate(p2, go_mat[d8], v2, p2);
            simdgroup_multiply_accumulate(p3, go_mat[d8], v3, p3);
          }
          simdgroup_store(s0, &s_tile[sg][0], 32u);
          simdgroup_store(s1, &s_tile[sg][8], 32u);
          simdgroup_store(s2, &s_tile[sg][16], 32u);
          simdgroup_store(s3, &s_tile[sg][24], 32u);
          simdgroup_store(p0, &dp_tile[sg][0], 32u);
          simdgroup_store(p1, &dp_tile[sg][8], 32u);
          simdgroup_store(p2, &dp_tile[sg][16], 32u);
          simdgroup_store(p3, &dp_tile[sg][24], 32u);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          uint k_pos = k_base + lane;
          for (uint rr = 0u; rr < 8u; ++rr) {
            uint q_pos = q_sg + rr;
            bool valid = is_sink_step ? (k_pos < sink_count && q_pos >= k_pos + window_size)
                                      : (k_pos <= q_pos && (q_pos - k_pos) < window_size);
            float ds = 0.0f;
            if (valid) {
              float score = s_tile[sg][rr * 32u + lane] * scale;
              float dv_sum = dp_tile[sg][rr * 32u + lane];
              float w = exp(score - m_row[rr]) * inv_z_row[rr];
              ds = (NORM == 1)
                       ? (w * (dv_sum - d_row[rr]))
                       : (w * (dv_sum + g_z_row[rr]) - ((int(k_pos) == argmax_row[rr]) ? d_row[rr] : 0.0f));
              ds *= scale;
            }
            s_tile[sg][rr * 32u + lane] = ds;
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          simdgroup_float8x8 ds0, ds1, ds2, ds3;
          simdgroup_load(ds0, &s_tile[sg][0], 32u);
          simdgroup_load(ds1, &s_tile[sg][8], 32u);
          simdgroup_load(ds2, &s_tile[sg][16], 32u);
          simdgroup_load(ds3, &s_tile[sg][24], 32u);
          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 dq_mat, k0, k1, k2, k3;
            simdgroup_load(dq_mat, &dq_tile[sg][d8 * 8u], 64u);
            simdgroup_load(k0, k_blk + 0u * 64u + d8 * 8u, 64u);
            simdgroup_load(k1, k_blk + 8u * 64u + d8 * 8u, 64u);
            simdgroup_load(k2, k_blk + 16u * 64u + d8 * 8u, 64u);
            simdgroup_load(k3, k_blk + 24u * 64u + d8 * 8u, 64u);
            simdgroup_multiply_accumulate(dq_mat, ds0, k0, dq_mat);
            simdgroup_multiply_accumulate(dq_mat, ds1, k1, dq_mat);
            simdgroup_multiply_accumulate(dq_mat, ds2, k2, dq_mat);
            simdgroup_multiply_accumulate(dq_mat, ds3, k3, dq_mat);
            simdgroup_store(dq_mat, &dq_tile[sg][d8 * 8u], 64u);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float* gq_ptr = grad_q + bh_base + ulong(q_sg) * 64ul;
        for (uint rr = 0u; rr < 8u; ++rr) {
          gq_ptr[rr * 64u + lane] = dq_tile[sg][rr * 64u + lane];
          gq_ptr[rr * 64u + lane + 32u] = dq_tile[sg][rr * 64u + lane + 32u];
        }
        if (lane == 0u) {
          for (uint rr = 0u; rr < 8u; ++rr) {
            row_d[row_base + rr] = d_row[rr];
          }
        }
      )METAL",
      "#include <metal_simdgroup_matrix>\n",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Tiled simdgroup_float8x8 backward local-window dK and dV. Each SIMD group owns 8 keys and loops
// over 32-query blocks overlapping [k_sg, k_sg + 7 + window_size - 1]. Zero atomics.
const mx::fast::CustomKernelFunction& flash_window_backward_dkv_local_simd_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_flash_window_sinks_bwd_dkv_local_simd",
      {"queries", "keys", "values", "row_max", "row_denom", "row_argmax", "grad_out", "grad_denom", "row_d", "meta",
       "scale_arr"},
      {"grad_k", "grad_v"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint k_sg = threadgroup_position_in_grid.x * 32u + sg * 8u;
        uint token_count = uint(queries_shape[1]);
        uint window_size = uint(meta[0]);
        float scale = scale_arr[0];

        ulong bh_base = bh * ulong(token_count) * 64ul;
        device const float* q_base_all = queries + bh_base;
        device const float* go_base_all = grad_out + bh_base;
        device const float* k_ptr = keys + bh_base + ulong(k_sg) * 64ul;
        device const float* v_ptr = values + bh_base + ulong(k_sg) * 64ul;

        simdgroup_float8x8 k_mat[8];
        simdgroup_float8x8 v_mat[8];
        for (uint d8 = 0u; d8 < 8u; ++d8) {
          simdgroup_load(k_mat[d8], k_ptr + d8 * 8u, 64u);
          simdgroup_load(v_mat[d8], v_ptr + d8 * 8u, 64u);
        }

        threadgroup float s_tile[4][8 * 32];
        threadgroup float w_tile[4][8 * 32];
        threadgroup float dk_tile[4][8 * 64];
        threadgroup float dv_tile[4][8 * 64];
        for (uint idx = lane; idx < 8u * 64u; idx += 32u) {
          dk_tile[sg][idx] = 0.0f;
          dv_tile[sg][idx] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint first_q_block = k_sg & ~31u;
        ulong last_q_u64 = min(ulong(token_count) - 1ul, ulong(k_sg) + 7ul + ulong(window_size) - 1ul);
        uint last_q_block = uint(last_q_u64) & ~31u;

        for (uint q_base = first_q_block; q_base <= last_q_block; q_base += 32u) {
          device const float* q_blk = q_base_all + q_base * 64u;
          device const float* go_blk = go_base_all + q_base * 64u;

          simdgroup_float8x8 st0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 st1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 st2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 st3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 dp2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 dp3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 q0, q1, q2, q3;
            simdgroup_load(q0, q_blk + 0u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(q1, q_blk + 8u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(q2, q_blk + 16u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(q3, q_blk + 24u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_multiply_accumulate(st0, k_mat[d8], q0, st0);
            simdgroup_multiply_accumulate(st1, k_mat[d8], q1, st1);
            simdgroup_multiply_accumulate(st2, k_mat[d8], q2, st2);
            simdgroup_multiply_accumulate(st3, k_mat[d8], q3, st3);

            simdgroup_float8x8 g0, g1, g2, g3;
            simdgroup_load(g0, go_blk + 0u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(g1, go_blk + 8u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(g2, go_blk + 16u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_load(g3, go_blk + 24u * 64u + d8 * 8u, 64u, ulong2(0), true);
            simdgroup_multiply_accumulate(dp0, v_mat[d8], g0, dp0);
            simdgroup_multiply_accumulate(dp1, v_mat[d8], g1, dp1);
            simdgroup_multiply_accumulate(dp2, v_mat[d8], g2, dp2);
            simdgroup_multiply_accumulate(dp3, v_mat[d8], g3, dp3);
          }
          simdgroup_store(st0, &s_tile[sg][0], 32u);
          simdgroup_store(st1, &s_tile[sg][8], 32u);
          simdgroup_store(st2, &s_tile[sg][16], 32u);
          simdgroup_store(st3, &s_tile[sg][24], 32u);
          simdgroup_store(dp0, &w_tile[sg][0], 32u);
          simdgroup_store(dp1, &w_tile[sg][8], 32u);
          simdgroup_store(dp2, &w_tile[sg][16], 32u);
          simdgroup_store(dp3, &w_tile[sg][24], 32u);
          simdgroup_barrier(mem_flags::mem_threadgroup);

          uint q_pos = q_base + lane;
          ulong row_idx = bh * ulong(token_count) + ulong(q_pos);
          float m_val = row_max[row_idx];
          float inv_z = (NORM == 1) ? (1.0f / row_denom[row_idx]) : 1.0f;
          float d_val = row_d[row_idx];
          float g_z = (NORM == 0) ? grad_denom[row_idx] : 0.0f;
          int argmax_k = row_argmax[row_idx];

          for (uint rr = 0u; rr < 8u; ++rr) {
            uint k_pos = k_sg + rr;
            bool valid = (q_pos >= k_pos) && ((q_pos - k_pos) < window_size);
            float w = 0.0f;
            float ds = 0.0f;
            if (valid) {
              float score = s_tile[sg][rr * 32u + lane] * scale;
              float dv_sum = w_tile[sg][rr * 32u + lane];
              w = exp(score - m_val) * inv_z;
              ds = (NORM == 1) ? (w * (dv_sum - d_val))
                               : (w * (dv_sum + g_z) - ((int(k_pos) == argmax_k) ? d_val : 0.0f));
              ds *= scale;
            }
            s_tile[sg][rr * 32u + lane] = ds;
            w_tile[sg][rr * 32u + lane] = w;
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);

          simdgroup_float8x8 ds0, ds1, ds2, ds3;
          simdgroup_float8x8 wt0, wt1, wt2, wt3;
          simdgroup_load(ds0, &s_tile[sg][0], 32u);
          simdgroup_load(ds1, &s_tile[sg][8], 32u);
          simdgroup_load(ds2, &s_tile[sg][16], 32u);
          simdgroup_load(ds3, &s_tile[sg][24], 32u);
          simdgroup_load(wt0, &w_tile[sg][0], 32u);
          simdgroup_load(wt1, &w_tile[sg][8], 32u);
          simdgroup_load(wt2, &w_tile[sg][16], 32u);
          simdgroup_load(wt3, &w_tile[sg][24], 32u);

          for (uint d8 = 0u; d8 < 8u; ++d8) {
            simdgroup_float8x8 dk_mat, dv_mat;
            simdgroup_load(dk_mat, &dk_tile[sg][d8 * 8u], 64u);
            simdgroup_load(dv_mat, &dv_tile[sg][d8 * 8u], 64u);
            simdgroup_float8x8 q0, q1, q2, q3;
            simdgroup_load(q0, q_blk + 0u * 64u + d8 * 8u, 64u);
            simdgroup_load(q1, q_blk + 8u * 64u + d8 * 8u, 64u);
            simdgroup_load(q2, q_blk + 16u * 64u + d8 * 8u, 64u);
            simdgroup_load(q3, q_blk + 24u * 64u + d8 * 8u, 64u);
            simdgroup_multiply_accumulate(dk_mat, ds0, q0, dk_mat);
            simdgroup_multiply_accumulate(dk_mat, ds1, q1, dk_mat);
            simdgroup_multiply_accumulate(dk_mat, ds2, q2, dk_mat);
            simdgroup_multiply_accumulate(dk_mat, ds3, q3, dk_mat);
            simdgroup_store(dk_mat, &dk_tile[sg][d8 * 8u], 64u);

            simdgroup_float8x8 g0, g1, g2, g3;
            simdgroup_load(g0, go_blk + 0u * 64u + d8 * 8u, 64u);
            simdgroup_load(g1, go_blk + 8u * 64u + d8 * 8u, 64u);
            simdgroup_load(g2, go_blk + 16u * 64u + d8 * 8u, 64u);
            simdgroup_load(g3, go_blk + 24u * 64u + d8 * 8u, 64u);
            simdgroup_multiply_accumulate(dv_mat, wt0, g0, dv_mat);
            simdgroup_multiply_accumulate(dv_mat, wt1, g1, dv_mat);
            simdgroup_multiply_accumulate(dv_mat, wt2, g2, dv_mat);
            simdgroup_multiply_accumulate(dv_mat, wt3, g3, dv_mat);
            simdgroup_store(dv_mat, &dv_tile[sg][d8 * 8u], 64u);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float* gk_ptr = grad_k + bh_base + ulong(k_sg) * 64ul;
        device float* gv_ptr = grad_v + bh_base + ulong(k_sg) * 64ul;
        for (uint rr = 0u; rr < 8u; ++rr) {
          gk_ptr[rr * 64u + lane] = dk_tile[sg][rr * 64u + lane];
          gk_ptr[rr * 64u + lane + 32u] = dk_tile[sg][rr * 64u + lane + 32u];
          gv_ptr[rr * 64u + lane] = dv_tile[sg][rr * 64u + lane];
          gv_ptr[rr * 64u + lane + 32u] = dv_tile[sg][rr * 64u + lane + 32u];
        }
      )METAL",
      "#include <metal_simdgroup_matrix>\n",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Backward sink-key dK and dV from queries strictly past the local window (q_pos >= k_pos + window_size).
// Parallelized in blocks of 256 queries per (bh, sink_idx) so sink backward stays O(1) depth even at 64k.
const mx::fast::CustomKernelFunction& flash_window_backward_dkv_sinks_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_flash_window_sinks_bwd_dkv_sinks",
      {"queries", "keys", "values", "row_max", "row_denom", "row_argmax", "grad_out", "grad_denom", "row_d", "meta",
       "scale_arr"},
      {"partial_dk", "partial_dv"},
      R"METAL(
        ulong block_idx = ulong(threadgroup_position_in_grid.x);
        ulong sink_idx = ulong(threadgroup_position_in_grid.y);
        ulong bh = ulong(threadgroup_position_in_grid.z);
        uint lane = thread_position_in_threadgroup.x;
        uint token_count = uint(queries_shape[1]);
        uint window_size = uint(meta[0]);
        ulong sink_count = ulong(meta[1]);
        ulong block_count = ulong(meta[2]);
        float scale = scale_arr[0];

        ulong bh_base = bh * ulong(token_count) * 64ul;
        device const float* q_base = queries + bh_base;
        device const float* go_base = grad_out + bh_base;
        device const float* k_ptr = keys + bh_base + sink_idx * 64ul;
        device const float* v_ptr = values + bh_base + sink_idx * 64ul;

        float k0 = k_ptr[lane];
        float k1 = k_ptr[lane + 32u];
        float v0 = v_ptr[lane];
        float v1 = v_ptr[lane + 32u];
        float dk0 = 0.0f;
        float dk1 = 0.0f;
        float dv0 = 0.0f;
        float dv1 = 0.0f;

        ulong q_start_u64 = sink_idx + ulong(window_size) + block_idx * 256ul;
        uint q_start = uint(min(q_start_u64, ulong(token_count)));
        uint q_end = uint(min(ulong(token_count), q_start_u64 + 256ul));
        for (uint q_pos = q_start; q_pos < q_end; ++q_pos) {
          device const float* q_row = q_base + ulong(q_pos) * 64ul;
          device const float* go_row = go_base + ulong(q_pos) * 64ul;
          float q0 = q_row[lane];
          float q1 = q_row[lane + 32u];
          float g0 = go_row[lane];
          float g1 = go_row[lane + 32u];
          ulong row_idx = bh * ulong(token_count) + ulong(q_pos);
          float score = simd_sum(fma(q0, k0, q1 * k1)) * scale;
          float dv_sum = simd_sum(fma(g0, v0, g1 * v1));
          float m_val = row_max[row_idx];
          float inv_z = (NORM == 1) ? (1.0f / row_denom[row_idx]) : 1.0f;
          float w = exp(score - m_val) * inv_z;
          float d_val = row_d[row_idx];
          float g_z = (NORM == 0) ? grad_denom[row_idx] : 0.0f;
          int argmax_k = row_argmax[row_idx];
          float ds = (NORM == 1) ? (w * (dv_sum - d_val))
                                 : (w * (dv_sum + g_z) - ((int(sink_idx) == argmax_k) ? d_val : 0.0f));
          float ds_scaled = ds * scale;
          dk0 = fma(ds_scaled, q0, dk0);
          dk1 = fma(ds_scaled, q1, dk1);
          dv0 = fma(w, g0, dv0);
          dv1 = fma(w, g1, dv1);
        }

        ulong out_offset = ((bh * sink_count + sink_idx) * block_count + block_idx) * 64ul;
        partial_dk[out_offset + lane] = dk0;
        partial_dk[out_offset + lane + 32u] = dk1;
        partial_dv[out_offset + lane] = dv0;
        partial_dv[out_offset + lane + 32u] = dv1;
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Output tuple indices returned by custom_vjp forward:
//   kOutputValues:    (B, H, N, d) normalized O or shifted-exp numerator N
//   kRowMax:          (B*H, N) float32 per-query maximum score
//   kRowDenom4D:      (B, H, N, 1) public denominator for NORM==0 (carries cotangent grad_denom)
//   kRowDenom2D:      (B*H, N) unreshaped denominator reused directly by backward kernels
//   kRowArgmax:       (B*H, N) int32 winning key index for exact NORM==0 max-gradient routing
enum FlashVjpOutputIndex : std::size_t {
  kOutputValues = 0,
  kRowMax = 1,
  kRowDenom4D = 2,
  kRowDenom2D = 3,
  kRowArgmax = 4,
};

struct FlashWindowLaunchConfig {
  int batch_size;
  int head_count;
  int token_count;
  int head_dim;
  int batch_head_count;
  int query_block_count;
  int window_size;
  int visible_sink_count;
  float logit_scale;
  int normalize_output_flag;
  mx::StreamOrDevice stream;
};

std::vector<mx::array> run_flash_window_forward(const FlashWindowLaunchConfig& launch,
                                                const std::vector<mx::array>& inputs) {
  const mx::array flattened_queries =
      mx::reshape(inputs[0], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_keys =
      mx::reshape(inputs[1], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_values =
      mx::reshape(inputs[2], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array window_metadata = mx::array({launch.window_size, launch.visible_sink_count}, {2}, mx::int32);
  const mx::array logit_scale_tensor = mx::array({launch.logit_scale}, {1}, mx::float32);
  const std::vector<mx::array> forward_outputs = flash_window_forward_simd_kernel()(
      {flattened_queries, flattened_keys, flattened_values, window_metadata, logit_scale_tensor},
      {{launch.batch_head_count, launch.token_count, launch.head_dim},
       {launch.batch_head_count, launch.token_count},
       {launch.batch_head_count, launch.token_count},
       {launch.batch_head_count, launch.token_count}},
      {mx::float32, mx::float32, mx::float32, mx::int32},
      {launch.query_block_count * kThreadsPerGroup, launch.batch_head_count, 1},
      {kThreadsPerGroup, 1, 1},
      {{"NORM", launch.normalize_output_flag}},
      std::nullopt,
      false,
      launch.stream);
  return {mx::reshape(forward_outputs[0], {launch.batch_size, launch.head_count, launch.token_count, launch.head_dim},
                      launch.stream),
          forward_outputs[1],
          mx::reshape(forward_outputs[2], {launch.batch_size, launch.head_count, launch.token_count, 1}, launch.stream),
          forward_outputs[2],
          forward_outputs[3]};
}

std::pair<mx::array, mx::array> accumulate_flash_sink_gradients(
    const FlashWindowLaunchConfig& launch, const mx::array& flattened_queries, const mx::array& flattened_keys,
    const mx::array& flattened_values, const std::vector<mx::array>& forward_outputs,
    const mx::array& flattened_grad_output, const mx::array& flattened_grad_denom, const mx::array& row_dot_product,
    const mx::array& logit_scale_tensor, mx::array flattened_grad_keys, mx::array flattened_grad_values) {
  if (launch.visible_sink_count <= 0 || launch.token_count <= launch.window_size) {
    return {std::move(flattened_grad_keys), std::move(flattened_grad_values)};
  }
  const int max_sink_queries = launch.token_count - launch.window_size;
  const int block_count = (max_sink_queries + kSinkBackwardBlock - 1) / kSinkBackwardBlock;
  const mx::array sink_metadata =
      mx::array({launch.window_size, launch.visible_sink_count, block_count}, {3}, mx::int32);
  const std::vector<mx::array> sink_partials = flash_window_backward_dkv_sinks_kernel()(
      {flattened_queries, flattened_keys, flattened_values, forward_outputs[kRowMax], forward_outputs[kRowDenom2D],
       forward_outputs[kRowArgmax], flattened_grad_output, flattened_grad_denom, row_dot_product, sink_metadata,
       logit_scale_tensor},
      {{launch.batch_head_count, launch.visible_sink_count, block_count, launch.head_dim},
       {launch.batch_head_count, launch.visible_sink_count, block_count, launch.head_dim}},
      {mx::float32, mx::float32},
      {block_count * kSimdWidth, launch.visible_sink_count, launch.batch_head_count},
      {kSimdWidth, 1, 1},
      {{"NORM", launch.normalize_output_flag}},
      std::nullopt,
      false,
      launch.stream);
  const mx::array sink_grad_keys = mx::sum(sink_partials[0], 2, false, launch.stream);
  const mx::array sink_grad_values = mx::sum(sink_partials[1], 2, false, launch.stream);
  const mx::Shape sink_slice_stop{launch.batch_head_count, launch.visible_sink_count, launch.head_dim};
  flattened_grad_keys = mx::slice_update(
      flattened_grad_keys,
      mx::add(mx::slice(flattened_grad_keys, {0, 0, 0}, sink_slice_stop, launch.stream), sink_grad_keys, launch.stream),
      {0, 0, 0}, sink_slice_stop, launch.stream);
  flattened_grad_values = mx::slice_update(
      flattened_grad_values,
      mx::add(mx::slice(flattened_grad_values, {0, 0, 0}, sink_slice_stop, launch.stream), sink_grad_values,
              launch.stream),
      {0, 0, 0}, sink_slice_stop, launch.stream);
  return {std::move(flattened_grad_keys), std::move(flattened_grad_values)};
}

std::vector<mx::array> run_flash_window_backward(const FlashWindowLaunchConfig& launch,
                                                 const std::vector<mx::array>& primals,
                                                 const std::vector<mx::array>& cotangents,
                                                 const std::vector<mx::array>& forward_outputs) {
  const mx::array flattened_queries =
      mx::reshape(primals[0], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_keys =
      mx::reshape(primals[1], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_values =
      mx::reshape(primals[2], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_output = mx::reshape(
      forward_outputs[kOutputValues], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_grad_output = mx::reshape(
      cotangents[kOutputValues], {launch.batch_head_count, launch.token_count, launch.head_dim}, launch.stream);
  const mx::array flattened_grad_denom =
      mx::reshape(cotangents[kRowDenom4D], {launch.batch_head_count, launch.token_count}, launch.stream);
  const mx::array window_metadata = mx::array({launch.window_size, launch.visible_sink_count}, {2}, mx::int32);
  const mx::array logit_scale_tensor = mx::array({launch.logit_scale}, {1}, mx::float32);

  const std::vector<mx::array> grad_query_and_row_dot = flash_window_backward_dq_simd_kernel()(
      {flattened_queries, flattened_keys, flattened_values, flattened_output, forward_outputs[kRowMax],
       forward_outputs[kRowDenom2D], forward_outputs[kRowArgmax], flattened_grad_output, flattened_grad_denom,
       window_metadata, logit_scale_tensor},
      {{launch.batch_head_count, launch.token_count, launch.head_dim}, {launch.batch_head_count, launch.token_count}},
      {mx::float32, mx::float32},
      {launch.query_block_count * kThreadsPerGroup, launch.batch_head_count, 1},
      {kThreadsPerGroup, 1, 1},
      {{"NORM", launch.normalize_output_flag}},
      std::nullopt,
      false,
      launch.stream);

  const std::vector<mx::array> local_grad_key_value = flash_window_backward_dkv_local_simd_kernel()(
      {flattened_queries, flattened_keys, flattened_values, forward_outputs[kRowMax], forward_outputs[kRowDenom2D],
       forward_outputs[kRowArgmax], flattened_grad_output, flattened_grad_denom, grad_query_and_row_dot[1],
       window_metadata, logit_scale_tensor},
      {{launch.batch_head_count, launch.token_count, launch.head_dim},
       {launch.batch_head_count, launch.token_count, launch.head_dim}},
      {mx::float32, mx::float32},
      {launch.query_block_count * kThreadsPerGroup, launch.batch_head_count, 1},
      {kThreadsPerGroup, 1, 1},
      {{"NORM", launch.normalize_output_flag}},
      std::nullopt,
      false,
      launch.stream);

  const auto [flattened_grad_keys, flattened_grad_values] = accumulate_flash_sink_gradients(
      launch, flattened_queries, flattened_keys, flattened_values, forward_outputs, flattened_grad_output,
      flattened_grad_denom, grad_query_and_row_dot[1], logit_scale_tensor, local_grad_key_value[0],
      local_grad_key_value[1]);

  return {mx::reshape(grad_query_and_row_dot[0],
                      {launch.batch_size, launch.head_count, launch.token_count, launch.head_dim}, launch.stream),
          mx::reshape(flattened_grad_keys, {launch.batch_size, launch.head_count, launch.token_count, launch.head_dim},
                      launch.stream),
          mx::reshape(flattened_grad_values,
                      {launch.batch_size, launch.head_count, launch.token_count, launch.head_dim}, launch.stream)};
}

std::vector<mx::array> run_flash_window_vjp(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                            int window_size, int visible_sink_count, float logit_scale,
                                            bool normalize_output, mx::StreamOrDevice stream) {
  if (!can_use_flash_window_sinks_metal(queries, keys, values, window_size, visible_sink_count, stream)) {
    throw std::invalid_argument(
        "flash_window_sinks_metal requires GPU float32 (B, H, N, 64) inputs with N % 32 == 0 and 0 <= sinks <= 32");
  }
  const FlashWindowLaunchConfig launch{queries.shape(0),
                                       queries.shape(1),
                                       queries.shape(2),
                                       queries.shape(3),
                                       queries.shape(0) * queries.shape(1),
                                       queries.shape(2) / kFlashSimdBlock,
                                       window_size,
                                       visible_sink_count,
                                       logit_scale,
                                       normalize_output ? 1 : 0,
                                       stream};
  auto forward = [launch](const std::vector<mx::array>& inputs) { return run_flash_window_forward(launch, inputs); };
  auto backward = [launch](const std::vector<mx::array>& primals, const std::vector<mx::array>& cotangents,
                           const std::vector<mx::array>& outputs) {
    return run_flash_window_backward(launch, primals, cotangents, outputs);
  };
  return mx::custom_vjp(forward, backward)({queries, keys, values});
}

}  // namespace

bool can_use_flash_window_sinks_metal(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                      int window_size, int visible_sink_count, mx::StreamOrDevice stream) {
  // Guard on Metal availability explicitly so CUDA GPU builds fall back cleanly
  // to the portable MLX tiled path instead of calling mx::fast::metal_kernel.
  if (!mx::metal::is_available() || mx::to_stream(stream).device != mx::Device::gpu) {
    return false;
  }
  if (queries.ndim() != 4 || keys.ndim() != 4 || values.ndim() != 4) {
    return false;
  }
  if (queries.shape() != keys.shape() || queries.shape() != values.shape()) {
    return false;
  }
  return queries.dtype() == mx::float32 && keys.dtype() == mx::float32 && values.dtype() == mx::float32 &&
         queries.shape(0) > 0 && queries.shape(1) > 0 && queries.shape(2) > 0 &&
         queries.shape(2) % kFlashSimdBlock == 0 && queries.shape(3) == kFlashSimdHeadDim && window_size >= 1 &&
         visible_sink_count >= 0 && visible_sink_count <= kFlashSimdBlock;
}

mx::array flash_window_softmax_attention_metal(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                               int window_size, int visible_sink_count, float logit_scale,
                                               mx::StreamOrDevice stream) {
  return run_flash_window_vjp(queries, keys, values, window_size, visible_sink_count, logit_scale,
                              /*normalize_output=*/true, stream)[0];
}

WindowedAttentionSums flash_window_shifted_sums_metal(const mx::array& queries, const mx::array& keys,
                                                      const mx::array& values, int window_size, int visible_sink_count,
                                                      float logit_scale, mx::StreamOrDevice stream) {
  const std::vector<mx::array> outputs = run_flash_window_vjp(
      queries, keys, values, window_size, visible_sink_count, logit_scale, /*normalize_output=*/false, stream);
  return WindowedAttentionSums{outputs[0], outputs[2]};
}

}  // namespace mixbench
