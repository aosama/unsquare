#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"
#include "mixbench/unstacked_axis.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr int kMetalMaxStateDim = 64;
constexpr int kMetalValueTile = 8;
constexpr int kMetalRowTile = 8;
constexpr int kMetalThreadsPerGroup = kMetalRowTile * kMetalValueTile;
constexpr int kSimdValueTile = 16;
constexpr int kSimdThreadsPerGroup = 128;  // 4 SIMD groups x 32 lanes; each group owns 16 x 16 of S_t.

void require_matching_terms(const ChunkStateTerms& terms) {
  const mx::Shape& query_shape = terms.effective_queries.shape();
  if (terms.effective_queries.ndim() != 5 || terms.state_transitions.ndim() != 5 || terms.state_writes.ndim() != 5) {
    throw std::invalid_argument("chunk state terms must be rank 5");
  }
  const mx::Shape transition_shape{query_shape[0], query_shape[1], query_shape[2], query_shape[4], query_shape[4]};
  if (query_shape[2] < 1) {
    throw std::invalid_argument("chunk state terms must hold at least one chunk");
  }
  if (terms.state_transitions.shape() != transition_shape ||
      mx::Shape(terms.state_writes.shape().begin(), terms.state_writes.shape().end() - 1) !=
          mx::Shape(transition_shape.begin(), transition_shape.end() - 1)) {
    throw std::invalid_argument("chunk state transitions must be (B, H, n, d_k, d_k) and writes (B, H, n, d_k, d_v)");
  }
}

// (B, H, n, ...) -> n tensors (B, H, ...). Not mx::split(chunked, n, 2): its n Slice nodes make the
// backward pass O(n^2) in the chunk count (unstacked_axis.hpp has the MLX detail).
std::vector<mx::array> per_chunk(const mx::array& chunked, mx::StreamOrDevice stream) {
  return unstack_along_axis(chunked, 2, stream);
}

// Forward affine matrix scan over chunks: S_0 = 0, pre_states[t] = S_t, S_{t+1} = T_t @ S_t + W_t.
// Keeps the (d_k, 8) value-tile of S_t resident in threadgroup memory across all chunks so one Metal
// dispatch replaces O(n) small underfilled per-chunk matmuls.
const mx::fast::CustomKernelFunction& affine_matrix_scan_forward_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_affine_matrix_scan_fwd",
      {"transitions", "writes"},
      {"pre_states", "final_state"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint v_base = threadgroup_position_in_grid.x * 8u;
        uint tid = thread_position_in_threadgroup.x;
        uint lx = tid & 7u;
        uint ly = tid >> 3u;
        uint chunk_count = uint(transitions_shape[1]);
        uint d_k = uint(transitions_shape[2]);
        uint d_v = uint(writes_shape[3]);
        uint v = v_base + lx;
        bool valid_v = v < d_v;

        threadgroup float state_buf[2][64][8];
        threadgroup float trans_tile[8][64];

        for (uint r = ly; r < d_k; r += 8u) {
          state_buf[0][r][lx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong t_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_k);
        ulong w_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_v);
        uint slot = 0u;

        for (uint chunk = 0u; chunk < chunk_count; ++chunk) {
          ulong w_chunk_base = w_bh_base + ulong(chunk) * ulong(d_k) * ulong(d_v);
          ulong t_chunk_base = t_bh_base + ulong(chunk) * ulong(d_k) * ulong(d_k);
          uint next_slot = 1u - slot;

          // Record pre-chunk state S_t for batched readout Q @ S and backward grad_T.
          if (valid_v) {
            for (uint r = ly; r < d_k; r += 8u) {
              pre_states[w_chunk_base + r * d_v + v] = T(state_buf[slot][r][lx]);
            }
          }

          if (chunk == 0u) {
            // S_0 is identically zero, so S_1 = W_0 without touching T_0.
            for (uint r = ly; r < d_k; r += 8u) {
              state_buf[next_slot][r][lx] = valid_v ? float(writes[w_chunk_base + r * d_v + v]) : 0.0f;
            }
          } else {
            for (uint r_base = 0u; r_base < d_k; r_base += 8u) {
              for (uint dr = 0u; dr < 8u; ++dr) {
                uint r_load = r_base + dr;
                if (r_load < d_k && tid < d_k) {
                  trans_tile[dr][tid] = float(transitions[t_chunk_base + r_load * d_k + tid]);
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              uint r = r_base + ly;
              if (r < d_k) {
                float acc = valid_v ? float(writes[w_chunk_base + r * d_v + v]) : 0.0f;
                for (uint k = 0u; k < d_k; ++k) {
                  acc = fma(trans_tile[ly][k], state_buf[slot][k][lx], acc);
                }
                state_buf[next_slot][r][lx] = acc;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
          }
          slot = next_slot;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_v) {
          ulong final_base = bh * ulong(d_k) * ulong(d_v);
          for (uint r = ly; r < d_k; r += 8u) {
            final_state[final_base + ulong(r) * ulong(d_v) + ulong(v)] = T(state_buf[slot][r][lx]);
          }
        }
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Reverse affine matrix scan for backward:
// G = grad_final_state; for t = n-1..0: grad_writes[t] = G; G = T_t^T @ G + grad_pre_states[t].
const mx::fast::CustomKernelFunction& affine_matrix_scan_backward_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_affine_matrix_scan_bwd",
      {"transitions", "grad_pre_states", "grad_final_state"},
      {"grad_writes"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint v_base = threadgroup_position_in_grid.x * 8u;
        uint tid = thread_position_in_threadgroup.x;
        uint lx = tid & 7u;
        uint ly = tid >> 3u;
        uint chunk_count = uint(transitions_shape[1]);
        uint d_k = uint(transitions_shape[2]);
        uint d_v = uint(grad_final_state_shape[2]);
        uint v = v_base + lx;
        bool valid_v = v < d_v;

        threadgroup float grad_buf[2][64][8];
        threadgroup float trans_tile[8][64];

        ulong final_base = bh * ulong(d_k) * ulong(d_v);
        for (uint r = ly; r < d_k; r += 8u) {
          grad_buf[0][r][lx] = valid_v ? float(grad_final_state[final_base + ulong(r) * ulong(d_v) + ulong(v)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong t_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_k);
        ulong w_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_v);
        uint slot = 0u;

        for (int chunk = int(chunk_count) - 1; chunk >= 0; --chunk) {
          uint chunk_u = uint(chunk);
          ulong w_chunk_base = w_bh_base + ulong(chunk_u) * ulong(d_k) * ulong(d_v);
          ulong t_chunk_base = t_bh_base + ulong(chunk_u) * ulong(d_k) * ulong(d_k);
          uint next_slot = 1u - slot;

          if (valid_v) {
            for (uint r = ly; r < d_k; r += 8u) {
              grad_writes[w_chunk_base + r * d_v + v] = T(grad_buf[slot][r][lx]);
            }
          }

          if (chunk > 0) {
            float accum[8];
            for (uint rb = 0u; rb < 8u; ++rb) {
              uint r = rb * 8u + ly;
              accum[rb] = (r < d_k && valid_v) ? float(grad_pre_states[w_chunk_base + r * d_v + v]) : 0.0f;
            }
            for (uint k_base = 0u; k_base < d_k; k_base += 8u) {
              // Coalesced load of rows k_base..k_base+7 of T_t gives T_t^T[r, k_base+dk] = trans_tile[dk][r].
              for (uint dk = 0u; dk < 8u; ++dk) {
                uint k_load = k_base + dk;
                if (k_load < d_k && tid < d_k) {
                  trans_tile[dk][tid] = float(transitions[t_chunk_base + k_load * d_k + tid]);
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);

              for (uint rb = 0u; rb < 8u; ++rb) {
                uint r = rb * 8u + ly;
                if (r < d_k) {
                  float a = accum[rb];
                  uint dk_limit = min(8u, d_k - k_base);
                  for (uint dk = 0u; dk < dk_limit; ++dk) {
                    a = fma(trans_tile[dk][r], grad_buf[slot][k_base + dk][lx], a);
                  }
                  accum[rb] = a;
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint rb = 0u; rb < 8u; ++rb) {
              uint r = rb * 8u + ly;
              if (r < d_k) {
                grad_buf[next_slot][r][lx] = accum[rb];
              }
            }
            slot = next_slot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Hardware-accelerated simdgroup_float8x8 forward affine matrix scan for float32 with
// d_k in {16, 32, 48, 64} and d_v a multiple of 16. Uses 4 KiB threadgroup memory (s_buf[64][16])
// and loads 8x8 tiles of T_t directly via simdgroup_load, cutting barriers to 2 per chunk.
const mx::fast::CustomKernelFunction& affine_matrix_scan_forward_simd_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_affine_matrix_scan_fwd_simd",
      {"transitions", "writes"},
      {"pre_states", "final_state"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint v_base = threadgroup_position_in_grid.x * 16u;
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5u;
        uint chunk_count = uint(transitions_shape[1]);
        uint d_k = uint(transitions_shape[2]);
        uint d_v = uint(writes_shape[3]);
        uint r_sg = sg * 16u;

        threadgroup float s_buf[64 * 16];
        for (uint element_offset = tid; element_offset < d_k * 16u; element_offset += 128u) {
          s_buf[element_offset] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong t_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_k);
        ulong w_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_v);

        for (uint chunk = 0u; chunk < chunk_count; ++chunk) {
          ulong w_chunk_base = w_bh_base + ulong(chunk) * ulong(d_k) * ulong(d_v);
          ulong t_chunk_base = t_bh_base + ulong(chunk) * ulong(d_k) * ulong(d_k);

          for (uint idx = tid; idx < d_k * 16u; idx += 128u) {
            uint r = idx >> 4u;
            uint lv = idx & 15u;
            pre_states[w_chunk_base + r * d_v + v_base + lv] = s_buf[idx];
          }

          if (chunk == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < d_k * 16u; idx += 128u) {
              uint r = idx >> 4u;
              uint lv = idx & 15u;
              s_buf[idx] = writes[w_chunk_base + r * d_v + v_base + lv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          } else {
            simdgroup_float8x8 acc00, acc01, acc10, acc11;
            if (r_sg < d_k) {
              device const float* w_ptr = writes + w_chunk_base + r_sg * d_v + v_base;
              simdgroup_load(acc00, w_ptr, d_v);
              simdgroup_load(acc01, w_ptr + 8u, d_v);
              simdgroup_load(acc10, w_ptr + 8u * d_v, d_v);
              simdgroup_load(acc11, w_ptr + 8u * d_v + 8u, d_v);

              device const float* t_ptr = transitions + t_chunk_base + r_sg * d_k;
              for (uint k = 0u; k < d_k; k += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, t_ptr + k, d_k);
                simdgroup_load(a1, t_ptr + 8u * d_k + k, d_k);
                simdgroup_load(b0, s_buf + k * 16u, 16u);
                simdgroup_load(b1, s_buf + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r_sg < d_k) {
              simdgroup_store(acc00, s_buf + r_sg * 16u, 16u);
              simdgroup_store(acc01, s_buf + r_sg * 16u + 8u, 16u);
              simdgroup_store(acc10, s_buf + (r_sg + 8u) * 16u, 16u);
              simdgroup_store(acc11, s_buf + (r_sg + 8u) * 16u + 8u, 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }

        ulong final_base = bh * ulong(d_k) * ulong(d_v);
        for (uint idx = tid; idx < d_k * 16u; idx += 128u) {
          uint r = idx >> 4u;
          uint lv = idx & 15u;
          final_state[final_base + ulong(r) * ulong(d_v) + ulong(v_base + lv)] = s_buf[idx];
        }
      )METAL",
      "#include <metal_simdgroup_matrix>\n",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Hardware-accelerated simdgroup_float8x8 reverse affine matrix scan for backward.
// Uses hardware transpose in simdgroup_load for T_t^T @ G + grad_pre_states[t].
const mx::fast::CustomKernelFunction& affine_matrix_scan_backward_simd_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_affine_matrix_scan_bwd_simd",
      {"transitions", "grad_pre_states", "grad_final_state"},
      {"grad_writes"},
      R"METAL(
        ulong bh = ulong(threadgroup_position_in_grid.y);
        uint v_base = threadgroup_position_in_grid.x * 16u;
        uint tid = thread_position_in_threadgroup.x;
        uint sg = tid >> 5u;
        uint chunk_count = uint(transitions_shape[1]);
        uint d_k = uint(transitions_shape[2]);
        uint d_v = uint(grad_final_state_shape[2]);
        uint r_sg = sg * 16u;

        threadgroup float g_buf[64 * 16];
        ulong final_base = bh * ulong(d_k) * ulong(d_v);
        for (uint idx = tid; idx < d_k * 16u; idx += 128u) {
          uint r = idx >> 4u;
          uint lv = idx & 15u;
          g_buf[idx] = grad_final_state[final_base + ulong(r) * ulong(d_v) + ulong(v_base + lv)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong t_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_k);
        ulong w_bh_base = bh * ulong(chunk_count) * ulong(d_k) * ulong(d_v);

        for (int chunk = int(chunk_count) - 1; chunk >= 0; --chunk) {
          uint chunk_u = uint(chunk);
          ulong w_chunk_base = w_bh_base + ulong(chunk_u) * ulong(d_k) * ulong(d_v);
          ulong t_chunk_base = t_bh_base + ulong(chunk_u) * ulong(d_k) * ulong(d_k);

          for (uint idx = tid; idx < d_k * 16u; idx += 128u) {
            uint r = idx >> 4u;
            uint lv = idx & 15u;
            grad_writes[w_chunk_base + r * d_v + v_base + lv] = g_buf[idx];
          }

          if (chunk > 0) {
            simdgroup_float8x8 acc00, acc01, acc10, acc11;
            if (r_sg < d_k) {
              device const float* gp_ptr = grad_pre_states + w_chunk_base + r_sg * d_v + v_base;
              simdgroup_load(acc00, gp_ptr, d_v);
              simdgroup_load(acc01, gp_ptr + 8u, d_v);
              simdgroup_load(acc10, gp_ptr + 8u * d_v, d_v);
              simdgroup_load(acc11, gp_ptr + 8u * d_v + 8u, d_v);

              device const float* t_base = transitions + t_chunk_base;
              for (uint k = 0u; k < d_k; k += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, t_base + k * d_k + r_sg, d_k, ulong2(0), true);
                simdgroup_load(a1, t_base + k * d_k + (r_sg + 8u), d_k, ulong2(0), true);
                simdgroup_load(b0, g_buf + k * 16u, 16u);
                simdgroup_load(b1, g_buf + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (r_sg < d_k) {
              simdgroup_store(acc00, g_buf + r_sg * 16u, 16u);
              simdgroup_store(acc01, g_buf + r_sg * 16u + 8u, 16u);
              simdgroup_store(acc10, g_buf + (r_sg + 8u) * 16u, 16u);
              simdgroup_store(acc11, g_buf + (r_sg + 8u) * 16u + 8u, 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      )METAL",
      "#include <metal_simdgroup_matrix>\n",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

struct AffineScanLaunchConfig {
  int batch_size;
  int head_count;
  int chunk_count;
  int key_width;
  int value_width;
  int batch_head_count;
  bool use_simd_matrix;
  int value_tile_count;
  int threads_per_group;
  mx::Dtype scalar_dtype;
  mx::StreamOrDevice stream;
};

std::vector<std::pair<std::string, mx::fast::TemplateArg>> scan_template_args(const AffineScanLaunchConfig& launch) {
  if (launch.use_simd_matrix) {
    return {};
  }
  return {{"T", launch.scalar_dtype}};
}

std::vector<mx::array> run_affine_scan_forward(const AffineScanLaunchConfig& launch, const mx::array& state_transitions,
                                               const mx::array& state_writes) {
  const mx::array flattened_transitions =
      mx::reshape(state_transitions, {launch.batch_head_count, launch.chunk_count, launch.key_width, launch.key_width},
                  launch.stream);
  const mx::array flattened_writes =
      mx::reshape(state_writes, {launch.batch_head_count, launch.chunk_count, launch.key_width, launch.value_width},
                  launch.stream);
  const auto& kernel =
      launch.use_simd_matrix ? affine_matrix_scan_forward_simd_kernel() : affine_matrix_scan_forward_kernel();
  const std::vector<mx::array> scan_outputs = kernel(
      {flattened_transitions, flattened_writes},
      {{launch.batch_head_count, launch.chunk_count, launch.key_width, launch.value_width},
       {launch.batch_head_count, launch.key_width, launch.value_width}},
      {launch.scalar_dtype, launch.scalar_dtype},
      {launch.value_tile_count * launch.threads_per_group, launch.batch_head_count, 1},
      {launch.threads_per_group, 1, 1},
      scan_template_args(launch),
      std::nullopt,
      false,
      launch.stream);
  return {mx::reshape(scan_outputs[0],
                      {launch.batch_size, launch.head_count, launch.chunk_count, launch.key_width, launch.value_width},
                      launch.stream),
          mx::reshape(scan_outputs[1], {launch.batch_size, launch.head_count, launch.key_width, launch.value_width},
                      launch.stream)};
}

std::vector<mx::array> run_affine_scan_backward(const AffineScanLaunchConfig& launch, const mx::array& state_transitions,
                                                const mx::array& grad_pre_states, const mx::array& grad_final_state,
                                                const mx::array& pre_states) {
  const mx::array flattened_transitions =
      mx::reshape(state_transitions, {launch.batch_head_count, launch.chunk_count, launch.key_width, launch.key_width},
                  launch.stream);
  const mx::array flattened_grad_pre =
      mx::reshape(grad_pre_states, {launch.batch_head_count, launch.chunk_count, launch.key_width, launch.value_width},
                  launch.stream);
  const mx::array flattened_grad_final =
      mx::reshape(grad_final_state, {launch.batch_head_count, launch.key_width, launch.value_width}, launch.stream);
  const auto& kernel =
      launch.use_simd_matrix ? affine_matrix_scan_backward_simd_kernel() : affine_matrix_scan_backward_kernel();
  const std::vector<mx::array> grad_writes_outputs = kernel(
      {flattened_transitions, flattened_grad_pre, flattened_grad_final},
      {{launch.batch_head_count, launch.chunk_count, launch.key_width, launch.value_width}},
      {launch.scalar_dtype},
      {launch.value_tile_count * launch.threads_per_group, launch.batch_head_count, 1},
      {launch.threads_per_group, 1, 1},
      scan_template_args(launch),
      std::nullopt,
      false,
      launch.stream);
  const mx::array grad_writes = mx::reshape(
      grad_writes_outputs[0],
      {launch.batch_size, launch.head_count, launch.chunk_count, launch.key_width, launch.value_width}, launch.stream);
  const mx::array grad_transitions =
      mx::matmul(grad_writes, mx::swapaxes(pre_states, -1, -2, launch.stream), launch.stream);
  return {grad_transitions, grad_writes};
}

std::vector<mx::array> affine_matrix_scan_metal(const mx::array& state_transitions, const mx::array& state_writes,
                                                mx::StreamOrDevice stream) {
  const int key_width = state_transitions.shape(3);
  const int value_width = state_writes.shape(4);
  const bool use_simd_matrix = state_transitions.dtype() == mx::float32 && state_writes.dtype() == mx::float32 &&
                               (key_width % 16 == 0) && (value_width % kSimdValueTile == 0);
  const AffineScanLaunchConfig launch{
      state_transitions.shape(0),
      state_transitions.shape(1),
      state_transitions.shape(2),
      key_width,
      value_width,
      state_transitions.shape(0) * state_transitions.shape(1),
      use_simd_matrix,
      use_simd_matrix ? (value_width / kSimdValueTile) : ((value_width + kMetalValueTile - 1) / kMetalValueTile),
      use_simd_matrix ? kSimdThreadsPerGroup : kMetalThreadsPerGroup,
      state_transitions.dtype(),
      stream};
  auto forward = [launch](const std::vector<mx::array>& inputs) {
    return run_affine_scan_forward(launch, inputs[0], inputs[1]);
  };
  auto backward = [launch](const std::vector<mx::array>& primals, const std::vector<mx::array>& cotangents,
                           const std::vector<mx::array>& outputs) {
    return run_affine_scan_backward(launch, primals[0], cotangents[0], cotangents[1], outputs[0]);
  };
  return mx::custom_vjp(forward, backward)({state_transitions, state_writes});
}

CarriedReadout carry_generic(const ChunkStateTerms& terms, mx::StreamOrDevice stream) {
  const mx::Shape& query_shape = terms.effective_queries.shape();
  const mx::Dtype compute_dtype = terms.effective_queries.dtype();
  const std::vector<mx::array> effective_queries = per_chunk(terms.effective_queries, stream);
  const std::vector<mx::array> state_transitions = per_chunk(terms.state_transitions, stream);
  const std::vector<mx::array> state_writes = per_chunk(terms.state_writes, stream);
  const int value_width = terms.state_writes.shape(4);

  std::vector<mx::array> chunk_outputs;
  chunk_outputs.reserve(effective_queries.size());
  // Chunk 0 sees an empty carried state, so its inter-chunk readout is identically zero
  // and its outgoing state is simply state_writes[0] (avoiding two matmuls against zeros).
  chunk_outputs.push_back(
      mx::zeros({query_shape[0], query_shape[1], query_shape[3], value_width}, compute_dtype, stream));
  mx::array carried_state = state_writes[0];
  for (std::size_t chunk_index = 1; chunk_index < effective_queries.size(); ++chunk_index) {
    chunk_outputs.push_back(mx::matmul(effective_queries[chunk_index], carried_state, stream));
    carried_state =
        mx::add(mx::matmul(state_transitions[chunk_index], carried_state, stream), state_writes[chunk_index], stream);
  }
  return CarriedReadout{mx::stack(chunk_outputs, 2, stream), carried_state};
}

}  // namespace

CarriedReadout SingleStateCarrier::carry(const ChunkStateTerms& terms, mx::StreamOrDevice stream) const {
  require_matching_terms(terms);
  const int batch_size = terms.state_transitions.shape(0);
  const int head_count = terms.state_transitions.shape(1);
  const int chunk_count = terms.state_transitions.shape(2);
  const int key_width = terms.state_transitions.shape(3);
  const int value_width = terms.state_writes.shape(4);
  const bool matching_floating_dtypes =
      terms.state_transitions.dtype() == terms.state_writes.dtype() &&
      mx::issubdtype(terms.state_transitions.dtype(), mx::floating);
  const bool can_use_metal = mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
                             matching_floating_dtypes && batch_size > 0 && head_count > 0 && chunk_count > 0 &&
                             key_width > 0 && key_width <= kMetalMaxStateDim && value_width > 0;
  if (can_use_metal) {
    const std::vector<mx::array> scanned_states =
        affine_matrix_scan_metal(terms.state_transitions, terms.state_writes, stream);
    const mx::array inter_chunk_output = mx::matmul(terms.effective_queries, scanned_states[0], stream);
    return CarriedReadout{inter_chunk_output, scanned_states[1]};
  }
  return carry_generic(terms, stream);
}

}  // namespace mixbench::gated_deltanet
