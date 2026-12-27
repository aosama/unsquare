#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/fft_length.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr int kMetalMaxUnitLowerSize = 64;

mx::array trailing_block(const mx::array& matrices, int row_start, int row_stop, int column_start, int column_stop,
                         mx::StreamOrDevice stream) {
  mx::Shape starts(matrices.ndim(), 0);
  mx::Shape stops = matrices.shape();
  starts[matrices.ndim() - 2] = row_start;
  stops[matrices.ndim() - 2] = row_stop;
  starts[matrices.ndim() - 1] = column_start;
  stops[matrices.ndim() - 1] = column_stop;
  return mx::slice(matrices, starts, stops, stream);
}

mx::array leading_entry(const mx::array& stacked, int entry_index, mx::StreamOrDevice stream) {
  mx::Shape starts(stacked.ndim(), 0);
  mx::Shape stops = stacked.shape();
  starts[0] = entry_index;
  stops[0] = entry_index + 1;
  return mx::squeeze(mx::slice(stacked, starts, stops, stream), 0, stream);
}

mx::array invert_power_of_two(const mx::array& unit_lower, int size, mx::StreamOrDevice stream) {
  if (size == 1) {
    return mx::ones_like(unit_lower, stream);
  }
  const int half = size / 2;
  const mx::array upper_left = trailing_block(unit_lower, 0, half, 0, half, stream);
  const mx::array lower_left = trailing_block(unit_lower, half, size, 0, half, stream);
  const mx::array lower_right = trailing_block(unit_lower, half, size, half, size, stream);
  const mx::array inverted_halves = invert_power_of_two(mx::stack({upper_left, lower_right}, 0, stream), half, stream);
  const mx::array upper_left_inverse = leading_entry(inverted_halves, 0, stream);
  const mx::array lower_right_inverse = leading_entry(inverted_halves, 1, stream);
  const mx::array coupling_inverse = mx::negative(
      mx::matmul(mx::matmul(lower_right_inverse, lower_left, stream), upper_left_inverse, stream), stream);
  const mx::array top_rows =
      mx::concatenate({upper_left_inverse, mx::zeros_like(upper_left_inverse, stream)}, -1, stream);
  const mx::array bottom_rows = mx::concatenate({coupling_inverse, lower_right_inverse}, -1, stream);
  return mx::concatenate({top_rows, bottom_rows}, -2, stream);
}

// Shared MSL helper: solves all 8x8 diagonal blocks in parallel across threads (1 column per lane)
// using 8 explicit scalar registers (t0..t7) so Metal Clang emits zero stack alloca instructions.
constexpr const char* kBlockedTriangularMetalHeader = R"METAL(
#include <metal_simdgroup_matrix>

inline float clean_neg_zero(float val) {
  return (val == 0.0f) ? 0.0f : -val;
}

inline void invert_diagonal_8x8_column(threadgroup float* work_mat, uint stride, uint tid) {
  const uint block_base = (tid >> 3u) * 8u;
  const uint local_col = tid & 7u;
  const uint col = block_base + local_col;

  const float t0 = (local_col == 0u) ? 1.0f : 0.0f;

  const uint r1 = (block_base + 1u) * stride + block_base;
  const float d1 = work_mat[r1 + 0u] * t0;
  const float t1 = (local_col == 1u) ? 1.0f : clean_neg_zero(d1);

  const uint r2 = (block_base + 2u) * stride + block_base;
  const float d2 = metal::fma(work_mat[r2 + 0u], t0, work_mat[r2 + 1u] * t1);
  const float t2 = (local_col == 2u) ? 1.0f : clean_neg_zero(d2);

  const uint r3 = (block_base + 3u) * stride + block_base;
  const float d3 = metal::fma(work_mat[r3 + 0u], t0,
                   metal::fma(work_mat[r3 + 1u], t1, work_mat[r3 + 2u] * t2));
  const float t3 = (local_col == 3u) ? 1.0f : clean_neg_zero(d3);

  const uint r4 = (block_base + 4u) * stride + block_base;
  const float d4 = metal::fma(work_mat[r4 + 0u], t0,
                   metal::fma(work_mat[r4 + 1u], t1,
                   metal::fma(work_mat[r4 + 2u], t2, work_mat[r4 + 3u] * t3)));
  const float t4 = (local_col == 4u) ? 1.0f : clean_neg_zero(d4);

  const uint r5 = (block_base + 5u) * stride + block_base;
  const float d5 = metal::fma(work_mat[r5 + 0u], t0,
                   metal::fma(work_mat[r5 + 1u], t1,
                   metal::fma(work_mat[r5 + 2u], t2,
                   metal::fma(work_mat[r5 + 3u], t3, work_mat[r5 + 4u] * t4))));
  const float t5 = (local_col == 5u) ? 1.0f : clean_neg_zero(d5);

  const uint r6 = (block_base + 6u) * stride + block_base;
  const float d6 = metal::fma(work_mat[r6 + 0u], t0,
                   metal::fma(work_mat[r6 + 1u], t1,
                   metal::fma(work_mat[r6 + 2u], t2,
                   metal::fma(work_mat[r6 + 3u], t3,
                   metal::fma(work_mat[r6 + 4u], t4, work_mat[r6 + 5u] * t5)))));
  const float t6 = (local_col == 6u) ? 1.0f : clean_neg_zero(d6);

  const uint r7 = (block_base + 7u) * stride + block_base;
  const float d7 = metal::fma(work_mat[r7 + 0u], t0,
                   metal::fma(work_mat[r7 + 1u], t1,
                   metal::fma(work_mat[r7 + 2u], t2,
                   metal::fma(work_mat[r7 + 3u], t3,
                   metal::fma(work_mat[r7 + 4u], t4,
                   metal::fma(work_mat[r7 + 5u], t5, work_mat[r7 + 6u] * t6))))));
  const float t7 = (local_col == 7u) ? 1.0f : clean_neg_zero(d7);

  simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  work_mat[(block_base + 0u) * stride + col] = t0;
  work_mat[(block_base + 1u) * stride + col] = t1;
  work_mat[(block_base + 2u) * stride + col] = t2;
  work_mat[(block_base + 3u) * stride + col] = t3;
  work_mat[(block_base + 4u) * stride + col] = t4;
  work_mat[(block_base + 5u) * stride + col] = t5;
  work_mat[(block_base + 6u) * stride + col] = t6;
  work_mat[(block_base + 7u) * stride + col] = t7;
}

inline void negate_8x8_tile_in_place(threadgroup float* tile_ptr, uint stride, uint lane) {
  const uint r0 = lane >> 3u;
  const uint c0 = lane & 7u;
  const float v0 = tile_ptr[r0 * stride + c0];
  const float v1 = tile_ptr[(r0 + 4u) * stride + c0];
  tile_ptr[r0 * stride + c0] = clean_neg_zero(v0);
  tile_ptr[(r0 + 4u) * stride + c0] = clean_neg_zero(v1);
}

// Merges two adjacent 8x8 diagonal inverses into a 16x16 inverse:
// T_{bot, top} = -T_{bot, bot} @ (A_{bot, top} @ T_{top, top}).
inline void merge_8_to_16_pair(threadgroup float* work_mat, uint stride, uint pair_base, uint lane) {
  const uint top = pair_base;
  const uint bot = pair_base + 8u;
  metal::simdgroup_float8x8 mat_t_top, mat_a_off, mat_t_bot, mat_mid, mat_res;
  metal::simdgroup_load(mat_t_top, work_mat + top * stride + top, stride);
  metal::simdgroup_load(mat_a_off, work_mat + bot * stride + top, stride);
  metal::simdgroup_load(mat_t_bot, work_mat + bot * stride + bot, stride);
  metal::simdgroup_multiply(mat_mid, mat_a_off, mat_t_top);
  metal::simdgroup_multiply(mat_res, mat_t_bot, mat_mid);
  metal::simdgroup_store(mat_res, work_mat + bot * stride + top, stride);
  simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  negate_8x8_tile_in_place(work_mat + bot * stride + top, stride, lane);
}

// Merges two adjacent 16x16 diagonal inverses into a 32x32 inverse using block-triangular
// bounds (k >= col_tile for A @ T_top; k <= row_tile for T_bot @ M) to halve matrix ops
// and guarantee strict causal isolation across 8x8 tile rows.
inline void merge_16_to_32_pair(threadgroup float* work_mat, uint stride,
                                threadgroup float* scratch_16x16, uint pair_base, uint lane) {
  const uint top = pair_base;
  const uint bot = pair_base + 16u;
  for (uint r_tile = 0u; r_tile < 2u; ++r_tile) {
    for (uint c_tile = 0u; c_tile < 2u; ++c_tile) {
      metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint k_tile = c_tile; k_tile < 2u; ++k_tile) {
        metal::simdgroup_float8x8 a_blk, t_top_blk;
        metal::simdgroup_load(a_blk, work_mat + (bot + r_tile * 8u) * stride + (top + k_tile * 8u), stride);
        metal::simdgroup_load(t_top_blk, work_mat + (top + k_tile * 8u) * stride + (top + c_tile * 8u), stride);
        metal::simdgroup_multiply_accumulate(acc, a_blk, t_top_blk, acc);
      }
      metal::simdgroup_store(acc, scratch_16x16 + (r_tile * 8u) * 16u + (c_tile * 8u), 16u);
    }
  }
  simdgroup_barrier(metal::mem_flags::mem_threadgroup);

  for (uint r_tile = 0u; r_tile < 2u; ++r_tile) {
    for (uint c_tile = 0u; c_tile < 2u; ++c_tile) {
      metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint k_tile = 0u; k_tile <= r_tile; ++k_tile) {
        metal::simdgroup_float8x8 t_bot_blk, m_blk;
        metal::simdgroup_load(t_bot_blk, work_mat + (bot + r_tile * 8u) * stride + (bot + k_tile * 8u), stride);
        metal::simdgroup_load(m_blk, scratch_16x16 + (k_tile * 8u) * 16u + (c_tile * 8u), 16u);
        metal::simdgroup_multiply_accumulate(acc, t_bot_blk, m_blk, acc);
      }
      threadgroup float* dst = work_mat + (bot + r_tile * 8u) * stride + (top + c_tile * 8u);
      metal::simdgroup_store(acc, dst, stride);
      simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      negate_8x8_tile_in_place(dst, stride, lane);
    }
  }
}
)METAL";

// Single-simdgroup (32 threads) stack-free blocked solver for 2 <= size <= 32 (5 KiB SRAM total).
const mx::fast::CustomKernelFunction& blocked_unit_lower_32_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_invert_unit_lower_blocked_32",
      {"unit_lower"},
      {"inverse"},
      R"METAL(
        const ulong matrix_index = ulong(threadgroup_position_in_grid.x);
        const uint lane = thread_position_in_threadgroup.x;
        const uint size = uint(unit_lower_shape[1]);
        const ulong size_u64 = ulong(size);
        device const T* matrix_in = unit_lower + matrix_index * size_u64 * size_u64;
        device T* matrix_out = inverse + matrix_index * size_u64 * size_u64;

        threadgroup float work_mat[32 * 32];
        threadgroup float scratch_16x16[16 * 16];

        for (uint row = 0u; row < 32u; ++row) {
          float val = 0.0f;
          if (row < size && lane < row) {
            val = float(matrix_in[row * size + lane]);
          }
          work_mat[row * 32u + lane] = val;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        invert_diagonal_8x8_column(work_mat, 32u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        merge_8_to_16_pair(work_mat, 32u, 0u, lane);
        merge_8_to_16_pair(work_mat, 32u, 16u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        merge_16_to_32_pair(work_mat, 32u, scratch_16x16, 0u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < size) {
          for (uint row = 0u; row < size; ++row) {
            matrix_out[row * size + lane] = T((lane > row) ? 0.0f : work_mat[row * 32u + lane]);
          }
        }
      )METAL",
      kBlockedTriangularMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Dual-simdgroup (64 threads) stack-free blocked solver for 33 <= size <= 64 (20 KiB SRAM total).
const mx::fast::CustomKernelFunction& blocked_unit_lower_64_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_invert_unit_lower_blocked_64",
      {"unit_lower"},
      {"inverse"},
      R"METAL(
        const ulong matrix_index = ulong(threadgroup_position_in_grid.x);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5u;
        const uint size = uint(unit_lower_shape[1]);
        const ulong size_u64 = ulong(size);
        device const T* matrix_in = unit_lower + matrix_index * size_u64 * size_u64;
        device T* matrix_out = inverse + matrix_index * size_u64 * size_u64;

        threadgroup float work_mat[64 * 64];
        threadgroup float scratch_32x32[32 * 32];

        for (uint row = 0u; row < 64u; ++row) {
          float val = 0.0f;
          if (row < size && tid < row) {
            val = float(matrix_in[row * size + tid]);
          }
          work_mat[row * 64u + tid] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        invert_diagonal_8x8_column(work_mat, 64u, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Both simdgroups work concurrently: sg 0 handles top 32x32, sg 1 handles bottom 32x32.
        const uint half_base = sg * 32u;
        merge_8_to_16_pair(work_mat, 64u, half_base, lane);
        merge_8_to_16_pair(work_mat, 64u, half_base + 16u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        merge_16_to_32_pair(work_mat, 64u, scratch_32x32 + sg * 256u, half_base, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Final 32 -> 64 merge: M_{32x32} = A_{32..63, 0..31} @ T_{0..31, 0..31}, split across sg 0 and sg 1.
        for (uint local_r = 0u; local_r < 2u; ++local_r) {
          const uint r_tile = sg * 2u + local_r;
          for (uint c_tile = 0u; c_tile < 4u; ++c_tile) {
            metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k_tile = c_tile; k_tile < 4u; ++k_tile) {
              metal::simdgroup_float8x8 a_blk, t_top_blk;
              metal::simdgroup_load(a_blk, work_mat + (32u + r_tile * 8u) * 64u + (k_tile * 8u), 64u);
              metal::simdgroup_load(t_top_blk, work_mat + (k_tile * 8u) * 64u + (c_tile * 8u), 64u);
              metal::simdgroup_multiply_accumulate(acc, a_blk, t_top_blk, acc);
            }
            metal::simdgroup_store(acc, scratch_32x32 + (r_tile * 8u) * 32u + (c_tile * 8u), 32u);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // T_{32..63, 0..31} = -T_{32..63, 32..63} @ M_{32x32}, summing only k_tile <= r_tile.
        for (uint local_r = 0u; local_r < 2u; ++local_r) {
          const uint r_tile = sg * 2u + local_r;
          for (uint c_tile = 0u; c_tile < 4u; ++c_tile) {
            metal::simdgroup_float8x8 acc = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k_tile = 0u; k_tile <= r_tile; ++k_tile) {
              metal::simdgroup_float8x8 t_bot_blk, m_blk;
              metal::simdgroup_load(t_bot_blk, work_mat + (32u + r_tile * 8u) * 64u + (32u + k_tile * 8u), 64u);
              metal::simdgroup_load(m_blk, scratch_32x32 + (k_tile * 8u) * 32u + (c_tile * 8u), 32u);
              metal::simdgroup_multiply_accumulate(acc, t_bot_blk, m_blk, acc);
            }
            threadgroup float* dst = work_mat + (32u + r_tile * 8u) * 64u + (c_tile * 8u);
            metal::simdgroup_store(acc, dst, 64u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            negate_8x8_tile_in_place(dst, 64u, lane);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < size) {
          for (uint row = 0u; row < size; ++row) {
            matrix_out[row * size + tid] = T((tid > row) ? 0.0f : work_mat[row * 64u + tid]);
          }
        }
      )METAL",
      kBlockedTriangularMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Legacy 63-barrier row-parallel forward substitution retained for A-B-A benchmarking (#45).
const mx::fast::CustomKernelFunction& legacy_row_sweep_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_invert_unit_lower_row_sweep",
      {"unit_lower"},
      {"inverse"},
      R"METAL(
        ulong matrix_index = ulong(threadgroup_position_in_grid.x);
        uint col = thread_position_in_threadgroup.x;
        uint size = uint(unit_lower_shape[1]);
        ulong size_u64 = ulong(size);
        ulong matrix_offset = matrix_index * size_u64 * size_u64;
        device const T* matrix_in = unit_lower + matrix_offset;
        device T* matrix_out = inverse + matrix_offset;

        threadgroup float current_row[2][64];

        if (col < size) {
          matrix_out[col] = T((col == 0u) ? 1.0f : 0.0f);
        }

        for (uint row = 1u; row < size; ++row) {
          uint slot = row & 1u;
          if (col < row) {
            current_row[slot][col] = float(matrix_in[row * size + col]);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (col < size) {
            float inv_entry = 0.0f;
            if (col == row) {
              inv_entry = 1.0f;
            } else if (col < row) {
              float dot_product = 0.0f;
              for (uint inner = col; inner < row; ++inner) {
                dot_product = fma(current_row[slot][inner], float(matrix_out[inner * size + col]), dot_product);
              }
              inv_entry = (dot_product == 0.0f) ? 0.0f : -dot_product;
            }
            matrix_out[row * size + col] = T(inv_entry);
          }
        }
      )METAL",
      "",
      /*ensure_row_contiguous=*/true);
  return kernel;
}

std::int64_t leading_matrix_count(const mx::Shape& shape) {
  std::int64_t matrix_count = 1;
  for (std::size_t axis = 0; axis + 2 < shape.size(); ++axis) {
    matrix_count *= shape[axis];
  }
  return matrix_count;
}

mx::array dispatch_unit_lower_metal(const mx::array& unit_lower, const mx::fast::CustomKernelFunction& kernel_32,
                                    const mx::fast::CustomKernelFunction& kernel_64, mx::StreamOrDevice stream) {
  const int size = unit_lower.shape(-1);
  const int matrix_count = static_cast<int>(leading_matrix_count(unit_lower.shape()));
  const int threads_per_group = size <= 32 ? 32 : 64;
  const mx::fast::CustomKernelFunction& chosen_kernel = (size <= 32) ? kernel_32 : kernel_64;
  const mx::array batched_unit_lower = mx::reshape(unit_lower, {matrix_count, size, size}, stream);
  const std::vector<mx::array> inverse_outputs = chosen_kernel(
      {batched_unit_lower},
      {{matrix_count, size, size}},
      {unit_lower.dtype()},
      {matrix_count * threads_per_group, 1, 1},
      {threads_per_group, 1, 1},
      {{"T", unit_lower.dtype()}},
      std::nullopt,
      false,
      stream);
  return mx::reshape(inverse_outputs[0], unit_lower.shape(), stream);
}

mx::array invert_unit_lower_metal_forward(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  return dispatch_unit_lower_metal(unit_lower, blocked_unit_lower_32_metal_kernel(),
                                   blocked_unit_lower_64_metal_kernel(), stream);
}

// Analytical VJP for X = M^-1: dL/dM = -strict_lower(X^T @ dL/dX @ X^T).
mx::array invert_unit_lower_metal_with_vjp(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  auto forward = [stream](const std::vector<mx::array>& inputs) -> std::vector<mx::array> {
    return {invert_unit_lower_metal_forward(inputs[0], stream)};
  };
  auto backward = [stream](const std::vector<mx::array>&, const std::vector<mx::array>& cotangents,
                           const std::vector<mx::array>& outputs) -> std::vector<mx::array> {
    const mx::array inverse_transposed = mx::swapaxes(outputs[0], -1, -2, stream);
    const mx::array full_gradient = mx::negative(
        mx::matmul(mx::matmul(inverse_transposed, cotangents[0], stream), inverse_transposed, stream), stream);
    return {mx::tril(full_gradient, -1, stream)};
  };
  return mx::custom_vjp(forward, backward)({unit_lower})[0];
}

mx::array invert_unit_lower_generic(const mx::array& unit_lower, int size, mx::StreamOrDevice stream) {
  const int padded_size = next_power_of_two(size);
  if (padded_size == size) {
    return invert_power_of_two(unit_lower, size, stream);
  }
  const int padding = padded_size - size;
  const int rank = unit_lower.ndim();
  const mx::array padded =
      mx::pad(unit_lower, {rank - 2, rank - 1}, {0, 0}, {padding, padding}, mx::array(0.0f), "constant", stream);
  return trailing_block(invert_power_of_two(padded, padded_size, stream), 0, size, 0, size, stream);
}

void validate_unit_lower_input(const mx::array& unit_lower) {
  if (unit_lower.ndim() < 2 || unit_lower.shape(-1) != unit_lower.shape(-2) || unit_lower.shape(-1) < 1) {
    throw std::invalid_argument("invert_unit_lower_triangular expects non-empty (..., n, n) matrices");
  }
}

bool can_dispatch_metal_unit_lower(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  const int size = unit_lower.shape(-1);
  const std::int64_t matrix_count = leading_matrix_count(unit_lower.shape());
  const int threads_per_group = size <= 32 ? 32 : 64;
  const bool grid_fits_int =
      matrix_count > 0 && matrix_count <= std::numeric_limits<int>::max() / threads_per_group;
  return mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
         size >= 2 && size <= kMetalMaxUnitLowerSize && grid_fits_int;
}

}  // namespace

mx::array invert_unit_lower_triangular(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  validate_unit_lower_input(unit_lower);
  if (can_dispatch_metal_unit_lower(unit_lower, stream)) {
    return invert_unit_lower_metal_with_vjp(unit_lower, stream);
  }
  return invert_unit_lower_generic(unit_lower, unit_lower.shape(-1), stream);
}

mx::array invert_unit_lower_triangular_row_sweep_metal(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  validate_unit_lower_input(unit_lower);
  if (can_dispatch_metal_unit_lower(unit_lower, stream)) {
    return dispatch_unit_lower_metal(unit_lower, legacy_row_sweep_metal_kernel(), legacy_row_sweep_metal_kernel(),
                                     stream);
  }
  return invert_unit_lower_generic(unit_lower, unit_lower.shape(-1), stream);
}

}  // namespace mixbench::gated_deltanet
