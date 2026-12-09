#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "mixbench/fft_length.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr int kMetalMaxUnitLowerSize = 64;

// The (rows, columns) block of every matrix of a (..., n, n) batch.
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

// size is a power of two. The two diagonal halves are stacked on a new leading axis so each
// recursion level is one batched call, whatever the depth.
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

// Fused row-parallel forward substitution for sizes <= 64.
// Each thread owns one column of the inverse and only ever reads its own earlier entries,
// so only a double-buffered active input row (512 bytes) sits in threadgroup memory — keeping
// GPU occupancy high while cutting threadgroup barriers to one per row.
const mx::fast::CustomKernelFunction& unit_lower_inverse_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_invert_unit_lower",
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

mx::array invert_unit_lower_metal_forward(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  const int size = unit_lower.shape(-1);
  const int matrix_count = static_cast<int>(leading_matrix_count(unit_lower.shape()));
  const int threads_per_group = size <= 32 ? 32 : 64;
  const mx::array batched_unit_lower = mx::reshape(unit_lower, {matrix_count, size, size}, stream);
  const std::vector<mx::array> inverse_outputs = unit_lower_inverse_metal_kernel()(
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

// Analytical VJP for X = M^-1: dL/dM = -strict_lower(X^T @ dL/dX @ X^T).
// Masking to strictly lower entries matches the forward contract where diagonal=1 and upper=0 are fixed.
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
  // Identity padding keeps the padded matrix block diagonal, diag(T, I), whose inverse is
  // diag(T^-1, I): the leading block is exactly the inverse asked for. The padded diagonal is
  // never read, so zero padding is enough.
  const int padding = padded_size - size;
  const int rank = unit_lower.ndim();
  const mx::array padded =
      mx::pad(unit_lower, {rank - 2, rank - 1}, {0, 0}, {padding, padding}, mx::array(0.0f), "constant", stream);
  return trailing_block(invert_power_of_two(padded, padded_size, stream), 0, size, 0, size, stream);
}

}  // namespace

mx::array invert_unit_lower_triangular(const mx::array& unit_lower, mx::StreamOrDevice stream) {
  if (unit_lower.ndim() < 2 || unit_lower.shape(-1) != unit_lower.shape(-2) || unit_lower.shape(-1) < 1) {
    throw std::invalid_argument("invert_unit_lower_triangular expects non-empty (..., n, n) matrices");
  }
  const int size = unit_lower.shape(-1);
  const std::int64_t matrix_count = leading_matrix_count(unit_lower.shape());
  const int threads_per_group = size <= 32 ? 32 : 64;
  const bool grid_fits_int =
      matrix_count > 0 && matrix_count <= std::numeric_limits<int>::max() / threads_per_group;
  const bool can_use_metal = mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
                             size >= 2 && size <= kMetalMaxUnitLowerSize && grid_fits_int;
  if (can_use_metal) {
    return invert_unit_lower_metal_with_vjp(unit_lower, stream);
  }
  return invert_unit_lower_generic(unit_lower, size, stream);
}

}  // namespace mixbench::gated_deltanet
