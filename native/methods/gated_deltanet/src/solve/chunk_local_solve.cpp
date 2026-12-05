#include "mixbench/gated_deltanet/chunk_local_solve.hpp"

#include <stdexcept>

#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

// (C, C) booleans: row i >= column j (inclusive) or row i > column j (strict).
mx::array lower_triangle_mask(int chunk_length, bool include_diagonal, mx::StreamOrDevice stream) {
  const mx::array row_index = mx::reshape(mx::arange(chunk_length, stream), {chunk_length, 1}, stream);
  const mx::array column_index = mx::reshape(mx::arange(chunk_length, stream), {1, chunk_length}, stream);
  return include_diagonal ? mx::greater_equal(row_index, column_index, stream)
                          : mx::greater(row_index, column_index, stream);
}

// (..., C) -> (..., C, 1) and (..., 1, C), for row- and column-wise scaling.
mx::array as_column(const mx::array& per_position, mx::StreamOrDevice stream) {
  return mx::expand_dims(per_position, -1, stream);
}

}  // namespace

ChunkDecays chunk_decays(const mx::array& log_decay_tiles, mx::StreamOrDevice stream) {
  if (log_decay_tiles.ndim() != 4) {
    throw std::invalid_argument("chunk_decays expects (B, H, chunks, C) log decays");
  }
  const int chunk_length = log_decay_tiles.shape(3);
  const mx::array cumulative = mx::cumsum(log_decay_tiles, -1, /*reverse=*/false, /*inclusive=*/true, stream);
  // A float32 running sum of non-positive terms never increases, so g_i - g_j <= 0 holds for i >= j
  // even after rounding, and the exp below never exceeds 1.
  const mx::array pairwise_difference =
      mx::subtract(as_column(cumulative, stream), mx::expand_dims(cumulative, -2, stream), stream);
  const mx::array inclusive_mask = lower_triangle_mask(chunk_length, true, stream);
  // Masking before the exp: for i < j the difference is positive and can overflow to inf, and
  // inf * 0 in a later product would be NaN.
  const mx::array within_chunk_decays =
      mx::where(inclusive_mask,
                mx::exp(mx::where(inclusive_mask, pairwise_difference, mx::array(0.0f, pairwise_difference.dtype()),
                                  stream),
                        stream),
                mx::array(0.0f, pairwise_difference.dtype()), stream);
  const int chunk_count = log_decay_tiles.shape(2);
  const mx::array chunk_end = mx::slice(cumulative, {0, 0, 0, chunk_length - 1},
                                        {cumulative.shape(0), cumulative.shape(1), chunk_count, chunk_length}, stream);
  return ChunkDecays{within_chunk_decays, mx::exp(cumulative, stream),
                     mx::exp(mx::subtract(chunk_end, cumulative, stream), stream),
                     mx::exp(mx::squeeze(chunk_end, -1, stream), stream)};
}

ChunkLocalSolution solve_chunk_local(const mx::array& key_tiles, const mx::array& value_tiles,
                                     const mx::array& write_strength_tiles, const ChunkDecays& decays,
                                     mx::StreamOrDevice stream) {
  if (key_tiles.ndim() != 5 || value_tiles.ndim() != 5 || write_strength_tiles.ndim() != 4 ||
      write_strength_tiles.shape() != decays.decay_from_chunk_start.shape() ||
      mx::Shape(key_tiles.shape().begin(), key_tiles.shape().end() - 1) != write_strength_tiles.shape() ||
      mx::Shape(value_tiles.shape().begin(), value_tiles.shape().end() - 1) != write_strength_tiles.shape()) {
    throw std::invalid_argument("solve_chunk_local expects (B, H, n, C, d) keys and values with (B, H, n, C) gates");
  }
  const int chunk_length = key_tiles.shape(3);
  const mx::array key_overlaps = mx::matmul(key_tiles, mx::swapaxes(key_tiles, -1, -2, stream), stream);
  const mx::array write_scaled = mx::multiply(as_column(write_strength_tiles, stream),
                                              mx::multiply(decays.within_chunk_decays, key_overlaps, stream), stream);
  const mx::array strictly_lower = mx::where(lower_triangle_mask(chunk_length, false, stream), write_scaled,
                                             mx::array(0.0f, write_scaled.dtype()), stream);
  const mx::array identity = mx::eye(chunk_length, key_tiles.dtype(), stream);
  const mx::array solve_matrix = invert_unit_lower_triangular(mx::add(identity, strictly_lower, stream), stream);
  const mx::array pseudo_values =
      mx::matmul(solve_matrix, mx::multiply(as_column(write_strength_tiles, stream), value_tiles, stream), stream);
  const mx::array key_weights = mx::multiply(write_strength_tiles, decays.decay_from_chunk_start, stream);
  const mx::array state_corrections =
      mx::matmul(solve_matrix, mx::multiply(as_column(key_weights, stream), key_tiles, stream), stream);
  return ChunkLocalSolution{pseudo_values, state_corrections, solve_matrix};
}

}  // namespace mixbench::gated_deltanet
