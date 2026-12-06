#pragma once

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// Inverse of a batch of unit lower-triangular matrices (..., n, n).
//
// On Metal GPU for 2 <= n <= 64, runs a fused row-parallel forward-substitution Metal kernel
// with an analytical custom_vjp (-tril(X^T dX X^T, -1)), avoiding recursive intermediate storage.
// On CPU or for n == 1 or n > 64, falls back to recursive block inversion:
//
//   [[T11, 0], [T21, T22]]^-1 = [[T11^-1, 0], [-T22^-1 T21 T11^-1, T22^-1]]
//
// Both paths avoid Neumann doubling (which cancels catastrophically in float32 on near-duplicate
// keys) and MLX's CPU-only linalg::inv.
//
// The diagonal is taken to be exactly 1 and is not read; callers pass I + (strictly lower part).
// Entry (i, j) depends only on rows <= i of the input (the upper entries are exact zeros), so a
// change in a later row cannot move an earlier row of the inverse, not even by rounding.
// Throws std::invalid_argument for rank < 2, empty (n == 0), or non-square trailing matrices.
mlx::core::array invert_unit_lower_triangular(const mlx::core::array& unit_lower,
                                              mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
