#pragma once

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// Inverse of a batch of unit lower-triangular matrices (..., n, n).
//
// On Metal GPU for 2 <= n <= 64, runs a stack-free blocked matrix-unit kernel (#45, arXiv:2605.21325):
//   1. Parallel 8x8 diagonal block inversion across all 32/64 threads in explicit scalar registers
//      (t0..t7, zero stack alloca instructions, zero warp divergence).
//   2. Block-causal simdgroup_float8x8 hardware matrix merges (8 -> 16 -> 32 -> 64) in threadgroup
//      SRAM, skipping zero upper-triangular tiles to preserve strict row-causal bit-identity.
// Includes an analytical custom_vjp (-tril(X^T dX X^T, -1)).
// On CPU or for n == 1 or n > 64, falls back to recursive power-of-two block inversion.
mlx::core::array invert_unit_lower_triangular(const mlx::core::array& unit_lower,
                                              mlx::core::StreamOrDevice stream = {});

// Legacy 63-barrier row-by-row forward-substitution Metal kernel retained strictly for A-B-A
// throughput benchmarking against the blocked simdgroup_float8x8 solver (#45).
mlx::core::array invert_unit_lower_triangular_row_sweep_metal(const mlx::core::array& unit_lower,
                                                              mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench::gated_deltanet
