#pragma once

#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Upper-bound geometry for exact convex branch-and-bound pruning of Qwen Sparse Attention (QSA)
// ReLU-sum block indexers (#46):
//   S(q, k_b) = (1 / sqrt(D)) * sum_{h=0}^{H_idx - 1} ReLU(q_h . k_b).
enum class QsaBoundKind {
  // Option A: Per-coordinate [k_min, k_max] interval bound exploiting IEEE-754 FMA monotonicity
  // for 0-ULP provable soundness without any epsilon margin.
  AxisAlignedBox,
  // Option B: Centroid + single Euclidean L2 ball radius rho_g = max_{b in G} ||k_b - mu_g||_2
  // (0.1% metadata overhead; avoids paying extreme-value tail slack independently per coordinate).
  SubspaceL2Ball,
};

// Precomputed incremental super-block summary over groups of superblock_size (default 32) block keys.
struct QsaSuperBlockIndex {
  QsaBoundKind bound_kind = QsaBoundKind::AxisAlignedBox;
  int superblock_size = 32;
  int block_count = 0;
  int superblock_count = 0;
  int head_dim = 0;
  mlx::core::array block_keys;       // [B, D], bfloat16 or float32
  mlx::core::array centroids;        // [G, D], float32 (for Jensen lower bound & ball center)
  mlx::core::array box_min;          // [G, D], float32 (populated when AxisAlignedBox)
  mlx::core::array box_max;          // [G, D], float32 (populated when AxisAlignedBox)
  mlx::core::array subspace_radii;   // [G], float32 single Euclidean L2 ball radius (SubspaceL2Ball)
};

struct QsaSelectionResult {
  mlx::core::array kept_blocks;      // [Q, kept_block_count], int32 in strictly ascending index order
  mlx::core::array surviving_superblock_counts; // [Q], int32 diagnostic count of non-pruned super-blocks
};

// Builds the super-block summary index over completed QSA block_keys [B, D].
// Throws std::invalid_argument on empty/non-2D block_keys, unsupported dtype, or superblock_size != 32.
QsaSuperBlockIndex build_qsa_super_block_index(
    const mlx::core::array& block_keys,
    QsaBoundKind bound_kind = QsaBoundKind::AxisAlignedBox,
    int superblock_size = 32,
    mlx::core::StreamOrDevice stream = {});

// Baseline flat QSA block scoring + exact top-K selection (ordered ascending by block index,
// breaking equal-score ties toward smaller block indices).
// Requires complete_block_counts[q] >= kept_block_count for every query row q.
mlx::core::array select_qsa_blocks_flat(
    const mlx::core::array& queries,               // [Q, H_idx, D], bfloat16 or float32
    const mlx::core::array& block_keys,            // [B, D], same dtype as queries
    const mlx::core::array& complete_block_counts, // [Q], int32
    int kept_block_count,
    mlx::core::StreamOrDevice stream = {});

// Exact convex branch-and-bound QSA top-K selector (#46): prunes super-blocks whose provable upper
// bound falls strictly below the exact K-th score floor derived from top-Jensen-centroid seed blocks,
// guaranteeing 100% bit-identical kept_blocks to select_qsa_blocks_flat.
QsaSelectionResult select_qsa_blocks_branch_and_bound(
    const mlx::core::array& queries,               // [Q, H_idx, D]
    const QsaSuperBlockIndex& index,
    const mlx::core::array& complete_block_counts, // [Q], int32
    int kept_block_count,
    mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
