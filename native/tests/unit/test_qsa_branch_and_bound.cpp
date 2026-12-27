#include "mixbench/qsa_branch_and_bound.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class QsaBranchAndBound : public support::DeviceTest {};

std::vector<std::int32_t> to_host_int32_vec(const mx::array& tensor) {
  const mx::array contiguous = mx::contiguous(tensor);
  mx::eval(contiguous);
  const std::int32_t* ptr = contiguous.data<std::int32_t>();
  return std::vector<std::int32_t>(ptr, ptr + contiguous.size());
}

// Realistic multi-topic clustered key stream (simulating long-context document sections where
// consecutive 4-token averaged block_keys within a 64-block section vary smoothly, while ~12
// relevant sections align with the query's 4 heads).
mx::array make_topic_clustered_qsa_keys(int block_count, int head_dim, mx::Dtype dtype, unsigned seed,
                                        const mx::Device& device) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  constexpr int kClusterSpan = 64;
  const int cluster_count = (block_count + kClusterSpan - 1) / kClusterSpan;
  std::vector<float> cluster_centers(static_cast<std::size_t>(cluster_count * head_dim));
  for (float& val : cluster_centers) val = dist(rng);

  std::vector<float> host_keys(static_cast<std::size_t>(block_count * head_dim));
  for (int b = 0; b < block_count; ++b) {
    const int cluster_id = b / kClusterSpan;
    for (int d = 0; d < head_dim; ++d) {
      host_keys[static_cast<std::size_t>(b * head_dim + d)] =
          0.95f * cluster_centers[static_cast<std::size_t>(cluster_id * head_dim + d)] + 0.10f * dist(rng);
    }
  }
  const mx::array arr =
      mx::astype(support::to_device_array(host_keys, {block_count, head_dim}, device), dtype, device);
  mx::eval(arr);
  return arr;
}

mx::array make_aligned_qsa_queries(const mx::array& block_keys, int query_count, int head_count, mx::Dtype dtype,
                                   unsigned seed, const mx::Device& device) {
  const std::vector<float> key_host = support::to_host_floats(mx::astype(block_keys, mx::float32, device));
  const int block_count = block_keys.shape(0);
  const int head_dim = block_keys.shape(1);
  std::mt19937 rng(seed);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  std::vector<float> q_host(static_cast<std::size_t>(query_count * head_count * head_dim), 0.0f);
  for (int q = 0; q < query_count; ++q) {
    // Each of the 4 indexer heads attends to 3 distinct document sections (~768 relevant blocks >= 512 budget).
    for (int h = 0; h < head_count; ++h) {
      for (int sec = 0; sec < 3; ++sec) {
        const int target_block = (((q + 1) * 53 + h * 19 + sec * 31) * 64) % block_count;
        for (int d = 0; d < head_dim; ++d) {
          q_host[static_cast<std::size_t>((q * head_count + h) * head_dim + d)] +=
              0.4f * key_host[static_cast<std::size_t>(target_block * head_dim + d)];
        }
      }
      for (int d = 0; d < head_dim; ++d) {
        q_host[static_cast<std::size_t>((q * head_count + h) * head_dim + d)] += noise(rng);
      }
    }
  }
  const mx::array arr =
      mx::astype(support::to_device_array(q_host, {query_count, head_count, head_dim}, device), dtype, device);
  mx::eval(arr);
  return arr;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(QsaBranchAndBound);

TEST_P(QsaBranchAndBound, should_return_bit_identical_kept_blocks_to_flat_qsa_for_aabb_and_subspace_balls) {
  const mx::Device device = GetParam();
  // 8,205 blocks (= 32,820 tokens, non-multiple of 32 to test partial trailing super-blocks!)
  // with Q = 8 DFlash2 verify queries, H_idx = 4, D = 128, KEPT = 512 (exact Qwen4 parameters).
  constexpr int kBlocks = 8205;
  constexpr int kQueries = 8;
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kKept = 512;

  for (const mx::Dtype dtype : {mx::bfloat16, mx::float32}) {
    const mx::array block_keys = make_topic_clustered_qsa_keys(kBlocks, kDim, dtype, 101, device);
    const mx::array queries = make_aligned_qsa_queries(block_keys, kQueries, kHeads, dtype, 202, device);
    // Vary complete_counts across the 8 queries, including an incomplete trailing super-block (8205).
    const std::vector<std::int32_t> comp_vec = {4096, 5000, 6144, 7001, 7777, 8000, 8192, 8205};
    const mx::array comp_arr = mx::copy(mx::array(comp_vec.data(), {kQueries}, mx::int32), device);

    const std::vector<std::int32_t> flat_kept =
        to_host_int32_vec(mixbench::select_qsa_blocks_flat(queries, block_keys, comp_arr, kKept, device));

    for (const mixbench::QsaBoundKind kind :
         {mixbench::QsaBoundKind::AxisAlignedBox, mixbench::QsaBoundKind::SubspaceL2Ball}) {
      const mixbench::QsaSuperBlockIndex sb_index = mixbench::build_qsa_super_block_index(block_keys, kind, 32, device);
      const mixbench::QsaSelectionResult bnb_res =
          mixbench::select_qsa_blocks_branch_and_bound(queries, sb_index, comp_arr, kKept, device);
      const std::vector<std::int32_t> bnb_kept = to_host_int32_vec(bnb_res.kept_blocks);
      const std::vector<std::int32_t> surv = to_host_int32_vec(bnb_res.surviving_superblock_counts);

      EXPECT_EQ(bnb_kept, flat_kept) << "bound_kind=" << static_cast<int>(kind);
      // Verify strictly ascending block indices per query AND nontrivial super-block pruning.
      for (int q = 0; q < kQueries; ++q) {
        const int active_sbs = (comp_vec[static_cast<std::size_t>(q)] + 31) / 32;
        EXPECT_LT(surv[static_cast<std::size_t>(q)], active_sbs) << "q=" << q;
        for (int k = 1; k < kKept; ++k) {
          EXPECT_LT(bnb_kept[static_cast<std::size_t>(q * kKept + k - 1)],
                    bnb_kept[static_cast<std::size_t>(q * kKept + k)]);
        }
      }
    }
  }
}

TEST_P(QsaBranchAndBound, should_break_exact_score_ties_and_handle_kept_equal_to_complete_boundary) {
  const mx::Device device = GetParam();
  // All-zero / identical keys create 100% score ties (ReLU(0) == 0), testing deterministic
  // earliest-index tie-breaking and the exact crossover boundary complete_counts == kept_k.
  constexpr int kBlocks = 128;
  constexpr int kKept = 64;
  const mx::array tied_keys = mx::ones({kBlocks, 128}, mx::bfloat16, device);
  const mx::array neg_queries = mx::full({2, 4, 128}, -0.5f, mx::bfloat16, device);
  const std::vector<std::int32_t> comp_vec = {64, 128};
  const mx::array comp_arr = mx::copy(mx::array(comp_vec.data(), {2}, mx::int32), device);

  const std::vector<std::int32_t> flat_kept =
      to_host_int32_vec(mixbench::select_qsa_blocks_flat(neg_queries, tied_keys, comp_arr, kKept, device));
  const mixbench::QsaSuperBlockIndex index =
      mixbench::build_qsa_super_block_index(tied_keys, mixbench::QsaBoundKind::AxisAlignedBox, 32, device);
  const std::vector<std::int32_t> bnb_kept =
      to_host_int32_vec(mixbench::select_qsa_blocks_branch_and_bound(neg_queries, index, comp_arr, kKept, device)
                            .kept_blocks);

  EXPECT_EQ(bnb_kept, flat_kept);
  for (int q = 0; q < 2; ++q) {
    for (int k = 0; k < kKept; ++k) {
      EXPECT_EQ(bnb_kept[static_cast<std::size_t>(q * kKept + k)], k);
    }
  }
}

TEST_P(QsaBranchAndBound, should_reject_invalid_shapes_dtypes_and_out_of_range_budgets) {
  const mx::Device device = GetParam();
  const mx::array keys = mx::zeros({64, 128}, mx::float32, device);
  const mx::array queries = mx::zeros({2, 4, 128}, mx::float32, device);
  const std::vector<std::int32_t> comp_ok = {64, 64};
  const mx::array comp_arr = mx::copy(mx::array(comp_ok.data(), {2}, mx::int32), device);

  EXPECT_THROW(mixbench::build_qsa_super_block_index(keys, mixbench::QsaBoundKind::AxisAlignedBox, 16, device),
               std::invalid_argument);
  EXPECT_THROW(mixbench::select_qsa_blocks_flat(queries, keys, comp_arr, 0, device), std::invalid_argument);
  EXPECT_THROW(mixbench::select_qsa_blocks_flat(queries, keys, comp_arr, 65, device), std::invalid_argument);

  const std::vector<std::int32_t> comp_too_small = {16, 64};
  const mx::array comp_small_arr = mx::copy(mx::array(comp_too_small.data(), {2}, mx::int32), device);
  EXPECT_THROW(mixbench::select_qsa_blocks_flat(queries, keys, comp_small_arr, 32, device), std::invalid_argument);

  const mx::array bf16_queries = mx::zeros({2, 4, 128}, mx::bfloat16, device);
  EXPECT_THROW(mixbench::select_qsa_blocks_flat(bf16_queries, keys, comp_arr, 32, device), std::invalid_argument);
}
