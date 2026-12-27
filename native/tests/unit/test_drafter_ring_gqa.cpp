#include "mixbench/drafter_ring_gqa.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class DrafterRingGqa : public support::DeviceTest {};

mx::array random_drafter_tensor(int rows, int heads, int dim, mx::Dtype dtype, unsigned seed,
                                const mx::Device& device) {
  const std::vector<float> host =
      support::random_float_values(static_cast<std::size_t>(rows * heads * dim), seed);
  const mx::array tensor =
      mx::astype(support::to_device_array(host, {rows, heads, dim}, device), dtype, device);
  mx::eval(tensor);
  return tensor;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DrafterRingGqa);

TEST_P(DrafterRingGqa, should_match_concat_masked_baseline_across_warmup_and_multiple_ring_wrap_arounds) {
  const mx::Device device = GetParam();
  // Exact DFlash2 head geometry (H_q=16, H_kv=2 -> 8:1 GQA, D=256, Q=8) with window_capacity=23
  // so multi-step appends cross the wrap-around boundary repeatedly (0 -> 5 -> 19 -> 23 -> 23...).
  constexpr int kWindowCap = 23;
  constexpr int kQHeads = 16;
  constexpr int kKvHeads = 2;
  constexpr int kDim = 256;
  constexpr int kBlockRows = 8;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

  for (const mx::Dtype dtype : {mx::float32, mx::bfloat16}) {
    for (const bool block_is_causal : {false, true}) {
      mixbench::DrafterRingGqaCache ring_cache(kWindowCap, kQHeads, kKvHeads, kDim, dtype, device);
      mixbench::DrafterConcatMaskedBaseline baseline(kWindowCap, kQHeads, kKvHeads, kDim, dtype, device);

      // Round 0: empty context ring (filled_count == 0).
      {
        const mx::array bq = random_drafter_tensor(kBlockRows, kQHeads, kDim, dtype, 11, device);
        const mx::array bk = random_drafter_tensor(kBlockRows, kKvHeads, kDim, dtype, 12, device);
        const mx::array bv = random_drafter_tensor(kBlockRows, kKvHeads, kDim, dtype, 13, device);
        const mx::array ring_out = ring_cache.attend_draft_block(bq, bk, bv, block_is_causal, scale);
        const mx::array base_out = baseline.attend_draft_block(bq, bk, bv, block_is_causal, scale);
        const double tol = (dtype == mx::bfloat16) ? 2e-2 : 1e-4;
        EXPECT_TRUE(support::is_close(
            support::to_host_floats(mx::astype(ring_out, mx::float32, device)),
            support::widen_to_double(support::to_host_floats(mx::astype(base_out, mx::float32, device))), tol, tol));
      }

      // Subsequent rounds: append variable accepted lengths (5, 14, 7 wraps!, 8 wraps again, 30 > capacity!).
      const std::vector<int> append_lengths = {5, 14, 7, 8, 30, 4};
      for (std::size_t round_idx = 0; round_idx < append_lengths.size(); ++round_idx) {
        const int append_len = append_lengths[round_idx];
        const unsigned rseed = 100 + static_cast<unsigned>(round_idx * 31);
        const mx::array ctx_k = random_drafter_tensor(append_len, kKvHeads, kDim, dtype, rseed, device);
        const mx::array ctx_v = random_drafter_tensor(append_len, kKvHeads, kDim, dtype, rseed + 1, device);
        ring_cache.append_committed_context(ctx_k, ctx_v);
        baseline.append_committed_context(ctx_k, ctx_v);

        const mx::array bq = random_drafter_tensor(kBlockRows, kQHeads, kDim, dtype, rseed + 2, device);
        const mx::array bk = random_drafter_tensor(kBlockRows, kKvHeads, kDim, dtype, rseed + 3, device);
        const mx::array bv = random_drafter_tensor(kBlockRows, kKvHeads, kDim, dtype, rseed + 4, device);

        const mx::array ring_out = ring_cache.attend_draft_block(bq, bk, bv, block_is_causal, scale);
        const mx::array base_out = baseline.attend_draft_block(bq, bk, bv, block_is_causal, scale);
        const double tol = (dtype == mx::bfloat16) ? 2e-2 : 1e-4;
        EXPECT_TRUE(support::is_close(
            support::to_host_floats(mx::astype(ring_out, mx::float32, device)),
            support::widen_to_double(support::to_host_floats(mx::astype(base_out, mx::float32, device))), tol, tol))
            << "round=" << round_idx << " causal=" << block_is_causal;
      }
      EXPECT_EQ(ring_cache.filled_count(), kWindowCap);
      EXPECT_EQ(ring_cache.total_committed(), 68);
    }
  }
}

TEST_P(DrafterRingGqa, should_reject_invalid_capacities_head_ratios_and_mismatched_shapes) {
  const mx::Device device = GetParam();
  EXPECT_THROW(mixbench::DrafterRingGqaCache(0, 16, 2, 256, mx::bfloat16, device), std::invalid_argument);
  EXPECT_THROW(mixbench::DrafterRingGqaCache(16, 15, 2, 256, mx::bfloat16, device), std::invalid_argument);
  EXPECT_THROW(mixbench::DrafterRingGqaCache(16, 16, 2, 256, mx::int32, device), std::invalid_argument);

  mixbench::DrafterRingGqaCache cache(16, 16, 2, 256, mx::bfloat16, device);
  const mx::array bad_ctx_k = mx::zeros({4, 4, 256}, mx::bfloat16, device);
  const mx::array ok_ctx_v = mx::zeros({4, 2, 256}, mx::bfloat16, device);
  EXPECT_THROW(cache.append_committed_context(bad_ctx_k, ok_ctx_v), std::invalid_argument);

  const mx::array bad_q = mx::zeros({8, 16, 128}, mx::bfloat16, device);
  const mx::array ok_bk = mx::zeros({8, 2, 256}, mx::bfloat16, device);
  EXPECT_THROW((void)cache.attend_draft_block(bad_q, ok_bk, ok_bk, false, 0.0625f), std::invalid_argument);
}
