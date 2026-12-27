#include "mixbench/gated_deltanet/draft_tree_verification.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

class DraftTreeVerification : public support::DeviceTest {};

gated_deltanet::DraftTreeRoundInputs make_round_inputs(int row_count, int key_heads, int value_heads,
                                                       int key_width, int value_width, mx::Dtype qkv_dtype,
                                                       unsigned seed, const mx::Device& device) {
  std::vector<float> key_host =
      support::random_float_values(static_cast<std::size_t>(row_count * key_heads * key_width), seed);
  for (int row_pos = 0; row_pos < row_count * key_heads; ++row_pos) {
    double squared_norm = 0.0;
    for (int col_pos = 0; col_pos < key_width; ++col_pos) {
      const float entry = key_host[static_cast<std::size_t>(row_pos * key_width + col_pos)];
      squared_norm += static_cast<double>(entry) * entry;
    }
    const float inv_norm = 1.0f / static_cast<float>(std::sqrt(squared_norm + 1e-12));
    for (int col_pos = 0; col_pos < key_width; ++col_pos) {
      key_host[static_cast<std::size_t>(row_pos * key_width + col_pos)] *= inv_norm;
    }
  }
  const std::vector<float> query_host =
      support::random_float_values(static_cast<std::size_t>(row_count * key_heads * key_width), seed + 1);
  const std::vector<float> value_host =
      support::random_float_values(static_cast<std::size_t>(row_count * value_heads * value_width), seed + 2);
  std::vector<float> decay_host =
      support::random_float_values(static_cast<std::size_t>(row_count * value_heads), seed + 3);
  std::vector<float> rate_host =
      support::random_float_values(static_cast<std::size_t>(row_count * value_heads), seed + 4);
  for (float& decay_val : decay_host) {
    decay_val = 1.0f / (1.0f + std::exp(-decay_val));
  }
  for (float& rate_val : rate_host) {
    rate_val = 1.0f / (1.0f + std::exp(-rate_val));
  }

  const mx::array queries =
      mx::astype(support::to_device_array(query_host, {row_count, key_heads, key_width}, device), qkv_dtype, device);
  const mx::array keys =
      mx::astype(support::to_device_array(key_host, {row_count, key_heads, key_width}, device), qkv_dtype, device);
  const mx::array values =
      mx::astype(support::to_device_array(value_host, {row_count, value_heads, value_width}, device), qkv_dtype,
                 device);
  const mx::array decays = support::to_device_array(decay_host, {row_count, value_heads}, device);
  const mx::array rates = support::to_device_array(rate_host, {row_count, value_heads}, device);
  mx::eval({queries, keys, values, decays, rates});
  return {queries, keys, values, decays, rates};
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(DraftTreeVerification);

TEST(DraftTreeDfsScheduleTest, should_reject_empty_cyclic_self_parented_and_out_of_bounds_trees) {
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({0}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({-1, 5}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({-1, -2}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({1, 0}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::build_draft_tree_dfs_schedule({-1, 2, 1}), std::invalid_argument);
}

TEST(DraftTreeDfsScheduleTest, should_allocate_zero_save_slots_for_linear_chains_and_reuse_slots_on_branches) {
  const gated_deltanet::DraftTreeDfsSchedule chain_schedule =
      gated_deltanet::build_draft_tree_dfs_schedule({-1, 0, 1, 2, 3, 4, 5, 6});
  EXPECT_EQ(chain_schedule.saved_slot_capacity, 0);
  ASSERT_EQ(chain_schedule.dfs_rows.size(), 8u);
  for (std::int32_t save_slot : chain_schedule.save_slots) {
    EXPECT_EQ(save_slot, -1);
  }

  const gated_deltanet::DraftTreeDfsSchedule single_fork_schedule =
      gated_deltanet::build_draft_tree_dfs_schedule({-1, 0, 0});
  EXPECT_EQ(single_fork_schedule.saved_slot_capacity, 1);

  // 16-node branching speculative tree: largest-subtree-last slot release caps peak slots at 2.
  const gated_deltanet::DraftTreeDfsSchedule branching_schedule =
      gated_deltanet::build_draft_tree_dfs_schedule({-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10});
  ASSERT_EQ(branching_schedule.dfs_rows.size(), 16u);
  EXPECT_EQ(branching_schedule.saved_slot_capacity, 2);
}

TEST_P(DraftTreeVerification, should_match_two_pass_replay_bit_for_bit_across_multi_round_qwen4_geometry) {
  const mx::Device device = GetParam();
  // Exact Qwen4 head widths (Dk=128, Dv=128) with grouped value heads (Hk=4, Hv=8 -> 2:1 ratio).
  constexpr int kKeyHeads = 4;
  constexpr int kValueHeads = 8;
  constexpr int kKeyWidth = 128;
  constexpr int kValueWidth = 128;

  const gated_deltanet::DraftTreeDfsSchedule schedule =
      gated_deltanet::build_draft_tree_dfs_schedule({-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  // Vary kept-chain lengths across rounds to exercise both <= 16-byte constant-space (len <= 4)
  // and > 16-byte device-space (len > 4) MLX Metal buffer bindings.
  const std::vector<std::vector<std::int32_t>> kept_chains = {
      {0},                         // 1 kept row (4 bytes -> constant space)
      {0, 1, 3, 7, 11},            // 5 kept rows (20 bytes -> device space)
      {0, 2, 5, 9},                // 4 kept rows (16 bytes -> exact boundary!)
      {0, 1, 4, 8, 12},            // 5 kept rows
  };

  for (const mx::Dtype qkv_dtype : {mx::bfloat16, mx::float32}) {
    mx::array reference_state = mx::zeros({kValueHeads, kValueWidth, kKeyWidth}, mx::float32, device);
    gated_deltanet::LazyDraftTreeVerifier lazy_verifier(kKeyHeads, kValueHeads, kKeyWidth, kValueWidth, device);

    for (std::size_t round_index = 0; round_index < kept_chains.size(); ++round_index) {
      const gated_deltanet::DraftTreeRoundInputs round_inputs = make_round_inputs(
          16, kKeyHeads, kValueHeads, kKeyWidth, kValueWidth, qkv_dtype, 500 + static_cast<unsigned>(round_index * 17),
          device);
      const gated_deltanet::TwoPassTreeVerifyResult expected = gated_deltanet::verify_and_replay_draft_tree_two_pass(
          round_inputs, reference_state, schedule, kept_chains[round_index], device);
      const mx::array actual_outputs = lazy_verifier.verify_round(round_inputs, schedule);
      lazy_verifier.commit_kept_rows(kept_chains[round_index]);
      EXPECT_TRUE(lazy_verifier.has_pending_commit());
      mx::eval({expected.outputs, expected.committed_state, actual_outputs});

      // 0-ULP bit-exact parity on Metal GPU (and tight float parity on fallback).
      const std::vector<float> expected_out_host =
          support::to_host_floats(mx::astype(expected.outputs, mx::float32, device));
      const std::vector<float> actual_out_host =
          support::to_host_floats(mx::astype(actual_outputs, mx::float32, device));
      if (device == mx::Device::gpu && mx::metal::is_available()) {
        EXPECT_EQ(actual_out_host, expected_out_host) << "round " << round_index;
      } else {
        EXPECT_TRUE(support::is_close(actual_out_host, support::widen_to_double(expected_out_host), 1e-5, 1e-5));
      }
      reference_state = expected.committed_state;
    }

    const mx::array flushed_state = lazy_verifier.flush();
    EXPECT_FALSE(lazy_verifier.has_pending_commit());
    EXPECT_EQ(lazy_verifier.committed_tokens(), 15);
    const std::vector<float> expected_state_host = support::to_host_floats(reference_state);
    const std::vector<float> actual_state_host = support::to_host_floats(flushed_state);
    if (device == mx::Device::gpu && mx::metal::is_available()) {
      EXPECT_EQ(actual_state_host, expected_state_host);
    } else {
      EXPECT_TRUE(support::is_close(actual_state_host, support::widen_to_double(expected_state_host), 1e-5, 1e-5));
    }
  }
}

TEST_P(DraftTreeVerification, should_support_multi_root_forest_reload_and_idempotent_flush) {
  const mx::Device device = GetParam();
  // Two roots (0 and 2) so load_slot == -2 must restore the post-prologue base state, not pre-prologue state!
  const gated_deltanet::DraftTreeDfsSchedule multi_root_schedule =
      gated_deltanet::build_draft_tree_dfs_schedule({-1, 0, -1, 2});
  gated_deltanet::LazyDraftTreeVerifier verifier(2, 4, 128, 128, device);
  EXPECT_FALSE(verifier.has_pending_commit());
  const mx::array initial_flushed = verifier.flush();
  EXPECT_EQ(initial_flushed.shape(), (mx::Shape{4, 128, 128}));

  const auto round_zero = make_round_inputs(4, 2, 4, 128, 128, mx::bfloat16, 811, device);
  const auto expected_zero =
      gated_deltanet::verify_and_replay_draft_tree_two_pass(round_zero, initial_flushed, multi_root_schedule, {2, 3},
                                                            device);
  (void)verifier.verify_round(round_zero, multi_root_schedule);
  verifier.commit_kept_rows({2, 3});

  // Round 1 starts with pending commit {2, 3}; root 2 (load_slot == -2) must see committed state after {2, 3}.
  const auto round_one = make_round_inputs(4, 2, 4, 128, 128, mx::bfloat16, 829, device);
  const auto expected_one = gated_deltanet::verify_and_replay_draft_tree_two_pass(
      round_one, expected_zero.committed_state, multi_root_schedule, {0, 1}, device);
  const mx::array actual_one_out = verifier.verify_round(round_one, multi_root_schedule);
  verifier.commit_kept_rows({0, 1});
  const mx::array final_state = verifier.flush();

  EXPECT_TRUE(support::is_close(support::to_host_floats(mx::astype(actual_one_out, mx::float32, device)),
                                support::widen_to_double(support::to_host_floats(
                                    mx::astype(expected_one.outputs, mx::float32, device))),
                                1e-5, 1e-5));
  EXPECT_TRUE(support::is_close(support::to_host_floats(final_state),
                                support::widen_to_double(support::to_host_floats(expected_one.committed_state)),
                                1e-5, 1e-5));
}

TEST_P(DraftTreeVerification, should_reject_invalid_constructor_commit_and_input_arguments) {
  const mx::Device device = GetParam();
  EXPECT_THROW(gated_deltanet::LazyDraftTreeVerifier(0, 4, 128, 128, device), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::LazyDraftTreeVerifier(3, 4, 128, 128, device), std::invalid_argument);

  gated_deltanet::LazyDraftTreeVerifier verifier(2, 4, 128, 128, device);
  EXPECT_THROW(verifier.commit_kept_rows({0}), std::invalid_argument);

  const gated_deltanet::DraftTreeDfsSchedule schedule = gated_deltanet::build_draft_tree_dfs_schedule({-1, 0});
  const auto bad_shape_inputs = make_round_inputs(3, 2, 4, 128, 128, mx::float32, 901, device);
  EXPECT_THROW(verifier.verify_round(bad_shape_inputs, schedule), std::invalid_argument);

  const auto valid_inputs = make_round_inputs(2, 2, 4, 128, 128, mx::float32, 907, device);
  (void)verifier.verify_round(valid_inputs, schedule);
  EXPECT_THROW(verifier.commit_kept_rows({}), std::invalid_argument);
  EXPECT_THROW(verifier.commit_kept_rows({2}), std::invalid_argument);
  EXPECT_THROW(verifier.commit_kept_rows({-1}), std::invalid_argument);
}
