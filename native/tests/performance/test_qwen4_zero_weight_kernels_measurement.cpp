#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <mlx/mlx.h>

#include "mixbench/drafter_ring_gqa.hpp"
#include "mixbench/gated_deltanet/draft_tree_verification.hpp"
#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/qsa_branch_and_bound.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

struct AbaTimingResult {
  std::string track_label;
  double baseline_ms = 0.0;
  double optimized_ms = 0.0;
  double speedup_ratio = 0.0;
  std::string extra_note;
};

template <typename BaselineFn, typename OptimizedFn>
AbaTimingResult measure_interleaved_aba(const std::string& label, int warmup_iterations, int timed_iterations,
                                        BaselineFn&& run_baseline, OptimizedFn&& run_optimized,
                                        const std::string& note = "") {
  for (int warmup_step = 0; warmup_step < warmup_iterations; ++warmup_step) {
    run_baseline();
    run_optimized();
  }
  auto time_fn = [timed_iterations](auto&& timed_operation) {
    const auto start_clock = std::chrono::steady_clock::now();
    for (int step_index = 0; step_index < timed_iterations; ++step_index) {
      timed_operation();
    }
    const auto stop_clock = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop_clock - start_clock).count() /
           static_cast<double>(timed_iterations);
  };
  const double first_baseline_ms = time_fn(run_baseline);
  const double optimized_ms = time_fn(run_optimized);
  const double second_baseline_ms = time_fn(run_baseline);
  const double mean_baseline_ms = 0.5 * (first_baseline_ms + second_baseline_ms);
  const double speedup_ratio = (optimized_ms > 0.0) ? (mean_baseline_ms / optimized_ms) : 0.0;
  return {label, mean_baseline_ms, optimized_ms, speedup_ratio, note};
}

AbaTimingResult benchmark_track1_gdn_lazy_commit(const mx::Device& device, bool dflash_eight_chain) {
  // Qwen4-35B-A3B exact 30 Gated DeltaNet layers: Hk=16, Hv=32, Dk=128, Dv=128 (60 MiB fp32 state).
  constexpr int kLayers = 30;
  constexpr int kKeyHeads = 16;
  constexpr int kValHeads = 32;
  constexpr int kDim = 128;
  const std::vector<int> parents = dflash_eight_chain
                                       ? std::vector<int>{-1, 0, 1, 2, 3, 4, 5, 6}
                                       : std::vector<int>{-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  const int tree_rows = static_cast<int>(parents.size());
  const gated_deltanet::DraftTreeDfsSchedule schedule = gated_deltanet::materialize_schedule_on_device(
      gated_deltanet::build_draft_tree_dfs_schedule(parents), device);
  const std::vector<std::int32_t> kept_chain =
      dflash_eight_chain ? std::vector<std::int32_t>{0, 1, 2, 3, 4} : std::vector<std::int32_t>{0, 1, 3, 7, 11};

  const mx::array q = mx::astype(mx::random::normal({tree_rows, kKeyHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt,
                                                    device),
                                 mx::bfloat16, device);
  const mx::array k = mx::astype(mx::random::normal({tree_rows, kKeyHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt,
                                                    device),
                                 mx::bfloat16, device);
  const mx::array v = mx::astype(mx::random::normal({tree_rows, kValHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt,
                                                    device),
                                 mx::bfloat16, device);
  const mx::array decays = mx::full({tree_rows, kValHeads}, 0.95f, mx::float32, device);
  const mx::array rates = mx::full({tree_rows, kValHeads}, 0.35f, mx::float32, device);
  const gated_deltanet::DraftTreeRoundInputs inputs{q, k, v, decays, rates};

  std::vector<mx::array> two_pass_states;
  std::vector<gated_deltanet::LazyDraftTreeVerifier> lazy_verifiers;
  two_pass_states.reserve(kLayers);
  lazy_verifiers.reserve(kLayers);
  for (int layer = 0; layer < kLayers; ++layer) {
    mx::array init_s = mx::random::normal({kValHeads, kDim, kDim}, mx::float32, 0.0f, 0.02f, std::nullopt, device);
    mx::eval(init_s);
    two_pass_states.push_back(init_s);
    lazy_verifiers.emplace_back(kKeyHeads, kValHeads, kDim, kDim, init_s, device);
    // Prime round 0 so steady-state rounds exercise prologue-fused commit + tree walk.
    (void)lazy_verifiers.back().verify_round(inputs, schedule);
    lazy_verifiers.back().commit_kept_rows(kept_chain);
  }
  mx::eval({q, k, v, decays, rates});

  auto run_two_pass_round = [&]() {
    std::vector<mx::array> eval_list;
    eval_list.reserve(kLayers * 2);
    for (int layer = 0; layer < kLayers; ++layer) {
      auto res = gated_deltanet::verify_and_replay_draft_tree_two_pass(
          inputs, two_pass_states[static_cast<std::size_t>(layer)], schedule, kept_chain, device);
      two_pass_states[static_cast<std::size_t>(layer)] = res.committed_state;
      eval_list.push_back(res.outputs);
      eval_list.push_back(res.committed_state);
    }
    mx::eval(eval_list);
  };

  auto run_lazy_round = [&]() {
    std::vector<mx::array> eval_list;
    eval_list.reserve(kLayers);
    for (int layer = 0; layer < kLayers; ++layer) {
      mx::array out = lazy_verifiers[static_cast<std::size_t>(layer)].verify_round(inputs, schedule);
      lazy_verifiers[static_cast<std::size_t>(layer)].commit_kept_rows(kept_chain);
      eval_list.push_back(out);
    }
    mx::eval(eval_list);
  };

  const std::string label = dflash_eight_chain
                                ? "Track 1 (#44): 30-layer GDN 8-row DFlash2 verify + commit"
                                : "Track 1 (#44): 30-layer GDN 16-row tree verify + commit";
  return measure_interleaved_aba(label, 4, 15,
                                 run_two_pass_round, run_lazy_round, "60 MiB state: 180 -> 120 MiB/round");
}

AbaTimingResult benchmark_track2_blocked_triangular(const mx::Device& device, int matrix_size, int batch_matrices) {
  std::vector<float> host_matrices =
      support::random_float_values(static_cast<std::size_t>(batch_matrices * matrix_size * matrix_size), 405);
  for (int matrix_index = 0; matrix_index < batch_matrices; ++matrix_index) {
    for (int row_index = 0; row_index < matrix_size; ++row_index) {
      for (int col_index = 0; col_index < matrix_size; ++col_index) {
        float& entry = host_matrices[static_cast<std::size_t>((matrix_index * matrix_size + row_index) * matrix_size +
                                                              col_index)];
        entry = (row_index == col_index)
                    ? 1.0f
                    : ((row_index > col_index) ? (0.4f / static_cast<float>(matrix_size)) * entry : 0.0f);
      }
    }
  }
  const mx::array batch_input =
      support::to_device_array(host_matrices, {batch_matrices, matrix_size, matrix_size}, device);
  mx::eval(batch_input);

  auto run_legacy_sweep = [&]() {
    mx::array inverse_batch = gated_deltanet::invert_unit_lower_triangular_row_sweep_metal(batch_input, device);
    mx::eval(inverse_batch);
  };
  auto run_blocked_simd = [&]() {
    mx::array inverse_batch = gated_deltanet::invert_unit_lower_triangular(batch_input, device);
    mx::eval(inverse_batch);
  };

  return measure_interleaved_aba(
      "Track 2 (#45): WY triangular inverse (" + std::to_string(batch_matrices) + " x " +
          std::to_string(matrix_size) + "x" + std::to_string(matrix_size) + ")",
      3, 12, run_legacy_sweep, run_blocked_simd, "0 alloca + simdgroup_float8x8");
}

AbaTimingResult benchmark_track3_qsa_branch_and_bound(const mx::Device& device, int block_count) {
  // 11 QSA layers (10 backbone + 1 MTP), Q=8 DFlash2 verify rows, H_idx=4, D=128, KEPT=512.
  constexpr int kQueries = 8;
  constexpr int kHeads = 4;
  constexpr int kDim = 128;
  constexpr int kKept = 512;

  std::mt19937 generator(777);
  std::normal_distribution<float> standard_normal(0.0f, 1.0f);
  constexpr int kClusterSpan = 64;
  const int cluster_count = (block_count + kClusterSpan - 1) / kClusterSpan;
  std::vector<float> cluster_centers(static_cast<std::size_t>(cluster_count * kDim));
  for (float& center_coord : cluster_centers) center_coord = standard_normal(generator);
  std::vector<float> key_host(static_cast<std::size_t>(block_count * kDim));
  for (int block_index = 0; block_index < block_count; ++block_index) {
    const int cluster_index = block_index / kClusterSpan;
    for (int dim_index = 0; dim_index < kDim; ++dim_index) {
      key_host[static_cast<std::size_t>(block_index * kDim + dim_index)] =
          0.96f * cluster_centers[static_cast<std::size_t>(cluster_index * kDim + dim_index)] +
          0.08f * standard_normal(generator);
    }
  }
  std::vector<float> query_host(static_cast<std::size_t>(kQueries * kHeads * kDim), 0.0f);
  for (int query_index = 0; query_index < kQueries; ++query_index) {
    for (int head_index = 0; head_index < kHeads; ++head_index) {
      for (int section_index = 0; section_index < 3; ++section_index) {
        const int target_block = (((query_index + 1) * 97 + head_index * 29 + section_index * 43) * 64) % block_count;
        for (int dim_index = 0; dim_index < kDim; ++dim_index) {
          query_host[static_cast<std::size_t>((query_index * kHeads + head_index) * kDim + dim_index)] +=
              0.4f * key_host[static_cast<std::size_t>(target_block * kDim + dim_index)];
        }
      }
    }
  }

  const mx::array block_keys =
      mx::astype(support::to_device_array(key_host, {block_count, kDim}, device), mx::bfloat16, device);
  const mx::array queries =
      mx::astype(support::to_device_array(query_host, {kQueries, kHeads, kDim}, device), mx::bfloat16, device);
  const std::vector<std::int32_t> comp_vec(kQueries, block_count);
  const mx::array comp_arr = mx::copy(mx::array(comp_vec.data(), {kQueries}, mx::int32), device);
  mx::eval({block_keys, queries, comp_arr});

  const mixbench::QsaSuperBlockIndex ball_index =
      mixbench::build_qsa_super_block_index(block_keys, mixbench::QsaBoundKind::SubspaceL2Ball, 32, device);

  const mx::array flat_check = mixbench::select_qsa_blocks_flat(queries, block_keys, comp_arr, kKept, device);
  const mixbench::QsaSelectionResult bnb_check =
      mixbench::select_qsa_blocks_branch_and_bound(queries, ball_index, comp_arr, kKept, device);
  mx::eval({flat_check, bnb_check.kept_blocks, bnb_check.surviving_superblock_counts});
  const mx::array diff_sum =
      mx::sum(mx::abs(mx::subtract(flat_check, bnb_check.kept_blocks, device), device), false, device);
  mx::eval(diff_sum);
  EXPECT_EQ(diff_sum.item<std::int32_t>(), 0);

  const mx::array mean_surv = mx::mean(mx::astype(bnb_check.surviving_superblock_counts, mx::float32, device), false,
                                       device);
  mx::eval(mean_surv);
  const double pruned_pct =
      100.0 * (1.0 - static_cast<double>(mean_surv.item<float>()) / static_cast<double>(ball_index.superblock_count));

  auto run_flat_11_layers = [&]() {
    std::vector<mx::array> layer_outputs;
    layer_outputs.reserve(11);
    for (int layer_index = 0; layer_index < 11; ++layer_index) {
      layer_outputs.push_back(mixbench::select_qsa_blocks_flat(queries, block_keys, comp_arr, kKept, device));
    }
    mx::eval(layer_outputs);
  };
  auto run_bnb_11_layers = [&]() {
    std::vector<mx::array> layer_outputs;
    layer_outputs.reserve(11);
    for (int layer_index = 0; layer_index < 11; ++layer_index) {
      layer_outputs.push_back(
          mixbench::select_qsa_blocks_branch_and_bound(queries, ball_index, comp_arr, kKept, device).kept_blocks);
    }
    mx::eval(layer_outputs);
  };

  std::ostringstream note;
  note << std::fixed << std::setprecision(1) << pruned_pct << "% super-blocks pruned, 0 mismatches";
  return measure_interleaved_aba(
      "Track 3 (#46): 11-layer QSA Q=8 indexer (" + std::to_string((block_count * 4) / 1024) + "K tok)",
      2, 8, run_flat_11_layers, run_bnb_11_layers, note.str());
}

AbaTimingResult benchmark_track4_drafter_ring_gqa(const mx::Device& device) {
  // 5-layer DFlash2 drafter: H_q=16, H_kv=2 (8:1 GQA), D=256, retained=2047, Q=8, 5 new tap rows/round.
  constexpr int kLayers = 5;
  constexpr int kWindow = 2047;
  constexpr int kQHeads = 16;
  constexpr int kKvHeads = 2;
  constexpr int kDim = 256;
  constexpr int kBlockRows = 8;
  constexpr int kAppendRows = 5;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

  const mx::array warmup_k = mx::astype(
      mx::random::normal({kWindow, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array warmup_v = mx::astype(
      mx::random::normal({kWindow, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array step_k = mx::astype(
      mx::random::normal({kAppendRows, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array step_v = mx::astype(
      mx::random::normal({kAppendRows, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array bq = mx::astype(
      mx::random::normal({kBlockRows, kQHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array bk = mx::astype(
      mx::random::normal({kBlockRows, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  const mx::array bv = mx::astype(
      mx::random::normal({kBlockRows, kKvHeads, kDim}, mx::float32, 0.0f, 0.1f, std::nullopt, device), mx::bfloat16,
      device);
  mx::eval({warmup_k, warmup_v, step_k, step_v, bq, bk, bv});

  std::vector<mixbench::DrafterConcatMaskedBaseline> baseline_layers;
  std::vector<mixbench::DrafterRingGqaCache> ring_layers;
  for (int layer_index = 0; layer_index < kLayers; ++layer_index) {
    baseline_layers.emplace_back(kWindow, kQHeads, kKvHeads, kDim, mx::bfloat16, device);
    baseline_layers.back().append_committed_context(warmup_k, warmup_v);
    ring_layers.emplace_back(kWindow, kQHeads, kKvHeads, kDim, mx::bfloat16, device);
    ring_layers.back().append_committed_context(warmup_k, warmup_v);
  }

  auto run_baseline_round = [&]() {
    std::vector<mx::array> layer_outputs;
    layer_outputs.reserve(kLayers);
    for (int layer_index = 0; layer_index < kLayers; ++layer_index) {
      baseline_layers[static_cast<std::size_t>(layer_index)].append_committed_context(step_k, step_v);
      layer_outputs.push_back(
          baseline_layers[static_cast<std::size_t>(layer_index)].attend_draft_block(bq, bk, bv, false, scale));
    }
    mx::eval(layer_outputs);
  };

  auto run_ring_round = [&]() {
    std::vector<mx::array> layer_outputs;
    layer_outputs.reserve(kLayers);
    for (int layer_index = 0; layer_index < kLayers; ++layer_index) {
      ring_layers[static_cast<std::size_t>(layer_index)].append_committed_context(step_k, step_v);
      layer_outputs.push_back(
          ring_layers[static_cast<std::size_t>(layer_index)].attend_draft_block(bq, bk, bv, false, scale));
    }
    mx::eval(layer_outputs);
  };

  return measure_interleaved_aba("Track 4 (#47): 5-layer DFlash2 8:1 GQA drafter round (w=2048)", 3, 15,
                                 run_baseline_round, run_ring_round, "in-place ring + fused GQA Flash");
}

}  // namespace

TEST(Qwen4ZeroWeightKernelsMeasurement, should_measure_same_sitting_aba_latencies_across_all_four_qwen4_tracks) {
  if (!mx::metal::is_available()) {
    GTEST_SKIP() << "Metal GPU unavailable for Apple Silicon Qwen4 kernel measurements";
  }
  const mx::Device device = mx::Device::gpu;
  // Ramp Apple Silicon GPU DVFS out of idle P-state before timing the first A-B-A track.
  {
    const mx::array warm_lhs = mx::random::normal({2048, 2048}, mx::float32, 0.0f, 0.1f, std::nullopt, device);
    mx::array warm_acc = warm_lhs;
    for (int step = 0; step < 8; ++step) {
      warm_acc = mx::matmul(warm_acc, warm_lhs, device);
    }
    mx::eval(warm_acc);
  }
  mixbench::ProgressReporter reporter("qwen4-zero-weight-aba", std::cout, true);
  std::vector<AbaTimingResult> results;

  reporter.update(0.0, "starting Track 1 (#44) 30-layer GDN lazy commit A-B-A");
  results.push_back(benchmark_track1_gdn_lazy_commit(device, true));
  results.push_back(benchmark_track1_gdn_lazy_commit(device, false));

  reporter.update(0.25, "starting Track 2 (#45) blocked simdgroup triangular inverse A-B-A");
  results.push_back(benchmark_track2_blocked_triangular(device, 32, 4096));
  results.push_back(benchmark_track2_blocked_triangular(device, 64, 2048));

  reporter.update(0.55, "starting Track 3 (#46) 11-layer QSA convex branch-and-bound A-B-A");
  results.push_back(benchmark_track3_qsa_branch_and_bound(device, 32768));   // 128K tokens
  results.push_back(benchmark_track3_qsa_branch_and_bound(device, 65536));   // 256K tokens
  results.push_back(benchmark_track3_qsa_branch_and_bound(device, 131072));  // 512K tokens
  results.push_back(benchmark_track3_qsa_branch_and_bound(device, 262144));  // 1M tokens (Qwen4 max context)

  reporter.update(0.85, "starting Track 4 (#47) 5-layer DFlash2 ring-buffer GQA A-B-A");
  results.push_back(benchmark_track4_drafter_ring_gqa(device));
  reporter.update(1.0, "completed all Qwen4 A-B-A kernel measurements");

  std::cout << "\n| Track | Baseline A-B-A (ms) | Optimized (ms) | Speedup | Notes |\n";
  std::cout << "| --- | ---: | ---: | ---: | --- |\n";
  for (const AbaTimingResult& res : results) {
    EXPECT_GT(res.baseline_ms, 0.0);
    EXPECT_GT(res.optimized_ms, 0.0);
    EXPECT_TRUE(std::isfinite(res.speedup_ratio));
    std::cout << "| " << res.track_label << " | " << std::fixed << std::setprecision(3) << res.baseline_ms << " | "
              << res.optimized_ms << " | **" << std::setprecision(2) << res.speedup_ratio << "x** | " << res.extra_note
              << " |\n";
  }
  std::cout << std::endl;
}
