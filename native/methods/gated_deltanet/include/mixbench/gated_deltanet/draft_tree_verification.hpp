#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench::gated_deltanet {

// Host-planned depth-first schedule for draft-tree Gated DeltaNet verification (#44).
// Visits each node once, ordering each branch's largest subtree last so the parent's
// threadgroup SRAM slot is freed before descending into that last child.
struct DraftTreeDfsSchedule {
  std::vector<std::int32_t> dfs_rows;
  // -1: continue from current registers; -2: reload starting recurrent_state (root);
  // >= 0: restore from threadgroup SRAM slot.
  std::vector<std::int32_t> load_slots;
  // -1: do not save (leaf or single-child node); >= 0: save post-step state into slot.
  std::vector<std::int32_t> save_slots;
  int saved_slot_capacity = 0;
  // Device-resident mirrors cached lazily so 30-layer verify rounds avoid 90 host->GPU copies/round.
  std::optional<mlx::core::array> device_dfs_rows;
  std::optional<mlx::core::array> device_load_slots;
  std::optional<mlx::core::array> device_save_slots;
};

// Uploads schedule vectors to target device once so multi-layer verification pays zero per-layer host copies.
DraftTreeDfsSchedule materialize_schedule_on_device(DraftTreeDfsSchedule schedule,
                                                    mlx::core::StreamOrDevice stream = {});

// Builds a validated DFS schedule from parent indices (-1 denotes a root).
// Throws std::invalid_argument on empty trees, out-of-range parents, self-loops,
// cycles, or branching trees requiring more than 16 simultaneous SRAM save slots.
DraftTreeDfsSchedule build_draft_tree_dfs_schedule(const std::vector<int>& parent_rows);

// Inputs for one speculative draft-tree verification round across grouped value heads
// (e.g., Qwen4: Hk=16, Hv=32, Dk=128, Dv=128, state shaped [Hv, Dv, Dk] float32).
struct DraftTreeRoundInputs {
  mlx::core::array queries;      // (rows, Hk, Dk), float32 or bfloat16
  mlx::core::array keys;         // (rows, Hk, Dk), same dtype as queries
  mlx::core::array values;       // (rows, Hv, Dv), same dtype as queries
  mlx::core::array decays;       // (rows, Hv), float32 decay factors gamma in [0, 1]
  mlx::core::array update_rates; // (rows, Hv), float32 write rates beta
};

struct TwoPassTreeVerifyResult {
  mlx::core::array outputs;         // (rows, Hv, Dv), same dtype as queries
  mlx::core::array committed_state; // (Hv, Dv, Dk), float32
};

// Baseline two-pass verification + kept-chain replay (mirrors gated_delta_tree + gated_delta_replay):
// Pass 1 reads recurrent_state to compute tree outputs; Pass 2 re-reads recurrent_state and replays
// kept_rows sequentially to produce committed_state.
TwoPassTreeVerifyResult verify_and_replay_draft_tree_two_pass(
    const DraftTreeRoundInputs& round_inputs,
    const mlx::core::array& recurrent_state,
    const DraftTreeDfsSchedule& schedule,
    const std::vector<std::int32_t>& kept_rows,
    mlx::core::StreamOrDevice stream = {});

// Stateful verifier implementing Option A of Issue #44: emits compact per-row scalar residuals
// delta_{r,h,v} during DFS verification, records kept_rows at commit time with zero GPU dispatches,
// and folds the pending rank-a update into the register load prologue of the next round's tree walk.
class LazyDraftTreeVerifier {
 public:
  LazyDraftTreeVerifier(int key_head_count, int value_head_count, int key_width, int value_width,
                        mlx::core::StreamOrDevice stream = {});

  LazyDraftTreeVerifier(int key_head_count, int value_head_count, int key_width, int value_width,
                        mlx::core::array initial_state, mlx::core::StreamOrDevice stream = {});

  // Verifies all rows of a draft tree. If a previous round left a pending kept chain, folds it into
  // state registers first, writes the committed base state once, and immediately walks the new tree.
  mlx::core::array verify_round(const DraftTreeRoundInputs& round_inputs,
                                const DraftTreeDfsSchedule& schedule);

  // Zero-dispatch lazy commit: records which ancestor-to-descendant chain of the most recent
  // verified round was accepted by the target sampler.
  void commit_kept_rows(const std::vector<std::int32_t>& kept_rows);

  // Materializes any pending kept chain into recurrent_state_ (for turn end or checkpointing).
  // No-op when no un-flushed commit is pending.
  const mlx::core::array& flush();

  bool has_pending_commit() const { return pending_commit_.has_value(); }
  int committed_tokens() const { return committed_tokens_; }

 private:
  struct PendingCommit {
    mlx::core::array keys;      // (prev_rows, Hk, Dk)
    mlx::core::array decays;    // (prev_rows, Hv)
    mlx::core::array deltas;    // (prev_rows, Hv, Dv) float32
    std::vector<std::int32_t> kept_rows;
  };

  struct UncommittedRound {
    mlx::core::array keys;
    mlx::core::array decays;
    mlx::core::array deltas;
    int row_count = 0;
  };

  int key_head_count_;
  int value_head_count_;
  int key_width_;
  int value_width_;
  mlx::core::StreamOrDevice stream_;
  int committed_tokens_ = 0;
  mlx::core::array recurrent_state_;
  std::optional<UncommittedRound> active_round_;
  std::optional<PendingCommit> pending_commit_;
};

}  // namespace mixbench::gated_deltanet
