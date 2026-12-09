#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "mixbench/learning_rate_groups.hpp"
#include "mixbench/mixer_comparison.hpp"

namespace mixbench {

// The `distillation` section, read by mixbench_distill (Issue #26). Stages run
// in the order written; each can be switched off, so every stage can be ablated
// (arXiv:2504.14366 found hidden-state alignment hurts some students).

// What a stage minimizes.
//   layer_output_matching  stage A: sum over layers of relMSE between the student
//                          mixer and the teacher's attention, both fed the
//                          teacher's mixer input (teacher forcing, LoLCATs Alg. 1).
//   logit_kl               stage B: KL(teacher || student) at T = 1, all positions.
//   cross_entropy          stage C: the ordinary next-token loss.
enum class DistillationObjective { LayerOutputMatching, LogitKl, CrossEntropy };

// A stage's form of a learning-rate group: its own cosine from peak to floor
// over the stage (peak == floor is a flat rate), after the stage's warmup.
struct ScheduledLearningRateGroup {
  ParameterGroupSelection selection;
  double peak = 0;
  double floor = 0;
  std::optional<double> weight_decay;  // replaces the stage's weight_decay for this group
};

struct DistillationStageConfig {
  std::string name;
  bool enabled = true;
  DistillationObjective objective = DistillationObjective::CrossEntropy;
  // Read only for layer_output_matching, where it is required.
  MixerComparisonPoint comparison_point = MixerComparisonPoint::AfterOutputProjection;
  // Exactly one budget is set (> 0). A token budget becomes
  // ceil(tokens / (micro_batch * accumulation_steps * block_length)) steps.
  std::int64_t budget_tokens = 0;
  int budget_steps = 0;
  int warmup_steps = 0;
  double weight_decay = 0;
  double gradient_clip_norm = 1;
  // Multiplies the loss before differentiation only; logs show the unscaled
  // loss. LoLCATs scales its attention MSE by 1000, which matters for clipping.
  double loss_scale = 1;
  int log_every_steps = 10;
  // 0: validate at the end of the stage only.
  int validate_every_steps = 0;
  // Stage A must keep all three at 0: teacher forcing compares deterministic outputs.
  float embedding_dropout = 0;
  float residual_dropout = 0;
  float attention_dropout = 0;
  std::vector<ScheduledLearningRateGroup> learning_rate_groups;
};

struct DistillationStudentConfig {
  std::string mixer_name;
  // Empty: the teacher's weights with every block transplanted to mixer_name.
  std::string checkpoint_path;
  // > 0: after the transplant, redraw every blocks.*.mixer.* matrix from
  // N(0, std) and zero every mixer vector (E0.2, the re-learned softmax).
  double reinitialize_mixer_std = 0;
};

struct DistillationTeacherConfig {
  // Empty: pretrained GPT-2 from gpt2.weights_path. Otherwise a softmax
  // checkpoint, such as the fine-tuned E0.1 control (#25). The teacher's mixer is
  // always plain softmax attention, built without the methods section, so
  // student settings (for example a softmax re-init option) never reach it.
  std::string checkpoint_path;
};

struct DistillationConfig {
  DistillationStudentConfig student;
  DistillationTeacherConfig teacher;
  int micro_batch = 0;
  int accumulation_steps = 0;
  int seed = 0;
  bool resume = false;
  std::string checkpoint_directory;
  std::string run_name;
  int save_every_steps = 0;
  double wall_clock_budget_seconds = 0;
  // 0: run every stage to the end. N: stop after N steps of this invocation and
  // save, so a recipe can be timed for 20 steps and then resumed unchanged.
  int stop_after_steps = 0;
  // Validation uses the first N validation blocks; 0 means the whole split.
  int validation_block_count = 0;
  // Recomputes each transformer block during backward via mx::checkpoint,
  // reducing activation memory by ~layer_count with identical gradients.
  bool gradient_checkpointing = false;
  // Keeps accumulated gradients, AdamW moments, and loaded teacher weights in
  // host/unified memory and tightens the GPU buffer cache for low-VRAM GPUs.
  bool cpu_optimizer_offload = false;
  std::vector<DistillationStageConfig> stages;
};

// YAML spelling of an objective, for logs.
std::string distillation_objective_name(DistillationObjective objective);

}  // namespace mixbench
