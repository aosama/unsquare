#include "mixbench/distillation_checkpoint.hpp"

#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "mixbench/distillation_optimizer_groups.hpp"

namespace mixbench {

namespace {

constexpr const char* kStageKey = "distillation.stage";
constexpr const char* kStageStepKey = "distillation.stage_step";
constexpr const char* kSeedKey = "distillation.seed";
constexpr const char* kMicroBatchKey = "distillation.micro_batch";
constexpr const char* kAccumulationStepsKey = "distillation.accumulation_steps";
constexpr const char* kStudentMixerKey = "distillation.student_mixer";
constexpr const char* kLearningRateSignatureKey = "distillation.stage_learning_rates";

const PlannedStage& planned_stage_named(const DistillationPlan& plan, const std::string& stage_name) {
  for (const PlannedStage& stage : plan.stages) {
    if (stage.name == stage_name) {
      return stage;
    }
  }
  throw std::invalid_argument("the checkpoint stopped in stage '" + stage_name +
                              "', which is not an enabled stage of this config");
}

const DistillationStageConfig& stage_config_named(const DistillationConfig& distillation,
                                                  const std::string& stage_name) {
  for (const DistillationStageConfig& stage : distillation.stages) {
    if (stage.name == stage_name) {
      return stage;
    }
  }
  throw std::invalid_argument("distillation has no stage named '" + stage_name + "'");
}

int stage_step_from(const TrainingCheckpoint& checkpoint) {
  try {
    return std::stoi(checkpoint.extra_metadata.at(kStageStepKey));
  } catch (const std::exception&) {
    throw std::invalid_argument("the checkpoint has no usable distillation.stage_step; it is not a distillation run");
  }
}

// A setting the checkpoint was written with must equal the config's, or the
// resumed run would continue on a different data order or schedule than it began.
void require_saved_setting(const TrainingCheckpoint& checkpoint, const char* metadata_key,
                           const std::string& configured_text, const std::string& setting_name) {
  const auto saved = checkpoint.extra_metadata.find(metadata_key);
  if (saved == checkpoint.extra_metadata.end()) {
    throw std::invalid_argument("the checkpoint does not record " + setting_name +
                                "; it predates resume verification, so it cannot be resumed safely");
  }
  if (saved->second != configured_text) {
    throw std::invalid_argument("cannot resume: the checkpoint was written with " + setting_name + " '" +
                                saved->second + "' but the config has '" + configured_text + "'");
  }
}

void require_same_run(const TrainingCheckpoint& checkpoint, const DistillationConfig& distillation) {
  if (checkpoint.run_name != distillation.run_name) {
    throw std::invalid_argument("cannot resume: the checkpoint belongs to run '" + checkpoint.run_name +
                                "', not '" + distillation.run_name + "'");
  }
  require_saved_setting(checkpoint, kSeedKey, std::to_string(distillation.seed), "seed");
  require_saved_setting(checkpoint, kMicroBatchKey, std::to_string(distillation.micro_batch), "micro_batch");
  require_saved_setting(checkpoint, kAccumulationStepsKey, std::to_string(distillation.accumulation_steps),
                        "accumulation_steps");
  require_saved_setting(checkpoint, kStudentMixerKey, distillation.student.mixer_name, "student.mixer");
}

// Mid-stage, the saved moments continue the stage's optimizer: a missing moment
// would silently restart that tensor's Adam state at zero.
void require_stage_moments(const TrainingCheckpoint& checkpoint, const DistillationStageConfig& stage,
                           int stage_completed_steps, int stage_step_count) {
  require_saved_setting(checkpoint, kLearningRateSignatureKey, stage_learning_rate_signature(stage),
                        "the learning-rate groups of stage '" + stage.name + "'");
  const StageOptimizerStep next_step =
      stage_optimizer_step(checkpoint.parameters, stage, stage_completed_steps, stage_step_count);
  for (const std::string& parameter_name : next_step.adamw.trainable_names) {
    if (!checkpoint.moments.by_name.contains(parameter_name)) {
      throw std::invalid_argument("cannot resume stage '" + stage.name + "' mid-stage: the checkpoint has no Adam "
                                  "moment for trainable tensor '" + parameter_name + "'");
    }
  }
}

}  // namespace

std::filesystem::path distillation_latest_path(const DistillationConfig& distillation) {
  return latest_checkpoint_path(distillation.checkpoint_directory, distillation.run_name);
}

std::filesystem::path distillation_stage_path(const DistillationConfig& distillation, const std::string& stage_name) {
  return std::filesystem::path(distillation.checkpoint_directory) /
         (distillation.run_name + ".stage-" + stage_name + ".safetensors");
}

std::string stage_learning_rate_signature(const DistillationStageConfig& stage) {
  std::ostringstream signature;
  // max_digits10 prints every double so that two different rates never print alike.
  signature << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "objective=" << static_cast<int>(stage.objective)
            << ";comparison_point=" << static_cast<int>(stage.comparison_point)
            << ";clip=" << stage.gradient_clip_norm << ";loss_scale=" << stage.loss_scale
            << ";drop=" << stage.embedding_dropout << "," << stage.residual_dropout << "," << stage.attention_dropout
            << ";warmup=" << stage.warmup_steps << ";weight_decay=" << stage.weight_decay;
  for (const ScheduledLearningRateGroup& group : stage.learning_rate_groups) {
    signature << ";group=" << group.selection.group_name << "[";
    for (const std::string& selector : group.selection.selectors) {
      signature << selector << ",";
    }
    signature << "]peak=" << group.peak << ",floor=" << group.floor << ",decay=";
    if (group.weight_decay) {
      signature << *group.weight_decay;
    } else {
      signature << "stage";
    }
  }
  return signature.str();
}

void save_distillation_checkpoint(const std::filesystem::path& checkpoint_path, const NamedParameters& student,
                                  const OptimizerMoments& moments, const DistillationPosition& position,
                                  const DistillationConfig& distillation) {
  TrainingCheckpoint checkpoint;
  checkpoint.parameters = student;
  checkpoint.moments = moments;
  checkpoint.completed_steps = position.completed_steps;
  checkpoint.best_validation_loss = position.last_validation_loss;
  checkpoint.run_name = distillation.run_name;
  checkpoint.extra_metadata = {
      {kStageKey, position.stage_name},
      {kStageStepKey, std::to_string(position.stage_completed_steps)},
      {kSeedKey, std::to_string(distillation.seed)},
      {kMicroBatchKey, std::to_string(distillation.micro_batch)},
      {kAccumulationStepsKey, std::to_string(distillation.accumulation_steps)},
      {kStudentMixerKey, distillation.student.mixer_name},
      {kLearningRateSignatureKey,
       stage_learning_rate_signature(stage_config_named(distillation, position.stage_name))}};
  save_training_checkpoint(checkpoint_path, checkpoint);
}

RestoredDistillation restore_distillation(const DistillationConfig& distillation, const DistillationPlan& plan) {
  const std::filesystem::path latest_path = distillation_latest_path(distillation);
  if (!std::filesystem::is_regular_file(latest_path)) {
    throw std::runtime_error("resume requested but there is no checkpoint " + latest_path.string());
  }
  TrainingCheckpoint checkpoint = load_training_checkpoint(latest_path);
  if (!checkpoint.extra_metadata.contains(kStageKey)) {
    throw std::invalid_argument(latest_path.string() + " is not a distillation checkpoint");
  }
  const PlannedStage& stage = planned_stage_named(plan, checkpoint.extra_metadata.at(kStageKey));
  const int stage_completed_steps = stage_step_from(checkpoint);
  if (stage_completed_steps < 1 || stage_completed_steps > stage.step_count ||
      stage.first_step + stage_completed_steps != checkpoint.completed_steps) {
    throw std::invalid_argument("the checkpoint's position (stage '" + stage.name + "' step " +
                                std::to_string(stage_completed_steps) + ", global step " +
                                std::to_string(checkpoint.completed_steps) +
                                ") does not fit this config's stage budgets");
  }
  require_same_run(checkpoint, distillation);
  const bool is_mid_stage = stage_completed_steps < stage.step_count;
  if (is_mid_stage) {
    require_stage_moments(checkpoint, distillation.stages[stage.config_index], stage_completed_steps,
                          stage.step_count);
  }
  RestoredDistillation restored;
  restored.completed_steps = checkpoint.completed_steps;
  restored.last_validation_loss = checkpoint.best_validation_loss;
  if (is_mid_stage) {
    restored.moments = std::move(checkpoint.moments);
  }
  restored.student = std::move(checkpoint.parameters);
  return restored;
}

}  // namespace mixbench
