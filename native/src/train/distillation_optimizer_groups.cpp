#include "mixbench/distillation_optimizer_groups.hpp"

#include "mixbench/lr_schedule.hpp"
#include "mixbench/parameter_roles.hpp"

namespace mixbench {

namespace {

std::vector<ParameterGroupSelection> stage_group_selections(const DistillationStageConfig& stage) {
  std::vector<ParameterGroupSelection> selections;
  for (const ScheduledLearningRateGroup& group : stage.learning_rate_groups) {
    selections.push_back(group.selection);
  }
  return selections;
}

double group_learning_rate(const DistillationStageConfig& stage, const ScheduledLearningRateGroup& group,
                           int stage_step_index, int stage_step_count) {
  LearningRateSchedule schedule;
  schedule.warmup_steps = stage.warmup_steps;
  schedule.peak = group.peak;
  schedule.floor = group.floor;
  return learning_rate_at_step(stage_step_index, stage_step_count, schedule);
}

}  // namespace

CompiledStageOptimizerGroups compile_stage_optimizer_groups(const NamedParameters& student,
                                                            const DistillationStageConfig& stage) {
  CompiledStageOptimizerGroups compiled;
  compiled.stage_name = stage.name;
  compiled.group_names.reserve(stage.learning_rate_groups.size());
  for (const ScheduledLearningRateGroup& group : stage.learning_rate_groups) {
    compiled.group_names.push_back(group.selection.group_name);
  }
  compiled.assignments = assign_parameter_groups(student, stage_group_selections(stage));
  compiled.weight_decays.reserve(compiled.assignments.size());
  for (const GroupedParameterName& grouped : compiled.assignments) {
    const ScheduledLearningRateGroup& group = stage.learning_rate_groups[grouped.group_index];
    compiled.weight_decays.push_back(static_cast<float>(group.weight_decay.value_or(stage.weight_decay)));
  }
  return compiled;
}

StageOptimizerStep stage_optimizer_step(const CompiledStageOptimizerGroups& compiled,
                                        const DistillationStageConfig& stage, int stage_step_index,
                                        int stage_step_count) {
  StageOptimizerStep step;
  step.group_names = compiled.group_names;
  step.group_learning_rates.reserve(stage.learning_rate_groups.size());
  for (const ScheduledLearningRateGroup& group : stage.learning_rate_groups) {
    step.group_learning_rates.push_back(group_learning_rate(stage, group, stage_step_index, stage_step_count));
  }
  step.adamw.trainable_names.reserve(compiled.assignments.size());
  step.adamw.learning_rates.reserve(compiled.assignments.size());
  step.adamw.weight_decays = compiled.weight_decays;
  for (const GroupedParameterName& grouped : compiled.assignments) {
    step.adamw.trainable_names.push_back(grouped.parameter_name);
    step.adamw.learning_rates.push_back(static_cast<float>(step.group_learning_rates[grouped.group_index]));
  }
  step.adamw.adam_step_index = stage_step_index + 1;
  return step;
}

StageOptimizerStep stage_optimizer_step(const NamedParameters& student, const DistillationStageConfig& stage,
                                        int stage_step_index, int stage_step_count) {
  return stage_optimizer_step(compile_stage_optimizer_groups(student, stage), stage, stage_step_index,
                              stage_step_count);
}

}  // namespace mixbench
