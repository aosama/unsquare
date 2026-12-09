#pragma once

#include <string>
#include <vector>

#include "mixbench/distillation_config.hpp"
#include "mixbench/grouped_adamw.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/parameter_roles.hpp"

namespace mixbench {

// A stage's learning-rate groups turned into one grouped AdamW step.
struct StageOptimizerStep {
  GroupedAdamWStep adamw;
  std::vector<std::string> group_names;        // for the log
  std::vector<double> group_learning_rates;    // this step's rate per group
};

// Pre-resolved parameter-to-group assignments for one stage so the runner
// matches glob selectors once per stage instead of on every optimizer step.
struct CompiledStageOptimizerGroups {
  std::string stage_name;
  std::vector<std::string> group_names;
  std::vector<GroupedParameterName> assignments;
  std::vector<float> weight_decays;
};

CompiledStageOptimizerGroups compile_stage_optimizer_groups(const NamedParameters& student,
                                                            const DistillationStageConfig& stage);

StageOptimizerStep stage_optimizer_step(const CompiledStageOptimizerGroups& compiled,
                                        const DistillationStageConfig& stage, int stage_step_index,
                                        int stage_step_count);

// Convenience form that compiles groups and builds one step directly.
StageOptimizerStep stage_optimizer_step(const NamedParameters& student, const DistillationStageConfig& stage,
                                        int stage_step_index, int stage_step_count);

}  // namespace mixbench
