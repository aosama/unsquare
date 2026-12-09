#include "distillation_section.hpp"

#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "yaml_fields.hpp"

namespace mixbench {

namespace {

using namespace yaml_fields;

const std::vector<std::string_view> kDistillationKeys = {
    "student",          "teacher",  "micro_batch",       "accumulation_steps",        "seed",
    "resume",           "checkpoint_directory", "run_name", "save_every_steps", "wall_clock_budget_seconds",
    "stop_after_steps", "validation_block_count", "gradient_checkpointing", "cpu_optimizer_offload", "stages"};
const std::vector<std::string_view> kStudentKeys = {"mixer", "checkpoint_path", "reinitialize_mixer_std"};
const std::vector<std::string_view> kTeacherKeys = {"checkpoint_path"};
const std::vector<std::string_view> kStageKeys = {
    "name",          "enabled",           "objective",       "comparison_point",  "budget_tokens",
    "budget_steps",  "warmup_steps",      "weight_decay",    "gradient_clip_norm", "loss_scale",
    "log_every_steps", "validate_every_steps", "embedding_dropout", "residual_dropout", "attention_dropout",
    "learning_rate_groups"};
const std::vector<std::string_view> kScheduledGroupKeys = {"name", "select", "peak", "floor", "weight_decay"};

void require_rule(bool rule_holds, const std::string& message) {
  if (!rule_holds) {
    throw std::invalid_argument(message);
  }
}

DistillationObjective read_objective(const YAML::Node& stage_node, const std::string& section_name) {
  const std::string objective_name = read_text(stage_node, section_name, "objective");
  if (objective_name == "layer_output_matching") {
    return DistillationObjective::LayerOutputMatching;
  }
  if (objective_name == "logit_kl") {
    return DistillationObjective::LogitKl;
  }
  if (objective_name == "cross_entropy") {
    return DistillationObjective::CrossEntropy;
  }
  throw std::invalid_argument(section_name + " objective must be layer_output_matching, logit_kl or cross_entropy, got '" +
                              objective_name + "'");
}

float read_stage_dropout(const YAML::Node& stage_node, const std::string& section_name, const char* key_name) {
  const double drop_probability = read_optional_double(stage_node, section_name, key_name, 0.0);
  require_rule(drop_probability >= 0.0 && drop_probability < 1.0, section_name + " " + key_name + " must be in [0, 1)");
  return static_cast<float>(drop_probability);
}

ScheduledLearningRateGroup read_scheduled_group(const YAML::Node& group_node, const std::string& stage_section) {
  const std::string section_name = stage_section + " learning-rate group";
  reject_unknown_keys(group_node, section_name, kScheduledGroupKeys);
  ScheduledLearningRateGroup group;
  group.selection = read_group_selection(group_node, section_name);
  group.peak = read_double(group_node, section_name, "peak");
  group.floor = read_double(group_node, section_name, "floor");
  group.weight_decay = read_optional_weight_decay(group_node, section_name);
  require_rule(group.peak > 0.0 && group.floor >= 0.0 && group.floor <= group.peak,
               section_name + " '" + group.selection.group_name + "' needs peak > 0 and 0 <= floor <= peak");
  return group;
}

std::vector<ScheduledLearningRateGroup> read_scheduled_groups(const YAML::Node& stage_node,
                                                              const std::string& section_name) {
  const YAML::Node groups_node = require_key(stage_node, section_name, "learning_rate_groups");
  require_rule(groups_node.IsSequence() && groups_node.size() > 0,
               section_name + " learning_rate_groups must be a non-empty list");
  std::vector<ScheduledLearningRateGroup> groups;
  std::set<std::string> group_names;
  for (const YAML::Node& group_node : groups_node) {
    groups.push_back(read_scheduled_group(group_node, section_name));
    require_rule(group_names.insert(groups.back().selection.group_name).second,
                 section_name + " repeats learning-rate group '" + groups.back().selection.group_name + "'");
  }
  return groups;
}

void read_stage_budget(const YAML::Node& stage_node, const std::string& section_name, DistillationStageConfig& stage) {
  const bool has_token_budget = static_cast<bool>(stage_node["budget_tokens"]);
  require_rule(has_token_budget != static_cast<bool>(stage_node["budget_steps"]),
               section_name + " needs exactly one of budget_tokens and budget_steps");
  if (has_token_budget) {
    const YAML::Node budget_node = stage_node["budget_tokens"];
    try {
      stage.budget_tokens = budget_node.as<std::int64_t>();
    } catch (const YAML::Exception&) {
      throw std::invalid_argument(section_name + " budget_tokens must be an integer");
    }
    require_rule(stage.budget_tokens > 0, section_name + " budget_tokens must be positive");
    return;
  }
  stage.budget_steps = read_int(stage_node, section_name, "budget_steps");
  require_rule(stage.budget_steps > 0, section_name + " budget_steps must be positive");
}

void read_stage_objective(const YAML::Node& stage_node, const std::string& section_name,
                          DistillationStageConfig& stage) {
  stage.objective = read_objective(stage_node, section_name);
  const bool matches_layers = stage.objective == DistillationObjective::LayerOutputMatching;
  require_rule(matches_layers == static_cast<bool>(stage_node["comparison_point"]),
               section_name + " sets comparison_point exactly when its objective is layer_output_matching");
  if (matches_layers) {
    stage.comparison_point = parse_mixer_comparison_point(read_text(stage_node, section_name, "comparison_point"));
  }
}

void read_stage_dropouts(const YAML::Node& stage_node, const std::string& section_name,
                         DistillationStageConfig& stage) {
  stage.embedding_dropout = read_stage_dropout(stage_node, section_name, "embedding_dropout");
  stage.residual_dropout = read_stage_dropout(stage_node, section_name, "residual_dropout");
  stage.attention_dropout = read_stage_dropout(stage_node, section_name, "attention_dropout");
  const bool has_dropout = stage.embedding_dropout > 0.0f || stage.residual_dropout > 0.0f ||
                           stage.attention_dropout > 0.0f;
  require_rule(!(has_dropout && stage.objective == DistillationObjective::LayerOutputMatching),
               section_name + " is teacher-forced layer matching, which runs with dropout off");
}

void read_stage_optimizer(const YAML::Node& stage_node, const std::string& section_name,
                          DistillationStageConfig& stage) {
  stage.warmup_steps = read_optional_int(stage_node, section_name, "warmup_steps", 0);
  stage.weight_decay = read_double(stage_node, section_name, "weight_decay");
  stage.gradient_clip_norm = read_double(stage_node, section_name, "gradient_clip_norm");
  stage.loss_scale = read_optional_double(stage_node, section_name, "loss_scale", 1.0);
  stage.log_every_steps = read_optional_int(stage_node, section_name, "log_every_steps", 10);
  stage.validate_every_steps = read_optional_int(stage_node, section_name, "validate_every_steps", 0);
  require_rule(stage.warmup_steps >= 0 && stage.weight_decay >= 0.0 && stage.gradient_clip_norm > 0.0 &&
                   stage.loss_scale > 0.0,
               section_name + " needs warmup_steps >= 0, weight_decay >= 0, gradient_clip_norm > 0, loss_scale > 0");
  require_rule(stage.log_every_steps > 0 && stage.validate_every_steps >= 0,
               section_name + " needs log_every_steps > 0 and validate_every_steps >= 0");
  stage.learning_rate_groups = read_scheduled_groups(stage_node, section_name);
}

// Issue #26 design: stage A runs at weight decay 0. Matching is a regression of
// the student mixer onto the teacher's fixed outputs; decay would pull the
// weights toward zero and away from those targets, so an exact transplant would
// drift off its own teacher (the wiring check) and a hard rule is safer than a
// default a recipe can quietly override.
void require_no_decay_in_layer_matching(const std::string& section_name, const DistillationStageConfig& stage) {
  if (stage.objective != DistillationObjective::LayerOutputMatching) {
    return;
  }
  require_rule(stage.weight_decay == 0.0,
               section_name + " is layer_output_matching, which runs at weight_decay 0 (Issue #26)");
  for (const ScheduledLearningRateGroup& group : stage.learning_rate_groups) {
    require_rule(group.weight_decay.value_or(0.0) == 0.0,
                 section_name + " learning-rate group '" + group.selection.group_name +
                     "' sets weight_decay; layer_output_matching runs at weight_decay 0 (Issue #26)");
  }
}

DistillationStageConfig read_stage(const YAML::Node& stage_node) {
  require_rule(stage_node.IsMap(), "each distillation stage must be a mapping");
  reject_unknown_keys(stage_node, "distillation stage", kStageKeys);
  DistillationStageConfig stage;
  stage.name = read_text(stage_node, "distillation stage", "name");
  require_rule(!stage.name.empty(), "a distillation stage needs a non-empty name");
  const std::string section_name = "distillation stage '" + stage.name + "'";
  stage.enabled = read_bool(stage_node, section_name, "enabled");
  read_stage_objective(stage_node, section_name, stage);
  read_stage_budget(stage_node, section_name, stage);
  read_stage_dropouts(stage_node, section_name, stage);
  read_stage_optimizer(stage_node, section_name, stage);
  require_no_decay_in_layer_matching(section_name, stage);
  return stage;
}

std::vector<DistillationStageConfig> read_stages(const YAML::Node& section) {
  const YAML::Node stages_node = require_key(section, "distillation", "stages");
  require_rule(stages_node.IsSequence() && stages_node.size() > 0, "distillation stages must be a non-empty list");
  std::vector<DistillationStageConfig> stages;
  std::set<std::string> stage_names;
  bool any_stage_enabled = false;
  for (const YAML::Node& stage_node : stages_node) {
    stages.push_back(read_stage(stage_node));
    require_rule(stage_names.insert(stages.back().name).second,
                 "distillation repeats stage name '" + stages.back().name + "'");
    any_stage_enabled = any_stage_enabled || stages.back().enabled;
  }
  require_rule(any_stage_enabled, "distillation needs at least one enabled stage");
  return stages;
}

DistillationStudentConfig read_student(const YAML::Node& section) {
  const YAML::Node student_node = require_key(section, "distillation", "student");
  reject_unknown_keys(student_node, "distillation student", kStudentKeys);
  DistillationStudentConfig student;
  student.mixer_name = read_text(student_node, "distillation student", "mixer");
  student.checkpoint_path = read_optional_text(student_node, "distillation student", "checkpoint_path", "");
  student.reinitialize_mixer_std =
      read_optional_double(student_node, "distillation student", "reinitialize_mixer_std", 0.0);
  require_rule(!student.mixer_name.empty(), "distillation student mixer must name a registered mixer");
  require_rule(student.reinitialize_mixer_std >= 0.0, "distillation student reinitialize_mixer_std must be >= 0");
  require_rule(student.reinitialize_mixer_std == 0.0 || student.checkpoint_path.empty(),
               "distillation student reinitialize_mixer_std applies to a transplant, not to a checkpoint");
  return student;
}

DistillationTeacherConfig read_teacher(const YAML::Node& section) {
  DistillationTeacherConfig teacher;
  if (!section["teacher"]) {
    return teacher;
  }
  reject_unknown_keys(section["teacher"], "distillation teacher", kTeacherKeys);
  teacher.checkpoint_path = read_optional_text(section["teacher"], "distillation teacher", "checkpoint_path", "");
  return teacher;
}

void read_run_settings(const YAML::Node& section, DistillationConfig& distillation) {
  distillation.micro_batch = read_int(section, "distillation", "micro_batch");
  distillation.accumulation_steps = read_int(section, "distillation", "accumulation_steps");
  distillation.seed = read_int(section, "distillation", "seed");
  distillation.resume = read_bool(section, "distillation", "resume");
  distillation.checkpoint_directory = read_text(section, "distillation", "checkpoint_directory");
  distillation.run_name = read_text(section, "distillation", "run_name");
  distillation.save_every_steps = read_int(section, "distillation", "save_every_steps");
  distillation.wall_clock_budget_seconds = read_double(section, "distillation", "wall_clock_budget_seconds");
  distillation.stop_after_steps = read_optional_int(section, "distillation", "stop_after_steps", 0);
  distillation.validation_block_count = read_optional_int(section, "distillation", "validation_block_count", 0);
  distillation.gradient_checkpointing =
      section["gradient_checkpointing"] ? read_bool(section, "distillation", "gradient_checkpointing") : false;
  distillation.cpu_optimizer_offload =
      section["cpu_optimizer_offload"] ? read_bool(section, "distillation", "cpu_optimizer_offload") : false;
  require_rule(distillation.micro_batch > 0 && distillation.accumulation_steps > 0 && distillation.seed >= 0,
               "distillation needs micro_batch > 0, accumulation_steps > 0 and seed >= 0");
  require_rule(distillation.save_every_steps > 0 && distillation.wall_clock_budget_seconds > 0.0,
               "distillation needs save_every_steps > 0 and wall_clock_budget_seconds > 0");
  require_rule(distillation.stop_after_steps >= 0 && distillation.validation_block_count >= 0,
               "distillation stop_after_steps and validation_block_count must be >= 0");
  require_rule(!distillation.checkpoint_directory.empty() && !distillation.run_name.empty(),
               "distillation checkpoint_directory and run_name must be non-empty");
}

}  // namespace

DistillationConfig read_distillation_section(const YAML::Node& section) {
  reject_unknown_keys(section, "distillation", kDistillationKeys);
  DistillationConfig distillation;
  distillation.student = read_student(section);
  distillation.teacher = read_teacher(section);
  read_run_settings(section, distillation);
  distillation.stages = read_stages(section);
  return distillation;
}

std::string distillation_objective_name(DistillationObjective objective) {
  switch (objective) {
    case DistillationObjective::LayerOutputMatching:
      return "layer_output_matching";
    case DistillationObjective::LogitKl:
      return "logit_kl";
    case DistillationObjective::CrossEntropy:
      return "cross_entropy";
  }
  return "unknown";
}

}  // namespace mixbench
