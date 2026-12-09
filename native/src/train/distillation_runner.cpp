#include "mixbench/distillation_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "mixbench/distillation_calibration.hpp"
#include "mixbench/distillation_checkpoint.hpp"
#include "mixbench/distillation_log.hpp"
#include "mixbench/distillation_models.hpp"
#include "mixbench/distillation_optimizer_groups.hpp"
#include "mixbench/distillation_stage_plan.hpp"
#include "mixbench/distillation_step.hpp"
#include "mixbench/distillation_validation.hpp"
#include "mixbench/elapsed_time.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/token_blocks.hpp"
#include "mixbench/training_batches.hpp"
#include "mixbench/training_stop_signals.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

using SteadyClock = std::chrono::steady_clock;

// Everything the loop mutates between steps, so the helpers take one argument.
struct DistillationRun {
  const DistillationConfig& config;
  mx::Device device;
  mx::Dtype compute_dtype;
  TokenBlocks blocks;
  mx::array validation_blocks;
  DistillationPlan plan;
  int epoch_step_count;
  DistillationModels models;
  OptimizerMoments moments;
  ThroughputMeter log_meter;
  ThroughputMeter stage_meter;
  int completed_steps = 0;
  int steps_this_invocation = 0;
  double last_validation_loss = std::numeric_limits<double>::quiet_NaN();
  CompiledStageOptimizerGroups compiled_stage_groups;
  DistillationReport report;
};

// Where one step sits in the plan, resolved once per step.
struct StepPlace {
  const PlannedStage& planned;
  const DistillationStageConfig& stage;
  int stage_completed_steps;   // after this step
  bool finishes_stage() const { return stage_completed_steps == planned.step_count; }
};

mx::array validation_subset(const mx::array& validation_blocks, int validation_block_count) {
  const int block_count = validation_block_count == 0 ? validation_blocks.shape(0)
                                                      : std::min(validation_block_count, validation_blocks.shape(0));
  return mx::slice(validation_blocks, {0, 0}, {block_count, validation_blocks.shape(1)});
}

void restore_run(DistillationRun& run, std::ostream& output) {
  RestoredDistillation restored = restore_distillation(run.config, run.plan);
  run.models.student.parameters = std::move(restored.student);
  run.moments = std::move(restored.moments);
  run.completed_steps = restored.completed_steps;
  // Carried so a save before the next validation records the last real
  // validation loss instead of overwriting it with NaN.
  run.last_validation_loss = restored.last_validation_loss;
  write_progress_line(output, "resumed from " + distillation_latest_path(run.config).filename().string() +
                                  " at global step " + std::to_string(run.completed_steps));
}

// A fresh transplant only: a resumed run restores its trained tensors right after,
// and a student checkpoint is already past its start. The calibration batch is the
// first micro-batch of step 1, so the fit reads training text the run reads anyway.
void calibrate_fresh_student(DistillationRun& run, std::ostream& output) {
  if (run.config.resume || !run.config.student.checkpoint_path.empty()) {
    return;
  }
  const BatchSelection selection{run.config.micro_batch, run.config.accumulation_steps, run.config.seed};
  const mx::array calibration_tokens =
      micro_batches_for_step(run.blocks.train, 0, run.epoch_step_count, selection, run.device).front();
  if (calibrate_student_against_teacher(run.models, calibration_tokens, run.device)) {
    write_progress_line(output, "calibrated the student's mixers against the teacher on " +
                                    std::to_string(calibration_tokens.shape(0)) + " training blocks");
  }
}

DistillationRun prepare_run(const ExperimentConfig& experiment, std::ostream& output) {
  const DistillationConfig& config = require_distillation(experiment);
  const mx::Device device = device_of(experiment);
  TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  DistillationPlan plan = plan_distillation(config, blocks.block_length);
  const int epoch_step_count =
      steps_in_one_epoch(blocks.train.shape(0), config.micro_batch, config.accumulation_steps);
  mx::array validation_blocks = validation_subset(blocks.validation, config.validation_block_count);
  const std::int64_t tokens_per_step = plan.tokens_per_step;
  const mx::Device model_load_device = config.cpu_optimizer_offload ? mx::Device::cpu : device;
  if (config.cpu_optimizer_offload && device == mx::Device::gpu) {
    // Keep MLX's CUDA buffer cache tight on 4-6 GB GPUs so cached pool blocks
    // do not trigger OOM before free VRAM is reclaimed.
    mx::set_cache_limit(128ULL * 1024ULL * 1024ULL);
  }
  DistillationRun run{config,
                      device,
                      compute_dtype_of(experiment),
                      std::move(blocks),
                      std::move(validation_blocks),
                      std::move(plan),
                      epoch_step_count,
                      load_distillation_models(experiment, config, model_load_device),
                      OptimizerMoments{},
                      ThroughputMeter(tokens_per_step),
                      ThroughputMeter(tokens_per_step),
                      0,
                      0,
                      std::numeric_limits<double>::quiet_NaN(),
                      CompiledStageOptimizerGroups{},
                      DistillationReport{}};
  run.report.total_steps = run.plan.total_steps;
  calibrate_fresh_student(run, output);
  if (config.resume) {
    restore_run(run, output);
    run.report.completed_steps = run.completed_steps;
  }
  return run;
}

std::string stop_reason_before_step(const DistillationRun& run, SteadyClock::time_point started) {
  if (training_stop_requested()) {
    return "signal";
  }
  if (seconds_since(started) > run.config.wall_clock_budget_seconds) {
    return "time budget";
  }
  if (run.config.stop_after_steps > 0 && run.steps_this_invocation >= run.config.stop_after_steps) {
    return "stop_after_steps";
  }
  return "";
}

// A new stage starts with fresh Adam moments; a resumed one keeps the saved ones.
void open_stage_report(DistillationRun& run, const StepPlace& place, std::ostream& output) {
  if (!run.report.stages.empty() && run.report.stages.back().name == place.planned.name) {
    return;
  }
  if (place.stage_completed_steps == 1) {
    run.moments.by_name.clear();
  }
  run.compiled_stage_groups = compile_stage_optimizer_groups(run.models.student.parameters, place.stage);
  run.report.stages.push_back(DistillationStageReport{});
  run.report.stages.back().name = place.planned.name;
  run.stage_meter.take_tokens_per_second();
  write_progress_line(output, "stage " + place.planned.name + " (" + distillation_objective_name(place.stage.objective) +
                                  ") steps " + std::to_string(place.planned.step_count) + ", " +
                                  std::to_string(run.plan.tokens_per_step) + " tokens per step, starting at step " +
                                  std::to_string(place.stage_completed_steps - 1));
}

void record_step_loss(DistillationStageReport& stage_report, double mean_loss) {
  if (stage_report.completed_steps == 0) {
    stage_report.first_loss = mean_loss;
  }
  ++stage_report.completed_steps;
  stage_report.last_loss = mean_loss;
  stage_report.max_loss = std::max(stage_report.max_loss, mean_loss);
}

void log_step(DistillationRun& run, const StepPlace& place, const DistillationStepOutcome& outcome,
              const StageOptimizerStep& optimizer, std::ostream& output) {
  StepLogFields fields;
  fields.stage = &place.planned;
  fields.stage_completed_steps = place.stage_completed_steps;
  fields.completed_steps = run.completed_steps;
  fields.total_steps = run.plan.total_steps;
  fields.outcome = &outcome;
  fields.tokens_per_second = run.log_meter.take_tokens_per_second();
  fields.group_names = optimizer.group_names;
  fields.group_learning_rates = optimizer.group_learning_rates;
  write_progress_line(output, step_log_line(fields));
}

void record_validation_pass(DistillationRun& run, const StepPlace& place, std::ostream& output) {
  const DistillationValidation validation = validate_student(
      run.models.teacher, run.models.student, run.validation_blocks, run.config.micro_batch, output, run.device);
  run.last_validation_loss = validation.mean_negative_log_likelihood;
  run.report.stages.back().last_validation_perplexity = validation.perplexity;
  run.report.stages.back().last_validation_kl = validation.mean_teacher_student_kl;
  write_progress_line(output, validation_log_line(place.planned.name, place.stage_completed_steps, validation));
}

DistillationPosition position_after(const DistillationRun& run, const StepPlace& place) {
  return DistillationPosition{run.completed_steps, place.planned.name, place.stage_completed_steps,
                              run.last_validation_loss};
}

void close_stage(DistillationRun& run, const StepPlace& place, std::ostream& output) {
  DistillationStageReport& stage_report = run.report.stages.back();
  stage_report.tokens_per_second = run.stage_meter.take_tokens_per_second();
  save_distillation_checkpoint(distillation_stage_path(run.config, place.planned.name), run.models.student.parameters,
                               OptimizerMoments{}, position_after(run, place), run.config);
  std::ostringstream summary;
  summary << "stage " << place.planned.name << " done: " << stage_report.completed_steps
          << " steps this run, last loss " << stage_report.last_loss << ", max loss " << stage_report.max_loss
          << ", tok/s " << stage_report.tokens_per_second << ", saved "
          << distillation_stage_path(run.config, place.planned.name).filename().string();
  write_progress_line(output, summary.str());
}

// After an update: log, validate, save, and close the stage at its last step.
void finish_step(DistillationRun& run, const StepPlace& place, const DistillationStepOutcome& outcome,
                 const StageOptimizerStep& optimizer, std::ostream& output) {
  record_step_loss(run.report.stages.back(), outcome.mean_loss);
  if (place.stage_completed_steps % place.stage.log_every_steps == 0 || place.finishes_stage()) {
    log_step(run, place, outcome, optimizer, output);
  }
  const int validate_every = place.stage.validate_every_steps;
  if ((validate_every > 0 && place.stage_completed_steps % validate_every == 0) || place.finishes_stage()) {
    record_validation_pass(run, place, output);
  }
  if (run.completed_steps % run.config.save_every_steps == 0 || place.finishes_stage()) {
    save_distillation_checkpoint(distillation_latest_path(run.config), run.models.student.parameters, run.moments,
                                 position_after(run, place), run.config);
  }
  if (place.finishes_stage()) {
    close_stage(run, place, output);
  }
}

DistillationStepRequest step_request(const DistillationRun& run, const StepPlace& place,
                                     const StageOptimizerStep& optimizer, ProgressReporter& reporter) {
  DistillationStepRequest request;
  request.stage = &place.stage;
  request.teacher = &run.models.teacher;
  request.student_spec = run.models.student.spec;
  request.adamw = optimizer.adamw;
  request.reporter = &reporter;
  request.fraction_complete = static_cast<double>(run.completed_steps) / static_cast<double>(run.plan.total_steps);
  request.detail_prefix = "stage " + place.planned.name + " step " + std::to_string(place.stage_completed_steps) +
                          "/" + std::to_string(place.planned.step_count);
  request.gradient_checkpointing = run.config.gradient_checkpointing;
  request.cpu_optimizer_offload = run.config.cpu_optimizer_offload;
  request.compute_dtype = run.compute_dtype;
  return request;
}

StepPlace place_of_next_step(const DistillationRun& run) {
  const StageLocation location = locate_step(run.plan, run.completed_steps);
  const PlannedStage& planned = run.plan.stages[location.plan_index];
  return StepPlace{planned, run.config.stages[planned.config_index], location.step_in_stage + 1};
}

void run_one_step(DistillationRun& run, ProgressReporter& reporter, std::ostream& output) {
  const StepPlace place = place_of_next_step(run);
  open_stage_report(run, place, output);
  const StageOptimizerStep optimizer =
      stage_optimizer_step(run.compiled_stage_groups, place.stage, place.stage_completed_steps - 1,
                           place.planned.step_count);
  // Dropout draws from MLX's global key; reseeding it from (seed, step) makes a
  // resumed run draw exactly what an uninterrupted one would have.
  mx::random::seed(step_dropout_seed(run.config.seed, run.completed_steps));
  const BatchSelection selection{run.config.micro_batch, run.config.accumulation_steps, run.config.seed};
  const auto step_started = SteadyClock::now();
  const DistillationStepOutcome outcome = distillation_optimizer_step(
      run.models.student.parameters, run.moments,
      micro_batches_for_step(run.blocks.train, run.completed_steps, run.epoch_step_count, selection, run.device),
      step_request(run, place, optimizer, reporter), run.device);
  const double step_seconds = seconds_since(step_started);
  run.log_meter.count_step(step_seconds);
  run.stage_meter.count_step(step_seconds);
  ++run.completed_steps;
  ++run.steps_this_invocation;
  run.report.completed_steps = run.completed_steps;
  reporter.update(static_cast<double>(run.completed_steps) / static_cast<double>(run.plan.total_steps),
                  "stage " + place.planned.name + " step " + std::to_string(place.stage_completed_steps) + "/" +
                      std::to_string(place.planned.step_count));
  finish_step(run, place, outcome, optimizer, output);
}

// A stop in the middle of a stage still records the stage's rate and saves.
// A stop right after a stage's last step has nothing to add: close_stage already
// recorded that stage's rate and finish_step saved the latest checkpoint, and
// the stage meter it drained would read 0 tok/s.
void save_on_stop(DistillationRun& run, std::ostream& output) {
  if (run.steps_this_invocation == 0 || run.completed_steps >= run.plan.total_steps) {
    return;
  }
  const StageLocation last_location = locate_step(run.plan, run.completed_steps - 1);
  const PlannedStage& planned = run.plan.stages[last_location.plan_index];
  const StepPlace place{planned, run.config.stages[planned.config_index], last_location.step_in_stage + 1};
  if (place.finishes_stage()) {
    return;
  }
  run.report.stages.back().tokens_per_second = run.stage_meter.take_tokens_per_second();
  save_distillation_checkpoint(distillation_latest_path(run.config), run.models.student.parameters, run.moments,
                               position_after(run, place), run.config);
  write_progress_line(output, "saved " + distillation_latest_path(run.config).filename().string() + " at global step " +
                                  std::to_string(run.completed_steps));
}

}  // namespace

DistillationReport run_distillation(const ExperimentConfig& experiment, std::ostream& output) {
  // The wall-clock budget covers the whole invocation, loading included.
  const auto started = SteadyClock::now();
  apply_compute_config(experiment);
  DistillationRun run = prepare_run(experiment, output);
  write_progress_line(output, "distillation plan: " + std::to_string(run.plan.stages.size()) + " enabled stages, " +
                                  std::to_string(run.plan.total_steps) + " steps, " +
                                  std::to_string(run.plan.tokens_per_step) + " tokens per step");
  ProgressReporter reporter("distill", output, true);
  reporter.begin_at_fraction(static_cast<double>(run.completed_steps) / static_cast<double>(run.plan.total_steps));
  [[maybe_unused]] const TrainingStopSignals stop_signals;
  std::string stop_reason = "completed";
  while (run.completed_steps < run.plan.total_steps) {
    const std::string reason = stop_reason_before_step(run, started);
    if (!reason.empty()) {
      stop_reason = reason;
      break;
    }
    run_one_step(run, reporter, output);
  }
  save_on_stop(run, output);
  run.report.stop_reason = stop_reason;
  write_progress_line(output, "DISTILL done: " + stop_reason + ", global step " + std::to_string(run.completed_steps) +
                                  "/" + std::to_string(run.plan.total_steps));
  return run.report;
}

}  // namespace mixbench
