#include "mixbench/trainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/elapsed_time.hpp"
#include "mixbench/gradient_accumulation.hpp"
#include "mixbench/gradient_clipping.hpp"
#include "mixbench/grouped_adamw.hpp"
#include "mixbench/lr_schedule.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/parameter_roles.hpp"
#include "mixbench/perplexity.hpp"
#include "mixbench/token_blocks.hpp"
#include "mixbench/training_batches.hpp"
#include "mixbench/training_stop_signals.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// Frozen weights are captured by handle. Trainable weights arrive as arguments
// so value_and_grad can see them; they are not also captured.
class MeanTokenLoss {
 public:
  MeanTokenLoss(Gpt2ModelSpec spec, NamedParameters frozen_parameters, std::vector<std::string> trainable_names,
                mx::array token_ids, Gpt2ForwardOptions options, mx::StreamOrDevice stream)
      : spec_(std::move(spec)),
        frozen_parameters_(std::move(frozen_parameters)),
        trainable_names_(std::move(trainable_names)),
        token_ids_(std::move(token_ids)),
        options_(options),
        stream_(std::move(stream)) {}

  mx::array operator()(const std::vector<mx::array>& trainable_values) const {
    NamedParameters forward_parameters = frozen_parameters_;
    for (std::size_t parameter_index = 0; parameter_index < trainable_names_.size(); ++parameter_index) {
      forward_parameters.insert_or_assign(trainable_names_[parameter_index], trainable_values[parameter_index]);
    }
    return language_model_mean_nll(spec_, forward_parameters, token_ids_, options_, stream_);
  }

 private:
  Gpt2ModelSpec spec_;
  NamedParameters frozen_parameters_;
  std::vector<std::string> trainable_names_;
  mx::array token_ids_;
  Gpt2ForwardOptions options_;
  mx::StreamOrDevice stream_;
};

struct MicroBatchDerivative {
  mx::array loss;
  std::vector<mx::array> gradients;
};

MicroBatchDerivative differentiate_micro_batch(const NamedParameters& parameters, const Gpt2ModelSpec& spec,
                                               const Gpt2ForwardOptions& options, const mx::array& token_ids,
                                               const std::vector<std::string>& trainable_names,
                                               mx::StreamOrDevice stream) {
  const std::vector<mx::array> primals = trainable_values(parameters, trainable_names);
  std::vector<int> argument_numbers(trainable_names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  MeanTokenLoss loss(spec, frozen_parameters(parameters, trainable_names), trainable_names, token_ids, options, stream);
  const std::function<mx::array(const std::vector<mx::array>&)> loss_function(loss);
  const auto loss_and_gradient = mx::value_and_grad(loss_function, argument_numbers)(primals);
  return MicroBatchDerivative{loss_and_gradient.first, loss_and_gradient.second};
}

std::vector<ParameterGroupSelection> group_selections(const std::vector<ScaledLearningRateGroup>& groups) {
  std::vector<ParameterGroupSelection> selections;
  for (const ScaledLearningRateGroup& group : groups) {
    selections.push_back(group.selection);
  }
  return selections;
}

std::vector<std::string> grouped_trainable_names(const NamedParameters& parameters,
                                                 const std::vector<ScaledLearningRateGroup>& groups) {
  std::vector<std::string> trainable_names;
  for (const GroupedParameterName& grouped : assign_parameter_groups(parameters, group_selections(groups))) {
    trainable_names.push_back(grouped.parameter_name);
  }
  return trainable_names;
}

// The rate is the schedule's float rate times the group's scale, multiplied in
// float, as the pre-group trainer did, so default groups give identical updates.
GroupedAdamWStep grouped_step(const NamedParameters& parameters, const OptimizerStepRequest& request) {
  GroupedAdamWStep step;
  for (const GroupedParameterName& grouped :
       assign_parameter_groups(parameters, group_selections(request.learning_rate_groups))) {
    step.trainable_names.push_back(grouped.parameter_name);
    const ScaledLearningRateGroup& group = request.learning_rate_groups[grouped.group_index];
    step.learning_rates.push_back(request.learning_rate * static_cast<float>(group.learning_rate_scale));
    step.weight_decays.push_back(group.weight_decay ? static_cast<float>(*group.weight_decay) : request.weight_decay);
  }
  step.adam_step_index = request.adam_step_index;
  step.adam = request.adam;
  return step;
}

std::vector<mx::array> batches_for_step(const mx::array& train_blocks, int completed_steps, int epoch_step_count,
                                        const TrainingRunConfig& training, mx::StreamOrDevice stream) {
  return micro_batches_for_step(train_blocks, completed_steps, epoch_step_count,
                                BatchSelection{training.micro_batch, training.accumulation_steps, training.seed},
                                stream);
}

Gpt2ForwardOptions training_forward_options(const TrainingRunConfig& training) {
  // The configured dropout applies on every step. The Python trainer left the
  // loaded model in eval, so its first epoch ran with dropout off; that is not copied.
  Gpt2ForwardOptions options;
  options.is_training = true;
  options.embedding_dropout_probability = training.embedding_dropout;
  options.residual_dropout_probability = training.residual_dropout;
  options.attention_dropout_probability = training.attention_dropout;
  return options;
}

// Everything a training run mutates between steps, kept together so the step
// helpers take one argument instead of six out-parameters.
struct TrainingRun {
  mx::Device device = mx::Device::cpu;
  ImportedGpt2 model;
  Gpt2ModelSpec spec;
  OptimizerMoments moments;
  int completed_steps = 0;
  int bad_epochs = 0;
  double best_validation_loss = std::numeric_limits<double>::infinity();
};

TrainingCheckpoint checkpoint_from(const TrainingRun& run, int epoch_step_count, const std::string& run_name) {
  TrainingCheckpoint checkpoint;
  checkpoint.parameters = run.model.parameters;
  checkpoint.moments = run.moments;
  checkpoint.completed_steps = run.completed_steps;
  checkpoint.epoch = epoch_step_count == 0 ? 0 : run.completed_steps / epoch_step_count;
  checkpoint.bad_epochs = run.bad_epochs;
  checkpoint.best_validation_loss = run.best_validation_loss;
  checkpoint.run_name = run_name;
  return checkpoint;
}

void save_latest(const TrainingRunConfig& training, const TrainingCheckpoint& checkpoint) {
  save_training_checkpoint(latest_checkpoint_path(training.checkpoint_directory, training.run_name), checkpoint);
}

bool validation_should_stop(TrainingRun& run, const mx::array& validation_blocks, const TrainingRunConfig& training,
                            int epoch_step_count, bool count_toward_early_stopping, std::ostream& output) {
  const PerplexityMeasurement measurement =
      measure_perplexity(run.spec, run.model.parameters, validation_blocks, training.micro_batch, output, run.device);
  std::ostringstream validation_line;
  // The epoch just trained, numbered from 0 like the step lines. completed_steps
  // has already moved past it, so a plain division would label it one higher.
  const int validated_epoch = (run.completed_steps - 1) / epoch_step_count;
  validation_line << "epoch " << validated_epoch << " val loss "
                  << measurement.mean_negative_log_likelihood << " (ppl " << measurement.perplexity << ")";
  write_progress_line(output, validation_line.str());
  if (measurement.mean_negative_log_likelihood < run.best_validation_loss) {
    run.best_validation_loss = measurement.mean_negative_log_likelihood;
    run.bad_epochs = 0;
    save_training_checkpoint(best_checkpoint_path(training.checkpoint_directory, training.run_name),
                             checkpoint_from(run, epoch_step_count, training.run_name));
    write_progress_line(output, "saved best");
    return false;
  }
  if (!count_toward_early_stopping) {
    return false;
  }
  ++run.bad_epochs;
  return run.bad_epochs >= training.early_stop_patience;
}

void restore_resume(const TrainingRunConfig& training, TrainingRun& run, std::ostream& output) {
  const std::filesystem::path latest = latest_checkpoint_path(training.checkpoint_directory, training.run_name);
  const std::filesystem::path best = best_checkpoint_path(training.checkpoint_directory, training.run_name);
  const std::filesystem::path resume_checkpoint_path =
      std::filesystem::is_regular_file(latest) ? latest : std::filesystem::is_regular_file(best) ? best : "";
  if (resume_checkpoint_path.empty()) {
    throw std::runtime_error("resume requested but no checkpoint was found for " + training.run_name);
  }
  const TrainingCheckpoint checkpoint = load_training_checkpoint(resume_checkpoint_path);
  if (checkpoint.run_name != training.run_name) {
    throw std::invalid_argument("cannot resume: checkpoint belongs to run '" + checkpoint.run_name + "', not '" +
                                training.run_name + "'");
  }
  run.model.parameters = checkpoint.parameters;
  run.moments = checkpoint.moments;
  run.completed_steps = checkpoint.completed_steps;
  run.bad_epochs = checkpoint.bad_epochs;
  run.best_validation_loss = checkpoint.best_validation_loss;
  if (run.completed_steps > 0) {
    for (const std::string& parameter_name : grouped_trainable_names(run.model.parameters, training.learning_rate_groups)) {
      if (!run.moments.by_name.contains(parameter_name)) {
        throw std::invalid_argument("resume checkpoint is missing the Adam moment for '" + parameter_name + "'");
      }
    }
  }
  write_progress_line(output, "resumed from " + resume_checkpoint_path.filename().string() + " at step " +
                                  std::to_string(run.completed_steps));
}

TrainingRun prepare_training_run(const ExperimentConfig& experiment, const TrainingRunConfig& training,
                                 std::ostream& output) {
  TrainingRun run;
  run.device = device_of(experiment);
  const std::shared_ptr<const TokenMixer> mixer = mixer_for_experiment(experiment, training.mixer_name);
  if (training.resume) {
    restore_resume(training, run, output);
    // Reading shapes directly from the checkpoint avoids importing HF weights only to discard them.
    run.model.architecture = read_gpt2_architecture(run.model.parameters, require_gpt2_source(experiment).head_count);
  } else {
    run.model = load_gpt2_with_mixer(experiment, *mixer, run.device);
  }
  run.spec = Gpt2ModelSpec{run.model.architecture, mixer};
  return run;
}

// Empty while training may continue; otherwise why it must stop before the next step.
std::string stop_reason_before_step(const TrainingRunConfig& training,
                                    std::chrono::steady_clock::time_point training_started) {
  if (training_stop_requested()) {
    return "signal";
  }
  if (seconds_since(training_started) > training.wall_clock_budget_seconds) {
    return "time budget";
  }
  return "";
}

void log_step(int completed_steps, int epoch, float mean_loss, float learning_rate, std::ostream& output) {
  std::ostringstream step_line;
  step_line << "step " << completed_steps << " epoch " << epoch << " loss " << mean_loss << " lr " << std::scientific
            << std::setprecision(2) << learning_rate;
  write_progress_line(output, step_line.str());
}

// After an optimizer step: log, validate at an epoch end, then save the latest
// checkpoint. Saving after validation means a resume from this step carries the
// epoch's validation result and early-stop count instead of skipping them.
// Returns true when early stopping triggers.
bool finish_step(TrainingRun& run, const mx::array& validation_blocks, const TrainingRunConfig& training,
                 int epoch_step_count, float mean_loss, float learning_rate, std::ostream& output) {
  const int epoch = (run.completed_steps - 1) / epoch_step_count;
  if (run.completed_steps % training.log_every_steps == 0) {
    log_step(run.completed_steps, epoch, mean_loss, learning_rate, output);
  }
  const bool epoch_finished = run.completed_steps % epoch_step_count == 0;
  const bool should_stop =
      epoch_finished && validation_should_stop(run, validation_blocks, training, epoch_step_count, true, output);
  if (run.completed_steps % training.save_every_steps == 0) {
    save_latest(training, checkpoint_from(run, epoch_step_count, training.run_name));
  }
  return should_stop;
}

OptimizerStepRequest step_request(const Gpt2ModelSpec& spec, const TrainingRunConfig& training, int completed_steps,
                                  int total_steps) {
  LearningRateSchedule schedule;
  schedule.warmup_steps = training.warmup_steps;
  schedule.peak = training.learning_rate_peak;
  schedule.floor = training.learning_rate_floor;
  OptimizerStepRequest request;
  request.spec = spec;
  request.forward_options = training_forward_options(training);
  request.learning_rate_groups = training.learning_rate_groups;
  request.learning_rate = static_cast<float>(learning_rate_at_step(completed_steps, total_steps, schedule));
  request.weight_decay = static_cast<float>(training.weight_decay);
  request.gradient_clip_norm = static_cast<float>(training.gradient_clip_norm);
  request.adam_step_index = completed_steps + 1;
  return request;
}

}  // namespace

std::string training_micro_detail(int micro_number, int micro_count, int completed_steps, int total_steps, int epoch) {
  return "micro " + std::to_string(micro_number) + "/" + std::to_string(micro_count) + " step " +
         std::to_string(completed_steps) + "/" + std::to_string(total_steps) + " epoch " + std::to_string(epoch);
}

std::string training_step_detail(int completed_steps, int total_steps, int epoch, float mean_loss) {
  std::ostringstream detail;
  detail << std::fixed << std::setprecision(4) << "step " << completed_steps << "/" << total_steps << " epoch "
         << epoch << " loss " << mean_loss;
  return detail.str();
}

OptimizerStepOutcome one_optimizer_step(NamedParameters& parameters, OptimizerMoments& moments,
                                        const std::vector<mx::array>& token_batches,
                                        const OptimizerStepRequest& request, const StepProgress& progress,
                                        mx::StreamOrDevice stream) {
  if (token_batches.empty()) {
    throw std::invalid_argument("an optimizer step needs at least one micro-batch");
  }
  const GroupedAdamWStep grouped_adamw_step = grouped_step(parameters, request);
  const std::vector<std::string>& trainable_names = grouped_adamw_step.trainable_names;
  const float accumulation_scale = static_cast<float>(token_batches.size());
  std::vector<mx::array> accumulated_gradients;
  double loss_sum = 0.0;
  for (std::size_t batch_index = 0; batch_index < token_batches.size(); ++batch_index) {
    if (progress.reporter != nullptr && progress.total_steps > 0) {
      const double fraction = static_cast<double>(progress.completed_steps) / static_cast<double>(progress.total_steps);
      progress.reporter->update(fraction, training_micro_detail(static_cast<int>(batch_index) + 1,
                                                                static_cast<int>(token_batches.size()),
                                                                progress.completed_steps, progress.total_steps,
                                                                progress.epoch));
    }
    const MicroBatchDerivative derivative =
        differentiate_micro_batch(parameters, request.spec, request.forward_options, token_batches[batch_index],
                                  trainable_names, stream);
    loss_sum += static_cast<double>(read_scalar_float(derivative.loss)) / static_cast<double>(token_batches.size());
    add_scaled_gradient(accumulated_gradients, derivative.gradients, accumulation_scale, stream);
    mx::eval(accumulated_gradients);
  }
  clip_gradients_by_global_norm(accumulated_gradients, request.gradient_clip_norm, stream);
  apply_grouped_adamw(parameters, moments, accumulated_gradients, grouped_adamw_step, stream);
  return OptimizerStepOutcome{static_cast<float>(loss_sum)};
}

TrainingReport run_training(const ExperimentConfig& experiment, std::ostream& output) {
  // The budget covers the whole invocation, loading included. Starting the clock
  // just before the loop let two steady_clock reads one 24 MHz tick apart return
  // the same time, so a 1e-9 s budget sometimes ran a step (a flaky test).
  const auto training_started = std::chrono::steady_clock::now();
  apply_compute_config(experiment);
  const TrainingRunConfig& training = require_training_run(experiment);
  mx::random::seed(static_cast<std::uint64_t>(training.seed));
  const TokenBlocks blocks = load_token_blocks(require_token_data(experiment).tokens_path);
  TrainingRun run = prepare_training_run(experiment, training, output);
  const int epoch_step_count = steps_in_one_epoch(blocks.train.shape(0), training.micro_batch, training.accumulation_steps);
  const int total_steps = epoch_step_count * training.max_epochs;
  write_progress_line(output, "train blocks " + std::to_string(blocks.train.shape(0)) + " validation blocks " +
                                  std::to_string(blocks.validation.shape(0)) + " steps/epoch " +
                                  std::to_string(epoch_step_count));
  ProgressReporter reporter("train", output, true);
  // A resume starts part-way through, so the ETA must be measured on this run's progress only.
  reporter.begin_at_fraction(static_cast<double>(std::min(run.completed_steps, total_steps)) /
                             static_cast<double>(total_steps));
  [[maybe_unused]] const TrainingStopSignals stop_signals;
  std::string stop_reason = "completed";
  while (run.completed_steps < total_steps) {
    stop_reason = stop_reason_before_step(training, training_started);
    if (!stop_reason.empty()) {
      break;
    }
    stop_reason = "completed";
    // Per-step dropout seeding matches distillation_runner so a resumed run draws
    // the exact same dropout masks as an uninterrupted run.
    mx::random::seed(step_dropout_seed(training.seed, run.completed_steps));
    const int epoch = run.completed_steps / epoch_step_count;
    const OptimizerStepRequest request = step_request(run.spec, training, run.completed_steps, total_steps);
    const OptimizerStepOutcome outcome = one_optimizer_step(
        run.model.parameters, run.moments,
        batches_for_step(blocks.train, run.completed_steps, epoch_step_count, training, run.device), request,
        StepProgress{&reporter, run.completed_steps, total_steps, epoch}, run.device);
    ++run.completed_steps;
    reporter.update(static_cast<double>(run.completed_steps) / static_cast<double>(total_steps),
                    training_step_detail(run.completed_steps, total_steps, epoch, outcome.mean_loss));
    if (finish_step(run, blocks.validation, training, epoch_step_count, outcome.mean_loss, request.learning_rate,
                    output)) {
      stop_reason = "early stop";
      break;
    }
  }
  // Mid-epoch budget stops record a validation measurement (and save a new best)
  // without incrementing bad_epochs, so resuming to finish the epoch cannot double-count it.
  if (stop_reason == "time budget" && run.completed_steps % epoch_step_count != 0) {
    validation_should_stop(run, blocks.validation, training, epoch_step_count, false, output);
  }
  save_latest(training, checkpoint_from(run, epoch_step_count, training.run_name));
  std::ostringstream done_line;
  done_line << "TRAIN done: " << stop_reason << ", steps " << run.completed_steps << ", best val loss "
            << run.best_validation_loss;
  write_progress_line(output, done_line.str());
  return TrainingReport{run.completed_steps, run.best_validation_loss, stop_reason};
}

}  // namespace mixbench
