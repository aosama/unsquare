#include "mixbench/distillation_objective.hpp"

#include <utility>

#include "mixbench/distillation_losses.hpp"
#include "mixbench/logit_divergence.hpp"
#include "mixbench/mixer_comparison.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

Gpt2ForwardOptions stage_forward_options(const DistillationStageConfig& stage) {
  Gpt2ForwardOptions options;
  options.is_training = true;
  options.embedding_dropout_probability = stage.embedding_dropout;
  options.residual_dropout_probability = stage.residual_dropout;
  options.attention_dropout_probability = stage.attention_dropout;
  return options;
}

// After the projection the tap already holds the target; before it, use the
// single-pass pre-projection tap when the teacher mixer provides it, falling
// back to rerunning with an identity projection only when absent.
std::vector<mx::array> teacher_layer_targets(const DistillationModel& teacher, const DistillationStageConfig& stage,
                                             const Gpt2MixerTaps& taps, mx::StreamOrDevice stream) {
  if (stage.comparison_point == MixerComparisonPoint::AfterOutputProjection) {
    return taps.mixer_outputs;
  }
  if (taps.mixer_pre_projection_outputs.size() == taps.mixer_inputs.size()) {
    return taps.mixer_pre_projection_outputs;
  }
  std::vector<mx::array> layer_targets;
  for (std::size_t layer_index = 0; layer_index < taps.mixer_inputs.size(); ++layer_index) {
    layer_targets.push_back(mixer_output_at(teacher.spec, teacher.parameters, static_cast<int>(layer_index),
                                            taps.mixer_inputs[layer_index], stage.comparison_point, stream));
  }
  return layer_targets;
}

}  // namespace

TeacherSignals compute_teacher_signals(const DistillationModel& teacher, const DistillationStageConfig& stage,
                                       const mx::array& token_ids, mx::StreamOrDevice stream,
                                       mx::Dtype compute_dtype) {
  TeacherSignals signals;
  Gpt2ForwardOptions teacher_options;
  teacher_options.compute_dtype = compute_dtype;
  if (stage.objective == DistillationObjective::LayerOutputMatching) {
    // The tapped forward's logits are never evaluated, so MLX never computes
    // the 50257-wide head for this objective.
    const Gpt2TappedForward tapped =
        gpt2_logits_with_mixer_taps(teacher.spec, teacher.parameters, token_ids, teacher_options, stream);
    signals.mixer_inputs = tapped.taps.mixer_inputs;
    signals.layer_targets = teacher_layer_targets(teacher, stage, tapped.taps, stream);
  } else if (stage.objective == DistillationObjective::LogitKl) {
    signals.logits.push_back(gpt2_logits(teacher.spec, teacher.parameters, token_ids, teacher_options, stream));
  }
  std::vector<mx::array> teacher_tensors = signals.mixer_inputs;
  teacher_tensors.insert(teacher_tensors.end(), signals.layer_targets.begin(), signals.layer_targets.end());
  teacher_tensors.insert(teacher_tensors.end(), signals.logits.begin(), signals.logits.end());
  mx::eval(teacher_tensors);
  return signals;
}

StudentDistillationLoss::StudentDistillationLoss(StudentLossInputs inputs) : inputs_(std::move(inputs)) {}

NamedParameters StudentDistillationLoss::student_parameters(const std::vector<mx::array>& trainable_values) const {
  NamedParameters parameters = inputs_.frozen_parameters;
  for (std::size_t parameter_index = 0; parameter_index < inputs_.trainable_names.size(); ++parameter_index) {
    parameters.insert_or_assign(inputs_.trainable_names[parameter_index], trainable_values[parameter_index]);
  }
  return parameters;
}

std::vector<mx::array> StudentDistillationLoss::layer_matching_losses(const NamedParameters& parameters) const {
  std::vector<mx::array> layer_losses;
  for (std::size_t layer_index = 0; layer_index < inputs_.teacher.mixer_inputs.size(); ++layer_index) {
    const mx::array student_output =
        mixer_output_at(inputs_.spec, parameters, static_cast<int>(layer_index), inputs_.teacher.mixer_inputs[layer_index],
                        inputs_.stage->comparison_point, inputs_.stream);
    layer_losses.push_back(
        relative_mse_after_first_position(student_output, inputs_.teacher.layer_targets[layer_index], inputs_.stream));
  }
  return layer_losses;
}

mx::array StudentDistillationLoss::whole_model_loss(const NamedParameters& parameters) const {
  Gpt2ForwardOptions options = stage_forward_options(*inputs_.stage);
  options.gradient_checkpointing = inputs_.gradient_checkpointing;
  options.compute_dtype = inputs_.compute_dtype;
  if (inputs_.stage->objective == DistillationObjective::LogitKl) {
    const mx::array student_logits = gpt2_logits(inputs_.spec, parameters, inputs_.token_ids, options, inputs_.stream);
    return mean_teacher_student_kl(inputs_.teacher.logits.at(0), student_logits, inputs_.stream);
  }
  return language_model_mean_nll(inputs_.spec, parameters, inputs_.token_ids, options, inputs_.stream);
}

std::vector<mx::array> StudentDistillationLoss::operator()(const std::vector<mx::array>& trainable_values) const {
  const NamedParameters parameters = student_parameters(trainable_values);
  std::vector<mx::array> layer_losses;
  mx::array unscaled_loss = mx::array(0.0f);
  if (inputs_.stage->objective == DistillationObjective::LayerOutputMatching) {
    layer_losses = layer_matching_losses(parameters);
    for (const mx::array& layer_loss : layer_losses) {
      unscaled_loss = mx::add(unscaled_loss, layer_loss, inputs_.stream);
    }
  } else {
    unscaled_loss = whole_model_loss(parameters);
  }
  const mx::array scale = mx::array(static_cast<float>(inputs_.stage->loss_scale));
  // Order is the contract with distillation_step.cpp: scaled loss (differentiated), unscaled loss, layer losses.
  std::vector<mx::array> objective_losses = {mx::multiply(unscaled_loss, scale, inputs_.stream), unscaled_loss};
  objective_losses.insert(objective_losses.end(), layer_losses.begin(), layer_losses.end());
  return objective_losses;
}

}  // namespace mixbench
