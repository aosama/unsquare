#pragma once

#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/distillation_config.hpp"
#include "mixbench/distillation_models.hpp"

namespace mixbench {

// What the teacher contributes to one micro-batch, computed outside autodiff
// and evaluated, so the student's gradient graph holds none of the teacher.
//   layer_output_matching: every layer's mixer input and its target output at
//                          the stage's comparison point.
//   logit_kl:              the teacher's logits (one array).
//   cross_entropy:         nothing.
struct TeacherSignals {
  std::vector<mlx::core::array> mixer_inputs;
  std::vector<mlx::core::array> layer_targets;
  std::vector<mlx::core::array> logits;
};

// The teacher always runs in eval mode, without dropout.
TeacherSignals compute_teacher_signals(const DistillationModel& teacher, const DistillationStageConfig& stage,
                                       const mlx::core::array& token_ids, mlx::core::StreamOrDevice stream = {},
                                       mlx::core::Dtype compute_dtype = mlx::core::float32);

struct StudentLossInputs {
  const DistillationStageConfig* stage = nullptr;
  Gpt2ModelSpec spec;
  NamedParameters frozen_parameters;
  std::vector<std::string> trainable_names;
  mlx::core::array token_ids;
  TeacherSignals teacher;
  mlx::core::StreamOrDevice stream;
  bool gradient_checkpointing = false;
  mlx::core::Dtype compute_dtype = mlx::core::float32;
};

// The function value_and_grad differentiates: trainable tensors in, and out
//   [0] the loss times the stage's loss_scale (what is differentiated),
//   [1] the unscaled loss (what is logged),
//   [2 + l] layer l's relMSE, for layer_output_matching only.
// Frozen tensors are held by handle; the trainable ones arrive as arguments.
class StudentDistillationLoss {
 public:
  explicit StudentDistillationLoss(StudentLossInputs inputs);
  std::vector<mlx::core::array> operator()(const std::vector<mlx::core::array>& trainable_values) const;

 private:
  NamedParameters student_parameters(const std::vector<mlx::core::array>& trainable_values) const;
  std::vector<mlx::core::array> layer_matching_losses(const NamedParameters& parameters) const;
  mlx::core::array whole_model_loss(const NamedParameters& parameters) const;

  StudentLossInputs inputs_;
};

}  // namespace mixbench
