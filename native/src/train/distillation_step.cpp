#include "mixbench/distillation_step.hpp"

#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "mixbench/distillation_objective.hpp"
#include "mixbench/gradient_accumulation.hpp"
#include "mixbench/gradient_clipping.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

struct MicroBatchResult {
  std::vector<mx::array> loss_outputs;  // StudentDistillationLoss's outputs
  std::vector<mx::array> gradients;
};

MicroBatchResult differentiate_micro_batch(const NamedParameters& student_parameters, const mx::array& token_ids,
                                           const DistillationStepRequest& request, mx::StreamOrDevice stream) {
  const std::vector<std::string>& trainable_names = request.adamw.trainable_names;
  StudentLossInputs inputs{request.stage,
                           request.student_spec,
                           frozen_parameters(student_parameters, trainable_names),
                           trainable_names,
                           token_ids,
                           compute_teacher_signals(*request.teacher, *request.stage, token_ids, stream,
                                                   request.compute_dtype),
                           stream,
                           request.gradient_checkpointing,
                           request.compute_dtype};
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)> loss_function(
      StudentDistillationLoss(std::move(inputs)));
  std::vector<int> argument_numbers(trainable_names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  auto outputs_and_gradients =
      mx::value_and_grad(loss_function, argument_numbers)(trainable_values(student_parameters, trainable_names));
  return MicroBatchResult{std::move(outputs_and_gradients.first), std::move(outputs_and_gradients.second)};
}

// Adds this micro-batch's unscaled loss (output 1) and layer losses (outputs 2..)
// to the running means.
void accumulate_logged_losses(const std::vector<mx::array>& loss_outputs, double micro_batch_count,
                              DistillationStepOutcome& outcome) {
  outcome.mean_loss += static_cast<double>(read_scalar_float(loss_outputs[1])) / micro_batch_count;
  outcome.mean_layer_losses.resize(loss_outputs.size() - 2, 0.0);
  for (std::size_t layer_index = 0; layer_index + 2 < loss_outputs.size(); ++layer_index) {
    outcome.mean_layer_losses[layer_index] +=
        static_cast<double>(read_scalar_float(loss_outputs[layer_index + 2])) / micro_batch_count;
  }
}

void report_micro_batch(const DistillationStepRequest& request, std::size_t micro_index, std::size_t micro_count) {
  if (request.reporter != nullptr) {
    request.reporter->update(request.fraction_complete, request.detail_prefix + " micro " +
                                                            std::to_string(micro_index + 1) + "/" +
                                                            std::to_string(micro_count));
  }
}

}  // namespace

DistillationStepOutcome distillation_optimizer_step(NamedParameters& student_parameters, OptimizerMoments& moments,
                                                    const std::vector<mx::array>& micro_batches,
                                                    const DistillationStepRequest& request, mx::StreamOrDevice stream) {
  if (micro_batches.empty() || request.stage == nullptr || request.teacher == nullptr) {
    throw std::invalid_argument("a distillation step needs micro-batches, a stage and a teacher");
  }
  const float micro_batch_count = static_cast<float>(micro_batches.size());
  std::vector<mx::array> accumulated_gradients;
  DistillationStepOutcome outcome;
  const mx::StreamOrDevice optimizer_stream = request.cpu_optimizer_offload ? mx::Device::cpu : stream;
  for (std::size_t micro_index = 0; micro_index < micro_batches.size(); ++micro_index) {
    report_micro_batch(request, micro_index, micro_batches.size());
    const MicroBatchResult micro_result =
        differentiate_micro_batch(student_parameters, micro_batches[micro_index], request, stream);
    if (request.cpu_optimizer_offload) {
      std::vector<mx::array> micro_eval = micro_result.gradients;
      micro_eval.insert(micro_eval.end(), micro_result.loss_outputs.begin() + 1, micro_result.loss_outputs.end());
      mx::eval(micro_eval);
      add_scaled_gradient(accumulated_gradients, micro_result.gradients, micro_batch_count, optimizer_stream);
      mx::eval(accumulated_gradients);
      mx::clear_cache();
    } else {
      add_scaled_gradient(accumulated_gradients, micro_result.gradients, micro_batch_count, stream);
      // Evaluate gradients and all logged loss scalars in a single GPU sync barrier
      // instead of flushing once per layer loss (up to 13 syncs per micro-batch).
      std::vector<mx::array> eval_batch = accumulated_gradients;
      eval_batch.insert(eval_batch.end(), micro_result.loss_outputs.begin() + 1, micro_result.loss_outputs.end());
      mx::eval(eval_batch);
    }
    accumulate_logged_losses(micro_result.loss_outputs, micro_batch_count, outcome);
  }
  clip_gradients_by_global_norm(accumulated_gradients, static_cast<float>(request.stage->gradient_clip_norm),
                                optimizer_stream);
  apply_grouped_adamw(student_parameters, moments, accumulated_gradients, request.adamw, optimizer_stream);
  if (request.cpu_optimizer_offload) {
    mx::clear_cache();
  }
  return outcome;
}

}  // namespace mixbench
