#include "mixbench/adamw.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

namespace {

void validate_adamw_arguments(int step_index, float learning_rate, float weight_decay,
                              const AdamWHyperparameters& hyperparameters) {
  if (step_index < 1) {
    throw std::invalid_argument("AdamW step_index starts at 1, got " + std::to_string(step_index));
  }
  if (!std::isfinite(learning_rate) || !(learning_rate >= 0.0f) || !std::isfinite(weight_decay) ||
      !(weight_decay >= 0.0f)) {
    throw std::invalid_argument("AdamW learning rate and weight decay must be finite and >= 0");
  }
  if (!std::isfinite(hyperparameters.beta1) || !(hyperparameters.beta1 >= 0.0f && hyperparameters.beta1 < 1.0f) ||
      !std::isfinite(hyperparameters.beta2) || !(hyperparameters.beta2 >= 0.0f && hyperparameters.beta2 < 1.0f) ||
      !std::isfinite(hyperparameters.epsilon) || !(hyperparameters.epsilon >= 0.0f)) {
    throw std::invalid_argument("AdamW betas must be finite in [0, 1) and epsilon must be finite and >= 0");
  }
}

}  // namespace

AdamMoment zero_adam_moment(const mx::array& parameter, mx::StreamOrDevice stream) {
  return AdamMoment{mx::zeros(parameter.shape(), parameter.dtype(), stream),
                    mx::zeros(parameter.shape(), parameter.dtype(), stream)};
}

mx::array adamw_update(const mx::array& parameter, const mx::array& gradient, AdamMoment& moment, int step_index,
                       float learning_rate, float weight_decay, const AdamWHyperparameters& hyperparameters,
                       mx::StreamOrDevice stream) {
  validate_adamw_arguments(step_index, learning_rate, weight_decay, hyperparameters);
  const float one_minus_beta1 = 1.0f - hyperparameters.beta1;
  const float one_minus_beta2 = 1.0f - hyperparameters.beta2;
  const mx::array first_moment = mx::add(mx::multiply(moment.first_moment, mx::array(hyperparameters.beta1), stream),
                                         mx::multiply(gradient, mx::array(one_minus_beta1), stream), stream);
  const mx::array second_moment =
      mx::add(mx::multiply(moment.second_moment, mx::array(hyperparameters.beta2), stream),
              mx::multiply(mx::square(gradient, stream), mx::array(one_minus_beta2), stream), stream);
  moment.first_moment = first_moment;
  moment.second_moment = second_moment;

  // PyTorch corrects the moments from step 1. Leaving this off (the MLX default)
  // shrinks the first update by about 1-beta and will not match a PyTorch step.
  const float first_correction = learning_rate / (1.0f - std::pow(hyperparameters.beta1, step_index));
  const float second_correction = 1.0f / std::sqrt(1.0f - std::pow(hyperparameters.beta2, step_index));
  const mx::array adam_step =
      mx::divide(mx::multiply(first_moment, mx::array(first_correction), stream),
                 mx::add(mx::multiply(mx::sqrt(second_moment, stream), mx::array(second_correction), stream),
                         mx::array(hyperparameters.epsilon), stream),
                 stream);
  // Decoupled decay: scale the parameter, do not add weight_decay * parameter onto the gradient.
  const mx::array decayed =
      mx::multiply(parameter, mx::array(1.0f - learning_rate * weight_decay), stream);
  return mx::subtract(decayed, adam_step, stream);
}

}  // namespace mixbench
