#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

// softplus^-1(y) = log(expm1(y)); expm1 keeps it exact for the small y (about 7e-4 for a 1024-token
// half-life) where exp(y) - 1 would lose most of its digits, while bypassing expm1 for large y
// prevents overflow to +inf when shortest_half_life_tokens is very small.
double inverse_softplus(double softplus_value) {
  if (softplus_value > 40.0) {
    return softplus_value;
  }
  return std::log(std::expm1(softplus_value));
}

mx::array per_head_decay_bias(const GatedDeltaSettings& settings, int head_count, mx::StreamOrDevice stream) {
  std::vector<float> decay_biases(static_cast<std::size_t>(head_count));
  for (int head_index = 0; head_index < head_count; ++head_index) {
    // With A = 1, -log(alpha) = softplus(dt_bias) and alpha^h = 1/2 means -log(alpha) = ln 2 / h.
    const double decay_per_token = std::log(2.0) / initial_half_life_tokens(settings, head_index, head_count);
    decay_biases[static_cast<std::size_t>(head_index)] = static_cast<float>(inverse_softplus(decay_per_token));
  }
  return mx::copy(mx::array(decay_biases.begin(), {head_count}, mx::float32), stream);
}

}  // namespace

double initial_half_life_tokens(const GatedDeltaSettings& settings, int head_index, int head_count) {
  if (head_count < 1 || head_index < 0 || head_index >= head_count) {
    throw std::invalid_argument("head_index must lie in [0, head_count)");
  }
  const double spread_fraction =
      head_count == 1 ? 0.5 : static_cast<double>(head_index) / static_cast<double>(head_count - 1);
  return settings.shortest_half_life_tokens *
         std::pow(settings.longest_half_life_tokens / settings.shortest_half_life_tokens, spread_fraction);
}

GatedDeltaParameters make_gated_delta_parameters(const GatedDeltaSettings& settings, int d_model, int head_count,
                                                 mx::StreamOrDevice stream) {
  validate_gated_delta_settings(settings);
  if (d_model < 1 || head_count < 1) {
    throw std::invalid_argument("gated_delta parameters need a positive d_model and head count");
  }
  const double write_strength = settings.initial_write_strength;
  const float write_bias = static_cast<float>(std::log(write_strength / (1.0 - write_strength)));
  return GatedDeltaParameters{
      mx::zeros({d_model, head_count}, mx::float32, stream),
      per_head_decay_bias(settings, head_count, stream),
      // A_log = 0 puts every head's half-life in dt_bias alone, so W_a x moves log(alpha) through
      // softplus' = sigmoid(dt_bias), the same small, scale-free sensitivity Mamba's dt has.
      mx::zeros({head_count}, mx::float32, stream),
      mx::zeros({d_model, head_count}, mx::float32, stream),
      mx::full({head_count}, write_bias, mx::float32, stream),
      mx::full({head_count}, static_cast<float>(settings.initial_readout_scale), mx::float32, stream),
      mx::zeros({d_model, d_model}, mx::float32, stream)};
}

GatedDeltaParameters read_gated_delta_parameters(const NamedParameters& parameters, const std::string& prefix,
                                                 int d_model, int head_count) {
  const mx::Shape input_projection_shape{d_model, head_count};
  const mx::Shape per_head_shape{head_count};
  return GatedDeltaParameters{
      require_parameter(parameters, prefixed_name(prefix, kDecayGateWeightName), input_projection_shape),
      require_parameter(parameters, prefixed_name(prefix, kDecayGateBiasName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kDecayRateLogName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kWriteGateWeightName), input_projection_shape),
      require_parameter(parameters, prefixed_name(prefix, kWriteGateBiasName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kReadoutScaleName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kOutputGateWeightName), {d_model, d_model})};
}

void add_gated_delta_parameters(NamedParameters& destination, const std::string& prefix,
                                const GatedDeltaParameters& gate_parameters) {
  NamedParameters added;
  added.emplace(kDecayGateWeightName, gate_parameters.decay_gate_weight);
  added.emplace(kDecayGateBiasName, gate_parameters.decay_gate_bias);
  added.emplace(kDecayRateLogName, gate_parameters.decay_rate_log);
  added.emplace(kWriteGateWeightName, gate_parameters.write_gate_weight);
  added.emplace(kWriteGateBiasName, gate_parameters.write_gate_bias);
  added.emplace(kReadoutScaleName, gate_parameters.readout_scale);
  added.emplace(kOutputGateWeightName, gate_parameters.output_gate_weight);
  add_with_prefix(destination, prefix, added);
}

}  // namespace mixbench::gated_deltanet
