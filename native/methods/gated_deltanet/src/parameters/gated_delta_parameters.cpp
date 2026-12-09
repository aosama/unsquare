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
  const bool has_window_gate = settings.window_size > 0;
  const float window_logit = static_cast<float>(
      std::log(settings.window_gate_initial_value / (1.0 - settings.window_gate_initial_value)));
  return GatedDeltaParameters{
      mx::zeros({d_model, head_count}, mx::float32, stream),
      per_head_decay_bias(settings, head_count, stream),
      // A_log = 0 puts every head's half-life in dt_bias alone, so W_a x moves log(alpha) through
      // softplus' = sigmoid(dt_bias), the same small, scale-free sensitivity Mamba's dt has.
      mx::zeros({head_count}, mx::float32, stream),
      mx::zeros({d_model, head_count}, mx::float32, stream),
      mx::full({head_count}, write_bias, mx::float32, stream),
      mx::full({head_count}, static_cast<float>(settings.initial_readout_scale), mx::float32, stream),
      mx::zeros({d_model, d_model}, mx::float32, stream),
      has_window_gate,
      has_window_gate ? mx::full({head_count}, window_logit, mx::float32, stream) : mx::array(0.0f)};
}

GatedDeltaParameters read_gated_delta_parameters(const NamedParameters& parameters, const std::string& prefix,
                                                 int d_model, int head_count, bool expect_window_gate) {
  const mx::Shape input_projection_shape{d_model, head_count};
  const mx::Shape per_head_shape{head_count};
  return GatedDeltaParameters{
      require_parameter(parameters, prefixed_name(prefix, kDecayGateWeightName), input_projection_shape),
      require_parameter(parameters, prefixed_name(prefix, kDecayGateBiasName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kDecayRateLogName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kWriteGateWeightName), input_projection_shape),
      require_parameter(parameters, prefixed_name(prefix, kWriteGateBiasName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kReadoutScaleName), per_head_shape),
      require_parameter(parameters, prefixed_name(prefix, kOutputGateWeightName), {d_model, d_model}),
      expect_window_gate,
      expect_window_gate ? require_parameter(parameters, prefixed_name(prefix, kWindowGateLogitName), per_head_shape)
                         : mx::array(0.0f)};
}

mx::array initialize_key_reused_decay_gate(const mx::array& query_key_value_weight, int head_count,
                                           mx::StreamOrDevice stream) {
  if (query_key_value_weight.ndim() != 2 || query_key_value_weight.shape(1) != 3 * query_key_value_weight.shape(0) ||
      head_count < 1 || query_key_value_weight.shape(0) % head_count != 0) {
    throw std::invalid_argument("key-reused decay gate init expects (d_model, 3*d_model) qkv_weight and valid head_count");
  }
  const int d_model = query_key_value_weight.shape(0);
  const int head_width = d_model / head_count;
  const mx::array key_weight = mx::astype(
      mx::slice(query_key_value_weight, {0, d_model}, {d_model, 2 * d_model}, stream), mx::float32, stream);
  const mx::array per_head_keys = mx::reshape(key_weight, {d_model, head_count, head_width}, stream);
  const mx::array head_mean = mx::mean(per_head_keys, 2, false, stream);  // (d_model, head_count)
  const mx::array col_rms =
      mx::sqrt(mx::add(mx::mean(mx::square(head_mean, stream), 0, /*keepdims=*/true, stream), mx::array(1e-8f), stream),
               stream);
  const float target_rms = 0.1f / std::sqrt(static_cast<float>(d_model));
  return mx::multiply(mx::divide(head_mean, col_rms, stream), mx::array(target_rms), stream);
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
  if (gate_parameters.has_window_gate) {
    added.emplace(kWindowGateLogitName, gate_parameters.window_gate_logit);
  }
  add_with_prefix(destination, prefix, added);
}

}  // namespace mixbench::gated_deltanet
