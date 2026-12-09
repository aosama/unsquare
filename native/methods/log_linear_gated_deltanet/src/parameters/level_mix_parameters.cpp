#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"

#include <cmath>
#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

void require_positive_layout(int d_model, int head_count, int level_count) {
  if (d_model < 1 || head_count < 1 || level_count < 1) {
    throw std::invalid_argument("the level mix needs a positive d_model, head count and level count");
  }
}

}  // namespace

float initial_level_mix_bias() {
  // softplus^-1(1) = log(e - 1), written with expm1 so the double is exact to the last bit before
  // the one float32 rounding.
  return static_cast<float>(std::log(std::expm1(1.0)));
}

LevelMixParameters make_level_mix_parameters(int d_model, int head_count, int level_count, mx::StreamOrDevice stream) {
  require_positive_layout(d_model, head_count, level_count);
  const int column_count = head_count * level_count;
  return LevelMixParameters{mx::zeros({d_model, column_count}, mx::float32, stream),
                            mx::full({column_count}, initial_level_mix_bias(), mx::float32, stream)};
}

LevelMixParameters read_level_mix_parameters(const NamedParameters& parameters, const std::string& prefix, int d_model,
                                             int head_count, int level_count) {
  require_positive_layout(d_model, head_count, level_count);
  const int column_count = head_count * level_count;
  return LevelMixParameters{
      require_parameter(parameters, prefixed_name(prefix, kLevelMixWeightName), {d_model, column_count}),
      require_parameter(parameters, prefixed_name(prefix, kLevelMixBiasName), {column_count})};
}

void add_level_mix_parameters(NamedParameters& destination, const std::string& prefix,
                              const LevelMixParameters& level_mix) {
  NamedParameters added;
  added.emplace(kLevelMixWeightName, level_mix.level_mix_weight);
  added.emplace(kLevelMixBiasName, level_mix.level_mix_bias);
  add_with_prefix(destination, prefix, added);
}

mx::array level_weights(const LevelMixParameters& level_mix, const mx::array& normalized_hidden, int head_count,
                        int level_count, mx::StreamOrDevice stream) {
  if (normalized_hidden.ndim() != 3 || level_mix.level_mix_weight.ndim() != 2 ||
      level_mix.level_mix_weight.shape(0) != normalized_hidden.shape(2) ||
      level_mix.level_mix_weight.shape(1) != head_count * level_count ||
      level_mix.level_mix_bias.shape() != mx::Shape{head_count * level_count}) {
    throw std::invalid_argument("the level mix expects (B, N, d_model) input, a (d_model, heads * levels) weight "
                                "and a (heads * levels) bias");
  }
  const mx::array float_hidden =
      normalized_hidden.dtype() == mx::float32 ? normalized_hidden : mx::astype(normalized_hidden, mx::float32, stream);
  const mx::array drive = mx::add(mx::matmul(float_hidden, level_mix.level_mix_weight, stream),
                                  level_mix.level_mix_bias, stream);
  // softplus(z) = logaddexp(z, 0): no overflow for large z, no log(0) for very negative z, and
  // lambda stays >= 0, so no level can enter the output with a flipped sign.
  const mx::array per_token_levels = mx::logaddexp(drive, mx::array(0.0f), stream);
  const mx::array split_heads = mx::reshape(
      per_token_levels, {normalized_hidden.shape(0), normalized_hidden.shape(1), head_count, level_count}, stream);
  return mx::transpose(split_heads, {0, 2, 1, 3}, stream);
}

}  // namespace mixbench::log_linear_gated_deltanet
