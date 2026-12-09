#include "mixbench/mixer_comparison.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr const char* kAfterOutputProjectionName = "after_output_projection";
constexpr const char* kBeforeOutputProjectionName = "before_output_projection";

NamedParameters with_identity_output_projection(const NamedParameters& parameters, int layer_index, int d_model,
                                                mx::StreamOrDevice stream) {
  const std::string output_weight_name = block_parameter_name(layer_index, "mixer.output_weight");
  const std::string output_bias_name = block_parameter_name(layer_index, "mixer.output_bias");
  const auto output_weight = parameters.find(output_weight_name);
  if (output_weight == parameters.end() || output_weight->second.shape() != mx::Shape{d_model, d_model}) {
    throw std::invalid_argument("matching before the output projection needs a (d_model, d_model) " +
                                output_weight_name + "; this mixer has no shared output projection");
  }
  NamedParameters substituted = parameters;
  substituted.insert_or_assign(output_weight_name, mx::eye(d_model, mx::float32, stream));
  substituted.insert_or_assign(output_bias_name, mx::zeros({d_model}, mx::float32, stream));
  return substituted;
}

}  // namespace

MixerComparisonPoint parse_mixer_comparison_point(const std::string& point_name) {
  if (point_name == kAfterOutputProjectionName) {
    return MixerComparisonPoint::AfterOutputProjection;
  }
  if (point_name == kBeforeOutputProjectionName) {
    return MixerComparisonPoint::BeforeOutputProjection;
  }
  throw std::invalid_argument("comparison_point must be after_output_projection or before_output_projection, got '" +
                              point_name + "'");
}

std::string mixer_comparison_point_name(MixerComparisonPoint point) {
  return point == MixerComparisonPoint::AfterOutputProjection ? kAfterOutputProjectionName
                                                              : kBeforeOutputProjectionName;
}

mx::array mixer_output_at(const Gpt2ModelSpec& spec, const NamedParameters& parameters, int layer_index,
                          const mx::array& mixer_input, MixerComparisonPoint point, mx::StreamOrDevice stream) {
  if (!spec.mixer) {
    throw std::invalid_argument("the model spec has no token mixer");
  }
  const Gpt2ForwardOptions evaluation_options;
  if (point == MixerComparisonPoint::AfterOutputProjection) {
    return spec.mixer->mix(parameters, layer_index, spec.architecture, mixer_input, evaluation_options, stream);
  }
  if (const std::optional<MixerOutputs> tapped = spec.mixer->mix_with_pre_projection(
          parameters, layer_index, spec.architecture, mixer_input, evaluation_options, stream)) {
    return tapped->pre_projection;
  }
  const NamedParameters identity_projection =
      with_identity_output_projection(parameters, layer_index, spec.architecture.d_model, stream);
  return spec.mixer->mix(identity_projection, layer_index, spec.architecture, mixer_input, evaluation_options, stream);
}

}  // namespace mixbench
