#include "mixbench/caracal/caracal_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/attention_projections.hpp"
#include "mixbench/caracal/caracal_layer.hpp"
#include "mixbench/caracal/caracal_output_calibration.hpp"
#include "mixbench/caracal/caracal_parameters.hpp"
#include "mixbench/dropout.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

constexpr const char* kMixerName = "caracal";

CaracalLayerConfig layer_config_for(const CaracalLayerConfig& section_settings, const Gpt2Architecture& architecture) {
  return resolve_caracal_layer_config(section_settings, architecture.d_model, architecture.head_count);
}

CaracalLayerParameters layer_from_softmax(const NamedParameters& parameters, int layer_index,
                                          const CaracalLayerConfig& layer_config, mx::StreamOrDevice stream) {
  const ExtractedSoftmaxSlices slices =
      copy_softmax_attention_slices(parameters, layer_index, layer_config.d_model, stream);
  // The fresh layer supplies the identity pre-convolution, the inner norm and
  // the gate stream; the value and output tensors are then replaced by GPT-2's.
  CaracalLayerParameters transplanted_layer =
      make_caracal_layer_parameters(layer_config, static_cast<unsigned>(layer_index) + 1U, stream);
  transplanted_layer.value_weight = slices.value_weight;
  transplanted_layer.value_bias = slices.value_bias;
  transplanted_layer.output_weight = slices.output_weight;
  transplanted_layer.output_bias = slices.output_bias;
  return transplanted_layer;
}

}  // namespace

CaracalMixer::CaracalMixer(CaracalLayerConfig section_settings) : section_settings_(std::move(section_settings)) {
  validate_caracal_section_settings(section_settings_);
}

std::string CaracalMixer::name() const { return kMixerName; }

void CaracalMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                    mx::StreamOrDevice stream) const {
  const CaracalLayerParameters transplanted_layer =
      layer_from_softmax(parameters, layer_index, layer_config_for(section_settings_, architecture), stream);
  erase_softmax_attention_tensors(parameters, layer_index);
  add_with_prefix(parameters, block_parameter_name(layer_index, "mixer."), to_named_parameters(transplanted_layer));
}

mx::array CaracalMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                            const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                            mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the caracal mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  const CaracalLayerConfig layer_config = layer_config_for(section_settings_, architecture);
  const CaracalLayerParameters layer_parameters =
      caracal_layer_parameters_from_named(parameters, block_parameter_name(layer_index, "mixer."), layer_config);
  const mx::array mixed = caracal_layer_forward(layer_config, layer_parameters, normalized_hidden, stream);
  return apply_dropout(mixed, options.residual_dropout_probability, options.is_training, stream);
}

bool CaracalMixer::supports_attention_dropout() const { return false; }

// Every ingredient is causal: the pre-convolution is left-padded, the norm and
// the gate stream act per token, and the convolution sums only j <= t.
bool CaracalMixer::claims_causality() const { return true; }

bool CaracalMixer::wants_teacher_calibration() const {
  return section_settings_.output_calibration != CaracalOutputCalibration::none;
}

// Only the two output tensors are replaced, so the gate, value and norm tensors
// keep the handles the transplant gave them.
void CaracalMixer::calibrate_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                   const mx::array& teacher_mixer_input, const mx::array& teacher_mixer_output,
                                   mx::StreamOrDevice stream) const {
  if (!wants_teacher_calibration()) {
    return;
  }
  const CaracalLayerConfig layer_config = layer_config_for(section_settings_, architecture);
  const std::string layer_prefix = block_parameter_name(layer_index, "mixer.");
  const CaracalLayerParameters calibrated = calibrate_output_projection(
      layer_config, caracal_layer_parameters_from_named(parameters, layer_prefix, layer_config), teacher_mixer_input,
      teacher_mixer_output, stream);
  parameters.insert_or_assign(layer_prefix + "output_weight", calibrated.output_weight);
  parameters.insert_or_assign(layer_prefix + "output_bias", calibrated.output_bias);
}

const CaracalLayerConfig& CaracalMixer::section_settings() const { return section_settings_; }

std::shared_ptr<const TokenMixer> make_caracal_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the caracal mixer requires a methods.caracal section");
  }
  return std::make_shared<CaracalMixer>(parse_caracal_method_section(section->second));
}

}  // namespace mixbench::caracal
