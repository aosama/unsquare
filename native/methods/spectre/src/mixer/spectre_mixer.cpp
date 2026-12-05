#include "mixbench/spectre/spectre_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/attention_projections.hpp"
#include "mixbench/spectre/chunk0_initialization.hpp"
#include "mixbench/spectre/spectre_layer.hpp"
#include "mixbench/spectre/yaml_config_loader.hpp"

namespace mx = mlx::core;

namespace mixbench::spectre {

namespace {

constexpr const char* kMixerName = "spectre";

SpectreLayerParameters layer_from_softmax(const NamedParameters& parameters, int layer_index,
                                          const SpectreMethodSettings& settings, mx::StreamOrDevice stream) {
  const ExtractedSoftmaxSlices slices =
      copy_softmax_attention_slices(parameters, layer_index, settings.layer.d_model, stream);
  // The fresh layer supplies the all-pass gate; q, v and the output projection
  // are then replaced by the pretrained slices.
  SpectreLayerParameters layer =
      make_spectre_layer_parameters(settings.layer, static_cast<unsigned>(layer_index) + 1U, stream);
  layer.query_weight = slices.query_weight;
  layer.query_bias = slices.query_bias;
  layer.value_weight = slices.value_weight;
  layer.value_bias = slices.value_bias;
  layer.output_weight = slices.output_weight;
  layer.output_bias = slices.output_bias;
  if (settings.chunk0_initialization) {
    layer.gate = initialize_gate_from_empty_prefix(layer.gate, settings.layer.causal_chunk_count, stream);
  }
  return layer;
}

}  // namespace

SpectreMixer::SpectreMixer(SpectreMethodSettings settings) : settings_(std::move(settings)) {
  validate_spectre_layer_config(settings_.layer);
  // R11 copies the chunk-0 gate into every chunk, which needs at least two causal chunks.
  if (settings_.chunk0_initialization && settings_.layer.causal_chunk_count < 2) {
    throw std::invalid_argument("chunk0_initialization requires causal_chunk_count >= 2");
  }
}

std::string SpectreMixer::name() const { return kMixerName; }

void SpectreMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                    mx::StreamOrDevice stream) const {
  if (settings_.layer.d_model != architecture.d_model || settings_.layer.head_count != architecture.head_count) {
    throw std::invalid_argument("methods.spectre d_model and head_count must match the GPT-2 weights");
  }
  const SpectreLayerParameters layer = layer_from_softmax(parameters, layer_index, settings_, stream);
  erase_softmax_attention_tensors(parameters, layer_index);
  add_with_prefix(parameters, block_parameter_name(layer_index, "mixer."), to_named_parameters(layer));
}

mx::array SpectreMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                            const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                            mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the spectre mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  if (settings_.layer.d_model != architecture.d_model || settings_.layer.head_count != architecture.head_count) {
    throw std::invalid_argument("methods.spectre d_model and head_count must match the GPT-2 architecture");
  }
  const SpectreLayerParameters layer =
      spectre_layer_parameters_from_named(parameters, block_parameter_name(layer_index, "mixer."), settings_.layer);
  return spectre_layer_forward(settings_.layer, layer, normalized_hidden, stream);
}

bool SpectreMixer::supports_attention_dropout() const { return false; }

bool SpectreMixer::claims_causality() const {
  return settings_.layer.gate_pooling == GatePooling::CausalPrefixMean;
}

const SpectreMethodSettings& SpectreMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_spectre_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the spectre mixer requires a methods.spectre section");
  }
  return std::make_shared<SpectreMixer>(parse_spectre_method_section(section->second));
}

}  // namespace mixbench::spectre
