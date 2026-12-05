#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/attention_projections.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr const char* kMixerName = "gated_delta";

}  // namespace

GatedDeltaMixer::GatedDeltaMixer(GatedDeltaSettings settings) : settings_(std::move(settings)) {
  validate_gated_delta_settings(settings_);
}

std::string GatedDeltaMixer::name() const { return kMixerName; }

void GatedDeltaMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                       const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  require_head_width(architecture.d_model, architecture.head_count);
  // The shape check runs so a broken import fails at load, not mid-training.
  require_attention_projections(parameters, layer_index, architecture.d_model);
  add_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."),
      make_gated_delta_parameters(settings_, architecture.d_model, architecture.head_count, stream));
}

mx::array GatedDeltaMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                               const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                               mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the gated_delta mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const GatedDeltaParameters gate_parameters = read_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.d_model, architecture.head_count);
  const AttentionHeads attention_heads = project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden, architecture.head_count,
      stream);
  const DeltaRuleSequence sequence = delta_rule_sequence(
      attention_heads, token_gates(gate_parameters, normalized_hidden, stream), gate_parameters.readout_scale, stream);
  const mx::array mixed_heads =
      chunkwise_gated_delta_rule(sequence, settings_.chunk_size, GateValueCheck::Unchecked, stream).outputs;
  const mx::array gated = mx::multiply(merge_attention_heads(mixed_heads, stream),
                                       output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream),
                                       stream);
  const mx::array attended = affine(gated, projections.output_weight, projections.output_bias, stream);
  return apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream);
}

bool GatedDeltaMixer::supports_attention_dropout() const { return false; }

bool GatedDeltaMixer::claims_causality() const { return true; }

const GatedDeltaSettings& GatedDeltaMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_gated_delta_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the gated_delta mixer requires a methods.gated_delta section ({} for the defaults)");
  }
  return std::make_shared<GatedDeltaMixer>(parse_gated_delta_method_section(section->second));
}

}  // namespace mixbench::gated_deltanet
