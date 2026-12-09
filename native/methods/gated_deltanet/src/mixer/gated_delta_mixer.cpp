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
  return mix_with_pre_projection(parameters, layer_index, architecture, normalized_hidden, options, stream)->output;
}

std::optional<MixerOutputs> GatedDeltaMixer::mix_with_pre_projection(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
    const mx::array& normalized_hidden, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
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
  const mx::array raw_mixed_heads =
      chunkwise_gated_delta_rule(sequence, settings_.chunk_size, GateValueCheck::Unchecked, stream).outputs;
  const mx::array mixed_heads = raw_mixed_heads.dtype() == normalized_hidden.dtype()
                                    ? raw_mixed_heads
                                    : mx::astype(raw_mixed_heads, normalized_hidden.dtype(), stream);
  const mx::array gated = mx::multiply(merge_attention_heads(mixed_heads, stream),
                                       output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream),
                                       stream);
  const mx::array attended = affine(gated, projections.output_weight, projections.output_bias, stream);
  return MixerOutputs{gated, apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream)};
}

bool GatedDeltaMixer::supports_attention_dropout() const { return false; }

bool GatedDeltaMixer::claims_causality() const { return true; }

namespace {

class GatedDeltaLayerDecodeState : public MixerDecodeState {
 public:
  GatedDeltaLayerDecodeState(mx::array qkv_weight, mx::array qkv_bias, mx::array output_weight, mx::array output_bias,
                             GatedDeltaParameters gate_parameters, int batch_size, int head_count, int head_width,
                             mx::StreamOrDevice stream)
      : qkv_weight_(std::move(qkv_weight)),
        qkv_bias_(std::move(qkv_bias)),
        output_weight_(std::move(output_weight)),
        output_bias_(std::move(output_bias)),
        gate_parameters_(std::move(gate_parameters)),
        head_count_(head_count),
        stream_(stream),
        state_(mx::zeros({batch_size, head_count, head_width, head_width}, mx::float32, stream)) {}

  mx::array step(const mx::array& normalized_hidden_token) override {
    const mx::array token_seq = mx::expand_dims(normalized_hidden_token, 1, stream_);
    const AttentionHeads heads = project_attention_heads(qkv_weight_, qkv_bias_, token_seq, head_count_, stream_);
    const DeltaRuleSequence seq = delta_rule_sequence(
        heads, token_gates(gate_parameters_, token_seq, stream_), gate_parameters_.readout_scale, stream_);
    const mx::array decay = mx::expand_dims(mx::exp(mx::squeeze(seq.log_decays, 2, stream_), stream_), {-1, -2}, stream_);
    const mx::array write_strength = mx::expand_dims(mx::squeeze(seq.write_strengths, 2, stream_), {-1, -2}, stream_);
    const mx::array key_row = seq.keys;        // (B, H, 1, d_k)
    const mx::array value_row = seq.values;    // (B, H, 1, d_v)
    const mx::array query_row = seq.queries;   // (B, H, 1, d_k)
    const mx::array recalled_value = mx::multiply(decay, mx::matmul(key_row, state_, stream_), stream_);
    const mx::array correction = mx::multiply(write_strength, mx::subtract(value_row, recalled_value, stream_), stream_);
    state_ = mx::add(mx::multiply(decay, state_, stream_),
                     mx::matmul(mx::swapaxes(key_row, -1, -2, stream_), correction, stream_), stream_);
    const mx::array mixed = mx::matmul(query_row, state_, stream_);
    const mx::array gated = mx::multiply(merge_attention_heads(mixed, stream_),
                                         output_gate_factors(gate_parameters_.output_gate_weight, token_seq, stream_),
                                         stream_);
    ++tokens_seen_;
    return affine(mx::squeeze(gated, 1, stream_), output_weight_, output_bias_, stream_);
  }

  std::vector<mx::array> state_tensors() const override { return {state_}; }
  int tokens_seen() const override { return tokens_seen_; }

 private:
  mx::array qkv_weight_;
  mx::array qkv_bias_;
  mx::array output_weight_;
  mx::array output_bias_;
  GatedDeltaParameters gate_parameters_;
  int head_count_;
  mx::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mx::array state_;
};

}  // namespace

std::unique_ptr<MixerDecodeState> GatedDeltaMixer::create_decode_state(const NamedParameters& parameters,
                                                                       int layer_index,
                                                                       const Gpt2Architecture& architecture,
                                                                       int batch_size,
                                                                       mx::StreamOrDevice stream) const {
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const GatedDeltaParameters gate_parameters = read_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.d_model, architecture.head_count);
  return std::make_unique<GatedDeltaLayerDecodeState>(
      projections.query_key_value_weight, projections.query_key_value_bias, projections.output_weight,
      projections.output_bias, gate_parameters, batch_size, architecture.head_count, head_width, stream);
}

const GatedDeltaSettings& GatedDeltaMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_gated_delta_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the gated_delta mixer requires a methods.gated_delta section ({} for the defaults)");
  }
  return std::make_shared<GatedDeltaMixer>(parse_gated_delta_method_section(section->second));
}

}  // namespace mixbench::gated_deltanet
