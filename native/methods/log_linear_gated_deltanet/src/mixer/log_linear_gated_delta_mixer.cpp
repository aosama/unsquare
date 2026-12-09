#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/attention_projections.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/log_linear_gated_deltanet/chunkwise_log_linear_gated_delta_rule.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_cascade.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/log_linear_gated_deltanet/level_mix_parameters.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

constexpr const char* kMixerName = "log_linear_gated_delta";

}  // namespace

LogLinearGatedDeltaMixer::LogLinearGatedDeltaMixer(LogLinearGatedDeltaSettings settings)
    : settings_(std::move(settings)) {
  validate_log_linear_gated_delta_settings(settings_);
}

std::string LogLinearGatedDeltaMixer::name() const { return kMixerName; }

void LogLinearGatedDeltaMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                                const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  require_head_width(architecture.d_model, architecture.head_count);
  require_attention_projections(parameters, layer_index, architecture.d_model);
  const std::string prefix = block_parameter_name(layer_index, "mixer.");
  gated_deltanet::add_gated_delta_parameters(
      parameters, prefix,
      gated_deltanet::make_gated_delta_parameters(settings_.gated_delta, architecture.d_model, architecture.head_count,
                                                  stream));
  add_level_mix_parameters(
      parameters, prefix,
      make_level_mix_parameters(architecture.d_model, architecture.head_count, level_count(settings_), stream));
}

mx::array LogLinearGatedDeltaMixer::mix(const NamedParameters& parameters, int layer_index,
                                        const Gpt2Architecture& architecture, const mx::array& normalized_hidden,
                                        const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  return mix_with_pre_projection(parameters, layer_index, architecture, normalized_hidden, options, stream)->output;
}

std::optional<MixerOutputs> LogLinearGatedDeltaMixer::mix_with_pre_projection(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
    const mx::array& normalized_hidden, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the log_linear_gated_delta mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  require_head_width(architecture.d_model, architecture.head_count);
  if (normalized_hidden.ndim() == 3 && normalized_hidden.shape(1) > settings_.max_sequence_length) {
    throw std::invalid_argument("log_linear_gated_delta was sized for " + std::to_string(settings_.max_sequence_length) +
                                " tokens, got " + std::to_string(normalized_hidden.shape(1)));
  }
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const std::string prefix = block_parameter_name(layer_index, "mixer.");
  const gated_deltanet::GatedDeltaParameters gate_parameters =
      gated_deltanet::read_gated_delta_parameters(parameters, prefix, architecture.d_model, architecture.head_count);
  const LevelMixParameters level_mix = read_level_mix_parameters(parameters, prefix, architecture.d_model,
                                                                 architecture.head_count, level_count(settings_));
  const AttentionHeads attention_heads = project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden, architecture.head_count,
      stream);
  const gated_deltanet::DeltaRuleSequence sequence = gated_deltanet::delta_rule_sequence(
      attention_heads, gated_deltanet::token_gates(gate_parameters, normalized_hidden, stream),
      gate_parameters.readout_scale, stream);
  const mx::array raw_mixed_heads = chunkwise_log_linear_gated_delta_rule(
      sequence, level_weights(level_mix, normalized_hidden, architecture.head_count, level_count(settings_), stream),
      settings_.gated_delta.chunk_size, gated_deltanet::GateValueCheck::Unchecked, stream).outputs;
  const mx::array mixed_heads = raw_mixed_heads.dtype() == normalized_hidden.dtype()
                                    ? raw_mixed_heads
                                    : mx::astype(raw_mixed_heads, normalized_hidden.dtype(), stream);
  const mx::array gated =
      mx::multiply(merge_attention_heads(mixed_heads, stream),
                   gated_deltanet::output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream),
                   stream);
  const mx::array attended = affine(gated, projections.output_weight, projections.output_bias, stream);
  return MixerOutputs{gated, apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream)};
}

bool LogLinearGatedDeltaMixer::supports_attention_dropout() const { return false; }

bool LogLinearGatedDeltaMixer::claims_causality() const { return true; }

namespace {

class LogLinearLayerDecodeState : public MixerDecodeState {
 public:
  LogLinearLayerDecodeState(mx::array qkv_weight, mx::array qkv_bias, mx::array output_weight, mx::array output_bias,
                            gated_deltanet::GatedDeltaParameters gate_parameters, LevelMixParameters level_mix,
                            int max_sequence_length, int batch_size, int head_count, int head_width, int levels,
                            mx::StreamOrDevice stream)
      : qkv_weight_(std::move(qkv_weight)),
        qkv_bias_(std::move(qkv_bias)),
        output_weight_(std::move(output_weight)),
        output_bias_(std::move(output_bias)),
        gate_parameters_(std::move(gate_parameters)),
        level_mix_(std::move(level_mix)),
        max_sequence_length_(max_sequence_length),
        head_count_(head_count),
        level_count_(levels),
        stream_(stream),
        level_states_(mx::zeros({batch_size, head_count, levels, head_width, head_width}, mx::float32, stream)) {}

  mx::array step(const mx::array& normalized_hidden_token) override {
    if (tokens_seen_ >= max_sequence_length_) {
      throw std::invalid_argument("log_linear_gated_delta decode reached max_sequence_length");
    }
    const mx::array token_seq = mx::expand_dims(normalized_hidden_token, 1, stream_);
    const AttentionHeads heads = project_attention_heads(qkv_weight_, qkv_bias_, token_seq, head_count_, stream_);
    const gated_deltanet::DeltaRuleSequence seq = gated_deltanet::delta_rule_sequence(
        heads, gated_deltanet::token_gates(gate_parameters_, token_seq, stream_), gate_parameters_.readout_scale, stream_);
    const mx::array weights =
        mx::squeeze(level_weights(level_mix_, token_seq, head_count_, level_count_, stream_), 2, stream_);  // (B, H, L)
    if (tokens_seen_ > 0) {
      level_states_ = cascade_levels(level_states_, lowest_set_bit(tokens_seen_), stream_);
    }
    const mx::array write_scalar = mx::reshape(seq.write_strengths, {seq.write_strengths.shape(0), head_count_, 1, 1, 1}, stream_);
    const mx::array decay_scalar =
        mx::reshape(mx::exp(seq.log_decays, stream_), {seq.log_decays.shape(0), head_count_, 1, 1, 1}, stream_);
    const mx::array key_vec = mx::squeeze(seq.keys, 2, stream_);
    const mx::array value_vec = mx::squeeze(seq.values, 2, stream_);
    const mx::array written_zero = mx::expand_dims(
        mx::multiply(mx::squeeze(write_scalar, 2, stream_),
                     mx::matmul(mx::expand_dims(key_vec, -1, stream_), mx::expand_dims(value_vec, 2, stream_), stream_),
                     stream_),
        2, stream_);
    if (level_count_ == 1) {
      level_states_ = written_zero;
    } else {
      const mx::array carried = mx::slice(level_states_, {0, 0, 1, 0, 0}, level_states_.shape(), stream_);
      const mx::array key_row = mx::expand_dims(key_vec, {2, 3}, stream_);
      const mx::array recalled = mx::matmul(key_row, carried, stream_);
      const mx::array erased = mx::subtract(
          carried, mx::multiply(write_scalar, mx::matmul(mx::swapaxes(key_row, -1, -2, stream_), recalled, stream_), stream_),
          stream_);
      level_states_ = mx::concatenate({written_zero, mx::multiply(decay_scalar, erased, stream_)}, 2, stream_);
    }
    const mx::array query_row = mx::expand_dims(mx::squeeze(seq.queries, 2, stream_), {2, 3}, stream_);
    const mx::array reads = mx::squeeze(mx::matmul(query_row, level_states_, stream_), 3, stream_);  // (B, H, L, d_v)
    const mx::array mixed = mx::expand_dims(
        mx::sum(mx::multiply(reads, mx::expand_dims(weights, -1, stream_), stream_), 2, false, stream_), 2, stream_);
    const mx::array gated = mx::multiply(
        merge_attention_heads(mixed, stream_),
        gated_deltanet::output_gate_factors(gate_parameters_.output_gate_weight, token_seq, stream_), stream_);
    ++tokens_seen_;
    return affine(mx::squeeze(gated, 1, stream_), output_weight_, output_bias_, stream_);
  }

  std::vector<mx::array> state_tensors() const override { return {level_states_}; }
  int tokens_seen() const override { return tokens_seen_; }

 private:
  mx::array qkv_weight_;
  mx::array qkv_bias_;
  mx::array output_weight_;
  mx::array output_bias_;
  gated_deltanet::GatedDeltaParameters gate_parameters_;
  LevelMixParameters level_mix_;
  int max_sequence_length_;
  int head_count_;
  int level_count_;
  mx::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mx::array level_states_;
};

}  // namespace

std::unique_ptr<MixerDecodeState> LogLinearGatedDeltaMixer::create_decode_state(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture, int batch_size,
    mx::StreamOrDevice stream) const {
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const std::string prefix = block_parameter_name(layer_index, "mixer.");
  const gated_deltanet::GatedDeltaParameters gate_parameters =
      gated_deltanet::read_gated_delta_parameters(parameters, prefix, architecture.d_model, architecture.head_count);
  const int levels = level_count(settings_);
  const LevelMixParameters level_mix =
      read_level_mix_parameters(parameters, prefix, architecture.d_model, architecture.head_count, levels);
  return std::make_unique<LogLinearLayerDecodeState>(
      projections.query_key_value_weight, projections.query_key_value_bias, projections.output_weight,
      projections.output_bias, gate_parameters, level_mix, settings_.max_sequence_length, batch_size,
      architecture.head_count, head_width, levels, stream);
}

const LogLinearGatedDeltaSettings& LogLinearGatedDeltaMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_log_linear_gated_delta_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument(
        "the log_linear_gated_delta mixer requires a methods.log_linear_gated_delta section ({} for the defaults)");
  }
  return std::make_shared<LogLinearGatedDeltaMixer>(parse_log_linear_gated_delta_method_section(section->second));
}

}  // namespace mixbench::log_linear_gated_deltanet
