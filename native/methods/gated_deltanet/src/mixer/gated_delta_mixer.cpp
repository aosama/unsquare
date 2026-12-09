#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/attention_projections.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/sliding_window_sinks.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

constexpr const char* kMixerName = "gated_delta";

// Effective per-head blend weight gamma(t) for intra-layer window+sinks + Gated DeltaNet:
// positions < window_size + visible_sink_count see their entire past inside exact local+sink
// softmax, so gamma(t) == 1 there (preserving exact pretrained GPT-2 local induction and 0 KL).
mx::array effective_window_blend_gate(const mx::array& window_gate_logit, int token_count, int head_count,
                                      int window_size, int visible_sink_count, mx::StreamOrDevice stream) {
  const mx::array gamma = mx::reshape(mx::sigmoid(window_gate_logit, stream), {1, head_count, 1, 1}, stream);
  const std::int64_t first_far_past_position = static_cast<std::int64_t>(window_size) + visible_sink_count;
  const mx::array positions = mx::reshape(
      mx::astype(mx::arange(token_count, mx::int32, stream), mx::int64, stream), {1, 1, token_count, 1}, stream);
  const mx::array has_far_past =
      mx::greater_equal(positions, mx::array(first_far_past_position, mx::int64), stream);
  return mx::where(has_far_past, gamma, mx::array(1.0f, gamma.dtype()), stream);
}

}  // namespace

GatedDeltaMixer::GatedDeltaMixer(GatedDeltaSettings settings) : settings_(std::move(settings)) {
  validate_gated_delta_settings(settings_);
}

std::string GatedDeltaMixer::name() const { return kMixerName; }

void GatedDeltaMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                       const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  require_head_width(architecture.d_model, architecture.head_count);
  // The shape check runs so a broken import fails at load, not mid-training.
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  GatedDeltaParameters gate_parameters =
      make_gated_delta_parameters(settings_, architecture.d_model, architecture.head_count, stream);
  if (settings_.key_reused_gate_init) {
    gate_parameters.decay_gate_weight =
        initialize_key_reused_decay_gate(projections.query_key_value_weight, architecture.head_count, stream);
  }
  add_gated_delta_parameters(parameters, block_parameter_name(layer_index, "mixer."), gate_parameters);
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
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const bool uses_window = settings_.window_size > 0;
  const GatedDeltaParameters gate_parameters = read_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.d_model, architecture.head_count,
      uses_window);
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
  const mx::array delta_gated = mx::multiply(
      merge_attention_heads(mixed_heads, stream),
      output_gate_factors(gate_parameters.output_gate_weight, normalized_hidden, stream), stream);
  mx::array pre_projection = delta_gated;
  if (uses_window) {
    const int token_count = attention_heads.queries.shape(2);
    const int visible_sink_count = std::min(settings_.sink_tokens, token_count);
    const float logit_scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    const mx::array window_heads =
        window_softmax_attention(attention_heads.queries, attention_heads.keys, attention_heads.values,
                                 settings_.window_size, visible_sink_count, logit_scale, 0.0f, options.is_training,
                                 stream);
    const mx::array delta_heads = split_heads(delta_gated, architecture.head_count, stream);
    const mx::array gamma = effective_window_blend_gate(gate_parameters.window_gate_logit, token_count,
                                                        architecture.head_count, settings_.window_size,
                                                        visible_sink_count, stream);
    const mx::array float_win =
        window_heads.dtype() == mx::float32 ? window_heads : mx::astype(window_heads, mx::float32, stream);
    const mx::array float_delta =
        delta_heads.dtype() == mx::float32 ? delta_heads : mx::astype(delta_heads, mx::float32, stream);
    const mx::array blended_float = mx::add(
        mx::multiply(gamma, float_win, stream),
        mx::multiply(mx::subtract(mx::array(1.0f), gamma, stream), float_delta, stream), stream);
    const mx::array blended_heads = blended_float.dtype() == normalized_hidden.dtype()
                                        ? blended_float
                                        : mx::astype(blended_float, normalized_hidden.dtype(), stream);
    pre_projection = merge_attention_heads(blended_heads, stream);
  }
  const mx::array attended = affine(pre_projection, projections.output_weight, projections.output_bias, stream);
  return MixerOutputs{pre_projection,
                      apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream)};
}

bool GatedDeltaMixer::supports_attention_dropout() const { return false; }

bool GatedDeltaMixer::claims_causality() const { return true; }

namespace {

class GatedDeltaLayerDecodeState : public MixerDecodeState {
 public:
  GatedDeltaLayerDecodeState(mx::array qkv_weight, mx::array qkv_bias, mx::array output_weight, mx::array output_bias,
                             GatedDeltaParameters gate_parameters, int batch_size, int head_count, int head_width,
                             int window_size, int sink_tokens, mx::StreamOrDevice stream)
      : qkv_weight_(std::move(qkv_weight)),
        qkv_bias_(std::move(qkv_bias)),
        output_weight_(std::move(output_weight)),
        output_bias_(std::move(output_bias)),
        gate_parameters_(std::move(gate_parameters)),
        head_count_(head_count),
        head_width_(head_width),
        window_size_(window_size),
        sink_tokens_(sink_tokens),
        stream_(stream),
        state_(mx::zeros({batch_size, head_count, head_width, head_width}, mx::float32, stream)),
        kv_cache_(window_size > 0 ? std::make_unique<RingSinkKvCache>(window_size, sink_tokens, batch_size, head_count,
                                                                      head_width, stream)
                                  : nullptr),
        window_gate_(window_size > 0 ? mx::reshape(mx::sigmoid(gate_parameters_.window_gate_logit, stream),
                                                   {1, head_count, 1, 1}, stream)
                                     : mx::array(0.0f)) {}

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
    const mx::array delta_gated =
        mx::multiply(merge_attention_heads(mixed, stream_),
                     output_gate_factors(gate_parameters_.output_gate_weight, token_seq, stream_), stream_);
    mx::array pre_projection = delta_gated;
    if (kv_cache_) {
      kv_cache_->append(mx::squeeze(heads.keys, 2, stream_), mx::squeeze(heads.values, 2, stream_));
      const float logit_scale = 1.0f / std::sqrt(static_cast<float>(head_width_));
      const mx::array win_heads = kv_cache_->attend_softmax(heads.queries, logit_scale);
      if (tokens_seen_ < window_size_ + sink_tokens_) {
        pre_projection = merge_attention_heads(win_heads, stream_);
      } else {
        const mx::array delta_heads = split_heads(delta_gated, head_count_, stream_);
        const mx::array blended = mx::add(
            mx::multiply(window_gate_, win_heads, stream_),
            mx::multiply(mx::subtract(mx::array(1.0f), window_gate_, stream_), delta_heads, stream_), stream_);
        pre_projection = merge_attention_heads(blended, stream_);
      }
    }
    ++tokens_seen_;
    return affine(mx::squeeze(pre_projection, 1, stream_), output_weight_, output_bias_, stream_);
  }

  std::vector<mx::array> state_tensors() const override {
    std::vector<mx::array> tensors{state_};
    if (kv_cache_) {
      const std::vector<mx::array> cache_tensors = kv_cache_->state_tensors();
      tensors.insert(tensors.end(), cache_tensors.begin(), cache_tensors.end());
    }
    return tensors;
  }
  int tokens_seen() const override { return tokens_seen_; }

 private:
  mx::array qkv_weight_;
  mx::array qkv_bias_;
  mx::array output_weight_;
  mx::array output_bias_;
  GatedDeltaParameters gate_parameters_;
  int head_count_;
  int head_width_;
  int window_size_;
  int sink_tokens_;
  mx::StreamOrDevice stream_;
  int tokens_seen_ = 0;
  mx::array state_;
  std::unique_ptr<RingSinkKvCache> kv_cache_;
  mx::array window_gate_;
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
  const bool uses_window = settings_.window_size > 0;
  const GatedDeltaParameters gate_parameters = read_gated_delta_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.d_model, architecture.head_count,
      uses_window);
  return std::make_unique<GatedDeltaLayerDecodeState>(
      projections.query_key_value_weight, projections.query_key_value_bias, projections.output_weight,
      projections.output_bias, gate_parameters, batch_size, architecture.head_count, head_width,
      settings_.window_size, settings_.sink_tokens, stream);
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
