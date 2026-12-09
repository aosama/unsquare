#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/attention_projections.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/hedgehog_linear_attention/chunkwise_hybrid_attention.hpp"
#include "mixbench/hedgehog_linear_attention/feature_map.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_head_parameters.hpp"
#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"
#include "mixbench/sliding_window_sinks.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

constexpr const char* kMixerName = "hedgehog";

}  // namespace

HedgehogMixer::HedgehogMixer(HedgehogSettings settings) : settings_(std::move(settings)) {
  validate_hedgehog_settings(settings_);
}

std::string HedgehogMixer::name() const { return kMixerName; }

void HedgehogMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                     mx::StreamOrDevice stream) const {
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  // The shape check runs so a broken import fails at load, not mid-training.
  require_attention_projections(parameters, layer_index, architecture.d_model);
  // layer_index + 1 mirrors the SPECTRE transplant: layer 0 does not get the degenerate key 0.
  const HedgehogHeadParameters head_parameters = make_hedgehog_head_parameters(
      settings_, architecture.head_count, head_width, static_cast<unsigned>(layer_index) + 1U, stream);
  add_hedgehog_head_parameters(parameters, block_parameter_name(layer_index, "mixer."), head_parameters);
}

mx::array HedgehogMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                             const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                             mx::StreamOrDevice stream) const {
  return mix_with_pre_projection(parameters, layer_index, architecture, normalized_hidden, options, stream)->output;
}

std::optional<MixerOutputs> HedgehogMixer::mix_with_pre_projection(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
    const mx::array& normalized_hidden, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  if (options.attention_dropout_probability != 0.0f) {
    throw std::invalid_argument("the hedgehog mixer has no attention-weight matrix, so attention dropout must be 0");
  }
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const HedgehogHeadParameters head_parameters = read_hedgehog_head_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.head_count, head_width);
  const AttentionHeads attention_heads = project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden, architecture.head_count,
      stream);
  const mx::array mixed_heads =
      hedgehog_attention(attention_heads.queries, attention_heads.keys, attention_heads.values, head_parameters,
                         settings_.window_size, settings_.sink_token_count, stream);
  const mx::array pre_projection = merge_attention_heads(mixed_heads, stream);
  const mx::array attended = affine(pre_projection, projections.output_weight, projections.output_bias, stream);
  return MixerOutputs{pre_projection, apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream)};
}

bool HedgehogMixer::supports_attention_dropout() const { return false; }

bool HedgehogMixer::claims_causality() const { return true; }

namespace {

class HedgehogLayerDecodeState : public MixerDecodeState {
 public:
  HedgehogLayerDecodeState(mx::array qkv_weight, mx::array qkv_bias, mx::array output_weight, mx::array output_bias,
                           HedgehogHeadParameters head_parameters, int window_size, int sink_token_count,
                           int batch_size, int head_count, int head_width, mx::StreamOrDevice stream)
      : qkv_weight_(std::move(qkv_weight)),
        qkv_bias_(std::move(qkv_bias)),
        output_weight_(std::move(output_weight)),
        output_bias_(std::move(output_bias)),
        head_parameters_(std::move(head_parameters)),
        cache_(window_size, sink_token_count, batch_size, head_count, head_width, stream),
        stream_(stream),
        window_gate_(mx::reshape(mx::sigmoid(head_parameters_.window_gate_logit, stream), {1, head_count, 1, 1}, stream)),
        linear_state_(mx::zeros({batch_size, head_count, 2 * head_width, head_width}, mx::float32, stream)),
        linear_norm_(mx::zeros({batch_size, head_count, 2 * head_width}, mx::float32, stream)) {}

  mx::array step(const mx::array& normalized_hidden_token) override {
    const mx::array token_seq = mx::expand_dims(normalized_hidden_token, 1, stream_);
    const AttentionHeads heads =
        project_attention_heads(qkv_weight_, qkv_bias_, token_seq, cache_.head_count(), stream_);
    const bool has_linear_keys = static_cast<long long>(cache_.tokens_seen()) >=
                                 static_cast<long long>(cache_.window_size()) + cache_.sink_token_count();
    if (const auto evicted = cache_.append(mx::squeeze(heads.keys, 2, stream_), mx::squeeze(heads.values, 2, stream_))) {
      const mx::array leaving_features =
          hedgehog_feature_map(evicted->key, head_parameters_.key_feature_map_weight, stream_);
      const mx::array outer_product = mx::matmul(mx::swapaxes(leaving_features, -1, -2, stream_), evicted->value, stream_);
      linear_state_ = mx::add(linear_state_, outer_product, stream_);
      linear_norm_ = mx::add(linear_norm_, mx::squeeze(leaving_features, 2, stream_), stream_);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(cache_.head_width()));
    const WindowedAttentionSums window = cache_.attend_shifted_sums(heads.queries, scale);
    mx::array mixed = mx::divide(window.numerator, window.denominator, stream_);
    if (has_linear_keys) {
      const mx::array query_features =
          hedgehog_feature_map(heads.queries, head_parameters_.query_feature_map_weight, stream_);
      const mx::array numerator = mx::add(mx::multiply(window_gate_, window.numerator, stream_),
                                          mx::matmul(query_features, linear_state_, stream_), stream_);
      const mx::array denominator =
          mx::add(mx::multiply(window_gate_, window.denominator, stream_),
                  mx::matmul(query_features, mx::expand_dims(linear_norm_, -1, stream_), stream_), stream_);
      mixed = mx::divide(numerator, denominator, stream_);
    }
    const mx::array merged = mx::squeeze(merge_attention_heads(mixed, stream_), 1, stream_);
    return affine(merged, output_weight_, output_bias_, stream_);
  }

  std::vector<mx::array> state_tensors() const override {
    std::vector<mx::array> tensors = cache_.state_tensors();
    tensors.push_back(linear_state_);
    tensors.push_back(linear_norm_);
    return tensors;
  }

  int tokens_seen() const override { return cache_.tokens_seen(); }

 private:
  mx::array qkv_weight_;
  mx::array qkv_bias_;
  mx::array output_weight_;
  mx::array output_bias_;
  HedgehogHeadParameters head_parameters_;
  RingSinkKvCache cache_;
  mx::StreamOrDevice stream_;
  mx::array window_gate_;
  mx::array linear_state_;
  mx::array linear_norm_;
};

}  // namespace

std::unique_ptr<MixerDecodeState> HedgehogMixer::create_decode_state(const NamedParameters& parameters, int layer_index,
                                                                     const Gpt2Architecture& architecture,
                                                                     int batch_size, mx::StreamOrDevice stream) const {
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const HedgehogHeadParameters head_parameters = read_hedgehog_head_parameters(
      parameters, block_parameter_name(layer_index, "mixer."), architecture.head_count, head_width);
  return std::make_unique<HedgehogLayerDecodeState>(
      projections.query_key_value_weight, projections.query_key_value_bias, projections.output_weight,
      projections.output_bias, head_parameters, settings_.window_size, settings_.sink_token_count, batch_size,
      architecture.head_count, head_width, stream);
}

const HedgehogSettings& HedgehogMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_hedgehog_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the hedgehog mixer requires a methods.hedgehog section");
  }
  return std::make_shared<HedgehogMixer>(parse_hedgehog_method_section(section->second));
}

}  // namespace mixbench::hedgehog_linear_attention
