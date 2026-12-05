#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "mixbench/affine.hpp"
#include "mixbench/attention_projections.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/sliding_window_attention/banded_attention.hpp"
#include "mixbench/sliding_window_sinks.hpp"

namespace mx = mlx::core;

namespace mixbench::sliding_window_attention {

namespace {

constexpr const char* kMixerName = "sliding_window";

}  // namespace

SlidingWindowAttentionMixer::SlidingWindowAttentionMixer(SlidingWindowSettings settings)
    : settings_(std::move(settings)) {
  if (settings_.window_size < 1) {
    throw std::invalid_argument("window_size must be at least 1");
  }
  if (settings_.sink_token_count < 0) {
    throw std::invalid_argument("sink_tokens must be >= 0");
  }
}

std::string SlidingWindowAttentionMixer::name() const { return kMixerName; }

void SlidingWindowAttentionMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                                   const Gpt2Architecture& architecture, mx::StreamOrDevice) const {
  // The window changes which keys are read, not the weights, so the pretrained tensors stay. The
  // shape check still runs so a broken import fails at load, not mid-training.
  require_attention_projections(parameters, layer_index, architecture.d_model);
}

mx::array SlidingWindowAttentionMixer::mix(const NamedParameters& parameters, int layer_index,
                                           const Gpt2Architecture& architecture,
                                           const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                                           mx::StreamOrDevice stream) const {
  return mix_with_pre_projection(parameters, layer_index, architecture, normalized_hidden, options, stream)->output;
}

std::optional<MixerOutputs> SlidingWindowAttentionMixer::mix_with_pre_projection(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
    const mx::array& normalized_hidden, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const AttentionHeads attention_heads = project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden, architecture.head_count,
      stream);
  const mx::array mixed_heads =
      banded_causal_attention(attention_heads, settings_.window_size, settings_.sink_token_count,
                              options.attention_dropout_probability, options.is_training, stream);
  const mx::array pre_projection = merge_attention_heads(mixed_heads, stream);
  const mx::array attended = affine(pre_projection, projections.output_weight, projections.output_bias, stream);
  return MixerOutputs{pre_projection, apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream)};
}

bool SlidingWindowAttentionMixer::supports_attention_dropout() const { return true; }

// Reading only earlier keys inside the window, plus sinks no later than the query, is causal by
// construction; the leakage probe still tests it.
bool SlidingWindowAttentionMixer::claims_causality() const { return true; }

namespace {

class SlidingWindowLayerDecodeState : public MixerDecodeState {
 public:
  SlidingWindowLayerDecodeState(mx::array qkv_weight, mx::array qkv_bias, mx::array output_weight,
                                mx::array output_bias, int window_size, int sink_token_count, int batch_size,
                                int head_count, int head_width, mx::StreamOrDevice stream)
      : qkv_weight_(std::move(qkv_weight)),
        qkv_bias_(std::move(qkv_bias)),
        output_weight_(std::move(output_weight)),
        output_bias_(std::move(output_bias)),
        cache_(window_size, sink_token_count, batch_size, head_count, head_width, stream),
        stream_(stream) {}

  mx::array step(const mx::array& normalized_hidden_token) override {
    const mx::array token_seq = mx::expand_dims(normalized_hidden_token, 1, stream_);
    const AttentionHeads heads =
        project_attention_heads(qkv_weight_, qkv_bias_, token_seq, cache_.head_count(), stream_);
    cache_.append(mx::squeeze(heads.keys, 2, stream_), mx::squeeze(heads.values, 2, stream_));
    const float scale = 1.0f / std::sqrt(static_cast<float>(cache_.head_width()));
    const mx::array mixed = cache_.attend_softmax(heads.queries, scale);
    const mx::array merged = mx::squeeze(merge_attention_heads(mixed, stream_), 1, stream_);
    return affine(merged, output_weight_, output_bias_, stream_);
  }

  std::vector<mx::array> state_tensors() const override { return cache_.state_tensors(); }
  int tokens_seen() const override { return cache_.tokens_seen(); }

 private:
  mx::array qkv_weight_;
  mx::array qkv_bias_;
  mx::array output_weight_;
  mx::array output_bias_;
  RingSinkKvCache cache_;
  mx::StreamOrDevice stream_;
};

}  // namespace

std::unique_ptr<MixerDecodeState> SlidingWindowAttentionMixer::create_decode_state(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture, int batch_size,
    mx::StreamOrDevice stream) const {
  const int head_width = require_head_width(architecture.d_model, architecture.head_count);
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  return std::make_unique<SlidingWindowLayerDecodeState>(
      projections.query_key_value_weight, projections.query_key_value_bias, projections.output_weight,
      projections.output_bias, settings_.window_size, settings_.sink_token_count, batch_size, architecture.head_count,
      head_width, stream);
}

const SlidingWindowSettings& SlidingWindowAttentionMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_sliding_window_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the sliding_window mixer requires a methods.sliding_window section");
  }
  return std::make_shared<SlidingWindowAttentionMixer>(parse_sliding_window_section(section->second));
}

}  // namespace mixbench::sliding_window_attention
