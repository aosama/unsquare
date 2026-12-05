#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"

#include <stdexcept>
#include <utility>

#include "mixbench/attention_projections.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/sliding_window_attention/banded_attention.hpp"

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
  const AttentionProjectionTensors projections =
      require_attention_projections(parameters, layer_index, architecture.d_model);
  const AttentionHeads attention_heads = project_attention_heads(
      projections.query_key_value_weight, projections.query_key_value_bias, normalized_hidden, architecture.head_count,
      stream);
  const mx::array mixed_heads =
      banded_causal_attention(attention_heads, settings_.window_size, settings_.sink_token_count,
                              options.attention_dropout_probability, options.is_training, stream);
  return project_attention_output(mixed_heads, projections, options.residual_dropout_probability, options.is_training,
                                  stream);
}

bool SlidingWindowAttentionMixer::supports_attention_dropout() const { return true; }

// Reading only earlier keys inside the window, plus sinks no later than the query, is causal by
// construction; the leakage probe still tests it.
bool SlidingWindowAttentionMixer::claims_causality() const { return true; }

const SlidingWindowSettings& SlidingWindowAttentionMixer::settings() const { return settings_; }

std::shared_ptr<const TokenMixer> make_sliding_window_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find(kMixerName);
  if (section == method_sections.end()) {
    throw std::invalid_argument("the sliding_window mixer requires a methods.sliding_window section");
  }
  return std::make_shared<SlidingWindowAttentionMixer>(parse_sliding_window_section(section->second));
}

}  // namespace mixbench::sliding_window_attention
