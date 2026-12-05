#include "mixbench/softmax_attention/softmax_attention.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/softmax_attention/softmax_reinitialization.hpp"

namespace mx = mlx::core;

namespace mixbench::softmax_attention {

namespace {

mx::array split_heads(const mx::array& projection, int head_count, mx::StreamOrDevice stream) {
  const int batch_size = projection.shape(0);
  const int sequence_length = projection.shape(1);
  const int width = projection.shape(2);
  const int head_width = width / head_count;
  const mx::array by_head = mx::reshape(projection, {batch_size, sequence_length, head_count, head_width}, stream);
  return mx::transpose(by_head, {0, 2, 1, 3}, stream);
}

// The fused projection is [queries | keys | values] along its last axis; third 0, 1, 2 picks one.
mx::array heads_of_third(const mx::array& query_key_value, int third, int head_count, mx::StreamOrDevice stream) {
  const int batch_size = query_key_value.shape(0);
  const int sequence_length = query_key_value.shape(1);
  const int d_model = query_key_value.shape(2) / 3;
  return split_heads(
      mx::slice(query_key_value, {0, 0, third * d_model}, {batch_size, sequence_length, (third + 1) * d_model}, stream),
      head_count, stream);
}

mx::array fused_causal_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                 float score_scaling_factor, mx::StreamOrDevice stream) {
  // window_size -1 is "no sliding window". The installed MLX puts that argument
  // before mask_mode; force_fused stays off so the CPU runs the reference kernel.
  return mx::fast::scaled_dot_product_attention(queries, keys, values, score_scaling_factor, /*window_size=*/-1,
                                                "causal", std::nullopt, std::nullopt, /*force_fused=*/false, stream);
}

mx::array manual_causal_attention(const mx::array& queries, const mx::array& keys, const mx::array& values,
                                  float score_scaling_factor, float attention_dropout_probability, bool is_training,
                                  mx::StreamOrDevice stream) {
  const int sequence_length = queries.shape(2);
  mx::array scores = mx::matmul(queries, mx::swapaxes(keys, -1, -2, stream), stream);
  scores = mx::multiply(scores, mx::array(score_scaling_factor, scores.dtype()), stream);
  const mx::array query_index = mx::reshape(mx::arange(sequence_length, stream), {sequence_length, 1}, stream);
  const mx::array key_index = mx::reshape(mx::arange(sequence_length, stream), {1, sequence_length}, stream);
  const mx::array can_attend = mx::greater_equal(query_index, key_index, stream);
  // finfo.min matches the MLX causal fallback. A hard -inf is a different softmax input.
  const float masked_score_floor = static_cast<float>(mx::finfo(scores.dtype()).min);
  scores = mx::where(can_attend, scores, mx::array(masked_score_floor, scores.dtype()), stream);
  mx::array weights = mx::softmax(scores, -1, /*precise=*/true, stream);
  weights = apply_dropout(weights, attention_dropout_probability, is_training, stream);
  return mx::matmul(weights, values, stream);
}

}  // namespace

AttentionHeads project_attention_heads(const mx::array& query_key_value_weight, const mx::array& query_key_value_bias,
                                       const mx::array& normalized_hidden, int head_count, mx::StreamOrDevice stream) {
  if (normalized_hidden.ndim() != 3) {
    throw std::invalid_argument("softmax attention expects normalized hidden states of rank 3");
  }
  const int d_model = normalized_hidden.shape(2);
  if (head_count < 1 || d_model % head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
  const mx::array query_key_value = affine(normalized_hidden, query_key_value_weight, query_key_value_bias, stream);
  return AttentionHeads{heads_of_third(query_key_value, 0, head_count, stream),
                        heads_of_third(query_key_value, 1, head_count, stream),
                        heads_of_third(query_key_value, 2, head_count, stream)};
}

mx::array merge_attention_heads(const mx::array& head_states, mx::StreamOrDevice stream) {
  const int batch_size = head_states.shape(0);
  const int head_count = head_states.shape(1);
  const int sequence_length = head_states.shape(2);
  const int head_width = head_states.shape(3);
  const mx::array token_major = mx::transpose(head_states, {0, 2, 1, 3}, stream);
  return mx::reshape(token_major, {batch_size, sequence_length, head_count * head_width}, stream);
}

mx::array causal_attention_over_heads(const AttentionHeads& attention_heads, float attention_dropout_probability,
                                      bool is_training, mx::StreamOrDevice stream) {
  const float score_scaling_factor = 1.0f / std::sqrt(static_cast<float>(attention_heads.queries.shape(3)));
  // Eval mode never drops attention weights, so it can always stay on the fused O(N)-memory SDPA path.
  const bool use_fused_attention = (attention_dropout_probability == 0.0f) || !is_training;
  const mx::array& queries = attention_heads.queries;
  const mx::array& keys = attention_heads.keys;
  const mx::array& values = attention_heads.values;
  return use_fused_attention ? fused_causal_attention(queries, keys, values, score_scaling_factor, stream)
                            : manual_causal_attention(queries, keys, values, score_scaling_factor,
                                                      attention_dropout_probability, is_training, stream);
}

mx::array softmax_causal_attention(const mx::array& query_key_value_weight, const mx::array& query_key_value_bias,
                                   const mx::array& output_weight, const mx::array& output_bias,
                                   const mx::array& normalized_hidden, int head_count,
                                   float attention_dropout_probability, bool is_training,
                                   mx::StreamOrDevice stream) {
  const AttentionHeads attention_heads =
      project_attention_heads(query_key_value_weight, query_key_value_bias, normalized_hidden, head_count, stream);
  const mx::array mixed_heads = causal_attention_over_heads(attention_heads, attention_dropout_probability, is_training, stream);
  return affine(merge_attention_heads(mixed_heads, stream), output_weight, output_bias, stream);
}

std::string SoftmaxAttentionMixer::name() const { return "softmax"; }

SoftmaxAttentionMixer::SoftmaxAttentionMixer(SoftmaxMethodSettings settings) : settings_(settings) {}

void SoftmaxAttentionMixer::transplant_block(NamedParameters& parameters, int layer_index,
                                             const Gpt2Architecture& architecture, mx::StreamOrDevice stream) const {
  if (settings_.initialization == AttentionInitialization::RandomNormal) {
    reinitialize_attention_block(parameters, layer_index, architecture, settings_.seed, stream);
    return;
  }
  // Pretrained: nothing to replace, these are the tensors the import produced. The shape
  // check still runs so a broken import fails at load, not mid-training.
  const int d_model = architecture.d_model;
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model});
  require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model});
}

mx::array SoftmaxAttentionMixer::mix(const NamedParameters& parameters, int layer_index,
                                     const Gpt2Architecture& architecture, const mx::array& normalized_hidden,
                                     const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  const int d_model = architecture.d_model;
  const mx::array attended = softmax_causal_attention(
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model}),
      normalized_hidden, architecture.head_count, options.attention_dropout_probability, options.is_training, stream);
  return apply_dropout(attended, options.residual_dropout_probability, options.is_training, stream);
}

bool SoftmaxAttentionMixer::supports_attention_dropout() const { return true; }

bool SoftmaxAttentionMixer::claims_causality() const { return true; }

std::shared_ptr<const TokenMixer> make_softmax_attention_mixer(const MethodSections& method_sections) {
  const auto section = method_sections.find("softmax");
  if (section == method_sections.end()) {
    return std::make_shared<SoftmaxAttentionMixer>();
  }
  return std::make_shared<SoftmaxAttentionMixer>(parse_softmax_method_section(section->second));
}

}  // namespace mixbench::softmax_attention
