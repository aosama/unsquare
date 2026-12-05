#include "mixbench/attention_projections.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"
#include "mixbench/gpt2_architecture.hpp"

namespace mx = mlx::core;

namespace mixbench {

int require_head_width(int d_model, int head_count) {
  if (head_count < 1 || d_model < 1 || d_model % head_count != 0) {
    throw std::invalid_argument("head_count must be positive and divide d_model");
  }
  return d_model / head_count;
}

AttentionProjectionTensors require_attention_projections(const NamedParameters& parameters, int layer_index,
                                                         int d_model) {
  return AttentionProjectionTensors{
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_weight"), {d_model, 3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.qkv_bias"), {3 * d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_weight"), {d_model, d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mixer.output_bias"), {d_model})};
}

mx::array split_heads(const mx::array& projection, int head_count, mx::StreamOrDevice stream) {
  const int batch_size = projection.shape(0);
  const int sequence_length = projection.shape(1);
  const int head_width = require_head_width(projection.shape(2), head_count);
  const mx::array by_head = mx::reshape(projection, {batch_size, sequence_length, head_count, head_width}, stream);
  return mx::transpose(by_head, {0, 2, 1, 3}, stream);
}

AttentionHeads project_attention_heads(const mx::array& query_key_value_weight, const mx::array& query_key_value_bias,
                                       const mx::array& normalized_hidden, int head_count, mx::StreamOrDevice stream) {
  if (normalized_hidden.ndim() != 3) {
    throw std::invalid_argument("attention projection expects normalized hidden states of rank 3");
  }
  require_head_width(normalized_hidden.shape(2), head_count);
  const mx::array query_key_value = affine(normalized_hidden, query_key_value_weight, query_key_value_bias, stream);
  // Single 3-way split emits one Split primitive (whose VJP is one concatenate)
  // rather than three separate Slice nodes.
  const std::vector<mx::array> qkv_parts = mx::split(query_key_value, 3, -1, stream);
  return AttentionHeads{split_heads(qkv_parts[0], head_count, stream), split_heads(qkv_parts[1], head_count, stream),
                        split_heads(qkv_parts[2], head_count, stream)};
}

mx::array merge_attention_heads(const mx::array& head_states, mx::StreamOrDevice stream) {
  const int batch_size = head_states.shape(0);
  const int head_count = head_states.shape(1);
  const int sequence_length = head_states.shape(2);
  const int head_width = head_states.shape(3);
  const mx::array token_major = mx::transpose(head_states, {0, 2, 1, 3}, stream);
  return mx::reshape(token_major, {batch_size, sequence_length, head_count * head_width}, stream);
}

mx::array project_attention_output(const mx::array& head_states, const AttentionProjectionTensors& projections,
                                   float residual_dropout_probability, bool is_training, mx::StreamOrDevice stream) {
  const mx::array attended =
      affine(merge_attention_heads(head_states, stream), projections.output_weight, projections.output_bias, stream);
  return apply_dropout(attended, residual_dropout_probability, is_training, stream);
}

void erase_softmax_attention_tensors(NamedParameters& parameters, int layer_index) {
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.qkv_bias"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_weight"));
  parameters.erase(block_parameter_name(layer_index, "mixer.output_bias"));
}

ExtractedSoftmaxSlices copy_softmax_attention_slices(const NamedParameters& parameters, int layer_index, int d_model,
                                                     mx::StreamOrDevice stream) {
  const AttentionProjectionTensors projections = require_attention_projections(parameters, layer_index, d_model);
  return ExtractedSoftmaxSlices{
      mx::copy(mx::slice(projections.query_key_value_weight, {0, 0}, {d_model, d_model}, stream), stream),
      mx::copy(mx::slice(projections.query_key_value_bias, {0}, {d_model}, stream), stream),
      mx::copy(mx::slice(projections.query_key_value_weight, {0, 2 * d_model}, {d_model, 3 * d_model}, stream), stream),
      mx::copy(mx::slice(projections.query_key_value_bias, {2 * d_model}, {3 * d_model}, stream), stream),
      mx::copy(projections.output_weight, stream),
      mx::copy(projections.output_bias, stream)};
}

}  // namespace mixbench
