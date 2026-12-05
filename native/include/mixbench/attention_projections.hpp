#pragma once

#include <mlx/mlx.h>

#include "mixbench/named_parameters.hpp"

namespace mixbench {

// Per-head queries, keys, and values, each shaped (batch, heads, tokens, head_width).
// Shared across every mixer that reuses GPT-2's fused c_attn / c_proj layout so
// column order, shape checks, and residual dropout stay uniform across methods.
struct AttentionHeads {
  mlx::core::array queries;
  mlx::core::array keys;
  mlx::core::array values;
};

// GPT-2's four attention projection tensors under blocks.{layer}.mixer.*.
struct AttentionProjectionTensors {
  const mlx::core::array& query_key_value_weight;
  const mlx::core::array& query_key_value_bias;
  const mlx::core::array& output_weight;
  const mlx::core::array& output_bias;
};

// Copies of the Q, V, and output projection slices extracted from GPT-2's fused
// c_attn / c_proj tensors for non-attention mixers (SPECTRE, Caracal).
struct ExtractedSoftmaxSlices {
  mlx::core::array query_weight;
  mlx::core::array query_bias;
  mlx::core::array value_weight;
  mlx::core::array value_bias;
  mlx::core::array output_weight;
  mlx::core::array output_bias;
};

// Validates that head_count >= 1 divides d_model and returns d_model / head_count.
int require_head_width(int d_model, int head_count);

// Fetches and shape-checks blocks.{layer_index}.mixer.{qkv,output}_{weight,bias}.
AttentionProjectionTensors require_attention_projections(const NamedParameters& parameters, int layer_index,
                                                         int d_model);

// (batch, tokens, heads * head_width) -> (batch, heads, tokens, head_width).
mlx::core::array split_heads(const mlx::core::array& projection, int head_count,
                             mlx::core::StreamOrDevice stream = {});

// Projects normalized_hidden (batch, tokens, d_model) through the fused c_attn
// weights and splits into (queries, keys, values) heads.
AttentionHeads project_attention_heads(const mlx::core::array& query_key_value_weight,
                                       const mlx::core::array& query_key_value_bias,
                                       const mlx::core::array& normalized_hidden, int head_count,
                                       mlx::core::StreamOrDevice stream = {});

// (batch, heads, tokens, head_width) -> (batch, tokens, heads * head_width).
mlx::core::array merge_attention_heads(const mlx::core::array& head_states,
                                       mlx::core::StreamOrDevice stream = {});

// Merges head_states, applies output_weight/output_bias, and applies residual dropout.
mlx::core::array project_attention_output(const mlx::core::array& head_states,
                                          const AttentionProjectionTensors& projections,
                                          float residual_dropout_probability, bool is_training,
                                          mlx::core::StreamOrDevice stream = {});

// Removes blocks.{layer_index}.mixer.{qkv,output}_{weight,bias} prior to installing
// a mixer with a distinct parameter schema.
void erase_softmax_attention_tensors(NamedParameters& parameters, int layer_index);

// Copies the Q, V, and output tensors from GPT-2's fused softmax attention layout.
ExtractedSoftmaxSlices copy_softmax_attention_slices(const NamedParameters& parameters, int layer_index, int d_model,
                                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
