#pragma once

#include <string>

#include <mlx/mlx.h>

namespace mixbench {

// GPT-2 small's shape, read from the weight tensors plus the head count (the
// head count is not stored in any tensor). MLP width comes from c_fc, not from
// assuming 4 * d_model.
struct Gpt2Architecture {
  int vocabulary_size = 0;
  int context_length = 0;
  int d_model = 0;
  int layer_count = 0;
  int head_count = 0;
  int mlp_width = 0;
};

struct Gpt2ForwardOptions {
  bool is_training = false;
  float embedding_dropout_probability = 0.0f;
  float residual_dropout_probability = 0.0f;
  float attention_dropout_probability = 0.0f;
  bool gradient_checkpointing = false;
  mlx::core::Dtype compute_dtype = mlx::core::float32;
};

// "blocks.{layer}.{leaf}", the name used in checkpoints and in the trainer.
// A mixer's tensors live under block_parameter_name(layer, "mixer.").
std::string block_parameter_name(int layer_index, const std::string& leaf_name);

}  // namespace mixbench
