#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/attention_projections.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/softmax_attention/softmax_settings.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::softmax_attention {

// Re-exported from core mixbench/attention_projections.hpp for source compatibility.
using mixbench::AttentionHeads;
using mixbench::merge_attention_heads;
using mixbench::project_attention_heads;

// Full causal attention over already-split heads: MLX's fused kernel when the attention dropout is 0,
// the explicit mask otherwise. Returns (batch, heads, tokens, head_width).
mlx::core::array causal_attention_over_heads(const AttentionHeads& attention_heads, float attention_dropout_probability,
                                             bool is_training, mlx::core::StreamOrDevice stream = {});

// Causal softmax attention, the GPT-2 mixer and the O(n^2) baseline every method is compared with.
// query_key_value_* is the fused c_attn projection, (d_model, 3 * d_model) and (3 * d_model).
// When attention dropout is 0, this calls MLX's fused causal attention. Dropout on the
// attention weights has no fused op, so a positive rate uses the explicit mask.
// Throws std::invalid_argument when the head count does not divide d_model.
mlx::core::array softmax_causal_attention(const mlx::core::array& query_key_value_weight,
                                          const mlx::core::array& query_key_value_bias,
                                          const mlx::core::array& output_weight,
                                          const mlx::core::array& output_bias,
                                          const mlx::core::array& normalized_hidden, int head_count,
                                          float attention_dropout_probability, bool is_training,
                                          mlx::core::StreamOrDevice stream = {});

// GPT-2's own attention as a TokenMixer: the transplant keeps the pretrained
// tensors, and the output gets GPT-2's residual dropout.
class SoftmaxAttentionMixer : public TokenMixer {
 public:
  SoftmaxAttentionMixer() = default;
  explicit SoftmaxAttentionMixer(SoftmaxMethodSettings settings);
  std::string name() const override;
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;
  mlx::core::array mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& normalized_hidden, const Gpt2ForwardOptions& options,
                       mlx::core::StreamOrDevice stream) const override;
  std::optional<MixerOutputs> mix_with_pre_projection(const NamedParameters& parameters, int layer_index,
                                                      const Gpt2Architecture& architecture,
                                                      const mlx::core::array& normalized_hidden,
                                                      const Gpt2ForwardOptions& options,
                                                      mlx::core::StreamOrDevice stream) const override;
  bool supports_attention_dropout() const override;
  bool claims_causality() const override;
  std::unique_ptr<MixerDecodeState> create_decode_state(const NamedParameters& parameters, int layer_index,
                                                        const Gpt2Architecture& architecture, int batch_size,
                                                        mlx::core::StreamOrDevice stream) const override;

 private:
  SoftmaxMethodSettings settings_;
};

// Registry factory. Without a `methods.softmax` section the mixer keeps the pretrained attention. A
// section must carry `attention_initialization` (see softmax_settings.hpp); an empty one is rejected.
std::shared_ptr<const TokenMixer> make_softmax_attention_mixer(const MethodSections& method_sections);

}  // namespace mixbench::softmax_attention
