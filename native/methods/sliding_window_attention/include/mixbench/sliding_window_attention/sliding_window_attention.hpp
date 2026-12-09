#pragma once

#include <memory>
#include <string>

#include <mlx/mlx.h>

#include "mixbench/method_sections.hpp"
#include "mixbench/sliding_window_attention/sliding_window_settings.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::sliding_window_attention {

// The attention-weight mixer with the window applied: same tensors as the softmax mixer, same
// transplant (a shape check; the pretrained attention is kept), same residual dropout.
class SlidingWindowAttentionMixer : public TokenMixer {
 public:
  explicit SlidingWindowAttentionMixer(SlidingWindowSettings settings);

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
  const SlidingWindowSettings& settings() const;

 private:
  SlidingWindowSettings settings_;
};

// Registry factory. Requires a `methods.sliding_window` section: there is no default window, because a
// silently chosen size would make a run measure something other than what its config says.
std::shared_ptr<const TokenMixer> make_sliding_window_mixer(const MethodSections& method_sections);

}  // namespace mixbench::sliding_window_attention
