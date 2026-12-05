#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/hedgehog_linear_attention/hedgehog_settings.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::hedgehog_linear_attention {

// Hedgehog linear attention plus a sliding softmax window (LoLCATs Eq. 6) as a TokenMixer.
class HedgehogMixer : public TokenMixer {
 public:
  // Throws std::invalid_argument for invalid settings.
  explicit HedgehogMixer(HedgehogSettings settings);

  std::string name() const override;

  // GPT-2's q, k, v and output projections stay exactly as imported, under the
  // softmax names, so a window that covers the sequence reproduces the softmax
  // mixer. The block gains the two feature maps and the per-head window-gate
  // logits (see hedgehog_head_parameters.hpp). Throws std::invalid_argument when
  // the pretrained tensors are missing or have the wrong shape.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;

  // Applies GPT-2's residual dropout to the output, like the softmax mixer, so a
  // recipe that only swaps the mixer name trains under the same regularization.
  // Throws std::invalid_argument for a non-zero attention dropout: there is no
  // attention-weight matrix to drop.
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
  const HedgehogSettings& settings() const;

 private:
  HedgehogSettings settings_;
};

// Registry factory: parses `methods.hedgehog`. Throws std::invalid_argument when
// the section is missing or invalid.
std::shared_ptr<const TokenMixer> make_hedgehog_mixer(const MethodSections& method_sections);

}  // namespace mixbench::hedgehog_linear_attention
