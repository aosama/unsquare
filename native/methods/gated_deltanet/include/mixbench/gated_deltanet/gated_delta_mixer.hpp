#pragma once

#include <memory>

#include <mlx/mlx.h>

#include "mixbench/gated_deltanet/gated_delta_settings.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::gated_deltanet {

// Gated DeltaNet (arXiv:2412.06464) as a TokenMixer, for conversion from GPT-2 with the RADLADS
// protocol (arXiv:2505.03005, Issue #28):
//   q, k, v = GPT-2's own c_attn heads; q, k at unit length, q times a per-head readout scale
//   alpha = exp(-exp(A_log) softplus(x W_a + dt_bias)),  beta = sigmoid(x W_b + b_beta)
//   o = gated delta rule (chunkwise form), heads merged, times 2 sigmoid(x W_g), then GPT-2's c_proj.
// No short convolutions, no SiLU on q/k/v, no output norm (see docs/deviations.md).
class GatedDeltaMixer : public TokenMixer {
 public:
  // Throws std::invalid_argument for invalid settings.
  explicit GatedDeltaMixer(GatedDeltaSettings settings);

  std::string name() const override;

  // GPT-2's q, k, v and output projections stay exactly as imported, under the softmax names; the
  // block gains the gate tensors of gated_delta_parameters.hpp at their initial values. Throws
  // std::invalid_argument when the pretrained tensors are missing or have the wrong shape.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;

  // Applies GPT-2's residual dropout to the output, like the softmax mixer. Throws
  // std::invalid_argument for a non-zero attention dropout: there is no attention-weight matrix.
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
  const GatedDeltaSettings& settings() const;

 private:
  GatedDeltaSettings settings_;
};

// Registry factory: parses `methods.gated_delta`. Throws std::invalid_argument when the section is
// missing or invalid.
std::shared_ptr<const TokenMixer> make_gated_delta_mixer(const MethodSections& method_sections);

}  // namespace mixbench::gated_deltanet
