#pragma once

#include <memory>
#include <string>

#include <mlx/mlx.h>

#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_settings.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench::log_linear_gated_deltanet {

// Log-linear Gated DeltaNet (arXiv:2506.04761) as a TokenMixer, the E3 conversion target (#29): the
// Gated DeltaNet mixer of E2 (same GPT-2 projections, same gate tensors under the same names, same
// output gate) with the rule replaced by its log-linear form and the lambda projection added
// (level_mix_parameters.hpp). At lambda = 1, the initial value, it computes the E2 mixer.
class LogLinearGatedDeltaMixer : public TokenMixer {
 public:
  // Throws std::invalid_argument for invalid settings.
  explicit LogLinearGatedDeltaMixer(LogLinearGatedDeltaSettings settings);

  std::string name() const override;

  // GPT-2's projections stay as imported; the block gains E2's gate tensors and the lambda
  // projection at their initial values. Throws std::invalid_argument for missing or misshapen
  // pretrained tensors.
  void transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                        mlx::core::StreamOrDevice stream) const override;

  // Throws std::invalid_argument for a non-zero attention dropout, missing or misshapen tensors
  // (including a lambda projection for another level count), or a sequence longer than
  // max_sequence_length.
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
  const LogLinearGatedDeltaSettings& settings() const;

 private:
  LogLinearGatedDeltaSettings settings_;
};

// Registry factory: parses `methods.log_linear_gated_delta`. Throws std::invalid_argument when the
// section is missing or invalid.
std::shared_ptr<const TokenMixer> make_log_linear_gated_delta_mixer(const MethodSections& method_sections);

}  // namespace mixbench::log_linear_gated_deltanet
