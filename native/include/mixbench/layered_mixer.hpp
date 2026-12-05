#pragma once

#include <memory>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/token_mixer.hpp"

namespace mixbench {

// The registry name, as written in YAML (`mixer: layered`) and as methods.layered.
inline constexpr const char* kLayeredMixerName = "layered";

// A mixer that picks a different registered mixer per block (hybrid models such
// as Caracal's, where most blocks use the Fourier mixer and a few keep attention).
// Each layer's tensors live under "blocks.{i}.mixer." and belong to the mixer
// chosen for that layer; this class only routes calls by layer_index.
class LayeredMixer : public TokenMixer {
 public:
  // One entry per block, in block order. Throws std::invalid_argument for an
  // empty list or a null entry.
  explicit LayeredMixer(std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer);

  std::string name() const override;

  // Both throw std::invalid_argument when the architecture's layer count is not the number of layers
  // this mixer was built for, or layer_index is out of range. This is where a YAML list of the wrong
  // length is caught: the list is not tied to GPT-2 small's 12 blocks, the model it meets decides.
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

  // True only when every layer's mixer has attention weights: a non-zero
  // attention dropout would otherwise be silently ignored by the other layers.
  bool supports_attention_dropout() const override;
  // True only when every layer's mixer claims causality.
  bool claims_causality() const override;

  // True when any layer's mixer wants it; calibrate_block routes to the mixer
  // chosen for layer_index and throws as mix does for an index out of range.
  bool wants_teacher_calibration() const override;
  void calibrate_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                       const mlx::core::array& teacher_mixer_input, const mlx::core::array& teacher_mixer_output,
                       mlx::core::StreamOrDevice stream) const override;
  std::unique_ptr<MixerDecodeState> create_decode_state(const NamedParameters& parameters, int layer_index,
                                                        const Gpt2Architecture& architecture, int batch_size,
                                                        mlx::core::StreamOrDevice stream) const override;

  int layer_count() const;
  const TokenMixer& mixer_for_layer(int layer_index) const;

 private:
  std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer_;
};

}  // namespace mixbench
