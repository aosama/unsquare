#pragma once

#include <memory>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/gpt2_weights.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/token_mixer.hpp"

namespace mixbench {

// How a loaded model is run: its shape and the token mixer every block uses.
// The mixer is shared, not copied, because a spec is copied into every
// optimizer step and loss closure.
struct Gpt2ModelSpec {
  Gpt2Architecture architecture;
  std::shared_ptr<const TokenMixer> mixer;
};

// token_ids (batch, sequence) int32 -> logits (batch, sequence, vocabulary).
// Position embeddings are 0 .. sequence-1. A sequence longer than the position
// table, a missing mixer, or a non-zero attention dropout for a mixer without
// attention weights throws std::invalid_argument.
mlx::core::array gpt2_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                             const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                             mlx::core::StreamOrDevice stream = {});

// Runs the transformer stack and projects only the final token position through
// the vocabulary head: (batch, sequence) -> (batch, 1, vocabulary). Cuts LM-head
// compute and memory by sequence_length during autoregressive generation.
mlx::core::array gpt2_last_position_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                           const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                           mlx::core::StreamOrDevice stream = {});

// What one forward saw at every block's mixer (Issue #26, D1, the teacher tap):
// the mixer's input (ln_1 output), its pre-output-projection output (when the
// mixer implements mix_with_pre_projection), and its output before residual add.
struct Gpt2MixerTaps {
  std::vector<mlx::core::array> mixer_inputs;
  std::vector<mlx::core::array> mixer_pre_projection_outputs;
  std::vector<mlx::core::array> mixer_outputs;
};

struct Gpt2TappedForward {
  mlx::core::array logits;
  Gpt2MixerTaps taps;
};

// gpt2_logits plus the taps; the logits are the same computation, so they are
// bit-identical to gpt2_logits on the same inputs.
Gpt2TappedForward gpt2_logits_with_mixer_taps(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                              const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                              mlx::core::StreamOrDevice stream = {});

// Mean next-token negative log likelihood. Sequence length must be at least 2.
mlx::core::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                         const mlx::core::array& token_ids, const Gpt2ForwardOptions& options,
                                         mlx::core::StreamOrDevice stream = {});

// Stateful token-by-token decoder wrapping one MixerDecodeState per transformer
// block (#31). Evaluates all layers' states and output logits in a single GPU
// sync barrier per generated token.
class Gpt2DecodeSession {
 public:
  // Returns nullptr if any layer's mixer does not provide a MixerDecodeState.
  static std::unique_ptr<Gpt2DecodeSession> create(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                                   int batch_size, mlx::core::StreamOrDevice stream = {});

  // Processes one token position: token_ids (batch, 1) int32 -> logits (batch, vocabulary).
  mlx::core::array step_logits(const mlx::core::array& token_ids);

  int tokens_seen() const { return tokens_seen_; }
  std::size_t total_state_bytes() const;

 private:
  Gpt2DecodeSession(Gpt2ModelSpec spec, NamedParameters parameters,
                    std::vector<std::unique_ptr<MixerDecodeState>> layer_states, int batch_size,
                    mlx::core::StreamOrDevice stream);

  Gpt2ModelSpec spec_;
  NamedParameters parameters_;
  std::vector<std::unique_ptr<MixerDecodeState>> layer_states_;
  int batch_size_ = 0;
  int tokens_seen_ = 0;
  mlx::core::StreamOrDevice stream_;
};

}  // namespace mixbench
