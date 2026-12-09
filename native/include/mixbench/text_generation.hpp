#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/gpt2_model.hpp"
#include "mixbench/next_token_sampler.hpp"

namespace mixbench {

// Told after every generated token, so a long comparison can report percent, elapsed and ETA.
class GenerationProgressObserver {
 public:
  virtual ~GenerationProgressObserver() = default;
  virtual void on_token_generated() = 0;
};

enum class GenerationStopReason { MaxNewTokens, ContextFull };

struct GeneratedContinuation {
  // The new tokens only, without the prompt.
  std::vector<std::int32_t> token_ids;
  GenerationStopReason stop_reason = GenerationStopReason::MaxNewTokens;
  // Wall-clock seconds spent decoding (prompt prefill + generated tokens).
  double decode_seconds = 0.0;
  // Recurrent / KV decode-state bytes at the end of decoding (0 when using full-context fallback).
  std::size_t state_bytes = 0;
};

// Autoregressive decoding using an incremental Gpt2DecodeSession whenever the mixer provides a
// MixerDecodeState (O(1) or O(log n) per step for recurrent/windowed mixers, KV-cached for softmax),
// falling back to full-context recomputation for mixers without incremental decode state.
//
// Stops after `max_new_tokens` tokens, or when prompt plus continuation fill the model's position table
// (architecture.context_length), whichever comes first. Throws std::invalid_argument for an empty prompt,
// a prompt longer than the position table, out-of-range prompt token IDs, or max_new_tokens < 1.
// `progress_observer` may be null.
GeneratedContinuation generate_continuation(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                            const std::vector<std::int32_t>& prompt_token_ids, int max_new_tokens,
                                            NextTokenSampler& sampler, GenerationProgressObserver* progress_observer,
                                            mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
