#pragma once

#include <cstddef>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// Unified layer-level incremental decoding interface for TokenMixer (#31).
// Operates at the (batch, d_model) normalized-hidden-state boundary so model
// execution and benchmarking drive every mixer (KV cache, sliding window +
// sinks, Hedgehog, Gated DeltaNet, Log-linear Gated DeltaNet, layered hybrids)
// through one loop.
//
// Implementations must NOT call mx::eval inside step(): the caller gathers
// state_tensors() across all layers plus the step logits and runs a single
// mx::eval per generated token.
class MixerDecodeState {
 public:
  virtual ~MixerDecodeState() = default;

  // Advances one token position: normalized_hidden_token (batch, d_model) -> mixed (batch, d_model).
  virtual mlx::core::array step(const mlx::core::array& normalized_hidden_token) = 0;

  // Live state tensors to evaluate alongside the step output once per token.
  virtual std::vector<mlx::core::array> state_tensors() const = 0;

  // Number of tokens processed by this layer state so far.
  virtual int tokens_seen() const = 0;

  // Current state footprint in bytes (for decode-memory reporting, #15).
  virtual std::size_t state_bytes() const {
    std::size_t total_bytes = 0;
    for (const mlx::core::array& tensor : state_tensors()) {
      total_bytes += tensor.nbytes();
    }
    return total_bytes;
  }
};

}  // namespace mixbench
