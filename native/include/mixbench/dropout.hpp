#pragma once

#include <optional>

#include <mlx/mlx.h>

namespace mixbench {

// Thread-local deterministic dropout key override used by gradient checkpointing
// so forward and backward recomputation draw bit-identical keep masks.
class ScopedDropoutKey {
 public:
  ScopedDropoutKey(mlx::core::array key, mlx::core::StreamOrDevice stream);
  ~ScopedDropoutKey();
  ScopedDropoutKey(const ScopedDropoutKey&) = delete;
  ScopedDropoutKey& operator=(const ScopedDropoutKey&) = delete;

 private:
  std::optional<mlx::core::array> previous_key_;
  mlx::core::StreamOrDevice previous_stream_;
};

// Inverted dropout, the same keep-mask MLX's nn.Dropout uses: kept values are
// scaled by 1/(1-p) so the expectation matches eval. p == 0 or eval is a no-op,
// which is what the parity fixtures rely on. Throws std::invalid_argument when
// p is outside [0, 1).
mlx::core::array apply_dropout(const mlx::core::array& activations, float drop_probability, bool is_training,
                               mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
