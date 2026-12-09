#include "mixbench/dropout.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

mx::array apply_dropout(const mx::array& activations, float drop_probability, bool is_training,
                        mx::StreamOrDevice stream) {
  if (!(drop_probability >= 0.0f && drop_probability < 1.0f)) {
    throw std::invalid_argument("dropout probability must be in [0, 1), got " + std::to_string(drop_probability));
  }
  // Eval, and a rate of zero, must be bit-exact with the input. The parity
  // fixtures and the resume test depend on that, not on a draw that happens to keep everything.
  if (!is_training || drop_probability == 0.0f) {
    return activations;
  }
  const float keep_probability = 1.0f - drop_probability;
  const mx::array keep_mask =
      mx::random::bernoulli(mx::array(keep_probability), activations.shape(), std::nullopt, stream);
  const mx::array kept = mx::multiply(keep_mask, activations, stream);
  return mx::multiply(kept, mx::array(1.0f / keep_probability), stream);
}

}  // namespace mixbench
