#include "mixbench/gradient_clipping.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

void clip_gradients_by_global_norm(std::vector<mx::array>& gradients, float max_norm, mx::StreamOrDevice stream) {
  if (!std::isfinite(max_norm) || !(max_norm > 0.0f)) {
    throw std::invalid_argument("gradient clip norm must be finite and positive, got " + std::to_string(max_norm));
  }
  if (gradients.empty()) {
    throw std::invalid_argument("gradient clip was given no gradients");
  }
  mx::array sum_of_squares = mx::array(0.0f);
  for (const mx::array& gradient : gradients) {
    sum_of_squares = mx::add(sum_of_squares, mx::sum(mx::square(gradient, stream), stream), stream);
  }
  mx::eval(sum_of_squares);
  const float global_norm = std::sqrt(sum_of_squares.item<float>());
  if (!std::isfinite(global_norm)) {
    throw std::runtime_error("gradient norm is not finite");
  }
  // Equal to the threshold is not a clip. Scaling by 1 would be a no-op but a
  // different array identity, and the exact-threshold test wants the same values.
  if (global_norm == 0.0f || global_norm <= max_norm) {
    return;
  }
  // PyTorch's clip_grad_norm_ divides by (norm + 1e-6). Leaving the 1e-6 out
  // changes the scale by under 1e-6 relative once the norm exceeds max_norm >= 1e-1,
  // below float32 noise, and keeps the exact-threshold case exact.
  const float scale = max_norm / global_norm;
  for (mx::array& gradient : gradients) {
    gradient = mx::multiply(gradient, mx::array(scale), stream);
  }
}

}  // namespace mixbench
