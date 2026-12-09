#include "mixbench/activations.hpp"

#include <cmath>
#include <vector>

namespace mx = mlx::core;

namespace mixbench {

namespace {

mx::array gelu_tanh_ops(const mx::array& activations, mx::StreamOrDevice stream) {
  const mx::Dtype dtype = activations.dtype();
  const float sqrt_two_over_pi = std::sqrt(2.0f / static_cast<float>(M_PI));
  const mx::array cubed = mx::multiply(activations, mx::square(activations, stream), stream);
  const mx::array inner = mx::multiply(
      mx::array(sqrt_two_over_pi, dtype),
      mx::add(activations, mx::multiply(mx::array(0.044715f, dtype), cubed, stream), stream), stream);
  const mx::array half_activations = mx::multiply(mx::array(0.5f, dtype), activations, stream);
  return mx::multiply(half_activations, mx::add(mx::array(1.0f, dtype), mx::tanh(inner, stream), stream), stream);
}

std::vector<mx::array> gelu_tanh_gpu_body(const std::vector<mx::array>& inputs) {
  return {gelu_tanh_ops(inputs[0], mx::Device::gpu)};
}

}  // namespace

mx::array gelu_tanh(const mx::array& activations, mx::StreamOrDevice stream) {
  // Fusing the 7 elementwise ops of tanh-GELU into one compiled GPU kernel avoids
  // ~7x redundant (B, N, 3072) activation reads/writes per MLP block in fwd + bwd.
  if (mx::to_stream(stream).device == mx::Device::gpu) {
    static const auto compiled_gpu = mx::compile(&gelu_tanh_gpu_body, /*shapeless=*/true);
    return compiled_gpu({activations})[0];
  }
  return gelu_tanh_ops(activations, stream);
}

}  // namespace mixbench
