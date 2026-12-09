#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

#include <cmath>
#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

mx::array hedgehog_feature_map(const mx::array& head_inputs, const mx::array& feature_map_weight,
                               mx::StreamOrDevice stream) {
  if (head_inputs.ndim() != 4 || feature_map_weight.ndim() != 3 || feature_map_weight.shape(0) != head_inputs.shape(1) ||
      feature_map_weight.shape(1) != head_inputs.shape(3) || feature_map_weight.shape(2) != head_inputs.shape(3)) {
    throw std::invalid_argument(
        "the feature map needs inputs (B, H, N, d) and one (d, d) weight per head, shape (H, d, d)");
  }
  // One batched matmul: (B, H, N, d) @ (H, d, d) broadcasts the weight over the batch.
  const mx::array cast_weight = feature_map_weight.dtype() == head_inputs.dtype()
                                    ? feature_map_weight
                                    : mx::astype(feature_map_weight, head_inputs.dtype(), stream);
  const mx::array projected = mx::matmul(head_inputs, cast_weight, stream);
  // precise = true keeps the exponent sum in float32 even if a caller ever feeds half precision.
  const mx::array positive_half = mx::softmax(projected, -1, /*precise=*/true, stream);
  const mx::array negative_half = mx::softmax(mx::negative(projected, stream), -1, /*precise=*/true, stream);
  const mx::array features = mx::concatenate({positive_half, negative_half}, -1, stream);
  return mx::maximum(features, mx::array(kFeatureFloor, features.dtype()), stream);
}

mx::array initialize_feature_map_weight(FeatureMapInitialization initialization, int head_count, int head_width,
                                        unsigned seed, mx::StreamOrDevice stream) {
  if (head_count < 1 || head_width < 1) {
    throw std::invalid_argument("the feature map needs a positive head count and head width");
  }
  if (initialization == FeatureMapInitialization::Identity) {
    const mx::array identity_matrix = mx::eye(head_width, mx::float32, stream);
    return mx::copy(mx::broadcast_to(identity_matrix, {head_count, head_width, head_width}, stream), stream);
  }
  // Reproduces torch.nn.init.kaiming_uniform_ with its defaults (a = 0, leaky_relu gain sqrt(2),
  // fan_in mode) on a 3-D tensor, where PyTorch's fan-in is shape[1] * shape[2].
  const float bound = std::sqrt(6.0f / (static_cast<float>(head_width) * static_cast<float>(head_width)));
  return mx::random::uniform(-bound, bound, {head_count, head_width, head_width}, mx::float32, mx::random::key(seed),
                             stream);
}

}  // namespace mixbench::hedgehog_linear_attention
