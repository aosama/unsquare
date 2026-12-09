#include "mixbench/affine.hpp"

namespace mx = mlx::core;

namespace mixbench {

mx::array affine(const mx::array& input, const mx::array& weight, const mx::array& bias, mx::StreamOrDevice stream) {
  const mx::Dtype target_dtype = input.dtype();
  const mx::array cast_weight = weight.dtype() == target_dtype ? weight : mx::astype(weight, target_dtype, stream);
  const mx::array cast_bias = bias.dtype() == target_dtype ? bias : mx::astype(bias, target_dtype, stream);
  return mx::add(mx::matmul(input, cast_weight, stream), cast_bias, stream);
}

}  // namespace mixbench
