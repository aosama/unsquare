#include "mixbench/caracal/convolution_operands.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::caracal {

void validate_convolution_operands(const mx::array& values, const mx::array& kernels) {
  if (values.ndim() != 3 || kernels.ndim() != 3) {
    throw std::invalid_argument("values and kernels must both be (B, L, D)");
  }
  // MLX's real FFT takes float32; other dtypes would fail deep inside MLX with an unclear error.
  if (values.dtype() != mx::float32 || kernels.dtype() != mx::float32) {
    throw std::invalid_argument("values and kernels must be float32");
  }
  if (values.shape() != kernels.shape()) {
    throw std::invalid_argument("values and kernels must have the same (B, L, D) shape");
  }
  if (values.shape(0) < 1 || values.shape(1) < 1 || values.shape(2) < 1) {
    throw std::invalid_argument("batch size, sequence length, and channel count must all be >= 1");
  }
}

}  // namespace mixbench::caracal
