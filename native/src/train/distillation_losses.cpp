#include "mixbench/distillation_losses.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench {

namespace {

mx::array positions_after_first(const mx::array& layer_output, mx::StreamOrDevice stream) {
  return mx::slice(layer_output, {0, 1, 0}, {layer_output.shape(0), layer_output.shape(1), layer_output.shape(2)},
                   stream);
}

}  // namespace

mx::array relative_mse_after_first_position(const mx::array& student_output, const mx::array& teacher_output,
                                           mx::StreamOrDevice stream) {
  if (student_output.ndim() != 3 || student_output.shape() != teacher_output.shape() ||
      student_output.shape(1) < 2) {
    throw std::invalid_argument(
        "relative MSE needs student and teacher outputs of the same shape (batch, sequence >= 2, width)");
  }
  const mx::array teacher_tail =
      mx::stop_gradient(mx::astype(positions_after_first(teacher_output, stream), mx::float32, stream), stream);
  const mx::array student_tail = mx::astype(positions_after_first(student_output, stream), mx::float32, stream);
  const mx::array squared_error = mx::sum(mx::square(mx::subtract(student_tail, teacher_tail, stream), stream), stream);
  const mx::array teacher_energy = mx::sum(mx::square(teacher_tail, stream), stream);
  const mx::array safe_energy = mx::maximum(teacher_energy, mx::array(1e-12f, teacher_energy.dtype()), stream);
  return mx::divide(squared_error, safe_energy, stream);
}

}  // namespace mixbench
