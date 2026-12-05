#include "mixbench/caracal/full_causal_convolution.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/caracal/convolution_operands.hpp"
#include "mixbench/causal_fft.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

int exact_fft_length(int sequence_length) { return exact_causal_fft_length(sequence_length); }

mx::array full_causal_convolution(const mx::array& values, const mx::array& kernels, int fft_length,
                                  mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  const int sequence_length = values.shape(1);
  if (fft_length < sequence_length) {
    throw std::invalid_argument("fft_length " + std::to_string(fft_length) + " is shorter than the sequence length " +
                                std::to_string(sequence_length));
  }
  // Transpose to (B, D, L) and use channel_paired_rfft/irfft so Metal's packed real FFT
  // only pairs channels within the same batch item rather than across batch items.
  const mx::array value_spectra = channel_paired_rfft(mx::swapaxes(values, 1, 2, stream), fft_length, stream);
  const mx::array kernel_spectra = channel_paired_rfft(mx::swapaxes(kernels, 1, 2, stream), fft_length, stream);
  const mx::array circular_product = mx::swapaxes(
      channel_paired_irfft(mx::multiply(value_spectra, kernel_spectra, stream), fft_length, stream), 1, 2, stream);
  return mx::slice(circular_product, {0, 0, 0}, {values.shape(0), sequence_length, values.shape(2)}, stream);
}

mx::array full_causal_convolution(const mx::array& values, const mx::array& kernels, mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  return full_causal_convolution(values, kernels, exact_fft_length(values.shape(1)), stream);
}

}  // namespace mixbench::caracal
