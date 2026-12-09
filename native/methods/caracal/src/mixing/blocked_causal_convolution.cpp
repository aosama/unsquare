#include "mixbench/caracal/blocked_causal_convolution.hpp"

#include <algorithm>

#include "mixbench/caracal/channel_paired_fft.hpp"
#include "mixbench/caracal/convolution_operands.hpp"

namespace mx = mlx::core;

namespace mixbench::caracal {

namespace {

// Signals stay (B, L, D) throughout. A channel-major (B, D, L) variant, which
// gives the FFTs unit-stride rows, measured 2.3x slower on CPU at L = 1024
// (133 ms against 58 ms): the transposes and the lead-axis gather cost more
// than the strided transforms save. Only the band FFTs see channel-last
// (B, n, D, s) blocks, which correctness on GPU requires (segment_products).

// The smallest block width that gets FFTs; it must be a power of two. Below it,
// per-transform overhead outweighs the work: with FFTs from s = 1 the whole
// convolution took 13x the single FFT on CPU at L = 1024; 4, 16 and 64 were
// measured, and 16 was fastest (about 7.5x).
constexpr int kFirstFftBlockWidth = 16;

// Positions [start, stop) of a (B, L, D) signal, zero-padded past its end, so the
// last block of a band can be a full block without reading anything that exists.
mx::array time_window(const mx::array& signal, int start, int stop, mx::StreamOrDevice stream) {
  const int sequence_length = signal.shape(1);
  const int available_stop = std::min(stop, sequence_length);
  const mx::array window =
      mx::slice(signal, {0, start, 0}, {signal.shape(0), available_stop, signal.shape(2)}, stream);
  if (stop == available_stop) {
    return window;
  }
  return mx::pad(window, {{0, 0}, {0, stop - available_stop}, {0, 0}}, mx::array(0.0f), "constant", stream);
}

// Puts a (B, n, D) run of outputs at output position `offset` of a (B, L, D)
// frame of zeros; anything that falls at or past L is dropped.
mx::array placed_in_frame(const mx::array& outputs, int offset, int sequence_length, mx::StreamOrDevice stream) {
  const int batch_size = outputs.shape(0);
  const int channel_count = outputs.shape(2);
  if (offset >= sequence_length) {
    return mx::zeros({batch_size, sequence_length, channel_count}, mx::float32, stream);
  }
  const int unclipped_length = offset + outputs.shape(1);
  const mx::array shifted =
      mx::pad(outputs, {{0, 0}, {offset, std::max(0, sequence_length - unclipped_length)}, {0, 0}}, mx::array(0.0f),
              "constant", stream);
  return mx::slice(shifted, {0, 0, 0}, {batch_size, sequence_length, channel_count}, stream);
}

// The linear convolutions (B, n, 2s, D) of each length-s block of `blocks`
// (B, n, s, D) with fixed_segment (B, s, D). 2s holds the 2s - 1 taps of a
// block product without wrap-around and is a power of two. The FFTs run on
// channel-last views (..., D, s): with mx::fft::rfft along axis 2, MLX's GPU
// kernel packed block i with block i + 1 into one transform and leaked later
// inputs into earlier outputs (channel_paired_fft.hpp).
mx::array segment_products(const mx::array& fixed_segment, const mx::array& blocks, mx::StreamOrDevice stream) {
  const int fft_length = 2 * fixed_segment.shape(1);
  const mx::array block_spectra =
      channel_paired_rfft(mx::swapaxes(blocks, 2, 3, stream), fft_length, stream);  // (B, n, D, s + 1)
  const mx::array segment_spectrum = mx::expand_dims(
      channel_paired_rfft(mx::swapaxes(fixed_segment, 1, 2, stream), fft_length, stream), 1, stream);
  const mx::array products =
      channel_paired_irfft(mx::multiply(block_spectra, segment_spectrum, stream), fft_length, stream);
  return mx::swapaxes(products, 2, 3, stream);
}

// fixed_segment (B, s, D) convolved with the consecutive length-s blocks of
// long_signal that start at blocks_start; block i's convolution lands at
// output_base + i * s. Callers choose output_base equal to the highest input
// index of block 0, so no FFT here writes an output earlier than what it read.
mx::array segment_times_blocks(const mx::array& fixed_segment, const mx::array& long_signal, int blocks_start,
                               int output_base, mx::StreamOrDevice stream) {
  const int batch_size = long_signal.shape(0);
  const int sequence_length = long_signal.shape(1);
  const int channel_count = long_signal.shape(2);
  const int block_width = fixed_segment.shape(1);
  const int block_count = (sequence_length - output_base + block_width - 1) / block_width;
  const int fft_length = 2 * block_width;
  const mx::array blocks =
      mx::reshape(time_window(long_signal, blocks_start, blocks_start + block_count * block_width, stream),
                  {batch_size, block_count, block_width, channel_count}, stream);
  const mx::array block_products = segment_products(fixed_segment, blocks, stream);  // (B, n, 2s, D)
  // Overlap-add with hop s: block i's second half lands on block i + 1's first half.
  const mx::Shape run_shape{batch_size, block_count * block_width, channel_count};
  const mx::array first_halves = mx::reshape(
      mx::slice(block_products, {0, 0, 0, 0}, {batch_size, block_count, block_width, channel_count}, stream), run_shape,
      stream);
  const mx::array second_halves = mx::reshape(
      mx::slice(block_products, {0, 0, block_width, 0}, {batch_size, block_count, fft_length, channel_count}, stream),
      run_shape, stream);
  return mx::add(placed_in_frame(first_halves, output_base, sequence_length, stream),
                 placed_in_frame(second_halves, output_base + block_width, sequence_length, stream), stream);
}

// Band of block width s: the pairs (j, k) whose smaller index is in [s - 1, 2s - 1).
// Its first part has j in that range (the value segment against kernel blocks
// from k = s - 1); its second has k in that range and j >= 2s - 1.
mx::array band_contribution(const mx::array& values, const mx::array& kernels, int block_width,
                            mx::StreamOrDevice stream) {
  const int sequence_length = values.shape(1);
  const int segment_start = block_width - 1;
  const int segment_stop = 2 * block_width - 1;
  mx::array contribution = segment_times_blocks(time_window(values, segment_start, segment_stop, stream), kernels,
                                                segment_start, 2 * block_width - 2, stream);
  if (3 * block_width - 2 < sequence_length) {
    contribution = mx::add(contribution,
                           segment_times_blocks(time_window(kernels, segment_start, segment_stop, stream), values,
                                                segment_stop, 3 * block_width - 2, stream),
                           stream);
  }
  return contribution;
}

// sum over lead in [0, lead_count) of leading[:, lead] * lagged[:, t - lead],
// counting only the terms whose lagged index t - lead is at least lagged_floor.
// Gathered as (B, L, lead_count, D) and reduced over the lead axis; uncounted
// terms are exact zeros, so output t still reads nothing after t.
mx::array short_lead_products(const mx::array& leading, const mx::array& lagged, int lead_count, int lagged_floor,
                              mx::StreamOrDevice stream) {
  const int sequence_length = lagged.shape(1);
  const mx::array positions = mx::expand_dims(mx::arange(sequence_length, mx::int32, stream), 1, stream);
  const mx::array leads = mx::expand_dims(mx::arange(lead_count, mx::int32, stream), 0, stream);
  const mx::array lagged_positions = mx::subtract(positions, leads, stream);  // (L, lead_count)
  const mx::array is_counted_term =
      mx::expand_dims(mx::greater_equal(lagged_positions, mx::array(lagged_floor), stream), -1, stream);
  const mx::array lagged_terms =
      mx::take(lagged, mx::maximum(lagged_positions, mx::array(0, mx::int32), stream), 1, stream);  // (B, L, n, D)
  const mx::array leading_terms = mx::expand_dims(
      mx::slice(leading, {0, 0, 0}, {leading.shape(0), lead_count, leading.shape(2)}, stream), 1, stream);
  const mx::array products =
      mx::where(is_counted_term, mx::multiply(lagged_terms, leading_terms, stream), mx::array(0.0f), stream);
  return mx::sum(products, 2, false, stream);
}

// The pairs (j, k) with min(j, k) < lead_count, summed directly instead of by
// the short-block bands (see kFirstFftBlockWidth): j < lead_count with any k,
// then k < lead_count with j >= lead_count, so no pair counts twice.
mx::array near_axis_contribution(const mx::array& values, const mx::array& kernels, int lead_count,
                                 mx::StreamOrDevice stream) {
  return mx::add(short_lead_products(values, kernels, lead_count, 0, stream),
                 short_lead_products(kernels, values, lead_count, lead_count, stream), stream);
}

}  // namespace

mx::array blocked_causal_convolution(const mx::array& values, const mx::array& kernels, mx::StreamOrDevice stream) {
  validate_convolution_operands(values, kernels);
  const int sequence_length = values.shape(1);
  // Band s covers min(j, k) in [s - 1, 2s - 1), so the direct part takes min(j, k) < S - 1.
  const int lead_count = std::min(kFirstFftBlockWidth - 1, sequence_length);
  // Parts are summed in a fixed order, so the arithmetic for output t is the
  // same for every sequence length that holds it.
  mx::array convolved = near_axis_contribution(values, kernels, lead_count, stream);
  for (int block_width = kFirstFftBlockWidth; 2 * block_width - 2 < sequence_length; block_width *= 2) {
    convolved = mx::add(convolved, band_contribution(values, kernels, block_width, stream), stream);
  }
  return convolved;
}

}  // namespace mixbench::caracal
