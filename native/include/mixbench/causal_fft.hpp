#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Real FFTs along the last axis of (..., C, N) rows, laid out so that rows with
// different leading indices (everything before the channel axis C) never share
// float32 rounding on CPU or GPU.
//
// Why this primitive lives in core: MLX 0.32.5's Metal real FFT packs adjacent
// rows 2m and 2m + 1 into one complex FFT of x + iy. When the FFT axis is not
// unit-stride or when an odd number of rows belongs to one leading index, rows
// from neighboring chunks or batch items can pair and couple at float32 epsilon
// scale (~1e-7 times the larger row). Making the tensor row-contiguous with an
// even channel count along axis -2 ensures only channels sharing the same
// leading index ever pair, preserving packed RFFT speed and strict causality
// for both Caracal and SPECTRE.

// Shortest power-of-two FFT length that computes a linear convolution of length
// sequence_length without circular wrap-around (next_power_of_two(2L - 1)).
int exact_causal_fft_length(int sequence_length);

// Computes the fft_length / 2 + 1 complex64 frequency bins of each float32 row
// of channel_rows (..., C, N), zero-padded to fft_length.
// Throws std::invalid_argument unless channel_rows is float32 with ndim >= 2
// and fft_length >= max(1, N).
mlx::core::array channel_paired_rfft(const mlx::core::array& channel_rows, int fft_length,
                                     mlx::core::StreamOrDevice stream = {});

// Computes the float32 rows (..., C, fft_length) from half spectra
// channel_spectra (..., C, fft_length / 2 + 1).
// Throws std::invalid_argument unless channel_spectra is complex64 with ndim >= 2,
// fft_length >= 1, and last axis == fft_length / 2 + 1.
mlx::core::array channel_paired_irfft(const mlx::core::array& channel_spectra, int fft_length,
                                      mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
