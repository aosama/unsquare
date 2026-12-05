#pragma once

#include "mixbench/causal_fft.hpp"

namespace mixbench::caracal {

// Promoted to core mixbench/causal_fft.hpp so Caracal and SPECTRE share the
// GPU-causal row-paired FFT primitive. Re-exported here for source compatibility.
using mixbench::channel_paired_irfft;
using mixbench::channel_paired_rfft;

}  // namespace mixbench::caracal
