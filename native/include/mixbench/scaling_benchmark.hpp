#pragma once

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// The complexity claim, measured (Issue #5, T4.2). One mixer layer, forward
// plus backward, timed at growing sequence lengths. A mixer that is truly
// O(n log n) has a log-log slope near 1; softmax attention is quadratic in its
// score matrix and drifts toward 2 as n grows.
//
// The layer is built the way the bench builds every model: random GPT-2-shaped
// softmax-attention tensors for one block, handed to the mixer's own
// transplant_block. So any registered mixer can be measured without code here.

enum class MeasurementStatus { Measured, SkippedAboveCaseLimit, Failed };

struct ScalingMeasurement {
  std::string case_label;
  int sequence_length = 0;
  MeasurementStatus status = MeasurementStatus::Measured;
  double median_seconds = 0;
  double fastest_seconds = 0;
  std::size_t peak_memory_bytes = 0;
  // Empty when the measurement succeeded; populated only with a failure. Defaults
  // to empty so the two-field aggregate init in the bench stays warning-clean.
  std::string failure_reason = "";
};

// The mixer settings for one sequence length: every "{sequence_length}" in the
// case's settings becomes the number. That is how a case asks for a
// full-context kernel (N = n) without the bench knowing what N means to a method.
std::string settings_for_length(const std::string& settings_template, int sequence_length);

// Measures one case at one length: `warmup_runs` untimed runs (they absorb
// kernel compilation), then `timed_runs` runs of forward + backward with the
// gradient of every mixer tensor and of the input evaluated. Peak memory is
// MLX's high-water mark over the timed runs. Throws std::invalid_argument for
// non-positive sizes or run counts.
ScalingMeasurement measure_scaling_case(const ScalingCaseConfig& scaling_case, const ScalingBenchmarkConfig& benchmark,
                                        int sequence_length, mlx::core::StreamOrDevice stream = {},
                                        mlx::core::Dtype compute_dtype = mlx::core::float32);

// Every case at every length, in order, with progress, elapsed and ETA at least
// every five seconds. A length above a case's max_sequence_length is recorded
// as skipped, and a failure (an allocation MLX refuses) as failed, so one case
// cannot end the sweep.
std::vector<ScalingMeasurement> run_scaling_sweep(const ScalingBenchmarkConfig& benchmark, std::ostream& output,
                                                  mlx::core::StreamOrDevice stream = {},
                                                  mlx::core::Dtype compute_dtype = mlx::core::float32);

// The app entry point: applies the compute section, runs the sweep, writes the
// CSV and Markdown reports into the configured directory and prints the summary.
std::vector<ScalingMeasurement> run_scaling_benchmark(const ExperimentConfig& experiment, std::ostream& output);

}  // namespace mixbench
