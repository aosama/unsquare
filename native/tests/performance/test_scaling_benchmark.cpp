#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <mlx/mlx.h>

#include "mixbench/scaling_benchmark.hpp"
#include "mixbench/scaling_report.hpp"

namespace {

constexpr char kSpectreFixedSettings[] =
    "d_model: 768\nhead_count: 12\nn_fft: 1024\ngate_hidden_width: 64\ncausal_chunk_count: 4\ngate_pooling: causal_prefix_mean\n";
constexpr char kSpectreFullContextSettings[] =
    "d_model: 768\nhead_count: 12\nn_fft: {sequence_length}\ngate_hidden_width: 64\ncausal_chunk_count: 4\ngate_pooling: causal_prefix_mean\n";

mixbench::ScalingBenchmarkConfig cpu_sweep_config() {
  mixbench::ScalingBenchmarkConfig benchmark;
  benchmark.sequence_lengths = {1024, 2048, 4096, 8192};
  benchmark.batch_size = 1;
  benchmark.d_model = 768;
  benchmark.head_count = 12;
  benchmark.warmup_runs = 1;
  benchmark.timed_runs = 2;
  benchmark.output_directory = "runs/scaling-cpu-test";
  benchmark.cases = {
      {"spectre fixed N=1024", "spectre", kSpectreFixedSettings, 0, 1.15},
      {"spectre full-context N=n", "spectre", kSpectreFullContextSettings, 0, 1.3},
      {"softmax attention", "softmax", "", 8192, std::nullopt},
  };
  return benchmark;
}

double optional_slope(const mixbench::CaseScaling& case_scaling) {
  return case_scaling.time_slope.has_value() ? *case_scaling.time_slope : std::numeric_limits<double>::quiet_NaN();
}

const mixbench::CaseScaling* find_case(const std::vector<mixbench::CaseScaling>& case_scalings,
                                       const std::string& label) {
  for (const mixbench::CaseScaling& case_scaling : case_scalings) {
    if (case_scaling.case_label == label) {
      return &case_scaling;
    }
  }
  return nullptr;
}

// Run the 12-point CPU sweep once for the entire fixture rather than three times.
class ScalingBenchmark : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    measurements_ = mixbench::run_scaling_sweep(cpu_sweep_config(), std::cout, mlx::core::Device::cpu);
    case_scalings_ = mixbench::fit_case_scaling(measurements_);
  }

  static std::vector<mixbench::ScalingMeasurement> measurements_;
  static std::vector<mixbench::CaseScaling> case_scalings_;
};

std::vector<mixbench::ScalingMeasurement> ScalingBenchmark::measurements_;
std::vector<mixbench::CaseScaling> ScalingBenchmark::case_scalings_;

}  // namespace

TEST_F(ScalingBenchmark, should_measure_all_cases_without_failure) {
  ASSERT_GE(measurements_.size(), 3u * 4u);
  for (const mixbench::ScalingMeasurement& measurement : measurements_) {
    EXPECT_EQ(static_cast<int>(measurement.status), static_cast<int>(mixbench::MeasurementStatus::Measured))
        << "case " << measurement.case_label << " at n=" << measurement.sequence_length << " failed: "
        << measurement.failure_reason;
  }
}

TEST_F(ScalingBenchmark, should_fit_finite_time_slopes_when_enough_points) {
  for (const mixbench::CaseScaling& case_scaling : case_scalings_) {
    ASSERT_TRUE(case_scaling.time_slope.has_value()) << case_scaling.case_label << " has too few measured points";
    EXPECT_FALSE(std::isnan(*case_scaling.time_slope)) << case_scaling.case_label << " slope is NaN";
  }
}

TEST_F(ScalingBenchmark, should_show_softmax_scales_faster_than_fixed_window_spectre) {
  const mixbench::CaseScaling* fixed_window = find_case(case_scalings_, "spectre fixed N=1024");
  const mixbench::CaseScaling* softmax = find_case(case_scalings_, "softmax attention");
  ASSERT_NE(fixed_window, nullptr);
  ASSERT_NE(softmax, nullptr);
  EXPECT_GT(optional_slope(*softmax), optional_slope(*fixed_window))
      << "softmax should scale faster than the fixed-window SPECTRE case";
}
