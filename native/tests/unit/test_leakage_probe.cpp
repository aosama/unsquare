#include "mixbench/leakage_probe.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

mixbench::LeakageReport honest_report() {
  mixbench::LeakageReport report;
  report.position0_loss = 7.0;
  report.future_logit_change = 0.0;
  report.prefix_logit_change = 0.0;
  return report;
}

}  // namespace

TEST(LeakageVerdict, should_call_an_honest_report_causal_consistent) {
  EXPECT_EQ(mixbench::leakage_verdict(honest_report()), "causal-consistent");
  EXPECT_TRUE(mixbench::is_causal_consistent(honest_report()));
}

TEST(LeakageVerdict, should_report_a_moving_past_before_any_other_failure) {
  mixbench::LeakageReport report = honest_report();
  report.future_logit_change = 0.5;
  report.position0_loss = 0.01;
  report.prefix_logit_change = 2.0;
  EXPECT_EQ(mixbench::leakage_verdict(report).rfind("LEAKS (future tail", 0), 0u);
}

TEST(LeakageVerdict, should_flag_a_near_zero_position0_loss_as_reading_the_future) {
  mixbench::LeakageReport report = honest_report();
  report.position0_loss = 0.0028;  // the R8 paper-math checkpoint's score
  EXPECT_EQ(mixbench::leakage_verdict(report), "LEAKS (reads future)");
}

TEST(LeakageVerdict, should_flag_a_length_dependent_layout) {
  mixbench::LeakageReport report = honest_report();
  report.prefix_logit_change = 2.4;  // the R10 length-relative layout before Issue #6
  EXPECT_EQ(mixbench::leakage_verdict(report).rfind("NOT PREFIX-CONSISTENT", 0), 0u);
}

TEST(LeakageVerdict, should_accept_the_measured_gpu_gemm_prefix_gap) {
  mixbench::LeakageReport report = honest_report();
  report.prefix_logit_change = 0.005806;  // stock GPT-2 small, 24 WikiText blocks, GPU
  EXPECT_TRUE(mixbench::is_causal_consistent(report));
}

TEST(LeakageVerdict, should_reject_a_prefix_gap_just_past_the_rounding_allowance) {
  const mixbench::LeakageThresholds thresholds;
  mixbench::LeakageReport report = honest_report();
  report.prefix_logit_change = thresholds.prefix_change_tolerance + 1e-6;
  EXPECT_EQ(mixbench::leakage_verdict(report, thresholds).rfind("NOT PREFIX-CONSISTENT", 0), 0u);
}

TEST(LeakageVerdict, should_accept_values_exactly_at_each_threshold) {
  const mixbench::LeakageThresholds thresholds;
  mixbench::LeakageReport report = honest_report();
  report.future_logit_change = thresholds.future_change_tolerance;
  report.position0_loss = thresholds.honest_position0_loss_floor;
  report.prefix_logit_change = thresholds.prefix_change_tolerance;
  EXPECT_TRUE(mixbench::is_causal_consistent(report, thresholds));
}

TEST(LeakageVerdict, should_classify_each_failure_without_reading_the_printed_text) {
  mixbench::LeakageReport tail_report = honest_report();
  tail_report.future_logit_change = 0.5;
  mixbench::LeakageReport position0_report = honest_report();
  position0_report.position0_loss = 0.0028;
  mixbench::LeakageReport prefix_report = honest_report();
  prefix_report.prefix_logit_change = 2.4;
  EXPECT_EQ(mixbench::classify_leakage(honest_report()), mixbench::LeakageVerdict::CausalConsistent);
  EXPECT_EQ(mixbench::classify_leakage(tail_report), mixbench::LeakageVerdict::FutureTailMovesPast);
  EXPECT_EQ(mixbench::classify_leakage(position0_report), mixbench::LeakageVerdict::ReadsFutureAtPositionZero);
  EXPECT_EQ(mixbench::classify_leakage(prefix_report), mixbench::LeakageVerdict::NotPrefixConsistent);
}

TEST(LeakageVerdict, should_reject_non_finite_metrics_instead_of_calling_them_causal_consistent) {
  const double quiet_nan = std::numeric_limits<double>::quiet_NaN();
  const double positive_inf = std::numeric_limits<double>::infinity();
  for (const double bad_reading : {quiet_nan, positive_inf}) {
    mixbench::LeakageReport bad_tail = honest_report();
    bad_tail.future_logit_change = bad_reading;
    EXPECT_EQ(mixbench::classify_leakage(bad_tail), mixbench::LeakageVerdict::NonFiniteOutput);
    EXPECT_FALSE(mixbench::is_causal_consistent(bad_tail));
    EXPECT_EQ(mixbench::leakage_verdict(bad_tail).rfind("NON-FINITE", 0), 0u);

    mixbench::LeakageReport bad_pos0 = honest_report();
    bad_pos0.position0_loss = bad_reading;
    EXPECT_EQ(mixbench::classify_leakage(bad_pos0), mixbench::LeakageVerdict::NonFiniteOutput);

    mixbench::LeakageReport bad_prefix = honest_report();
    bad_prefix.prefix_logit_change = bad_reading;
    EXPECT_EQ(mixbench::classify_leakage(bad_prefix), mixbench::LeakageVerdict::NonFiniteOutput);
  }
}

TEST(LeakageVerdict, should_print_every_test_and_the_verdict) {
  const std::string text = mixbench::format_leakage_report("softmax", honest_report());
  for (const char* expected : {"A. loss at position 0", "B. mean loss", "C. loss before split", "D. past-logit",
                               "E. logit change", "-> causal-consistent"}) {
    EXPECT_NE(text.find(expected), std::string::npos) << expected;
  }
}

TEST(LeakageProbeInputs, should_reject_settings_the_blocks_cannot_satisfy) {
  support::TinyGpt2Shape shape;
  shape.context_length = 80;
  const auto mixer = std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>();
  const mixbench::ImportedGpt2 model = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 3, mx::Device::cpu), shape.head_count, *mixer, mx::Device::cpu);
  const mixbench::Gpt2ModelSpec spec{model.architecture, mixer};
  const mx::array blocks = support::tiny_token_batch(1, 80, shape.vocabulary_size, 4, mx::Device::cpu);
  std::ostringstream output;
  mixbench::LeakageProbeSettings past_the_end;
  past_the_end.split_position = 80;
  past_the_end.prefix_lengths = {40};
  EXPECT_THROW(mixbench::probe_leakage(spec, model.parameters, blocks, past_the_end, output, mx::Device::cpu),
               std::invalid_argument);
  mixbench::LeakageProbeSettings long_prefix;
  long_prefix.split_position = 40;
  long_prefix.prefix_lengths = {80};
  EXPECT_THROW(mixbench::probe_leakage(spec, model.parameters, blocks, long_prefix, output, mx::Device::cpu),
               std::invalid_argument);
  mixbench::LeakageProbeSettings no_prefix;
  no_prefix.split_position = 40;
  no_prefix.prefix_lengths = {};
  EXPECT_THROW(mixbench::probe_leakage(spec, model.parameters, blocks, no_prefix, output, mx::Device::cpu),
               std::invalid_argument);
  const mx::array short_blocks = support::tiny_token_batch(1, 64, shape.vocabulary_size, 5, mx::Device::cpu);
  mixbench::LeakageProbeSettings fits_short;
  fits_short.split_position = 32;
  fits_short.prefix_lengths = {40};
  EXPECT_THROW(mixbench::probe_leakage(spec, model.parameters, short_blocks, fits_short, output, mx::Device::cpu),
               std::invalid_argument);
}
