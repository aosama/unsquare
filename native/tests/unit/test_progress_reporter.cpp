#include <gtest/gtest.h>

#include <sstream>
#include <stdexcept>
#include <string>

#include "mixbench/progress_reporter.hpp"
#include "mixbench/trainer.hpp"

namespace {

class ManualClock : public mixbench::ProgressClock {
 public:
  double seconds() const override { return now_seconds; }
  double now_seconds = 0.0;
};

}  // namespace

TEST(ProgressReporter, should_print_at_the_first_update_then_wait_five_seconds) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("train", output, clock, false);
  reporter.update(0.0, "step 0/10 epoch 0");
  const std::string first_line = output.str();
  EXPECT_NE(first_line.find("0.0%"), std::string::npos);
  EXPECT_NE(first_line.find("ETA unknown"), std::string::npos);
  reporter.update(0.1, "step 1/10 epoch 0");
  EXPECT_EQ(output.str(), first_line);
  clock.now_seconds = 5.0;
  reporter.update(0.5, "step 5/10 epoch 0");
  EXPECT_NE(output.str().find("50.0%"), std::string::npos);
  EXPECT_NE(output.str().find("ETA 0m05s"), std::string::npos);
}

TEST(ProgressReporter, should_print_again_when_the_job_finishes_inside_the_interval) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("eval", output, clock, false);
  reporter.update(0.2, "blocks 1/5");
  clock.now_seconds = 1.0;
  reporter.update(1.0, "blocks 5/5");
  EXPECT_NE(output.str().find("100.0%"), std::string::npos);
}

// A run resumed at 50% that reaches 60% in 10 s has 40 s left; dividing by the
// whole 60% would claim under 7 s.
TEST(ProgressReporter, should_measure_the_eta_on_progress_since_a_resumed_start) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("distill", output, clock, false);
  reporter.begin_at_fraction(0.5);
  reporter.update(0.5, "step 50/100");
  EXPECT_NE(output.str().find("ETA unknown"), std::string::npos) << "no progress yet in this run";
  clock.now_seconds = 10.0;
  reporter.update(0.6, "step 60/100");
  EXPECT_NE(output.str().find("60.0% step 60/100 elapsed 10s ETA 0m40s"), std::string::npos) << output.str();
}

TEST(ProgressReporter, should_start_the_clock_when_the_starting_fraction_is_given) {
  ManualClock clock;
  clock.now_seconds = 100.0;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("train", output, clock, false);
  reporter.begin_at_fraction(0.0);
  clock.now_seconds = 120.0;
  reporter.update(0.5, "step 5/10");
  EXPECT_NE(output.str().find("elapsed 20s ETA 0m20s"), std::string::npos) << output.str();
}

TEST(ProgressReporter, should_report_an_unknown_eta_when_the_starting_fraction_is_already_complete) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("distill", output, clock, false);
  reporter.begin_at_fraction(1.0);
  clock.now_seconds = 3.0;
  reporter.update(1.0, "done");
  EXPECT_NE(output.str().find("100.0% done elapsed 3s ETA unknown"), std::string::npos) << output.str();
}

TEST(ProgressReporter, should_reject_a_starting_fraction_outside_zero_to_one_or_after_the_first_update) {
  ManualClock clock;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("train", output, clock, false);
  EXPECT_THROW(reporter.begin_at_fraction(-0.1), std::invalid_argument);
  EXPECT_THROW(reporter.begin_at_fraction(1.5), std::invalid_argument);
  reporter.update(0.1, "step 1/10");
  EXPECT_THROW(reporter.begin_at_fraction(0.1), std::logic_error);
}

TEST(ProgressReporter, should_report_unknown_eta_when_remaining_time_overflows_or_clock_regresses) {
  ManualClock clock;
  clock.now_seconds = 100.0;
  std::ostringstream output;
  mixbench::ProgressReporter reporter("train", output, clock, false);
  reporter.begin_at_fraction(0.0);
  clock.now_seconds = 90.0;  // regressed clock -> elapsed clamped to 0
  reporter.update(0.5, "step 5/10");
  EXPECT_NE(output.str().find("elapsed 0s ETA 0m00s"), std::string::npos) << output.str();

  std::ostringstream huge_output;
  ManualClock huge_clock;
  mixbench::ProgressReporter huge_reporter("train", huge_output, huge_clock, false);
  huge_reporter.begin_at_fraction(0.0);
  huge_clock.now_seconds = 1000.0;
  huge_reporter.update(1e-12, "tiny progress");
  EXPECT_NE(huge_output.str().find("ETA unknown"), std::string::npos) << huge_output.str();
}

TEST(TrainingProgressDetail, should_omit_the_loss_from_a_micro_batch_heartbeat) {
  const std::string micro = mixbench::training_micro_detail(2, 4, 4, 73, 0);
  EXPECT_EQ(micro, "micro 2/4 step 4/73 epoch 0");
  EXPECT_EQ(micro.find("loss"), std::string::npos);
  const std::string step = mixbench::training_step_detail(4, 73, 0, 7.591f);
  EXPECT_NE(step.find("loss 7.5910"), std::string::npos);
}
