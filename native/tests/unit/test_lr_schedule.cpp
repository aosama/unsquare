#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "mixbench/lr_schedule.hpp"

namespace {

mixbench::LearningRateSchedule recipe() {
  mixbench::LearningRateSchedule schedule;
  schedule.warmup_steps = 100;
  schedule.peak = 3e-4;
  schedule.floor = 2e-5;
  return schedule;
}

}  // namespace

TEST(LearningRateSchedule, should_warm_up_linearly_and_return_to_the_peak_at_the_cosine_start) {
  const mixbench::LearningRateSchedule schedule = recipe();
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(0, 200, schedule), schedule.peak / 100.0);
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(99, 200, schedule), schedule.peak);
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(100, 200, schedule), schedule.peak);
}

TEST(LearningRateSchedule, should_not_land_exactly_on_the_floor_at_the_last_step) {
  const mixbench::LearningRateSchedule schedule = recipe();
  const double last = mixbench::learning_rate_at_step(199, 200, schedule);
  const double progress = 99.0 / 100.0;
  const double expected = schedule.floor + 0.5 * (schedule.peak - schedule.floor) * (1.0 + std::cos(M_PI * progress));
  EXPECT_DOUBLE_EQ(last, expected);
  EXPECT_GT(last, schedule.floor);
  EXPECT_LT(last, schedule.peak);
}

TEST(LearningRateSchedule, should_reject_a_negative_step_and_a_floor_above_the_peak) {
  const mixbench::LearningRateSchedule schedule = recipe();
  EXPECT_THROW(mixbench::learning_rate_at_step(-1, 200, schedule), std::invalid_argument);
  mixbench::LearningRateSchedule inverted = schedule;
  inverted.floor = inverted.peak + 1.0;
  EXPECT_THROW(mixbench::learning_rate_at_step(0, 10, inverted), std::invalid_argument);
}

TEST(LearningRateSchedule, should_start_the_cosine_at_the_peak_when_there_is_no_warmup) {
  mixbench::LearningRateSchedule schedule = recipe();
  schedule.warmup_steps = 0;
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(0, 10, schedule), schedule.peak);
}

TEST(LearningRateSchedule, should_clamp_at_the_floor_past_total_steps_and_reject_non_finite_bounds) {
  const mixbench::LearningRateSchedule schedule = recipe();
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(200, 200, schedule), schedule.floor);
  EXPECT_DOUBLE_EQ(mixbench::learning_rate_at_step(350, 200, schedule), schedule.floor);
  mixbench::LearningRateSchedule nan_floor = schedule;
  nan_floor.floor = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(mixbench::learning_rate_at_step(0, 10, nan_floor), std::invalid_argument);
  mixbench::LearningRateSchedule inf_peak = schedule;
  inf_peak.peak = std::numeric_limits<double>::infinity();
  EXPECT_THROW(mixbench::learning_rate_at_step(0, 10, inf_peak), std::invalid_argument);
}
