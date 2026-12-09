#include "mixbench/lr_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace mixbench {

double learning_rate_at_step(int step_index, int total_steps, const LearningRateSchedule& schedule) {
  if (step_index < 0) {
    throw std::invalid_argument("step_index must be >= 0, got " + std::to_string(step_index));
  }
  if (total_steps <= 0) {
    throw std::invalid_argument("total_steps must be positive, got " + std::to_string(total_steps));
  }
  if (schedule.warmup_steps < 0) {
    throw std::invalid_argument("warmup_steps must be >= 0, got " + std::to_string(schedule.warmup_steps));
  }
  const bool valid_bounds = std::isfinite(schedule.peak) && std::isfinite(schedule.floor) && schedule.peak > 0.0 &&
                            schedule.floor >= 0.0 && schedule.floor <= schedule.peak;
  if (!valid_bounds) {
    throw std::invalid_argument("learning-rate floor must be finite in [0, peak] and peak must be finite and positive");
  }
  if (step_index < schedule.warmup_steps) {
    return schedule.peak * static_cast<double>(step_index + 1) / static_cast<double>(schedule.warmup_steps);
  }
  const double cosine_span = static_cast<double>(std::max(total_steps - schedule.warmup_steps, 1));
  // Clamping prevents the cosine from rebounding back toward peak if queried past total_steps.
  const double progress = std::clamp(static_cast<double>(step_index - schedule.warmup_steps) / cosine_span, 0.0, 1.0);
  return schedule.floor + 0.5 * (schedule.peak - schedule.floor) * (1.0 + std::cos(std::numbers::pi * progress));
}

}  // namespace mixbench
