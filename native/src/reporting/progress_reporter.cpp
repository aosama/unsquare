#include "mixbench/progress_reporter.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mixbench {

namespace {

class SteadyProgressClock : public ProgressClock {
 public:
  double seconds() const override {
    const auto elapsed = std::chrono::steady_clock::now() - started_;
    return std::chrono::duration<double>(elapsed).count();
  }

 private:
  std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
};

// The rate is measured on the work done since the clock started, not on the
// whole fraction: a run resumed at 50% that finishes 1% more in a minute has
// 49 minutes left, not the half-minute that fraction / elapsed would claim.
std::string format_eta(double fraction_complete, double starting_fraction, double elapsed_seconds) {
  const double fraction_this_run = fraction_complete - starting_fraction;
  // Before any progress there is no rate yet, so a made-up ETA would be a lie.
  if (!std::isfinite(elapsed_seconds) || elapsed_seconds < 0.0 || !std::isfinite(fraction_complete) ||
      fraction_this_run <= 0.0 || fraction_complete > 1.0) {
    return "ETA unknown";
  }
  const double remaining_seconds = elapsed_seconds / fraction_this_run * (1.0 - fraction_complete);
  constexpr double kMaxDisplayableEtaSeconds = 1.0e9;
  if (!std::isfinite(remaining_seconds) || remaining_seconds < 0.0 || remaining_seconds > kMaxDisplayableEtaSeconds) {
    return "ETA unknown";
  }
  const std::int64_t remaining_whole = static_cast<std::int64_t>(remaining_seconds);
  const std::int64_t eta_minutes = remaining_whole / 60;
  const std::int64_t eta_seconds = remaining_whole % 60;
  return "ETA " + std::to_string(eta_minutes) + "m" + (eta_seconds < 10 ? "0" : "") + std::to_string(eta_seconds) + "s";
}

std::mutex& progress_output_mutex() {
  static std::mutex output_mutex;
  return output_mutex;
}

}  // namespace

void write_progress_line(std::ostream& output, const std::string& line) {
  const std::lock_guard<std::mutex> output_lock(progress_output_mutex());
  output << line << '\n' << std::flush;
}

struct ProgressReporter::State {
  std::string job_name;
  std::ostream* output = nullptr;
  const ProgressClock* clock = nullptr;
  std::unique_ptr<ProgressClock> owned_clock;
  std::mutex mutex;
  std::condition_variable wake;
  std::string detail;
  double fraction_complete = 0.0;
  double starting_fraction = 0.0;
  double started_at = -1.0;
  double last_print_at = -1.0;
  bool stop_thread = false;
  bool thread_started = false;
  std::thread heartbeat;

  void print_locked(double now_seconds) {
    const double elapsed = std::max(0.0, now_seconds - started_at);
    const std::int64_t elapsed_whole = std::isfinite(elapsed) ? static_cast<std::int64_t>(elapsed) : 0;
    std::ostringstream line;
    line << "[heartbeat] " << job_name << " " << std::fixed << std::setprecision(1) << (100.0 * fraction_complete)
         << "% " << detail << " elapsed " << elapsed_whole << "s "
         << format_eta(fraction_complete, starting_fraction, elapsed);
    write_progress_line(*output, line.str());
    last_print_at = now_seconds;
  }

  void begin(double fraction) {
    std::lock_guard<std::mutex> lock(mutex);
    if (started_at >= 0.0) {
      throw std::logic_error("a progress reporter's starting fraction must be set before its first update");
    }
    if (!(fraction >= 0.0) || fraction > 1.0) {
      throw std::invalid_argument("a starting fraction must be in [0, 1]");
    }
    starting_fraction = fraction;
    fraction_complete = fraction;
    started_at = clock->seconds();
  }

  void note(double fraction, const std::string& next_detail) {
    std::lock_guard<std::mutex> lock(mutex);
    fraction_complete = fraction;
    detail = next_detail;
    const double now_seconds = clock->seconds();
    if (started_at < 0.0) {
      started_at = now_seconds;
    }
    const bool is_first_print = last_print_at < 0.0;
    const bool interval_elapsed = !is_first_print && (now_seconds - last_print_at) >= 5.0;
    const bool finished = fraction >= 1.0;
    if (is_first_print || interval_elapsed || finished) {
      print_locked(now_seconds);
    }
  }

  void run_heartbeat() {
    std::unique_lock<std::mutex> lock(mutex);
    while (!stop_thread) {
      wake.wait_for(lock, std::chrono::seconds(5));
      if (stop_thread || started_at < 0.0) {
        continue;
      }
      const double now_seconds = clock->seconds();
      if (last_print_at >= 0.0 && now_seconds - last_print_at >= 5.0) {
        print_locked(now_seconds);
      }
    }
  }

  void start() {
    thread_started = true;
    heartbeat = std::thread(&State::run_heartbeat, this);
  }
};

ProgressReporter::ProgressReporter(std::string job_name, std::ostream& output, bool run_thread)
    : state_(std::make_unique<State>()) {
  state_->owned_clock = std::make_unique<SteadyProgressClock>();
  state_->job_name = std::move(job_name);
  state_->output = &output;
  state_->clock = state_->owned_clock.get();
  if (run_thread) {
    state_->start();
  }
}

ProgressReporter::ProgressReporter(std::string job_name, std::ostream& output, const ProgressClock& clock,
                                   bool run_thread)
    : state_(std::make_unique<State>()) {
  state_->job_name = std::move(job_name);
  state_->output = &output;
  state_->clock = &clock;
  if (run_thread) {
    state_->start();
  }
}

ProgressReporter::~ProgressReporter() {
  if (state_ && state_->thread_started) {
    {
      std::lock_guard<std::mutex> lock(state_->mutex);
      state_->stop_thread = true;
    }
    state_->wake.notify_one();
    state_->heartbeat.join();
  }
}

void ProgressReporter::begin_at_fraction(double starting_fraction) { state_->begin(starting_fraction); }

void ProgressReporter::update(double fraction_complete, const std::string& detail) {
  state_->note(fraction_complete, detail);
}

}  // namespace mixbench
