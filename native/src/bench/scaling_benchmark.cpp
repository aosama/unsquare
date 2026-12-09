#include "mixbench/scaling_benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/measured_layer.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/progress_reporter.hpp"
#include "mixbench/report_file.hpp"
#include "mixbench/scaling_report.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr const char* kSequenceLengthPlaceholder = "{sequence_length}";

void validate_benchmark(const ScalingBenchmarkConfig& benchmark, int sequence_length) {
  if (sequence_length < 2 || benchmark.batch_size < 1 || benchmark.d_model < 1 || benchmark.head_count < 1 ||
      benchmark.d_model % benchmark.head_count != 0) {
    throw std::invalid_argument("scaling needs sequence_length >= 2, positive sizes, and head_count dividing d_model");
  }
  if (benchmark.warmup_runs < 0 || benchmark.timed_runs < 1) {
    throw std::invalid_argument("scaling needs warmup_runs >= 0 and timed_runs >= 1");
  }
}

// sum(mix(x) * cotangent): a scalar whose gradient reaches every mixer tensor
// and the input. Trainable tensors arrive as arguments so value_and_grad sees them.
class MixerProbeLoss {
 public:
  MixerProbeLoss(std::shared_ptr<const TokenMixer> mixer, Gpt2Architecture architecture,
                 std::vector<std::string> parameter_names, mx::array cotangent, mx::StreamOrDevice stream)
      : mixer_(std::move(mixer)),
        architecture_(architecture),
        parameter_names_(std::move(parameter_names)),
        cotangent_(std::move(cotangent)),
        stream_(std::move(stream)) {}

  // arguments[0] is the input; the rest follow parameter_names_.
  mx::array operator()(const std::vector<mx::array>& arguments) const {
    NamedParameters parameters;
    for (std::size_t parameter_index = 0; parameter_index < parameter_names_.size(); ++parameter_index) {
      parameters.emplace(parameter_names_[parameter_index], arguments[parameter_index + 1]);
    }
    const mx::array mixed =
        mixer_->mix(parameters, kMeasuredLayerIndex, architecture_, arguments[0], Gpt2ForwardOptions{}, stream_);
    return mx::sum(mx::astype(mx::multiply(mixed, cotangent_, stream_), mx::float32, stream_), stream_);
  }

 private:
  std::shared_ptr<const TokenMixer> mixer_;
  Gpt2Architecture architecture_;
  std::vector<std::string> parameter_names_;
  mx::array cotangent_;
  mx::StreamOrDevice stream_;
};

double seconds_for_one_pass(const std::function<std::vector<mx::array>(const std::vector<mx::array>&)>& loss_and_grads,
                            const std::vector<mx::array>& primals) {
  const auto started = std::chrono::steady_clock::now();
  // eval blocks until the GPU finishes, so the wall time covers the whole forward + backward.
  mx::eval(loss_and_grads(primals));
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
}

double median_of(std::vector<double> run_seconds) {
  std::sort(run_seconds.begin(), run_seconds.end());
  const std::size_t middle = run_seconds.size() / 2;
  return run_seconds.size() % 2 == 1 ? run_seconds[middle] : 0.5 * (run_seconds[middle - 1] + run_seconds[middle]);
}

// value_and_grad returns (value, gradients); the timed pass evaluates both.
std::vector<mx::array> value_and_gradients(const mx::ValueAndGradFn& differentiated,
                                           const std::vector<mx::array>& primals) {
  auto [values, gradients] = differentiated(primals);
  values.insert(values.end(), gradients.begin(), gradients.end());
  return values;
}

ScalingMeasurement time_case(const ScalingCaseConfig& scaling_case, const ScalingBenchmarkConfig& benchmark,
                             int sequence_length, mx::StreamOrDevice stream, mx::Dtype compute_dtype) {
  const MethodSections method_sections =
      scaling_case.settings_template.empty()
          ? MethodSections{}
          : MethodSections{{scaling_case.mixer_name, settings_for_length(scaling_case.settings_template, sequence_length)}};
  const std::shared_ptr<const TokenMixer> mixer = make_token_mixer(scaling_case.mixer_name, method_sections);
  const Gpt2Architecture architecture{0, sequence_length, benchmark.d_model, 1, benchmark.head_count,
                                      4 * benchmark.d_model};
  const NamedParameters parameters = measured_layer_parameters(*mixer, architecture, stream);
  const mx::Shape hidden_shape{benchmark.batch_size, sequence_length, benchmark.d_model};
  std::vector<std::string> parameter_names;
  mx::array hidden_input = scaled_normal(hidden_shape, 1.0f, 3, stream);
  if (compute_dtype != hidden_input.dtype()) {
    hidden_input = mx::astype(hidden_input, compute_dtype, stream);
  }
  std::vector<mx::array> primals{std::move(hidden_input)};
  for (const auto& [parameter_name, parameter] : parameters) {
    parameter_names.push_back(parameter_name);
    primals.push_back(parameter);
  }
  mx::array cotangent = scaled_normal(hidden_shape, 1.0f, 4, stream);
  if (compute_dtype != cotangent.dtype()) {
    cotangent = mx::astype(cotangent, compute_dtype, stream);
  }
  primals.push_back(cotangent);
  mx::eval(primals);
  primals.pop_back();
  const MixerProbeLoss loss(mixer, architecture, parameter_names, std::move(cotangent), stream);
  std::vector<int> argument_numbers(primals.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  const mx::ValueAndGradFn differentiated =
      mx::value_and_grad(std::function<std::vector<mx::array>(const std::vector<mx::array>&)>(
                             [loss](const std::vector<mx::array>& arguments) { return std::vector<mx::array>{loss(arguments)}; }),
                         argument_numbers);
  // The closures exist because value_and_grad takes a std::function; the pass itself is plain.
  const std::function<std::vector<mx::array>(const std::vector<mx::array>&)> loss_and_grads =
      [&differentiated](const std::vector<mx::array>& arguments) { return value_and_gradients(differentiated, arguments); };
  for (int warmup_index = 0; warmup_index < benchmark.warmup_runs; ++warmup_index) {
    seconds_for_one_pass(loss_and_grads, primals);
  }
  mx::clear_cache();
  mx::reset_peak_memory();
  std::vector<double> run_seconds;
  for (int run_index = 0; run_index < benchmark.timed_runs; ++run_index) {
    run_seconds.push_back(seconds_for_one_pass(loss_and_grads, primals));
  }
  ScalingMeasurement measurement{scaling_case.label, sequence_length};
  measurement.median_seconds = median_of(run_seconds);
  measurement.fastest_seconds = *std::min_element(run_seconds.begin(), run_seconds.end());
  measurement.peak_memory_bytes = mx::get_peak_memory();
  return measurement;
}

std::string measurement_detail(const ScalingCaseConfig& scaling_case, int sequence_length) {
  return scaling_case.label + " n=" + std::to_string(sequence_length);
}

}  // namespace

std::string settings_for_length(const std::string& settings_template, int sequence_length) {
  std::string settings = settings_template;
  const std::string placeholder(kSequenceLengthPlaceholder);
  const std::string length_text = std::to_string(sequence_length);
  for (std::size_t found = settings.find(placeholder); found != std::string::npos;
       found = settings.find(placeholder, found + length_text.size())) {
    settings.replace(found, placeholder.size(), length_text);
  }
  return settings;
}

ScalingMeasurement measure_scaling_case(const ScalingCaseConfig& scaling_case, const ScalingBenchmarkConfig& benchmark,
                                        int sequence_length, mx::StreamOrDevice stream, mx::Dtype compute_dtype) {
  validate_benchmark(benchmark, sequence_length);
  if (scaling_case.max_sequence_length > 0 && sequence_length > scaling_case.max_sequence_length) {
    ScalingMeasurement skipped{scaling_case.label, sequence_length};
    skipped.status = MeasurementStatus::SkippedAboveCaseLimit;
    return skipped;
  }
  try {
    return time_case(scaling_case, benchmark, sequence_length, stream, compute_dtype);
  } catch (const std::invalid_argument&) {
    throw;  // a configuration mistake, not a measurement outcome
  } catch (const std::exception& failure) {
    ScalingMeasurement failed{scaling_case.label, sequence_length};
    failed.status = MeasurementStatus::Failed;
    failed.failure_reason = failure.what();
    return failed;
  }
}

std::vector<ScalingMeasurement> run_scaling_sweep(const ScalingBenchmarkConfig& benchmark, std::ostream& output,
                                                  mx::StreamOrDevice stream, mx::Dtype compute_dtype) {
  const int total_measurements = static_cast<int>(benchmark.cases.size() * benchmark.sequence_lengths.size());
  ProgressReporter reporter("scaling", output, true);
  std::vector<ScalingMeasurement> measurements;
  for (const ScalingCaseConfig& scaling_case : benchmark.cases) {
    for (const int sequence_length : benchmark.sequence_lengths) {
      reporter.update(static_cast<double>(measurements.size()) / total_measurements,
                      measurement_detail(scaling_case, sequence_length));
      measurements.push_back(measure_scaling_case(scaling_case, benchmark, sequence_length, stream, compute_dtype));
      // Each case starts from an empty cache, so one case's buffers cannot hide the next one's peak.
      mx::clear_cache();
    }
  }
  reporter.update(1.0, "done");
  return measurements;
}

std::vector<ScalingMeasurement> run_scaling_benchmark(const ExperimentConfig& experiment, std::ostream& output) {
  apply_compute_config(experiment);
  const mx::Device device = device_of(experiment);
  const ScalingBenchmarkConfig& benchmark = require_scaling(experiment);
  const std::vector<ScalingMeasurement> measurements =
      run_scaling_sweep(benchmark, output, device, compute_dtype_of(experiment));
  const std::filesystem::path output_directory(benchmark.output_directory);
  std::filesystem::create_directories(output_directory);
  const std::string device_name = device.type == mx::Device::gpu ? "gpu" : "cpu";
  write_report_file(output_directory / "scaling.csv", scaling_csv(measurements));
  const std::string summary = scaling_markdown(measurements, benchmark.cases, device_name);
  write_report_file(output_directory / "scaling.md", summary);
  write_progress_line(output, summary);
  return measurements;
}

}  // namespace mixbench
