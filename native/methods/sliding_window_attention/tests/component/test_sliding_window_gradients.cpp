// Gradient correctness gate (#25, E0.3): central finite differences against autodiff for every tensor of
// the sliding-window mixer and for its input. The tiled kernel is built from pad, slice, concatenate and
// where, and a wrong gradient through any of them (a mask applied to the wrong tile, a padded row leaking)
// would train silently and badly, so autodiff is proven here, not trusted. Run on every device.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/matmul_precision.hpp"
#include "mixbench/sliding_window_attention/sliding_window_attention.hpp"
#include "mixbench/sliding_window_sinks.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace sliding_window = mixbench::sliding_window_attention;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
// 8 tokens with a window of 3: three tiles, the last one ragged, so tile seams and padding are both exercised.
constexpr int kTokenCount = 8;
constexpr int kWindowSize = 3;
// Two sinks (#30): queries 5..7 read tokens 0 and 1 through the sink columns, while queries 2..4 still
// hold token 1 in their band, so both the sink path and the overlap mask carry gradient.
constexpr int kSinkTokenCount = 2;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// Same rule as the SPECTRE gate: an entry passes within 1% of max(|finite difference|, tensor RMS), because a
// per-entry relative error is meaningless where the true gradient is near zero and float32 noise dominates.
constexpr double kRelativeTolerance = 1e-2;

class SlidingWindowGradients : public support::DeviceTest {};

struct TensorSet {
  std::vector<std::string> names;  // the four mixer tensors, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

TensorSet make_random_tensors() {
  TensorSet probe_tensors;
  const std::vector<std::pair<std::string, mx::Shape>> tensors = {
      {"blocks.0.mixer.output_bias", {kDModel}},
      {"blocks.0.mixer.output_weight", {kDModel, kDModel}},
      {"blocks.0.mixer.qkv_bias", {3 * kDModel}},
      {"blocks.0.mixer.qkv_weight", {kDModel, 3 * kDModel}},
      {"input", {1, kTokenCount, kDModel}}};
  unsigned seed = 200;
  for (const auto& [name, shape] : tensors) {
    const std::size_t element_count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    std::vector<float> random_entries = support::random_float_values(element_count, seed++);
    for (float& entry : random_entries) {
      entry *= 0.5f;
    }
    probe_tensors.names.push_back(name);
    probe_tensors.host_values.push_back(std::move(random_entries));
    probe_tensors.shapes.push_back(shape);
  }
  probe_tensors.cotangent_values = support::random_float_values(kTokenCount * kDModel, 9);
  return probe_tensors;
}

std::vector<mx::array> to_device(const TensorSet& probe_tensors, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    arrays.push_back(support::to_device_array(probe_tensors.host_values[tensor_index],
                                              probe_tensors.shapes[tensor_index], device));
  }
  return arrays;
}

// sum(mixer(input) * cotangent) as a function of every tensor. A functor rather than a lambda so one
// definition serves both value_and_grad and each finite-difference probe.
struct MixerLoss {
  const TensorSet& probe_tensors;
  mx::array cotangent;
  // The device under test, passed to mix() explicitly so the gate does not depend on the
  // fixture having set MLX's default device.
  mx::Device mixing_device;
  sliding_window::SlidingWindowSettings settings;

  std::vector<mx::array> operator()(const std::vector<mx::array>& arguments) const {
    mixbench::NamedParameters parameters;
    for (std::size_t tensor_index = 0; tensor_index + 1 < probe_tensors.names.size(); ++tensor_index) {
      parameters.emplace(probe_tensors.names[tensor_index], arguments[tensor_index]);
    }
    const sliding_window::SlidingWindowAttentionMixer mixer(settings);
    const mixbench::Gpt2Architecture architecture{0, kTokenCount, kDModel, 1, kHeadCount, 4 * kDModel};
    const mx::array mixed = mixer.mix(parameters, 0, architecture, arguments.back(), {}, mixing_device);
    return {mx::sum(mx::multiply(mixed, cotangent))};
  }

  float value_at(const std::vector<std::vector<float>>& entries_by_tensor, const mx::Device& device) const {
    TensorSet shifted = probe_tensors;
    shifted.host_values = entries_by_tensor;
    mx::array loss = (*this)(to_device(shifted, device))[0];
    mx::eval(loss);
    return loss.item<float>();
  }
};

MixerLoss make_mixer_loss(const TensorSet& probe_tensors, const mx::Device& device,
                          const sliding_window::SlidingWindowSettings& settings) {
  return MixerLoss{probe_tensors,
                   support::to_device_array(probe_tensors.cotangent_values, {1, kTokenCount, kDModel}, device),
                   device, settings};
}

std::vector<mx::array> autodiff_gradients(const TensorSet& probe_tensors, const mx::Device& device,
                                          const sliding_window::SlidingWindowSettings& settings) {
  std::vector<int> argument_numbers(probe_tensors.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(make_mixer_loss(probe_tensors, device, settings), argument_numbers)(
             to_device(probe_tensors, device))
      .second;
}

const std::vector<sliding_window::SlidingWindowSettings> kSettingsUnderTest = {{kWindowSize, 0},
                                                                          {kWindowSize, kSinkTokenCount}};

double root_mean_square(const std::vector<float>& tensor_entries) {
  double sum_of_squares = 0.0;
  for (const float entry : tensor_entries) {
    sum_of_squares += static_cast<double>(entry) * entry;
  }
  return std::sqrt(sum_of_squares / static_cast<double>(tensor_entries.size()));
}

float largest_magnitude(const std::vector<float>& tensor_entries) {
  float largest = 0.0f;
  for (const float entry : tensor_entries) {
    largest = std::max(largest, std::abs(entry));
  }
  return largest;
}

void expect_tensor_matches_finite_differences(const TensorSet& probe_tensors, const MixerLoss& loss,
                                              std::size_t tensor_index, const std::vector<float>& autodiff,
                                              const mx::Device& device) {
  const double tensor_rms = root_mean_square(autodiff);
  const std::size_t element_count = probe_tensors.host_values[tensor_index].size();
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * static_cast<std::size_t>(sample)) / static_cast<std::size_t>(sample_count);
    std::vector<std::vector<float>> shifted = probe_tensors.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss.value_at(shifted, device);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss.value_at(shifted, device);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    EXPECT_NEAR(autodiff[entry], finite_difference, kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms))
        << probe_tensors.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(SlidingWindowGradients);

TEST_P(SlidingWindowGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet probe_tensors = make_random_tensors();
  for (const sliding_window::SlidingWindowSettings& settings : kSettingsUnderTest) {
    SCOPED_TRACE("sink tokens " + std::to_string(settings.sink_token_count));
    const MixerLoss loss = make_mixer_loss(probe_tensors, GetParam(), settings);
    const std::vector<mx::array> gradients = autodiff_gradients(probe_tensors, GetParam(), settings);
    for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
      expect_tensor_matches_finite_differences(probe_tensors, loss, tensor_index,
                                               support::to_host_floats(gradients[tensor_index]), GetParam());
    }
  }
}

TEST_P(SlidingWindowGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  // Guards against a vacuous gate: a tensor whose gradient is identically zero cannot be checked by differences.
  const TensorSet probe_tensors = make_random_tensors();
  for (const sliding_window::SlidingWindowSettings& settings : kSettingsUnderTest) {
    const std::vector<mx::array> gradients = autodiff_gradients(probe_tensors, GetParam(), settings);
    for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
      const float largest = largest_magnitude(support::to_host_floats(gradients[tensor_index]));
      EXPECT_GT(largest, 1e-6f) << probe_tensors.names[tensor_index] << " has an identically zero gradient (sinks "
                                << settings.sink_token_count << ")";
    }
  }
}

TEST_P(SlidingWindowGradients, should_change_the_gradient_when_sinks_are_added) {
  // Guards against a sink path that the gradient never reaches: the sinks change which keys the last
  // queries read, so the input gradient must move.
  const TensorSet probe_tensors = make_random_tensors();
  const std::vector<float> without_sinks =
      support::to_host_floats(autodiff_gradients(probe_tensors, GetParam(), kSettingsUnderTest[0]).back());
  const std::vector<float> with_sinks =
      support::to_host_floats(autodiff_gradients(probe_tensors, GetParam(), kSettingsUnderTest[1]).back());
  EXPECT_NE(without_sinks, with_sinks);
}

TEST(SlidingWindowFlashMetalParity, should_match_cpu_forward_and_backward_at_gpt2_head_width_64) {
  if (!mx::metal::is_available()) {
    GTEST_SKIP() << "no Metal GPU available";
  }
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  constexpr int kBatch = 1;
  constexpr int kHeads = 2;
  constexpr int kTokens = 128;
  constexpr int kWidth = 64;
  constexpr int kWin = 32;
  constexpr float kScale = 0.125f;
  const std::vector<float> q_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 801);
  const std::vector<float> k_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 802);
  const std::vector<float> v_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 803);
  const std::vector<float> cot_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 804);

  for (const int sink_count : {0, 4}) {
    SCOPED_TRACE("sink_count=" + std::to_string(sink_count));
    auto run_on = [&](const mx::Device& device) {
      const mx::array q = support::to_device_array(q_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array k = support::to_device_array(k_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array v = support::to_device_array(v_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array cot = support::to_device_array(cot_host, {kBatch, kHeads, kTokens, kWidth}, device);
      auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
        const mx::array out = mixbench::window_softmax_attention(args[0], args[1], args[2], kWin, sink_count, kScale,
                                                                 0.0f, false, device);
        return {mx::sum(mx::multiply(out, cot, device), false, device)};
      };
      const auto [vals, grads] = mx::value_and_grad(loss_fn, {0, 1, 2})({q, k, v});
      return std::pair<float, std::vector<std::vector<float>>>{
          support::to_host_floats(vals[0])[0],
          {support::to_host_floats(grads[0]), support::to_host_floats(grads[1]), support::to_host_floats(grads[2])}};
    };
    const auto [cpu_loss, cpu_grads] = run_on(mx::Device::cpu);
    const auto [gpu_loss, gpu_grads] = run_on(mx::Device::gpu);
    EXPECT_NEAR(gpu_loss, cpu_loss, 1e-3 * std::max(1.0f, std::abs(cpu_loss)));
    for (std::size_t idx = 0; idx < cpu_grads.size(); ++idx) {
      EXPECT_TRUE(support::is_close(gpu_grads[idx], support::widen_to_double(cpu_grads[idx]), 1e-3, 1e-3))
          << "grad " << idx;
    }
  }
}

TEST(SlidingWindowFlashMetalParity, should_match_cpu_for_multi_block_sink_backward_and_reject_invalid_inputs) {
  if (!mx::metal::is_available()) {
    GTEST_SKIP() << "no Metal GPU available";
  }
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  // N=512, W=32 -> 480 sink queries > 256 block size, exercising multi-block sink reduction (block_count=2).
  constexpr int kTokens = 512;
  constexpr int kWidth = 64;
  constexpr int kWin = 32;
  constexpr int kSinks = 4;
  constexpr float kScale = 0.125f;
  const std::vector<float> q_host = support::random_float_values(kTokens * kWidth, 811);
  const std::vector<float> k_host = support::random_float_values(kTokens * kWidth, 812);
  const std::vector<float> v_host = support::random_float_values(kTokens * kWidth, 813);
  const std::vector<float> cot_host = support::random_float_values(kTokens * kWidth, 814);
  auto run_on = [&](const mx::Device& device) {
    const mx::array q = support::to_device_array(q_host, {1, 1, kTokens, kWidth}, device);
    const mx::array k = support::to_device_array(k_host, {1, 1, kTokens, kWidth}, device);
    const mx::array v = support::to_device_array(v_host, {1, 1, kTokens, kWidth}, device);
    const mx::array cot = support::to_device_array(cot_host, {1, 1, kTokens, kWidth}, device);
    auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
      const mx::array out = mixbench::window_softmax_attention(args[0], args[1], args[2], kWin, kSinks, kScale,
                                                               0.0f, false, device);
      return {mx::sum(mx::multiply(out, cot, device), false, device)};
    };
    const auto [vals, grads] = mx::value_and_grad(loss_fn, {0, 1, 2})({q, k, v});
    return std::vector<std::vector<float>>{support::to_host_floats(grads[0]), support::to_host_floats(grads[1]),
                                           support::to_host_floats(grads[2])};
  };
  const auto cpu_grads = run_on(mx::Device::cpu);
  const auto gpu_grads = run_on(mx::Device::gpu);
  for (std::size_t idx = 0; idx < cpu_grads.size(); ++idx) {
    EXPECT_TRUE(support::is_close(gpu_grads[idx], support::widen_to_double(cpu_grads[idx]), 2e-3, 2e-3))
        << "grad " << idx;
  }

  const mx::array valid = mx::zeros({1, 1, 32, 64}, mx::float32, mx::Device::gpu);
  EXPECT_THROW(mixbench::window_softmax_attention(valid, valid, valid, 0, 0, kScale, 0.0f, false, mx::Device::gpu),
               std::invalid_argument);
  EXPECT_THROW(mixbench::window_softmax_attention(valid, valid, valid, 16, 33, kScale, 0.0f, false, mx::Device::gpu),
               std::invalid_argument);
  const mixbench::RingSinkKvCache empty_cache(4, 2, 1, 1, 4, mx::Device::cpu);
  const mx::array query_row = mx::zeros({1, 1, 1, 4}, mx::float32, mx::Device::cpu);
  EXPECT_THROW(empty_cache.attend_softmax(query_row, 0.5f), std::invalid_argument);
  EXPECT_THROW(empty_cache.attend_shifted_sums(query_row, 0.5f), std::invalid_argument);
}
