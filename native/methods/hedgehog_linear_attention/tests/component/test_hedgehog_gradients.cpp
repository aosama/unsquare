// Gradient correctness gate for the Hedgehog mixer: central finite differences against autodiff
// for the query feature map, the key feature map, the window-gate logit, the fused QKV projection,
// the output projection, and the input, on a tiny layer whose sequence is longer than two windows
// (so the window band, the chunk-pair linear part and the prefix state all carry gradient).
// The window maximum c_n is part of the model, so autodiff through the max is proven here, not trusted.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/hedgehog_linear_attention/hedgehog_mixer.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/matmul_precision.hpp"
#include "mixbench/sliding_window_sinks.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace hedgehog = mixbench::hedgehog_linear_attention;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kWindow = 3;
constexpr int kSinkTokenCount = 2;
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// Same pass rule as the SPECTRE gate (docs/deviations.md, T1.7): near-zero gradients are judged
// against the tensor's own RMS because float32 loss noise dominates a per-entry relative error there.
constexpr double kRelativeTolerance = 1e-2;

class HedgehogGradients : public support::DeviceTest {};

mixbench::Gpt2Architecture tiny_architecture() { return {0, 64, kDModel, 1, kHeadCount, 4 * kDModel}; }

struct TensorSet {
  std::vector<std::string> names;  // mixer parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
  int token_count = 0;
};

// Randomized everything, the gate logits included: a constant gamma would hide a gate-path bug.
TensorSet make_tensors(int token_count, const mx::Device& device) {
  mixbench::NamedParameters parameters;
  const std::string prefix = "blocks.0.mixer.";
  parameters.emplace(prefix + "qkv_weight", mx::zeros({kDModel, 3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "qkv_bias", mx::zeros({3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_weight", mx::zeros({kDModel, kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_bias", mx::zeros({kDModel}, mx::float32, device));
  hedgehog::HedgehogSettings settings;
  settings.window_size = kWindow;
  hedgehog::HedgehogMixer(settings).transplant_block(parameters, 0, tiny_architecture(), device);
  TensorSet probe_tensors;
  probe_tensors.token_count = token_count;
  unsigned seed = 200;
  for (const auto& [name, tensor] : parameters) {
    std::vector<float> random_entries = support::random_float_values(tensor.size(), seed++);
    const bool is_gate_logit = name.find("window_gate_logit") != std::string::npos;
    for (float& entry : random_entries) entry *= is_gate_logit ? 0.5f : 0.4f;
    probe_tensors.names.push_back(name);
    probe_tensors.host_values.push_back(std::move(random_entries));
    probe_tensors.shapes.push_back(tensor.shape());
  }
  probe_tensors.names.push_back("input");
  probe_tensors.host_values.push_back(support::random_float_values(token_count * kDModel, 7));
  probe_tensors.shapes.push_back({1, token_count, kDModel});
  probe_tensors.cotangent_values = support::random_float_values(token_count * kDModel, 8);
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
  const mx::Device& device;
  hedgehog::HedgehogSettings settings;

  std::vector<mx::array> operator()(const std::vector<mx::array>& arguments) const {
    mixbench::NamedParameters named_parameters;
    for (std::size_t tensor_index = 0; tensor_index + 1 < probe_tensors.names.size(); ++tensor_index) {
      named_parameters.emplace(probe_tensors.names[tensor_index], arguments[tensor_index]);
    }
    const mx::array mixed = hedgehog::HedgehogMixer(settings).mix(named_parameters, 0, tiny_architecture(),
                                                                  arguments.back(), {}, device);
    return {mx::sum(mx::multiply(mixed, cotangent, device), false, device)};
  }

  float value_at(const std::vector<std::vector<float>>& entries_by_tensor) const {
    TensorSet shifted = probe_tensors;
    shifted.host_values = entries_by_tensor;
    mx::array loss = (*this)(to_device(shifted, device))[0];
    mx::eval(loss);
    return loss.item<float>();
  }
};

MixerLoss make_mixer_loss(const TensorSet& probe_tensors, const mx::Device& device, int sink_token_count) {
  hedgehog::HedgehogSettings settings;
  settings.window_size = kWindow;
  settings.sink_token_count = sink_token_count;
  return MixerLoss{probe_tensors,
                   support::to_device_array(probe_tensors.cotangent_values, {1, probe_tensors.token_count, kDModel}, device),
                   device, settings};
}

std::vector<mx::array> gradients_of(const TensorSet& probe_tensors, const mx::Device& device, int sink_token_count = 0) {
  std::vector<int> argument_numbers(probe_tensors.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(make_mixer_loss(probe_tensors, device, sink_token_count), argument_numbers)(
             to_device(probe_tensors, device))
      .second;
}

float largest_magnitude(const std::vector<float>& tensor_entries) {
  float largest = 0.0f;
  for (const float entry : tensor_entries) largest = std::max(largest, std::abs(entry));
  return largest;
}

void expect_tensor_matches_finite_differences(const TensorSet& probe_tensors, const MixerLoss& loss,
                                              std::size_t tensor_index, const std::vector<float>& autodiff) {
  double sum_of_squares = 0.0;
  for (const float entry : autodiff) sum_of_squares += static_cast<double>(entry) * entry;
  const double tensor_rms = std::sqrt(sum_of_squares / autodiff.size());
  const std::size_t element_count = probe_tensors.host_values[tensor_index].size();
  const int sample_count = static_cast<int>(std::min<std::size_t>(kSamplesPerTensor, element_count));
  for (int sample = 0; sample < sample_count; ++sample) {
    const std::size_t entry = (element_count * sample) / sample_count;
    std::vector<std::vector<float>> shifted = probe_tensors.host_values;
    shifted[tensor_index][entry] += kStep;
    const float loss_up = loss.value_at(shifted);
    shifted[tensor_index][entry] -= 2 * kStep;
    const float loss_down = loss.value_at(shifted);
    const double finite_difference = (static_cast<double>(loss_up) - loss_down) / (2.0 * kStep);
    EXPECT_NEAR(autodiff[entry], finite_difference, kRelativeTolerance * std::max(std::abs(finite_difference), tensor_rms))
        << probe_tensors.names[tensor_index] << " entry " << entry << " (tensor rms " << tensor_rms << ")";
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(HedgehogGradients);

TEST_P(HedgehogGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet probe_tensors = make_tensors(/*token_count=*/11, GetParam());  // 4 chunks of 3 tokens: prefix state is active
  // 0 sinks, then 2 (#30): the sink columns, the zeroed sink features and the later start of the
  // linear set (n >= w + s) all carry gradient at N = 11.
  for (const int sink_token_count : {0, kSinkTokenCount}) {
    SCOPED_TRACE("sink tokens " + std::to_string(sink_token_count));
    const MixerLoss loss = make_mixer_loss(probe_tensors, GetParam(), sink_token_count);
    const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam(), sink_token_count);
    for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
      expect_tensor_matches_finite_differences(probe_tensors, loss, tensor_index,
                                               support::to_host_floats(gradients[tensor_index]));
    }
  }
}

TEST_P(HedgehogGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  const TensorSet probe_tensors = make_tensors(11, GetParam());
  for (const int sink_token_count : {0, kSinkTokenCount}) {
    const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam(), sink_token_count);
    for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
      const float largest = largest_magnitude(support::to_host_floats(gradients[tensor_index]));
      EXPECT_GT(largest, 1e-6f) << probe_tensors.names[tensor_index] << " has an identically zero gradient (sinks "
                                << sink_token_count << ")";
    }
  }
}

TEST_P(HedgehogGradients, should_give_the_window_gate_a_gradient_of_exactly_zero_while_the_sinks_keep_the_linear_set_empty) {
  // With s sinks the linear set {s..n-w} is empty up to N = w + s, so gamma is still a constant 1 there.
  const TensorSet short_set = make_tensors(kWindow + kSinkTokenCount, GetParam());
  const std::size_t gate_index = std::find(short_set.names.begin(), short_set.names.end(), "blocks.0.mixer.window_gate_logit") -
                                 short_set.names.begin();
  const std::vector<float> short_gradient =
      support::to_host_floats(gradients_of(short_set, GetParam(), kSinkTokenCount)[gate_index]);
  for (const float entry : short_gradient) EXPECT_EQ(entry, 0.0f);
  const TensorSet long_set = make_tensors(kWindow + kSinkTokenCount + 1, GetParam());
  const std::vector<float> long_gradient =
      support::to_host_floats(gradients_of(long_set, GetParam(), kSinkTokenCount)[gate_index]);
  EXPECT_GT(largest_magnitude(long_gradient), 1e-6f);
}

TEST(HedgehogFlashMetalParity, should_match_cpu_forward_and_backward_at_gpt2_head_width_64) {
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
  const std::vector<float> q_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 701);
  const std::vector<float> k_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 702);
  const std::vector<float> v_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 703);
  const std::vector<float> cot_num_host = support::random_float_values(kBatch * kHeads * kTokens * kWidth, 704);
  const std::vector<float> cot_den_host = support::random_float_values(kBatch * kHeads * kTokens, 705);

  for (const int sink_count : {0, 4}) {
    SCOPED_TRACE("sink_count=" + std::to_string(sink_count));
    auto run_on = [&](const mx::Device& device) {
      const mx::array q = support::to_device_array(q_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array k = support::to_device_array(k_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array v = support::to_device_array(v_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array cot_num = support::to_device_array(cot_num_host, {kBatch, kHeads, kTokens, kWidth}, device);
      const mx::array cot_den = support::to_device_array(cot_den_host, {kBatch, kHeads, kTokens, 1}, device);
      auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
        const mixbench::WindowedAttentionSums sums =
            mixbench::window_shifted_sums(args[0], args[1], args[2], kWin, sink_count, kScale, device);
        return {mx::add(mx::sum(mx::multiply(sums.numerator, cot_num, device), false, device),
                        mx::sum(mx::multiply(sums.denominator, cot_den, device), false, device), device)};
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

TEST_P(HedgehogGradients, should_give_the_window_gate_a_gradient_of_exactly_zero_when_the_sequence_fits_the_window) {
  // gamma cancels when the linear set is empty, and the model uses a constant 1 there, so the
  // gradient is exactly 0 and not rounding noise.
  const TensorSet short_set = make_tensors(kWindow, GetParam());
  const std::size_t gate_index = std::find(short_set.names.begin(), short_set.names.end(), "blocks.0.mixer.window_gate_logit") -
                                 short_set.names.begin();
  const std::vector<float> short_gradient = support::to_host_floats(gradients_of(short_set, GetParam())[gate_index]);
  for (const float entry : short_gradient) EXPECT_EQ(entry, 0.0f);
  const TensorSet long_set = make_tensors(kWindow + 1, GetParam());
  const std::vector<float> long_gradient = support::to_host_floats(gradients_of(long_set, GetParam())[gate_index]);
  float largest = 0.0f;
  for (const float entry : long_gradient) largest = std::max(largest, std::abs(entry));
  EXPECT_GT(largest, 1e-6f);
}
