// Gradient correctness gate for the Gated DeltaNet mixer: central finite differences against autodiff
// for every tensor of the layer (GPT-2's QKV and output projections, W_a, dt_bias, A_log, W_b, b_beta,
// the readout scale, the output gate) and for its input, on a tiny layer whose sequence spans three
// chunks and a ragged tail, so the recursive block inverse, the carried state and the padding all
// carry gradient. The backward is MLX autodiff through all of it, so it is proven here, not trusted.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"
#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/matmul_precision.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

constexpr int kDModel = 8;
constexpr int kHeadCount = 2;
constexpr int kChunk = 4;
constexpr int kTokens = 11;  // chunks of 4, 4 and a padded 3
constexpr float kStep = 1e-3f;
constexpr int kSamplesPerTensor = 20;
// Same pass rule as the SPECTRE gate (docs/deviations.md, T1.7): near-zero gradients are judged
// against the tensor's own RMS because float32 loss noise dominates a per-entry relative error there.
constexpr double kRelativeTolerance = 1e-2;

class GatedDeltaGradients : public support::DeviceTest {};

mixbench::Gpt2Architecture tiny_architecture() { return {0, 64, kDModel, 1, kHeadCount, 4 * kDModel}; }

gated_deltanet::GatedDeltaSettings chunked_settings() {
  gated_deltanet::GatedDeltaSettings settings;
  settings.chunk_size = kChunk;
  return settings;
}

struct TensorSet {
  std::vector<std::string> names;  // mixer parameters in sorted-name order, then "input"
  std::vector<std::vector<float>> host_values;
  std::vector<mx::Shape> shapes;
  std::vector<float> cotangent_values;
};

// The scale each tensor is drawn at. Every gate is randomized: a zero W_g or W_a would leave the
// output gate or the data-dependent decay on a path whose bug no difference could see.
float draw_scale(const std::string& name) {
  if (name.find("readout_scale") != std::string::npos) return 0.3f;
  if (name.find("decay_rate_log") != std::string::npos || name.find("_gate_bias") != std::string::npos) return 0.5f;
  return 0.4f;
}

TensorSet make_tensors(const mx::Device& device) {
  mixbench::NamedParameters parameters;
  const std::string prefix = "blocks.0.mixer.";
  parameters.emplace(prefix + "qkv_weight", mx::zeros({kDModel, 3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "qkv_bias", mx::zeros({3 * kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_weight", mx::zeros({kDModel, kDModel}, mx::float32, device));
  parameters.emplace(prefix + "output_bias", mx::zeros({kDModel}, mx::float32, device));
  gated_deltanet::GatedDeltaMixer(chunked_settings()).transplant_block(parameters, 0, tiny_architecture(), device);
  TensorSet probe_tensors;
  unsigned seed = 400;
  for (const auto& [name, tensor] : parameters) {
    std::vector<float> random_entries = support::random_float_values(tensor.size(), seed++);
    const bool is_readout_scale = name.find("readout_scale") != std::string::npos;
    for (float& entry : random_entries) entry = (is_readout_scale ? 1.0f : 0.0f) + draw_scale(name) * entry;
    probe_tensors.names.push_back(name);
    probe_tensors.host_values.push_back(std::move(random_entries));
    probe_tensors.shapes.push_back(tensor.shape());
  }
  probe_tensors.names.push_back("input");
  probe_tensors.host_values.push_back(support::random_float_values(kTokens * kDModel, 7));
  probe_tensors.shapes.push_back({1, kTokens, kDModel});
  probe_tensors.cotangent_values = support::random_float_values(kTokens * kDModel, 8);
  return probe_tensors;
}

std::vector<mx::array> to_device(const TensorSet& probe_tensors, const mx::Device& device) {
  std::vector<mx::array> arrays;
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    arrays.push_back(support::to_device_array(probe_tensors.host_values[tensor_index], probe_tensors.shapes[tensor_index],
                                              device));
  }
  return arrays;
}

// sum(mixer(input) * cotangent) as a function of every tensor. A functor rather than a lambda so one
// definition serves both value_and_grad and each finite-difference probe.
struct MixerLoss {
  const TensorSet& probe_tensors;
  mx::array cotangent;
  const mx::Device& device;

  std::vector<mx::array> operator()(const std::vector<mx::array>& arguments) const {
    mixbench::NamedParameters named_parameters;
    for (std::size_t tensor_index = 0; tensor_index + 1 < probe_tensors.names.size(); ++tensor_index) {
      named_parameters.emplace(probe_tensors.names[tensor_index], arguments[tensor_index]);
    }
    const mx::array mixed = gated_deltanet::GatedDeltaMixer(chunked_settings())
                                .mix(named_parameters, 0, tiny_architecture(), arguments.back(), {}, device);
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

MixerLoss make_mixer_loss(const TensorSet& probe_tensors, const mx::Device& device) {
  return MixerLoss{probe_tensors, support::to_device_array(probe_tensors.cotangent_values, {1, kTokens, kDModel}, device),
                   device};
}

std::vector<mx::array> gradients_of(const TensorSet& probe_tensors, const mx::Device& device) {
  std::vector<int> argument_numbers(probe_tensors.names.size());
  std::iota(argument_numbers.begin(), argument_numbers.end(), 0);
  return mx::value_and_grad(make_mixer_loss(probe_tensors, device), argument_numbers)(to_device(probe_tensors, device))
      .second;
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

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaGradients);

TEST_P(GatedDeltaGradients, should_match_finite_differences_for_every_tensor_and_the_input) {
  const TensorSet probe_tensors = make_tensors(GetParam());
  ASSERT_EQ(probe_tensors.names.size(), 12U);  // four GPT-2 projections, seven new tensors, the input
  const MixerLoss loss = make_mixer_loss(probe_tensors, GetParam());
  const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    expect_tensor_matches_finite_differences(probe_tensors, loss, tensor_index,
                                             support::to_host_floats(gradients[tensor_index]));
  }
}

TEST_P(GatedDeltaGradients, should_have_a_non_trivial_gradient_for_every_tensor) {
  // Guards against a vacuous gate: a tensor whose gradient is identically zero cannot be checked by differences.
  const TensorSet probe_tensors = make_tensors(GetParam());
  const std::vector<mx::array> gradients = gradients_of(probe_tensors, GetParam());
  for (std::size_t tensor_index = 0; tensor_index < probe_tensors.names.size(); ++tensor_index) {
    float largest = 0.0f;
    for (const float entry : support::to_host_floats(gradients[tensor_index])) largest = std::max(largest, std::abs(entry));
    EXPECT_GT(largest, 1e-6f) << probe_tensors.names[tensor_index] << " has an identically zero gradient";
  }
}

TEST(GatedDeltaGradientsSimd, should_match_cpu_autodiff_on_gpu_at_gpt2_head_width_64) {
  if (!mx::metal::is_available()) {
    GTEST_SKIP() << "no Metal GPU available";
  }
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  constexpr int kBatch = 1;
  constexpr int kHeads = 2;
  constexpr int kChunks = 5;
  constexpr int kChunkRows = 16;
  constexpr int kHeadWidth = 64;
  const std::vector<float> q_host = support::random_float_values(kBatch * kHeads * kChunks * kChunkRows * kHeadWidth, 501);
  std::vector<float> t_host = support::random_float_values(kBatch * kHeads * kChunks * kHeadWidth * kHeadWidth, 502);
  for (float& entry : t_host) entry *= 0.05f;  // keep spectral radius well-behaved across 5 chunks
  const std::vector<float> w_host = support::random_float_values(kBatch * kHeads * kChunks * kHeadWidth * kHeadWidth, 503);
  const std::vector<float> cot_out_host =
      support::random_float_values(kBatch * kHeads * kChunks * kChunkRows * kHeadWidth, 504);
  const std::vector<float> cot_final_host = support::random_float_values(kBatch * kHeads * kHeadWidth * kHeadWidth, 505);

  const gated_deltanet::SingleStateCarrier carrier;
  auto run_on = [&](const mx::Device& device) {
    const mx::array queries = support::to_device_array(q_host, {kBatch, kHeads, kChunks, kChunkRows, kHeadWidth}, device);
    const mx::array transitions =
        support::to_device_array(t_host, {kBatch, kHeads, kChunks, kHeadWidth, kHeadWidth}, device);
    const mx::array writes = support::to_device_array(w_host, {kBatch, kHeads, kChunks, kHeadWidth, kHeadWidth}, device);
    const mx::array cot_out =
        support::to_device_array(cot_out_host, {kBatch, kHeads, kChunks, kChunkRows, kHeadWidth}, device);
    const mx::array cot_final = support::to_device_array(cot_final_host, {kBatch, kHeads, kHeadWidth, kHeadWidth}, device);
    auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
      const gated_deltanet::CarriedReadout readout = carrier.carry({args[0], args[1], args[2]}, device);
      return {mx::add(mx::sum(mx::multiply(readout.inter_chunk_outputs, cot_out, device), false, device),
                      mx::sum(mx::multiply(readout.final_state, cot_final, device), false, device), device)};
    };
    const auto [values, grads] = mx::value_and_grad(loss_fn, {0, 1, 2})({queries, transitions, writes});
    return std::pair<float, std::vector<std::vector<float>>>{
        support::to_host_floats(values[0])[0],
        {support::to_host_floats(grads[0]), support::to_host_floats(grads[1]), support::to_host_floats(grads[2])}};
  };

  const auto [cpu_loss, cpu_grads] = run_on(mx::Device::cpu);
  const auto [gpu_loss, gpu_grads] = run_on(mx::Device::gpu);
  EXPECT_NEAR(gpu_loss, cpu_loss, 1e-3 * std::max(1.0f, std::abs(cpu_loss)));
  for (std::size_t index = 0; index < cpu_grads.size(); ++index) {
    EXPECT_TRUE(support::is_close(gpu_grads[index], support::widen_to_double(cpu_grads[index]), 1e-3, 1e-3))
        << "gradient index " << index;
  }

  // Also cover partial-active SIMD groups (d_k=32), single-chunk scan (n=1), and empty-chunk rejection.
  const mx::array q_single = mx::ones({1, 1, 1, 8, 32}, mx::float32, mx::Device::gpu);
  const mx::array t_single = mx::zeros({1, 1, 1, 32, 32}, mx::float32, mx::Device::gpu);
  const mx::array w_single = mx::ones({1, 1, 1, 32, 32}, mx::float32, mx::Device::gpu);
  const gated_deltanet::CarriedReadout single_gpu = carrier.carry({q_single, t_single, w_single}, mx::Device::gpu);
  const gated_deltanet::CarriedReadout single_cpu = carrier.carry(
      {mx::ones({1, 1, 1, 8, 32}, mx::float32, mx::Device::cpu),
       mx::zeros({1, 1, 1, 32, 32}, mx::float32, mx::Device::cpu),
       mx::ones({1, 1, 1, 32, 32}, mx::float32, mx::Device::cpu)},
      mx::Device::cpu);
  EXPECT_TRUE(support::is_close(support::to_host_floats(single_gpu.final_state),
                                support::widen_to_double(support::to_host_floats(single_cpu.final_state)), 1e-5, 1e-5));

  const mx::array q_empty = mx::zeros({1, 1, 0, 8, 16}, mx::float32, mx::Device::cpu);
  const mx::array t_empty = mx::zeros({1, 1, 0, 16, 16}, mx::float32, mx::Device::cpu);
  const mx::array w_empty = mx::zeros({1, 1, 0, 16, 16}, mx::float32, mx::Device::cpu);
  EXPECT_THROW(carrier.carry({q_empty, t_empty, w_empty}, mx::Device::cpu), std::invalid_argument);
}
