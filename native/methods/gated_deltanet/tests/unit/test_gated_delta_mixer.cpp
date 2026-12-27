#include "mixbench/gated_deltanet/gated_delta_mixer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "gated_delta_reference.hpp"
#include "mixbench/gated_deltanet/gated_delta_parameters.hpp"
#include "mixbench/gated_deltanet/head_transitions.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

class GatedDeltaMixerTest : public support::DeviceTest {};

constexpr const char* kNewTensorLeaves[] = {"decay_gate_weight", "decay_gate_bias", "decay_rate_log", "write_gate_weight",
                                            "write_gate_bias", "readout_scale", "output_gate_weight"};

gated_deltanet::GatedDeltaSettings settings_with_chunk(int chunk_size) {
  gated_deltanet::GatedDeltaSettings settings;
  settings.chunk_size = chunk_size;
  return settings;
}

mixbench::ImportedGpt2 transplant_gated_delta(const support::TinyGpt2Shape& shape, int chunk_size, const mx::Device& device) {
  return mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 4, device), shape.head_count,
                                     gated_deltanet::GatedDeltaMixer(settings_with_chunk(chunk_size)), device);
}

mx::array random_hidden(int batch_size, int token_count, int d_model, unsigned seed, const mx::Device& device) {
  return support::to_device_array(support::random_float_values(batch_size * token_count * d_model, seed),
                                  {batch_size, token_count, d_model}, device);
}

std::vector<double> host_tensor(const mixbench::NamedParameters& parameters, const std::string& leaf) {
  return support::widen_to_double(support::to_host_floats(parameters.at("blocks.0.mixer." + leaf)));
}

gated_delta_oracle::MixerWeights oracle_weights(const mixbench::ImportedGpt2& imported) {
  const mixbench::NamedParameters& parameters = imported.parameters;
  return {imported.architecture.d_model,         imported.architecture.head_count,
          host_tensor(parameters, "qkv_weight"),  host_tensor(parameters, "qkv_bias"),
          host_tensor(parameters, "output_weight"), host_tensor(parameters, "output_bias"),
          host_tensor(parameters, "decay_gate_weight"), host_tensor(parameters, "decay_gate_bias"),
          host_tensor(parameters, "decay_rate_log"), host_tensor(parameters, "write_gate_weight"),
          host_tensor(parameters, "write_gate_bias"), host_tensor(parameters, "readout_scale"),
          host_tensor(parameters, "output_gate_weight")};
}

// Every new tensor re-drawn at small random values (the readout scale around 1), so no gate sits at
// an identity where a wiring mistake would be invisible.
void randomize_new_tensors(mixbench::NamedParameters& parameters, const mx::Device& device) {
  unsigned seed = 300;
  for (const char* leaf : kNewTensorLeaves) {
    const std::string name = std::string("blocks.0.mixer.") + leaf;
    const mx::Shape shape = parameters.at(name).shape();
    std::vector<float> values = support::random_float_values(parameters.at(name).size(), seed++);
    for (float& value : values) value = std::string(leaf) == "readout_scale" ? 1.0f + 0.3f * value : 0.5f * value;
    parameters.erase(name);
    parameters.emplace(name, support::to_device_array(values, shape, device));
  }
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaMixerTest);

TEST_P(GatedDeltaMixerTest, should_describe_itself_as_a_causal_mixer_without_attention_weights) {
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(64));
  EXPECT_EQ(mixer.name(), "gated_delta");
  EXPECT_FALSE(mixer.supports_attention_dropout());
  EXPECT_TRUE(mixer.claims_causality());
}

TEST_P(GatedDeltaMixerTest, should_copy_the_pretrained_projections_exactly_and_add_the_gate_tensors) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mixbench::NamedParameters softmax_import = mixbench::transplant_mixers(
      support::make_tiny_hugging_face_weights(shape, 4, GetParam()), shape.head_count,
      mixbench::softmax_attention::SoftmaxAttentionMixer(), GetParam()).parameters;
  for (const char* pretrained_leaf : {"qkv_weight", "qkv_bias", "output_weight", "output_bias"}) {
    const std::string name = std::string("blocks.0.mixer.") + pretrained_leaf;
    EXPECT_EQ(support::to_host_floats(imported.parameters.at(name)), support::to_host_floats(softmax_import.at(name)))
        << pretrained_leaf;
  }
  const mixbench::NamedParameters& parameters = imported.parameters;
  EXPECT_EQ(parameters.at("blocks.0.mixer.decay_gate_weight").shape(), (mx::Shape{8, 2}));
  EXPECT_EQ(parameters.at("blocks.0.mixer.output_gate_weight").shape(), (mx::Shape{8, 8}));
  for (const char* zero_leaf : {"decay_gate_weight", "write_gate_weight", "output_gate_weight", "decay_rate_log", "write_gate_bias"}) {
    for (const double entry : host_tensor(parameters, zero_leaf)) EXPECT_EQ(entry, 0.0) << zero_leaf;
  }
  for (const double scale : host_tensor(parameters, "readout_scale")) EXPECT_EQ(scale, 1.0);
}

TEST_P(GatedDeltaMixerTest, should_start_with_an_output_gate_of_exactly_one_and_match_the_double_oracle) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mx::array hidden = random_hidden(1, 11, shape.d_model, 9, GetParam());
  const mx::array gate_factors = gated_deltanet::output_gate_factors(
      imported.parameters.at("blocks.0.mixer.output_gate_weight"), hidden, GetParam());
  for (const float factor : support::to_host_floats(gate_factors)) EXPECT_EQ(factor, 1.0f);
  const mx::array mixed = gated_deltanet::GatedDeltaMixer(settings_with_chunk(4))
                              .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(mixed),
                                gated_delta_oracle::mixer_output(oracle_weights(imported),
                                                                 support::widen_to_double(support::to_host_floats(hidden)), 11),
                                1e-4, 1e-4));
}

TEST_P(GatedDeltaMixerTest, should_match_the_double_oracle_with_every_new_tensor_randomized) {
  const support::TinyGpt2Shape shape;
  mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  randomize_new_tensors(imported.parameters, GetParam());
  const mx::array hidden = random_hidden(1, 13, shape.d_model, 10, GetParam());
  const mx::array mixed = gated_deltanet::GatedDeltaMixer(settings_with_chunk(4))
                              .mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam());
  EXPECT_TRUE(support::is_close(support::to_host_floats(mixed),
                                gated_delta_oracle::mixer_output(oracle_weights(imported),
                                                                 support::widen_to_double(support::to_host_floats(hidden)), 13),
                                1e-4, 1e-4));
}

TEST_P(GatedDeltaMixerTest, should_apply_residual_dropout_only_when_training) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(4));
  const mx::array hidden = random_hidden(2, 6, shape.d_model, 9, GetParam());
  mixbench::Gpt2ForwardOptions evaluating;
  evaluating.residual_dropout_probability = 0.5f;
  mixbench::Gpt2ForwardOptions training = evaluating;
  training.is_training = true;
  EXPECT_EQ(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, {}, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())));
  EXPECT_NE(support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, evaluating, GetParam())),
            support::to_host_floats(mixer.mix(imported.parameters, 0, imported.architecture, hidden, training, GetParam())));
}

TEST_P(GatedDeltaMixerTest, should_reject_attention_dropout_and_missing_or_misshapen_tensors) {
  const support::TinyGpt2Shape shape;
  const gated_deltanet::GatedDeltaMixer mixer(settings_with_chunk(4));
  const mixbench::ImportedGpt2 imported = transplant_gated_delta(shape, 4, GetParam());
  const mx::array hidden = random_hidden(1, 3, shape.d_model, 1, GetParam());
  mixbench::Gpt2ForwardOptions options;
  options.attention_dropout_probability = 0.1f;
  EXPECT_THROW(mixer.mix(imported.parameters, 0, imported.architecture, hidden, options, GetParam()), std::invalid_argument);
  for (const char* leaf : kNewTensorLeaves) {
    mixbench::NamedParameters broken = imported.parameters;
    broken.erase(std::string("blocks.0.mixer.") + leaf);
    EXPECT_THROW(mixer.mix(broken, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument) << leaf;
  }
  mixbench::NamedParameters misshapen = imported.parameters;
  misshapen.erase("blocks.0.mixer.decay_gate_weight");
  misshapen.emplace("blocks.0.mixer.decay_gate_weight", mx::zeros({8, 3}, mx::float32, GetParam()));
  EXPECT_THROW(mixer.mix(misshapen, 0, imported.architecture, hidden, {}, GetParam()), std::invalid_argument);
  mixbench::NamedParameters without_projections = imported.parameters;
  without_projections.erase("blocks.0.mixer.qkv_weight");
  EXPECT_THROW(mixer.transplant_block(without_projections, 0, imported.architecture, GetParam()), std::invalid_argument);
}

TEST(GatedDeltaMixerFactory, should_build_from_an_empty_section_and_reject_a_missing_or_invalid_one) {
  const auto mixer = mixbench::make_token_mixer("gated_delta", {{"gated_delta", "{}"}});
  EXPECT_EQ(mixer->name(), "gated_delta");
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {}), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {{"gated_delta", "chunk_size: 0\n"}}), std::invalid_argument);
  EXPECT_THROW(gated_deltanet::GatedDeltaMixer(settings_with_chunk(-1)), std::invalid_argument);
  EXPECT_THROW(mixbench::make_token_mixer("gated_delta", {{"gated_delta", "sink_tokens: 4\n"}}), std::invalid_argument);
  EXPECT_THROW(
      mixbench::make_token_mixer("gated_delta", {{"gated_delta", "window_size: 4\nwindow_gate_initial_value: 1.0\n"}}),
      std::invalid_argument);
  const auto hybrid = mixbench::make_token_mixer(
      "gated_delta",
      {{"gated_delta",
        "chunk_size: 4\nwindow_size: 4\nsink_tokens: 2\nwindow_gate_initial_value: 0.8\nkey_reused_gate_init: true\n"}});
  EXPECT_EQ(hybrid->name(), "gated_delta");
}

TEST_P(GatedDeltaMixerTest, should_match_softmax_inside_window_and_match_incremental_decode_and_causality) {
  const support::TinyGpt2Shape shape;
  const mx::Device device = GetParam();
  gated_deltanet::GatedDeltaSettings settings;
  settings.chunk_size = 4;
  settings.window_size = 4;
  settings.sink_tokens = 2;
  settings.window_gate_initial_value = 0.7;
  settings.key_reused_gate_init = true;

  const gated_deltanet::GatedDeltaMixer hybrid_mixer(settings);
  const mixbench::softmax_attention::SoftmaxAttentionMixer softmax_mixer;
  const mixbench::NamedParameters hf_weights = support::make_tiny_hugging_face_weights(shape, 19, device);
  mixbench::ImportedGpt2 hybrid = mixbench::transplant_mixers(hf_weights, shape.head_count, hybrid_mixer, device);
  const mixbench::ImportedGpt2 softmax =
      mixbench::transplant_mixers(hf_weights, shape.head_count, softmax_mixer, device);

  // LIGER key-reused decay gate must be non-zero, finite, and scaled to 0.1 / sqrt(d_model).
  const std::vector<double> decay_w = host_tensor(hybrid.parameters, "decay_gate_weight");
  double sum_sq = 0.0;
  for (double v : decay_w) {
    ASSERT_TRUE(std::isfinite(v));
    sum_sq += v * v;
  }
  const double expected_rms = 0.1 / std::sqrt(static_cast<double>(shape.d_model));
  EXPECT_NEAR(std::sqrt(sum_sq / static_cast<double>(decay_w.size())), expected_rms, 1e-4);

  // Positions 0 .. window_size + sink_tokens - 1 (0..5) must match exact softmax attention bit-closely.
  const int token_count = 15;
  const mx::array hidden = random_hidden(1, token_count, shape.d_model, 41, device);
  const mx::array hybrid_out = hybrid_mixer.mix(hybrid.parameters, 0, hybrid.architecture, hidden, {}, device);
  const mx::array softmax_out = softmax_mixer.mix(softmax.parameters, 0, softmax.architecture, hidden, {}, device);
  const std::vector<float> hybrid_host = support::to_host_floats(hybrid_out);
  const std::vector<float> softmax_host = support::to_host_floats(softmax_out);
  const std::size_t exact_prefix = static_cast<std::size_t>((settings.window_size + settings.sink_tokens) * shape.d_model);
  EXPECT_TRUE(support::is_close(std::vector<float>(hybrid_host.begin(), hybrid_host.begin() + exact_prefix),
                                support::widen_to_double(std::vector<float>(softmax_host.begin(),
                                                                            softmax_host.begin() + exact_prefix)),
                                1e-4, 1e-4));

  // Incremental decode must match full-sequence mix across window & sink boundaries.
  std::unique_ptr<mixbench::MixerDecodeState> decode =
      hybrid_mixer.create_decode_state(hybrid.parameters, 0, hybrid.architecture, 1, device);
  ASSERT_NE(decode, nullptr);
  std::vector<mx::array> decoded_rows;
  for (int t = 0; t < token_count; ++t) {
    const mx::array token = mx::squeeze(mx::slice(hidden, {0, t, 0}, {1, t + 1, shape.d_model}, device), 1, device);
    mx::array step_out = decode->step(token);
    std::vector<mx::array> to_eval = decode->state_tensors();
    to_eval.push_back(step_out);
    mx::eval(to_eval);
    decoded_rows.push_back(mx::expand_dims(step_out, 1, device));
  }
  const mx::array decoded_seq = mx::concatenate(decoded_rows, 1, device);
  EXPECT_TRUE(support::is_close(support::to_host_floats(decoded_seq), support::widen_to_double(hybrid_host), 1e-4, 1e-4));

  // Causality check: perturbing the last token must not change positions 0..token_count-2.
  std::vector<float> perturbed_host = support::to_host_floats(hidden);
  for (int c = 0; c < shape.d_model; ++c) {
    perturbed_host[static_cast<std::size_t>((token_count - 1) * shape.d_model + c)] += 3.0f;
  }
  const mx::array perturbed_hidden = support::to_device_array(perturbed_host, {1, token_count, shape.d_model}, device);
  const std::vector<float> perturbed_out =
      support::to_host_floats(hybrid_mixer.mix(hybrid.parameters, 0, hybrid.architecture, perturbed_hidden, {}, device));
  const std::size_t past_entries = static_cast<std::size_t>((token_count - 1) * shape.d_model);
  EXPECT_TRUE(support::is_close(std::vector<float>(perturbed_out.begin(), perturbed_out.begin() + past_entries),
                                support::widen_to_double(std::vector<float>(hybrid_host.begin(),
                                                                            hybrid_host.begin() + past_entries)),
                                1e-5, 1e-5));

  // Gradient check on window_gate_logit: non-zero when N > w + s, zero when N <= w + s.
  const mx::array gate_param = hybrid.parameters.at("blocks.0.mixer.window_gate_logit");
  auto gate_loss = [&](const mx::array& test_hidden) {
    auto fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
      mixbench::NamedParameters params = hybrid.parameters;
      params.insert_or_assign("blocks.0.mixer.window_gate_logit", args[0]);
      const mx::array out = hybrid_mixer.mix(params, 0, hybrid.architecture, test_hidden, {}, device);
      return {mx::sum(mx::square(out, device), device)};
    };
    auto [out, grads] = mx::value_and_grad(fn, std::vector<int>{0})({gate_param});
    mx::eval(out);
    mx::eval(grads);
    return support::to_host_floats(grads[0]);
  };
  const std::vector<float> long_grad = gate_loss(hidden);
  double long_grad_abs = 0.0;
  for (float g : long_grad) {
    ASSERT_TRUE(std::isfinite(g));
    long_grad_abs += std::abs(g);
  }
  EXPECT_GT(long_grad_abs, 1e-4);

  const mx::array short_hidden = random_hidden(1, settings.window_size + settings.sink_tokens, shape.d_model, 42, device);
  for (float g : gate_loss(short_hidden)) {
    EXPECT_EQ(g, 0.0f);
  }
}
