#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx_test_support.hpp"
#include "mixbench/gpt2_model.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/parameter_roles.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class Gpt2ModelTest : public support::DeviceTest {};

mixbench::Gpt2ModelSpec softmax_spec(const mixbench::ImportedGpt2& imported) {
  return mixbench::Gpt2ModelSpec{imported.architecture,
                                 std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>()};
}

}  // namespace

TEST_P(Gpt2ModelTest, should_ignore_the_attention_mask_buffer_when_importing) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 3, GetParam()), shape.head_count,
                                        GetParam());
  EXPECT_EQ(imported.architecture.vocabulary_size, shape.vocabulary_size);
  EXPECT_EQ(imported.architecture.mlp_width, shape.mlp_width);
  EXPECT_NE(imported.parameters.find("blocks.0.mixer.qkv_weight"), imported.parameters.end());
  EXPECT_EQ(imported.parameters.find("h.0.attn.bias"), imported.parameters.end());
}

TEST_P(Gpt2ModelTest, should_keep_earlier_logits_fixed_when_a_later_token_changes) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 5, GetParam()), shape.head_count,
                                        GetParam());
  const mx::array first_tokens = support::tiny_token_batch(1, 4, shape.vocabulary_size, 9, GetParam());
  // The sequences share positions 0, 1 and 2. Only the last token differs, so a causal
  // mixer must keep the logits at those three positions identical.
  std::vector<float> first_ids = support::to_host_floats(mx::astype(first_tokens, mx::float32));
  std::vector<int32_t> alternate(4);
  for (int token_index = 0; token_index < 3; ++token_index) {
    alternate[static_cast<std::size_t>(token_index)] = static_cast<int32_t>(first_ids[static_cast<std::size_t>(token_index)]);
  }
  const int32_t original_last = static_cast<int32_t>(first_ids[3]);
  alternate[3] = original_last == 0 ? 1 : 0;
  const mx::array second_tokens = mx::copy(mx::array(alternate.begin(), {1, 4}, mx::int32), GetParam());

  const mixbench::Gpt2ForwardOptions options;
  const std::vector<float> first_logits =
      support::to_host_floats(mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, first_tokens, options, GetParam()));
  const std::vector<float> second_logits =
      support::to_host_floats(mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, second_tokens, options, GetParam()));
  const int vocabulary = shape.vocabulary_size;
  const std::vector<float> first_prefix(first_logits.begin(), first_logits.begin() + 3 * vocabulary);
  const std::vector<float> second_prefix(second_logits.begin(), second_logits.begin() + 3 * vocabulary);
  EXPECT_TRUE(support::is_close(first_prefix, support::widen_to_double(second_prefix), 1e-5, 1e-5));
}

TEST_P(Gpt2ModelTest, should_reject_a_sequence_longer_than_the_position_table_and_a_one_token_loss) {
  const support::TinyGpt2Shape shape;
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 7, GetParam()), shape.head_count,
                                        GetParam());
  const mx::array too_long = support::tiny_token_batch(1, shape.context_length + 1, shape.vocabulary_size, 1, GetParam());
  try {
    mixbench::gpt2_logits(softmax_spec(imported), imported.parameters, too_long, {}, GetParam());
    FAIL() << "the position table cannot embed this sequence";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("position"), std::string::npos);
  }
  const mx::array one_token = support::tiny_token_batch(1, 1, shape.vocabulary_size, 2, GetParam());
  EXPECT_THROW(mixbench::language_model_mean_nll(softmax_spec(imported), imported.parameters, one_token, {}, GetParam()),
               std::invalid_argument);
}

TEST(ParameterRoles, should_decay_matrices_that_are_not_biases_or_layer_norms) {
  const mx::array matrix = mx::zeros({2, 2}, mx::float32);
  const mx::array vector = mx::zeros({2}, mx::float32);
  const mx::array stacked_bias = mx::zeros({2, 3}, mx::float32);
  EXPECT_TRUE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.query_weight", matrix));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.query_bias", vector));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.gate.modrelu_bias", stacked_bias));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.mixer.gate.layer_norm_weight", matrix));
  EXPECT_FALSE(mixbench::parameter_uses_weight_decay("blocks.0.ln_1.weight", vector));
  EXPECT_TRUE(mixbench::is_mixer_parameter("blocks.0.mixer.query_weight"));
  EXPECT_FALSE(mixbench::is_mixer_parameter("token_embedding.weight"));
}

TEST_P(Gpt2ModelTest, should_reject_an_unknown_hugging_face_tensor) {
  support::TinyGpt2Shape shape;
  mixbench::NamedParameters weights = support::make_tiny_hugging_face_weights(shape, 4, GetParam());
  weights.emplace("lm_head.weight", mx::zeros({shape.vocabulary_size, shape.d_model}, mx::float32));
  EXPECT_THROW(mixbench::import_hugging_face_gpt2(weights, shape.head_count, GetParam()), std::invalid_argument);
}

TEST_P(Gpt2ModelTest, should_match_gradients_with_gradient_checkpointing) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  const mx::Device device = GetParam();
  const mixbench::ImportedGpt2 imported =
      mixbench::import_hugging_face_gpt2(support::make_tiny_hugging_face_weights(shape, 17, device), shape.head_count,
                                         device);
  const mixbench::Gpt2ModelSpec spec = softmax_spec(imported);
  const mx::array tokens = support::tiny_token_batch(2, 6, shape.vocabulary_size, 19, device);

  std::vector<std::string> names;
  std::vector<mx::array> values;
  for (const auto& [name, value] : imported.parameters) {
    names.push_back(name);
    values.push_back(value);
  }
  std::vector<int> argnums(names.size());
  std::iota(argnums.begin(), argnums.end(), 0);

  auto eval_loss_and_grads = [&](bool checkpointing) {
    mixbench::Gpt2ForwardOptions options;
    options.is_training = true;
    options.gradient_checkpointing = checkpointing;
    auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
      mixbench::NamedParameters params;
      for (std::size_t i = 0; i < names.size(); ++i) {
        params.insert_or_assign(names[i], args[i]);
      }
      return {mixbench::language_model_mean_nll(spec, params, tokens, options, device)};
    };
    auto [outputs, grads] = mx::value_and_grad(loss_fn, argnums)(values);
    mx::eval(outputs);
    mx::eval(grads);
    return std::make_pair(outputs.at(0), grads);
  };

  const auto [plain_loss, plain_grads] = eval_loss_and_grads(false);
  const auto [ckpt_loss, ckpt_grads] = eval_loss_and_grads(true);
  EXPECT_NEAR(plain_loss.item<float>(), ckpt_loss.item<float>(), 1e-5f);
  ASSERT_EQ(plain_grads.size(), ckpt_grads.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    EXPECT_TRUE(support::is_close(support::to_host_floats(ckpt_grads[i]),
                                  support::widen_to_double(support::to_host_floats(plain_grads[i])), 1e-4, 1e-4))
        << names[i];
  }

  // With non-zero dropout, ScopedDropoutKey must draw identical keep masks on
  // forward and checkpoint recomputation so gradients match finite differences.
  mixbench::Gpt2ForwardOptions dropout_options;
  dropout_options.is_training = true;
  dropout_options.residual_dropout_probability = 0.25f;
  dropout_options.attention_dropout_probability = 0.25f;
  dropout_options.gradient_checkpointing = true;
  const std::string probe_name = "blocks.0.mlp.down_bias";
  const auto probe_it = std::find(names.begin(), names.end(), probe_name);
  ASSERT_NE(probe_it, names.end());
  const int probe_index = static_cast<int>(probe_it - names.begin());
  auto dropout_loss = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
    mixbench::NamedParameters params;
    for (std::size_t i = 0; i < names.size(); ++i) {
      params.insert_or_assign(names[i], args[i]);
    }
    return {mixbench::language_model_mean_nll(spec, params, tokens, dropout_options, device)};
  };
  mx::random::seed(1234);
  auto [dropout_out, dropout_grads] = mx::value_and_grad(dropout_loss, std::vector<int>{probe_index})(values);
  mx::eval(dropout_out);
  mx::eval(dropout_grads);
  const std::vector<float> analytic = support::to_host_floats(dropout_grads.at(0));
  const float eps = 1e-3f;
  std::vector<float> base = support::to_host_floats(values[static_cast<std::size_t>(probe_index)]);
  for (std::size_t coord = 0; coord < base.size(); ++coord) {
    auto eval_perturbed = [&](float delta) {
      std::vector<float> shifted = base;
      shifted[coord] += delta;
      std::vector<mx::array> args = values;
      args[static_cast<std::size_t>(probe_index)] =
          support::to_device_array(shifted, values[static_cast<std::size_t>(probe_index)].shape(), device);
      mx::random::seed(1234);
      const mx::array loss = dropout_loss(args).at(0);
      mx::eval(loss);
      return loss.item<float>();
    };
    const float numeric = (eval_perturbed(eps) - eval_perturbed(-eps)) / (2.0f * eps);
    EXPECT_NEAR(analytic[coord], numeric, 2e-3f) << "coord " << coord;
  }
}

TEST_P(Gpt2ModelTest, should_support_bfloat16_forward_backward_and_causality_across_mixers) {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  shape.context_length = 8;
  const mx::Device device = GetParam();

  struct MixerCase {
    std::string name;
    mixbench::MethodSections sections;
  };
  const std::vector<MixerCase> cases = {
      {"softmax", {}},
      {"hedgehog", {{"hedgehog", "window_size: 4\nsink_tokens: 2\nfeature_map_init: kaiming\nwindow_gate_initial_value: 0.1\n"}}},
      {"gated_delta", {{"gated_delta", "chunk_size: 4\n"}}},
      {"log_linear_gated_delta", {{"log_linear_gated_delta", "chunk_size: 4\nmax_sequence_length: 8\n"}}},
  };

  const mx::array tokens = support::tiny_token_batch(1, 8, shape.vocabulary_size, 31, device);
  std::vector<float> token_floats = support::to_host_floats(mx::astype(tokens, mx::float32));
  std::vector<int32_t> altered_ids(8);
  for (std::size_t i = 0; i < 8; ++i) {
    altered_ids[i] = static_cast<int32_t>(token_floats[i]);
  }
  altered_ids[7] = (altered_ids[7] + 1) % shape.vocabulary_size;
  const mx::array altered_tokens = mx::copy(mx::array(altered_ids.begin(), {1, 8}, mx::int32), device);

  // Scale raw N(0, 1) test projections toward realistic transformer initialization magnitude so
  // platform-dependent std::normal_distribution draws (libc++ vs. libstdc++) do not push 2-layer
  // pre-norm activations to ~25 where a single 7-bit bfloat16 mantissa ULP exceeds 0.10.
  mixbench::NamedParameters base_hf_weights = support::make_tiny_hugging_face_weights(shape, 23, device);
  for (auto& [param_name, tensor] : base_hf_weights) {
    if (param_name.find("ln_") == std::string::npos && param_name.find("attn.bias") == std::string::npos) {
      tensor = mx::multiply(tensor, mx::array(0.2f), device);
    }
  }

  for (const MixerCase& test_case : cases) {
    mixbench::ImportedGpt2 imported =
        mixbench::import_hugging_face_gpt2(base_hf_weights, shape.head_count, device);
    const std::shared_ptr<const mixbench::TokenMixer> mixer =
        mixbench::make_token_mixer(test_case.name, test_case.sections);
    for (int layer = 0; layer < shape.layer_count; ++layer) {
      mixer->transplant_block(imported.parameters, layer, imported.architecture, device);
    }
    const mixbench::Gpt2ModelSpec spec{imported.architecture, mixer};

    mixbench::Gpt2ForwardOptions f32_opts;
    f32_opts.compute_dtype = mx::float32;
    mixbench::Gpt2ForwardOptions bf16_opts;
    bf16_opts.compute_dtype = mx::bfloat16;

    const mx::array f32_logits = mixbench::gpt2_logits(spec, imported.parameters, tokens, f32_opts, device);
    const mx::array bf16_logits = mixbench::gpt2_logits(spec, imported.parameters, tokens, bf16_opts, device);
    const mx::array bf16_altered_logits =
        mixbench::gpt2_logits(spec, imported.parameters, altered_tokens, bf16_opts, device);
    mx::eval({f32_logits, bf16_logits, bf16_altered_logits});

    EXPECT_EQ(bf16_logits.dtype(), mx::bfloat16) << test_case.name;
    const std::vector<float> f32_host = support::to_host_floats(f32_logits);
    const std::vector<float> bf16_host = support::to_host_floats(mx::astype(bf16_logits, mx::float32, device));
    const std::vector<float> bf16_alt_host =
        support::to_host_floats(mx::astype(bf16_altered_logits, mx::float32, device));
    for (float v : bf16_host) {
      ASSERT_TRUE(std::isfinite(v)) << test_case.name;
    }
    EXPECT_TRUE(support::is_close(bf16_host, support::widen_to_double(f32_host), 1e-1, 1e-1)) << test_case.name;

    // Causality check in bfloat16: changing position 7 must not perturb positions 0..6.
    const std::size_t prefix_entries = static_cast<std::size_t>(7 * shape.vocabulary_size);
    double max_past_delta = 0.0;
    for (std::size_t i = 0; i < prefix_entries; ++i) {
      max_past_delta = std::max(max_past_delta, std::abs(static_cast<double>(bf16_host[i]) - bf16_alt_host[i]));
    }
    EXPECT_LE(max_past_delta, 1e-4) << test_case.name;

    // Backward check: all parameter gradients stay finite and float32.
    std::vector<std::string> names;
    std::vector<mx::array> values;
    for (const auto& [name, value] : imported.parameters) {
      names.push_back(name);
      values.push_back(value);
    }
    std::vector<int> argnums(names.size());
    std::iota(argnums.begin(), argnums.end(), 0);
    bf16_opts.is_training = true;
    auto loss_fn = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
      mixbench::NamedParameters params;
      for (std::size_t i = 0; i < names.size(); ++i) {
        params.insert_or_assign(names[i], args[i]);
      }
      return {mixbench::language_model_mean_nll(spec, params, tokens, bf16_opts, device)};
    };
    auto [outputs, grads] = mx::value_and_grad(loss_fn, argnums)(values);
    mx::eval(outputs);
    mx::eval(grads);
    EXPECT_TRUE(std::isfinite(outputs.at(0).item<float>())) << test_case.name;
    for (std::size_t i = 0; i < grads.size(); ++i) {
      EXPECT_EQ(grads[i].dtype(), mx::float32) << test_case.name << " " << names[i];
      for (float g : support::to_host_floats(grads[i])) {
        ASSERT_TRUE(std::isfinite(g)) << test_case.name << " " << names[i];
      }
    }
  }
}

MIXBENCH_INSTANTIATE_DEVICE_TESTS(Gpt2ModelTest);
