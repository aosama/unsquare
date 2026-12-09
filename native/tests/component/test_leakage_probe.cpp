// The leakage probe against mixers whose causality is known: it must clear the
// causal ones (with a randomized gate, trap 2: an all-pass gate is constant and
// would make Test D vacuous) and catch the ones that read the future.
#include "mixbench/leakage_probe.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <sstream>
#include <string>

#include "mixbench/softmax_attention/softmax_attention.hpp"
#include "mixbench/spectre/spectre_mixer.hpp"
#include "mixbench/transplant.hpp"
#include "mlx_test_support.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

class LeakageProbeTest : public support::DeviceTest {};

// 96-token blocks; SPECTRE runs 2 chunks of 32 on n_fft 64, so split 64 is a chunk
// boundary and the blocks run past n_fft. Prefixes cut inside chunks.
constexpr int kBlockLength = 96;
constexpr int kSplitPosition = 64;

support::TinyGpt2Shape probe_shape() {
  support::TinyGpt2Shape shape;
  shape.context_length = kBlockLength;
  shape.layer_count = 2;
  return shape;
}

mixbench::LeakageProbeSettings probe_settings() {
  mixbench::LeakageProbeSettings settings;
  settings.split_position = kSplitPosition;
  settings.prefix_lengths = {70, 83};
  return settings;
}

mixbench::spectre::SpectreMethodSettings spectre_settings(mixbench::spectre::GatePooling gate_pooling) {
  const support::TinyGpt2Shape shape = probe_shape();
  const bool is_legacy = gate_pooling == mixbench::spectre::GatePooling::WholeWindowLegacy;
  return mixbench::spectre::SpectreMethodSettings{
      {shape.d_model, shape.head_count, 64, 8, is_legacy ? 0 : 2, gate_pooling}, false};
}

// Replaces every block's all-pass gate with a random one, so the kernel depends on the queries.
void randomize_gates(mixbench::NamedParameters& parameters, int layer_count, const mx::Device& device) {
  for (int layer_index = 0; layer_index < layer_count; ++layer_index) {
    const std::string gate_weight_name = mixbench::block_parameter_name(layer_index, "mixer.gate.output_weight");
    const mx::Shape gate_weight_shape = parameters.at(gate_weight_name).shape();
    ASSERT_EQ(gate_weight_shape.size(), 3u);
    const std::size_t entry_count = static_cast<std::size_t>(gate_weight_shape[0] * gate_weight_shape[1] *
                                                             gate_weight_shape[2]);
    std::vector<float> random_weights = support::random_float_values(entry_count, 40U + layer_index);
    for (float& weight : random_weights) weight *= 0.5f;
    parameters.insert_or_assign(gate_weight_name, support::to_device_array(random_weights, gate_weight_shape, device));
  }
}

// Reads the next token: output at t is the normalized input at t + 1. A future-copier in one line.
class NextTokenCopyingMixer : public mixbench::TokenMixer {
 public:
  std::string name() const override { return "next-token-copier"; }
  void transplant_block(mixbench::NamedParameters&, int, const mixbench::Gpt2Architecture&,
                        mx::StreamOrDevice) const override {}
  mx::array mix(const mixbench::NamedParameters&, int, const mixbench::Gpt2Architecture&,
                const mx::array& normalized_hidden, const mixbench::Gpt2ForwardOptions&,
                mx::StreamOrDevice stream) const override {
    const int batch_size = normalized_hidden.shape(0);
    const int sequence_length = normalized_hidden.shape(1);
    const int d_model = normalized_hidden.shape(2);
    const mx::array shifted = mx::slice(normalized_hidden, {0, 1, 0}, {batch_size, sequence_length, d_model}, stream);
    return mx::concatenate({shifted, mx::zeros({batch_size, 1, d_model}, mx::float32, stream)}, 1, stream);
  }
  bool supports_attention_dropout() const override { return false; }
  bool claims_causality() const override { return false; }
};

mixbench::LeakageReport probe(const std::shared_ptr<const mixbench::TokenMixer>& mixer, bool randomize_gate,
                              const mx::Device& device) {
  const support::TinyGpt2Shape shape = probe_shape();
  mixbench::ImportedGpt2 model = mixbench::transplant_mixers(support::make_tiny_hugging_face_weights(shape, 8, device),
                                                             shape.head_count, *mixer, device);
  if (randomize_gate) {
    randomize_gates(model.parameters, shape.layer_count, device);
  }
  const mx::array blocks = support::tiny_token_batch(3, kBlockLength, shape.vocabulary_size, 9, device);
  std::ostringstream output;
  return mixbench::probe_leakage(mixbench::Gpt2ModelSpec{model.architecture, mixer}, model.parameters, blocks,
                                 probe_settings(), output, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(LeakageProbeTest);

TEST_P(LeakageProbeTest, should_clear_softmax_attention_with_an_unmoved_past) {
  const mixbench::LeakageReport report =
      probe(std::make_shared<mixbench::softmax_attention::SoftmaxAttentionMixer>(), false, GetParam());
  EXPECT_EQ(report.block_count, 3);
  EXPECT_EQ(report.future_logit_change, 0.0);
  EXPECT_LE(report.prefix_logit_change, 1e-4);
  EXPECT_TRUE(mixbench::is_causal_consistent(report)) << mixbench::format_leakage_report("softmax", report);
}

TEST_P(LeakageProbeTest, should_find_exactly_zero_past_change_for_the_causal_spectre_gate) {
  const auto mixer = std::make_shared<mixbench::spectre::SpectreMixer>(
      spectre_settings(mixbench::spectre::GatePooling::CausalPrefixMean));
  const mixbench::LeakageReport report = probe(mixer, true, GetParam());
  EXPECT_EQ(report.future_logit_change, 0.0) << "split 64 is a chunk boundary: the past must be bit-identical";
  EXPECT_LE(report.prefix_logit_change, 1e-4);
  EXPECT_TRUE(mixbench::is_causal_consistent(report)) << mixbench::format_leakage_report("spectre R10", report);
}

TEST_P(LeakageProbeTest, should_catch_the_legacy_whole_window_gate_reading_the_future) {
  const auto mixer = std::make_shared<mixbench::spectre::SpectreMixer>(
      spectre_settings(mixbench::spectre::GatePooling::WholeWindowLegacy));
  const mixbench::LeakageReport report = probe(mixer, true, GetParam());
  EXPECT_GT(report.future_logit_change, 1e-4);
  EXPECT_FALSE(mixbench::is_causal_consistent(report));
}

TEST_P(LeakageProbeTest, should_catch_a_mixer_that_copies_the_next_token) {
  const mixbench::LeakageReport report = probe(std::make_shared<NextTokenCopyingMixer>(), false, GetParam());
  EXPECT_GT(report.future_logit_change, 1e-4);
  EXPECT_EQ(mixbench::leakage_verdict(report).rfind("LEAKS", 0), 0u);
}
