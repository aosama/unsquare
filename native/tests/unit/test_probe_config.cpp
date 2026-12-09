#include "mixbench/probe_config.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mixbench/experiment_config.hpp"

namespace {

const std::string kHeader = "mixer: softmax\ncheckpoint_path: \"\"\noutput_directory: runs/probes/test\n";

const std::string kInduction = R"(induction:
  sequence_count: 64
  repeat_lengths: [16, 64, 256, 511]
  micro_batch: 4
  negative_control: {passing_repeat_length: 16, failing_repeat_length: 256, top1_threshold: 0.5}
)";

const std::string kMqar = R"(mqar:
  pair_counts: [4, 16, 64]
  max_queries: 64
  sequence_count: 32
  micro_batch: 4
  informative_pair_count: 16
  informative_accuracy_floor: 0.5
)";

const std::string kPositionLoss = R"(position_loss:
  split: test
  block_count: 277
  micro_batch: 1
  bucket_edges: [64, 256, 1024]
  references:
    - {label: pretrained, checkpoint_path: ""}
)";

// The section is read from the experiment document's `probes` node, so each
// test body is indented under that key.
mixbench::ProbeSuiteConfig parse_probes(const std::string& section_body) {
  std::istringstream body_lines(section_body);
  std::string indented_body;
  for (std::string body_line; std::getline(body_lines, body_line);) {
    indented_body += "  " + body_line + "\n";
  }
  return mixbench::require_probes(mixbench::parse_experiment_config("probes:\n" + indented_body));
}

}  // namespace

TEST(ProbeConfig, should_parse_a_suite_with_every_probe) {
  const mixbench::ProbeSuiteConfig suite =
      parse_probes(kHeader + "seed: 5\n" + kInduction + kMqar + kPositionLoss);
  EXPECT_EQ(suite.mixer_name, "softmax");
  EXPECT_EQ(suite.seed, 5);
  ASSERT_TRUE(suite.induction && suite.mqar && suite.position_loss);
  EXPECT_EQ(suite.induction->repeat_lengths, (std::vector<int>{16, 64, 256, 511}));
  EXPECT_EQ(suite.induction->bos_token_id, 50256) << "the GPT-2 start token is the default";
  ASSERT_TRUE(suite.induction->control);
  EXPECT_EQ(suite.induction->control->failing_repeat_length, 256);
  EXPECT_EQ(suite.mqar->informative_pair_count, 16);
  EXPECT_EQ(suite.position_loss->references.at(0).label, "pretrained");
  EXPECT_EQ(suite.position_loss->bucket_edges, (std::vector<int>{64, 256, 1024}));
}

TEST(ProbeConfig, should_default_the_seed_and_accept_a_single_probe) {
  const mixbench::ProbeSuiteConfig suite = parse_probes(kHeader + kMqar);
  EXPECT_EQ(suite.seed, 1);
  EXPECT_FALSE(suite.induction);
  EXPECT_TRUE(suite.mqar);
  EXPECT_EQ(parse_probes(kHeader + "seed: 0\n" + kMqar).seed, 0);
}

TEST(ProbeConfig, should_reject_a_suite_that_asks_for_no_probe) {
  EXPECT_THROW(parse_probes(kHeader), std::invalid_argument);
}

TEST(ProbeConfig, should_reject_unknown_and_missing_keys) {
  EXPECT_THROW(parse_probes(kHeader + "sed: 5\n" + kMqar), std::invalid_argument);
  EXPECT_THROW(parse_probes("mixer: softmax\n" + kMqar), std::invalid_argument);
  EXPECT_THROW(parse_probes(kHeader + "induction:\n  sequence_count: 4\n"), std::invalid_argument);
  EXPECT_THROW(parse_probes(kHeader + "mqar:\n  pair_counts: [4]\n  bogus: 1\n"),
               std::invalid_argument);
}

TEST(ProbeConfig, should_reject_out_of_range_values) {
  const std::string bad_repeat_length = "induction:\n  sequence_count: 4\n  repeat_lengths: [1]\n  micro_batch: 1\n";
  EXPECT_THROW(parse_probes(kHeader + bad_repeat_length), std::invalid_argument);
  const std::string zero_micro_batch = "induction:\n  sequence_count: 4\n  repeat_lengths: [4]\n  micro_batch: 0\n";
  EXPECT_THROW(parse_probes(kHeader + zero_micro_batch), std::invalid_argument);
  const std::string unsorted_edges = "position_loss:\n  split: test\n  block_count: 1\n  micro_batch: 1\n  bucket_edges: [256, 64]\n";
  EXPECT_THROW(parse_probes(kHeader + unsorted_edges), std::invalid_argument);
  const std::string bad_split = "position_loss:\n  split: holdout\n  block_count: 1\n  micro_batch: 1\n  bucket_edges: [64]\n";
  EXPECT_THROW(parse_probes(kHeader + bad_split), std::invalid_argument);
}

TEST(ProbeConfig, should_reject_a_control_or_gate_naming_a_length_the_run_does_not_measure) {
  std::string control_outside_lengths = kInduction;
  control_outside_lengths.replace(control_outside_lengths.find("256, 511"), 8, "128, 511");
  EXPECT_THROW(parse_probes(kHeader + control_outside_lengths), std::invalid_argument);
  std::string gate_outside_pairs = kMqar;
  gate_outside_pairs.replace(gate_outside_pairs.find("informative_pair_count: 16"), 26, "informative_pair_count: 8");
  EXPECT_THROW(parse_probes(kHeader + gate_outside_pairs), std::invalid_argument);
}

// Before, a too-long probe length loaded fine and failed only in the forward
// pass, after every earlier probe of the suite had run.
TEST(ProbeConfig, should_reject_induction_and_mqar_sequences_longer_than_the_context_at_load) {
  std::string too_long_repeat = kInduction;
  too_long_repeat.replace(too_long_repeat.find("256, 511"), 8, "256, 512");
  too_long_repeat.erase(too_long_repeat.find("  negative_control"));
  EXPECT_THROW(parse_probes(kHeader + too_long_repeat), std::invalid_argument) << "2 * 512 + 1 = 1025 > 1024";
  std::string too_many_pairs = kMqar;
  too_many_pairs.replace(too_many_pairs.find("[4, 16, 64]"), 11, "[4, 16, 448]");
  EXPECT_THROW(parse_probes(kHeader + too_many_pairs), std::invalid_argument) << "1 + 896 + 128 = 1025 > 1024";
  EXPECT_THROW(parse_probes(kHeader + "context_length: 128\n" + kMqar), std::invalid_argument)
      << "64 pairs and 64 queries need 257 tokens";
  EXPECT_THROW(parse_probes(kHeader + "context_length: 0\n" + kMqar), std::invalid_argument);
}

TEST(ProbeConfig, should_accept_sequences_that_exactly_fill_the_context) {
  const mixbench::ProbeSuiteConfig default_context = parse_probes(kHeader + kInduction);
  EXPECT_EQ(default_context.context_length, 1024) << "GPT-2 small's position table is the default";
  EXPECT_EQ(default_context.induction->repeat_lengths.back(), 511) << "2 * 511 + 1 = 1023 fits";
  std::string full_pairs = kMqar;
  full_pairs.replace(full_pairs.find("[4, 16, 64]"), 11, "[4, 16, 447]");
  EXPECT_EQ(parse_probes(kHeader + full_pairs).mqar->pair_counts.back(), 447) << "1 + 894 + 128 = 1023 fits";
  EXPECT_EQ(parse_probes(kHeader + "context_length: 257\n" + kMqar).context_length, 257)
      << "64 pairs and 64 queries take exactly 257 tokens";
}

TEST(ProbeConfig, should_reject_text_that_is_not_a_mapping) {
  EXPECT_THROW(parse_probes("- a\n- b\n"), std::invalid_argument);
  EXPECT_THROW(parse_probes("mixer: [unterminated"), std::invalid_argument);
}

TEST(ProbeConfig, should_load_through_the_experiment_file_and_reject_a_bad_section_there) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config("probes:\n" +
      std::string("  mixer: softmax\n  checkpoint_path: \"\"\n  output_directory: runs/probes/x\n  mqar:\n    pair_counts: [16]\n"
                  "    max_queries: 64\n    sequence_count: 2\n    micro_batch: 1\n    informative_pair_count: 16\n"
                  "    informative_accuracy_floor: 0.5\n"));
  ASSERT_TRUE(experiment.probes);
  EXPECT_EQ(mixbench::require_probes(experiment).output_directory, "runs/probes/x");
  EXPECT_THROW(mixbench::parse_experiment_config("probes:\n  mixer: softmax\n"), std::invalid_argument);
  EXPECT_THROW(mixbench::require_probes(mixbench::parse_experiment_config("compute:\n  device: cpu\n")),
               std::invalid_argument);
}

TEST(ProbeConfig, should_parse_every_shipped_probe_recipe) {
  int probe_recipe_count = 0;
  for (const auto& recipe : std::filesystem::directory_iterator(MIXBENCH_CONFIG_DIR)) {
    if (recipe.path().filename().string().rfind("probes-", 0) != 0) {
      continue;
    }
    EXPECT_TRUE(mixbench::load_experiment_config(recipe.path()).probes) << recipe.path().filename();
    ++probe_recipe_count;
  }
  EXPECT_GE(probe_recipe_count, 3);
}
