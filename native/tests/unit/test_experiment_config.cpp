#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/command_line.hpp"
#include "mixbench/experiment_config.hpp"
#include "scoped_temp_path.hpp"

namespace {

const char* const kTrainYaml = R"(
compute:
  device: cpu
gpt2:
  head_count: 4
  weights_path: weights/tiny.safetensors
data:
  tokens_path: data/tokens.safetensors
methods:
  spectre:
    d_model: 32
    head_count: 4
    n_fft: 16
    gate_hidden_width: 8
    causal_chunk_count: 2
training:
  mixer: spectre
  cotraining: false
  resume: false
  micro_batch: 2
  accumulation_steps: 2
  max_epochs: 1
  warmup_steps: 0
  learning_rate_peak: 0.0003
  learning_rate_floor: 0.00002
  weight_decay: 0.05
  gradient_clip_norm: 1.0
  early_stop_patience: 2
  wall_clock_budget_seconds: 30
  save_every_steps: 1
  log_every_steps: 1
  seed: 0
  checkpoint_directory: checkpoints
  run_name: tiny
  embedding_dropout: 0.0
  residual_dropout: 0.0
  attention_dropout: 0.0
)";

std::string with_line_replaced(const std::string& original_line, const std::string& replacement_line) {
  std::string yaml_text = kTrainYaml;
  const std::size_t line_start = yaml_text.find(original_line);
  EXPECT_NE(line_start, std::string::npos);
  yaml_text.replace(line_start, original_line.size(), replacement_line);
  return yaml_text;
}

}  // namespace

TEST(ExperimentConfig, should_parse_a_spectre_training_document_and_default_the_device_to_cpu) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(kTrainYaml);
  EXPECT_EQ(experiment.compute.device, mixbench::ComputeDeviceKind::Cpu);
  EXPECT_EQ(mixbench::device_of(experiment).type, mlx::core::Device::cpu);
  EXPECT_EQ(experiment.training->mixer_name, "spectre");
  ASSERT_EQ(experiment.method_sections.count("spectre"), 1u);
  EXPECT_NE(experiment.method_sections.at("spectre").find("causal_chunk_count: 2"), std::string::npos);
  EXPECT_DOUBLE_EQ(experiment.training->learning_rate_peak, 0.0003);
}

TEST(ExperimentConfig, should_default_the_matmul_precision_to_float32) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(kTrainYaml);
  EXPECT_EQ(experiment.compute.matmul_precision, mixbench::MatmulPrecision::Float32);
}

TEST(ExperimentConfig, should_parse_an_explicit_tf32_and_float32_matmul_precision) {
  const mixbench::ExperimentConfig tf32_experiment = mixbench::parse_experiment_config(
      with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: tf32"));
  EXPECT_EQ(tf32_experiment.compute.matmul_precision, mixbench::MatmulPrecision::TensorFloat32);
  const mixbench::ExperimentConfig float32_experiment = mixbench::parse_experiment_config(
      with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: float32"));
  EXPECT_EQ(float32_experiment.compute.matmul_precision, mixbench::MatmulPrecision::Float32);
}

TEST(ExperimentConfig, should_reject_an_unknown_matmul_precision) {
  EXPECT_THROW(mixbench::parse_experiment_config(with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: float16")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(with_line_replaced("device: cpu", "device: cpu\n  matmul_precision: \"\"")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_reject_an_unknown_key_and_a_dropout_of_one) {
  try {
    mixbench::parse_experiment_config(with_line_replaced("run_name: tiny", "run_name: tiny\n  extra: 1"));
    FAIL() << "unknown training keys must fail";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("extra"), std::string::npos);
  }
  EXPECT_THROW(mixbench::parse_experiment_config(with_line_replaced("embedding_dropout: 0.0", "embedding_dropout: 1.0")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_keep_each_method_section_as_text_without_reading_it) {
  // An unknown key inside a method section is the method's to reject, not the shared loader's.
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(
      with_line_replaced("causal_chunk_count: 2", "causal_chunk_count: 2\n  future_method:\n    any_key: 1"));
  EXPECT_EQ(experiment.method_sections.size(), 2u);
  EXPECT_NE(experiment.method_sections.at("future_method").find("any_key: 1"), std::string::npos);
}

TEST(ExperimentConfig, should_parse_a_document_without_a_methods_section) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config("compute:\n  device: gpu\n");
  EXPECT_TRUE(experiment.method_sections.empty());
  EXPECT_EQ(experiment.compute.device, mixbench::ComputeDeviceKind::Gpu);
}

TEST(ExperimentConfig, should_reject_a_methods_entry_that_is_not_a_mapping_and_an_empty_mixer_name) {
  EXPECT_THROW(mixbench::parse_experiment_config("methods:\n  spectre: 3\n"), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config("methods: [spectre]\n"), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(with_line_replaced("mixer: spectre", "mixer: \"\"")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_load_the_shipped_recipes) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::ExperimentConfig baseline =
      mixbench::load_experiment_config(config_directory / "eval-gpt2-baseline.yaml");
  EXPECT_EQ(baseline.evaluation->mixer_name, "softmax");
  EXPECT_FALSE(baseline.training.has_value());
  EXPECT_THROW(mixbench::require_training_run(baseline), std::invalid_argument);

  const mixbench::ExperimentConfig legacy = mixbench::load_experiment_config(config_directory / "train-r5-legacy.yaml");
  EXPECT_NE(legacy.method_sections.at("spectre").find("whole_window_legacy"), std::string::npos);
  EXPECT_FALSE(legacy.training->cotraining);

  const mixbench::ExperimentConfig r11 = mixbench::load_experiment_config(config_directory / "train-r11.yaml");
  EXPECT_NE(r11.method_sections.at("spectre").find("chunk0_initialization: true"), std::string::npos);
  EXPECT_EQ(r11.training->early_stop_patience, 2);

  const mixbench::ExperimentConfig cotraining =
      mixbench::load_experiment_config(config_directory / "train-r10-cotraining.yaml");
  EXPECT_TRUE(cotraining.training->cotraining);
  EXPECT_EQ(cotraining.training->early_stop_patience, 3);
}

TEST(ExperimentConfig, should_load_the_scaling_benchmark_config) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::ExperimentConfig benchmark =
      mixbench::load_experiment_config(config_directory / "bench-scaling.yaml");
  const mixbench::ScalingBenchmarkConfig scaling = mixbench::require_scaling(benchmark);
  ASSERT_EQ(scaling.sequence_lengths.size(), 7u);
  ASSERT_EQ(scaling.cases.size(), 6u);
  EXPECT_EQ(scaling.d_model, 768);
  EXPECT_EQ(scaling.head_count, 12);
  EXPECT_EQ(scaling.output_directory, "runs/scaling");

  const mixbench::ScalingCaseConfig& fixed_window = scaling.cases[0];
  EXPECT_EQ(fixed_window.mixer_name, "spectre");
  EXPECT_NE(fixed_window.settings_template.find("n_fft: 1024"), std::string::npos);
  ASSERT_TRUE(fixed_window.maximum_time_slope.has_value());
  EXPECT_DOUBLE_EQ(*fixed_window.maximum_time_slope, 1.15);

  const mixbench::ScalingCaseConfig& full_context = scaling.cases[1];
  // The length placeholder is threaded through the settings so the bench can
  // substitute it per length; libyaml quotes it on dump, so search for the name.
  EXPECT_NE(full_context.settings_template.find("sequence_length"), std::string::npos);
  ASSERT_TRUE(full_context.maximum_time_slope.has_value());
  EXPECT_DOUBLE_EQ(*full_context.maximum_time_slope, 1.3);

  const mixbench::ScalingCaseConfig& attention = scaling.cases[2];
  EXPECT_EQ(attention.mixer_name, "softmax");
  EXPECT_EQ(attention.max_sequence_length, 0);  // 0 means no cap; MLX's fused SDPA is memory-linear
  EXPECT_FALSE(attention.maximum_time_slope.has_value());  // attention's slope is reported, not judged

  // #25 E0.3: the three sliding-window cases follow, each held to the fixed-window time ceiling.
  for (std::size_t case_index = 3; case_index < 6; ++case_index) {
    const mixbench::ScalingCaseConfig& window_case = scaling.cases[case_index];
    EXPECT_EQ(window_case.mixer_name, "sliding_window");
    EXPECT_NE(window_case.settings_template.find("window_size"), std::string::npos);
    ASSERT_TRUE(window_case.maximum_time_slope.has_value());
    EXPECT_DOUBLE_EQ(*window_case.maximum_time_slope, 1.15);
  }
  EXPECT_NE(scaling.cases[3].settings_template.find("window_size: 64"), std::string::npos);
  EXPECT_NE(scaling.cases[5].settings_template.find("window_size: 256"), std::string::npos);
}

namespace {

const char* const kLeakageYaml = R"(
leakage:
  mixer: softmax
  split: test
  block_count: 24
  split_position: 256
  prefix_lengths: [300, 600, 777]
  checkpoint_path: ""
)";

std::string leakage_with(const std::string& original_line, const std::string& replacement_line) {
  std::string yaml_text = kLeakageYaml;
  yaml_text.replace(yaml_text.find(original_line), original_line.size(), replacement_line);
  return yaml_text;
}

}  // namespace

TEST(ExperimentConfig, should_parse_the_leakage_section) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(kLeakageYaml);
  const mixbench::LeakageProbeConfig& leakage = mixbench::require_leakage(experiment);
  EXPECT_EQ(leakage.mixer_name, "softmax");
  EXPECT_EQ(leakage.split, "test");
  EXPECT_EQ(leakage.block_count, 24);
  EXPECT_EQ(leakage.split_position, 256);
  EXPECT_EQ(leakage.prefix_lengths, (std::vector<int>{300, 600, 777}));
  EXPECT_TRUE(leakage.checkpoint_path.empty());
}

TEST(ExperimentConfig, should_accept_a_single_prefix_length) {
  const mixbench::ExperimentConfig experiment =
      mixbench::parse_experiment_config(leakage_with("[300, 600, 777]", "[1]"));
  EXPECT_EQ(mixbench::require_leakage(experiment).prefix_lengths, (std::vector<int>{1}));
}

TEST(ExperimentConfig, should_reject_invalid_leakage_settings) {
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("split: test", "split: holdout")), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("[300, 600, 777]", "[]")), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("[300, 600, 777]", "[300, x]")), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("[300, 600, 777]", "[300, 0]")), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("block_count: 24", "block_count: 0")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(leakage_with("checkpoint_path: \"\"", "checkpoint_path: \"\"\n  extra: 1")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::require_leakage(mixbench::parse_experiment_config("compute:\n  device: cpu\n")),
               std::invalid_argument);
}

namespace {

const char* const kGpuProfileYaml = R"(
gpu_profile:
  mixer: spectre
  sequence_length: 2048
  d_model: 768
  head_count: 12
  output_directory: runs/gpu_profile
  report_title: "one layer"
)";

std::string gpu_profile_with(const std::string& original_line, const std::string& replacement_line) {
  std::string yaml_text = kGpuProfileYaml;
  yaml_text.replace(yaml_text.find(original_line), original_line.size(), replacement_line);
  return yaml_text;
}

const char* const kTokenizeYaml = R"(
data:
  tokens_path: data/tokens.safetensors
tokenize:
  vocabulary_path: weights/gpt2-tokenizer/vocab.json
  merges_path: weights/gpt2-tokenizer/merges.txt
  train_parquet_path: data/train.parquet
  validation_parquet_path: data/validation.parquet
  test_parquet_path: data/test.parquet
  block_length: 1024
)";

std::string tokenize_with(const std::string& original_text, const std::string& replacement_text) {
  std::string yaml_text = kTokenizeYaml;
  yaml_text.replace(yaml_text.find(original_text), original_text.size(), replacement_text);
  return yaml_text;
}

}  // namespace

TEST(ExperimentConfig, should_parse_the_gpu_profile_section) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(kGpuProfileYaml);
  const mixbench::GpuProfileConfig& profile = mixbench::require_gpu_profile(experiment);
  EXPECT_EQ(profile.mixer_name, "spectre");
  EXPECT_EQ(profile.sequence_length, 2048);
  EXPECT_EQ(profile.d_model, 768);
  EXPECT_EQ(profile.head_count, 12);
  EXPECT_EQ(profile.output_directory, "runs/gpu_profile");
  EXPECT_EQ(profile.report_title, "one layer");
}

TEST(ExperimentConfig, should_accept_a_one_token_one_head_gpu_profile) {
  const std::string twelve_heads = "head_count: 12";
  std::string yaml_text = gpu_profile_with("sequence_length: 2048", "sequence_length: 1");
  yaml_text.replace(yaml_text.find(twelve_heads), twelve_heads.size(), "head_count: 1");
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(yaml_text);
  EXPECT_EQ(mixbench::require_gpu_profile(experiment).sequence_length, 1);
  EXPECT_EQ(mixbench::require_gpu_profile(experiment).head_count, 1);
}

TEST(ExperimentConfig, should_reject_invalid_gpu_profile_settings) {
  EXPECT_THROW(mixbench::parse_experiment_config(gpu_profile_with("sequence_length: 2048", "sequence_length: 0")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(gpu_profile_with("head_count: 12", "head_count: 7")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(gpu_profile_with("mixer: spectre", "mixer: \"\"")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(gpu_profile_with("output_directory: runs/gpu_profile",
                                                                  "output_directory: \"\"")),
               std::invalid_argument);
  // The layer count is fixed at one; a key that implies more layers is unknown, not ignored.
  EXPECT_THROW(mixbench::parse_experiment_config(gpu_profile_with("head_count: 12", "head_count: 12\n  layers: 2")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::require_gpu_profile(mixbench::parse_experiment_config("compute:\n  device: gpu\n")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_load_the_shipped_gpu_profile_config) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::ExperimentConfig experiment =
      mixbench::load_experiment_config(config_directory / "gpu-profile-spectre.yaml");
  EXPECT_EQ(mixbench::require_gpu_profile(experiment).mixer_name, "spectre");
  EXPECT_EQ(experiment.compute.device, mixbench::ComputeDeviceKind::Gpu);
  EXPECT_NE(experiment.method_sections.at("spectre").find("n_fft: 1024"), std::string::npos);
}

TEST(ExperimentConfig, should_load_the_committed_tokenize_config_with_its_pins) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::ExperimentConfig experiment =
      mixbench::load_experiment_config(config_directory / "tokenize-wikitext2.yaml");
  const mixbench::WikiTextTokenizeConfig& tokenize = mixbench::require_tokenize(experiment);
  EXPECT_EQ(tokenize.vocabulary_path, "weights/gpt2-tokenizer/vocab.json");
  EXPECT_EQ(tokenize.train_parquet_paths, (std::vector<std::string>{"data/wikitext-2-raw-v1/train.parquet"}));
  EXPECT_EQ(tokenize.block_length, 1024);
  EXPECT_EQ(mixbench::require_token_data(experiment).tokens_path, "data/wikitext2-gpt2-tokens.safetensors");
  ASSERT_EQ(tokenize.expected_sha256_by_split.size(), 3u);
  EXPECT_EQ(tokenize.expected_sha256_by_split.at("test"),
            "bd923ea6e61d1d2ca19180ffad2ca4297434dc3afd5a8800678980b948acdf78");
}

// WikiText-103's validation and test Parquet files are WikiText-2's, byte for byte.
TEST(ExperimentConfig, should_pin_wikitext103_validation_and_test_to_the_wikitext2_digests) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::WikiTextTokenizeConfig wikitext103 =
      mixbench::require_tokenize(mixbench::load_experiment_config(config_directory / "tokenize-wikitext103.yaml"));
  const mixbench::WikiTextTokenizeConfig wikitext2 =
      mixbench::require_tokenize(mixbench::load_experiment_config(config_directory / "tokenize-wikitext2.yaml"));
  EXPECT_EQ(wikitext103.train_parquet_paths.size(), 2u);
  EXPECT_EQ(wikitext103.expected_sha256_by_split.at("validation"), wikitext2.expected_sha256_by_split.at("validation"));
  EXPECT_EQ(wikitext103.expected_sha256_by_split.at("test"), wikitext2.expected_sha256_by_split.at("test"));
  EXPECT_NE(wikitext103.expected_sha256_by_split.at("train"), wikitext2.expected_sha256_by_split.at("train"));
}

TEST(ExperimentConfig, should_read_train_shards_in_order_and_require_exactly_one_train_key) {
  const std::string shard_yaml =
      tokenize_with("  train_parquet_path: data/train.parquet\n",
                    "  train_parquet_paths: [data/train-00000.parquet, data/train-00001.parquet]\n");
  EXPECT_EQ(mixbench::require_tokenize(mixbench::parse_experiment_config(shard_yaml)).train_parquet_paths,
            (std::vector<std::string>{"data/train-00000.parquet", "data/train-00001.parquet"}));
  const std::string both_keys = tokenize_with("  train_parquet_path: data/train.parquet\n",
                                              "  train_parquet_path: data/train.parquet\n"
                                              "  train_parquet_paths: [data/train.parquet]\n");
  EXPECT_THROW(mixbench::parse_experiment_config(both_keys), std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(tokenize_with("  train_parquet_path: data/train.parquet\n", "")),
               std::invalid_argument);
  EXPECT_THROW(mixbench::parse_experiment_config(
                   tokenize_with("  train_parquet_path: data/train.parquet\n", "  train_parquet_paths: []\n")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_leave_tokenize_pins_empty_when_absent) {
  const mixbench::ExperimentConfig experiment = mixbench::parse_experiment_config(kTokenizeYaml);
  EXPECT_TRUE(mixbench::require_tokenize(experiment).expected_sha256_by_split.empty());
  EXPECT_THROW((void)mixbench::require_tokenize(mixbench::parse_experiment_config("compute:\n  device: cpu\n")),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_reject_bad_tokenize_values) {
  const std::string pin_prefix = "block_length: 1024\n  expected_sha256:";
  const std::vector<std::string> bad_documents = {
      tokenize_with("block_length: 1024", "block_length: 1024\n  vocab: extra"),
      tokenize_with("block_length: 1024", pin_prefix + "\n    dev: " + std::string(64, 'a')),
      tokenize_with("block_length: 1024", pin_prefix + "\n    train: abc"),
      tokenize_with("block_length: 1024", pin_prefix + "\n    train: " + std::string(64, 'A')),
      tokenize_with("block_length: 1024", pin_prefix + " [a]"),
      tokenize_with("block_length: 1024", "block_length: 0"),
      tokenize_with("weights/gpt2-tokenizer/vocab.json", "\"\""),
      tokenize_with("  test_parquet_path: data/test.parquet\n", ""),
  };
  for (const std::string& bad_document : bad_documents) {
    SCOPED_TRACE(bad_document);
    EXPECT_THROW((void)mixbench::parse_experiment_config(bad_document), std::invalid_argument);
  }
}

TEST(CommandLine, should_require_exactly_one_config_path) {
  std::ostringstream usage;
  char program[] = "mixbench_train";
  char* missing[] = {program};
  EXPECT_FALSE(mixbench::load_experiment_from_command(1, missing, usage).has_value());
  EXPECT_NE(usage.str().find("usage"), std::string::npos);

  char flag[] = "--config";
  char path[] = "does-not-exist-mixbench.yaml";
  char* arguments[] = {program, flag, path};
  EXPECT_THROW(mixbench::load_experiment_from_command(3, arguments, usage), std::runtime_error);
}

TEST(ExperimentConfig, should_merge_extends_inheritance_and_apply_cli_set_overrides) {
  const mixbench::testing::ScopedTempDirectory dir("mixbench_config_extends");
  const std::filesystem::path base_path = dir.path() / "base.yaml";
  const std::filesystem::path child_path = dir.path() / "child.yaml";
  {
    std::ofstream out(base_path);
    out << "compute:\n  device: cpu\n  matmul_precision: float32\n"
        << "methods:\n  sliding_window:\n    window_size: 64\n    sink_tokens: 0\n";
  }
  {
    std::ofstream out(child_path);
    out << "extends: base.yaml\n"
        << "methods:\n  sliding_window:\n    sink_tokens: 4\n";
  }
  const mixbench::ExperimentConfig merged = mixbench::load_experiment_config(child_path);
  EXPECT_EQ(merged.compute.device, mixbench::ComputeDeviceKind::Cpu);
  EXPECT_NE(merged.method_sections.at("sliding_window").find("window_size: 64"), std::string::npos);
  EXPECT_NE(merged.method_sections.at("sliding_window").find("sink_tokens: 4"), std::string::npos);

  std::ostringstream usage;
  char program[] = "mixbench_eval";
  char flag_cfg[] = "--config";
  std::string path_str = child_path.string();
  char flag_set[] = "--set";
  char override_dev[] = "compute.device=gpu";
  char override_prec[] = "compute.matmul_precision=tf32";
  char* args[] = {program, flag_cfg, path_str.data(), flag_set, override_dev, flag_set, override_prec};
  const auto overridden = mixbench::load_experiment_from_command(7, args, usage);
  ASSERT_TRUE(overridden.has_value());
  EXPECT_EQ(overridden->compute.device, mixbench::ComputeDeviceKind::Gpu);
  EXPECT_EQ(overridden->compute.matmul_precision, mixbench::MatmulPrecision::TensorFloat32);

  char bad_override[] = "compute.bogus_key=1";
  char* bad_args[] = {program, flag_cfg, path_str.data(), flag_set, bad_override};
  EXPECT_THROW(mixbench::load_experiment_from_command(5, bad_args, usage), std::invalid_argument);

  char missing_eq[] = "compute.device";
  char* no_eq_args[] = {program, flag_cfg, path_str.data(), flag_set, missing_eq};
  EXPECT_THROW(mixbench::load_experiment_from_command(5, no_eq_args, usage), std::invalid_argument);

  char empty_seg[] = "compute..device=gpu";
  char* empty_seg_args[] = {program, flag_cfg, path_str.data(), flag_set, empty_seg};
  EXPECT_THROW(mixbench::load_experiment_from_command(5, empty_seg_args, usage), std::invalid_argument);

  char scalar_traverse[] = "compute.device.sub=1";
  char* scalar_args[] = {program, flag_cfg, path_str.data(), flag_set, scalar_traverse};
  EXPECT_THROW(mixbench::load_experiment_from_command(5, scalar_args, usage), std::invalid_argument);

  char blank_val[] = "compute.device=   ";
  char* blank_args[] = {program, flag_cfg, path_str.data(), flag_set, blank_val};
  EXPECT_THROW(mixbench::load_experiment_from_command(5, blank_args, usage), std::invalid_argument);

  char* trailing_set_args[] = {program, flag_cfg, path_str.data(), flag_set};
  EXPECT_FALSE(mixbench::load_experiment_from_command(4, trailing_set_args, usage).has_value());
}

TEST(ExperimentConfig, should_reject_cyclic_extends_inheritance) {
  const mixbench::testing::ScopedTempDirectory dir("mixbench_config_cycle");
  const std::filesystem::path first = dir.path() / "a.yaml";
  const std::filesystem::path second = dir.path() / "b.yaml";
  {
    std::ofstream out(first);
    out << "extends: b.yaml\n";
  }
  {
    std::ofstream out(second);
    out << "extends: a.yaml\n";
  }
  EXPECT_THROW(mixbench::load_experiment_config(first), std::invalid_argument);
}

TEST(ExperimentConfig, should_apply_set_overrides_through_sequence_indices_and_reject_invalid_indices) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const std::filesystem::path control_path = config_directory / "distill-softmax-control-wikitext103.yaml";
  const mixbench::ExperimentConfig overridden = mixbench::load_experiment_config(
      control_path, {mixbench::ConfigOverride{"distillation.stages.0.log_every_steps", "1"},
                     mixbench::ConfigOverride{"distillation.stages.0.budget_steps", "5"}});
  const mixbench::DistillationConfig& distillation = mixbench::require_distillation(overridden);
  ASSERT_EQ(distillation.stages.size(), 1u);
  EXPECT_EQ(distillation.stages[0].log_every_steps, 1);
  EXPECT_EQ(distillation.stages[0].budget_steps, 5);

  EXPECT_THROW(mixbench::load_experiment_config(
                   control_path, {mixbench::ConfigOverride{"distillation.stages.1.log_every_steps", "1"}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::load_experiment_config(
                   control_path, {mixbench::ConfigOverride{"distillation.stages.-1.log_every_steps", "1"}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::load_experiment_config(
                   control_path, {mixbench::ConfigOverride{"distillation.stages.abc.log_every_steps", "1"}}),
               std::invalid_argument);
  EXPECT_THROW(mixbench::load_experiment_config(
                   control_path, {mixbench::ConfigOverride{"distillation.stages.+0.log_every_steps", "1"}}),
               std::invalid_argument);
  const std::filesystem::path leakage_path = config_directory / "leakage-hedgehog-w64-sink4.yaml";
  const mixbench::ExperimentConfig updated_prefix = mixbench::load_experiment_config(
      leakage_path, {mixbench::ConfigOverride{"leakage.prefix_lengths.0", "150"}});
  EXPECT_EQ(mixbench::require_leakage(updated_prefix).prefix_lengths[0], 150);
  EXPECT_THROW(mixbench::load_experiment_config(
                   leakage_path, {mixbench::ConfigOverride{"leakage.prefix_lengths.0.sub", "1"}}),
               std::invalid_argument);
}

TEST(ExperimentConfig, should_load_all_shortest_path_sink4_and_wikitext103_control_configs) {
  const std::filesystem::path config_directory(MIXBENCH_CONFIG_DIR);
  const mixbench::ExperimentConfig e1 =
      mixbench::load_experiment_config(config_directory / "distill-hedgehog-w64.yaml");
  EXPECT_NE(e1.method_sections.at("hedgehog").find("sink_tokens: 4"), std::string::npos);
  EXPECT_EQ(mixbench::require_distillation(e1).teacher.checkpoint_path,
            "checkpoints/softmax-control-wikitext103.stage-C.safetensors");
  const mixbench::ExperimentConfig e2 =
      mixbench::load_experiment_config(config_directory / "distill-gated-delta-window-hybrid.yaml");
  EXPECT_NE(e2.method_sections.at("sliding_window").find("sink_tokens: 4"), std::string::npos);
  EXPECT_EQ(mixbench::require_distillation(e2).teacher.checkpoint_path,
            "checkpoints/softmax-control-wikitext103.stage-C.safetensors");
  for (const char* config_name :
       {"distill-softmax-control-wikitext103-poc.yaml", "distill-hedgehog-w64-sink4-poc.yaml",
        "eval-softmax-control-wikitext103.yaml", "probes-softmax-control-wikitext103.yaml",
        "eval-hedgehog-w64-sink4-converted.yaml", "probes-hedgehog-w64-sink4-converted.yaml",
        "leakage-hedgehog-w64-sink4-converted.yaml", "probes-hedgehog-w64-sink4-stage-a-early.yaml",
        "probes-gated-delta-window-hybrid-sink4-stage-a-early.yaml"}) {
    EXPECT_NO_THROW(mixbench::load_experiment_config(config_directory / config_name)) << config_name;
  }
}

TEST(ExperimentConfig, should_parse_compute_dtype_and_reject_unknown_values) {
  const mixbench::ExperimentConfig default_cfg = mixbench::parse_experiment_config("compute:\n  device: cpu\n");
  EXPECT_EQ(default_cfg.compute.dtype, mixbench::ComputeDtype::Float32);
  EXPECT_EQ(mixbench::compute_dtype_of(default_cfg), mlx::core::float32);

  const mixbench::ExperimentConfig bf16_cfg =
      mixbench::parse_experiment_config("compute:\n  device: gpu\n  dtype: bfloat16\n");
  EXPECT_EQ(bf16_cfg.compute.dtype, mixbench::ComputeDtype::Bfloat16);
  EXPECT_EQ(mixbench::compute_dtype_of(bf16_cfg), mlx::core::bfloat16);

  EXPECT_THROW(mixbench::parse_experiment_config("compute:\n  device: cpu\n  dtype: float16\n"), std::invalid_argument);
}
