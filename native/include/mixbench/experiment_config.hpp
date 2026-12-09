#pragma once

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/distillation_config.hpp"
#include "mixbench/generation_config.hpp"
#include "mixbench/learning_rate_groups.hpp"
#include "mixbench/matmul_precision.hpp"
#include "mixbench/method_sections.hpp"
#include "mixbench/probe_config.hpp"

namespace mixbench {

// One YAML document, one section per loader (Issue #5, D4). Absent sections are
// left empty so an eval config does not have to carry a trainer, and the
// training app checks the sections it needs.
enum class ComputeDeviceKind { Cpu, Gpu };
enum class ComputeDtype { Float32, Bfloat16 };

struct ComputeConfig {
  // CPU unless the file names the GPU. The machine has one GPU and it stays
  // free until a config asks for it.
  ComputeDeviceKind device = ComputeDeviceKind::Cpu;
  // Optional key `matmul_precision: float32 | tf32`. Full float32 unless the
  // file opts in, because TF32 breaks parity with the Python reference.
  MatmulPrecision matmul_precision = MatmulPrecision::Float32;
  // Optional key `dtype: float32 | bfloat16` (Issue #35). Bulk activations and
  // projections run in this dtype while weights, optimizer state, and sensitive
  // numerical accumulators (softmax normalization, cumulative log-decays,
  // triangular solves, recurrent state accumulation) remain in float32.
  ComputeDtype dtype = ComputeDtype::Float32;
};

struct Gpt2SourceConfig {
  int head_count = 0;
  std::string weights_path;
};

struct TokenDataConfig {
  std::string tokens_path;
};

struct TrainingRunConfig {
  // A registered mixer name (see mixer_registry.hpp), checked when the run builds the mixer.
  std::string mixer_name;
  bool cotraining = false;
  bool resume = false;
  int micro_batch = 0;
  int accumulation_steps = 0;
  int max_epochs = 0;
  int warmup_steps = 0;
  double learning_rate_peak = 0;
  double learning_rate_floor = 0;
  double weight_decay = 0;
  double gradient_clip_norm = 0;
  int early_stop_patience = 0;
  double wall_clock_budget_seconds = 0;
  int save_every_steps = 0;
  int log_every_steps = 0;
  int seed = 0;
  std::string checkpoint_directory;
  std::string run_name;
  float embedding_dropout = 0;
  float residual_dropout = 0;
  float attention_dropout = 0;
  // Issue #26. Optional key `learning_rate_groups`; without it, the groups
  // `cotraining` implies (mixer, plus backbone at 1/30 under co-training).
  // With it, `cotraining` must be false: the groups alone decide what trains.
  std::vector<ScaledLearningRateGroup> learning_rate_groups;
};

struct EvaluationConfig {
  std::string mixer_name;
  std::string split;
  int micro_batch = 0;
  // Empty means: load Hugging Face weights and transplant them to the configured mixer.
  std::string checkpoint_path;
};

// The `leakage` section, read by mixbench_leakage.
struct LeakageProbeConfig {
  std::string mixer_name;
  std::string split;
  int block_count = 0;
  int split_position = 0;
  std::vector<int> prefix_lengths;
  // Empty means: Hugging Face weights transplanted to the mixer.
  std::string checkpoint_path;
};

// One mixer to measure in the `scaling` section.
struct ScalingCaseConfig {
  std::string label;
  std::string mixer_name;
  // The mixer's settings as YAML, with "{sequence_length}" substituted per length.
  // Empty for a mixer without settings (softmax).
  std::string settings_template;
  // 0 means no limit. Softmax attention's backward materializes the n x n
  // scores, so its case stops before it would exhaust memory.
  int max_sequence_length = 0;
  // When set, the performance test and the report hold the fitted time slope to it.
  std::optional<double> maximum_time_slope;
};

// The `scaling` section, read by mixbench_scaling.
struct ScalingBenchmarkConfig {
  std::vector<int> sequence_lengths;
  int batch_size = 1;
  int d_model = 0;
  int head_count = 0;
  int warmup_runs = 1;
  int timed_runs = 5;
  std::string output_directory;
  std::vector<ScalingCaseConfig> cases;
};

// The `gpu_profile` section, read by mixbench_gpu_profile (T4.3). The profile
// is one mixer layer's forward at one length; the mixer's own settings come from
// the `methods` section, as for every other app.
struct GpuProfileConfig {
  std::string mixer_name;
  int sequence_length = 0;
  int d_model = 0;
  int head_count = 0;
  std::string output_directory;
  std::string report_title;
};

// The `tokenize` section, read by mixbench_tokenize (Issue #5, T6.2). The app
// writes the token-block file that `data.tokens_path` names, so the file the
// tokenizer writes is the file training and evaluation read.
struct WikiTextTokenizeConfig {
  std::string vocabulary_path;   // GPT-2 vocab.json
  std::string merges_path;       // GPT-2 merges.txt
  // Train shards in order; their rows are concatenated before the join, as the
  // Hugging Face loader does. WikiText-2 has one file, WikiText-103 two
  // (YAML: train_parquet_path for one file, train_parquet_paths for a list).
  std::vector<std::string> train_parquet_paths;
  std::string validation_parquet_path;
  std::string test_parquet_path;
  int block_length = 0;
  // Optional pin: split name -> lower-case hex SHA-256 of its int32 blocks. A
  // split that misses its pin stops the run before anything is written.
  std::map<std::string, std::string> expected_sha256_by_split;
};

struct ExperimentConfig {
  // `methods:` children, as YAML text; each method parses its own (method_sections.hpp).
  MethodSections method_sections;
  ComputeConfig compute;
  std::optional<Gpt2SourceConfig> gpt2;
  std::optional<TokenDataConfig> token_data;
  std::optional<TrainingRunConfig> training;
  std::optional<EvaluationConfig> evaluation;
  std::optional<LeakageProbeConfig> leakage;
  std::optional<ScalingBenchmarkConfig> scaling;
  std::optional<GpuProfileConfig> gpu_profile;
  std::optional<WikiTextTokenizeConfig> tokenize;
  // #25 E0.4: the closeness probes, read by mixbench_probes (probe_config.hpp).
  std::optional<ProbeSuiteConfig> probes;
  // Issue #26: the `distillation` section, read by mixbench_distill.
  std::optional<DistillationConfig> distillation;
  // The `generation` section, read by mixbench_generate (generation_config.hpp).
  std::optional<GenerationConfig> generation;
};

// One CLI override passed as `--set key.path=value`, merged into the YAML
// document before full schema validation runs.
struct ConfigOverride {
  std::string key_path;
  std::string yaml_value;
};

// Throws std::invalid_argument for an unknown key, a missing required key, or a
// value outside the recipe (dropout outside [0, 1), a non-positive clip, ...).
ExperimentConfig parse_experiment_config(const std::string& yaml_text);
ExperimentConfig load_experiment_config(const std::filesystem::path& config_path);
ExperimentConfig load_experiment_config(const std::filesystem::path& config_path,
                                        const std::vector<ConfigOverride>& overrides);

mlx::core::Device device_of(const ExperimentConfig& experiment);
mlx::core::Dtype compute_dtype_of(const ExperimentConfig& experiment);

// Makes the compute section take effect for the whole process: the default
// device and the matmul precision. Apps call it once, before building a model.
void apply_compute_config(const ExperimentConfig& experiment);

const Gpt2SourceConfig& require_gpt2_source(const ExperimentConfig& experiment);
const TokenDataConfig& require_token_data(const ExperimentConfig& experiment);
const TrainingRunConfig& require_training_run(const ExperimentConfig& experiment);
const EvaluationConfig& require_evaluation(const ExperimentConfig& experiment);
const LeakageProbeConfig& require_leakage(const ExperimentConfig& experiment);
const ScalingBenchmarkConfig& require_scaling(const ExperimentConfig& experiment);
const GpuProfileConfig& require_gpu_profile(const ExperimentConfig& experiment);
const WikiTextTokenizeConfig& require_tokenize(const ExperimentConfig& experiment);
const ProbeSuiteConfig& require_probes(const ExperimentConfig& experiment);
const DistillationConfig& require_distillation(const ExperimentConfig& experiment);
const GenerationConfig& require_generation(const ExperimentConfig& experiment);

}  // namespace mixbench
