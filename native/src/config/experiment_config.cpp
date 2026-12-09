#include "mixbench/experiment_config.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "distillation_section.hpp"
#include "generation_section.hpp"
#include "probe_section.hpp"
#include "yaml_fields.hpp"


namespace mixbench {

namespace {

constexpr std::array<std::string_view, 13> kTopLevelKeys = {
    "compute", "gpt2",        "data",     "methods", "training",     "eval",      "leakage",
    "scaling", "gpu_profile", "tokenize", "probes",  "distillation", "generation"};

constexpr std::array<std::string_view, 3> kComputeKeys = {"device", "matmul_precision", "dtype"};
constexpr std::array<std::string_view, 2> kGpt2Keys = {"head_count", "weights_path"};
constexpr std::array<std::string_view, 1> kDataKeys = {"tokens_path"};
constexpr std::array<std::string_view, 22> kTrainingKeys = {
    "mixer",
    "cotraining",
    "resume",
    "micro_batch",
    "accumulation_steps",
    "max_epochs",
    "warmup_steps",
    "learning_rate_peak",
    "learning_rate_floor",
    "weight_decay",
    "gradient_clip_norm",
    "early_stop_patience",
    "wall_clock_budget_seconds",
    "save_every_steps",
    "log_every_steps",
    "seed",
    "checkpoint_directory",
    "run_name",
    "embedding_dropout",
    "residual_dropout",
    "attention_dropout",
    "learning_rate_groups"};
constexpr std::array<std::string_view, 4> kEvalKeys = {"mixer", "split", "micro_batch", "checkpoint_path"};
constexpr std::array<std::string_view, 8> kScalingKeys = {"sequence_lengths", "batch_size",  "d_model",
                                                          "head_count",       "warmup_runs", "timed_runs",
                                                          "output_directory", "cases"};
constexpr std::array<std::string_view, 5> kScalingCaseKeys = {"label", "mixer", "settings", "max_sequence_length",
                                                              "maximum_time_slope"};
constexpr std::array<std::string_view, 8> kTokenizeKeys = {
    "vocabulary_path",   "merges_path",  "train_parquet_path", "train_parquet_paths", "validation_parquet_path",
    "test_parquet_path", "block_length", "expected_sha256"};
constexpr std::array<std::string_view, 3> kSplitKeys = {"train", "validation", "test"};
constexpr std::array<std::string_view, 6> kLeakageKeys = {"mixer",          "split",          "block_count",
                                                          "split_position", "prefix_lengths", "checkpoint_path"};
constexpr std::array<std::string_view, 6> kGpuProfileKeys = {"mixer",      "sequence_length", "d_model",
                                                             "head_count", "output_directory", "report_title"};

template <std::size_t key_count>
void reject_unknown_keys(const YAML::Node& section, const std::string& section_name,
                         const std::array<std::string_view, key_count>& known_keys) {
  yaml_fields::reject_unknown_keys(section, section_name,
                                   std::vector<std::string_view>(known_keys.begin(), known_keys.end()));
}

YAML::Node require_mapping(const YAML::Node& document, const char* section_name) {
  const YAML::Node section = document[section_name];
  if (!section || !section.IsMap()) {
    throw std::invalid_argument(std::string("missing '") + section_name + "' mapping");
  }
  return section;
}

std::string scalar_text(const YAML::Node& key_node) {
  return key_node.IsScalar() ? key_node.Scalar() : "a list or map";
}

using yaml_fields::read_bool;
using yaml_fields::read_double;
using yaml_fields::read_int;
using yaml_fields::read_positive_int_list;
using yaml_fields::read_text;
using yaml_fields::require_key;

void require_positive(int number, const char* key_name) {
  if (number <= 0) {
    throw std::invalid_argument(std::string(key_name) + " must be positive, got " + std::to_string(number));
  }
}

void require_non_negative(int number, const char* key_name) {
  if (number < 0) {
    throw std::invalid_argument(std::string(key_name) + " must be >= 0, got " + std::to_string(number));
  }
}

float read_dropout(const YAML::Node& section, const char* key_name) {
  const double drop_probability = read_double(section, "training", key_name);
  if (!(drop_probability >= 0.0) || drop_probability >= 1.0) {
    throw std::invalid_argument(std::string(key_name) + " must be in [0, 1)");
  }
  return static_cast<float>(drop_probability);
}

// Only presence is checked here: the registry owns the list of mixers, and the
// shared loader must not need editing when a method is added.
std::string read_mixer_name(const YAML::Node& section, const char* section_name) {
  const std::string mixer_name = read_text(section, section_name, "mixer");
  if (mixer_name.empty()) {
    throw std::invalid_argument(std::string(section_name) + " mixer must name a registered mixer");
  }
  return mixer_name;
}

// Each `methods.<name>` mapping is kept as YAML text for its method to parse.
MethodSections read_method_sections(const YAML::Node& document) {
  return yaml_fields::read_method_sections(require_mapping(document, "methods"), "methods");
}

ComputeDeviceKind read_device(const YAML::Node& compute_section) {
  const std::string device_name = read_text(compute_section, "compute", "device");
  if (device_name == "cpu") {
    return ComputeDeviceKind::Cpu;
  }
  if (device_name == "gpu") {
    return ComputeDeviceKind::Gpu;
  }
  throw std::invalid_argument("compute device must be 'cpu' or 'gpu', got '" + device_name + "'");
}

MatmulPrecision read_matmul_precision(const YAML::Node& compute_section) {
  if (!compute_section["matmul_precision"]) {
    return MatmulPrecision::Float32;
  }
  const std::string precision_name = read_text(compute_section, "compute", "matmul_precision");
  if (precision_name == "float32") {
    return MatmulPrecision::Float32;
  }
  if (precision_name == "tf32") {
    return MatmulPrecision::TensorFloat32;
  }
  throw std::invalid_argument("compute matmul_precision must be 'float32' or 'tf32', got '" + precision_name + "'");
}

ComputeDtype read_compute_dtype(const YAML::Node& compute_section) {
  if (!compute_section["dtype"]) {
    return ComputeDtype::Float32;
  }
  const std::string dtype_name = read_text(compute_section, "compute", "dtype");
  if (dtype_name == "float32") {
    return ComputeDtype::Float32;
  }
  if (dtype_name == "bfloat16") {
    return ComputeDtype::Bfloat16;
  }
  throw std::invalid_argument("compute dtype must be 'float32' or 'bfloat16', got '" + dtype_name + "'");
}

YAML::Node parse_document(const std::string& yaml_text) {
  YAML::Node document;
  try {
    document = YAML::Load(yaml_text);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument(std::string("invalid YAML: ") + parse_error.what());
  }
  if (!document.IsMap()) {
    throw std::invalid_argument("the config must be a YAML mapping");
  }
  reject_unknown_keys(document, "top-level", kTopLevelKeys);
  return document;
}

void validate_training_ranges(const TrainingRunConfig& training) {
  require_positive(training.micro_batch, "micro_batch");
  require_positive(training.accumulation_steps, "accumulation_steps");
  require_positive(training.max_epochs, "max_epochs");
  require_non_negative(training.warmup_steps, "warmup_steps");
  require_positive(training.early_stop_patience, "early_stop_patience");
  require_positive(training.save_every_steps, "save_every_steps");
  require_positive(training.log_every_steps, "log_every_steps");
  require_non_negative(training.seed, "seed");
  if (!(training.learning_rate_peak > 0.0) || training.learning_rate_floor < 0.0 ||
      training.learning_rate_floor > training.learning_rate_peak) {
    throw std::invalid_argument("learning_rate_floor must be in [0, learning_rate_peak] and the peak must be positive");
  }
  if (!(training.weight_decay >= 0.0) || !(training.gradient_clip_norm > 0.0) ||
      !(training.wall_clock_budget_seconds > 0.0)) {
    throw std::invalid_argument("weight_decay must be >= 0, and clip norm and wall-clock budget must be positive");
  }
  if (training.checkpoint_directory.empty() || training.run_name.empty()) {
    throw std::invalid_argument("checkpoint_directory and run_name must be non-empty");
  }
}

TrainingRunConfig read_training(const YAML::Node& section) {
  reject_unknown_keys(section, "training", kTrainingKeys);
  TrainingRunConfig training;
  training.mixer_name = read_mixer_name(section, "training");
  training.cotraining = read_bool(section, "training", "cotraining");
  training.resume = read_bool(section, "training", "resume");
  training.micro_batch = read_int(section, "training", "micro_batch");
  training.accumulation_steps = read_int(section, "training", "accumulation_steps");
  training.max_epochs = read_int(section, "training", "max_epochs");
  training.warmup_steps = read_int(section, "training", "warmup_steps");
  training.learning_rate_peak = read_double(section, "training", "learning_rate_peak");
  training.learning_rate_floor = read_double(section, "training", "learning_rate_floor");
  training.weight_decay = read_double(section, "training", "weight_decay");
  training.gradient_clip_norm = read_double(section, "training", "gradient_clip_norm");
  training.early_stop_patience = read_int(section, "training", "early_stop_patience");
  training.wall_clock_budget_seconds = read_double(section, "training", "wall_clock_budget_seconds");
  training.save_every_steps = read_int(section, "training", "save_every_steps");
  training.log_every_steps = read_int(section, "training", "log_every_steps");
  training.seed = read_int(section, "training", "seed");
  training.checkpoint_directory = read_text(section, "training", "checkpoint_directory");
  training.run_name = read_text(section, "training", "run_name");
  training.embedding_dropout = read_dropout(section, "embedding_dropout");
  training.residual_dropout = read_dropout(section, "residual_dropout");
  training.attention_dropout = read_dropout(section, "attention_dropout");
  // Issue #26: without the key, the groups `cotraining` always implied. With
  // explicit groups, the groups alone say what trains, so `cotraining: true`
  // would be a second, silently ignored answer: it is refused instead.
  if (section["learning_rate_groups"] && training.cotraining) {
    throw std::invalid_argument(
        "training sets both cotraining: true and learning_rate_groups; the groups decide what trains, so set "
        "cotraining: false and add a group that selects the backbone (for example "
        "{name: backbone, select: [backbone], learning_rate_scale: 0.0333})");
  }
  training.learning_rate_groups = section["learning_rate_groups"]
                                      ? yaml_fields::read_scaled_learning_rate_groups(section["learning_rate_groups"])
                                      : default_scaled_learning_rate_groups(training.cotraining);
  validate_training_ranges(training);
  return training;
}

void require_known_split(const std::string& split_name, const char* section_name) {
  if (split_name != "train" && split_name != "validation" && split_name != "test") {
    throw std::invalid_argument(std::string(section_name) + " split must be train, validation, or test, got '" +
                                split_name + "'");
  }
}

EvaluationConfig read_evaluation(const YAML::Node& section) {
  reject_unknown_keys(section, "eval", kEvalKeys);
  EvaluationConfig evaluation;
  evaluation.mixer_name = read_mixer_name(section, "eval");
  evaluation.split = read_text(section, "eval", "split");
  evaluation.micro_batch = read_int(section, "eval", "micro_batch");
  evaluation.checkpoint_path = read_text(section, "eval", "checkpoint_path");
  require_positive(evaluation.micro_batch, "micro_batch");
  require_known_split(evaluation.split, "eval");
  return evaluation;
}

LeakageProbeConfig read_leakage(const YAML::Node& section) {
  reject_unknown_keys(section, "leakage", kLeakageKeys);
  LeakageProbeConfig leakage;
  leakage.mixer_name = read_mixer_name(section, "leakage");
  leakage.split = read_text(section, "leakage", "split");
  leakage.block_count = read_int(section, "leakage", "block_count");
  leakage.split_position = read_int(section, "leakage", "split_position");
  leakage.prefix_lengths = read_positive_int_list(section, "leakage", "prefix_lengths");
  leakage.checkpoint_path = read_text(section, "leakage", "checkpoint_path");
  require_known_split(leakage.split, "leakage");
  require_positive(leakage.block_count, "block_count");
  require_positive(leakage.split_position, "split_position");
  return leakage;
}

ScalingCaseConfig read_scaling_case(const YAML::Node& case_node) {
  if (!case_node.IsMap()) {
    throw std::invalid_argument("each scaling case must be a mapping");
  }
  reject_unknown_keys(case_node, "scaling case", kScalingCaseKeys);
  ScalingCaseConfig scaling_case;
  scaling_case.label = read_text(case_node, "scaling case", "label");
  scaling_case.mixer_name = read_mixer_name(case_node, "scaling case");
  if (scaling_case.label.empty()) {
    throw std::invalid_argument("a scaling case needs a non-empty label");
  }
  if (case_node["settings"]) {
    if (!case_node["settings"].IsMap()) {
      throw std::invalid_argument("scaling case settings must be a mapping");
    }
    scaling_case.settings_template = YAML::Dump(case_node["settings"]);
  }
  if (case_node["max_sequence_length"]) {
    scaling_case.max_sequence_length = read_int(case_node, "scaling case", "max_sequence_length");
    require_positive(scaling_case.max_sequence_length, "max_sequence_length");
  }
  if (case_node["maximum_time_slope"]) {
    scaling_case.maximum_time_slope = read_double(case_node, "scaling case", "maximum_time_slope");
    if (!(*scaling_case.maximum_time_slope > 0.0)) {
      throw std::invalid_argument("maximum_time_slope must be positive");
    }
  }
  return scaling_case;
}

ScalingBenchmarkConfig read_scaling(const YAML::Node& section) {
  reject_unknown_keys(section, "scaling", kScalingKeys);
  ScalingBenchmarkConfig benchmark;
  benchmark.sequence_lengths = read_positive_int_list(section, "scaling", "sequence_lengths");
  benchmark.batch_size = read_int(section, "scaling", "batch_size");
  benchmark.d_model = read_int(section, "scaling", "d_model");
  benchmark.head_count = read_int(section, "scaling", "head_count");
  benchmark.warmup_runs = read_int(section, "scaling", "warmup_runs");
  benchmark.timed_runs = read_int(section, "scaling", "timed_runs");
  benchmark.output_directory = read_text(section, "scaling", "output_directory");
  require_positive(benchmark.batch_size, "batch_size");
  require_positive(benchmark.d_model, "d_model");
  require_positive(benchmark.head_count, "head_count");
  require_non_negative(benchmark.warmup_runs, "warmup_runs");
  require_positive(benchmark.timed_runs, "timed_runs");
  if (benchmark.d_model % benchmark.head_count != 0 || benchmark.output_directory.empty()) {
    throw std::invalid_argument("scaling head_count must divide d_model and output_directory must be non-empty");
  }
  const YAML::Node cases_node = require_key(section, "scaling", "cases");
  if (!cases_node.IsSequence() || cases_node.size() == 0) {
    throw std::invalid_argument("scaling cases must be a non-empty list");
  }
  for (const YAML::Node& case_node : cases_node) {
    benchmark.cases.push_back(read_scaling_case(case_node));
  }
  return benchmark;
}

GpuProfileConfig read_gpu_profile(const YAML::Node& section) {
  reject_unknown_keys(section, "gpu_profile", kGpuProfileKeys);
  GpuProfileConfig profile;
  profile.mixer_name = read_mixer_name(section, "gpu_profile");
  profile.sequence_length = read_int(section, "gpu_profile", "sequence_length");
  profile.d_model = read_int(section, "gpu_profile", "d_model");
  profile.head_count = read_int(section, "gpu_profile", "head_count");
  profile.output_directory = read_text(section, "gpu_profile", "output_directory");
  profile.report_title = read_text(section, "gpu_profile", "report_title");
  require_positive(profile.sequence_length, "sequence_length");
  require_positive(profile.d_model, "d_model");
  require_positive(profile.head_count, "head_count");
  if (profile.d_model % profile.head_count != 0 || profile.output_directory.empty()) {
    throw std::invalid_argument("gpu_profile head_count must divide d_model and output_directory must be non-empty");
  }
  return profile;
}

std::string read_non_empty_text(const YAML::Node& section, const char* section_name, const char* key_name) {
  std::string text = read_text(section, section_name, key_name);
  if (text.empty()) {
    throw std::invalid_argument(std::string(section_name) + " key '" + key_name + "' must be non-empty");
  }
  return text;
}

bool is_sha256_hex(const std::string& digest_text) {
  if (digest_text.size() != 64) {
    return false;
  }
  for (const char digest_character : digest_text) {
    const bool is_lower_hex =
        (digest_character >= '0' && digest_character <= '9') || (digest_character >= 'a' && digest_character <= 'f');
    if (!is_lower_hex) {
      return false;
    }
  }
  return true;
}

std::map<std::string, std::string> read_expected_sha256(const YAML::Node& section) {
  std::map<std::string, std::string> expected_sha256_by_split;
  if (!section["expected_sha256"]) {
    return expected_sha256_by_split;
  }
  const YAML::Node digests_node = section["expected_sha256"];
  if (!digests_node.IsMap()) {
    throw std::invalid_argument("tokenize expected_sha256 must map split names to digests");
  }
  reject_unknown_keys(digests_node, "tokenize expected_sha256", kSplitKeys);
  for (const auto& split_and_digest : digests_node) {
    const std::string split_name = split_and_digest.first.Scalar();
    const std::string digest_text = scalar_text(split_and_digest.second);
    if (!is_sha256_hex(digest_text)) {
      throw std::invalid_argument("tokenize expected_sha256 for " + split_name +
                                  " must be 64 lower-case hex digits, got '" + digest_text + "'");
    }
    expected_sha256_by_split.emplace(split_name, digest_text);
  }
  return expected_sha256_by_split;
}

// One train file, or an ordered list of shards (WikiText-103 ships two); never both.
std::vector<std::string> read_train_parquet_paths(const YAML::Node& section) {
  const bool has_single_path = static_cast<bool>(section["train_parquet_path"]);
  const bool has_shard_paths = static_cast<bool>(section["train_parquet_paths"]);
  if (has_single_path == has_shard_paths) {
    throw std::invalid_argument("tokenize needs exactly one of train_parquet_path and train_parquet_paths");
  }
  if (has_single_path) {
    return {read_non_empty_text(section, "tokenize", "train_parquet_path")};
  }
  return yaml_fields::read_text_list(section, "tokenize", "train_parquet_paths");
}

WikiTextTokenizeConfig read_tokenize(const YAML::Node& section) {
  reject_unknown_keys(section, "tokenize", kTokenizeKeys);
  WikiTextTokenizeConfig tokenize;
  tokenize.vocabulary_path = read_non_empty_text(section, "tokenize", "vocabulary_path");
  tokenize.merges_path = read_non_empty_text(section, "tokenize", "merges_path");
  tokenize.train_parquet_paths = read_train_parquet_paths(section);
  tokenize.validation_parquet_path = read_non_empty_text(section, "tokenize", "validation_parquet_path");
  tokenize.test_parquet_path = read_non_empty_text(section, "tokenize", "test_parquet_path");
  tokenize.block_length = read_int(section, "tokenize", "block_length");
  require_positive(tokenize.block_length, "block_length");
  tokenize.expected_sha256_by_split = read_expected_sha256(section);
  return tokenize;
}

template <typename section_type>
const section_type& require_section(const std::optional<section_type>& section, const char* section_name) {
  if (!section) {
    throw std::invalid_argument(std::string("config is missing the ") + section_name + " section");
  }
  return *section;
}

YAML::Node load_raw_yaml_file(const std::filesystem::path& config_path) {
  std::ifstream config_stream(config_path);
  if (!std::filesystem::is_regular_file(config_path) || !config_stream) {
    throw std::runtime_error("cannot read config file: " + config_path.string());
  }
  std::ostringstream config_text;
  config_text << config_stream.rdbuf();
  try {
    const YAML::Node document = YAML::Load(config_text.str());
    if (!document || !document.IsMap()) {
      throw std::invalid_argument("experiment config must be a YAML mapping: " + config_path.string());
    }
    return document;
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument("invalid experiment YAML in " + config_path.string() + ": " + parse_error.what());
  }
}

YAML::Node deep_merge_yaml(const YAML::Node& base, const YAML::Node& overlay) {
  if (!base.IsMap() || !overlay.IsMap()) {
    return YAML::Clone(overlay);
  }
  YAML::Node merged = YAML::Clone(base);
  for (const auto& entry : overlay) {
    if (!entry.first.IsScalar()) {
      throw std::invalid_argument("YAML mapping keys must be plain scalar names");
    }
    const std::string key = entry.first.Scalar();
    if (merged[key] && merged[key].IsMap() && entry.second.IsMap()) {
      merged[key] = deep_merge_yaml(merged[key], entry.second);
    } else {
      merged[key] = YAML::Clone(entry.second);
    }
  }
  return merged;
}

// Resolves optional `extends: <path.yaml>` inheritance (resolved relative to the child file's
// directory when relative) with cycle detection.
YAML::Node load_merged_yaml_file(const std::filesystem::path& config_path,
                                 std::set<std::filesystem::path>& active_paths) {
  const std::filesystem::path canonical = std::filesystem::weakly_canonical(config_path);
  if (!active_paths.insert(canonical).second) {
    throw std::invalid_argument("cyclic config extends detected at " + config_path.string());
  }
  YAML::Node document = load_raw_yaml_file(config_path);
  if (const YAML::Node extends_node = document["extends"]) {
    if (!extends_node.IsScalar() || extends_node.Scalar().empty()) {
      throw std::invalid_argument("extends must be a non-empty config file path in " + config_path.string());
    }
    const std::filesystem::path parent_path = config_path.parent_path() / extends_node.Scalar();
    YAML::Node parent_document = load_merged_yaml_file(parent_path, active_paths);
    document.remove("extends");
    document = deep_merge_yaml(parent_document, document);
  }
  active_paths.erase(canonical);
  return document;
}

std::vector<std::string> split_override_key_path(const std::string& key_path) {
  if (key_path.empty()) {
    throw std::invalid_argument("--set key path must be non-empty");
  }
  std::vector<std::string> segments;
  std::size_t segment_start = 0;
  while (true) {
    const std::size_t dot_position = key_path.find('.', segment_start);
    const std::string segment = dot_position == std::string::npos
                                    ? key_path.substr(segment_start)
                                    : key_path.substr(segment_start, dot_position - segment_start);
    if (segment.empty()) {
      throw std::invalid_argument("invalid --set key path '" + key_path + "'");
    }
    segments.push_back(segment);
    if (dot_position == std::string::npos) {
      break;
    }
    segment_start = dot_position + 1;
  }
  return segments;
}

std::size_t parse_sequence_index(const std::string& segment, std::size_t sequence_size, const std::string& key_path) {
  const bool all_ascii_digits =
      !segment.empty() && std::all_of(segment.begin(), segment.end(),
                                      [](unsigned char character) { return character >= '0' && character <= '9'; });
  if (!all_ascii_digits) {
    throw std::invalid_argument("expected non-negative sequence index for '" + segment + "' in --set '" + key_path +
                                "'");
  }
  std::size_t element_index = 0;
  try {
    element_index = static_cast<std::size_t>(std::stoull(segment));
  } catch (const std::exception&) {
    throw std::invalid_argument("sequence index '" + segment + "' out of range [0, " + std::to_string(sequence_size) +
                                ") in --set '" + key_path + "'");
  }
  if (element_index >= sequence_size) {
    throw std::invalid_argument("sequence index '" + segment + "' out of range [0, " + std::to_string(sequence_size) +
                                ") in --set '" + key_path + "'");
  }
  return element_index;
}

void apply_config_override(YAML::Node& document, const ConfigOverride& override_spec) {
  const std::vector<std::string> segments = split_override_key_path(override_spec.key_path);
  YAML::Node parsed_value;
  try {
    parsed_value = YAML::Load(override_spec.yaml_value);
  } catch (const YAML::Exception& parse_error) {
    throw std::invalid_argument("invalid YAML value in --set '" + override_spec.key_path + "': " + parse_error.what());
  }
  if (!parsed_value || parsed_value.IsNull()) {
    throw std::invalid_argument("--set value for '" + override_spec.key_path + "' must not be null or blank");
  }
  YAML::Node current_node = document;
  for (std::size_t segment_index = 0; segment_index + 1 < segments.size(); ++segment_index) {
    const std::string& segment = segments[segment_index];
    if (current_node.IsSequence()) {
      const std::size_t element_index = parse_sequence_index(segment, current_node.size(), override_spec.key_path);
      current_node.reset(current_node[element_index]);
      if (!current_node.IsMap() && !current_node.IsSequence()) {
        throw std::invalid_argument("cannot traverse through scalar sequence element '" + segment + "' in --set '" +
                                    override_spec.key_path + "'");
      }
      continue;
    }
    if (!current_node[segment] || current_node[segment].IsNull()) {
      current_node[segment] = YAML::Node(YAML::NodeType::Map);
    } else if (!current_node[segment].IsMap() && !current_node[segment].IsSequence()) {
      throw std::invalid_argument("cannot traverse through scalar key '" + segment + "' in --set '" +
                                  override_spec.key_path + "'");
    }
    current_node.reset(current_node[segment]);
  }
  if (current_node.IsSequence()) {
    const std::size_t element_index = parse_sequence_index(segments.back(), current_node.size(), override_spec.key_path);
    current_node[element_index] = parsed_value;
  } else {
    current_node[segments.back()] = parsed_value;
  }
}

ExperimentConfig parse_experiment_document(const YAML::Node& document) {
  reject_unknown_keys(document, "experiment config", kTopLevelKeys);
  ExperimentConfig experiment;
  if (document["compute"]) {
    const YAML::Node compute_section = require_mapping(document, "compute");
    reject_unknown_keys(compute_section, "compute", kComputeKeys);
    experiment.compute.device = read_device(compute_section);
    experiment.compute.matmul_precision = read_matmul_precision(compute_section);
    experiment.compute.dtype = read_compute_dtype(compute_section);
  }
  if (document["gpt2"]) {
    const YAML::Node gpt2_section = require_mapping(document, "gpt2");
    reject_unknown_keys(gpt2_section, "gpt2", kGpt2Keys);
    Gpt2SourceConfig gpt2_source;
    gpt2_source.head_count = read_int(gpt2_section, "gpt2", "head_count");
    gpt2_source.weights_path = read_text(gpt2_section, "gpt2", "weights_path");
    require_positive(gpt2_source.head_count, "head_count");
    if (gpt2_source.weights_path.empty()) {
      throw std::invalid_argument("gpt2 weights_path must be non-empty");
    }
    experiment.gpt2 = gpt2_source;
  }
  if (document["data"]) {
    const YAML::Node data_section = require_mapping(document, "data");
    reject_unknown_keys(data_section, "data", kDataKeys);
    TokenDataConfig token_data;
    token_data.tokens_path = read_text(data_section, "data", "tokens_path");
    if (token_data.tokens_path.empty()) {
      throw std::invalid_argument("data tokens_path must be non-empty");
    }
    experiment.token_data = token_data;
  }
  if (document["methods"]) {
    experiment.method_sections = read_method_sections(document);
  }
  if (document["training"]) {
    experiment.training = read_training(require_mapping(document, "training"));
  }
  if (document["eval"]) {
    experiment.evaluation = read_evaluation(require_mapping(document, "eval"));
  }
  if (document["leakage"]) {
    experiment.leakage = read_leakage(require_mapping(document, "leakage"));
  }
  if (document["scaling"]) {
    experiment.scaling = read_scaling(require_mapping(document, "scaling"));
  }
  if (document["gpu_profile"]) {
    experiment.gpu_profile = read_gpu_profile(require_mapping(document, "gpu_profile"));
  }
  if (document["tokenize"]) {
    experiment.tokenize = read_tokenize(require_mapping(document, "tokenize"));
  }
  if (document["probes"]) {
    experiment.probes = read_probe_suite_section(require_mapping(document, "probes"));
  }
  // Issue #26: the section's own reader lives in distillation_section.cpp.
  if (document["distillation"]) {
    experiment.distillation = read_distillation_section(require_mapping(document, "distillation"));
  }
  // The text-generation comparison; its reader lives in generation_section.cpp.
  if (document["generation"]) {
    experiment.generation = read_generation_section(require_mapping(document, "generation"));
  }
  return experiment;
}

}  // namespace

ExperimentConfig parse_experiment_config(const std::string& yaml_text) {
  return parse_experiment_document(parse_document(yaml_text));
}

ExperimentConfig load_experiment_config(const std::filesystem::path& config_path) {
  return load_experiment_config(config_path, {});
}

ExperimentConfig load_experiment_config(const std::filesystem::path& config_path,
                                        const std::vector<ConfigOverride>& overrides) {
  std::set<std::filesystem::path> active_paths;
  YAML::Node document = load_merged_yaml_file(config_path, active_paths);
  for (const ConfigOverride& override_spec : overrides) {
    apply_config_override(document, override_spec);
  }
  return parse_experiment_document(document);
}

mlx::core::Device device_of(const ExperimentConfig& experiment) {
  if (experiment.compute.device == ComputeDeviceKind::Gpu) {
    return mlx::core::Device::gpu;
  }
  return mlx::core::Device::cpu;
}

mlx::core::Dtype compute_dtype_of(const ExperimentConfig& experiment) {
  return experiment.compute.dtype == ComputeDtype::Bfloat16 ? mlx::core::bfloat16 : mlx::core::float32;
}

void apply_compute_config(const ExperimentConfig& experiment) {
  mlx::core::set_default_device(device_of(experiment));
  apply_matmul_precision(experiment.compute.matmul_precision);
}

const Gpt2SourceConfig& require_gpt2_source(const ExperimentConfig& experiment) {
  return require_section(experiment.gpt2, "gpt2");
}

const TokenDataConfig& require_token_data(const ExperimentConfig& experiment) {
  return require_section(experiment.token_data, "data");
}

const TrainingRunConfig& require_training_run(const ExperimentConfig& experiment) {
  return require_section(experiment.training, "training");
}

const ScalingBenchmarkConfig& require_scaling(const ExperimentConfig& experiment) {
  return require_section(experiment.scaling, "scaling");
}

const GpuProfileConfig& require_gpu_profile(const ExperimentConfig& experiment) {
  return require_section(experiment.gpu_profile, "gpu_profile");
}

const WikiTextTokenizeConfig& require_tokenize(const ExperimentConfig& experiment) {
  return require_section(experiment.tokenize, "tokenize");
}

const ProbeSuiteConfig& require_probes(const ExperimentConfig& experiment) {
  return require_section(experiment.probes, "probes");
}

const DistillationConfig& require_distillation(const ExperimentConfig& experiment) {
  return require_section(experiment.distillation, "distillation");
}

const GenerationConfig& require_generation(const ExperimentConfig& experiment) {
  return require_section(experiment.generation, "generation");
}

const LeakageProbeConfig& require_leakage(const ExperimentConfig& experiment) {
  return require_section(experiment.leakage, "leakage");
}

const EvaluationConfig& require_evaluation(const ExperimentConfig& experiment) {
  return require_section(experiment.evaluation, "eval");
}

}  // namespace mixbench
