#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "mlx_test_support.hpp"
#include "scoped_temp_path.hpp"
#include "mixbench/checkpoint.hpp"
#include "mixbench/distillation_runner.hpp"
#include "mixbench/experiment_config.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

// The whole protocol on a two-layer GPT-2 on the CPU: 16 train blocks of 8
// tokens, micro-batch 2 with accumulation 2, so a step is 32 tokens.
constexpr int kTrainBlockCount = 16;

support::TinyGpt2Shape two_layer_shape() {
  support::TinyGpt2Shape shape;
  shape.layer_count = 2;
  return shape;
}

void write_tiny_inputs(const std::filesystem::path& run_directory) {
  const support::TinyGpt2Shape shape = two_layer_shape();
  const mx::Device cpu = mx::Device::cpu;
  std::unordered_map<std::string, mx::array> weights;
  for (const auto& [weight_name, weight] : support::make_tiny_hugging_face_weights(shape, 51, cpu)) {
    weights.emplace(weight_name, mx::contiguous(weight));
  }
  mx::save_safetensors((run_directory / "weights.safetensors").string(), weights);
  const std::unordered_map<std::string, mx::array> token_splits = {
      {"train", support::tiny_token_batch(kTrainBlockCount, shape.context_length, shape.vocabulary_size, 61, cpu)},
      {"validation", support::tiny_token_batch(4, shape.context_length, shape.vocabulary_size, 62, cpu)},
      {"test", support::tiny_token_batch(2, shape.context_length, shape.vocabulary_size, 63, cpu)}};
  mx::save_safetensors((run_directory / "tokens.safetensors").string(), token_splits);
}

struct TinyDistillationRecipe {
  std::string stages_yaml;
  std::string student_extra_yaml;
  bool resume = false;
  int stop_after_steps = 0;
  int save_every_steps = 1;
  double wall_clock_budget_seconds = 600.0;
  int micro_batch = 2;
  int accumulation_steps = 2;
  int seed = 5;
  std::string run_name = "tiny";
  std::string student_mixer = "softmax";
  std::string methods_yaml;  // the `methods` section, empty for none
  std::string distillation_extra_yaml;
  std::string device = "cpu";
  std::string compute_dtype = "float32";
};

std::string tiny_distillation_yaml(const std::filesystem::path& run_directory, const TinyDistillationRecipe& recipe) {
  std::ostringstream yaml_text;
  yaml_text << "compute:\n  device: " << recipe.device << "\n  dtype: " << recipe.compute_dtype << "\n"
            << "gpt2:\n  head_count: 2\n  weights_path: " << (run_directory / "weights.safetensors").string() << "\n"
            << "data:\n  tokens_path: " << (run_directory / "tokens.safetensors").string() << "\n"
            << recipe.methods_yaml << "distillation:\n  student:\n    mixer: " << recipe.student_mixer << "\n"
            << recipe.student_extra_yaml
            << "  micro_batch: " << recipe.micro_batch << "\n  accumulation_steps: " << recipe.accumulation_steps
            << "\n  seed: " << recipe.seed << "\n"
            << "  resume: " << (recipe.resume ? "true" : "false") << "\n"
            << "  checkpoint_directory: " << (run_directory / "checkpoints").string() << "\n"
            << "  run_name: " << recipe.run_name << "\n  save_every_steps: " << recipe.save_every_steps << "\n"
            << "  wall_clock_budget_seconds: " << recipe.wall_clock_budget_seconds
            << "\n  stop_after_steps: " << recipe.stop_after_steps << "\n"
            << recipe.distillation_extra_yaml
            << "  stages:\n" << recipe.stages_yaml;
  return yaml_text.str();
}

mixbench::DistillationReport distill_tiny(const std::filesystem::path& run_directory,
                                          const TinyDistillationRecipe& recipe, std::ostringstream& output) {
  return mixbench::run_distillation(mixbench::parse_experiment_config(tiny_distillation_yaml(run_directory, recipe)),
                                    output);
}

std::string layer_matching_stage(const std::string& stage_name, const std::string& comparison_point, int steps,
                                 double learning_rate) {
  return "    - name: " + stage_name + "\n      enabled: true\n      objective: layer_output_matching\n" +
         "      comparison_point: " + comparison_point + "\n      budget_steps: " + std::to_string(steps) +
         "\n      weight_decay: 0.0\n      gradient_clip_norm: 1.0\n      log_every_steps: 5\n" +
         "      learning_rate_groups:\n        - {name: mixer, select: [mixer], peak: " +
         std::to_string(learning_rate) + ", floor: " + std::to_string(learning_rate / 100.0) + "}\n";
}

std::string whole_model_stage(const std::string& stage_name, const std::string& objective, int steps, bool enabled,
                              const std::string& extra_yaml = "") {
  return "    - name: " + stage_name + "\n      enabled: " + (enabled ? "true" : "false") + "\n      objective: " +
         objective + "\n      budget_steps: " + std::to_string(steps) +
         "\n      weight_decay: 0.0\n      gradient_clip_norm: 1.0\n      log_every_steps: 1\n" + extra_yaml +
         "      learning_rate_groups:\n        - {name: mixer, select: [mixer], peak: 1.0e-4, floor: 1.0e-5}\n" +
         "        - {name: backbone, select: [backbone], peak: 1.0e-5, floor: 1.0e-5}\n";
}

const mixbench::DistillationStageReport& stage_report(const mixbench::DistillationReport& report,
                                                      std::string_view stage_name) {
  for (const mixbench::DistillationStageReport& stage : report.stages) {
    if (stage.name == stage_name) {
      return stage;
    }
  }
  throw std::invalid_argument("no stage " + std::string(stage_name) + " in the report");
}

void expect_same_student(const std::filesystem::path& expected_file, const std::filesystem::path& actual_file) {
  const mixbench::TrainingCheckpoint expected = mixbench::load_training_checkpoint(expected_file);
  const mixbench::TrainingCheckpoint actual = mixbench::load_training_checkpoint(actual_file);
  ASSERT_EQ(actual.parameters.size(), expected.parameters.size());
  for (const auto& [parameter_name, parameter] : expected.parameters) {
    EXPECT_EQ(support::to_host_floats(actual.parameters.at(parameter_name)), support::to_host_floats(parameter))
        << parameter_name;
  }
}

// The latest checkpoint carries the optimizer too: a resume that restored the
// parameters but drifted the Adam moments would pass a parameter-only check
// for a step or two and then diverge.
void expect_same_moments(const std::filesystem::path& expected_file, const std::filesystem::path& actual_file) {
  const mixbench::TrainingCheckpoint expected = mixbench::load_training_checkpoint(expected_file);
  const mixbench::TrainingCheckpoint actual = mixbench::load_training_checkpoint(actual_file);
  EXPECT_EQ(actual.completed_steps, expected.completed_steps);
  ASSERT_FALSE(expected.moments.by_name.empty());
  ASSERT_EQ(actual.moments.by_name.size(), expected.moments.by_name.size());
  for (const auto& [parameter_name, moment] : expected.moments.by_name) {
    const mixbench::AdamMoment& actual_moment = actual.moments.by_name.at(parameter_name);
    EXPECT_EQ(support::to_host_floats(actual_moment.first_moment), support::to_host_floats(moment.first_moment))
        << parameter_name;
    EXPECT_EQ(support::to_host_floats(actual_moment.second_moment), support::to_host_floats(moment.second_moment))
        << parameter_name;
  }
}

std::filesystem::path latest_checkpoint_of(const std::filesystem::path& run_directory) {
  return run_directory / "checkpoints" / "tiny.latest.safetensors";
}

void expect_resume_rejected(const std::filesystem::path& run_directory, const TinyDistillationRecipe& recipe,
                            const std::string& expected_fragment) {
  std::ostringstream output;
  try {
    distill_tiny(run_directory, recipe, output);
    FAIL() << "expected the resume to be refused mentioning '" << expected_fragment << "'";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find(expected_fragment), std::string::npos) << error.what();
  }
}

// Every "tok/s <number>" field of the step log lines, in order.
std::vector<double> logged_tokens_per_second(const std::string& log_text) {
  const std::string field_label = " tok/s ";
  std::vector<double> rates;
  for (std::size_t label_at = log_text.find(field_label); label_at != std::string::npos;
       label_at = log_text.find(field_label, label_at + field_label.size())) {
    std::istringstream rate_text(log_text.substr(label_at + field_label.size(), 32));
    double tokens_per_second = std::nan("");
    rate_text >> tokens_per_second;
    rates.push_back(tokens_per_second);
  }
  return rates;
}

}  // namespace

// The #26 wiring check: a student that is an exact softmax transplant of its own
// teacher must stay on it. Any wiring fault (dropout left on, the teacher in
// training mode, a mismatched input, a wrong comparison point) shows up as a loss.
TEST(Distillation, should_keep_an_exact_transplanted_softmax_student_on_its_teacher_for_20_steps_per_stage) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_wiring");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.save_every_steps = 20;
  recipe.stages_yaml = layer_matching_stage("A_heads", "before_output_projection", 20, 1e-3) +
                       layer_matching_stage("A_output", "after_output_projection", 20, 1e-3) +
                       whole_model_stage("B", "logit_kl", 20, true);
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  EXPECT_EQ(report.stop_reason, "completed");
  EXPECT_EQ(report.completed_steps, 60);
  for (const char* stage_name : {"A_heads", "A_output", "B"}) {
    const mixbench::DistillationStageReport& stage = stage_report(report, stage_name);
    EXPECT_EQ(stage.completed_steps, 20) << stage_name;
    EXPECT_LE(stage.max_loss, 1e-6) << stage_name;
    EXPECT_LE(stage.last_validation_kl, 1e-6) << stage_name;
  }
}

TEST(Distillation, should_lower_stage_a_relative_error_for_a_reinitialized_student) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_relearn");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.save_every_steps = 120;
  recipe.student_extra_yaml = "    reinitialize_mixer_std: 0.02\n";
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 120, 3e-2);
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  const mixbench::DistillationStageReport& stage = stage_report(report, "A");
  EXPECT_GT(stage.first_loss, 1.0) << "a re-drawn mixer starts far from its teacher";
  EXPECT_LT(stage.last_loss, 0.5 * stage.first_loss);
}

// Issue #4: with output_calibration on, a fresh Caracal student starts stage A
// at relative error <= 1 per layer (first_loss sums the two layers), and a
// resumed run does not refit the tensors it restores.
TEST(Distillation, should_calibrate_a_fresh_caracal_student_once_and_not_on_resume) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_caracal_calibration");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.student_mixer = "caracal";
  recipe.methods_yaml = "methods:\n  caracal:\n    output_calibration: least_squares\n";
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 4, 1e-3);
  recipe.stop_after_steps = 2;
  std::ostringstream first_output;
  const mixbench::DistillationReport first_part = distill_tiny(run_directory.path(), recipe, first_output);
  EXPECT_NE(first_output.str().find("calibrated the student's mixers against the teacher on 2 training blocks"),
            std::string::npos)
      << first_output.str();
  EXPECT_LE(stage_report(first_part, "A").first_loss, 2.0);
  recipe.resume = true;
  std::ostringstream resumed_output;
  EXPECT_EQ(distill_tiny(run_directory.path(), recipe, resumed_output).completed_steps, 4);
  EXPECT_EQ(resumed_output.str().find("calibrated"), std::string::npos) << resumed_output.str();
}

TEST(Distillation, should_not_calibrate_a_caracal_student_by_default) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_caracal_uncalibrated");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.student_mixer = "caracal";
  recipe.methods_yaml = "methods:\n  caracal: {}\n";
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 1, 1e-3);
  std::ostringstream output;
  EXPECT_EQ(distill_tiny(run_directory.path(), recipe, output).completed_steps, 1);
  EXPECT_EQ(output.str().find("calibrated"), std::string::npos) << output.str();
}

TEST(Distillation, should_run_only_the_enabled_stages_in_order) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_enable");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 4, 1e-3) +
                       whole_model_stage("B", "logit_kl", 3, true) + whole_model_stage("C", "cross_entropy", 2, true);
  recipe.stages_yaml.replace(recipe.stages_yaml.find("enabled: true"), 13, "enabled: false");
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  ASSERT_EQ(report.stages.size(), 2u);
  EXPECT_EQ(report.stages[0].name, "B");
  EXPECT_EQ(report.stages[1].name, "C");
  EXPECT_EQ(report.completed_steps, 5);
  EXPECT_FALSE(std::filesystem::exists(run_directory.path() / "checkpoints" / "tiny.stage-A.safetensors"));
  EXPECT_TRUE(std::filesystem::exists(run_directory.path() / "checkpoints" / "tiny.stage-C.safetensors"));
}

// Interrupted twice, in the middle of stage A and in the middle of stage B (which
// has dropout, so the per-step key matters), the run must end bit-identical to
// an uninterrupted one.
TEST(Distillation, should_resume_in_the_middle_of_a_stage_bit_identically) {
  const support::ScopedTempDirectory straight_directory("mixbench_distill_straight");
  const support::ScopedTempDirectory resumed_directory("mixbench_distill_resumed");
  write_tiny_inputs(straight_directory.path());
  write_tiny_inputs(resumed_directory.path());
  TinyDistillationRecipe recipe;
  recipe.save_every_steps = 2;
  recipe.stages_yaml = layer_matching_stage("A", "before_output_projection", 3, 1e-2) +
                       whole_model_stage("B", "logit_kl", 4, true, "      residual_dropout: 0.1\n");
  std::ostringstream output;
  ASSERT_EQ(distill_tiny(straight_directory.path(), recipe, output).completed_steps, 7);
  recipe.stop_after_steps = 2;
  ASSERT_EQ(distill_tiny(resumed_directory.path(), recipe, output).stop_reason, "stop_after_steps");
  recipe.resume = true;
  recipe.stop_after_steps = 3;
  ASSERT_EQ(distill_tiny(resumed_directory.path(), recipe, output).completed_steps, 5);
  recipe.stop_after_steps = 0;
  const mixbench::DistillationReport finished = distill_tiny(resumed_directory.path(), recipe, output);
  EXPECT_EQ(finished.stop_reason, "completed");
  EXPECT_EQ(finished.completed_steps, 7);
  expect_same_student(straight_directory.path() / "checkpoints" / "tiny.stage-B.safetensors",
                      resumed_directory.path() / "checkpoints" / "tiny.stage-B.safetensors");
  expect_same_moments(latest_checkpoint_of(straight_directory.path()), latest_checkpoint_of(resumed_directory.path()));
}

// Stopped exactly at the end of stage A, the resume takes the stage-boundary
// branch: no moments carry over and stage B starts its optimizer fresh.
TEST(Distillation, should_resume_at_a_stage_boundary_bit_identically_with_fresh_moments) {
  const support::ScopedTempDirectory straight_directory("mixbench_distill_boundary_straight");
  const support::ScopedTempDirectory resumed_directory("mixbench_distill_boundary_resumed");
  write_tiny_inputs(straight_directory.path());
  write_tiny_inputs(resumed_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = layer_matching_stage("A", "before_output_projection", 3, 1e-2) +
                       whole_model_stage("B", "logit_kl", 3, true, "      residual_dropout: 0.1\n");
  std::ostringstream output;
  ASSERT_EQ(distill_tiny(straight_directory.path(), recipe, output).completed_steps, 6);
  recipe.stop_after_steps = 3;
  ASSERT_EQ(distill_tiny(resumed_directory.path(), recipe, output).completed_steps, 3);
  recipe.resume = true;
  recipe.stop_after_steps = 0;
  std::ostringstream resumed_output;
  const mixbench::DistillationReport finished = distill_tiny(resumed_directory.path(), recipe, resumed_output);
  EXPECT_EQ(finished.completed_steps, 6);
  ASSERT_EQ(finished.stages.size(), 1u) << "only stage B runs after the boundary";
  EXPECT_NE(resumed_output.str().find("stage B (logit_kl) steps 3, 32 tokens per step, starting at step 0"),
            std::string::npos);
  expect_same_student(straight_directory.path() / "checkpoints" / "tiny.stage-B.safetensors",
                      resumed_directory.path() / "checkpoints" / "tiny.stage-B.safetensors");
  expect_same_moments(latest_checkpoint_of(straight_directory.path()), latest_checkpoint_of(resumed_directory.path()));
}

// Before the fix, a stop landing right after a stage's last step drained the
// already-drained stage meter and overwrote the closed stage's rate with 0.
TEST(Distillation, should_keep_a_finished_stage_tokens_per_second_when_the_stop_lands_on_its_last_step) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_stop_at_boundary");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 2, 1e-3) +
                       whole_model_stage("B", "logit_kl", 2, true);
  recipe.stop_after_steps = 2;
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  EXPECT_EQ(report.stop_reason, "stop_after_steps");
  ASSERT_EQ(report.stages.size(), 1u);
  EXPECT_GT(stage_report(report, "A").tokens_per_second, 0.0);
  EXPECT_EQ(output.str().find("saved tiny.latest.safetensors at global step"), std::string::npos)
      << "the stage end already saved the latest checkpoint";
}

TEST(Distillation, should_record_a_stopped_stage_tokens_per_second_in_the_middle_of_a_stage) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_stop_mid_stage");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 3, 1e-3);
  recipe.stop_after_steps = 2;
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  EXPECT_GT(stage_report(report, "A").tokens_per_second, 0.0);
  EXPECT_NE(output.str().find("saved tiny.latest.safetensors at global step 2"), std::string::npos);
}

TEST(Distillation, should_refuse_a_mid_stage_resume_whose_seed_batch_shape_or_learning_rates_changed) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_identity");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = whole_model_stage("B", "logit_kl", 4, true);
  recipe.stop_after_steps = 2;
  std::ostringstream output;
  distill_tiny(run_directory.path(), recipe, output);
  recipe.resume = true;
  TinyDistillationRecipe changed_seed = recipe;
  changed_seed.seed = 6;
  expect_resume_rejected(run_directory.path(), changed_seed, "seed '5' but the config has '6'");
  TinyDistillationRecipe changed_micro_batch = recipe;
  changed_micro_batch.micro_batch = 1;
  expect_resume_rejected(run_directory.path(), changed_micro_batch, "micro_batch");
  TinyDistillationRecipe changed_accumulation = recipe;
  changed_accumulation.accumulation_steps = 4;
  expect_resume_rejected(run_directory.path(), changed_accumulation, "accumulation_steps");
  TinyDistillationRecipe changed_rates = recipe;
  changed_rates.stages_yaml.replace(changed_rates.stages_yaml.find("peak: 1.0e-4"), 12, "peak: 2.0e-4");
  expect_resume_rejected(run_directory.path(), changed_rates, "learning-rate groups of stage 'B'");
}

TEST(Distillation, should_refuse_a_resume_from_another_run_or_with_a_missing_adam_moment) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_moments");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = whole_model_stage("B", "logit_kl", 4, true);
  recipe.stop_after_steps = 2;
  std::ostringstream output;
  distill_tiny(run_directory.path(), recipe, output);
  recipe.resume = true;
  const std::filesystem::path checkpoints = run_directory.path() / "checkpoints";
  std::filesystem::copy_file(checkpoints / "tiny.latest.safetensors", checkpoints / "other.latest.safetensors");
  TinyDistillationRecipe other_run = recipe;
  other_run.run_name = "other";
  expect_resume_rejected(run_directory.path(), other_run, "belongs to run 'tiny'");
  mixbench::TrainingCheckpoint checkpoint = mixbench::load_training_checkpoint(checkpoints / "tiny.latest.safetensors");
  checkpoint.moments.by_name.erase(checkpoint.moments.by_name.begin());
  mixbench::save_training_checkpoint(checkpoints / "tiny.latest.safetensors", checkpoint);
  expect_resume_rejected(run_directory.path(), recipe, "no Adam moment for trainable tensor");
}

// Before the fix, the resumed run started with a NaN validation loss and its
// next save, made before any validation, overwrote the recorded value with NaN.
TEST(Distillation, should_carry_the_last_validation_loss_across_a_resume) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_validation_loss");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = whole_model_stage("C", "cross_entropy", 6, true, "      validate_every_steps: 2\n");
  recipe.stop_after_steps = 2;
  std::ostringstream output;
  distill_tiny(run_directory.path(), recipe, output);
  const double validated_loss =
      mixbench::load_training_checkpoint(latest_checkpoint_of(run_directory.path())).best_validation_loss;
  ASSERT_TRUE(std::isfinite(validated_loss));
  recipe.resume = true;
  recipe.stop_after_steps = 1;
  distill_tiny(run_directory.path(), recipe, output);
  const mixbench::TrainingCheckpoint after_resume =
      mixbench::load_training_checkpoint(latest_checkpoint_of(run_directory.path()));
  EXPECT_EQ(after_resume.completed_steps, 3);
  EXPECT_DOUBLE_EQ(after_resume.best_validation_loss, validated_loss);
}

// Before the reporter knew the starting fraction, the first heartbeat after a
// resume divided ~0 s by the whole fraction done and printed "ETA 0m00s".
TEST(Distillation, should_not_claim_an_eta_at_the_first_heartbeat_after_a_resume) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_resume_eta");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml = whole_model_stage("C", "cross_entropy", 4, true);
  recipe.stop_after_steps = 2;
  std::ostringstream first_output;
  ASSERT_EQ(distill_tiny(run_directory.path(), recipe, first_output).completed_steps, 2);
  recipe.resume = true;
  recipe.stop_after_steps = 0;
  std::ostringstream resumed_output;
  distill_tiny(run_directory.path(), recipe, resumed_output);
  const std::string resumed_log = resumed_output.str();
  const std::size_t heartbeat_start = resumed_log.find("[heartbeat] distill 50.0%");
  ASSERT_NE(heartbeat_start, std::string::npos) << resumed_log;
  const std::string first_heartbeat =
      resumed_log.substr(heartbeat_start, resumed_log.find('\n', heartbeat_start) - heartbeat_start);
  EXPECT_NE(first_heartbeat.find("ETA unknown"), std::string::npos) << first_heartbeat;
}

TEST(Distillation, should_log_tokens_per_second_and_validate_every_n_steps_and_at_the_stage_end) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_logging");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.stages_yaml =
      whole_model_stage("C", "cross_entropy", 5, true, "      validate_every_steps: 2\n      embedding_dropout: 0.1\n");
  std::ostringstream output;
  distill_tiny(run_directory.path(), recipe, output);
  const std::string log_text = output.str();
  EXPECT_NE(log_text.find("tokens per step"), std::string::npos);
  // The label alone would pass with "tok/s 0" or "tok/s nan"; every logged rate must be a real throughput.
  const std::vector<double> rates = logged_tokens_per_second(log_text);
  ASSERT_FALSE(rates.empty()) << log_text;
  for (const double tokens_per_second : rates) {
    EXPECT_TRUE(std::isfinite(tokens_per_second)) << log_text;
    EXPECT_GT(tokens_per_second, 0.0) << log_text;
  }
  EXPECT_NE(log_text.find("stage C step 2 val"), std::string::npos);
  EXPECT_NE(log_text.find("stage C step 4 val"), std::string::npos);
  EXPECT_NE(log_text.find("stage C step 5 val"), std::string::npos) << "the stage end always validates";
  EXPECT_EQ(log_text.find("stage C step 3 val"), std::string::npos);
}

TEST(Distillation, should_refuse_to_resume_when_the_stage_budgets_changed_or_nothing_was_saved) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_changed");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.resume = true;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 4, 1e-3);
  std::ostringstream output;
  EXPECT_THROW(distill_tiny(run_directory.path(), recipe, output), std::runtime_error);
  recipe.resume = false;
  recipe.stop_after_steps = 3;
  distill_tiny(run_directory.path(), recipe, output);
  recipe.resume = true;
  recipe.stop_after_steps = 0;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 2, 1e-3);
  EXPECT_THROW(distill_tiny(run_directory.path(), recipe, output), std::invalid_argument);
}

TEST(Distillation, should_stop_before_the_first_step_and_save_nothing_when_the_time_budget_is_spent) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_budget");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.wall_clock_budget_seconds = 1e-9;
  recipe.stages_yaml = layer_matching_stage("A", "after_output_projection", 4, 1e-3);
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  EXPECT_EQ(report.stop_reason, "time budget");
  EXPECT_EQ(report.completed_steps, 0);
  EXPECT_FALSE(std::filesystem::exists(run_directory.path() / "checkpoints" / "tiny.latest.safetensors"));
}

TEST(Distillation, should_match_weights_with_gradient_checkpointing_and_cpu_optimizer_offload) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_low_vram");
  write_tiny_inputs(run_directory.path());
  const std::string device_name = mx::gpu::is_available() ? "gpu" : "cpu";

  TinyDistillationRecipe baseline;
  baseline.device = device_name;
  baseline.run_name = "baseline";
  baseline.save_every_steps = 3;
  baseline.student_extra_yaml = "    reinitialize_mixer_std: 0.02\n";
  baseline.stages_yaml = whole_model_stage("B", "logit_kl", 3, true);
  std::ostringstream baseline_output;
  const mixbench::DistillationReport baseline_report = distill_tiny(run_directory.path(), baseline, baseline_output);
  EXPECT_EQ(baseline_report.stop_reason, "completed");

  TinyDistillationRecipe low_vram = baseline;
  low_vram.run_name = "low_vram";
  low_vram.distillation_extra_yaml = "  gradient_checkpointing: true\n  cpu_optimizer_offload: true\n";
  std::ostringstream low_vram_output;
  const mixbench::DistillationReport low_vram_report = distill_tiny(run_directory.path(), low_vram, low_vram_output);
  EXPECT_EQ(low_vram_report.stop_reason, "completed");
  EXPECT_NEAR(low_vram_report.stages.at(0).last_loss, baseline_report.stages.at(0).last_loss, 1e-4);

  const mixbench::TrainingCheckpoint expected =
      mixbench::load_training_checkpoint(run_directory.path() / "checkpoints" / "baseline.stage-B.safetensors");
  const mixbench::TrainingCheckpoint actual =
      mixbench::load_training_checkpoint(run_directory.path() / "checkpoints" / "low_vram.stage-B.safetensors");
  ASSERT_EQ(actual.parameters.size(), expected.parameters.size());
  for (const auto& [parameter_name, parameter] : expected.parameters) {
    EXPECT_TRUE(support::is_close(support::to_host_floats(actual.parameters.at(parameter_name)),
                                  support::widen_to_double(support::to_host_floats(parameter)), 1e-4, 1e-4))
        << parameter_name;
  }

  // Also verify Stage C with dropout runs cleanly and is bit-resumable under low-VRAM mode.
  TinyDistillationRecipe dropout_run;
  dropout_run.device = device_name;
  dropout_run.run_name = "low_vram_drop_full";
  dropout_run.save_every_steps = 2;
  dropout_run.distillation_extra_yaml = "  gradient_checkpointing: true\n  cpu_optimizer_offload: true\n";
  dropout_run.stages_yaml =
      whole_model_stage("C", "cross_entropy", 4, true, "      embedding_dropout: 0.1\n      residual_dropout: 0.1\n");
  std::ostringstream full_out;
  const mixbench::DistillationReport full_report = distill_tiny(run_directory.path(), dropout_run, full_out);
  EXPECT_EQ(full_report.stop_reason, "completed");
  EXPECT_TRUE(std::isfinite(full_report.stages.at(0).last_loss));

  TinyDistillationRecipe dropout_split = dropout_run;
  dropout_split.run_name = "low_vram_drop_split";
  dropout_split.stop_after_steps = 2;
  std::ostringstream part1_out;
  distill_tiny(run_directory.path(), dropout_split, part1_out);
  dropout_split.resume = true;
  dropout_split.stop_after_steps = 0;
  std::ostringstream part2_out;
  distill_tiny(run_directory.path(), dropout_split, part2_out);
  expect_same_student(run_directory.path() / "checkpoints" / "low_vram_drop_full.stage-C.safetensors",
                      run_directory.path() / "checkpoints" / "low_vram_drop_split.stage-C.safetensors");
}

TEST(Distillation, should_run_bfloat16_distillation_and_keep_float32_checkpoints) {
  const support::ScopedTempDirectory run_directory("mixbench_distill_bf16");
  write_tiny_inputs(run_directory.path());
  TinyDistillationRecipe recipe;
  recipe.device = mx::gpu::is_available() ? "gpu" : "cpu";
  recipe.compute_dtype = "bfloat16";
  recipe.run_name = "bf16_hedgehog";
  recipe.student_mixer = "hedgehog";
  recipe.methods_yaml =
      "methods:\n  hedgehog:\n    window_size: 4\n    sink_tokens: 2\n"
      "    feature_map_init: kaiming\n    window_gate_initial_value: 0.1\n";
  recipe.save_every_steps = 2;
  recipe.stages_yaml = layer_matching_stage("A", "before_output_projection", 2, 1e-2) +
                       whole_model_stage("B", "logit_kl", 2, true) +
                       whole_model_stage("C", "cross_entropy", 2, true);
  std::ostringstream output;
  const mixbench::DistillationReport report = distill_tiny(run_directory.path(), recipe, output);
  EXPECT_EQ(report.stop_reason, "completed");
  EXPECT_EQ(report.completed_steps, 6);
  for (const mixbench::DistillationStageReport& stage : report.stages) {
    EXPECT_TRUE(std::isfinite(stage.last_loss)) << stage.name;
  }
  const mixbench::TrainingCheckpoint checkpoint =
      mixbench::load_training_checkpoint(run_directory.path() / "checkpoints" / "bf16_hedgehog.stage-C.safetensors");
  ASSERT_FALSE(checkpoint.parameters.empty());
  for (const auto& [name, tensor] : checkpoint.parameters) {
    EXPECT_EQ(tensor.dtype(), mx::float32) << name;
  }
}
