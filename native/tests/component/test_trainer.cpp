#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "scoped_temp_path.hpp"
#include "mixbench/checkpoint.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/trainer.hpp"
#include "tiny_gpt2.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

// The whole training loop on a one-layer GPT-2: 8 train blocks, micro-batch 2
// with accumulation 2, so one epoch is exactly 2 optimizer steps.
constexpr int kTrainBlockCount = 8;
constexpr int kStepsPerEpoch = 2;

struct TinyTrainingRecipe {
  int max_epochs = 2;
  int train_block_count = kTrainBlockCount;
  double wall_clock_budget_seconds = 600.0;
  double residual_dropout = 0.0;
  bool resume = false;
};

void write_tiny_inputs(const std::filesystem::path& run_directory, int train_block_count) {
  const support::TinyGpt2Shape shape;
  const mx::Device cpu = mx::Device::cpu;
  std::unordered_map<std::string, mx::array> weights;
  for (const auto& [weight_name, weight] : support::make_tiny_hugging_face_weights(shape, 21, cpu)) {
    weights.emplace(weight_name, mx::contiguous(weight));
  }
  mx::save_safetensors((run_directory / "weights.safetensors").string(), weights);
  const std::unordered_map<std::string, mx::array> token_splits = {
      {"train", support::tiny_token_batch(train_block_count, shape.context_length, shape.vocabulary_size, 31, cpu)},
      {"validation", support::tiny_token_batch(2, shape.context_length, shape.vocabulary_size, 32, cpu)},
      {"test", support::tiny_token_batch(2, shape.context_length, shape.vocabulary_size, 33, cpu)}};
  mx::save_safetensors((run_directory / "tokens.safetensors").string(), token_splits);
}

std::string tiny_training_yaml(const std::filesystem::path& run_directory, const TinyTrainingRecipe& recipe) {
  std::ostringstream yaml_text;
  yaml_text << "compute:\n  device: cpu\n"
            << "gpt2:\n  head_count: 2\n  weights_path: " << (run_directory / "weights.safetensors").string() << "\n"
            << "data:\n  tokens_path: " << (run_directory / "tokens.safetensors").string() << "\n"
            << "training:\n  mixer: softmax\n  cotraining: false\n"
            << "  resume: " << (recipe.resume ? "true" : "false") << "\n"
            << "  micro_batch: 2\n  accumulation_steps: 2\n  max_epochs: " << recipe.max_epochs << "\n"
            << "  warmup_steps: 1\n  learning_rate_peak: 0.001\n  learning_rate_floor: 0.0001\n"
            << "  weight_decay: 0.05\n  gradient_clip_norm: 1.0\n  early_stop_patience: 5\n"
            << "  wall_clock_budget_seconds: " << recipe.wall_clock_budget_seconds << "\n"
            << "  save_every_steps: 1\n  log_every_steps: 1\n  seed: 3\n"
            << "  checkpoint_directory: " << (run_directory / "checkpoints").string() << "\n"
            << "  run_name: tiny\n  embedding_dropout: 0.0\n  residual_dropout: " << recipe.residual_dropout
            << "\n  attention_dropout: 0.0\n";
  return yaml_text.str();
}

mixbench::TrainingReport train_tiny(const std::filesystem::path& run_directory, const TinyTrainingRecipe& recipe,
                                   std::ostringstream& output) {
  return mixbench::run_training(mixbench::parse_experiment_config(tiny_training_yaml(run_directory, recipe)), output);
}

}  // namespace

TEST(Trainer, should_train_every_epoch_and_write_best_and_latest_checkpoints) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_full_run");
  write_tiny_inputs(run_directory.path(), kTrainBlockCount);
  std::ostringstream output;
  const mixbench::TrainingReport report = train_tiny(run_directory.path(), TinyTrainingRecipe{}, output);
  EXPECT_EQ(report.stop_reason, "completed");
  EXPECT_EQ(report.completed_steps, 2 * kStepsPerEpoch);
  EXPECT_TRUE(std::isfinite(report.best_validation_loss));
  const mixbench::TrainingCheckpoint latest =
      mixbench::load_training_checkpoint(run_directory.path() / "checkpoints" / "tiny.latest.safetensors");
  EXPECT_EQ(latest.completed_steps, 2 * kStepsPerEpoch);
  EXPECT_DOUBLE_EQ(latest.best_validation_loss, report.best_validation_loss);
  EXPECT_TRUE(std::filesystem::is_regular_file(run_directory.path() / "checkpoints" / "tiny.best.safetensors"));
  EXPECT_NE(output.str().find("epoch 0 val loss"), std::string::npos);
  EXPECT_NE(output.str().find("epoch 1 val loss"), std::string::npos);
  EXPECT_EQ(output.str().find("epoch 2 val loss"), std::string::npos) << "epochs are numbered from 0";
}

TEST(Trainer, should_resume_from_the_latest_checkpoint_and_finish_the_remaining_epochs) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_resume_run");
  write_tiny_inputs(run_directory.path(), kTrainBlockCount);
  std::ostringstream first_output;
  TinyTrainingRecipe first_leg;
  first_leg.max_epochs = 1;
  ASSERT_EQ(train_tiny(run_directory.path(), first_leg, first_output).completed_steps, kStepsPerEpoch);
  std::ostringstream resumed_output;
  TinyTrainingRecipe second_leg;
  second_leg.resume = true;
  const mixbench::TrainingReport report = train_tiny(run_directory.path(), second_leg, resumed_output);
  EXPECT_EQ(report.completed_steps, 2 * kStepsPerEpoch);
  EXPECT_NE(resumed_output.str().find("resumed from tiny.latest.safetensors at step 2"), std::string::npos);
  EXPECT_EQ(resumed_output.str().find("epoch 0 val loss"), std::string::npos) << "epoch 0 must not be re-validated";
}

// Before the reporter knew the starting fraction, the first heartbeat after a
// resume at 50% divided ~0 s by 50% and printed "ETA 0m00s".
TEST(Trainer, should_not_claim_an_eta_at_the_first_heartbeat_after_a_resume_at_half_way) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_resume_eta");
  write_tiny_inputs(run_directory.path(), kTrainBlockCount);
  std::ostringstream first_output;
  TinyTrainingRecipe first_leg;
  first_leg.max_epochs = 1;
  ASSERT_EQ(train_tiny(run_directory.path(), first_leg, first_output).completed_steps, kStepsPerEpoch);
  std::ostringstream resumed_output;
  TinyTrainingRecipe second_leg;
  second_leg.resume = true;
  train_tiny(run_directory.path(), second_leg, resumed_output);
  const std::string resumed_log = resumed_output.str();
  const std::size_t heartbeat_start = resumed_log.find("[heartbeat] train 50.0%");
  ASSERT_NE(heartbeat_start, std::string::npos) << resumed_log;
  const std::string first_heartbeat = resumed_log.substr(heartbeat_start, resumed_log.find('\n', heartbeat_start) - heartbeat_start);
  EXPECT_NE(first_heartbeat.find("ETA unknown"), std::string::npos) << first_heartbeat;
}

TEST(Trainer, should_stop_before_the_first_step_when_the_time_budget_is_already_spent) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_budget_run");
  write_tiny_inputs(run_directory.path(), kTrainBlockCount);
  std::ostringstream output;
  TinyTrainingRecipe recipe;
  recipe.wall_clock_budget_seconds = 1e-9;
  const mixbench::TrainingReport report = train_tiny(run_directory.path(), recipe, output);
  EXPECT_EQ(report.stop_reason, "time budget");
  EXPECT_EQ(report.completed_steps, 0);
  EXPECT_FALSE(std::filesystem::exists(run_directory.path() / "checkpoints" / "tiny.best.safetensors"));
}

TEST(Trainer, should_reject_a_resume_when_no_checkpoint_exists) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_missing_resume");
  write_tiny_inputs(run_directory.path(), kTrainBlockCount);
  std::ostringstream output;
  TinyTrainingRecipe recipe;
  recipe.resume = true;
  EXPECT_THROW(train_tiny(run_directory.path(), recipe, output), std::runtime_error);
}

TEST(Trainer, should_reject_a_training_split_smaller_than_one_effective_batch) {
  const support::ScopedTempDirectory run_directory("spectre_trainer_small_split");
  write_tiny_inputs(run_directory.path(), 3);
  std::ostringstream output;
  TinyTrainingRecipe recipe;
  recipe.train_block_count = 3;
  EXPECT_THROW(train_tiny(run_directory.path(), recipe, output), std::invalid_argument);
}

TEST(Trainer, should_reject_a_config_without_a_training_section) {
  std::ostringstream output;
  const mixbench::ExperimentConfig no_training = mixbench::parse_experiment_config("compute:\n  device: cpu\n");
  EXPECT_THROW(mixbench::run_training(no_training, output), std::invalid_argument);
}

TEST(Trainer, should_match_an_uninterrupted_run_when_resuming_with_dropout) {
  const support::ScopedTempDirectory uninterrupted_dir("mixbench_trainer_dropout_full");
  write_tiny_inputs(uninterrupted_dir.path(), kTrainBlockCount);
  TinyTrainingRecipe full_recipe;
  full_recipe.residual_dropout = 0.2;
  std::ostringstream full_output;
  const mixbench::TrainingReport full_report = train_tiny(uninterrupted_dir.path(), full_recipe, full_output);

  const support::ScopedTempDirectory resumed_dir("mixbench_trainer_dropout_resumed");
  write_tiny_inputs(resumed_dir.path(), kTrainBlockCount);
  TinyTrainingRecipe leg1 = full_recipe;
  leg1.max_epochs = 1;
  std::ostringstream leg1_output;
  ASSERT_EQ(train_tiny(resumed_dir.path(), leg1, leg1_output).completed_steps, kStepsPerEpoch);
  TinyTrainingRecipe leg2 = full_recipe;
  leg2.resume = true;
  std::ostringstream leg2_output;
  const mixbench::TrainingReport resumed_report = train_tiny(resumed_dir.path(), leg2, leg2_output);

  EXPECT_EQ(resumed_report.completed_steps, full_report.completed_steps);
  EXPECT_DOUBLE_EQ(resumed_report.best_validation_loss, full_report.best_validation_loss);
}
