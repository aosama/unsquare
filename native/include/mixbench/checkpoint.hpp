#pragma once

#include <filesystem>
#include <map>
#include <string>

#include "mixbench/adamw.hpp"
#include "mixbench/named_parameters.hpp"

namespace mixbench {

// Adam moments keyed by the parameter name. Missing entries are created as
// zeros on the first update. A resumed run loads the moments that were saved.
struct OptimizerMoments {
  std::map<std::string, AdamMoment> by_name;
};

// One safetensors file: parameters under their names, moments under
// optim.first.<name> and optim.second.<name>, and the counters in the
// file metadata. The learning rate is not stored; it is recomputed from the step.
struct TrainingCheckpoint {
  NamedParameters parameters;
  OptimizerMoments moments;
  int completed_steps = 0;
  int epoch = 0;
  int bad_epochs = 0;
  double best_validation_loss = 0;
  std::string run_name;
  // Further string metadata, such as where a distillation run is inside its
  // stages (Issue #26). Saved beside the counters; on load it holds every
  // metadata key that is not one of the counters above. A key that collides
  // with a counter is rejected on save.
  std::map<std::string, std::string> extra_metadata;
};

std::filesystem::path latest_checkpoint_path(const std::filesystem::path& checkpoint_directory,
                                             const std::string& run_name);
std::filesystem::path best_checkpoint_path(const std::filesystem::path& checkpoint_directory,
                                           const std::string& run_name);

void save_training_checkpoint(const std::filesystem::path& checkpoint_path, const TrainingCheckpoint& checkpoint);

// Throws std::runtime_error when the file cannot be read, and std::invalid_argument
// when metadata or a moment pair is missing or inconsistent.
TrainingCheckpoint load_training_checkpoint(const std::filesystem::path& checkpoint_path);

// Loads only the model parameter tensors from a checkpoint, discarding Adam
// moment tensors (optim.first.* / optim.second.*) for inference, evaluation,
// probes, leakage checks, and teacher loading.
NamedParameters load_checkpoint_parameters(const std::filesystem::path& checkpoint_path);

}  // namespace mixbench
