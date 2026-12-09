#include "mixbench/checkpoint.hpp"

#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr const char* kFirstMomentPrefix = "optim.first.";
constexpr const char* kSecondMomentPrefix = "optim.second.";

std::string metadata_text(const std::unordered_map<std::string, std::string>& metadata, const char* key_name) {
  const auto found = metadata.find(key_name);
  if (found == metadata.end()) {
    throw std::invalid_argument(std::string("checkpoint is missing metadata '") + key_name + "'");
  }
  return found->second;
}

int metadata_int(const std::unordered_map<std::string, std::string>& metadata, const char* key_name) {
  const std::string text = metadata_text(metadata, key_name);
  try {
    std::size_t consumed = 0;
    const int parsed = std::stoi(text, &consumed);
    if (consumed != text.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return parsed;
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("checkpoint metadata '") + key_name + "' is not an integer");
  }
}

double metadata_double(const std::unordered_map<std::string, std::string>& metadata, const char* key_name) {
  const std::string text = metadata_text(metadata, key_name);
  try {
    std::size_t consumed = 0;
    const double parsed = std::stod(text, &consumed);
    if (consumed != text.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return parsed;
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("checkpoint metadata '") + key_name + "' is not a number");
  }
}

std::filesystem::path atomic_temp_sibling(const std::filesystem::path& target_path) {
  static std::atomic<std::uint64_t> next_temp_id{0};
  const std::uint64_t sequence = next_temp_id.fetch_add(1, std::memory_order_relaxed);
  return target_path.parent_path() /
         (target_path.filename().string() + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." +
          std::to_string(sequence) + ".safetensors");
}

bool is_counter_key(const std::string& metadata_key) {
  return metadata_key == "step" || metadata_key == "epoch" || metadata_key == "bad_epochs" ||
         metadata_key == "best_validation_loss" || metadata_key == "run_name";
}

bool starts_with(const std::string& text, const char* prefix) {
  const std::string prefix_text(prefix);
  return text.size() >= prefix_text.size() && text.compare(0, prefix_text.size(), prefix_text) == 0;
}

std::string moment_parameter_name(const std::string& tensor_name, const char* prefix) {
  return tensor_name.substr(std::string(prefix).size());
}

void require_moment_pair(const OptimizerMoments& moments, const std::string& parameter_name,
                         const NamedParameters& parameters) {
  const auto first = moments.by_name.find(parameter_name);
  if (first == moments.by_name.end()) {
    throw std::invalid_argument("checkpoint moment is missing its pair for '" + parameter_name + "'");
  }
  const auto parameter = parameters.find(parameter_name);
  if (parameter == parameters.end()) {
    throw std::invalid_argument("checkpoint moment has no parameter '" + parameter_name + "'");
  }
  if (first->second.first_moment.shape() != parameter->second.shape() ||
      first->second.second_moment.shape() != parameter->second.shape()) {
    throw std::invalid_argument("checkpoint moment shape does not match '" + parameter_name + "'");
  }
}

// Counters go to their fields; every other key is a caller's extra metadata.
void read_checkpoint_metadata(const std::unordered_map<std::string, std::string>& metadata,
                              TrainingCheckpoint& checkpoint) {
  checkpoint.completed_steps = metadata_int(metadata, "step");
  checkpoint.epoch = metadata_int(metadata, "epoch");
  checkpoint.bad_epochs = metadata_int(metadata, "bad_epochs");
  checkpoint.best_validation_loss = metadata_double(metadata, "best_validation_loss");
  checkpoint.run_name = metadata_text(metadata, "run_name");
  for (const auto& [metadata_key, metadata_value] : metadata) {
    if (!is_counter_key(metadata_key)) {
      checkpoint.extra_metadata.emplace(metadata_key, metadata_value);
    }
  }
  if (checkpoint.completed_steps < 0 || checkpoint.epoch < 0 || checkpoint.bad_epochs < 0) {
    throw std::invalid_argument("checkpoint counters must be >= 0");
  }
}

}  // namespace

std::filesystem::path latest_checkpoint_path(const std::filesystem::path& checkpoint_directory,
                                             const std::string& run_name) {
  return checkpoint_directory / (run_name + ".latest.safetensors");
}

std::filesystem::path best_checkpoint_path(const std::filesystem::path& checkpoint_directory,
                                           const std::string& run_name) {
  return checkpoint_directory / (run_name + ".best.safetensors");
}

void save_training_checkpoint(const std::filesystem::path& checkpoint_path, const TrainingCheckpoint& checkpoint) {
  std::unordered_map<std::string, mx::array> tensors;
  for (const auto& [parameter_name, parameter] : checkpoint.parameters) {
    tensors.emplace(parameter_name, parameter);
  }
  for (const auto& [parameter_name, moment] : checkpoint.moments.by_name) {
    tensors.emplace(std::string(kFirstMomentPrefix) + parameter_name, moment.first_moment);
    tensors.emplace(std::string(kSecondMomentPrefix) + parameter_name, moment.second_moment);
  }
  char loss_text[64];
  std::snprintf(loss_text, sizeof(loss_text), "%.17g", checkpoint.best_validation_loss);
  std::unordered_map<std::string, std::string> metadata = {
      {"step", std::to_string(checkpoint.completed_steps)},
      {"epoch", std::to_string(checkpoint.epoch)},
      {"bad_epochs", std::to_string(checkpoint.bad_epochs)},
      {"best_validation_loss", loss_text},
      {"run_name", checkpoint.run_name},
  };
  for (const auto& [metadata_key, metadata_value] : checkpoint.extra_metadata) {
    if (!metadata.emplace(metadata_key, metadata_value).second) {
      throw std::invalid_argument("checkpoint extra metadata '" + metadata_key + "' collides with a counter");
    }
  }
  if (checkpoint_path.has_parent_path()) {
    std::filesystem::create_directories(checkpoint_path.parent_path());
  }
  const std::filesystem::path temp_path = atomic_temp_sibling(checkpoint_path);
  try {
    mx::save_safetensors(temp_path.string(), tensors, metadata);
    std::filesystem::rename(temp_path, checkpoint_path);
  } catch (const std::exception& write_error) {
    std::error_code cleanup_error;
    std::filesystem::remove(temp_path, cleanup_error);
    throw std::runtime_error("cannot write checkpoint " + checkpoint_path.string() + ": " + write_error.what());
  }
}

TrainingCheckpoint load_training_checkpoint(const std::filesystem::path& checkpoint_path) {
  std::unordered_map<std::string, mx::array> tensors;
  std::unordered_map<std::string, std::string> metadata;
  try {
    std::tie(tensors, metadata) = mx::load_safetensors(checkpoint_path.string());
  } catch (const std::exception& read_error) {
    throw std::runtime_error("cannot read checkpoint " + checkpoint_path.string() + ": " + read_error.what());
  }
  TrainingCheckpoint checkpoint;
  std::map<std::string, mx::array> first_moments;
  std::map<std::string, mx::array> second_moments;
  for (auto& [tensor_name, tensor] : tensors) {
    if (starts_with(tensor_name, kFirstMomentPrefix)) {
      first_moments.emplace(moment_parameter_name(tensor_name, kFirstMomentPrefix), tensor);
    } else if (starts_with(tensor_name, kSecondMomentPrefix)) {
      second_moments.emplace(moment_parameter_name(tensor_name, kSecondMomentPrefix), tensor);
    } else {
      checkpoint.parameters.emplace(tensor_name, tensor);
    }
  }
  for (const auto& [parameter_name, first_moment] : first_moments) {
    const auto second_moment = second_moments.find(parameter_name);
    if (second_moment == second_moments.end()) {
      throw std::invalid_argument("checkpoint moment is missing its pair for '" + parameter_name + "'");
    }
    checkpoint.moments.by_name.insert_or_assign(parameter_name, AdamMoment{first_moment, second_moment->second});
  }
  for (const auto& [parameter_name, second_moment] : second_moments) {
    if (!first_moments.contains(parameter_name)) {
      throw std::invalid_argument("checkpoint second moment has no first moment for '" + parameter_name + "'");
    }
    (void)second_moment;
    require_moment_pair(checkpoint.moments, parameter_name, checkpoint.parameters);
  }
  read_checkpoint_metadata(metadata, checkpoint);
  return checkpoint;
}

NamedParameters load_checkpoint_parameters(const std::filesystem::path& checkpoint_path) {
  std::unordered_map<std::string, mx::array> tensors;
  std::unordered_map<std::string, std::string> metadata;
  try {
    std::tie(tensors, metadata) = mx::load_safetensors(checkpoint_path.string());
  } catch (const std::exception& read_error) {
    throw std::runtime_error("cannot read checkpoint " + checkpoint_path.string() + ": " + read_error.what());
  }
  TrainingCheckpoint counters;
  read_checkpoint_metadata(metadata, counters);
  NamedParameters parameters;
  for (auto& [tensor_name, tensor] : tensors) {
    if (!starts_with(tensor_name, kFirstMomentPrefix) && !starts_with(tensor_name, kSecondMomentPrefix)) {
      parameters.emplace(tensor_name, std::move(tensor));
    }
  }
  return parameters;
}

}  // namespace mixbench
