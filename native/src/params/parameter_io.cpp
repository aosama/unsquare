#include "mixbench/parameter_io.hpp"

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>

namespace mx = mlx::core;

namespace mixbench {

namespace {

std::filesystem::path atomic_temp_sibling(const std::filesystem::path& target_path) {
  static std::atomic<std::uint64_t> next_temp_id{0};
  const std::uint64_t sequence = next_temp_id.fetch_add(1, std::memory_order_relaxed);
  return target_path.parent_path() /
         (target_path.filename().string() + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." +
          std::to_string(sequence) + ".safetensors");
}

}  // namespace

void save_named_parameters(const std::filesystem::path& file_path, const NamedParameters& parameters) {
  std::unordered_map<std::string, mx::array> tensors_by_name;
  for (const auto& [name, tensor] : parameters) {
    tensors_by_name.emplace(name, tensor);
  }
  const std::filesystem::path temp_path = atomic_temp_sibling(file_path);
  try {
    mx::save_safetensors(temp_path.string(), tensors_by_name);
    std::filesystem::rename(temp_path, file_path);
  } catch (const std::exception& write_error) {
    std::error_code cleanup_error;
    std::filesystem::remove(temp_path, cleanup_error);
    throw std::runtime_error("cannot write parameters to " + file_path.string() + ": " + write_error.what());
  }
}

NamedParameters load_named_parameters(const std::filesystem::path& file_path) {
  try {
    auto [tensors_by_name, metadata] = mx::load_safetensors(file_path.string());
    NamedParameters parameters;
    for (auto& [name, tensor] : tensors_by_name) {
      parameters.emplace(name, tensor);
    }
    return parameters;
  } catch (const std::exception& read_error) {
    throw std::runtime_error("cannot read parameters from " + file_path.string() + ": " + read_error.what());
  }
}

}  // namespace mixbench
