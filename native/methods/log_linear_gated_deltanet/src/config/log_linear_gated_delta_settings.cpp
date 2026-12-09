#include "mixbench/log_linear_gated_deltanet/log_linear_gated_delta_settings.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/method_section_yaml.hpp"

namespace mixbench::log_linear_gated_deltanet {

namespace {

constexpr const char* kSectionName = "log_linear_gated_delta";
constexpr const char* kMaxSequenceLengthKey = "max_sequence_length";
constexpr std::array<std::string_view, 6> kKnownKeys = {"chunk_size",           "shortest_half_life_tokens",
                                                        "longest_half_life_tokens", "initial_write_strength",
                                                        "initial_readout_scale",    kMaxSequenceLengthKey};

int read_max_sequence_length(const YAML::Node& section) {
  if (!section[kMaxSequenceLengthKey]) {
    return LogLinearGatedDeltaSettings{}.max_sequence_length;
  }
  try {
    return section[kMaxSequenceLengthKey].as<int>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("methods.") + kSectionName + " key '" + kMaxSequenceLengthKey +
                                "' must be an integer");
  }
}

// The shared keys are parsed by E2's own parser, so the two methods cannot drift apart on what a
// gate setting means; only the section name in its messages is corrected.
gated_deltanet::GatedDeltaSettings parse_shared_gate_keys(const YAML::Node& section) {
  YAML::Node shared_keys = YAML::Clone(section);
  shared_keys.remove(kMaxSequenceLengthKey);
  YAML::Emitter emitter;
  emitter << shared_keys;
  try {
    return gated_deltanet::parse_gated_delta_method_section(shared_keys.size() == 0 ? "{}" : emitter.c_str());
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(std::string("methods.") + kSectionName + ": " + error.what());
  }
}

}  // namespace

void validate_log_linear_gated_delta_settings(const LogLinearGatedDeltaSettings& settings) {
  gated_deltanet::validate_gated_delta_settings(settings.gated_delta);
  if (!is_power_of_two(settings.gated_delta.chunk_size)) {
    throw std::invalid_argument("log_linear_gated_delta chunk_size must be a power of two, got " +
                                std::to_string(settings.gated_delta.chunk_size));
  }
  if (settings.max_sequence_length < 1) {
    throw std::invalid_argument("log_linear_gated_delta max_sequence_length must be >= 1");
  }
  if (settings.gated_delta.window_size > 0) {
    throw std::invalid_argument("log_linear_gated_delta does not yet support intra-layer window_size > 0");
  }
}

int level_count(const LogLinearGatedDeltaSettings& settings) {
  return level_count_for_length(settings.max_sequence_length);
}

LogLinearGatedDeltaSettings parse_log_linear_gated_delta_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kSectionName, section_yaml);
  reject_unknown_method_keys(section, kSectionName, kKnownKeys);
  LogLinearGatedDeltaSettings settings;
  settings.max_sequence_length = read_max_sequence_length(section);
  settings.gated_delta = parse_shared_gate_keys(section);
  validate_log_linear_gated_delta_settings(settings);
  return settings;
}

}  // namespace mixbench::log_linear_gated_deltanet
