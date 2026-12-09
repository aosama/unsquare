#include "mixbench/gated_deltanet/gated_delta_settings.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "mixbench/method_section_yaml.hpp"

namespace mixbench::gated_deltanet {

namespace {

constexpr const char* kSectionName = "gated_delta";
constexpr std::array<std::string_view, 9> kKnownKeys = {
    "chunk_size",       "shortest_half_life_tokens", "longest_half_life_tokens",
    "initial_write_strength", "initial_readout_scale", "window_size",
    "sink_tokens",      "window_gate_initial_value", "key_reused_gate_init"};

template <typename ValueType>
void read_optional_key(const YAML::Node& section, const char* key_name, const char* type_description,
                       ValueType& destination) {
  if (!section[key_name]) {
    return;
  }
  try {
    destination = section[key_name].as<ValueType>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("methods.gated_delta key '") + key_name + "' must be " +
                                type_description);
  }
}

}  // namespace

void validate_gated_delta_settings(const GatedDeltaSettings& settings) {
  if (settings.chunk_size < 1) {
    throw std::invalid_argument("gated_delta chunk_size must be >= 1, got " + std::to_string(settings.chunk_size));
  }
  // !(x > 0) also rejects NaN, which a plain x <= 0 would let through.
  if (!(settings.shortest_half_life_tokens > 0.0) || !std::isfinite(settings.longest_half_life_tokens) ||
      settings.longest_half_life_tokens < settings.shortest_half_life_tokens) {
    throw std::invalid_argument(
        "gated_delta half-lives must satisfy 0 < shortest_half_life_tokens <= longest_half_life_tokens < inf");
  }
  if (!(settings.initial_write_strength > 0.0 && settings.initial_write_strength < 1.0)) {
    throw std::invalid_argument("gated_delta initial_write_strength must lie strictly between 0 and 1");
  }
  if (!(settings.initial_readout_scale > 0.0) || !std::isfinite(settings.initial_readout_scale)) {
    throw std::invalid_argument("gated_delta initial_readout_scale must be positive and finite");
  }
  if (settings.window_size < 0) {
    throw std::invalid_argument("gated_delta window_size must be >= 0, got " + std::to_string(settings.window_size));
  }
  if (settings.sink_tokens < 0) {
    throw std::invalid_argument("gated_delta sink_tokens must be >= 0, got " + std::to_string(settings.sink_tokens));
  }
  if (settings.sink_tokens > 0 && settings.window_size == 0) {
    throw std::invalid_argument("gated_delta sink_tokens > 0 requires window_size > 0");
  }
  if (!(settings.window_gate_initial_value > 0.0 && settings.window_gate_initial_value < 1.0)) {
    throw std::invalid_argument("gated_delta window_gate_initial_value must lie strictly between 0 and 1");
  }
}

GatedDeltaSettings parse_gated_delta_method_section(const std::string& section_yaml) {
  const YAML::Node section = parse_method_section_mapping(kSectionName, section_yaml);
  reject_unknown_method_keys(section, kSectionName, kKnownKeys);
  GatedDeltaSettings settings;
  read_optional_key(section, "chunk_size", "an integer", settings.chunk_size);
  read_optional_key(section, "shortest_half_life_tokens", "a number", settings.shortest_half_life_tokens);
  read_optional_key(section, "longest_half_life_tokens", "a number", settings.longest_half_life_tokens);
  read_optional_key(section, "initial_write_strength", "a number", settings.initial_write_strength);
  read_optional_key(section, "initial_readout_scale", "a number", settings.initial_readout_scale);
  read_optional_key(section, "window_size", "an integer", settings.window_size);
  read_optional_key(section, "sink_tokens", "an integer", settings.sink_tokens);
  read_optional_key(section, "window_gate_initial_value", "a number", settings.window_gate_initial_value);
  read_optional_key(section, "key_reused_gate_init", "a boolean", settings.key_reused_gate_init);
  validate_gated_delta_settings(settings);
  return settings;
}

}  // namespace mixbench::gated_deltanet
