#include "mixbench/command_line.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mixbench {

namespace {

void print_usage(const std::string& program_name, std::ostream& usage_error) {
  usage_error << "usage: " << program_name << " --config <file.yaml> [--set key.path=value ...]\n";
}

ConfigOverride parse_set_argument(const std::string& assignment) {
  const std::size_t equals_position = assignment.find('=');
  if (equals_position == std::string::npos || equals_position == 0 || equals_position + 1 >= assignment.size()) {
    throw std::invalid_argument("--set expects key.path=value, got '" + assignment + "'");
  }
  return ConfigOverride{assignment.substr(0, equals_position), assignment.substr(equals_position + 1)};
}

}  // namespace

std::optional<ExperimentConfig> load_experiment_from_command(int argument_count, char** arguments,
                                                             std::ostream& usage_error) {
  const std::string program_name = argument_count > 0 && arguments != nullptr && arguments[0] != nullptr
                                       ? arguments[0]
                                       : "mixbench";
  if (argument_count < 3 || arguments == nullptr || arguments[1] == nullptr || arguments[2] == nullptr ||
      std::string(arguments[1]) != "--config") {
    print_usage(program_name, usage_error);
    return std::nullopt;
  }
  const std::string config_path = arguments[2];
  std::vector<ConfigOverride> overrides;
  for (int argument_index = 3; argument_index < argument_count; argument_index += 2) {
    if (argument_index + 1 >= argument_count || arguments[argument_index] == nullptr ||
        arguments[argument_index + 1] == nullptr || std::string(arguments[argument_index]) != "--set") {
      print_usage(program_name, usage_error);
      return std::nullopt;
    }
    overrides.push_back(parse_set_argument(arguments[argument_index + 1]));
  }
  return load_experiment_config(config_path, overrides);
}

}  // namespace mixbench
