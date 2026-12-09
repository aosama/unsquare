#pragma once

#include <optional>
#include <ostream>

#include "mixbench/experiment_config.hpp"

namespace mixbench {

// Parses `--config <file.yaml>` followed by zero or more `--set key.path=value`
// overrides. Prints usage and returns nullopt on malformed CLI syntax. A missing
// file or invalid YAML/override throws so the app distinguishes usage mistakes
// from bad configs.
std::optional<ExperimentConfig> load_experiment_from_command(int argument_count, char** arguments,
                                                             std::ostream& usage_error);

}  // namespace mixbench
