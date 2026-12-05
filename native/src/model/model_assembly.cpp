#include "mixbench/model_assembly.hpp"

#include <utility>
#include <vector>

#include "mixbench/checkpoint.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/transplant.hpp"

namespace mx = mlx::core;

namespace mixbench {

void evaluate_named_parameters(const NamedParameters& parameters) {
  std::vector<mx::array> tensors;
  tensors.reserve(parameters.size());
  for (const auto& [parameter_name, parameter] : parameters) {
    tensors.push_back(parameter);
  }
  if (!tensors.empty()) {
    mx::eval(tensors);
  }
}

ImportedGpt2 load_gpt2_with_mixer(const ExperimentConfig& experiment, const TokenMixer& mixer,
                                  mx::StreamOrDevice stream) {
  const Gpt2SourceConfig& gpt2_source = require_gpt2_source(experiment);
  return transplant_mixers(load_named_parameters(gpt2_source.weights_path), gpt2_source.head_count, mixer, stream);
}

LoadedModel load_model(const ExperimentConfig& experiment, std::shared_ptr<const TokenMixer> mixer,
                       const std::string& checkpoint_path, mx::StreamOrDevice stream) {
  if (checkpoint_path.empty()) {
    ImportedGpt2 imported = load_gpt2_with_mixer(experiment, *mixer, stream);
    return LoadedModel{Gpt2ModelSpec{imported.architecture, std::move(mixer)}, std::move(imported.parameters)};
  }
  NamedParameters parameters = load_checkpoint_parameters(checkpoint_path);
  const Gpt2Architecture architecture =
      read_gpt2_architecture(parameters, require_gpt2_source(experiment).head_count);
  return LoadedModel{Gpt2ModelSpec{architecture, std::move(mixer)}, std::move(parameters)};
}

std::shared_ptr<const TokenMixer> mixer_for_experiment(const ExperimentConfig& experiment,
                                                       const std::string& mixer_name) {
  return make_token_mixer(mixer_name, experiment.method_sections);
}

}  // namespace mixbench
