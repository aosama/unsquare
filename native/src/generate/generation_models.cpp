#include "mixbench/generation_models.hpp"

#include <memory>
#include <utility>

#include "mixbench/mixer_registry.hpp"
#include "mixbench/model_assembly.hpp"

namespace mx = mlx::core;

namespace mixbench {

MethodSections generation_method_sections(const MethodSections& top_level_sections,
                                          const MethodSections& model_sections) {
  MethodSections merged_sections = top_level_sections;
  for (const auto& [method_name, section_yaml] : model_sections) {
    merged_sections.insert_or_assign(method_name, section_yaml);
  }
  return merged_sections;
}

GenerationModel load_generation_model(const ExperimentConfig& experiment, const GenerationModelConfig& model_config,
                                      mx::StreamOrDevice stream) {
  const MethodSections method_sections =
      generation_method_sections(experiment.method_sections, model_config.method_sections);
  const std::shared_ptr<const TokenMixer> mixer = make_token_mixer(model_config.mixer_name, method_sections);
  LoadedModel loaded = load_model(experiment, mixer, model_config.checkpoint_path, stream);
  return GenerationModel{std::move(loaded.spec), std::move(loaded.parameters)};
}

}  // namespace mixbench
