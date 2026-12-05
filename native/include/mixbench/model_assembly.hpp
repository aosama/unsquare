#pragma once

#include <memory>
#include <string>

#include <mlx/mlx.h>

#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_model.hpp"

namespace mixbench {

// A loaded GPT-2 model ready for forward passes: its architecture + mixer spec and tensors.
struct LoadedModel {
  Gpt2ModelSpec spec;
  NamedParameters parameters;
};

// Materializes every tensor in a NamedParameters map in one mx::eval call.
void evaluate_named_parameters(const NamedParameters& parameters);

// Builds the GPT-2 a run asks for, so training and evaluation assemble the model
// the same way: Hugging Face weights from the gpt2 section, with every block's
// attention replaced by `mixer` (TokenMixer::transplant_block).
ImportedGpt2 load_gpt2_with_mixer(const ExperimentConfig& experiment, const TokenMixer& mixer,
                                  mlx::core::StreamOrDevice stream = {});

// Unified model loader for evaluation, probes, leakage checks, generation, and
// distillation: when checkpoint_path is empty, loads and transplants HF GPT-2
// weights into `mixer`; otherwise loads weights-only checkpoint tensors (skipping
// Adam moments) and validates GPT-2 architecture shapes.
LoadedModel load_model(const ExperimentConfig& experiment, std::shared_ptr<const TokenMixer> mixer,
                       const std::string& checkpoint_path, mlx::core::StreamOrDevice stream = {});

// The registered mixer `mixer_name`, configured from the experiment's methods
// section. Throws std::invalid_argument for an unknown name or bad settings.
std::shared_ptr<const TokenMixer> mixer_for_experiment(const ExperimentConfig& experiment,
                                                       const std::string& mixer_name);

}  // namespace mixbench
