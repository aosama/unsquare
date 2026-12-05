#include "mixbench/distillation_models.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mixbench/checkpoint.hpp"
#include "mixbench/mixer_registry.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/parameter_io.hpp"
#include "mixbench/parameter_roles.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

void evaluate_all(const NamedParameters& parameters) {
  std::vector<mx::array> tensors;
  tensors.reserve(parameters.size());
  for (const auto& [parameter_name, parameter] : parameters) {
    tensors.push_back(parameter);
  }
  mx::eval(tensors);
}

ImportedGpt2 load_checkpoint_model(const std::string& checkpoint_path, int head_count) {
  TrainingCheckpoint checkpoint = load_training_checkpoint(checkpoint_path);
  ImportedGpt2 loaded;
  loaded.parameters = std::move(checkpoint.parameters);
  loaded.architecture = read_gpt2_architecture(loaded.parameters, head_count);
  return loaded;
}

// The teacher is softmax attention whatever the methods section says: an empty
// settings map keeps a student-only option (such as a softmax re-init) away from it.
DistillationModel load_teacher(const ExperimentConfig& experiment, const DistillationConfig& distillation,
                               mx::StreamOrDevice stream) {
  const Gpt2SourceConfig& gpt2_source = require_gpt2_source(experiment);
  const std::shared_ptr<const TokenMixer> teacher_mixer = make_token_mixer("softmax", MethodSections{});
  ImportedGpt2 teacher = distillation.teacher.checkpoint_path.empty()
                             ? import_hugging_face_gpt2(load_named_parameters(gpt2_source.weights_path),
                                                        gpt2_source.head_count, stream)
                             : load_checkpoint_model(distillation.teacher.checkpoint_path, gpt2_source.head_count);
  for (int layer_index = 0; layer_index < teacher.architecture.layer_count; ++layer_index) {
    // The softmax transplant only checks shapes, so a non-softmax checkpoint fails here.
    teacher_mixer->transplant_block(teacher.parameters, layer_index, teacher.architecture, stream);
  }
  evaluate_all(teacher.parameters);
  return DistillationModel{Gpt2ModelSpec{teacher.architecture, teacher_mixer}, std::move(teacher.parameters)};
}

DistillationModel load_student(const ExperimentConfig& experiment, const DistillationConfig& distillation,
                               const DistillationModel& teacher, mx::StreamOrDevice stream) {
  const std::shared_ptr<const TokenMixer> student_mixer =
      mixer_for_experiment(experiment, distillation.student.mixer_name);
  if (!distillation.student.checkpoint_path.empty()) {
    ImportedGpt2 student =
        load_checkpoint_model(distillation.student.checkpoint_path, require_gpt2_source(experiment).head_count);
    return DistillationModel{Gpt2ModelSpec{student.architecture, student_mixer}, std::move(student.parameters)};
  }
  NamedParameters student_parameters = teacher.parameters;
  for (int layer_index = 0; layer_index < teacher.spec.architecture.layer_count; ++layer_index) {
    student_mixer->transplant_block(student_parameters, layer_index, teacher.spec.architecture, stream);
  }
  if (distillation.student.reinitialize_mixer_std > 0.0) {
    reinitialize_mixer_parameters(student_parameters, distillation.student.reinitialize_mixer_std, distillation.seed,
                                  stream);
  }
  evaluate_all(student_parameters);
  return DistillationModel{Gpt2ModelSpec{teacher.spec.architecture, student_mixer}, std::move(student_parameters)};
}

}  // namespace

DistillationModels load_distillation_models(const ExperimentConfig& experiment, const DistillationConfig& distillation,
                                            mx::StreamOrDevice stream) {
  DistillationModel teacher = load_teacher(experiment, distillation, stream);
  DistillationModel student = load_student(experiment, distillation, teacher, stream);
  if (student.spec.architecture.d_model != teacher.spec.architecture.d_model ||
      student.spec.architecture.layer_count != teacher.spec.architecture.layer_count ||
      student.spec.architecture.vocabulary_size != teacher.spec.architecture.vocabulary_size) {
    throw std::invalid_argument("the student checkpoint does not have the teacher's GPT-2 shape");
  }
  return DistillationModels{std::move(teacher), std::move(student)};
}

void reinitialize_mixer_parameters(NamedParameters& parameters, double standard_deviation, int seed,
                                   mx::StreamOrDevice stream) {
  if (!std::isfinite(standard_deviation) || !(standard_deviation > 0.0)) {
    throw std::invalid_argument("the mixer re-initialization needs a finite positive standard deviation");
  }
  mx::array random_key = mx::random::key(static_cast<std::uint64_t>(seed));
  bool found_mixer_tensor = false;
  for (auto& [parameter_name, parameter] : parameters) {
    if (!is_mixer_parameter(parameter_name)) {
      continue;
    }
    found_mixer_tensor = true;
    const bool is_bias = parameter_name.ends_with("_bias") || parameter_name.ends_with(".bias");
    if (is_bias) {
      parameter = mx::zeros(parameter.shape(), parameter.dtype(), stream);
      continue;
    }
    if (parameter.ndim() < 2) {
      // Non-bias 1D tensors (e.g. norm gains, per-head scales, gate logits) keep their
      // method-defined initial values instead of being zeroed out.
      continue;
    }
    // One subkey per tensor, split off in the map's name order, so the draw
    // is reproducible from the seed alone.
    const auto [next_key, tensor_key] = mx::random::split(random_key, stream);
    random_key = next_key;
    parameter = mx::random::normal(parameter.shape(), parameter.dtype(), 0.0f,
                                   static_cast<float>(standard_deviation), tensor_key, stream);
  }
  if (!found_mixer_tensor) {
    throw std::invalid_argument("the model has no mixer tensors to re-initialize");
  }
}

}  // namespace mixbench
