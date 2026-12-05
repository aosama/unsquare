#include "mixbench/layered_mixer.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mx = mlx::core;

namespace mixbench {

namespace {

void require_layer_in_range(const std::vector<std::shared_ptr<const TokenMixer>>& mixers, int layer_index,
                            const Gpt2Architecture& architecture) {
  if (architecture.layer_count != static_cast<int>(mixers.size())) {
    throw std::invalid_argument("the layered mixer lists " + std::to_string(mixers.size()) +
                                " layers but the GPT-2 model has " + std::to_string(architecture.layer_count) +
                                " blocks; methods.layered.layer_mixers needs one mixer name per block");
  }
  if (layer_index < 0 || layer_index >= static_cast<int>(mixers.size())) {
    throw std::invalid_argument("layer_index " + std::to_string(layer_index) + " is outside the layered mixer");
  }
}

}  // namespace

LayeredMixer::LayeredMixer(std::vector<std::shared_ptr<const TokenMixer>> mixer_for_each_layer)
    : mixer_for_each_layer_(std::move(mixer_for_each_layer)) {
  if (mixer_for_each_layer_.empty()) {
    throw std::invalid_argument("the layered mixer needs at least one layer");
  }
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer) {
      throw std::invalid_argument("the layered mixer was given a null mixer");
    }
  }
}

std::string LayeredMixer::name() const { return kLayeredMixerName; }

void LayeredMixer::transplant_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                    mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  mixer_for_each_layer_[layer_index]->transplant_block(parameters, layer_index, architecture, stream);
}

mx::array LayeredMixer::mix(const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                            const mx::array& normalized_hidden, const Gpt2ForwardOptions& options,
                            mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  return mixer_for_each_layer_[layer_index]->mix(parameters, layer_index, architecture, normalized_hidden, options, stream);
}

std::optional<MixerOutputs> LayeredMixer::mix_with_pre_projection(
    const NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
    const mx::array& normalized_hidden, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  return mixer_for_each_layer_[layer_index]->mix_with_pre_projection(parameters, layer_index, architecture,
                                                                     normalized_hidden, options, stream);
}

bool LayeredMixer::supports_attention_dropout() const {
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer->supports_attention_dropout()) {
      return false;
    }
  }
  return true;
}

bool LayeredMixer::claims_causality() const {
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (!mixer->claims_causality()) {
      return false;
    }
  }
  return true;
}

bool LayeredMixer::wants_teacher_calibration() const {
  for (const std::shared_ptr<const TokenMixer>& mixer : mixer_for_each_layer_) {
    if (mixer->wants_teacher_calibration()) {
      return true;
    }
  }
  return false;
}

void LayeredMixer::calibrate_block(NamedParameters& parameters, int layer_index, const Gpt2Architecture& architecture,
                                   const mx::array& teacher_mixer_input, const mx::array& teacher_mixer_output,
                                   mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  mixer_for_each_layer_[layer_index]->calibrate_block(parameters, layer_index, architecture, teacher_mixer_input,
                                                      teacher_mixer_output, stream);
}

std::unique_ptr<MixerDecodeState> LayeredMixer::create_decode_state(const NamedParameters& parameters, int layer_index,
                                                                    const Gpt2Architecture& architecture,
                                                                    int batch_size, mx::StreamOrDevice stream) const {
  require_layer_in_range(mixer_for_each_layer_, layer_index, architecture);
  return mixer_for_each_layer_[layer_index]->create_decode_state(parameters, layer_index, architecture, batch_size,
                                                                 stream);
}

int LayeredMixer::layer_count() const { return static_cast<int>(mixer_for_each_layer_.size()); }

const TokenMixer& LayeredMixer::mixer_for_layer(int layer_index) const {
  if (layer_index < 0 || layer_index >= layer_count()) {
    throw std::invalid_argument("layer_index " + std::to_string(layer_index) + " is outside the layered mixer");
  }
  return *mixer_for_each_layer_[layer_index];
}

}  // namespace mixbench
