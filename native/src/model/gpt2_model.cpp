#include "mixbench/gpt2_model.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "mixbench/activations.hpp"
#include "mixbench/affine.hpp"
#include "mixbench/dropout.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// GPT-2 LayerNorm uses this epsilon. MLX's fast layer norm is the biased
// population variance, which is the same estimator.
constexpr float kLayerNormEpsilon = 1e-5f;

mx::array layer_norm(const mx::array& hidden_states, const mx::array& weight, const mx::array& bias,
                     mx::StreamOrDevice stream) {
  const mx::Dtype target_dtype = hidden_states.dtype();
  const mx::array cast_weight = weight.dtype() == target_dtype ? weight : mx::astype(weight, target_dtype, stream);
  const mx::array cast_bias = bias.dtype() == target_dtype ? bias : mx::astype(bias, target_dtype, stream);
  return mx::fast::layer_norm(hidden_states, cast_weight, cast_bias, kLayerNormEpsilon, stream);
}

void validate_token_ids(const mx::array& token_ids, const Gpt2Architecture& architecture) {
  if (token_ids.ndim() != 2 || token_ids.dtype() != mx::int32) {
    throw std::invalid_argument("token_ids must be rank-2 int32");
  }
  if (token_ids.shape(0) < 1 || token_ids.shape(1) < 1) {
    throw std::invalid_argument("token_ids must have a positive batch and sequence length");
  }
  if (token_ids.shape(1) > architecture.context_length) {
    throw std::invalid_argument("sequence length " + std::to_string(token_ids.shape(1)) +
                                " exceeds the position table of length " +
                                std::to_string(architecture.context_length));
  }
}

mx::array embed_tokens(const Gpt2Architecture& architecture, const NamedParameters& parameters,
                       const mx::array& token_ids, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  const mx::array token_embedding =
      require_parameter(parameters, "token_embedding.weight", {architecture.vocabulary_size, architecture.d_model});
  const mx::array position_embedding = require_parameter(
      parameters, "position_embedding.weight", {architecture.context_length, architecture.d_model});
  const int sequence_length = token_ids.shape(1);
  const mx::array position_ids = mx::reshape(mx::arange(sequence_length, stream), {1, sequence_length}, stream);
  const mx::array token_vectors = mx::take(token_embedding, token_ids, 0, stream);
  const mx::array position_vectors = mx::take(position_embedding, position_ids, 0, stream);
  mx::array hidden_states = mx::add(token_vectors, position_vectors, stream);
  if (hidden_states.dtype() != options.compute_dtype) {
    hidden_states = mx::astype(hidden_states, options.compute_dtype, stream);
  }
  return apply_dropout(hidden_states, options.embedding_dropout_probability, options.is_training, stream);
}

mx::array project_mlp(const Gpt2Architecture& architecture, const NamedParameters& parameters, int layer_index,
                      const mx::array& normalized, const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  const int d_model = architecture.d_model;
  const int mlp_width = architecture.mlp_width;
  const mx::array hidden = gelu_tanh(
      affine(normalized, require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_weight"),
                                           {d_model, mlp_width}),
             require_parameter(parameters, block_parameter_name(layer_index, "mlp.up_bias"), {mlp_width}), stream),
      stream);
  const mx::array projected = affine(
      hidden, require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_weight"), {mlp_width, d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "mlp.down_bias"), {d_model}), stream);
  return apply_dropout(projected, options.residual_dropout_probability, options.is_training, stream);
}

// `taps` may be null; when set, the block appends its mixer input and output.
mx::array run_block(const Gpt2ModelSpec& spec, const NamedParameters& parameters, int layer_index,
                    const mx::array& hidden_states, const Gpt2ForwardOptions& options, Gpt2MixerTaps* taps,
                    mx::StreamOrDevice stream) {
  const int d_model = spec.architecture.d_model;
  const mx::array first_normalized = layer_norm(
      hidden_states, require_parameter(parameters, block_parameter_name(layer_index, "ln_1.weight"), {d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "ln_1.bias"), {d_model}), stream);
  // The mixer applies its own output dropout, if any: GPT-2 drops the attention
  // residual, while the SPECTRE transplant (like the Python one) does not.
  std::optional<MixerOutputs> tapped_mixed;
  if (taps != nullptr) {
    tapped_mixed =
        spec.mixer->mix_with_pre_projection(parameters, layer_index, spec.architecture, first_normalized, options, stream);
  }
  const mx::array mixed =
      tapped_mixed.has_value()
          ? tapped_mixed->output
          : spec.mixer->mix(parameters, layer_index, spec.architecture, first_normalized, options, stream);
  if (taps != nullptr) {
    taps->mixer_inputs.push_back(first_normalized);
    if (tapped_mixed.has_value()) {
      taps->mixer_pre_projection_outputs.push_back(tapped_mixed->pre_projection);
    }
    taps->mixer_outputs.push_back(mixed);
  }
  const mx::array after_mixer = mx::add(hidden_states, mixed, stream);
  const mx::array second_normalized = layer_norm(
      after_mixer, require_parameter(parameters, block_parameter_name(layer_index, "ln_2.weight"), {d_model}),
      require_parameter(parameters, block_parameter_name(layer_index, "ln_2.bias"), {d_model}), stream);
  return mx::add(after_mixer, project_mlp(spec.architecture, parameters, layer_index, second_normalized, options, stream),
                 stream);
}

void validate_mixer(const Gpt2ModelSpec& spec, const Gpt2ForwardOptions& options) {
  if (!spec.mixer) {
    throw std::invalid_argument("the model spec has no token mixer");
  }
  if (options.attention_dropout_probability != 0.0f && !spec.mixer->supports_attention_dropout()) {
    throw std::invalid_argument("the " + spec.mixer->name() + " mixer has no attention weights to drop");
  }
}

mx::array run_checkpointed_block(const Gpt2ModelSpec& spec, const NamedParameters& parameters, int layer_index,
                                 const mx::array& hidden_states, const Gpt2ForwardOptions& options,
                                 mx::StreamOrDevice stream) {
  const std::string prefix = "blocks." + std::to_string(layer_index) + ".";
  std::vector<std::string> block_parameter_names;
  std::vector<mx::array> inputs;
  inputs.push_back(hidden_states);
  for (const auto& [name, value] : parameters) {
    if (name.starts_with(prefix)) {
      block_parameter_names.push_back(name);
      inputs.push_back(value);
    }
  }
  const bool uses_dropout = options.residual_dropout_probability > 0.0f || options.attention_dropout_probability > 0.0f;
  // Draw the per-block PRNG key via mx::random::bits (implemented inside libmlx.dylib) rather than
  // KeySequence::default_().next(): KeySequence::default_() is an inline header method holding a
  // static thread_local instance, which on macOS Mach-O two-level namespace instantiates a second
  // unseeded KeySequence outside libmlx.dylib that mx::random::seed() never resets.
  const mx::array block_key =
      uses_dropout ? mx::random::bits({2}, 4, std::nullopt, stream) : mx::array(0, mx::uint32);
  auto block_fn = [spec, layer_index, options, stream, block_parameter_names = std::move(block_parameter_names),
                   uses_dropout, block_key](const std::vector<mx::array>& args) -> std::vector<mx::array> {
    NamedParameters block_parameters;
    for (std::size_t i = 0; i < block_parameter_names.size(); ++i) {
      block_parameters.insert_or_assign(block_parameter_names[i], args[i + 1]);
    }
    if (uses_dropout) {
      const ScopedDropoutKey dropout_scope(block_key, stream);
      return {run_block(spec, block_parameters, layer_index, args[0], options, nullptr, stream)};
    }
    return {run_block(spec, block_parameters, layer_index, args[0], options, nullptr, stream)};
  };
  return mx::checkpoint(std::move(block_fn))(inputs).at(0);
}

mx::array forward_hidden_states(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                const mx::array& token_ids, const Gpt2ForwardOptions& options, Gpt2MixerTaps* taps,
                                mx::StreamOrDevice stream) {
  validate_token_ids(token_ids, spec.architecture);
  validate_mixer(spec, options);
  mx::array hidden_states = embed_tokens(spec.architecture, parameters, token_ids, options, stream);
  const bool checkpoint_blocks = options.is_training && options.gradient_checkpointing && taps == nullptr;
  for (int layer_index = 0; layer_index < spec.architecture.layer_count; ++layer_index) {
    hidden_states = checkpoint_blocks
                        ? run_checkpointed_block(spec, parameters, layer_index, hidden_states, options, stream)
                        : run_block(spec, parameters, layer_index, hidden_states, options, taps, stream);
  }
  const int d_model = spec.architecture.d_model;
  return layer_norm(hidden_states, require_parameter(parameters, "final_layer_norm.weight", {d_model}),
                    require_parameter(parameters, "final_layer_norm.bias", {d_model}), stream);
}

mx::array project_lm_head(const Gpt2Architecture& architecture, const NamedParameters& parameters,
                          const mx::array& normalized_hidden, mx::StreamOrDevice stream) {
  const mx::array token_embedding =
      require_parameter(parameters, "token_embedding.weight", {architecture.vocabulary_size, architecture.d_model});
  const mx::Dtype target_dtype = normalized_hidden.dtype();
  const mx::array cast_embedding =
      token_embedding.dtype() == target_dtype ? token_embedding : mx::astype(token_embedding, target_dtype, stream);
  // The language-model head is tied to the token embedding and has no bias.
  return mx::matmul(normalized_hidden, mx::transpose(cast_embedding, stream), stream);
}

mx::array forward_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters, const mx::array& token_ids,
                         const Gpt2ForwardOptions& options, Gpt2MixerTaps* taps, mx::StreamOrDevice stream) {
  const mx::array hidden_states = forward_hidden_states(spec, parameters, token_ids, options, taps, stream);
  return project_lm_head(spec.architecture, parameters, hidden_states, stream);
}

}  // namespace

mx::array gpt2_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters, const mx::array& token_ids,
                      const Gpt2ForwardOptions& options, mx::StreamOrDevice stream) {
  return forward_logits(spec, parameters, token_ids, options, nullptr, stream);
}

mx::array gpt2_last_position_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                    const mx::array& token_ids, const Gpt2ForwardOptions& options,
                                    mx::StreamOrDevice stream) {
  const mx::array hidden_states = forward_hidden_states(spec, parameters, token_ids, options, nullptr, stream);
  const int sequence_length = hidden_states.shape(1);
  const mx::array final_hidden = mx::slice(hidden_states, {0, sequence_length - 1, 0},
                                           {hidden_states.shape(0), sequence_length, spec.architecture.d_model}, stream);
  return project_lm_head(spec.architecture, parameters, final_hidden, stream);
}

Gpt2TappedForward gpt2_logits_with_mixer_taps(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                              const mx::array& token_ids, const Gpt2ForwardOptions& options,
                                              mx::StreamOrDevice stream) {
  Gpt2MixerTaps taps;
  mx::array logits = forward_logits(spec, parameters, token_ids, options, &taps, stream);
  return Gpt2TappedForward{std::move(logits), std::move(taps)};
}

mx::array language_model_mean_nll(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                  const mx::array& token_ids, const Gpt2ForwardOptions& options,
                                  mx::StreamOrDevice stream) {
  if (token_ids.ndim() != 2 || token_ids.shape(1) < 2) {
    throw std::invalid_argument("next-token loss needs a sequence of length at least 2");
  }
  // Slice off the unused final position before the 50,257-wide LM head projection
  // to avoid computing an unused logits row and its gradient.
  const mx::array hidden_states = forward_hidden_states(spec, parameters, token_ids, options, nullptr, stream);
  const int batch_size = token_ids.shape(0);
  const int sequence_length = token_ids.shape(1);
  const mx::array next_hidden =
      mx::slice(hidden_states, {0, 0, 0}, {batch_size, sequence_length - 1, spec.architecture.d_model}, stream);
  const mx::array next_logits = project_lm_head(spec.architecture, parameters, next_hidden, stream);
  const mx::array next_tokens = mx::slice(token_ids, {0, 1}, {batch_size, sequence_length}, stream);
  return mx::mean(mx::astype(mx::fast::cross_entropy(next_logits, next_tokens, stream), mx::float32, stream), stream);
}

Gpt2DecodeSession::Gpt2DecodeSession(Gpt2ModelSpec spec, NamedParameters parameters,
                                     std::vector<std::unique_ptr<MixerDecodeState>> layer_states, int batch_size,
                                     mx::StreamOrDevice stream)
    : spec_(std::move(spec)),
      parameters_(std::move(parameters)),
      layer_states_(std::move(layer_states)),
      batch_size_(batch_size),
      stream_(stream) {}

std::unique_ptr<Gpt2DecodeSession> Gpt2DecodeSession::create(const Gpt2ModelSpec& spec,
                                                             const NamedParameters& parameters, int batch_size,
                                                             mx::StreamOrDevice stream) {
  if (!spec.mixer || batch_size < 1) {
    return nullptr;
  }
  std::vector<std::unique_ptr<MixerDecodeState>> layer_states;
  layer_states.reserve(static_cast<std::size_t>(spec.architecture.layer_count));
  for (int layer_index = 0; layer_index < spec.architecture.layer_count; ++layer_index) {
    std::unique_ptr<MixerDecodeState> state =
        spec.mixer->create_decode_state(parameters, layer_index, spec.architecture, batch_size, stream);
    if (!state) {
      return nullptr;
    }
    layer_states.push_back(std::move(state));
  }
  return std::unique_ptr<Gpt2DecodeSession>(
      new Gpt2DecodeSession(spec, parameters, std::move(layer_states), batch_size, stream));
}

mx::array Gpt2DecodeSession::step_logits(const mx::array& token_ids) {
  if (token_ids.ndim() != 2 || token_ids.dtype() != mx::int32 || token_ids.shape(0) != batch_size_ ||
      token_ids.shape(1) != 1) {
    throw std::invalid_argument("Gpt2DecodeSession::step_logits expects (batch, 1) int32 token ids");
  }
  if (tokens_seen_ >= spec_.architecture.context_length) {
    throw std::invalid_argument("decode session reached the model's context length of " +
                                std::to_string(spec_.architecture.context_length));
  }
  const int d_model = spec_.architecture.d_model;
  const mx::array token_embedding =
      require_parameter(parameters_, "token_embedding.weight", {spec_.architecture.vocabulary_size, d_model});
  const mx::array position_embedding =
      require_parameter(parameters_, "position_embedding.weight", {spec_.architecture.context_length, d_model});
  const mx::array token_vector = mx::squeeze(mx::take(token_embedding, token_ids, 0, stream_), 1, stream_);
  const mx::array position_vector =
      mx::take(position_embedding, mx::array({tokens_seen_}, {1}, mx::int32), 0, stream_);
  mx::array hidden_token = mx::add(token_vector, position_vector, stream_);  // (B, d_model)
  const Gpt2ForwardOptions eval_options;
  for (int layer_index = 0; layer_index < spec_.architecture.layer_count; ++layer_index) {
    const mx::array first_normalized = layer_norm(
        hidden_token, require_parameter(parameters_, block_parameter_name(layer_index, "ln_1.weight"), {d_model}),
        require_parameter(parameters_, block_parameter_name(layer_index, "ln_1.bias"), {d_model}), stream_);
    const mx::array mixed = layer_states_[static_cast<std::size_t>(layer_index)]->step(first_normalized);
    const mx::array after_mixer = mx::add(hidden_token, mixed, stream_);
    const mx::array second_normalized = layer_norm(
        after_mixer, require_parameter(parameters_, block_parameter_name(layer_index, "ln_2.weight"), {d_model}),
        require_parameter(parameters_, block_parameter_name(layer_index, "ln_2.bias"), {d_model}), stream_);
    hidden_token = mx::add(
        after_mixer, project_mlp(spec_.architecture, parameters_, layer_index, second_normalized, eval_options, stream_),
        stream_);
  }
  const mx::array final_hidden =
      layer_norm(hidden_token, require_parameter(parameters_, "final_layer_norm.weight", {d_model}),
                 require_parameter(parameters_, "final_layer_norm.bias", {d_model}), stream_);
  const mx::array logits = project_lm_head(spec_.architecture, parameters_, final_hidden, stream_);
  // Single GPU sync barrier per token across all layers' recurrent/KV states and output logits.
  std::vector<mx::array> to_evaluate;
  to_evaluate.push_back(logits);
  for (const std::unique_ptr<MixerDecodeState>& state : layer_states_) {
    const std::vector<mx::array> tensors = state->state_tensors();
    to_evaluate.insert(to_evaluate.end(), tensors.begin(), tensors.end());
  }
  mx::eval(to_evaluate);
  ++tokens_seen_;
  return logits;
}

std::size_t Gpt2DecodeSession::total_state_bytes() const {
  std::size_t total_bytes = 0;
  for (const std::unique_ptr<MixerDecodeState>& state : layer_states_) {
    total_bytes += state->state_bytes();
  }
  return total_bytes;
}

}  // namespace mixbench
