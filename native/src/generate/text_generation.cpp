#include "mixbench/text_generation.hpp"

#include <chrono>
#include <stdexcept>
#include <string>

#include "mixbench/elapsed_time.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

void require_generation_inputs(const Gpt2ModelSpec& spec, const std::vector<std::int32_t>& prompt_token_ids,
                               int max_new_tokens) {
  if (prompt_token_ids.empty()) {
    throw std::invalid_argument("a generation prompt must hold at least one token");
  }
  if (static_cast<int>(prompt_token_ids.size()) > spec.architecture.context_length) {
    throw std::invalid_argument("the prompt has " + std::to_string(prompt_token_ids.size()) +
                                " tokens, more than the model's " + std::to_string(spec.architecture.context_length) +
                                " positions");
  }
  if (max_new_tokens < 1) {
    throw std::invalid_argument("max_new_tokens must be at least 1");
  }
  for (const std::int32_t token_id : prompt_token_ids) {
    if (token_id < 0 || token_id >= spec.architecture.vocabulary_size) {
      throw std::invalid_argument("generation prompt token id " + std::to_string(token_id) +
                                  " is outside [0, " + std::to_string(spec.architecture.vocabulary_size) + ")");
    }
  }
}

std::vector<float> logits_row_to_host(const mx::array& final_logits, int vocabulary_size, mx::StreamOrDevice stream) {
  const mx::array last_row = mx::contiguous(
      mx::astype(mx::reshape(final_logits, {vocabulary_size}, stream), mx::float32, stream), false, stream);
  mx::eval(last_row);
  return std::vector<float>(last_row.data<float>(), last_row.data<float>() + last_row.size());
}

// Fallback full forward over the context when a mixer has no incremental MixerDecodeState.
std::vector<float> last_position_logits(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                        const std::vector<std::int32_t>& context_token_ids, mx::StreamOrDevice stream) {
  const int context_length = static_cast<int>(context_token_ids.size());
  const mx::array context_tokens =
      mx::copy(mx::array(context_token_ids.begin(), {1, context_length}, mx::int32), stream);
  const mx::array final_logits =
      gpt2_last_position_logits(spec, parameters, context_tokens, Gpt2ForwardOptions{}, stream);
  return logits_row_to_host(final_logits, final_logits.shape(2), stream);
}

GeneratedContinuation generate_with_decode_session(Gpt2DecodeSession& session, const Gpt2ModelSpec& spec,
                                                   const std::vector<std::int32_t>& prompt_token_ids,
                                                   int max_new_tokens, NextTokenSampler& sampler,
                                                   GenerationProgressObserver* progress_observer,
                                                   mx::StreamOrDevice stream) {
  const auto decode_started = std::chrono::steady_clock::now();
  const int vocabulary_size = spec.architecture.vocabulary_size;
  mx::array latest_logits = mx::zeros({1, vocabulary_size}, mx::float32, stream);
  for (const std::int32_t prompt_token_id : prompt_token_ids) {
    const mx::array single_token = mx::copy(mx::array({prompt_token_id}, {1, 1}, mx::int32), stream);
    latest_logits = session.step_logits(single_token);
  }
  GeneratedContinuation continuation;
  while (true) {
    if (static_cast<int>(continuation.token_ids.size()) >= max_new_tokens) {
      continuation.stop_reason = GenerationStopReason::MaxNewTokens;
      continuation.decode_seconds = seconds_since(decode_started);
      continuation.state_bytes = session.total_state_bytes();
      return continuation;
    }
    if (session.tokens_seen() >= spec.architecture.context_length) {
      continuation.stop_reason = GenerationStopReason::ContextFull;
      continuation.decode_seconds = seconds_since(decode_started);
      continuation.state_bytes = session.total_state_bytes();
      return continuation;
    }
    const std::vector<float> next_token_logits = logits_row_to_host(latest_logits, vocabulary_size, stream);
    const std::int32_t next_token_id = sampler.choose_next_token(next_token_logits);
    continuation.token_ids.push_back(next_token_id);
    if (progress_observer != nullptr) {
      progress_observer->on_token_generated();
    }
    if (static_cast<int>(continuation.token_ids.size()) < max_new_tokens &&
        session.tokens_seen() < spec.architecture.context_length) {
      const mx::array single_token = mx::copy(mx::array({next_token_id}, {1, 1}, mx::int32), stream);
      latest_logits = session.step_logits(single_token);
    }
  }
}

}  // namespace

GeneratedContinuation generate_continuation(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                            const std::vector<std::int32_t>& prompt_token_ids, int max_new_tokens,
                                            NextTokenSampler& sampler, GenerationProgressObserver* progress_observer,
                                            mx::StreamOrDevice stream) {
  require_generation_inputs(spec, prompt_token_ids, max_new_tokens);
  if (std::unique_ptr<Gpt2DecodeSession> session = Gpt2DecodeSession::create(spec, parameters, 1, stream)) {
    return generate_with_decode_session(*session, spec, prompt_token_ids, max_new_tokens, sampler, progress_observer,
                                        stream);
  }
  const auto decode_started = std::chrono::steady_clock::now();
  std::vector<std::int32_t> context_token_ids = prompt_token_ids;
  GeneratedContinuation continuation;
  while (true) {
    if (static_cast<int>(continuation.token_ids.size()) >= max_new_tokens) {
      continuation.stop_reason = GenerationStopReason::MaxNewTokens;
      continuation.decode_seconds = seconds_since(decode_started);
      return continuation;
    }
    if (static_cast<int>(context_token_ids.size()) >= spec.architecture.context_length) {
      continuation.stop_reason = GenerationStopReason::ContextFull;
      continuation.decode_seconds = seconds_since(decode_started);
      return continuation;
    }
    const std::vector<float> next_token_logits = last_position_logits(spec, parameters, context_token_ids, stream);
    const std::int32_t next_token_id = sampler.choose_next_token(next_token_logits);
    context_token_ids.push_back(next_token_id);
    continuation.token_ids.push_back(next_token_id);
    if (progress_observer != nullptr) {
      progress_observer->on_token_generated();
    }
  }
}

}  // namespace mixbench
