#include "mixbench/log_linear_gated_deltanet/log_linear_decode_state.hpp"

#include <stdexcept>
#include <string>

#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_cascade.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

// Beyond 30 levels 2^(L-1) no longer fits an int, and no sequence here comes near 2^29 tokens.
constexpr int kMaximumLevelCount = 30;

int require_positive(int dimension, const char* dimension_name) {
  if (dimension < 1) {
    throw std::invalid_argument(std::string("log-linear decoding needs a positive ") + dimension_name);
  }
  return dimension;
}

int require_level_count(int level_count) {
  if (level_count < 1 || level_count > kMaximumLevelCount) {
    throw std::invalid_argument("log-linear decoding needs between 1 and 30 levels, got " + std::to_string(level_count));
  }
  return level_count;
}

// (B, H) -> (B, H, 1, 1, 1), to scale every level of a head.
mx::array per_head_scalar(const mx::array& per_head, mx::StreamOrDevice stream) {
  return mx::reshape(per_head, {per_head.shape(0), per_head.shape(1), 1, 1, 1}, stream);
}

// h <- alpha (h - beta k (k^T h)) on carried levels 1..L-1 and h^(0) <- beta k v^T directly.
// Level 0 is guaranteed empty here (either t == 0 or cascade just cleared it), so skipping
// level 0 in the transition avoids multiplying zeros and replacing it avoids a full-stack add.
mx::array transition_and_write_level_zero(const mx::array& level_states,
                                          const gated_deltanet::DecodeTokenInputs& token, mx::StreamOrDevice stream) {
  const mx::array written_level_zero = mx::expand_dims(
      mx::multiply(mx::expand_dims(token.write_strength, {2, 3}, stream),
                   mx::matmul(mx::expand_dims(token.key, -1, stream), mx::expand_dims(token.value, 2, stream), stream),
                   stream),
      2, stream);
  if (level_states.shape(2) == 1) {
    return written_level_zero;
  }
  const mx::Shape& state_shape = level_states.shape();
  const mx::array carried_levels =
      mx::slice(level_states, {0, 0, 1, 0, 0}, state_shape, stream);  // (B, H, L-1, d_k, d_v)
  const mx::array key_row = mx::expand_dims(token.key, {2, 3}, stream);  // (B, H, 1, 1, d_k)
  const mx::array recalled = mx::matmul(key_row, carried_levels, stream);  // (B, H, L-1, 1, d_v)
  const mx::array erased = mx::subtract(
      carried_levels,
      mx::multiply(per_head_scalar(token.write_strength, stream),
                   mx::matmul(mx::swapaxes(key_row, -1, -2, stream), recalled, stream), stream),
      stream);
  const mx::array transitioned = mx::multiply(per_head_scalar(mx::exp(token.log_decay, stream), stream), erased, stream);
  return mx::concatenate({written_level_zero, transitioned}, 2, stream);
}

// sum_l lambda^(l) h^(l)^T q, (B, H, d_v).
mx::array weighted_read(const mx::array& level_states, const gated_deltanet::DecodeTokenInputs& token,
                        mx::StreamOrDevice stream) {
  const mx::array reads = mx::squeeze(
      mx::matmul(mx::expand_dims(token.query, {2, 3}, stream), level_states, stream), 3, stream);  // (B, H, L, d_v)
  return mx::sum(mx::multiply(reads, mx::expand_dims(*token.level_weights, -1, stream), stream), 2, false, stream);
}

}  // namespace

LogLinearDecodeState::LogLinearDecodeState(int batch_size, int head_count, int key_width, int value_width,
                                           int level_count, mx::StreamOrDevice stream)
    : batch_size_(require_positive(batch_size, "batch size")),
      head_count_(require_positive(head_count, "head count")),
      key_width_(require_positive(key_width, "key width")),
      value_width_(require_positive(value_width, "value width")),
      level_count_(require_level_count(level_count)),
      stream_(stream),
      level_states_(mx::zeros({batch_size, head_count, level_count, key_width, value_width}, mx::float32, stream)) {
  mx::eval(level_states_);
}

void LogLinearDecodeState::require_step_allowed(const gated_deltanet::DecodeTokenInputs& token) const {
  const mx::Shape key_shape{batch_size_, head_count_, key_width_};
  const mx::Shape gate_shape{batch_size_, head_count_};
  if (token.query.shape() != key_shape || token.key.shape() != key_shape ||
      token.value.shape() != mx::Shape{batch_size_, head_count_, value_width_} ||
      token.log_decay.shape() != gate_shape || token.write_strength.shape() != gate_shape) {
    throw std::invalid_argument("a log-linear decode step takes (B, H, d) query, key, value and (B, H) gates");
  }
  if (!token.level_weights.has_value() ||
      token.level_weights->shape() != mx::Shape{batch_size_, head_count_, level_count_}) {
    throw std::invalid_argument("a log-linear decode step needs (B, H, " + std::to_string(level_count_) +
                                ") level weights");
  }
  if (tokens_seen_ >= (1 << (level_count_ - 1))) {
    throw std::invalid_argument(std::to_string(level_count_) + " Fenwick levels hold " +
                                std::to_string(1 << (level_count_ - 1)) + " tokens; the level set is full");
  }
  gated_deltanet::require_valid_gate_values(token.log_decay, token.write_strength);
}

mx::array LogLinearDecodeState::step(const gated_deltanet::DecodeTokenInputs& token) {
  require_step_allowed(token);
  mx::array advanced = level_states_;
  if (tokens_seen_ > 0) {
    advanced = cascade_levels(advanced, lowest_set_bit(tokens_seen_), stream_);
  }
  advanced = transition_and_write_level_zero(advanced, token, stream_);
  const mx::array output = weighted_read(advanced, token, stream_);
  mx::eval(output, advanced);
  level_states_ = advanced;
  ++tokens_seen_;
  return output;
}

}  // namespace mixbench::log_linear_gated_deltanet
