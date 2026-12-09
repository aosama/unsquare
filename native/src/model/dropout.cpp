#include "mixbench/dropout.hpp"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace mx = mlx::core;

namespace mixbench {

namespace {

thread_local std::optional<mx::array> g_dropout_key;
thread_local mx::StreamOrDevice g_dropout_key_stream = {};

}  // namespace

ScopedDropoutKey::ScopedDropoutKey(mx::array key, mx::StreamOrDevice stream)
    : previous_key_(std::move(g_dropout_key)), previous_stream_(g_dropout_key_stream) {
  g_dropout_key = std::move(key);
  g_dropout_key_stream = stream;
}

ScopedDropoutKey::~ScopedDropoutKey() {
  g_dropout_key = std::move(previous_key_);
  g_dropout_key_stream = previous_stream_;
}

mx::array apply_dropout(const mx::array& activations, float drop_probability, bool is_training,
                        mx::StreamOrDevice stream) {
  if (!(drop_probability >= 0.0f && drop_probability < 1.0f)) {
    throw std::invalid_argument("dropout probability must be in [0, 1), got " + std::to_string(drop_probability));
  }
  // Eval, and a rate of zero, must be bit-exact with the input. The parity
  // fixtures and the resume test depend on that, not on a draw that happens to keep everything.
  if (!is_training || drop_probability == 0.0f) {
    return activations;
  }
  const float keep_probability = 1.0f - drop_probability;
  std::optional<mx::array> draw_key;
  if (g_dropout_key.has_value()) {
    const auto [next_key, current_key] = mx::random::split(*g_dropout_key, g_dropout_key_stream);
    g_dropout_key = next_key;
    draw_key = current_key;
  }
  const mx::array keep_mask =
      mx::astype(mx::random::bernoulli(mx::array(keep_probability), activations.shape(), draw_key, stream),
                 activations.dtype(), stream);
  const mx::array kept = mx::multiply(keep_mask, activations, stream);
  return mx::multiply(kept, mx::array(1.0f / keep_probability, activations.dtype()), stream);
}

}  // namespace mixbench
