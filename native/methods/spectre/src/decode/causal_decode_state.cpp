#include "mixbench/spectre/causal_decode_state.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "mixbench/affine.hpp"

namespace mx = mlx::core;

namespace mixbench::spectre {

namespace {

void validate_construction(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters,
                           int batch_size) {
  validate_spectre_layer_parameters(layer_config, parameters);
  if (layer_config.gate_pooling == GatePooling::WholeWindowLegacy) {
    throw std::invalid_argument("the legacy whole-window gate cannot decode token by token");
  }
  if (batch_size < 1) {
    throw std::invalid_argument("batch_size must be >= 1, got " + std::to_string(batch_size));
  }
}

// Ring slots holding the values at lags 0, 1, ..., N-1 behind position t, in that order,
// so slot i pairs with kernel tap i. Slots that were never written are zero, which is
// exactly the zero signal before position 0.
mx::array lag_ordered_slots(int position, int ring_length) {
  std::vector<int> slots(ring_length);
  for (int lag = 0; lag < ring_length; ++lag) {
    slots[lag] = ((position - lag) % ring_length + ring_length) % ring_length;
  }
  return mx::array(slots.begin(), mx::Shape{ring_length}, mx::int32);
}

}  // namespace

CausalDecodeState::CausalDecodeState(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters,
                                     int batch_size, mx::StreamOrDevice stream)
    : layer_config_(layer_config),
      parameters_(parameters),
      batch_size_(batch_size),
      stream_(stream),
      chunk_length_(0),
      d_head_(0),
      value_ring_(0.0f),
      query_sum_(0.0f),
      current_kernel_(0.0f) {
  validate_construction(layer_config, parameters, batch_size);
  chunk_length_ = layer_config.n_fft / layer_config.causal_chunk_count;
  d_head_ = layer_config.d_model / layer_config.head_count;
  value_ring_ = mx::zeros({batch_size, layer_config.head_count, layer_config.n_fft, d_head_}, mx::float32, stream);
  query_sum_ = mx::zeros({batch_size, layer_config.d_model}, mx::float32, stream);
  current_kernel_ = mx::zeros({batch_size, layer_config.head_count, layer_config.n_fft}, mx::float32, stream);
}

// The descriptor of the chunk starting at position t is the mean of all queries at positions < t
// (zero for t = 0), then gate -> kernel exactly as in the training forward.
void CausalDecodeState::recompute_chunk_kernel() {
  const int head_count = layer_config_.head_count;
  mx::array descriptor = mx::zeros({batch_size_, layer_config_.d_model}, mx::float32, stream_);
  if (tokens_seen_ > 0) {
    descriptor = mx::divide(query_sum_, mx::array(static_cast<float>(tokens_seen_)), stream_);
  }
  const mx::array per_head = mx::transpose(
      mx::reshape(descriptor, {batch_size_, head_count, d_head_}, stream_), {1, 0, 2}, stream_);  // (H, B, d)
  const mx::array spectral_gate = compute_spectral_gate(parameters_.gate, per_head, stream_);     // (H, B, F)
  const mx::array head_kernels =
      mx::fft::irfft(spectral_gate, layer_config_.n_fft, -1, mx::fft::FFTNorm::Backward, stream_);  // (H, B, N)
  current_kernel_ = mx::transpose(head_kernels, {1, 0, 2}, stream_);                                // (B, H, N)
}

mx::array CausalDecodeState::step(const mx::array& token_hidden_state) {
  if (token_hidden_state.ndim() != 2 || token_hidden_state.shape(0) != batch_size_ ||
      token_hidden_state.shape(1) != layer_config_.d_model) {
    throw std::invalid_argument("token_hidden_state must be (" + std::to_string(batch_size_) + ", " +
                                std::to_string(layer_config_.d_model) + ")");
  }
  if (token_hidden_state.dtype() != mx::float32) {
    throw std::invalid_argument("token_hidden_state must be float32");
  }
  const int head_count = layer_config_.head_count;
  const int ring_length = layer_config_.n_fft;
  const int position = tokens_seen_;

  const mx::array query = affine(token_hidden_state, parameters_.query_weight, parameters_.query_bias, stream_);
  const mx::array value = affine(token_hidden_state, parameters_.value_weight, parameters_.value_bias, stream_);

  // At a chunk boundary the kernel comes from the queries strictly before this token, so it is
  // computed before this token's query joins the running sum.
  if (position % chunk_length_ == 0) {
    recompute_chunk_kernel();
  }

  const int slot = position % ring_length;
  const mx::array value_row = mx::reshape(value, {batch_size_, head_count, 1, d_head_}, stream_);
  value_ring_ = mx::slice_update(value_ring_, value_row, mx::Shape{0, 0, slot, 0},
                                 mx::Shape{batch_size_, head_count, slot + 1, d_head_}, stream_);
  query_sum_ = mx::add(query_sum_, query, stream_);

  const mx::array lag_ordered_values = mx::take(value_ring_, lag_ordered_slots(position, ring_length), 2, stream_);
  const mx::array mixed = mx::sum(
      mx::multiply(lag_ordered_values, mx::expand_dims(current_kernel_, 3, stream_), stream_), 2, false, stream_);  // (B, H, d)
  const mx::array output = affine(mx::reshape(mixed, {batch_size_, layer_config_.d_model}, stream_),
                                  parameters_.output_weight, parameters_.output_bias, stream_);
  // Evaluate now: MLX is lazy, and without this the graph would grow with every decoded token (trap 11).
  mx::eval({value_ring_, query_sum_, current_kernel_, output});
  ++tokens_seen_;
  return output;
}

}  // namespace mixbench::spectre
