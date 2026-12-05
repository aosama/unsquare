#include "mixbench/hedgehog_linear_attention/hedgehog_decode_state.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mixbench/hedgehog_linear_attention/feature_map.hpp"

namespace mx = mlx::core;

namespace mixbench::hedgehog_linear_attention {

namespace {

const HedgehogHeadParameters& validated_parameters(const HedgehogHeadParameters& head_parameters, int window_size,
                                                   int sink_token_count, int batch_size, int head_width) {
  if (window_size < 1 || batch_size < 1 || head_width < 1) {
    throw std::invalid_argument("decoding needs a positive window, batch size and head width");
  }
  if (sink_token_count < 0) {
    throw std::invalid_argument("decoding needs a sink count >= 0");
  }
  const mx::Shape& feature_map_shape = head_parameters.query_feature_map_weight.shape();
  if (feature_map_shape.size() != 3 || feature_map_shape[0] < 1 || feature_map_shape[1] != head_width ||
      feature_map_shape[2] != head_width || head_parameters.key_feature_map_weight.shape() != feature_map_shape ||
      head_parameters.window_gate_logit.shape() != mx::Shape{feature_map_shape[0]}) {
    throw std::invalid_argument("the decode parameters must be (H >= 1, d, d) feature maps and an (H) gate logit");
  }
  return head_parameters;
}

}  // namespace

HedgehogDecodeState::HedgehogDecodeState(const HedgehogHeadParameters& head_parameters, int window_size,
                                         int sink_token_count, int batch_size, int head_width,
                                         mx::StreamOrDevice stream)
    : head_parameters_(validated_parameters(head_parameters, window_size, sink_token_count, batch_size, head_width)),
      cache_(window_size, sink_token_count, batch_size, head_parameters.window_gate_logit.shape(0), head_width, stream),
      stream_(stream),
      window_gate_(mx::reshape(mx::sigmoid(head_parameters_.window_gate_logit, stream),
                               {1, head_parameters.window_gate_logit.shape(0), 1, 1}, stream)),
      linear_state_(mx::zeros({batch_size, cache_.head_count(), 2 * head_width, head_width}, mx::float32, stream)),
      linear_norm_(mx::zeros({batch_size, cache_.head_count(), 2 * head_width}, mx::float32, stream)) {
  mx::eval(window_gate_, linear_state_, linear_norm_);
}

void HedgehogDecodeState::fold_evicted_into_linear_state(const RingSinkKvCache::EvictedEntry& evicted) {
  const mx::array leaving_features =
      hedgehog_feature_map(evicted.key, head_parameters_.key_feature_map_weight, stream_);  // (B, H, 1, d_phi)
  const mx::array outer_product = mx::matmul(mx::swapaxes(leaving_features, -1, -2, stream_), evicted.value, stream_);
  linear_state_ = mx::add(linear_state_, outer_product, stream_);
  linear_norm_ = mx::add(linear_norm_, mx::squeeze(leaving_features, 2, stream_), stream_);
}

mx::array HedgehogDecodeState::step(const mx::array& query, const mx::array& key, const mx::array& value) {
  const mx::Shape expected_shape{cache_.batch_size(), cache_.head_count(), cache_.head_width()};
  if (query.shape() != expected_shape || key.shape() != expected_shape || value.shape() != expected_shape) {
    throw std::invalid_argument("a decode step takes query, key and value of shape (B, H, head_width)");
  }
  const bool has_linear_keys =
      static_cast<long long>(cache_.tokens_seen()) >= static_cast<long long>(cache_.window_size()) + cache_.sink_token_count();
  if (const auto evicted = cache_.append(key, value)) {
    fold_evicted_into_linear_state(*evicted);
  }
  const mx::array query_row = mx::expand_dims(query, 2, stream_);
  const float window_logit_scale = 1.0f / std::sqrt(static_cast<float>(cache_.head_width()));
  const WindowedAttentionSums window = cache_.attend_shifted_sums(query_row, window_logit_scale);
  mx::array output = mx::divide(window.numerator, window.denominator, stream_);
  if (has_linear_keys) {
    const mx::array query_features = hedgehog_feature_map(query_row, head_parameters_.query_feature_map_weight, stream_);
    const mx::array numerator = mx::add(mx::multiply(window_gate_, window.numerator, stream_),
                                        mx::matmul(query_features, linear_state_, stream_), stream_);
    const mx::array denominator =
        mx::add(mx::multiply(window_gate_, window.denominator, stream_),
                mx::matmul(query_features, mx::expand_dims(linear_norm_, -1, stream_), stream_), stream_);
    output = mx::divide(numerator, denominator, stream_);
  }
  output = mx::squeeze(output, 2, stream_);
  std::vector<mx::array> eval_list = cache_.state_tensors();
  eval_list.push_back(output);
  eval_list.push_back(linear_state_);
  eval_list.push_back(linear_norm_);
  mx::eval(eval_list);
  return output;
}

}  // namespace mixbench::hedgehog_linear_attention
