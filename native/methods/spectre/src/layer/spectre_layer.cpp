#include "mixbench/spectre/spectre_layer.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "mixbench/affine.hpp"
#include "mixbench/causal_fft.hpp"
#include "mixbench/spectre/causal_convolution.hpp"
#include "mixbench/spectre/causal_query_pool.hpp"
#include "mixbench/spectre/chunk_layout.hpp"
#include "mixbench/parameter_initializers.hpp"

namespace mx = mlx::core;

namespace mixbench::spectre {

namespace {

int d_head_of(const SpectreLayerConfig& layer_config) { return layer_config.d_model / layer_config.head_count; }

int bin_count_of(const SpectreLayerConfig& layer_config) { return layer_config.n_fft / 2 + 1; }

// The chunk layout the config asks for: legacy is the whole-window layout (count 0).
ChunkLayout layout_for(const SpectreLayerConfig& layer_config, int sequence_length) {
  const int layout_chunk_count =
      layer_config.gate_pooling == GatePooling::WholeWindowLegacy ? 0 : layer_config.causal_chunk_count;
  return make_chunk_layout(sequence_length, layer_config.n_fft, layout_chunk_count);
}

// (B, n, H*d) -> (H*B, n, d): heads become part of the batch so one FFT call serves them all.
mx::array split_heads_into_batch(const mx::array& projected, int head_count, mx::StreamOrDevice stream) {
  const int batch_size = projected.shape(0);
  const int sequence_length = projected.shape(1);
  const int d_head = projected.shape(2) / head_count;
  const mx::array by_head = mx::reshape(projected, {batch_size, sequence_length, head_count, d_head}, stream);
  const mx::array head_major = mx::transpose(by_head, {2, 0, 1, 3}, stream);  // (H, B, n, d)
  return mx::reshape(head_major, {head_count * batch_size, sequence_length, d_head}, stream);
}

// (H*B, n, d) -> (B, n, H*d)
mx::array merge_heads_from_batch(const mx::array& mixed, int head_count, int batch_size, mx::StreamOrDevice stream) {
  const int sequence_length = mixed.shape(1);
  const int d_head = mixed.shape(2);
  const mx::array head_major = mx::reshape(mixed, {head_count, batch_size, sequence_length, d_head}, stream);
  const mx::array batch_major = mx::transpose(head_major, {1, 2, 0, 3}, stream);  // (B, n, H, d)
  return mx::reshape(batch_major, {batch_size, sequence_length, head_count * d_head}, stream);
}

// Per-head gate descriptors (H, B*K, d) from the queries (B, n, H*d) and the chunk layout.
mx::array per_head_pooled_queries(const mx::array& queries, const ChunkLayout& layout, int head_count,
                                  mx::StreamOrDevice stream) {
  const int batch_size = queries.shape(0);
  const int d_head = queries.shape(2) / head_count;
  const mx::array pools = causal_query_pools(queries, layout, stream);  // (B, K, H*d)
  const int chunk_count = pools.shape(1);
  const mx::array by_head = mx::reshape(pools, {batch_size, chunk_count, head_count, d_head}, stream);
  const mx::array head_major = mx::transpose(by_head, {2, 0, 1, 3}, stream);  // (H, B, K, d)
  return mx::reshape(head_major, {head_count, batch_size * chunk_count, d_head}, stream);
}

void validate_forward_arguments(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters,
                                const mx::array& hidden_states) {
  validate_spectre_layer_parameters(layer_config, parameters);
  if (hidden_states.ndim() != 3 || hidden_states.shape(2) != layer_config.d_model) {
    throw std::invalid_argument("hidden_states must be (B, n, d_model = " + std::to_string(layer_config.d_model) + ")");
  }
  if (hidden_states.dtype() != mx::float32) {
    throw std::invalid_argument("hidden_states must be float32");
  }
}

const mx::array& find_layer_tensor(const NamedParameters& named_parameters, const std::string& prefix,
                                   const std::string& tensor_name, const mx::Shape& expected_shape) {
  return require_parameter(named_parameters, prefixed_name(prefix, tensor_name), expected_shape);
}

}  // namespace

void validate_spectre_layer_parameters(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters) {
  validate_spectre_layer_config(layer_config);
  const int projection_width = layer_config.head_count * d_head_of(layer_config);
  const bool projections_match = parameters.query_weight.shape() == mx::Shape{layer_config.d_model, projection_width} &&
                                 parameters.value_weight.shape() == mx::Shape{layer_config.d_model, projection_width} &&
                                 parameters.output_weight.shape() == mx::Shape{layer_config.d_model, layer_config.d_model};
  const bool gate_matches =
      parameters.gate.layer_norm_weight.shape() == mx::Shape{layer_config.head_count, d_head_of(layer_config)} &&
      parameters.gate.output_weight.ndim() == 3 &&
      parameters.gate.output_weight.shape(2) == 2 * bin_count_of(layer_config);
  if (!projections_match || !gate_matches) {
    throw std::invalid_argument("layer parameters do not match the layer config");
  }
}

NamedParameters to_named_parameters(const SpectreLayerParameters& parameters) {
  return NamedParameters{
      {"query_weight", parameters.query_weight},
      {"query_bias", parameters.query_bias},
      {"value_weight", parameters.value_weight},
      {"value_bias", parameters.value_bias},
      {"output_weight", parameters.output_weight},
      {"output_bias", parameters.output_bias},
      {"gate.layer_norm_weight", parameters.gate.layer_norm_weight},
      {"gate.layer_norm_bias", parameters.gate.layer_norm_bias},
      {"gate.hidden_weight", parameters.gate.hidden_weight},
      {"gate.hidden_bias", parameters.gate.hidden_bias},
      {"gate.output_weight", parameters.gate.output_weight},
      {"gate.output_bias", parameters.gate.output_bias},
      {"gate.modrelu_bias", parameters.gate.modrelu_bias},
  };
}

SpectreLayerParameters spectre_layer_parameters_from_named(const NamedParameters& named_parameters,
                                                           const std::string& prefix,
                                                           const SpectreLayerConfig& layer_config) {
  validate_spectre_layer_config(layer_config);
  const int d_model = layer_config.d_model;
  const int head_count = layer_config.head_count;
  const int d_head = d_head_of(layer_config);
  const int hidden = layer_config.gate_hidden_width;
  const int bins = bin_count_of(layer_config);
  return SpectreLayerParameters{
      find_layer_tensor(named_parameters, prefix, "query_weight", {d_model, head_count * d_head}),
      find_layer_tensor(named_parameters, prefix, "query_bias", {head_count * d_head}),
      find_layer_tensor(named_parameters, prefix, "value_weight", {d_model, head_count * d_head}),
      find_layer_tensor(named_parameters, prefix, "value_bias", {head_count * d_head}),
      find_layer_tensor(named_parameters, prefix, "output_weight", {d_model, d_model}),
      find_layer_tensor(named_parameters, prefix, "output_bias", {d_model}),
      SpectralGateParameters{
          find_layer_tensor(named_parameters, prefix, "gate.layer_norm_weight", {head_count, d_head}),
          find_layer_tensor(named_parameters, prefix, "gate.layer_norm_bias", {head_count, d_head}),
          find_layer_tensor(named_parameters, prefix, "gate.hidden_weight", {head_count, d_head, hidden}),
          find_layer_tensor(named_parameters, prefix, "gate.hidden_bias", {head_count, hidden}),
          find_layer_tensor(named_parameters, prefix, "gate.output_weight", {head_count, hidden, 2 * bins}),
          find_layer_tensor(named_parameters, prefix, "gate.output_bias", {head_count, 2 * bins}),
          find_layer_tensor(named_parameters, prefix, "gate.modrelu_bias", {head_count, bins}),
      },
  };
}

SpectreLayerParameters make_spectre_layer_parameters(const SpectreLayerConfig& layer_config, unsigned seed,
                                                     mx::StreamOrDevice stream) {
  validate_spectre_layer_config(layer_config);
  const int d_model = layer_config.d_model;
  const int projection_width = layer_config.head_count * d_head_of(layer_config);
  return SpectreLayerParameters{
      xavier_uniform({d_model, projection_width}, d_model, d_head_of(layer_config), seed, stream),
      mx::zeros({projection_width}, mx::float32, stream),
      xavier_uniform({d_model, projection_width}, d_model, d_head_of(layer_config), seed + 1, stream),
      mx::zeros({projection_width}, mx::float32, stream),
      fan_in_uniform({d_model, d_model}, d_model, seed + 2, stream),
      fan_in_uniform({d_model}, d_model, seed + 3, stream),
      make_all_pass_gate_parameters(layer_config.head_count, d_head_of(layer_config), layer_config.gate_hidden_width,
                                    layer_config.n_fft, seed + 4, stream),
  };
}

mx::array spectre_layer_forward(const SpectreLayerConfig& layer_config, const SpectreLayerParameters& parameters,
                                const mx::array& hidden_states, mx::StreamOrDevice stream) {
  validate_forward_arguments(layer_config, parameters, hidden_states);
  const int batch_size = hidden_states.shape(0);
  const int head_count = layer_config.head_count;
  const ChunkLayout layout = layout_for(layer_config, hidden_states.shape(1));

  const mx::array queries = affine(hidden_states, parameters.query_weight, parameters.query_bias, stream);
  const mx::array values = affine(hidden_states, parameters.value_weight, parameters.value_bias, stream);

  const mx::array pooled_queries = per_head_pooled_queries(queries, layout, head_count, stream);  // (H, B*K, d)
  const mx::array spectral_gates = compute_spectral_gate(parameters.gate, pooled_queries, stream);  // (H, B*K, F)
  // Put heads on the channel axis (-2) with (B*K) leading so Metal's packed real IRFFT
  // only pairs heads within the same (batch, chunk) and never couples chunk 2m with 2m+1.
  const mx::array chunk_head_kernels = channel_paired_irfft(
      mx::swapaxes(spectral_gates, 0, 1, stream), layer_config.n_fft, stream);  // (B*K, H, N)
  const mx::array head_kernels = mx::swapaxes(chunk_head_kernels, 0, 1, stream);  // (H, B*K, N)
  const mx::array kernels = mx::reshape(
      head_kernels, {head_count * batch_size, layout.chunk_count(), layer_config.n_fft}, stream);  // (H*B, K, N)

  const mx::array mixed = chunked_causal_convolution(split_heads_into_batch(values, head_count, stream), kernels,
                                                     layout, stream);  // (H*B, n, d)
  return affine(merge_heads_from_batch(mixed, head_count, batch_size, stream), parameters.output_weight,
                parameters.output_bias, stream);
}

}  // namespace mixbench::spectre
