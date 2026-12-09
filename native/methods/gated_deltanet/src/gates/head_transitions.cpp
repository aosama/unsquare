#include "mixbench/gated_deltanet/head_transitions.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

void require_gate_input(const mx::array& gate_weight, const mx::array& normalized_hidden) {
  if (normalized_hidden.ndim() != 3) {
    throw std::invalid_argument("gated_delta gates expect normalized hidden states (B, N, d_model)");
  }
  if (gate_weight.ndim() != 2 || gate_weight.shape(0) != normalized_hidden.shape(2)) {
    throw std::invalid_argument("a gated_delta gate weight must be (d_model, width) for the hidden width");
  }
}

// (B, N, H) -> (B, H, N), the layout of every per-head tensor of the rule.
mx::array heads_first(const mx::array& per_token_heads, mx::StreamOrDevice stream) {
  return mx::transpose(per_token_heads, {0, 2, 1}, stream);
}

}  // namespace

mx::array unit_length_rows(const mx::array& head_vectors, mx::StreamOrDevice stream) {
  const mx::array float_vectors =
      head_vectors.dtype() == mx::float32 ? head_vectors : mx::astype(head_vectors, mx::float32, stream);
  const mx::array squared_length = mx::sum(mx::square(float_vectors, stream), -1, /*keepdims=*/true, stream);
  return mx::multiply(float_vectors, mx::rsqrt(mx::add(squared_length, mx::array(kUnitLengthEpsilon), stream), stream),
                      stream);
}

TokenGates token_gates(const GatedDeltaParameters& gate_parameters, const mx::array& normalized_hidden,
                       mx::StreamOrDevice stream) {
  require_gate_input(gate_parameters.decay_gate_weight, normalized_hidden);
  require_gate_input(gate_parameters.write_gate_weight, normalized_hidden);
  const mx::array float_hidden =
      normalized_hidden.dtype() == mx::float32 ? normalized_hidden : mx::astype(normalized_hidden, mx::float32, stream);
  const mx::array decay_drive = mx::add(mx::matmul(float_hidden, gate_parameters.decay_gate_weight, stream),
                                        gate_parameters.decay_gate_bias, stream);
  // softplus(z) = logaddexp(z, 0): no overflow for large z, no log(0) for very negative z.
  const mx::array decay_step = mx::logaddexp(decay_drive, mx::array(0.0f), stream);
  // log(alpha) is formed directly, never as log(exp(...)): alpha itself underflows to 0 for fast
  // heads long before log(alpha) loses precision, and the chunk form needs only differences of
  // cumulative logs. It is <= 0 by construction, so no gate value can grow the state.
  const mx::array log_decays =
      mx::negative(mx::multiply(mx::exp(gate_parameters.decay_rate_log, stream), decay_step, stream), stream);
  const mx::array write_drive = mx::add(mx::matmul(float_hidden, gate_parameters.write_gate_weight, stream),
                                        gate_parameters.write_gate_bias, stream);
  return TokenGates{heads_first(log_decays, stream), heads_first(mx::sigmoid(write_drive, stream), stream)};
}

DeltaRuleSequence delta_rule_sequence(const softmax_attention::AttentionHeads& attention_heads,
                                      const TokenGates& token_gate_values, const mx::array& readout_scale,
                                      mx::StreamOrDevice stream) {
  const mx::array& queries = attention_heads.queries;
  if (queries.ndim() != 4 || attention_heads.keys.shape() != queries.shape() ||
      attention_heads.values.ndim() != 4) {
    throw std::invalid_argument("gated_delta expects (B, H, N, d) queries, keys and values");
  }
  const mx::Shape gate_shape{queries.shape(0), queries.shape(1), queries.shape(2)};
  if (token_gate_values.log_decays.shape() != gate_shape || token_gate_values.write_strengths.shape() != gate_shape ||
      readout_scale.shape() != mx::Shape{queries.shape(1)}) {
    throw std::invalid_argument("gated_delta gates must be (B, H, N) and the readout scale (H)");
  }
  const mx::array head_scale = mx::reshape(readout_scale, {1, queries.shape(1), 1, 1}, stream);
  const mx::array float_values = attention_heads.values.dtype() == mx::float32
                                     ? attention_heads.values
                                     : mx::astype(attention_heads.values, mx::float32, stream);
  return DeltaRuleSequence{mx::multiply(unit_length_rows(queries, stream), head_scale, stream),
                           unit_length_rows(attention_heads.keys, stream), float_values,
                           token_gate_values.log_decays, token_gate_values.write_strengths};
}

mx::array output_gate_factors(const mx::array& output_gate_weight, const mx::array& normalized_hidden,
                              mx::StreamOrDevice stream) {
  require_gate_input(output_gate_weight, normalized_hidden);
  const mx::Dtype target_dtype = normalized_hidden.dtype();
  const mx::array cast_weight =
      output_gate_weight.dtype() == target_dtype ? output_gate_weight : mx::astype(output_gate_weight, target_dtype, stream);
  return mx::multiply(mx::array(2.0f, target_dtype),
                      mx::sigmoid(mx::matmul(normalized_hidden, cast_weight, stream), stream), stream);
}

}  // namespace mixbench::gated_deltanet
