#include "mixbench/log_linear_gated_deltanet/chunkwise_log_linear_gated_delta_rule.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mixbench/gated_deltanet/chunk_local_solve.hpp"
#include "mixbench/gated_deltanet/chunk_readout.hpp"
#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/log_linear_gated_deltanet/fenwick_state_carrier.hpp"
#include "mixbench/log_linear_gated_deltanet/level_masks.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

using gated_deltanet::DeltaRuleSequence;

void require_inputs(const DeltaRuleSequence& sequence, const mx::array& level_weights, int chunk_size) {
  if (!is_power_of_two(chunk_size)) {
    throw std::invalid_argument("log_linear_gated_delta chunk_size must be a power of two, got " +
                                std::to_string(chunk_size));
  }
  const mx::array& queries = sequence.queries;
  if (queries.ndim() != 4 || sequence.keys.shape() != queries.shape() || sequence.values.ndim() != 4 ||
      queries.shape(2) < 1) {
    throw std::invalid_argument("log_linear_gated_delta expects (B, H, N >= 1, d_k) queries and keys and (B, H, N, d_v) values");
  }
  const mx::Shape gate_shape{queries.shape(0), queries.shape(1), queries.shape(2)};
  if (mx::Shape(sequence.values.shape().begin(), sequence.values.shape().end() - 1) != gate_shape ||
      sequence.log_decays.shape() != gate_shape || sequence.write_strengths.shape() != gate_shape) {
    throw std::invalid_argument("log_linear_gated_delta values must share (B, H, N) with the queries, and the gates be (B, H, N)");
  }
  if (level_weights.ndim() != 4 || mx::Shape(level_weights.shape().begin(), level_weights.shape().end() - 1) != gate_shape) {
    throw std::invalid_argument("log_linear_gated_delta level weights must be (B, H, N, L)");
  }
  const int needed_levels = level_count_for_length(queries.shape(2));
  if (level_weights.shape(3) < needed_levels) {
    throw std::invalid_argument(std::to_string(queries.shape(2)) + " tokens reach " + std::to_string(needed_levels) +
                                " Fenwick levels, but the level weights have " + std::to_string(level_weights.shape(3)));
  }
}

// (B, H, N) gates -> (B, H, n, C), zero-padded: log(alpha) = 0 and beta = 0, the identity transition.
mx::array gate_tiles(const mx::array& per_token_gates, int chunk_length, mx::StreamOrDevice stream) {
  return mx::squeeze(cut_into_tiles(mx::expand_dims(per_token_gates, -1, stream), chunk_length, stream), -1, stream);
}

// D = (Q K^T o Gamma) A diag(beta) per chunk, (B, H, n, C, C). Both factors are lower triangular with
// exact zeros above the diagonal, so every term of an upper entry has an exact 0 factor and D is
// exactly 0 there: no later key of the chunk can leak into an earlier query, not even by rounding.
mx::array delta_rule_matrix(const mx::array& decay_weighted_scores, const mx::array& solve_matrix,
                            const mx::array& write_strength_tiles, mx::StreamOrDevice stream) {
  return mx::multiply(mx::matmul(decay_weighted_scores, solve_matrix, stream),
                      mx::expand_dims(write_strength_tiles, -2, stream), stream);
}

// Columns [first_level, L) of the tiled level weights: lambda of the carried levels c + 1, c + 2, ...
mx::array carried_level_weights(const mx::array& level_weight_tiles, int first_level, mx::StreamOrDevice stream) {
  mx::Shape starts(5, 0);
  starts[4] = first_level;
  return mx::slice(level_weight_tiles, starts, level_weight_tiles.shape(), stream);
}

}  // namespace

gated_deltanet::DeltaRuleOutputs chunkwise_log_linear_gated_delta_rule(const DeltaRuleSequence& sequence,
                                                                       const mx::array& level_weights, int chunk_size,
                                                                       gated_deltanet::GateValueCheck gate_value_check,
                                                                       mx::StreamOrDevice stream) {
  require_inputs(sequence, level_weights, chunk_size);
  if (gate_value_check == gated_deltanet::GateValueCheck::Checked) {
    gated_deltanet::require_valid_gate_values(sequence.log_decays, sequence.write_strengths);
  }
  const int token_count = sequence.queries.shape(2);
  const int chunk_length = std::min(chunk_size, token_count);
  const mx::array query_tiles = cut_into_tiles(sequence.queries, chunk_length, stream);
  const mx::array key_tiles = cut_into_tiles(sequence.keys, chunk_length, stream);
  const mx::array value_tiles = cut_into_tiles(sequence.values, chunk_length, stream);
  const mx::array write_strength_tiles = gate_tiles(sequence.write_strengths, chunk_length, stream);
  const gated_deltanet::ChunkDecays decays =
      gated_deltanet::chunk_decays(gate_tiles(sequence.log_decays, chunk_length, stream), stream);
  const gated_deltanet::ChunkLocalSolution solution =
      gated_deltanet::solve_chunk_local(key_tiles, value_tiles, write_strength_tiles, decays, stream);
  const mx::array decay_weighted_scores =
      gated_deltanet::weighted_chunk_scores(query_tiles, key_tiles, decays.within_chunk_decays, stream);
  const mx::array level_weight_tiles = cut_into_tiles(level_weights, chunk_length, stream);
  const mx::array level_weighted_matrix =
      mx::multiply(delta_rule_matrix(decay_weighted_scores, solution.solve_matrix, write_strength_tiles, stream),
                   intra_chunk_level_weights(level_weight_tiles, stream), stream);
  // A chunk of C = 2^c tokens uses levels 0..c inside itself; the carried levels start at c + 1.
  const FenwickStateCarrier carrier(
      carried_level_weights(level_weight_tiles, level_count_for_length(chunk_length), stream));
  const gated_deltanet::CarriedReadout carried = carrier.carry(
      gated_deltanet::chunk_state_terms(query_tiles, key_tiles, decays, solution, decay_weighted_scores, stream), stream);
  const mx::array output_tiles =
      mx::add(gated_deltanet::intra_chunk_readout(level_weighted_matrix, value_tiles, stream),
              carried.inter_chunk_outputs, stream);
  return gated_deltanet::DeltaRuleOutputs{untile_sequence(output_tiles, token_count, stream), carried.final_state};
}

}  // namespace mixbench::log_linear_gated_deltanet
