#include "mixbench/gated_deltanet/chunkwise_gated_delta_rule.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "mixbench/gated_deltanet/chunk_local_solve.hpp"
#include "mixbench/gated_deltanet/chunk_readout.hpp"
#include "mixbench/tiled_sequence.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

void require_sequence_shapes(const DeltaRuleSequence& sequence, int chunk_size) {
  if (chunk_size < 1) {
    throw std::invalid_argument("gated_delta chunk_size must be >= 1, got " + std::to_string(chunk_size));
  }
  const mx::array& queries = sequence.queries;
  if (queries.ndim() != 4 || sequence.keys.shape() != queries.shape() || sequence.values.ndim() != 4) {
    throw std::invalid_argument("gated_delta expects (B, H, N, d_k) queries and keys and (B, H, N, d_v) values");
  }
  const mx::Shape gate_shape{queries.shape(0), queries.shape(1), queries.shape(2)};
  if (mx::Shape(sequence.values.shape().begin(), sequence.values.shape().end() - 1) != gate_shape ||
      sequence.log_decays.shape() != gate_shape || sequence.write_strengths.shape() != gate_shape) {
    throw std::invalid_argument("gated_delta values must share (B, H, N) with the queries, and the gates be (B, H, N)");
  }
  if (queries.shape(2) < 1) {
    throw std::invalid_argument("gated_delta needs at least one token");
  }
}

// (B, H, N) gates -> (B, H, n, C) through the shared (B, H, N, width) tiling, padded with zeros:
// log(alpha) = 0 and beta = 0 on padding, the identity transition.
mx::array gate_tiles(const mx::array& per_token_gates, int chunk_length, mx::StreamOrDevice stream) {
  return mx::squeeze(cut_into_tiles(mx::expand_dims(per_token_gates, -1, stream), chunk_length, stream), -1, stream);
}

}  // namespace

void require_valid_gate_values(const mx::array& log_decays, const mx::array& write_strengths) {
  mx::array decays_valid = mx::all(mx::logical_and(mx::isfinite(log_decays), mx::less_equal(log_decays, mx::array(0.0f))));
  mx::array strengths_valid = mx::all(mx::logical_and(
      mx::logical_and(mx::isfinite(write_strengths), mx::greater_equal(write_strengths, mx::array(0.0f))),
      mx::less_equal(write_strengths, mx::array(1.0f))));
  mx::eval(decays_valid, strengths_valid);
  if (!decays_valid.item<bool>()) {
    throw std::invalid_argument("gated_delta log decays must be finite and <= 0");
  }
  if (!strengths_valid.item<bool>()) {
    throw std::invalid_argument("gated_delta write strengths must be finite and lie in [0, 1]");
  }
}

DeltaRuleOutputs chunkwise_gated_delta_rule(const DeltaRuleSequence& sequence, int chunk_size,
                                            GateValueCheck gate_value_check,
                                            const InterChunkStateCarrier& state_carrier, mx::StreamOrDevice stream) {
  require_sequence_shapes(sequence, chunk_size);
  if (gate_value_check == GateValueCheck::Checked) {
    require_valid_gate_values(sequence.log_decays, sequence.write_strengths);
  }
  const int token_count = sequence.queries.shape(2);
  const int chunk_length = std::min(chunk_size, token_count);
  const mx::array query_tiles = cut_into_tiles(sequence.queries, chunk_length, stream);
  const mx::array key_tiles = cut_into_tiles(sequence.keys, chunk_length, stream);
  const ChunkDecays decays = chunk_decays(gate_tiles(sequence.log_decays, chunk_length, stream), stream);
  const ChunkLocalSolution solution =
      solve_chunk_local(key_tiles, cut_into_tiles(sequence.values, chunk_length, stream),
                        gate_tiles(sequence.write_strengths, chunk_length, stream), decays, stream);
  const mx::array decay_weighted_scores = weighted_chunk_scores(query_tiles, key_tiles, decays.within_chunk_decays, stream);
  const CarriedReadout carried = state_carrier.carry(
      chunk_state_terms(query_tiles, key_tiles, decays, solution, decay_weighted_scores, stream), stream);
  const mx::array output_tiles = mx::add(intra_chunk_readout(decay_weighted_scores, solution.pseudo_values, stream),
                                         carried.inter_chunk_outputs, stream);
  return DeltaRuleOutputs{untile_sequence(output_tiles, token_count, stream), carried.final_state};
}

DeltaRuleOutputs chunkwise_gated_delta_rule(const DeltaRuleSequence& sequence, int chunk_size,
                                            GateValueCheck gate_value_check, mx::StreamOrDevice stream) {
  return chunkwise_gated_delta_rule(sequence, chunk_size, gate_value_check, SingleStateCarrier(), stream);
}

}  // namespace mixbench::gated_deltanet
