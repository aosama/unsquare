#include "mixbench/log_linear_gated_deltanet/fenwick_state_carrier.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mixbench/log_linear_gated_deltanet/fenwick_levels.hpp"
#include "mixbench/unstacked_axis.hpp"

namespace mx = mlx::core;

namespace mixbench::log_linear_gated_deltanet {

namespace {

using gated_deltanet::CarriedReadout;
using gated_deltanet::ChunkStateTerms;

// Number of carried levels M, after checking every shape against the effective queries.
int require_matching_shapes(const ChunkStateTerms& terms, const mx::array& level_weight_tiles) {
  const mx::array& effective_queries = terms.effective_queries;
  if (effective_queries.ndim() != 5 || terms.state_transitions.ndim() != 5 || terms.state_writes.ndim() != 5 ||
      level_weight_tiles.ndim() != 5) {
    throw std::invalid_argument("the Fenwick carrier expects rank-5 chunk terms and (B, H, n, C, L) level weights");
  }
  const mx::Shape& query_shape = effective_queries.shape();
  const mx::Shape transition_shape{query_shape[0], query_shape[1], query_shape[2], query_shape[4], query_shape[4]};
  if (terms.state_transitions.shape() != transition_shape || terms.state_writes.shape(3) != query_shape[4] ||
      mx::Shape(terms.state_writes.shape().begin(), terms.state_writes.shape().begin() + 3) !=
          mx::Shape(query_shape.begin(), query_shape.begin() + 3) ||
      mx::Shape(level_weight_tiles.shape().begin(), level_weight_tiles.shape().end() - 1) !=
          mx::Shape(query_shape.begin(), query_shape.end() - 1)) {
    throw std::invalid_argument("Fenwick carrier terms and level weights must share (B, H, n, C) and d_k");
  }
  const int carried_level_count = bit_length(query_shape[2] - 1);
  if (level_weight_tiles.shape(4) < carried_level_count) {
    throw std::invalid_argument("the Fenwick carrier needs " + std::to_string(carried_level_count) +
                                " carried level weights for " + std::to_string(query_shape[2]) + " chunks");
  }
  return carried_level_count;
}

std::vector<mx::array> per_chunk(const mx::array& chunked, mx::StreamOrDevice stream) {
  return mixbench::unstack_along_axis(chunked, 2, stream);
}

// Sparse Fenwick cascade: merges non-empty levels 0..merge_depth into level (merge_depth + 1)
// and clears levels 0..merge_depth. When merge_depth == 0 (50% of all chunks), this moves
// level 0 into level 1 with zero MLX ops instead of rebuilding a dense level stack.
void cascade_sparse_levels(std::vector<std::optional<mx::array>>& level_states, int merge_depth,
                           mx::StreamOrDevice stream) {
  mx::array merged = std::move(*level_states[0]);
  level_states[0].reset();
  for (int level_index = 1; level_index <= merge_depth; ++level_index) {
    merged = mx::add(merged, *level_states[static_cast<std::size_t>(level_index)], stream);
    level_states[static_cast<std::size_t>(level_index)].reset();
  }
  level_states[static_cast<std::size_t>(merge_depth + 1)] = std::move(merged);
}

// Reads and transitions only the active carried levels (bits set in chunk_index),
// avoiding ~50% wasted matmuls and autodiff memory on identically empty Fenwick slots.
mx::array read_and_transition_active_levels(std::vector<std::optional<mx::array>>& level_states,
                                            const mx::array& effective_queries, const mx::array& chunk_transition,
                                            const mx::array& chunk_level_weights, mx::StreamOrDevice stream) {
  std::vector<int> active_levels;
  std::vector<mx::array> active_tensors;
  for (std::size_t level_index = 1; level_index < level_states.size(); ++level_index) {
    if (level_states[level_index].has_value()) {
      active_levels.push_back(static_cast<int>(level_index));
      active_tensors.push_back(*level_states[level_index]);
    }
  }
  if (active_levels.size() == 1) {
    const int level_index = active_levels[0];
    const mx::array& single_state = active_tensors[0];
    const mx::array single_weight = mx::slice(
        chunk_level_weights, {0, 0, 0, level_index - 1},
        {chunk_level_weights.shape(0), chunk_level_weights.shape(1), chunk_level_weights.shape(2), level_index}, stream);
    const mx::array readout = mx::multiply(mx::matmul(effective_queries, single_state, stream), single_weight, stream);
    level_states[static_cast<std::size_t>(level_index)] = mx::matmul(chunk_transition, single_state, stream);
    return readout;
  }
  const mx::array active_stack = mx::stack(active_tensors, 2, stream);  // (B, H, A, d_k, d_v)
  std::vector<std::int32_t> weight_columns;
  weight_columns.reserve(active_levels.size());
  for (const int level_index : active_levels) {
    weight_columns.push_back(level_index - 1);
  }
  const mx::array selected_weights = mx::take(
      chunk_level_weights,
      mx::array(weight_columns.begin(), {static_cast<int>(weight_columns.size())}, mx::int32), 3, stream);
  const mx::array reads_per_level = mx::matmul(mx::expand_dims(effective_queries, 2, stream), active_stack, stream);
  const mx::array weights_per_level =
      mx::expand_dims(mx::transpose(selected_weights, {0, 1, 3, 2}, stream), -1, stream);  // (B, H, A, C, 1)
  const mx::array readout =
      mx::sum(mx::multiply(reads_per_level, weights_per_level, stream), 2, /*keepdims=*/false, stream);
  const mx::array transitioned_stack = mx::matmul(mx::expand_dims(chunk_transition, 2, stream), active_stack, stream);
  const std::vector<mx::array> transitioned_levels = mixbench::unstack_along_axis(transitioned_stack, 2, stream);
  for (std::size_t active_position = 0; active_position < active_levels.size(); ++active_position) {
    level_states[static_cast<std::size_t>(active_levels[active_position])] = transitioned_levels[active_position];
  }
  return readout;
}

mx::array sum_populated_levels(const std::vector<std::optional<mx::array>>& level_states, mx::StreamOrDevice stream) {
  std::optional<mx::array> total;
  for (const std::optional<mx::array>& level_state : level_states) {
    if (!level_state.has_value()) {
      continue;
    }
    total = total.has_value() ? mx::add(*total, *level_state, stream) : *level_state;
  }
  return *total;
}

}  // namespace

FenwickStateCarrier::FenwickStateCarrier(mx::array carried_level_weight_tiles)
    : carried_level_weight_tiles_(std::move(carried_level_weight_tiles)) {}

CarriedReadout FenwickStateCarrier::carry(const ChunkStateTerms& terms, mx::StreamOrDevice stream) const {
  const int carried_level_count = require_matching_shapes(terms, carried_level_weight_tiles_);
  const mx::Shape& query_shape = terms.effective_queries.shape();
  const mx::Dtype compute_dtype = terms.effective_queries.dtype();
  const std::vector<mx::array> effective_queries = per_chunk(terms.effective_queries, stream);
  const std::vector<mx::array> state_transitions = per_chunk(terms.state_transitions, stream);
  const std::vector<mx::array> state_writes = per_chunk(terms.state_writes, stream);
  const std::vector<mx::array> level_weights =
      carried_level_count > 0
          ? per_chunk(mx::slice(carried_level_weight_tiles_, {0, 0, 0, 0, 0},
                                {query_shape[0], query_shape[1], query_shape[2], query_shape[3], carried_level_count},
                                stream),
                      stream)
          : std::vector<mx::array>{};
  const int value_width = terms.state_writes.shape(4);

  std::vector<std::optional<mx::array>> level_states(static_cast<std::size_t>(carried_level_count + 1));
  std::vector<mx::array> chunk_outputs;
  chunk_outputs.reserve(effective_queries.size());
  // Chunk 0 has no carried state: readout is zero, and level 0 simply takes state_writes[0].
  chunk_outputs.push_back(
      mx::zeros({query_shape[0], query_shape[1], query_shape[3], value_width}, compute_dtype, stream));
  level_states[0] = state_writes[0];
  for (int chunk_index = 1; chunk_index < static_cast<int>(effective_queries.size()); ++chunk_index) {
    cascade_sparse_levels(level_states, lowest_set_bit(chunk_index), stream);
    chunk_outputs.push_back(read_and_transition_active_levels(
        level_states, effective_queries[chunk_index], state_transitions[chunk_index], level_weights[chunk_index],
        stream));
    level_states[0] = state_writes[chunk_index];
  }
  return CarriedReadout{mx::stack(chunk_outputs, 2, stream), sum_populated_levels(level_states, stream)};
}

}  // namespace mixbench::log_linear_gated_deltanet
