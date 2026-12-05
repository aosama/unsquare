#include <stdexcept>
#include <vector>

#include "mixbench/gated_deltanet/inter_chunk_state_carrier.hpp"
#include "mixbench/unstacked_axis.hpp"

namespace mx = mlx::core;

namespace mixbench::gated_deltanet {

namespace {

void require_matching_terms(const ChunkStateTerms& terms) {
  const mx::Shape& query_shape = terms.effective_queries.shape();
  if (terms.effective_queries.ndim() != 5 || terms.state_transitions.ndim() != 5 || terms.state_writes.ndim() != 5) {
    throw std::invalid_argument("chunk state terms must be rank 5");
  }
  const mx::Shape transition_shape{query_shape[0], query_shape[1], query_shape[2], query_shape[4], query_shape[4]};
  if (terms.state_transitions.shape() != transition_shape ||
      mx::Shape(terms.state_writes.shape().begin(), terms.state_writes.shape().end() - 1) !=
          mx::Shape(transition_shape.begin(), transition_shape.end() - 1)) {
    throw std::invalid_argument("chunk state transitions must be (B, H, n, d_k, d_k) and writes (B, H, n, d_k, d_v)");
  }
}

// (B, H, n, ...) -> n tensors (B, H, ...). Not mx::split(chunked, n, 2): its n Slice nodes make the
// backward pass O(n^2) in the chunk count (unstacked_axis.hpp has the MLX detail).
std::vector<mx::array> per_chunk(const mx::array& chunked, mx::StreamOrDevice stream) {
  return unstack_along_axis(chunked, 2, stream);
}

}  // namespace

CarriedReadout SingleStateCarrier::carry(const ChunkStateTerms& terms, mx::StreamOrDevice stream) const {
  require_matching_terms(terms);
  const mx::Shape& query_shape = terms.effective_queries.shape();
  const mx::Dtype compute_dtype = terms.effective_queries.dtype();
  const std::vector<mx::array> effective_queries = per_chunk(terms.effective_queries, stream);
  const std::vector<mx::array> state_transitions = per_chunk(terms.state_transitions, stream);
  const std::vector<mx::array> state_writes = per_chunk(terms.state_writes, stream);
  const int value_width = terms.state_writes.shape(4);

  std::vector<mx::array> chunk_outputs;
  chunk_outputs.reserve(effective_queries.size());
  // Chunk 0 sees an empty carried state, so its inter-chunk readout is identically zero
  // and its outgoing state is simply state_writes[0] (avoiding two matmuls against zeros).
  chunk_outputs.push_back(
      mx::zeros({query_shape[0], query_shape[1], query_shape[3], value_width}, compute_dtype, stream));
  mx::array carried_state = state_writes[0];
  for (std::size_t chunk_index = 1; chunk_index < effective_queries.size(); ++chunk_index) {
    chunk_outputs.push_back(mx::matmul(effective_queries[chunk_index], carried_state, stream));
    carried_state =
        mx::add(mx::matmul(state_transitions[chunk_index], carried_state, stream), state_writes[chunk_index], stream);
  }
  return CarriedReadout{mx::stack(chunk_outputs, 2, stream), carried_state};
}

}  // namespace mixbench::gated_deltanet
