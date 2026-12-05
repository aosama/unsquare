#include "mixbench/tiled_sequence.hpp"

#include <stdexcept>
#include <string>

namespace mx = mlx::core;

namespace mixbench {

namespace {

void require_tile_length(int tile_length) {
  if (tile_length < 1) {
    throw std::invalid_argument("a tile must hold at least one token, got " + std::to_string(tile_length));
  }
}

}  // namespace

int tile_count_for(int token_count, int tile_length) {
  require_tile_length(tile_length);
  if (token_count < 1) {
    throw std::invalid_argument("tiling expects at least one token, got " + std::to_string(token_count));
  }
  return (token_count + tile_length - 1) / tile_length;
}

mx::array cut_into_tiles(const mx::array& head_states, int tile_length, mx::StreamOrDevice stream) {
  if (head_states.ndim() != 4) {
    throw std::invalid_argument("tiling expects (batch, heads, tokens, width) tensors");
  }
  const int batch_size = head_states.shape(0);
  const int head_count = head_states.shape(1);
  const int token_count = head_states.shape(2);
  const int width = head_states.shape(3);
  const int tile_count = tile_count_for(token_count, tile_length);
  const int padding_token_count = tile_count * tile_length - token_count;
  // Skipping a zero-width pad keeps the common whole-tile case free of a copy.
  const mx::array padded_tokens =
      padding_token_count > 0
          ? mx::pad(head_states, {2}, {0}, {padding_token_count}, mx::array(0, head_states.dtype()), "constant", stream)
          : head_states;
  return mx::reshape(padded_tokens, {batch_size, head_count, tile_count, tile_length, width}, stream);
}

mx::array with_previous_tile(const mx::array& tiles, mx::StreamOrDevice stream) {
  if (tiles.ndim() != 5) {
    throw std::invalid_argument("pairing tiles expects (batch, heads, tiles, tile_length, width) tensors");
  }
  const int batch_size = tiles.shape(0);
  const int head_count = tiles.shape(1);
  const int tile_count = tiles.shape(2);
  if (tile_count < 1) {
    throw std::invalid_argument("pairing tiles expects at least one tile, got " + std::to_string(tile_count));
  }
  const int tile_length = tiles.shape(3);
  const int width = tiles.shape(4);
  const mx::array absent_tile = mx::zeros({batch_size, head_count, 1, tile_length, width}, tiles.dtype(), stream);
  if (tile_count == 1) {
    return mx::concatenate({absent_tile, tiles}, 3, stream);
  }
  const mx::array earlier_tiles =
      mx::slice(tiles, {0, 0, 0, 0, 0}, {batch_size, head_count, tile_count - 1, tile_length, width}, stream);
  const mx::array previous_tiles = mx::concatenate({absent_tile, earlier_tiles}, 2, stream);
  return mx::concatenate({previous_tiles, tiles}, 3, stream);
}

}  // namespace mixbench
