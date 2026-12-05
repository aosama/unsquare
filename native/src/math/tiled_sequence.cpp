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

void require_tile_tensor(const mx::array& tiles, const char* operation_name) {
  if (tiles.ndim() != 5) {
    throw std::invalid_argument(std::string(operation_name) +
                                " expects (batch, heads, tiles, tile_length, width) tensors");
  }
  if (tiles.shape(2) < 1) {
    throw std::invalid_argument(std::string(operation_name) + " expects at least one tile, got " +
                                std::to_string(tiles.shape(2)));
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

mx::array shift_tiles_forward_by_one(const mx::array& tiles, mx::StreamOrDevice stream) {
  require_tile_tensor(tiles, "shifting tiles");
  const int batch_size = tiles.shape(0);
  const int head_count = tiles.shape(1);
  const int tile_count = tiles.shape(2);
  const int tile_length = tiles.shape(3);
  const int width = tiles.shape(4);
  const mx::array absent_tile = mx::zeros({batch_size, head_count, 1, tile_length, width}, tiles.dtype(), stream);
  if (tile_count == 1) {
    return absent_tile;
  }
  const mx::array earlier_tiles =
      mx::slice(tiles, {0, 0, 0, 0, 0}, {batch_size, head_count, tile_count - 1, tile_length, width}, stream);
  return mx::concatenate({absent_tile, earlier_tiles}, 2, stream);
}

mx::array with_previous_tile(const mx::array& tiles, mx::StreamOrDevice stream) {
  require_tile_tensor(tiles, "pairing tiles");
  return mx::concatenate({shift_tiles_forward_by_one(tiles, stream), tiles}, 3, stream);
}

mx::array untile_sequence(const mx::array& tiled_states, int token_count, mx::StreamOrDevice stream) {
  require_tile_tensor(tiled_states, "untiling");
  const int batch_size = tiled_states.shape(0);
  const int head_count = tiled_states.shape(1);
  const int padded_tokens = tiled_states.shape(2) * tiled_states.shape(3);
  const int width = tiled_states.shape(4);
  if (token_count < 1 || token_count > padded_tokens) {
    throw std::invalid_argument("untiling token_count must be in [1, padded_tokens]");
  }
  const mx::array token_major = mx::reshape(tiled_states, {batch_size, head_count, padded_tokens, width}, stream);
  if (token_count == padded_tokens) {
    return token_major;
  }
  return mx::slice(token_major, {0, 0, 0, 0}, {batch_size, head_count, token_count, width}, stream);
}

}  // namespace mixbench
