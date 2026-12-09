#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// Tiling shared by every method that processes sequences in fixed-size tiles
// (sliding window, Hedgehog, Gated DeltaNet, Log-linear Gated DeltaNet): cut the
// token axis into equal tiles, shift/pair each tile with the previous one, and
// flatten back to the original token count.

// Number of tiles that cover token_count tokens: ceil(token_count / tile_length).
// Throws std::invalid_argument for token_count < 1 or tile_length < 1.
int tile_count_for(int token_count, int tile_length);

// (batch, heads, tokens, width) -> (batch, heads, tiles, tile_length, width), zero-padding the end
// of the token axis up to a whole number of tiles. Padding sits after every real token, so under a
// causal mask it can reach only padded queries, whose rows callers slice away.
// Throws std::invalid_argument for a tensor that is not rank 4, token_count < 1, or tile_length < 1.
mlx::core::array cut_into_tiles(const mlx::core::array& head_states, int tile_length,
                                mlx::core::StreamOrDevice stream = {});

// (batch, heads, tiles, tile_length, width) -> (batch, heads, tiles, tile_length, width):
// tile t holds tile t - 1's tokens; tile 0 holds zeros.
// Throws std::invalid_argument for a tensor that is not rank 5 or has fewer than 1 tile.
mlx::core::array shift_tiles_forward_by_one(const mlx::core::array& tiles,
                                            mlx::core::StreamOrDevice stream = {});

// (batch, heads, tiles, tile_length, width) -> (batch, heads, tiles, 2 * tile_length, width): each
// tile's own tokens preceded by the previous tile's. The first tile's "previous tile" is zeros,
// which the caller's mask must treat as absent.
// Throws std::invalid_argument for a tensor that is not rank 5 or has fewer than 1 tile.
mlx::core::array with_previous_tile(const mlx::core::array& tiles, mlx::core::StreamOrDevice stream = {});

// (batch, heads, tiles, tile_length, width) -> (batch, heads, token_count, width): inverse of
// cut_into_tiles, trimming any trailing padding slots past token_count.
mlx::core::array untile_sequence(const mlx::core::array& tiled_states, int token_count,
                                 mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
