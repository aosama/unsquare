#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include <mlx/mlx.h>

namespace mixbench {

// WikiText-2 cut into non-overlapping token blocks (Issue #5, T3.1).
// The file is int32 safetensors with exactly three tensors: train, validation, test.
// mixbench_tokenize (wikitext_tokenization.hpp, T6.2) writes the file; this
// loader only reads it, so training never tokenizes.
struct TokenBlocks {
  int block_length = 0;
  mlx::core::array train;        // (block_count, block_length) int32
  mlx::core::array validation;   // same width
  mlx::core::array test;
};

// Throws std::runtime_error when the file cannot be read, and
// std::invalid_argument when a split is missing, the dtype is not int32,
// the ranks differ, or the block lengths differ.
TokenBlocks load_token_blocks(const std::filesystem::path& token_file);

// Returns the split named "train", "validation", or "test"; throws std::invalid_argument otherwise.
const mlx::core::array& select_token_split(const TokenBlocks& blocks, std::string_view split_name);

// Fisher-Yates permutation of 0 .. block_count-1. The seed alone decides the
// order, so a resumed epoch replays the same blocks. This is not PyTorch's
// randperm; matching that generator is not required for the perplexity band.
// Throws std::invalid_argument when block_count is negative.
std::vector<int> seeded_block_order(int block_count, std::uint32_t seed);

// Rows of `token_blocks` at `block_indices`, shaped (batch, block_length).
// Throws std::invalid_argument for an empty selection or an index outside the split.
mlx::core::array gather_token_blocks(const mlx::core::array& token_blocks,
                                     const std::vector<int>& block_indices,
                                     mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
