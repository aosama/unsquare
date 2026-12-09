#include "mixbench/token_blocks.hpp"

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "mixbench/parameter_io.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr const char* kSplitNames[] = {"train", "validation", "test"};

const mx::array& require_split(const NamedParameters& tensors, const char* split_name) {
  const auto found = tensors.find(split_name);
  if (found == tensors.end()) {
    throw std::invalid_argument(std::string("token file is missing the '") + split_name + "' split");
  }
  return found->second;
}

void validate_split(const mx::array& token_blocks, const char* split_name, int expected_block_length) {
  if (token_blocks.ndim() != 2) {
    throw std::invalid_argument(std::string(split_name) + " must have shape (block_count, block_length)");
  }
  if (token_blocks.dtype() != mx::int32) {
    throw std::invalid_argument(std::string(split_name) + " must be int32 token ids");
  }
  const int block_length = static_cast<int>(token_blocks.shape(1));
  if (block_length <= 0) {
    throw std::invalid_argument(std::string(split_name) + " block length must be positive");
  }
  if (expected_block_length != 0 && block_length != expected_block_length) {
    throw std::invalid_argument(std::string(split_name) + " block length " + std::to_string(block_length) +
                                " does not match " + std::to_string(expected_block_length));
  }
}

}  // namespace

TokenBlocks load_token_blocks(const std::filesystem::path& token_file) {
  const NamedParameters tensors = load_named_parameters(token_file);
  for (const auto& [name, tensor] : tensors) {
    bool is_known = false;
    for (const char* split_name : kSplitNames) {
      if (name == split_name) {
        is_known = true;
      }
    }
    if (!is_known) {
      throw std::invalid_argument("unexpected tensor '" + name + "' in the token file");
    }
  }

  const mx::array& train = require_split(tensors, "train");
  validate_split(train, "train", 0);
  const int block_length = static_cast<int>(train.shape(1));
  const mx::array& validation = require_split(tensors, "validation");
  const mx::array& test = require_split(tensors, "test");
  validate_split(validation, "validation", block_length);
  validate_split(test, "test", block_length);
  // MLX arrays have no default constructor, so the three splits are filled together.
  return TokenBlocks{block_length, train, validation, test};
}

const mx::array& select_token_split(const TokenBlocks& blocks, std::string_view split_name) {
  if (split_name == "train") {
    return blocks.train;
  }
  if (split_name == "validation") {
    return blocks.validation;
  }
  if (split_name == "test") {
    return blocks.test;
  }
  throw std::invalid_argument("unknown split '" + std::string(split_name) + "'");
}

std::vector<int> seeded_block_order(int block_count, std::uint32_t seed) {
  if (block_count < 0) {
    throw std::invalid_argument("block_count must be >= 0, got " + std::to_string(block_count));
  }
  std::vector<int> order(static_cast<std::size_t>(block_count));
  std::iota(order.begin(), order.end(), 0);
  // One generator, one seed: resume reconstructs the epoch order without storing it.
  std::mt19937 generator(seed);
  for (int unshuffled_tail = block_count - 1; unshuffled_tail > 0; --unshuffled_tail) {
    std::uniform_int_distribution<int> swap_from_prefix(0, unshuffled_tail);
    const int swap_index = swap_from_prefix(generator);
    std::swap(order[static_cast<std::size_t>(unshuffled_tail)], order[static_cast<std::size_t>(swap_index)]);
  }
  return order;
}

mlx::core::array gather_token_blocks(const mx::array& token_blocks, const std::vector<int>& block_indices,
                                     mx::StreamOrDevice stream) {
  if (token_blocks.ndim() != 2) {
    throw std::invalid_argument("token_blocks must have shape (block_count, block_length)");
  }
  if (block_indices.empty()) {
    throw std::invalid_argument("block_indices must select at least one block");
  }
  const int block_count = static_cast<int>(token_blocks.shape(0));
  std::vector<int32_t> index_values;
  index_values.reserve(block_indices.size());
  for (const int block_index : block_indices) {
    if (block_index < 0 || block_index >= block_count) {
      throw std::invalid_argument("block index " + std::to_string(block_index) + " is outside a split of " +
                                  std::to_string(block_count) + " blocks");
    }
    index_values.push_back(static_cast<int32_t>(block_index));
  }
  const mx::array indices(index_values.begin(), {static_cast<int>(index_values.size())}, mx::int32);
  return mx::take(token_blocks, indices, 0, stream);
}

}  // namespace mixbench
