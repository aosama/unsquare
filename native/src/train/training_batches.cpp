#include "mixbench/training_batches.hpp"

#include <mutex>
#include <stdexcept>
#include <string>

#include "mixbench/token_blocks.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

// SplitMix64's finalizer: every input bit moves about half the output bits, so
// neighbouring (seed, epoch) pairs give unrelated shuffles. Any decent mixer
// would do; this one is short, public domain and has no state.
std::uint64_t splitmix64_finalize(std::uint64_t hash_state) {
  hash_state += 0x9e3779b97f4a7c15ULL;
  hash_state = (hash_state ^ (hash_state >> 30)) * 0xbf58476d1ce4e5b9ULL;
  hash_state = (hash_state ^ (hash_state >> 27)) * 0x94d049bb133111ebULL;
  return hash_state ^ (hash_state >> 31);
}

void validate_batch_counts(const mx::array& train_blocks, int completed_steps, int epoch_step_count,
                           const BatchSelection& selection) {
  if (epoch_step_count < 1 || completed_steps < 0) {
    throw std::invalid_argument("a step needs epoch_step_count >= 1 and completed_steps >= 0, got " +
                                std::to_string(epoch_step_count) + " and " + std::to_string(completed_steps));
  }
  if (train_blocks.ndim() != 2) {
    throw std::invalid_argument("training blocks must be (block_count, block_length)");
  }
  const int expected_step_count =
      steps_in_one_epoch(train_blocks.shape(0), selection.micro_batch, selection.accumulation_steps);
  if (epoch_step_count != expected_step_count) {
    throw std::invalid_argument("epoch_step_count " + std::to_string(epoch_step_count) + " does not fit " +
                                std::to_string(train_blocks.shape(0)) + " blocks at micro_batch " +
                                std::to_string(selection.micro_batch) + " x accumulation " +
                                std::to_string(selection.accumulation_steps) + " (expected " +
                                std::to_string(expected_step_count) + ")");
  }
}

// Caches the most recent epoch's block permutation so WikiText-103 (115k+ blocks)
// is shuffled once per epoch rather than re-running Fisher-Yates on every step.
std::vector<int> cached_epoch_block_order(int block_count, std::uint32_t epoch_seed) {
  static std::mutex cache_mutex;
  static int cached_block_count = -1;
  static std::uint32_t cached_seed = 0;
  static std::vector<int> cached_order;
  const std::lock_guard<std::mutex> lock(cache_mutex);
  if (cached_block_count != block_count || cached_seed != epoch_seed) {
    cached_order = seeded_block_order(block_count, epoch_seed);
    cached_block_count = block_count;
    cached_seed = epoch_seed;
  }
  return cached_order;
}

}  // namespace

std::uint32_t seed_for_counter(SeedPurpose purpose, int seed, int counter) {
  if (seed < 0 || counter < 0) {
    throw std::invalid_argument("seed and counter must be >= 0, got seed " + std::to_string(seed) + " counter " +
                                std::to_string(counter));
  }
  const std::uint64_t packed_seed_and_counter =
      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed)) << 32) | static_cast<std::uint32_t>(counter);
  // The finalizer is a bijection on 64 bits, so for one purpose distinct
  // (seed, counter) pairs never share the inner state; adding the purpose tag
  // between two rounds makes the streams of different purposes unrelated.
  const std::uint64_t tagged_state =
      splitmix64_finalize(packed_seed_and_counter) + static_cast<std::uint64_t>(purpose);
  return static_cast<std::uint32_t>(splitmix64_finalize(tagged_state) >> 32);
}

std::uint32_t epoch_block_order_seed(int seed, int epoch) {
  return seed_for_counter(SeedPurpose::EpochBlockOrder, seed, epoch);
}

std::uint32_t step_dropout_seed(int seed, int completed_steps) {
  return seed_for_counter(SeedPurpose::StepDropout, seed, completed_steps);
}

int steps_in_one_epoch(int block_count, int micro_batch, int accumulation_steps) {
  const int effective_batch = micro_batch * accumulation_steps;
  if (micro_batch < 1 || accumulation_steps < 1 || block_count < effective_batch) {
    throw std::invalid_argument("the training split has fewer blocks than one effective batch");
  }
  return block_count / effective_batch;
}

std::vector<mx::array> micro_batches_for_step(const mx::array& train_blocks, int completed_steps, int epoch_step_count,
                                              const BatchSelection& selection, mx::StreamOrDevice stream) {
  validate_batch_counts(train_blocks, completed_steps, epoch_step_count, selection);
  const int epoch = completed_steps / epoch_step_count;
  const int step_in_epoch = completed_steps % epoch_step_count;
  const std::vector<int> block_order =
      cached_epoch_block_order(train_blocks.shape(0), epoch_block_order_seed(selection.seed, epoch));
  const int effective_batch = selection.micro_batch * selection.accumulation_steps;
  const int first_block = step_in_epoch * effective_batch;
  std::vector<mx::array> micro_batches;
  for (int micro_index = 0; micro_index < selection.accumulation_steps; ++micro_index) {
    std::vector<int> block_indices(static_cast<std::size_t>(selection.micro_batch));
    for (int row_index = 0; row_index < selection.micro_batch; ++row_index) {
      block_indices[static_cast<std::size_t>(row_index)] =
          block_order[static_cast<std::size_t>(first_block + micro_index * selection.micro_batch + row_index)];
    }
    micro_batches.push_back(gather_token_blocks(train_blocks, block_indices, stream));
  }
  return micro_batches;
}

// Caches the most recent epoch's block permutation so WikiText-103 (115k+ blocks)
// is shuffled once per epoch rather than re-running Fisher-Yates on every step.
std::vector<int> cached_epoch_block_order(int block_count, std::uint32_t epoch_seed) {
  static std::mutex cache_mutex;
  static int cached_block_count = -1;
  static std::uint32_t cached_seed = 0;
  static std::vector<int> cached_order;
  const std::lock_guard<std::mutex> lock(cache_mutex);
  if (cached_block_count != block_count || cached_seed != epoch_seed) {
    cached_order = seeded_block_order(block_count, epoch_seed);
    cached_block_count = block_count;
    cached_seed = epoch_seed;
  }
  return cached_order;
}

}  // namespace mixbench
