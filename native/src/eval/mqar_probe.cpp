#include "mixbench/mqar_probe.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include "mixbench/host_reduction.hpp"
#include "mixbench/progress_reporter.hpp"

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr int kMqarProbeId = 2;

// D distinct keys. Rejection sampling: D <= a few hundred against a 50k vocabulary, so a redraw is rare.
std::vector<std::int32_t> draw_distinct_keys(int pair_count, int bos_token_id, ProbeRandom& random) {
  std::set<std::int32_t> seen_keys;
  std::vector<std::int32_t> keys;
  while (static_cast<int>(keys.size()) < pair_count) {
    const std::int32_t candidate = random.next_below(bos_token_id);
    if (seen_keys.insert(candidate).second) {
      keys.push_back(candidate);
    }
  }
  return keys;
}

// A random order of the pair indices; the first Q are the queried ones (partial Fisher-Yates).
std::vector<int> draw_query_order(int pair_count, int query_count, ProbeRandom& random) {
  std::vector<int> pair_order(static_cast<std::size_t>(pair_count));
  for (int pair_index = 0; pair_index < pair_count; ++pair_index) {
    pair_order[static_cast<std::size_t>(pair_index)] = pair_index;
  }
  for (int draw_index = 0; draw_index < query_count; ++draw_index) {
    const int swap_with = draw_index + random.next_below(pair_count - draw_index);
    std::swap(pair_order[static_cast<std::size_t>(draw_index)], pair_order[static_cast<std::size_t>(swap_with)]);
  }
  pair_order.resize(static_cast<std::size_t>(query_count));
  return pair_order;
}

void append_mqar_sequence(TokenSequences& sequences, int pair_count, int query_count, int bos_token_id,
                          ProbeRandom& random) {
  const std::vector<std::int32_t> key_token_ids = draw_distinct_keys(pair_count, bos_token_id, random);
  const std::set<std::int32_t> reserved_keys(key_token_ids.begin(), key_token_ids.end());
  // Keep values disjoint from keys whenever non-key tokens exist below BOS so a
  // value token cannot collide with a key and create an ambiguous bigram target.
  const bool can_exclude_keys = bos_token_id > pair_count;
  std::vector<std::int32_t> bound_value_token_ids(static_cast<std::size_t>(pair_count));
  for (std::int32_t& bound_value_token_id : bound_value_token_ids) {
    std::int32_t candidate = random.next_below(bos_token_id);
    while (can_exclude_keys && reserved_keys.contains(candidate)) {
      candidate = random.next_below(bos_token_id);
    }
    bound_value_token_id = candidate;
  }
  sequences.token_ids.push_back(bos_token_id);
  for (int pair_index = 0; pair_index < pair_count; ++pair_index) {
    sequences.token_ids.push_back(key_token_ids[static_cast<std::size_t>(pair_index)]);
    sequences.token_ids.push_back(bound_value_token_ids[static_cast<std::size_t>(pair_index)]);
  }
  for (const int pair_index : draw_query_order(pair_count, query_count, random)) {
    sequences.token_ids.push_back(key_token_ids[static_cast<std::size_t>(pair_index)]);
    sequences.token_ids.push_back(bound_value_token_ids[static_cast<std::size_t>(pair_index)]);
  }
}

}  // namespace

int mqar_query_count(int pair_count, int max_queries) { return std::min(pair_count, max_queries); }

int mqar_sequence_length(int pair_count, int max_queries) {
  return 1 + 2 * pair_count + 2 * mqar_query_count(pair_count, max_queries);
}

int mqar_query_key_position(int pair_count, int query_index) { return 1 + 2 * pair_count + 2 * query_index; }

TokenSequences make_mqar_sequences(int sequence_count, int pair_count, int max_queries, int bos_token_id,
                                   std::uint64_t seed) {
  if (sequence_count < 1 || pair_count < 1 || max_queries < 1 || bos_token_id < pair_count) {
    throw std::invalid_argument(
        "MQAR sequences need positive counts and a start token id of at least the pair count (distinct keys)");
  }
  TokenSequences sequences;
  sequences.sequence_count = sequence_count;
  sequences.sequence_length = mqar_sequence_length(pair_count, max_queries);
  const int query_count = mqar_query_count(pair_count, max_queries);
  ProbeRandom random(seed);
  for (int sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
    append_mqar_sequence(sequences, pair_count, query_count, bos_token_id, random);
  }
  return sequences;
}

void accumulate_mqar_batch(MqarTotals& totals, const mx::array& logits, const mx::array& token_ids, int pair_count,
                           int max_queries, mx::StreamOrDevice stream) {
  const int query_count = mqar_query_count(pair_count, max_queries);
  const int expected_length = mqar_sequence_length(pair_count, max_queries);
  if (logits.ndim() != 3 || token_ids.ndim() != 2 || token_ids.shape(1) != expected_length ||
      logits.shape(1) != expected_length || logits.shape(0) != token_ids.shape(0)) {
    throw std::invalid_argument("MQAR batch must be logits (batch, " + std::to_string(expected_length) +
                                ", vocabulary) and ids (batch, " + std::to_string(expected_length) + ")");
  }
  std::vector<int> key_positions;
  std::vector<int> value_positions;
  for (int query_index = 0; query_index < query_count; ++query_index) {
    key_positions.push_back(mqar_query_key_position(pair_count, query_index));
    value_positions.push_back(key_positions.back() + 1);
  }
  const mx::array predicted_value_ids = mx::argmax(
      mx::take(logits, mx::array(key_positions.begin(), {query_count}, mx::int32), 1, stream), -1, false, stream);
  const mx::array expected_value_ids =
      mx::take(token_ids, mx::array(value_positions.begin(), {query_count}, mx::int32), 1, stream);
  totals.correct_count += static_cast<std::int64_t>(
      host_sum(mx::equal(mx::astype(predicted_value_ids, mx::int32, stream), expected_value_ids, stream), stream));
  totals.query_count += static_cast<std::int64_t>(token_ids.shape(0)) * query_count;
}

std::vector<MqarResult> run_mqar_probe(const Gpt2ModelSpec& spec, const NamedParameters& parameters,
                                       const MqarProbeConfig& config, int suite_seed, std::ostream& output,
                                       mx::StreamOrDevice stream) {
  const int batches_per_pair_count = (config.sequence_count + config.micro_batch - 1) / config.micro_batch;
  const int total_batches = batches_per_pair_count * static_cast<int>(config.pair_counts.size());
  ProgressReporter reporter("mqar", output, true);
  std::vector<MqarResult> accuracy_by_pair_count;
  int batches_finished = 0;
  for (const int pair_count : config.pair_counts) {
    const TokenSequences sequences = make_mqar_sequences(config.sequence_count, pair_count, config.max_queries,
                                                         config.bos_token_id, probe_seed(suite_seed, kMqarProbeId, pair_count));
    MqarTotals totals;
    for (int first_row = 0; first_row < config.sequence_count; first_row += config.micro_batch) {
      const int row_count = std::min(config.micro_batch, config.sequence_count - first_row);
      const mx::array token_ids = token_rows(sequences, first_row, row_count, stream);
      accumulate_mqar_batch(totals, gpt2_logits(spec, parameters, token_ids, Gpt2ForwardOptions{}, stream), token_ids,
                            pair_count, config.max_queries, stream);
      reporter.update(static_cast<double>(++batches_finished) / total_batches,
                      "pairs " + std::to_string(pair_count));
    }
    accuracy_by_pair_count.push_back({pair_count, mqar_query_count(pair_count, config.max_queries),
                                      config.sequence_count,
                                      static_cast<double>(totals.correct_count) / static_cast<double>(totals.query_count)});
  }
  return accuracy_by_pair_count;
}

bool mqar_is_informative(const std::vector<MqarResult>& accuracy_by_pair_count, const MqarProbeConfig& config) {
  for (const MqarResult& mqar_row : accuracy_by_pair_count) {
    if (mqar_row.pair_count == config.informative_pair_count) {
      return mqar_row.accuracy >= config.informative_accuracy_floor;
    }
  }
  return false;
}

}  // namespace mixbench
