#include "mixbench/mqar_probe.hpp"

#include <gtest/gtest.h>

#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "mlx_test_support.hpp"
#include "tiny_probe_model.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;

namespace {

constexpr int kBosTokenId = 50256;

class MqarProbeTest : public support::DeviceTest {};

// Logits of one batch row that put a confident logit on predicted_token_by_position[p] at position p.
mx::array confident_logits(int batch_size, int sequence_length, int vocabulary_size,
                           const std::vector<int>& predicted_token_by_position, const mx::Device& device) {
  std::vector<float> host_logits(static_cast<std::size_t>(batch_size) * sequence_length * vocabulary_size, 0.0f);
  for (int batch_index = 0; batch_index < batch_size; ++batch_index) {
    for (int position = 0; position < sequence_length; ++position) {
      const std::size_t row = static_cast<std::size_t>(batch_index) * sequence_length + position;
      host_logits[row * vocabulary_size + static_cast<std::size_t>(predicted_token_by_position[static_cast<std::size_t>(
                                              batch_index * sequence_length + position)])] = 10.0f;
    }
  }
  return support::to_device_array(host_logits, {batch_size, sequence_length, vocabulary_size}, device);
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(MqarProbeTest);

TEST(MqarLayout, should_follow_the_issue_specification) {
  EXPECT_EQ(mixbench::mqar_query_count(4, 64), 4);
  EXPECT_EQ(mixbench::mqar_query_count(256, 64), 64);
  EXPECT_EQ(mixbench::mqar_sequence_length(4, 64), 1 + 2 * 4 + 2 * 4);
  EXPECT_EQ(mixbench::mqar_sequence_length(256, 64), 1 + 512 + 128);
  EXPECT_EQ(mixbench::mqar_query_key_position(4, 0), 9);
  EXPECT_EQ(mixbench::mqar_query_key_position(4, 3), 15);
}

TEST(MqarLayout, should_keep_the_largest_configured_case_inside_the_gpt2_context) {
  for (const int pair_count : {4, 8, 16, 32, 64, 128, 256}) {
    EXPECT_LE(mixbench::mqar_sequence_length(pair_count, 64), 1024) << pair_count << " pairs";
  }
}

TEST(MqarSequences, should_start_with_the_start_token_then_distinct_key_value_pairs_then_queries) {
  constexpr int kPairs = 16;
  constexpr int kMaxQueries = 6;
  const mixbench::TokenSequences sequences = mixbench::make_mqar_sequences(5, kPairs, kMaxQueries, kBosTokenId, 3);
  ASSERT_EQ(sequences.sequence_length, 1 + 2 * kPairs + 2 * kMaxQueries);
  for (int sequence_index = 0; sequence_index < 5; ++sequence_index) {
    const auto row = sequences.token_ids.begin() + sequence_index * sequences.sequence_length;
    EXPECT_EQ(row[0], kBosTokenId);
    std::map<int, int> value_of_key;
    for (int pair_index = 0; pair_index < kPairs; ++pair_index) {
      const int key = row[1 + 2 * pair_index];
      EXPECT_TRUE(value_of_key.emplace(key, row[2 + 2 * pair_index]).second) << "keys must be distinct";
      EXPECT_LT(key, kBosTokenId);
    }
    for (int pair_index = 0; pair_index < kPairs; ++pair_index) {
      const int bound_value = row[2 + 2 * pair_index];
      EXPECT_EQ(value_of_key.count(bound_value), 0U) << "bound values should stay disjoint from keys";
    }
    std::set<int> queried_keys;
    for (int query_index = 0; query_index < kMaxQueries; ++query_index) {
      const int key_position = mixbench::mqar_query_key_position(kPairs, query_index);
      ASSERT_TRUE(value_of_key.count(row[key_position])) << "a queried key must be one of the pairs";
      EXPECT_EQ(row[key_position + 1], value_of_key[row[key_position]]) << "the queried value must be the bound one";
      EXPECT_TRUE(queried_keys.insert(row[key_position]).second) << "queried keys must be distinct";
    }
  }
}

TEST(MqarSequences, should_query_every_pair_when_there_are_fewer_pairs_than_the_query_limit) {
  const mixbench::TokenSequences sequences = mixbench::make_mqar_sequences(1, 4, 64, kBosTokenId, 5);
  EXPECT_EQ(sequences.sequence_length, 17);
  std::set<int> queried_keys;
  for (int query_index = 0; query_index < 4; ++query_index) {
    queried_keys.insert(sequences.token_ids[static_cast<std::size_t>(mixbench::mqar_query_key_position(4, query_index))]);
  }
  EXPECT_EQ(queried_keys.size(), 4U);
}

TEST(MqarSequences, should_be_deterministic_for_a_seed_and_differ_for_another) {
  EXPECT_EQ(mixbench::make_mqar_sequences(4, 8, 8, kBosTokenId, 1).token_ids,
            mixbench::make_mqar_sequences(4, 8, 8, kBosTokenId, 1).token_ids);
  EXPECT_NE(mixbench::make_mqar_sequences(4, 8, 8, kBosTokenId, 1).token_ids,
            mixbench::make_mqar_sequences(4, 8, 8, kBosTokenId, 2).token_ids);
}

TEST(MqarSequences, should_draw_the_largest_key_set_from_a_vocabulary_barely_large_enough) {
  const mixbench::TokenSequences sequences = mixbench::make_mqar_sequences(1, 15, 15, 15, 3);
  std::set<int> keys;
  for (int pair_index = 0; pair_index < 15; ++pair_index) {
    keys.insert(sequences.token_ids[static_cast<std::size_t>(1 + 2 * pair_index)]);
  }
  EXPECT_EQ(keys.size(), 15U);
}

TEST(MqarSequences, should_reject_degenerate_arguments) {
  EXPECT_THROW(mixbench::make_mqar_sequences(0, 8, 8, kBosTokenId, 1), std::invalid_argument);
  EXPECT_THROW(mixbench::make_mqar_sequences(1, 0, 8, kBosTokenId, 1), std::invalid_argument);
  EXPECT_THROW(mixbench::make_mqar_sequences(1, 8, 0, kBosTokenId, 1), std::invalid_argument);
  EXPECT_THROW(mixbench::make_mqar_sequences(1, 20, 8, 15, 1), std::invalid_argument) << "not enough distinct keys";
}

TEST_P(MqarProbeTest, should_score_a_model_that_recalls_every_binding_as_fully_accurate) {
  constexpr int kPairs = 3;
  constexpr int kVocabularySize = 16;
  const mixbench::TokenSequences sequences = mixbench::make_mqar_sequences(2, kPairs, 64, 15, 9);
  const mx::array token_ids = mixbench::token_rows(sequences, 0, 2, GetParam());
  std::vector<int> recalled(sequences.token_ids.begin(), sequences.token_ids.end());
  // Every position predicts the next token of its own sequence, which is right at each queried key.
  std::vector<int> predictions(recalled.size(), 0);
  for (std::size_t entry = 0; entry + 1 < recalled.size(); ++entry) {
    predictions[entry] = recalled[entry + 1];
  }
  mixbench::MqarTotals totals;
  mixbench::accumulate_mqar_batch(
      totals, confident_logits(2, sequences.sequence_length, kVocabularySize, predictions, GetParam()), token_ids,
      kPairs, 64, GetParam());
  EXPECT_EQ(totals.query_count, 2 * kPairs);
  EXPECT_EQ(totals.correct_count, 2 * kPairs);
}

TEST_P(MqarProbeTest, should_count_only_the_queried_positions_and_every_miss) {
  constexpr int kPairs = 3;
  const mixbench::TokenSequences sequences = mixbench::make_mqar_sequences(1, kPairs, 64, 15, 9);
  const mx::array token_ids = mixbench::token_rows(sequences, 0, 1, GetParam());
  std::vector<int> predictions(static_cast<std::size_t>(sequences.sequence_length), 0);
  // Right at the first queried key, wrong at the second, silent at the third; the rest of the sequence,
  // where a wrong answer must not count, predicts garbage.
  for (int query_index = 0; query_index < kPairs; ++query_index) {
    const std::size_t key_position = static_cast<std::size_t>(mixbench::mqar_query_key_position(kPairs, query_index));
    predictions[key_position] = query_index == 0 ? sequences.token_ids[key_position + 1]
                                                 : (sequences.token_ids[key_position + 1] + 1) % 16;
  }
  mixbench::MqarTotals totals;
  mixbench::accumulate_mqar_batch(totals, confident_logits(1, sequences.sequence_length, 16, predictions, GetParam()),
                                  token_ids, kPairs, 64, GetParam());
  EXPECT_EQ(totals.correct_count, 1);
  EXPECT_EQ(totals.query_count, 3);
}

TEST_P(MqarProbeTest, should_reject_a_batch_that_does_not_match_the_layout) {
  const mx::array wrong_ids = mx::zeros({1, 10}, mx::int32, GetParam());
  const mx::array wrong_logits = mx::zeros({1, 10, 16}, mx::float32, GetParam());
  mixbench::MqarTotals totals;
  EXPECT_THROW(mixbench::accumulate_mqar_batch(totals, wrong_logits, wrong_ids, 3, 64, GetParam()),
               std::invalid_argument);
}

TEST_P(MqarProbeTest, should_run_every_pair_count_through_a_model) {
  const support::TinyProbeModel model = support::make_tiny_probe_model(3, GetParam());
  mixbench::MqarProbeConfig config;
  config.pair_counts = {1, 2};
  config.max_queries = 1;  // 1 + 2 * 2 + 2 = 7 tokens, inside the tiny 8-token context
  config.sequence_count = 3;
  config.micro_batch = 2;
  config.bos_token_id = support::kTinyBosTokenId;
  config.informative_pair_count = 1;
  config.informative_accuracy_floor = 0.5;
  std::ostringstream progress;
  const std::vector<mixbench::MqarResult> results =
      mixbench::run_mqar_probe(model.spec, model.parameters, config, 4, progress, GetParam());
  ASSERT_EQ(results.size(), 2U);
  EXPECT_EQ(results[0].pair_count, 1);
  EXPECT_EQ(results[1].query_count, 1);
  for (const mixbench::MqarResult& result : results) {
    EXPECT_GE(result.accuracy, 0.0);
    EXPECT_LE(result.accuracy, 1.0);
  }
}

TEST(MqarInformative, should_gate_on_the_accuracy_at_the_informative_pair_count) {
  mixbench::MqarProbeConfig config;
  config.informative_pair_count = 16;
  config.informative_accuracy_floor = 0.5;
  EXPECT_TRUE(mixbench::mqar_is_informative({{8, 8, 1, 0.1}, {16, 16, 1, 0.5}}, config));
  EXPECT_FALSE(mixbench::mqar_is_informative({{16, 16, 1, 0.4999}}, config));
  EXPECT_FALSE(mixbench::mqar_is_informative({{8, 8, 1, 0.9}}, config)) << "an unmeasured gate is not informative";
}
