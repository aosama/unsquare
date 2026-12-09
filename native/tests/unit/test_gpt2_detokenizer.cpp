#include "mixbench/gpt2_detokenizer.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2_test_vocabulary.hpp"
#include "mixbench/gpt2_tokenizer.hpp"

namespace {

// Merges a real vocabulary has ("Ġ" is the space byte's symbol), so the round trips go through merged
// tokens as well as single bytes, plus the special token as its own symbol.
mixbench::testing::TestVocabulary round_trip_vocabulary() {
  return mixbench::testing::make_test_vocabulary(
      {{"h", "e"}, {"Ġ", "t"}, {"Ġt", "he"}, {"l", "l"}, {"he", "ll"}, {"Ã", "©"}}, {"<|endoftext|>"});
}

std::string round_trip(const std::string& utf8_text) {
  const mixbench::testing::TestVocabulary vocabulary = round_trip_vocabulary();
  mixbench::Gpt2Tokenizer tokenizer(vocabulary.token_id_by_symbol, vocabulary.merge_rules);
  const mixbench::Gpt2Detokenizer detokenizer(vocabulary.token_id_by_symbol);
  return detokenizer.decode_bytes(tokenizer.encode(utf8_text));
}

const std::string kReplacementCharacter = "\xEF\xBF\xBD";

}  // namespace

TEST(Gpt2Detokenizer, should_round_trip_ascii_text_through_merged_tokens) {
  for (const std::string ascii_text : {"hello the hell", "Hello, world! It's 2026.", "x", "the"}) {
    EXPECT_EQ(round_trip(ascii_text), ascii_text);
  }
}

TEST(Gpt2Detokenizer, should_round_trip_unicode_text_byte_for_byte) {
  for (const std::string unicode_text :
       {"caf\xC3\xA9 na\xC3\xAFve", "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "emoji \xF0\x9F\x99\x82!", "\xC3\xA9"}) {
    EXPECT_EQ(round_trip(unicode_text), unicode_text);
  }
}

TEST(Gpt2Detokenizer, should_round_trip_whitespace_edge_cases) {
  for (const std::string whitespace_text :
       {"  leading", "trailing  ", "\n\n", "a  b   c", "\t tab\r\n", " ", "line one\nline two\n\n"}) {
    EXPECT_EQ(round_trip(whitespace_text), whitespace_text);
  }
}

TEST(Gpt2Detokenizer, should_decode_an_empty_token_list_to_an_empty_string) {
  EXPECT_EQ(round_trip(""), "");
}

TEST(Gpt2Detokenizer, should_decode_the_end_of_text_token_to_its_literal_spelling) {
  EXPECT_EQ(round_trip("one<|endoftext|>two"), "one<|endoftext|>two");
}

TEST(Gpt2Detokenizer, should_reject_an_id_the_vocabulary_does_not_define) {
  const mixbench::testing::TestVocabulary vocabulary = round_trip_vocabulary();
  const mixbench::Gpt2Detokenizer detokenizer(vocabulary.token_id_by_symbol);
  const auto undefined_id = static_cast<std::int32_t>(vocabulary.token_id_by_symbol.size());
  EXPECT_THROW(detokenizer.decode_bytes(std::vector<std::int32_t>{undefined_id}), std::invalid_argument);
  EXPECT_THROW(detokenizer.decode_bytes(std::vector<std::int32_t>{-1}), std::invalid_argument);
}

TEST(Gpt2Detokenizer, should_reject_a_vocabulary_symbol_outside_the_byte_alphabet) {
  mixbench::testing::TestVocabulary vocabulary = mixbench::testing::make_test_vocabulary({});
  vocabulary.token_id_by_symbol.emplace("\xE2\x82\xAC", 256);  // U+20AC is no GPT-2 byte symbol
  EXPECT_THROW(mixbench::Gpt2Detokenizer{vocabulary.token_id_by_symbol}, std::invalid_argument);
}

TEST(Gpt2Detokenizer, should_reject_negative_or_duplicate_token_ids_in_vocabulary) {
  mixbench::testing::TestVocabulary negative_vocab = mixbench::testing::make_test_vocabulary({});
  negative_vocab.token_id_by_symbol.emplace("ab", -1);
  EXPECT_THROW(mixbench::Gpt2Detokenizer{negative_vocab.token_id_by_symbol}, std::invalid_argument);

  mixbench::testing::TestVocabulary duplicate_vocab = mixbench::testing::make_test_vocabulary({});
  duplicate_vocab.token_id_by_symbol.emplace("ab", 0);
  EXPECT_THROW(mixbench::Gpt2Detokenizer{duplicate_vocab.token_id_by_symbol}, std::invalid_argument);
}

TEST(Gpt2Detokenizer, should_join_a_character_split_across_two_tokens) {
  // Without merges, "é" (two UTF-8 bytes) is two byte tokens: alone, the first is half a character.
  const mixbench::testing::TestVocabulary vocabulary = mixbench::testing::make_test_vocabulary({});
  const mixbench::Gpt2Detokenizer detokenizer(vocabulary.token_id_by_symbol);
  EXPECT_EQ(detokenizer.decode_bytes(std::vector<std::int32_t>{0xC3, 0xA9}), "\xC3\xA9");
  EXPECT_EQ(mixbench::replace_invalid_utf8(detokenizer.decode_bytes(std::vector<std::int32_t>{0xC3})),
            kReplacementCharacter);
}

TEST(Utf8Repair, should_keep_valid_text_unchanged) {
  const std::string valid_text = "plain, caf\xC3\xA9, \xE6\x97\xA5, \xF0\x9F\x99\x82";
  EXPECT_EQ(mixbench::replace_invalid_utf8(valid_text), valid_text);
  EXPECT_EQ(mixbench::replace_invalid_utf8(""), "");
}

TEST(Utf8Repair, should_replace_each_maximal_ill_formed_subsequence_once) {
  EXPECT_EQ(mixbench::replace_invalid_utf8("a\xE2\x82"), "a" + kReplacementCharacter)
      << "a character cut off at the end is one replacement, as Python's errors='replace' gives";
  EXPECT_EQ(mixbench::replace_invalid_utf8("\x80x"), kReplacementCharacter + "x");
  EXPECT_EQ(mixbench::replace_invalid_utf8("\xC0\xAF"), kReplacementCharacter + kReplacementCharacter)
      << "an overlong lead byte is never valid";
  EXPECT_EQ(mixbench::replace_invalid_utf8("\xED\xA0\x80"),
            kReplacementCharacter + kReplacementCharacter + kReplacementCharacter)
      << "an encoded surrogate is three replacements";
  EXPECT_EQ(mixbench::replace_invalid_utf8("\xF4\x90\x80\x80"),
            kReplacementCharacter + kReplacementCharacter + kReplacementCharacter + kReplacementCharacter)
      << "nothing above U+10FFFF";
}
