#include "mixbench/gpt2_detokenizer.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>

#include "mixbench/gpt2_byte_alphabet.hpp"

namespace mixbench {

namespace {

constexpr std::string_view kReplacementCharacter = "\xEF\xBF\xBD";  // U+FFFD in UTF-8

using ByteBySymbol = std::unordered_map<std::string, char>;

ByteBySymbol byte_by_symbol() {
  const std::array<std::string, 256> symbol_by_byte = gpt2_byte_symbols();
  ByteBySymbol symbol_bytes;
  for (std::size_t byte_value = 0; byte_value < symbol_by_byte.size(); ++byte_value) {
    symbol_bytes.emplace(symbol_by_byte[byte_value], static_cast<char>(byte_value));
  }
  return symbol_bytes;
}

// Byte symbols are code points below U+0144, so each is one or two UTF-8 bytes; the lead byte says which.
std::size_t utf8_character_length(unsigned char lead_byte) {
  if (lead_byte < 0x80) {
    return 1;
  }
  if ((lead_byte & 0xE0) == 0xC0) {
    return 2;
  }
  if ((lead_byte & 0xF0) == 0xE0) {
    return 3;
  }
  return 4;
}

std::string symbol_to_bytes(const std::string& symbol, const ByteBySymbol& symbol_bytes) {
  std::string token_bytes;
  for (std::size_t character_offset = 0; character_offset < symbol.size();) {
    const std::size_t character_length = utf8_character_length(static_cast<unsigned char>(symbol[character_offset]));
    const auto found = symbol_bytes.find(symbol.substr(character_offset, character_length));
    if (found == symbol_bytes.end()) {
      throw std::invalid_argument("GPT-2 vocabulary symbol '" + symbol + "' holds a character outside the byte alphabet");
    }
    token_bytes.push_back(found->second);
    character_offset += character_length;
  }
  return token_bytes;
}

// How many bytes one UTF-8 character at `offset` spans, and whether it is well formed. An ill-formed
// sequence spans its lead byte plus the continuation bytes that were still acceptable (the "maximal
// subpart" of Unicode 15, section 3.9), so a character cut off by the token limit becomes one U+FFFD.
struct Utf8CharacterScan {
  std::size_t byte_count;
  bool is_well_formed;
};

Utf8CharacterScan scan_utf8_character(std::string_view raw_bytes, std::size_t offset) {
  const auto lead_byte = static_cast<unsigned char>(raw_bytes[offset]);
  if (lead_byte < 0x80) {
    return {1, true};
  }
  int continuation_count = 0;
  unsigned char lowest_second_byte = 0x80;
  unsigned char highest_second_byte = 0xBF;
  if (lead_byte >= 0xC2 && lead_byte <= 0xDF) {
    continuation_count = 1;
  } else if (lead_byte >= 0xE0 && lead_byte <= 0xEF) {
    continuation_count = 2;
    lowest_second_byte = lead_byte == 0xE0 ? 0xA0 : 0x80;   // no overlong forms
    highest_second_byte = lead_byte == 0xED ? 0x9F : 0xBF;  // no surrogates
  } else if (lead_byte >= 0xF0 && lead_byte <= 0xF4) {
    continuation_count = 3;
    lowest_second_byte = lead_byte == 0xF0 ? 0x90 : 0x80;
    highest_second_byte = lead_byte == 0xF4 ? 0x8F : 0xBF;  // nothing above U+10FFFF
  } else {
    return {1, false};
  }
  std::size_t byte_count = 1;
  for (int continuation_index = 0; continuation_index < continuation_count; ++continuation_index) {
    if (offset + byte_count >= raw_bytes.size()) {
      return {byte_count, false};
    }
    const auto continuation_byte = static_cast<unsigned char>(raw_bytes[offset + byte_count]);
    const unsigned char lowest = continuation_index == 0 ? lowest_second_byte : 0x80;
    const unsigned char highest = continuation_index == 0 ? highest_second_byte : 0xBF;
    if (continuation_byte < lowest || continuation_byte > highest) {
      return {byte_count, false};
    }
    ++byte_count;
  }
  return {byte_count, true};
}

}  // namespace

Gpt2Detokenizer::Gpt2Detokenizer(const Gpt2TokenIdBySymbol& token_id_by_symbol) {
  const ByteBySymbol symbol_bytes = byte_by_symbol();
  std::int64_t largest_token_id = -1;
  for (const auto& [symbol, token_id] : token_id_by_symbol) {
    if (token_id < 0) {
      throw std::invalid_argument("GPT-2 vocabulary token id must be non-negative, got " + std::to_string(token_id));
    }
    largest_token_id = std::max<std::int64_t>(largest_token_id, token_id);
  }
  if (largest_token_id >= 0) {
    bytes_by_token_id_.resize(static_cast<std::size_t>(largest_token_id + 1));
  }
  for (const auto& [symbol, token_id] : token_id_by_symbol) {
    const std::size_t slot_index = static_cast<std::size_t>(token_id);
    if (bytes_by_token_id_[slot_index].has_value()) {
      throw std::invalid_argument("GPT-2 vocabulary defines duplicate token id " + std::to_string(token_id));
    }
    bytes_by_token_id_[slot_index] = symbol_to_bytes(symbol, symbol_bytes);
  }
}

Gpt2Detokenizer Gpt2Detokenizer::from_vocabulary_file(const std::filesystem::path& vocabulary_path) {
  return Gpt2Detokenizer(load_gpt2_vocabulary(vocabulary_path));
}

std::string Gpt2Detokenizer::decode_bytes(std::span<const std::int32_t> token_ids) const {
  std::string decoded_bytes;
  for (const std::int32_t token_id : token_ids) {
    const bool is_in_range = token_id >= 0 && static_cast<std::size_t>(token_id) < bytes_by_token_id_.size();
    if (!is_in_range || !bytes_by_token_id_[static_cast<std::size_t>(token_id)]) {
      throw std::invalid_argument("token id " + std::to_string(token_id) + " is not in the GPT-2 vocabulary");
    }
    decoded_bytes += *bytes_by_token_id_[static_cast<std::size_t>(token_id)];
  }
  return decoded_bytes;
}

std::string replace_invalid_utf8(std::string_view raw_bytes) {
  std::string display_text;
  display_text.reserve(raw_bytes.size());
  for (std::size_t offset = 0; offset < raw_bytes.size();) {
    const Utf8CharacterScan character = scan_utf8_character(raw_bytes, offset);
    if (character.is_well_formed) {
      display_text.append(raw_bytes.substr(offset, character.byte_count));
    } else {
      display_text.append(kReplacementCharacter);
    }
    offset += character.byte_count;
  }
  return display_text;
}

}  // namespace mixbench
