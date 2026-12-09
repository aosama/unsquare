#include "mixbench/gpt2_vocabulary_files.hpp"

#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace mixbench {

namespace {

// vocab.json is one flat object of string -> int, so a 100-line scanner is the
// whole parser. A JSON library would be a new dependency for one file shape,
// and yaml-cpp's JSON-as-YAML reading is slow on 50,257 keys.
class VocabularyJsonScanner {
 public:
  VocabularyJsonScanner(std::string_view json_text, const std::string& source_name)
      : json_text_(json_text), source_name_(source_name) {}

  Gpt2TokenIdBySymbol parse_object();

 private:
  [[noreturn]] void fail(const std::string& reason) const {
    throw std::runtime_error("malformed GPT-2 vocabulary " + source_name_ + ": " + reason + " at byte " +
                             std::to_string(read_offset_));
  }
  void skip_whitespace();
  void expect(char expected_character);
  bool at_end() const { return read_offset_ >= json_text_.size(); }
  char peek() const { return at_end() ? '\0' : json_text_[read_offset_]; }
  std::uint32_t read_hex_quad();
  std::uint32_t read_escaped_code_point();
  void append_escape(std::string& decoded_symbol);
  std::string read_string();
  std::int32_t read_token_id();

  std::string_view json_text_;
  const std::string& source_name_;
  std::size_t read_offset_ = 0;
};

void append_utf8(std::string& utf8_text, std::uint32_t code_point) {
  if (code_point < 0x80) {
    utf8_text.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    utf8_text.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
    utf8_text.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else if (code_point < 0x10000) {
    utf8_text.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
    utf8_text.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    utf8_text.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  } else {
    utf8_text.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
    utf8_text.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
    utf8_text.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
    utf8_text.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
  }
}

void VocabularyJsonScanner::skip_whitespace() {
  while (!at_end() && (peek() == ' ' || peek() == '\n' || peek() == '\r' || peek() == '\t')) {
    ++read_offset_;
  }
}

void VocabularyJsonScanner::expect(char expected_character) {
  skip_whitespace();
  if (peek() != expected_character || at_end()) {
    fail(std::string("expected '") + expected_character + "'");
  }
  ++read_offset_;
}

std::uint32_t VocabularyJsonScanner::read_hex_quad() {
  std::uint32_t code_unit = 0;
  for (int digit_position = 0; digit_position < 4; ++digit_position) {
    const char hex_digit = peek();
    std::uint32_t digit_value = 0;
    if (hex_digit >= '0' && hex_digit <= '9') {
      digit_value = static_cast<std::uint32_t>(hex_digit - '0');
    } else if (hex_digit >= 'a' && hex_digit <= 'f') {
      digit_value = static_cast<std::uint32_t>(hex_digit - 'a' + 10);
    } else if (hex_digit >= 'A' && hex_digit <= 'F') {
      digit_value = static_cast<std::uint32_t>(hex_digit - 'A' + 10);
    } else {
      fail("bad \\u escape");
    }
    code_unit = code_unit * 16 + digit_value;
    ++read_offset_;
  }
  return code_unit;
}

// JSON spells code points above U+FFFF as a UTF-16 surrogate pair of \u escapes.
std::uint32_t VocabularyJsonScanner::read_escaped_code_point() {
  const std::uint32_t first_unit = read_hex_quad();
  if (first_unit >= 0xDC00 && first_unit <= 0xDFFF) {
    fail("unpaired trailing surrogate");
  }
  if (first_unit < 0xD800 || first_unit > 0xDBFF) {
    return first_unit;
  }
  if (json_text_.substr(read_offset_, 2) != "\\u") {
    fail("unpaired surrogate");
  }
  read_offset_ += 2;
  const std::uint32_t second_unit = read_hex_quad();
  if (second_unit < 0xDC00 || second_unit > 0xDFFF) {
    fail("unpaired surrogate");
  }
  return 0x10000 + ((first_unit - 0xD800) << 10) + (second_unit - 0xDC00);
}

void VocabularyJsonScanner::append_escape(std::string& decoded_symbol) {
  if (at_end()) {
    fail("unterminated escape");
  }
  const char escape_letter = peek();
  ++read_offset_;
  switch (escape_letter) {
    case '"': decoded_symbol.push_back('"'); break;
    case '\\': decoded_symbol.push_back('\\'); break;
    case '/': decoded_symbol.push_back('/'); break;
    case 'b': decoded_symbol.push_back('\b'); break;
    case 'f': decoded_symbol.push_back('\f'); break;
    case 'n': decoded_symbol.push_back('\n'); break;
    case 'r': decoded_symbol.push_back('\r'); break;
    case 't': decoded_symbol.push_back('\t'); break;
    case 'u': append_utf8(decoded_symbol, read_escaped_code_point()); break;
    default: fail("unknown escape");
  }
}

std::string VocabularyJsonScanner::read_string() {
  expect('"');
  std::string decoded_symbol;
  while (!at_end() && peek() != '"') {
    if (peek() == '\\') {
      ++read_offset_;
      append_escape(decoded_symbol);
    } else {
      decoded_symbol.push_back(peek());
      ++read_offset_;
    }
  }
  if (at_end()) {
    fail("unterminated string");
  }
  ++read_offset_;
  return decoded_symbol;
}

std::int32_t VocabularyJsonScanner::read_token_id() {
  skip_whitespace();
  std::int64_t token_id = 0;
  const std::size_t first_digit_offset = read_offset_;
  while (!at_end() && peek() >= '0' && peek() <= '9') {
    token_id = token_id * 10 + (peek() - '0');
    if (token_id > std::numeric_limits<std::int32_t>::max()) {
      fail("token id out of int32 range");
    }
    ++read_offset_;
  }
  if (read_offset_ == first_digit_offset) {
    fail("expected a non-negative integer token id");
  }
  return static_cast<std::int32_t>(token_id);
}

Gpt2TokenIdBySymbol VocabularyJsonScanner::parse_object() {
  Gpt2TokenIdBySymbol token_id_by_symbol;
  expect('{');
  skip_whitespace();
  bool expect_entry = peek() != '}';
  while (expect_entry) {
    std::string symbol = read_string();
    expect(':');
    const std::int32_t token_id = read_token_id();
    if (!token_id_by_symbol.emplace(std::move(symbol), token_id).second) {
      fail("repeated symbol");
    }
    skip_whitespace();
    expect_entry = peek() == ',';
    if (expect_entry) {
      ++read_offset_;
    }
  }
  expect('}');
  skip_whitespace();
  if (!at_end()) {
    fail("trailing content after the object");
  }
  if (token_id_by_symbol.empty()) {
    fail("no symbols");
  }
  return token_id_by_symbol;
}

std::string read_whole_file(const std::filesystem::path& file_path, const char* file_role) {
  std::ifstream input(file_path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(std::string("cannot open GPT-2 ") + file_role + " " + file_path.string());
  }
  std::ostringstream file_contents;
  file_contents << input.rdbuf();
  return file_contents.str();
}

Gpt2MergeRule parse_merge_line(const std::string& merge_line, const std::filesystem::path& merges_path,
                               int line_number) {
  const std::size_t separator_offset = merge_line.find(' ');
  const bool has_two_symbols = separator_offset != std::string::npos && separator_offset > 0 &&
                               separator_offset + 1 < merge_line.size() &&
                               merge_line.find(' ', separator_offset + 1) == std::string::npos;
  if (!has_two_symbols) {
    throw std::runtime_error("malformed GPT-2 merges " + merges_path.string() + ": line " +
                             std::to_string(line_number) + " is not two space-separated symbols");
  }
  return {merge_line.substr(0, separator_offset), merge_line.substr(separator_offset + 1)};
}

}  // namespace

Gpt2TokenIdBySymbol parse_gpt2_vocabulary_json(std::string_view json_text, const std::string& source_name) {
  VocabularyJsonScanner scanner(json_text, source_name);
  return scanner.parse_object();
}

Gpt2TokenIdBySymbol load_gpt2_vocabulary(const std::filesystem::path& vocabulary_path) {
  const std::string json_text = read_whole_file(vocabulary_path, "vocabulary");
  return parse_gpt2_vocabulary_json(json_text, vocabulary_path.string());
}

std::vector<Gpt2MergeRule> load_gpt2_merges(const std::filesystem::path& merges_path) {
  std::istringstream merges_text(read_whole_file(merges_path, "merges"));
  std::vector<Gpt2MergeRule> merge_rules;
  std::string merge_line;
  int line_number = 0;
  while (std::getline(merges_text, merge_line)) {
    ++line_number;
    if (!merge_line.empty() && merge_line.back() == '\r') {
      merge_line.pop_back();
    }
    // Same rule as Hugging Face's merges reader: a "#version" line is a header,
    // and any other line starting with "#" is an ordinary merge ("#" is a symbol).
    const bool is_version_header = merge_line.rfind("#version", 0) == 0;
    if (is_version_header || merge_line.empty()) {
      continue;
    }
    merge_rules.push_back(parse_merge_line(merge_line, merges_path, line_number));
  }
  return merge_rules;
}

}  // namespace mixbench
