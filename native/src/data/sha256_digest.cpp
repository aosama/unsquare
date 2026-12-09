#include "mixbench/sha256_digest.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace mixbench {

namespace {

constexpr std::size_t kSha256BlockBytes = 64;
constexpr std::array<std::uint32_t, 64> kSha256RoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

constexpr std::array<std::uint32_t, 8> kSha256InitialState = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

std::uint32_t read_big_endian_word(const std::byte* word_bytes) {
  return (static_cast<std::uint32_t>(std::to_integer<unsigned char>(word_bytes[0])) << 24) |
         (static_cast<std::uint32_t>(std::to_integer<unsigned char>(word_bytes[1])) << 16) |
         (static_cast<std::uint32_t>(std::to_integer<unsigned char>(word_bytes[2])) << 8) |
         static_cast<std::uint32_t>(std::to_integer<unsigned char>(word_bytes[3]));
}

// Compresses one 64-byte FIPS 180-4 SHA-256 block into `hash_state`.
void compress_sha256_block(std::array<std::uint32_t, 8>& hash_state, const std::byte* block_bytes) {
  std::array<std::uint32_t, 64> schedule{};
  for (std::size_t word_index = 0; word_index < 16; ++word_index) {
    schedule[word_index] = read_big_endian_word(block_bytes + word_index * 4);
  }
  for (std::size_t word_index = 16; word_index < 64; ++word_index) {
    const std::uint32_t sigma_low = std::rotr(schedule[word_index - 15], 7) ^
                                    std::rotr(schedule[word_index - 15], 18) ^ (schedule[word_index - 15] >> 3);
    const std::uint32_t sigma_high = std::rotr(schedule[word_index - 2], 17) ^
                                     std::rotr(schedule[word_index - 2], 19) ^ (schedule[word_index - 2] >> 10);
    schedule[word_index] = schedule[word_index - 16] + sigma_low + schedule[word_index - 7] + sigma_high;
  }
  std::array<std::uint32_t, 8> working = hash_state;
  for (std::size_t round_index = 0; round_index < 64; ++round_index) {
    const std::uint32_t upper_sigma1 = std::rotr(working[4], 6) ^ std::rotr(working[4], 11) ^ std::rotr(working[4], 25);
    const std::uint32_t choose = (working[4] & working[5]) ^ ((~working[4]) & working[6]);
    const std::uint32_t feedback =
        working[7] + upper_sigma1 + choose + kSha256RoundConstants[round_index] + schedule[round_index];
    const std::uint32_t upper_sigma0 = std::rotr(working[0], 2) ^ std::rotr(working[0], 13) ^ std::rotr(working[0], 22);
    const std::uint32_t majority = (working[0] & working[1]) ^ (working[0] & working[2]) ^ (working[1] & working[2]);
    working[7] = working[6];
    working[6] = working[5];
    working[5] = working[4];
    working[4] = working[3] + feedback;
    working[3] = working[2];
    working[2] = working[1];
    working[1] = working[0];
    working[0] = feedback + upper_sigma0 + majority;
  }
  for (std::size_t lane_index = 0; lane_index < 8; ++lane_index) {
    hash_state[lane_index] += working[lane_index];
  }
}

std::string format_hex_digest(const std::array<std::uint32_t, 8>& hash_state) {
  constexpr char kHexDigits[] = "0123456789abcdef";
  std::string hex_digest;
  hex_digest.reserve(64);
  for (const std::uint32_t word : hash_state) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      hex_digest.push_back(kHexDigits[(word >> shift) & 0x0Fu]);
    }
  }
  return hex_digest;
}

}  // namespace

// Pure C++20 FIPS 180-4 SHA-256 keeps corpus pinning portable across macOS and
// Linux/CUDA builds without adding an OpenSSL dependency.
std::string sha256_hex_digest(std::span<const std::byte> message_bytes) {
  std::array<std::uint32_t, 8> hash_state = kSha256InitialState;
  const std::size_t full_blocks_bytes = (message_bytes.size() / kSha256BlockBytes) * kSha256BlockBytes;
  for (std::size_t offset = 0; offset < full_blocks_bytes; offset += kSha256BlockBytes) {
    compress_sha256_block(hash_state, message_bytes.data() + offset);
  }
  std::array<std::byte, kSha256BlockBytes> tail_block{};
  const std::size_t remaining_bytes = message_bytes.size() - full_blocks_bytes;
  if (remaining_bytes > 0) {
    std::copy_n(message_bytes.data() + full_blocks_bytes, remaining_bytes, tail_block.data());
  }
  tail_block[remaining_bytes] = std::byte{0x80};
  if (remaining_bytes >= 56) {
    compress_sha256_block(hash_state, tail_block.data());
    tail_block.fill(std::byte{0});
  }
  const std::uint64_t message_bit_length = static_cast<std::uint64_t>(message_bytes.size()) * 8u;
  for (std::size_t byte_index = 0; byte_index < 8; ++byte_index) {
    tail_block[56 + byte_index] = static_cast<std::byte>((message_bit_length >> (56 - byte_index * 8)) & 0xFFu);
  }
  compress_sha256_block(hash_state, tail_block.data());
  return format_hex_digest(hash_state);
}

std::string sha256_hex_of_int32_values(std::span<const std::int32_t> values) {
  // Supported hosts are little-endian, so the values' memory already is the
  // little-endian byte layout and can be hashed without a copy.
  static_assert(std::endian::native == std::endian::little, "token digests assume a little-endian host");
  return sha256_hex_digest(std::as_bytes(values));
}

}  // namespace mixbench
