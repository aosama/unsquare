#include "mixbench/gated_deltanet/unit_lower_inverse.hpp"
#include "mixbench/matmul_precision.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "gated_delta_reference.hpp"
#include "gated_delta_test_sequences.hpp"
#include "mlx_test_support.hpp"

namespace mx = mlx::core;
namespace support = mixbench::testing;
namespace gated_deltanet = mixbench::gated_deltanet;

namespace {

class GatedDeltaUnitLowerInverse : public support::DeviceTest {};

// matrix_count unit lower-triangular size x size matrices with strictly lower entries scaled by
// entry_scale, concatenated row-major.
std::vector<float> random_unit_lower(int matrix_count, int size, float entry_scale, unsigned seed) {
  std::vector<float> matrices = support::random_float_values(static_cast<std::size_t>(matrix_count) * size * size, seed);
  for (int matrix_index = 0; matrix_index < matrix_count; ++matrix_index) {
    for (int row = 0; row < size; ++row) {
      for (int column = 0; column < size; ++column) {
        float& matrix_entry = matrices[(static_cast<std::size_t>(matrix_index) * size + row) * size + column];
        matrix_entry = row == column ? 1.0f : (row > column ? entry_scale * matrix_entry : 0.0f);
      }
    }
  }
  return matrices;
}

// The double reference of every matrix in the batch, concatenated.
std::vector<double> reference_inverses(const std::vector<float>& matrices, int matrix_count, int size) {
  std::vector<double> inverses;
  const std::size_t matrix_entries = static_cast<std::size_t>(size) * size;
  for (int matrix_index = 0; matrix_index < matrix_count; ++matrix_index) {
    const std::vector<double> one_inverse = gated_delta_oracle::unit_lower_triangular_inverse(
        gated_delta_testing::widened(matrices, matrix_index * matrix_entries, matrix_entries), size);
    inverses.insert(inverses.end(), one_inverse.begin(), one_inverse.end());
  }
  return inverses;
}

// The delta rule's own matrix for one chunk with near-duplicate keys and alpha = 1:
// I + strictLower(beta_i k_i . k_j), the case that breaks Neumann doubling in float32.
std::vector<float> near_duplicate_key_matrix(int size, unsigned seed) {
  constexpr int kKeyWidth = 16;
  std::vector<float> keys = support::random_float_values(static_cast<std::size_t>(size) * kKeyWidth, seed);
  const std::vector<float> shared_key = support::random_float_values(kKeyWidth, seed + 1);
  for (int row = 0; row < size; ++row) {
    for (int component = 0; component < kKeyWidth; ++component) {
      keys[row * kKeyWidth + component] = shared_key[component] + 1e-3f * keys[row * kKeyWidth + component];
    }
  }
  gated_delta_testing::normalize_rows(keys, kKeyWidth);
  std::vector<float> matrix(static_cast<std::size_t>(size) * size, 0.0f);
  for (int row = 0; row < size; ++row) {
    matrix[row * size + row] = 1.0f;
    for (int column = 0; column < row; ++column) {
      double overlap = 0.0;
      for (int component = 0; component < kKeyWidth; ++component) {
        overlap += static_cast<double>(keys[row * kKeyWidth + component]) * keys[column * kKeyWidth + component];
      }
      matrix[row * size + column] = static_cast<float>(0.99 * overlap);
    }
  }
  return matrix;
}

}  // namespace

MIXBENCH_INSTANTIATE_DEVICE_TESTS(GatedDeltaUnitLowerInverse);

TEST_P(GatedDeltaUnitLowerInverse, should_match_forward_substitution_for_powers_of_two_and_other_sizes) {
  for (const int size : {1, 2, 3, 5, 8, 31, 64, 65}) {
    const std::vector<float> matrices = random_unit_lower(6, size, 2.0f / static_cast<float>(size), 100 + size);
    const mx::array inverse = gated_deltanet::invert_unit_lower_triangular(
        support::to_device_array(matrices, {2, 3, size, size}, GetParam()), GetParam());
    ASSERT_EQ(inverse.shape(), (mx::Shape{2, 3, size, size}));
    EXPECT_TRUE(support::is_close(support::to_host_floats(inverse), reference_inverses(matrices, 6, size), 1e-5, 1e-4))
        << "size " << size;
  }
}

TEST_P(GatedDeltaUnitLowerInverse, should_stay_accurate_for_near_duplicate_keys) {
  for (const int size : {16, 64}) {
    const std::vector<float> matrix = near_duplicate_key_matrix(size, 7);
    const mx::array inverse = gated_deltanet::invert_unit_lower_triangular(
        support::to_device_array(matrix, {size, size}, GetParam()), GetParam());
    const std::vector<double> reference = reference_inverses(matrix, 1, size);
    EXPECT_TRUE(support::is_close(support::to_host_floats(inverse), reference, 1e-4, 1e-4)) << "size " << size;
    // T T^-1 = I in float32 too: the inverse is not merely close to the reference but usable.
    const mx::array product = mx::matmul(support::to_device_array(matrix, {size, size}, GetParam()), inverse);
    const std::vector<double> identity_entries =
        support::widen_to_double(support::to_host_floats(mx::eye(size, mx::float32, GetParam())));
    EXPECT_TRUE(support::is_close(support::to_host_floats(product), identity_entries, 1e-4, 0.0)) << "size " << size;
  }
}

TEST_P(GatedDeltaUnitLowerInverse, should_return_the_identity_for_the_identity) {
  const std::vector<float> inverse = support::to_host_floats(
      gated_deltanet::invert_unit_lower_triangular(mx::eye(8, mx::float32, GetParam()), GetParam()));
  EXPECT_EQ(inverse, support::to_host_floats(mx::eye(8, mx::float32, GetParam())));
}

TEST_P(GatedDeltaUnitLowerInverse, should_leave_earlier_rows_bit_identical_when_a_later_row_changes) {
  constexpr int kSize = 64;
  // Test both an 8x8 tile boundary (row 40) and an interior row within an 8x8 tile (row 43).
  for (const int changed_row : {21, 40, 43}) {
    std::vector<float> matrix = random_unit_lower(1, kSize, 0.3f, 9 + static_cast<unsigned>(changed_row));
    const std::vector<float> before = support::to_host_floats(gated_deltanet::invert_unit_lower_triangular(
        support::to_device_array(matrix, {kSize, kSize}, GetParam()), GetParam()));
    for (int column = 0; column < changed_row; ++column) matrix[changed_row * kSize + column] *= 1000.0f;
    const std::vector<float> after = support::to_host_floats(gated_deltanet::invert_unit_lower_triangular(
        support::to_device_array(matrix, {kSize, kSize}, GetParam()), GetParam()));
    EXPECT_EQ(std::vector<float>(before.begin(), before.begin() + changed_row * kSize),
              std::vector<float>(after.begin(), after.begin() + changed_row * kSize))
        << "changed_row=" << changed_row;
    EXPECT_NE(before, after) << "changed_row=" << changed_row;
  }
}

TEST_P(GatedDeltaUnitLowerInverse, should_match_legacy_row_sweep_solver_on_qwen4_half_and_full_chunk_sizes) {
  for (const int chunk_size : {16, 32, 64}) {
    const std::vector<float> batch_host =
        random_unit_lower(32, chunk_size, 1.8f / static_cast<float>(chunk_size), 700 + chunk_size);
    const mx::array batch_input = support::to_device_array(batch_host, {32, chunk_size, chunk_size}, GetParam());
    const std::vector<float> blocked_out =
        support::to_host_floats(gated_deltanet::invert_unit_lower_triangular(batch_input, GetParam()));
    const std::vector<float> sweep_out =
        support::to_host_floats(gated_deltanet::invert_unit_lower_triangular_row_sweep_metal(batch_input, GetParam()));
    EXPECT_TRUE(support::is_close(blocked_out, support::widen_to_double(sweep_out), 1e-5, 1e-4))
        << "chunk_size=" << chunk_size;
  }
}

TEST_P(GatedDeltaUnitLowerInverse, should_reject_vectors_and_non_square_matrices) {
  EXPECT_THROW(gated_deltanet::invert_unit_lower_triangular(mx::ones({4}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::invert_unit_lower_triangular(mx::ones({2, 4, 3}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
  EXPECT_THROW(gated_deltanet::invert_unit_lower_triangular(mx::zeros({1, 0, 0}, mx::float32, GetParam()), GetParam()),
               std::invalid_argument);
}

TEST(GatedDeltaUnitLowerInverseVjp, should_match_cpu_vjp_on_gpu_and_zero_upper_and_diagonal_gradients) {
  if (!mx::metal::is_available()) {
    GTEST_SKIP() << "no Metal GPU available";
  }
  mixbench::apply_matmul_precision(mixbench::MatmulPrecision::Float32);
  for (const int size : {2, 32, 33, 64}) {
    SCOPED_TRACE("size=" + std::to_string(size));
    const std::vector<float> input_host = random_unit_lower(2, size, 1.5f / static_cast<float>(size), 300 + size);
    const std::vector<float> cot_host =
        support::random_float_values(static_cast<std::size_t>(2) * size * size, 400 + size);
    auto grad_on = [&](const mx::Device& device) {
      const mx::array matrix = support::to_device_array(input_host, {2, size, size}, device);
      const mx::array cot = support::to_device_array(cot_host, {2, size, size}, device);
      auto loss = [&](const std::vector<mx::array>& args) -> std::vector<mx::array> {
        const mx::array inv = gated_deltanet::invert_unit_lower_triangular(args[0], device);
        return {mx::sum(mx::multiply(inv, cot, device), false, device)};
      };
      return support::to_host_floats(mx::value_and_grad(loss, std::vector<int>{0})({matrix}).second[0]);
    };
    const std::vector<float> cpu_grad = grad_on(mx::Device::cpu);
    const std::vector<float> gpu_grad = grad_on(mx::Device::gpu);
    EXPECT_TRUE(support::is_close(gpu_grad, support::widen_to_double(cpu_grad), 1e-3, 1e-3));
    for (int batch_index = 0; batch_index < 2; ++batch_index) {
      for (int row = 0; row < size; ++row) {
        for (int col = row; col < size; ++col) {
          EXPECT_EQ(gpu_grad[(static_cast<std::size_t>(batch_index) * size + row) * size + col], 0.0f);
        }
      }
    }
  }
}
