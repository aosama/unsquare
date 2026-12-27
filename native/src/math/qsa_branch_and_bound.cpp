#include "mixbench/qsa_branch_and_bound.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace mixbench {

namespace {

constexpr int kSupportedSuperBlockSize = 32;
constexpr int kMetalIndexerHeads = 4;
constexpr int kMetalIndexerDim = 128;
constexpr int kSubspaceCount = 8;
constexpr int kMaxMetalKeptBlocks = 512;

void validate_qsa_inputs(const mx::array& queries, const mx::array& block_keys,
                         const mx::array& complete_block_counts, int kept_block_count) {
  if (queries.ndim() != 3 || block_keys.ndim() != 2 || complete_block_counts.ndim() != 1) {
    throw std::invalid_argument("QSA expects queries [Q, H, D], block_keys [B, D], complete_counts [Q]");
  }
  const mx::Dtype dtype = queries.dtype();
  if ((dtype != mx::float32 && dtype != mx::bfloat16) || block_keys.dtype() != dtype) {
    throw std::invalid_argument("QSA queries and block_keys must share dtype float32 or bfloat16");
  }
  if (complete_block_counts.dtype() != mx::int32) {
    throw std::invalid_argument("QSA complete_block_counts must be int32");
  }
  const int query_count = queries.shape(0);
  const int head_count = queries.shape(1);
  const int head_dim = queries.shape(2);
  const int block_count = block_keys.shape(0);
  if (query_count < 1 || head_count < 1 || head_dim < 1 || block_count < 1) {
    throw std::invalid_argument("QSA dimensions must all be positive");
  }
  if (block_keys.shape(1) != head_dim || complete_block_counts.shape(0) != query_count) {
    throw std::invalid_argument("QSA head_dim or query_count mismatch");
  }
  if (kept_block_count < 1 || kept_block_count > block_count) {
    throw std::invalid_argument("QSA kept_block_count must lie in [1, block_count]");
  }
}

bool can_use_qsa_metal(const mx::array& queries, int kept_block_count, mx::StreamOrDevice stream) {
  return mx::metal::is_available() && mx::to_stream(stream).device == mx::Device::gpu &&
         queries.shape(1) == kMetalIndexerHeads && queries.shape(2) == kMetalIndexerDim &&
         kept_block_count <= kMaxMetalKeptBlocks;
}

// Shared MSL primitives for QSA 4-head x 128-dim scoring and exact order-preserving IEEE-754
// radix selection (ties broken toward smaller block index: key = (score_rank << 0), checked
// via strict (score > pivot || (score == pivot && block_idx <= max_tie_idx))).
constexpr const char* kQsaMetalHeader = R"METAL(
inline uint float_to_ordered_key(float score) {
  const uint bits = as_type<uint>(score);
  return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

// 4-way butterfly reduce-scatter across a 32-lane simdgroup for 4 query heads x 128 dims
// (4 elements per lane). Identical reduction tree for fine blocks, centroids, and AABB bounds
// so IEEE-754 monotonicity holds to 0 ULPs.
inline float reduce_four_head_relu_sum(float d0, float d1, float d2, float d3,
                                       uint lane, float inv_sqrt_d) {
  const bool hi16 = (lane & 16u) != 0u;
  const bool hi8 = (lane & 8u) != 0u;
  float p0 = hi16 ? d2 : d0;
  float p1 = hi16 ? d3 : d1;
  p0 += metal::simd_shuffle_xor(hi16 ? d0 : d2, 16u);
  p1 += metal::simd_shuffle_xor(hi16 ? d1 : d3, 16u);
  float ph = hi8 ? p1 : p0;
  ph += metal::simd_shuffle_xor(hi8 ? p0 : p1, 8u);
  ph += metal::simd_shuffle_xor(ph, 4u);
  ph += metal::simd_shuffle_xor(ph, 2u);
  ph += metal::simd_shuffle_xor(ph, 1u);
  const float relu_h = (ph > 0.0f) ? ph : 0.0f;
  const float sum_01 = relu_h + metal::simd_shuffle_down(relu_h, 8u);
  const float total = sum_01 + metal::simd_shuffle_down(sum_01, 16u);
  return total * inv_sqrt_d;
}

template <typename InT>
inline float score_one_128d_key(const device InT* key_ptr, uint lane, float inv_sqrt_d,
                                float4 q_h0, float4 q_h1, float4 q_h2, float4 q_h3) {
  const float4 kv = float4(*(const device vec<InT, 4>*)(key_ptr + lane * 4u));
  float d0 = metal::fma(q_h0.x, kv.x, metal::fma(q_h0.y, kv.y, metal::fma(q_h0.z, kv.z, q_h0.w * kv.w)));
  float d1 = metal::fma(q_h1.x, kv.x, metal::fma(q_h1.y, kv.y, metal::fma(q_h1.z, kv.z, q_h1.w * kv.w)));
  float d2 = metal::fma(q_h2.x, kv.x, metal::fma(q_h2.y, kv.y, metal::fma(q_h2.z, kv.z, q_h2.w * kv.w)));
  float d3 = metal::fma(q_h3.x, kv.x, metal::fma(q_h3.y, kv.y, metal::fma(q_h3.z, kv.z, q_h3.w * kv.w)));
  return reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
}
)METAL";

// Flat baseline scorer: computes all [Q, B] scores on GPU.
const mx::fast::CustomKernelFunction& qsa_flat_score_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_flat_scores",
      {"queries", "block_keys", "complete_counts", "inv_sqrt_d_arr"},
      {"scores"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint block_group = threadgroup_position_in_grid.x;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint block_count = uint(block_keys_shape[0]);
        const uint first_block = block_group * 16u;
        if (first_block >= block_count) return;

        const int comp = complete_counts[q_idx];
        const float inv_sqrt_d = inv_sqrt_d_arr[0];
        const device InT* q_base = queries + ulong(q_idx) * 4ul * 128ul;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(q_base + 0u * 128u + lane * 4u));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(q_base + 1u * 128u + lane * 4u));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(q_base + 2u * 128u + lane * 4u));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(q_base + 3u * 128u + lane * 4u));

        const uint block_end = metal::min(first_block + 16u, block_count);
        for (uint b = first_block; b < block_end; ++b) {
          if (int(b) >= comp) {
            if (lane == 0u) scores[ulong(q_idx) * ulong(block_count) + b] = -INFINITY;
            continue;
          }
          const float sc = score_one_128d_key<InT>(block_keys + ulong(b) * 128ul, lane, inv_sqrt_d, q0, q1, q2, q3);
          if (lane == 0u) scores[ulong(q_idx) * ulong(block_count) + b] = sc;
        }
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Pass 1 of Branch-and-Bound (AABB): scores [Q, G] Jensen centroid lower bounds and exact
// monotone interval [box_min, box_max] upper bounds in a single launch.
const mx::fast::CustomKernelFunction& qsa_aabb_bounds_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_aabb_bounds",
      {"queries", "centroids", "box_min", "box_max", "complete_counts", "inv_sqrt_d_arr"},
      {"lower_bounds", "upper_bounds"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint sb_group = threadgroup_position_in_grid.x;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint sb_count = uint(centroids_shape[0]);
        const uint first_sb = sb_group * 8u;
        if (first_sb >= sb_count) return;

        const int comp = complete_counts[q_idx];
        const float inv_sqrt_d = inv_sqrt_d_arr[0];
        const device InT* q_base = queries + ulong(q_idx) * 4ul * 128ul;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(q_base + 0u * 128u + lane * 4u));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(q_base + 1u * 128u + lane * 4u));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(q_base + 2u * 128u + lane * 4u));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(q_base + 3u * 128u + lane * 4u));

        const uint sb_end = metal::min(first_sb + 8u, sb_count);
        for (uint g = first_sb; g < sb_end; ++g) {
          const int sb_start_block = int(g * 32u);
          const ulong out_off = ulong(q_idx) * ulong(sb_count) + g;
          if (sb_start_block >= comp) {
            if (lane == 0u) {
              lower_bounds[out_off] = -INFINITY;
              upper_bounds[out_off] = -INFINITY;
            }
            continue;
          }
          // Partial active tail super-block cannot safely use full-32 centroid as a lower bound,
          // so force its expansion (upper = +INF, lower = -INF).
          if (sb_start_block + 32 > comp) {
            if (lane == 0u) {
              lower_bounds[out_off] = -INFINITY;
              upper_bounds[out_off] = INFINITY;
            }
            continue;
          }
          const float lb = score_one_128d_key<float>(centroids + ulong(g) * 128ul, lane, inv_sqrt_d, q0, q1, q2, q3);
          const float4 bmin = *(const device float4*)(box_min + ulong(g) * 128ul + lane * 4u);
          const float4 bmax = *(const device float4*)(box_max + ulong(g) * 128ul + lane * 4u);

          const float4 u0 = select(bmin, bmax, q0 >= 0.0f);
          const float4 u1 = select(bmin, bmax, q1 >= 0.0f);
          const float4 u2 = select(bmin, bmax, q2 >= 0.0f);
          const float4 u3 = select(bmin, bmax, q3 >= 0.0f);
          float d0 = metal::fma(q0.x, u0.x, metal::fma(q0.y, u0.y, metal::fma(q0.z, u0.z, q0.w * u0.w)));
          float d1 = metal::fma(q1.x, u1.x, metal::fma(q1.y, u1.y, metal::fma(q1.z, u1.z, q1.w * u1.w)));
          float d2 = metal::fma(q2.x, u2.x, metal::fma(q2.y, u2.y, metal::fma(q2.z, u2.z, q2.w * u2.w)));
          float d3 = metal::fma(q3.x, u3.x, metal::fma(q3.y, u3.y, metal::fma(q3.z, u3.z, q3.w * u3.w)));
          const float ub = reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
          if (lane == 0u) {
            lower_bounds[out_off] = lb;
            upper_bounds[out_off] = ub;
          }
        }
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Pass 1 of Branch-and-Bound (L2 Ball): reads ONLY centroids [G, 128] + scalar radii [G]
// to compute both Jensen lower bounds and tight single-ball Cauchy-Schwarz upper bounds
// (avoids compounding extreme-value tail slack across 8 or 128 independent coordinates).
const mx::fast::CustomKernelFunction& qsa_ball_bounds_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_ball_bounds",
      {"queries", "centroids", "subspace_radii", "complete_counts", "inv_sqrt_d_arr"},
      {"lower_bounds", "upper_bounds"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint sb_group = threadgroup_position_in_grid.x;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint sb_count = uint(centroids_shape[0]);
        const uint first_sb = sb_group * 8u;
        if (first_sb >= sb_count) return;

        const int comp = complete_counts[q_idx];
        const float inv_sqrt_d = inv_sqrt_d_arr[0];
        const device InT* q_base = queries + ulong(q_idx) * 4ul * 128ul;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(q_base + 0u * 128u + lane * 4u));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(q_base + 1u * 128u + lane * 4u));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(q_base + 2u * 128u + lane * 4u));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(q_base + 3u * 128u + lane * 4u));

        // Full 128-dim L2 norm per head, divided by 32 so adding (q_norm / 32) * radius on every
        // lane inside reduce_four_head_relu_sum adds exact ||q_h||_2 * rho_g before ReLU!
        const float q0_norm_lane = metal::sqrt(metal::simd_sum(metal::dot(q0, q0))) * (1.0f / 32.0f);
        const float q1_norm_lane = metal::sqrt(metal::simd_sum(metal::dot(q1, q1))) * (1.0f / 32.0f);
        const float q2_norm_lane = metal::sqrt(metal::simd_sum(metal::dot(q2, q2))) * (1.0f / 32.0f);
        const float q3_norm_lane = metal::sqrt(metal::simd_sum(metal::dot(q3, q3))) * (1.0f / 32.0f);

        const uint sb_end = metal::min(first_sb + 8u, sb_count);
        for (uint g = first_sb; g < sb_end; ++g) {
          const int sb_start_block = int(g * 32u);
          const ulong out_off = ulong(q_idx) * ulong(sb_count) + g;
          if (sb_start_block >= comp) {
            if (lane == 0u) { lower_bounds[out_off] = -INFINITY; upper_bounds[out_off] = -INFINITY; }
            continue;
          }
          if (sb_start_block + 32 > comp) {
            if (lane == 0u) { lower_bounds[out_off] = -INFINITY; upper_bounds[out_off] = INFINITY; }
            continue;
          }
          const float4 mu = *(const device float4*)(centroids + ulong(g) * 128ul + lane * 4u);
          const float rad = subspace_radii[g];
          const float d0 = metal::fma(q0.x, mu.x, metal::fma(q0.y, mu.y, metal::fma(q0.z, mu.z, q0.w * mu.w)));
          const float d1 = metal::fma(q1.x, mu.x, metal::fma(q1.y, mu.y, metal::fma(q1.z, mu.z, q1.w * mu.w)));
          const float d2 = metal::fma(q2.x, mu.x, metal::fma(q2.y, mu.y, metal::fma(q2.z, mu.z, q2.w * mu.w)));
          const float d3 = metal::fma(q3.x, mu.x, metal::fma(q3.y, mu.y, metal::fma(q3.z, mu.z, q3.w * mu.w)));
          const float lb = reduce_four_head_relu_sum(d0, d1, d2, d3, lane, inv_sqrt_d);
          const float ub = reduce_four_head_relu_sum(
              metal::fma(q0_norm_lane, rad, d0),
              metal::fma(q1_norm_lane, rad, d1),
              metal::fma(q2_norm_lane, rad, d2),
              metal::fma(q3_norm_lane, rad, d3), lane, inv_sqrt_d);
          if (lane == 0u) {
            lower_bounds[out_off] = lb;
            upper_bounds[out_off] = ub;
          }
        }
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Pass 2: 256-thread (8-simdgroup) per-query threshold finder + super-block compactor.
// Finds top seed super-blocks via 3-pass radix select on lower_bounds, scores ONLY those seed
// fine blocks to obtain an exact K-th score floor tau_K, and compacts all super-blocks with
// upper_bounds >= tau_K into surviving_sbs [Q, G] with count surviving_counts [Q].
const mx::fast::CustomKernelFunction& qsa_prune_superblocks_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_prune_superblocks",
      {"queries", "block_keys", "lower_bounds", "upper_bounds", "complete_counts", "meta_ints", "inv_sqrt_d_arr"},
      {"surviving_sbs", "surviving_counts"},
      R"METAL(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5u;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint sb_count = uint(lower_bounds_shape[1]);
        const uint kept_k = uint(meta_ints[0]);
        const uint seed_sb_target = metal::min(sb_count, (kept_k + 31u) / 32u + 8u);
        const int comp = complete_counts[q_idx];
        const float inv_sqrt_d = inv_sqrt_d_arr[0];

        threadgroup metal::atomic_uint hist[2048];
        threadgroup uint sg_totals[8];
        threadgroup uint shared_pivot;
        threadgroup uint shared_greater;
        threadgroup uint seed_sbs[32];
        threadgroup uint shared_seed_count;
        threadgroup float seed_fine_scores[1024];

        const ulong lb_base = ulong(q_idx) * ulong(sb_count);
        // Step A: 3-pass radix select over lower_bounds[q] to pick up to 32 high-Jensen seed super-blocks.
        const uint actual_seed_target = metal::min(seed_sb_target, 32u);
        uint prefix_mask = 0u;
        uint prefix_val = 0u;
        uint rem = actual_seed_target;
        for (uint pass = 0u; pass < 3u; ++pass) {
          const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
          const uint buckets = (pass < 2u) ? 2048u : 1024u;
          const uint bmask = buckets - 1u;
          for (uint b = tid; b < buckets; b += 256u) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint g = tid; g < sb_count; g += 256u) {
            const float lv = lower_bounds[lb_base + g];
            if (lv > -INFINITY) {
              const uint key = float_to_ordered_key(lv);
              if ((key & prefix_mask) == prefix_val) {
                metal::atomic_fetch_add_explicit(&hist[(key >> shift) & bmask], 1u, metal::memory_order_relaxed);
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          const uint b_per_sg = buckets / 8u;
          const uint b_per_lane = b_per_sg / 32u;
          uint lsum = 0u;
          for (uint o = 0u; o < b_per_lane; ++o) {
            lsum += metal::atomic_load_explicit(&hist[sg * b_per_sg + lane * b_per_lane + o], metal::memory_order_relaxed);
          }
          const uint sg_sum = metal::simd_sum(lsum);
          if (lane == 0u) sg_totals[sg] = sg_sum;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (tid == 0u) {
            uint acc = 0u;
            uint win_b = 0u;
            for (int b = int(buckets) - 1; b >= 0; --b) {
              const uint c = metal::atomic_load_explicit(&hist[uint(b)], metal::memory_order_relaxed);
              if (acc + c >= rem) { win_b = uint(b); break; }
              acc += c;
            }
            shared_pivot = win_b;
            shared_greater = acc;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          rem -= shared_greater;
          prefix_val |= (shared_pivot << shift);
          prefix_mask |= (bmask << shift);
        }

        if (tid == 0u) shared_seed_count = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < sb_count; g += 256u) {
          const float lv = lower_bounds[lb_base + g];
          if (lv > -INFINITY && float_to_ordered_key(lv) >= prefix_val) {
            const uint slot = metal::atomic_fetch_add_explicit(
                reinterpret_cast<threadgroup metal::atomic_uint*>(&shared_seed_count), 1u, metal::memory_order_relaxed);
            if (slot < 32u) seed_sbs[slot] = g;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_seeds = metal::min(shared_seed_count, 32u);

        // Step B: Score up to 32 * 32 = 1024 fine blocks across the 8 simdgroups to obtain exact floor tau_K.
        const device InT* q_base = queries + ulong(q_idx) * 4ul * 128ul;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(q_base + 0u * 128u + lane * 4u));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(q_base + 1u * 128u + lane * 4u));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(q_base + 2u * 128u + lane * 4u));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(q_base + 3u * 128u + lane * 4u));

        const uint total_seed_blocks = num_seeds * 32u;
        for (uint sb_local = sg; sb_local < num_seeds; sb_local += 8u) {
          const uint g = seed_sbs[sb_local];
          for (uint off = 0u; off < 32u; ++off) {
            const uint b = g * 32u + off;
            float sc = -INFINITY;
            if (int(b) < comp) {
              sc = score_one_128d_key<InT>(block_keys + ulong(b) * 128ul, lane, inv_sqrt_d, q0, q1, q2, q3);
            }
            if (lane == 0u) seed_fine_scores[sb_local * 32u + off] = sc;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tau_floor = -INFINITY;
        if (total_seed_blocks >= kept_k) {
          uint p_mask = 0u;
          uint p_val = 0u;
          uint r_rem = kept_k;
          for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint buckets = (pass < 2u) ? 2048u : 1024u;
            const uint bmask = buckets - 1u;
            for (uint b = tid; b < buckets; b += 256u) {
              metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < total_seed_blocks; idx += 256u) {
              const uint key = float_to_ordered_key(seed_fine_scores[idx]);
              if ((key & p_mask) == p_val) {
                metal::atomic_fetch_add_explicit(&hist[(key >> shift) & bmask], 1u, metal::memory_order_relaxed);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
              uint acc = 0u;
              uint win_b = 0u;
              for (int b = int(buckets) - 1; b >= 0; --b) {
                const uint c = metal::atomic_load_explicit(&hist[uint(b)], metal::memory_order_relaxed);
                if (acc + c >= r_rem) { win_b = uint(b); break; }
                acc += c;
              }
              shared_pivot = win_b;
              shared_greater = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            r_rem -= shared_greater;
            p_val |= (shared_pivot << shift);
            p_mask |= (bmask << shift);
          }
          const uint orig_bits = (p_val & 0x80000000u) ? (p_val ^ 0x80000000u) : (~p_val);
          tau_floor = as_type<float>(orig_bits);
        }

        // Step C: Compact all super-blocks whose upper_bound >= tau_floor in ascending order.
        if (tid == 0u) shared_seed_count = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong out_sb_base = ulong(q_idx) * ulong(sb_count);
        for (uint base_g = 0u; base_g < sb_count; base_g += 256u) {
          const uint g = base_g + tid;
          const bool keep = (g < sb_count) && (int(g * 32u) < comp) && (upper_bounds[lb_base + g] >= tau_floor);
          const uint sg_keep = metal::simd_prefix_exclusive_sum(keep ? 1u : 0u);
          const uint sg_tot = metal::simd_sum(keep ? 1u : 0u);
          if (lane == 0u) sg_totals[sg] = sg_tot;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          uint sg_off = 0u;
          for (uint s = 0u; s < sg; ++s) sg_off += sg_totals[s];
          const uint base_out = shared_seed_count;
          if (keep) {
            surviving_sbs[out_sb_base + base_out + sg_off + sg_keep] = int(g);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            uint chunk_tot = 0u;
            for (uint s = 0u; s < 8u; ++s) chunk_tot += sg_totals[s];
            shared_seed_count += chunk_tot;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) surviving_counts[q_idx] = int(shared_seed_count);
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Pass 3a: Score ONLY fine blocks belonging to surviving_sbs[q, 0..surviving_counts[q])!
const mx::fast::CustomKernelFunction& qsa_score_surviving_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_score_surviving",
      {"queries", "block_keys", "surviving_sbs", "surviving_counts", "complete_counts", "inv_sqrt_d_arr"},
      {"candidate_scores", "candidate_indices"},
      R"METAL(
        const uint lane = thread_position_in_threadgroup.x;
        const uint surv_idx = threadgroup_position_in_grid.x;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint max_sb_count = uint(surviving_sbs_shape[1]);
        const uint surv_count = uint(surviving_counts[q_idx]);
        if (surv_idx >= surv_count) return;

        const uint g = uint(surviving_sbs[ulong(q_idx) * ulong(max_sb_count) + surv_idx]);
        const int comp = complete_counts[q_idx];
        const float inv_sqrt_d = inv_sqrt_d_arr[0];
        const device InT* q_base = queries + ulong(q_idx) * 4ul * 128ul;
        const float4 q0 = float4(*(const device vec<InT, 4>*)(q_base + 0u * 128u + lane * 4u));
        const float4 q1 = float4(*(const device vec<InT, 4>*)(q_base + 1u * 128u + lane * 4u));
        const float4 q2 = float4(*(const device vec<InT, 4>*)(q_base + 2u * 128u + lane * 4u));
        const float4 q3 = float4(*(const device vec<InT, 4>*)(q_base + 3u * 128u + lane * 4u));

        const ulong cand_base = ulong(q_idx) * ulong(max_sb_count * 32u) + ulong(surv_idx) * 32ul;
        const uint block_count = uint(block_keys_shape[0]);
        for (uint off = 0u; off < 32u; ++off) {
          const uint b = g * 32u + off;
          float sc = -INFINITY;
          if (b < block_count && int(b) < comp) {
            sc = score_one_128d_key<InT>(block_keys + ulong(b) * 128ul, lane, inv_sqrt_d, q0, q1, q2, q3);
          }
          if (lane == 0u) {
            candidate_scores[cand_base + off] = sc;
            candidate_indices[cand_base + off] = int(b);
          }
        }
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Exact order-preserving 3-pass radix top-K selector over either flat [Q, B] scores (mode 0)
// or compacted [Q, surv_count * 32] candidates (mode 1). Emits kept_blocks [Q, K] in strictly
// ascending block index order, breaking score ties toward smaller block indices.
const mx::fast::CustomKernelFunction& qsa_exact_radix_topk_metal_kernel() {
  static const mx::fast::CustomKernelFunction kernel = mx::fast::metal_kernel(
      "mixbench_qsa_exact_radix_topk",
      {"scores", "candidate_indices", "active_counts", "meta_ints"},
      {"kept_blocks"},
      R"METAL(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint sg = tid >> 5u;
        const uint q_idx = threadgroup_position_in_grid.y;
        const uint row_stride = uint(scores_shape[1]);
        const uint active_count = uint(active_counts[q_idx]);
        const uint kept_k = uint(meta_ints[0]);
        const bool use_indirect_indices = (meta_ints[1] != 0);

        threadgroup metal::atomic_uint hist[2048];
        threadgroup uint sg_totals[8];
        threadgroup uint shared_pivot;
        threadgroup uint shared_greater;
        threadgroup uint shared_tie_cutoff_pos;
        threadgroup uint shared_out_cursor;

        const ulong row_base = ulong(q_idx) * ulong(row_stride);
        uint prefix_mask = 0u;
        uint prefix_val = 0u;
        uint rem = kept_k;

        for (uint pass = 0u; pass < 3u; ++pass) {
          const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
          const uint buckets = (pass < 2u) ? 2048u : 1024u;
          const uint bmask = buckets - 1u;
          for (uint b = tid; b < buckets; b += 256u) {
            metal::atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          for (uint i = tid; i < active_count; i += 256u) {
            const uint key = float_to_ordered_key(scores[row_base + i]);
            if ((key & prefix_mask) == prefix_val) {
              metal::atomic_fetch_add_explicit(&hist[(key >> shift) & bmask], 1u, metal::memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);

          if (tid == 0u) {
            uint acc = 0u;
            uint win_b = 0u;
            for (int b = int(buckets) - 1; b >= 0; --b) {
              const uint c = metal::atomic_load_explicit(&hist[uint(b)], metal::memory_order_relaxed);
              if (acc + c >= rem) { win_b = uint(b); break; }
              acc += c;
            }
            shared_pivot = win_b;
            shared_greater = acc;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          rem -= shared_greater;
          prefix_val |= (shared_pivot << shift);
          prefix_mask |= (bmask << shift);
        }

        // Count strictly greater keys across the row so `tie_needed = kept_k - strictly_greater`
        // earliest positions with `key == prefix_val` are selected deterministically.
        uint local_strict = 0u;
        for (uint i = tid; i < active_count; i += 256u) {
          if (float_to_ordered_key(scores[row_base + i]) > prefix_val) ++local_strict;
        }
        const uint sg_strict = metal::simd_sum(local_strict);
        if (lane == 0u) sg_totals[sg] = sg_strict;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          uint total_strict = 0u;
          for (uint s = 0u; s < 8u; ++s) total_strict += sg_totals[s];
          shared_tie_cutoff_pos = kept_k - total_strict;
          shared_out_cursor = 0u;
          shared_greater = 0u;  // reuse as running tie counter
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stream in ascending candidate position order (which equals ascending block index order!)
        // so emitted kept_blocks are automatically sorted ascending with deterministic tie-breaking.
        const ulong out_base = ulong(q_idx) * ulong(kept_k);
        for (uint base_i = 0u; base_i < active_count; base_i += 256u) {
          const uint i = base_i + tid;
          const uint key = (i < active_count) ? float_to_ordered_key(scores[row_base + i]) : 0u;
          const bool is_tie = (i < active_count) && (key == prefix_val);
          const uint sg_tie_prefix = metal::simd_prefix_exclusive_sum(is_tie ? 1u : 0u);
          const uint sg_tie_tot = metal::simd_sum(is_tie ? 1u : 0u);
          if (lane == 0u) sg_totals[sg] = sg_tie_tot;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          uint tie_rank = shared_greater + sg_tie_prefix;
          for (uint s = 0u; s < sg; ++s) tie_rank += sg_totals[s];

          const bool selected = (i < active_count) && ((key > prefix_val) || (is_tie && tie_rank < shared_tie_cutoff_pos));
          const uint sg_sel_prefix = metal::simd_prefix_exclusive_sum(selected ? 1u : 0u);
          const uint sg_sel_tot = metal::simd_sum(selected ? 1u : 0u);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (lane == 0u) sg_totals[sg] = sg_sel_tot;
          threadgroup_barrier(mem_flags::mem_threadgroup);

          uint sel_offset = shared_out_cursor + sg_sel_prefix;
          for (uint s = 0u; s < sg; ++s) sel_offset += sg_totals[s];
          if (selected) {
            const int blk_idx = use_indirect_indices ? candidate_indices[row_base + i] : int(i);
            kept_blocks[out_base + sel_offset] = blk_idx;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            uint chunk_sel = 0u;
            for (uint s = 0u; s < 8u; ++s) chunk_sel += sg_totals[s];
            shared_out_cursor += chunk_sel;
          }
          // Recompute chunk tie total cleanly to advance shared_greater.
          if (lane == 0u) sg_totals[sg] = sg_tie_tot;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            uint chunk_ties = 0u;
            for (uint s = 0u; s < 8u; ++s) chunk_ties += sg_totals[s];
            shared_greater += chunk_ties;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      )METAL",
      kQsaMetalHeader,
      /*ensure_row_contiguous=*/true);
  return kernel;
}

// Host/CPU exact reference implementation for arbitrary head counts & dimensions.
float compute_host_qsa_score(const float* query_heads, const float* block_key, int head_count, int head_dim,
                             float inv_sqrt_d) {
  float sum_relu = 0.0f;
  for (int h = 0; h < head_count; ++h) {
    const float* q_ptr = query_heads + h * head_dim;
    float dot_val = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      dot_val += q_ptr[d] * block_key[d];
    }
    if (dot_val > 0.0f) {
      sum_relu += dot_val;
    }
  }
  return sum_relu * inv_sqrt_d;
}

std::vector<std::int32_t> select_topk_ascending_host(const std::vector<float>& row_scores, int active_blocks,
                                                     int kept_k) {
  std::vector<int> candidates(static_cast<std::size_t>(active_blocks));
  for (int b = 0; b < active_blocks; ++b) {
    candidates[static_cast<std::size_t>(b)] = b;
  }
  std::partial_sort(candidates.begin(), candidates.begin() + kept_k, candidates.end(),
                    [&](int lhs, int rhs) {
                      const float sl = row_scores[static_cast<std::size_t>(lhs)];
                      const float sr = row_scores[static_cast<std::size_t>(rhs)];
                      if (sl != sr) return sl > sr;
                      return lhs < rhs;
                    });
  std::vector<std::int32_t> kept(candidates.begin(), candidates.begin() + kept_k);
  std::sort(kept.begin(), kept.end());
  return kept;
}

std::vector<float> array_to_host_f32(const mx::array& arr, mx::StreamOrDevice stream) {
  const mx::array contiguous_f32 = mx::contiguous(mx::astype(arr, mx::float32, stream), false, stream);
  mx::eval(contiguous_f32);
  const float* ptr = contiguous_f32.data<float>();
  return std::vector<float>(ptr, ptr + contiguous_f32.size());
}

std::vector<std::int32_t> array_to_host_i32(const mx::array& arr, mx::StreamOrDevice stream) {
  const mx::array contiguous_i32 = mx::contiguous(arr, false, stream);
  mx::eval(contiguous_i32);
  const std::int32_t* ptr = contiguous_i32.data<std::int32_t>();
  return std::vector<std::int32_t>(ptr, ptr + contiguous_i32.size());
}

}  // namespace

QsaSuperBlockIndex build_qsa_super_block_index(const mx::array& block_keys, QsaBoundKind bound_kind,
                                               int superblock_size, mx::StreamOrDevice stream) {
  if (block_keys.ndim() != 2 || block_keys.shape(0) < 1 || block_keys.shape(1) < 1) {
    throw std::invalid_argument("build_qsa_super_block_index expects non-empty [B, D] block_keys");
  }
  if (block_keys.dtype() != mx::float32 && block_keys.dtype() != mx::bfloat16) {
    throw std::invalid_argument("build_qsa_super_block_index expects float32 or bfloat16 block_keys");
  }
  if (superblock_size != kSupportedSuperBlockSize) {
    throw std::invalid_argument("QSA super-block pyramid currently requires superblock_size == 32");
  }
  const int block_count = block_keys.shape(0);
  const int head_dim = block_keys.shape(1);
  if (bound_kind == QsaBoundKind::SubspaceL2Ball && (head_dim % kSubspaceCount != 0)) {
    throw std::invalid_argument("SubspaceL2Ball requires head_dim divisible by 8");
  }

  const int superblock_count = (block_count + superblock_size - 1) / superblock_size;
  const int pad_rows = superblock_count * superblock_size - block_count;
  const mx::array keys_f32 = mx::astype(block_keys, mx::float32, stream);

  // Pad any partial trailing super-block by repeating the last valid key so box_min/box_max
  // remain tight over valid entries; partial active tails are forced-expanded at query time anyway.
  mx::array grouped_f32 = keys_f32;
  if (pad_rows > 0) {
    const mx::array last_row = mx::slice(keys_f32, {block_count - 1, 0}, {block_count, head_dim}, stream);
    const mx::array tail_pad = mx::broadcast_to(last_row, {pad_rows, head_dim}, stream);
    grouped_f32 = mx::concatenate({keys_f32, tail_pad}, 0, stream);
  }
  grouped_f32 = mx::reshape(grouped_f32, {superblock_count, superblock_size, head_dim}, stream);

  const mx::array centroids = mx::mean(grouped_f32, 1, false, stream);
  mx::array box_min = mx::zeros({1}, mx::float32, stream);
  mx::array box_max = mx::zeros({1}, mx::float32, stream);
  mx::array subspace_radii = mx::zeros({1}, mx::float32, stream);

  if (bound_kind == QsaBoundKind::AxisAlignedBox) {
    box_min = mx::min(grouped_f32, 1, false, stream);
    box_max = mx::max(grouped_f32, 1, false, stream);
    mx::eval({centroids, box_min, box_max});
  } else {
    const mx::array centered = mx::subtract(grouped_f32, mx::expand_dims(centroids, 1, stream), stream);
    const mx::array row_norms = mx::sqrt(mx::sum(mx::square(centered, stream), -1, false, stream), stream);
    // Conservative IEEE-754 safety factor (1 + 64 * eps) + 1e-6f prevents any FMA rounding under-bound.
    subspace_radii = mx::add(mx::multiply(mx::max(row_norms, 1, false, stream), mx::array(1.00001f), stream),
                             mx::array(1e-6f), stream);
    mx::eval({centroids, subspace_radii});
  }

  return QsaSuperBlockIndex{bound_kind, superblock_size, block_count, superblock_count, head_dim,
                            block_keys, centroids, box_min, box_max, subspace_radii};
}

mx::array select_qsa_blocks_flat(const mx::array& queries, const mx::array& block_keys,
                                 const mx::array& complete_block_counts, int kept_block_count,
                                 mx::StreamOrDevice stream) {
  validate_qsa_inputs(queries, block_keys, complete_block_counts, kept_block_count);
  const std::vector<std::int32_t> comp_host = array_to_host_i32(complete_block_counts, stream);
  const int block_count = block_keys.shape(0);
  for (std::int32_t comp : comp_host) {
    if (comp < kept_block_count || comp > block_count) {
      throw std::invalid_argument("complete_block_counts[q] must lie in [kept_block_count, block_count]");
    }
  }

  const int query_count = queries.shape(0);
  const int head_count = queries.shape(1);
  const int head_dim = queries.shape(2);
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  if (can_use_qsa_metal(queries, kept_block_count, stream)) {
    const mx::Device device = mx::to_stream(stream).device;
    const mx::array inv_arr = mx::copy(mx::array({inv_sqrt_d}, {1}, mx::float32), device);
    const int block_groups = (block_count + 15) / 16;
    const mx::array scores = qsa_flat_score_metal_kernel()(
        {queries, block_keys, complete_block_counts, inv_arr},
        {{query_count, block_count}},
        {mx::float32},
        {block_groups * 32, query_count, 1},
        {32, 1, 1},
        {{"InT", queries.dtype()}},
        std::nullopt, false, stream)[0];

    const std::vector<std::int32_t> meta_host = {kept_block_count, 0};
    const mx::array meta_arr = mx::copy(mx::array(meta_host.data(), {2}, mx::int32), device);
    const mx::array dummy_indices = mx::zeros({1, 1}, mx::int32, device);
    return qsa_exact_radix_topk_metal_kernel()(
        {scores, dummy_indices, complete_block_counts, meta_arr},
        {{query_count, kept_block_count}},
        {mx::int32},
        {256, query_count, 1},
        {256, 1, 1},
        {},
        std::nullopt, false, stream)[0];
  }

  const std::vector<float> q_host = array_to_host_f32(queries, stream);
  const std::vector<float> k_host = array_to_host_f32(block_keys, stream);
  std::vector<std::int32_t> all_kept;
  all_kept.reserve(static_cast<std::size_t>(query_count * kept_block_count));
  for (int q = 0; q < query_count; ++q) {
    const int comp = comp_host[static_cast<std::size_t>(q)];
    std::vector<float> scores(static_cast<std::size_t>(comp));
    const float* q_ptr = q_host.data() + static_cast<std::size_t>(q * head_count * head_dim);
    for (int b = 0; b < comp; ++b) {
      scores[static_cast<std::size_t>(b)] =
          compute_host_qsa_score(q_ptr, k_host.data() + static_cast<std::size_t>(b * head_dim), head_count, head_dim,
                                 inv_sqrt_d);
    }
    const std::vector<std::int32_t> row_kept = select_topk_ascending_host(scores, comp, kept_block_count);
    all_kept.insert(all_kept.end(), row_kept.begin(), row_kept.end());
  }
  return mx::copy(mx::array(all_kept.data(), {query_count, kept_block_count}, mx::int32), mx::to_stream(stream).device);
}

QsaSelectionResult select_qsa_blocks_branch_and_bound(const mx::array& queries, const QsaSuperBlockIndex& index,
                                                      const mx::array& complete_block_counts, int kept_block_count,
                                                      mx::StreamOrDevice stream) {
  validate_qsa_inputs(queries, index.block_keys, complete_block_counts, kept_block_count);
  const std::vector<std::int32_t> comp_host = array_to_host_i32(complete_block_counts, stream);
  for (std::int32_t comp : comp_host) {
    if (comp < kept_block_count || comp > index.block_count) {
      throw std::invalid_argument("complete_block_counts[q] must lie in [kept_block_count, block_count]");
    }
  }

  const int query_count = queries.shape(0);
  const int head_count = queries.shape(1);
  const int head_dim = queries.shape(2);
  const int sb_count = index.superblock_count;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

  if (can_use_qsa_metal(queries, kept_block_count, stream)) {
    const mx::Device device = mx::to_stream(stream).device;
    const mx::array inv_arr = mx::copy(mx::array({inv_sqrt_d}, {1}, mx::float32), device);
    const int sb_groups = (sb_count + 7) / 8;

    std::vector<mx::array> bounds_outs;
    if (index.bound_kind == QsaBoundKind::AxisAlignedBox) {
      bounds_outs = qsa_aabb_bounds_metal_kernel()(
          {queries, index.centroids, index.box_min, index.box_max, complete_block_counts, inv_arr},
          {{query_count, sb_count}, {query_count, sb_count}},
          {mx::float32, mx::float32},
          {sb_groups * 32, query_count, 1},
          {32, 1, 1},
          {{"InT", queries.dtype()}},
          std::nullopt, false, stream);
    } else {
      bounds_outs = qsa_ball_bounds_metal_kernel()(
          {queries, index.centroids, index.subspace_radii, complete_block_counts, inv_arr},
          {{query_count, sb_count}, {query_count, sb_count}},
          {mx::float32, mx::float32},
          {sb_groups * 32, query_count, 1},
          {32, 1, 1},
          {{"InT", queries.dtype()}},
          std::nullopt, false, stream);
    }

    const std::vector<std::int32_t> prune_meta = {kept_block_count};
    const mx::array prune_meta_arr = mx::copy(mx::array(prune_meta.data(), {1}, mx::int32), device);
    const std::vector<mx::array> pruned = qsa_prune_superblocks_metal_kernel()(
        {queries, index.block_keys, bounds_outs[0], bounds_outs[1], complete_block_counts, prune_meta_arr, inv_arr},
        {{query_count, sb_count}, {query_count}},
        {mx::int32, mx::int32},
        {256, query_count, 1},
        {256, 1, 1},
        {{"InT", queries.dtype()}},
        std::nullopt, false, stream);

    const mx::array surviving_sbs = pruned[0];
    const mx::array surviving_counts = pruned[1];

    // Grid width uses sb_count as safe upper bound while out-of-range threadgroups exit immediately
    // on `if (surv_idx >= surviving_counts[q_idx]) return;` — zero host-GPU synchronization!
    const int max_candidates = sb_count * kSupportedSuperBlockSize;
    const std::vector<mx::array> scored_cands = qsa_score_surviving_metal_kernel()(
        {queries, index.block_keys, surviving_sbs, surviving_counts, complete_block_counts, inv_arr},
        {{query_count, max_candidates}, {query_count, max_candidates}},
        {mx::float32, mx::int32},
        {sb_count * 32, query_count, 1},
        {32, 1, 1},
        {{"InT", queries.dtype()}},
        std::nullopt, false, stream);

    const mx::array active_cand_counts =
        mx::multiply(surviving_counts, mx::array(kSupportedSuperBlockSize, mx::int32), stream);
    const std::vector<std::int32_t> topk_meta = {kept_block_count, 1};
    const mx::array topk_meta_arr = mx::copy(mx::array(topk_meta.data(), {2}, mx::int32), device);
    const mx::array kept_blocks = qsa_exact_radix_topk_metal_kernel()(
        {scored_cands[0], scored_cands[1], active_cand_counts, topk_meta_arr},
        {{query_count, kept_block_count}},
        {mx::int32},
        {256, query_count, 1},
        {256, 1, 1},
        {},
        std::nullopt, false, stream)[0];
    return {kept_blocks, surviving_counts};
  }

  // Host/CPU exact branch-and-bound fallback.
  const std::vector<float> q_host = array_to_host_f32(queries, stream);
  const std::vector<float> k_host = array_to_host_f32(index.block_keys, stream);
  const std::vector<float> mu_host = array_to_host_f32(index.centroids, stream);
  const std::vector<float> bmin_host =
      (index.bound_kind == QsaBoundKind::AxisAlignedBox) ? array_to_host_f32(index.box_min, stream) : std::vector<float>{};
  const std::vector<float> bmax_host =
      (index.bound_kind == QsaBoundKind::AxisAlignedBox) ? array_to_host_f32(index.box_max, stream) : std::vector<float>{};
  const std::vector<float> rad_host =
      (index.bound_kind == QsaBoundKind::SubspaceL2Ball) ? array_to_host_f32(index.subspace_radii, stream)
                                                         : std::vector<float>{};

  std::vector<std::int32_t> all_kept;
  std::vector<std::int32_t> surv_counts(static_cast<std::size_t>(query_count), 0);
  for (int q = 0; q < query_count; ++q) {
    const int comp = comp_host[static_cast<std::size_t>(q)];
    const float* q_ptr = q_host.data() + static_cast<std::size_t>(q * head_count * head_dim);
    std::vector<float> lower(static_cast<std::size_t>(sb_count), -INFINITY);
    std::vector<float> upper(static_cast<std::size_t>(sb_count), -INFINITY);

    for (int g = 0; g < sb_count; ++g) {
      const int sb_start = g * kSupportedSuperBlockSize;
      if (sb_start >= comp) continue;
      if (sb_start + kSupportedSuperBlockSize > comp) {
        upper[static_cast<std::size_t>(g)] = INFINITY;
        continue;
      }
      lower[static_cast<std::size_t>(g)] =
          compute_host_qsa_score(q_ptr, mu_host.data() + static_cast<std::size_t>(g * head_dim), head_count, head_dim,
                                 inv_sqrt_d);
      if (index.bound_kind == QsaBoundKind::AxisAlignedBox) {
        float u_sum = 0.0f;
        for (int h = 0; h < head_count; ++h) {
          float dot_u = 0.0f;
          for (int d = 0; d < head_dim; ++d) {
            const float qv = q_ptr[h * head_dim + d];
            const float kv = (qv >= 0.0f) ? bmax_host[static_cast<std::size_t>(g * head_dim + d)]
                                          : bmin_host[static_cast<std::size_t>(g * head_dim + d)];
            dot_u += qv * kv;
          }
          if (dot_u > 0.0f) u_sum += dot_u;
        }
        upper[static_cast<std::size_t>(g)] = u_sum * inv_sqrt_d;
      } else {
        float u_sum = 0.0f;
        const float rad = rad_host[static_cast<std::size_t>(g)];
        for (int h = 0; h < head_count; ++h) {
          float dot_mu = 0.0f;
          float q_norm_sq = 0.0f;
          for (int d = 0; d < head_dim; ++d) {
            const float qv = q_ptr[h * head_dim + d];
            dot_mu += qv * mu_host[static_cast<std::size_t>(g * head_dim + d)];
            q_norm_sq += qv * qv;
          }
          dot_mu += std::sqrt(q_norm_sq) * rad;
          if (dot_mu > 0.0f) u_sum += dot_mu;
        }
        upper[static_cast<std::size_t>(g)] = u_sum * inv_sqrt_d;
      }
    }

    const int seed_target = std::min(sb_count, (kept_block_count + 31) / 32 + 8);
    std::vector<int> sb_order(static_cast<std::size_t>(sb_count));
    for (int g = 0; g < sb_count; ++g) sb_order[static_cast<std::size_t>(g)] = g;
    std::partial_sort(sb_order.begin(), sb_order.begin() + seed_target, sb_order.end(),
                      [&](int a, int b) { return lower[static_cast<std::size_t>(a)] > lower[static_cast<std::size_t>(b)]; });

    std::vector<float> seed_scores;
    for (int s = 0; s < seed_target; ++s) {
      const int g = sb_order[static_cast<std::size_t>(s)];
      if (lower[static_cast<std::size_t>(g)] == -INFINITY) continue;
      for (int off = 0; off < kSupportedSuperBlockSize; ++off) {
        const int b = g * kSupportedSuperBlockSize + off;
        if (b < comp) {
          seed_scores.push_back(compute_host_qsa_score(
              q_ptr, k_host.data() + static_cast<std::size_t>(b * head_dim), head_count, head_dim, inv_sqrt_d));
        }
      }
    }
    float tau_floor = -INFINITY;
    if (static_cast<int>(seed_scores.size()) >= kept_block_count) {
      std::nth_element(seed_scores.begin(), seed_scores.begin() + (kept_block_count - 1), seed_scores.end(),
                       std::greater<float>());
      tau_floor = seed_scores[static_cast<std::size_t>(kept_block_count - 1)];
    }

    std::vector<std::pair<float, int>> cand_pairs;
    int surv = 0;
    for (int g = 0; g < sb_count; ++g) {
      if (g * kSupportedSuperBlockSize < comp && upper[static_cast<std::size_t>(g)] >= tau_floor) {
        ++surv;
        for (int off = 0; off < kSupportedSuperBlockSize; ++off) {
          const int b = g * kSupportedSuperBlockSize + off;
          if (b < comp) {
            const float sc = compute_host_qsa_score(
                q_ptr, k_host.data() + static_cast<std::size_t>(b * head_dim), head_count, head_dim, inv_sqrt_d);
            cand_pairs.emplace_back(sc, b);
          }
        }
      }
    }
    surv_counts[static_cast<std::size_t>(q)] = surv;
    std::partial_sort(cand_pairs.begin(), cand_pairs.begin() + kept_block_count, cand_pairs.end(),
                      [](const auto& lhs, const auto& rhs) {
                        if (lhs.first != rhs.first) return lhs.first > rhs.first;
                        return lhs.second < rhs.second;
                      });
    std::vector<std::int32_t> row_kept(static_cast<std::size_t>(kept_block_count));
    for (int i = 0; i < kept_block_count; ++i) {
      row_kept[static_cast<std::size_t>(i)] = cand_pairs[static_cast<std::size_t>(i)].second;
    }
    std::sort(row_kept.begin(), row_kept.end());
    all_kept.insert(all_kept.end(), row_kept.begin(), row_kept.end());
  }

  const mx::Device device = mx::to_stream(stream).device;
  return {mx::copy(mx::array(all_kept.data(), {query_count, kept_block_count}, mx::int32), device),
          mx::copy(mx::array(surv_counts.data(), {query_count}, mx::int32), device)};
}

}  // namespace mixbench
