# Instructions for the Unsquare Project

- **Unsquare** is a native C++20/MLX toolkit (Apple Silicon Metal + Linux CUDA) focused on **zero-weight-change mathematical & GPU-kernel acceleration** for hybrid Gated DeltaNet + Sparse-Attention models (such as `Qwen/Qwen4-35B-A3B` + `DFlash2`), tracked in the **Unsquare 3.0 Roadmap** (Issue #48):
  1. **Track 1 (#44):** Prologue-fused lazy rank-$a$ WY delta commit for speculative draft-tree verification (`native/methods/gated_deltanet/include/mixbench/gated_deltanet/draft_tree_verification.hpp`), eliminating second-pass `60 MiB` recurrent-state replay reads and dispatches at 0-ULP bit-identity.
  2. **Track 2 (#45):** Stack-free parallel `8x8` register + `simdgroup_float8x8` blocked triangular inversion (`native/methods/gated_deltanet/src/solve/unit_lower_inverse.cpp`, arXiv:2605.21325), eliminating per-thread stack `alloca`s and 63-barrier warp divergence.
  3. **Track 3 (#46):** Exact convex branch-and-bound super-block pyramid for ReLU-sum sparse-attention indexers (`native/include/mixbench/qsa_branch_and_bound.hpp`, inspired by PISA arXiv:2609.31093), returning 100% bit-identical `kept_blocks` with sublinear candidate pruning.
  4. **Track 4 (#47):** In-place circular ring-buffer `8:1` GQA Flash Metal kernel for fixed-window speculative drafters (`native/include/mixbench/drafter_ring_gqa.hpp`).
- The C++ bench code keeps its `mixbench` namespace and app names; historical methods studied during Unsquare 1.0/2.0 remain under `native/methods/` and `docs/` with their regression tests intact.
- All research code is C++20 on Apple MLX under `native/`; it is the only research language in this repo. The Python reference was retired in Issue #5 T6.1, so do not add Python code.
- Build, test, and run instructions are in `native/README.md`. Historical conversion findings and deviations remain recorded in `docs/realmodel-report.md` and `docs/deviations.md`.
