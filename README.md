# Unsquare

**Unsquare** is a native C++20/[MLX](https://github.com/ml-explore/mlx) toolkit (Apple Silicon Metal + Linux CUDA) for **zero-weight-change mathematical and GPU-kernel acceleration** of hybrid `Gated DeltaNet` + Sparse-Attention models (such as 3:1 `Gated DeltaNet` + ReLU-sum sparse-attention backbones paired with fixed-window speculative drafters), with strict bit-exactness, causality, and recall verification.

The **Unsquare 3.0 Roadmap** is in [Issue #48](https://github.com/aosama/unsquare/issues/48) (superseding [Issue #42](https://github.com/aosama/unsquare/issues/42) and [Issue #15](https://github.com/aosama/unsquare/issues/15)) and centers on four zero-weight-change acceleration tracks:

1. **Prologue-Fused Lazy Rank-$a$ WY Delta Commit ([#44](https://github.com/aosama/unsquare/issues/44)):** Emits compact per-row scalar residuals $\boldsymbol{\delta}_{r,h}$ during speculative draft-tree DFS verification and folds the accepted chain's rank-$a$ update directly into the next round's register load prologue — eliminating second-pass `60 MiB` recurrent-state reads and warp reductions at 0-ULP bit-identity (`1.18×` on 8-row chains, `1.17×` on 16-row branching trees).
2. **Stack-Free Blocked Matrix-Unit Triangular Inversion ([#45](https://github.com/aosama/unsquare/issues/45), [arXiv:2605.21325](https://arxiv.org/abs/2605.21325)):** Replaces 63-barrier row-sweep WY triangular inversion (`(I + L)^{-1}`) with 4-way parallel `8×8` scalar-register solves (`0` stack `alloca`s) and `simdgroup_float8x8` block-causal merges (`8 → 16 → 32 → 64`), achieving `1.58×–1.62×` speedup with intra-tile row-causal 0-ULP bit-identity.
3. **Exact Convex Branch-and-Bound QSA Super-Block Pyramid ([#46](https://github.com/aosama/unsquare/issues/46), inspired by PISA [arXiv:2609.31093](https://arxiv.org/abs/2609.31093)):** Exploits convexity of the 4-head ReLU-sum sparse-attention scorer (`QSA`) via Jensen centroid lower bounds and single-$L_2$-ball Cauchy-Schwarz upper bounds (`0.1%` metadata overhead), pruning `88%–93.4%` of candidate super-blocks and delivering **`1.16×` at 128K, `1.92×` at 256K, `2.86×` at 512K, and `5.02×` at 1M tokens** with `0` index mismatches against flat scoring.
4. **In-Place Circular Ring-Buffer `8:1` GQA Flash Kernel ([#47](https://github.com/aosama/unsquare/issues/47)):** Replaces per-round KV slice/concat shifts and dense boolean attention masks on fixed-window (`w=2048`) `head_dim=256` speculative drafters with an `O(1)` wrap-around ring buffer and a zero-SRAM, zero-barrier `8:1` GQA split-KV Flash Metal kernel (`1.55×` speedup).

### Evolution: From SPECTRE (1.0) & Hybrid Conversion (2.0) to Zero-Weight-Change Kernels (3.0)

The project began as an independent reproduction of **SPECTRE**, "An FFT-Based Efficient Drop-In Replacement to Self-Attention for Long Contexts" ([arXiv:2502.18394](https://arxiv.org/abs/2502.18394)), transplanted into GPT-2 small. Two findings came out of that:
- **The paper's mixing reads the future** (#2).
- **Every honest causal SPECTRE variant trails softmax attention by ~1.5× in perplexity** (#3).

In **Unsquare 1.0** (Issues #15, #33, #34), we moved to intra-layer `SlidingWindowWithSinks` + linear/recurrent attention (`Hedgehog` and `Gated DeltaNet` with LIGER gate init) on matched 10M-token WikiText-103 distillation. We proved that intra-layer windows + sinks preserve nearly full local intelligence (`94.6%–96.7%` local induction `L=16/64`, `82.2%` MQAR `D=16`, `22.81` PPL = `1.134×` vs matched softmax control `20.11`, zero causal leakage `D=0.000000`), while isolating the exact remaining bottleneck shared across the 2025–2026 literature: pure fixed-state linear layers alone still drop exact long-range copying (`L=256+`). That finding directly shaped **Unsquare 2.0** (#42).

**All research code is C++20 on Apple's [MLX](https://github.com/ml-explore/mlx), under [`native/`](native/README.md).** The PyTorch reference that produced the earliest SPECTRE numbers was ported, matched against its fixtures, and retired in Issue #5 T6.1; its numbers stay recorded in `docs/` and in the committed parity fixtures under `native/`.

## Where everything is

```
unsquare/
├── native/            # ALL research code: C++20 + MLX bench & kernels (Metal + CUDA)
│   ├── src/ include/  #   shared bench: GPT-2, distillation, eval, probes (namespace mixbench)
│   ├── methods/       #   one folder per token mixer: softmax_attention/, sliding_window/,
│   │                  #     hedgehog/, gated_delta/, log_linear_gated_delta/, spectre/
│   ├── apps/          #   mixbench_train, _distill, _eval, _probes, _leakage, _scaling, _tokenize
│   ├── configs/       #   one YAML per experiment (the only way to configure a run)
│   └── tests/         #   unit, component, integration, acceptance, performance (1,358+ tests)
├── paper/             # the original SPECTRE whitepaper, arXiv:2502.18394v7 (INPUT — not ours)
├── related-work/      # research context: Caracal / CAT lineage               (not ours)
├── runs/              # training, probe and benchmark logs (small, tracked evidence)
├── checkpoints/       # trained checkpoints (gitignored)
├── docs/              # plans, validation reports, deviations log, handoff notes
├── AGENTS.md          # agent & contributor north star
└── README.md          # this file
```

The SPECTRE author's PyTorch implementation ([jacobfa/fft](https://github.com/jacobfa/fft) @ `6aa353e`, SHA-256 recorded in [`docs/audit-vs-official.md`](docs/audit-vs-official.md)) was vendored byte-identical while the Python reference existed; it is no longer in the tree.

## Running it

Build, test, distill, evaluate, and probe from `native/`; every executable takes `--config <file.yaml>` (plus optional `--set key=value` overrides). Requirements (macOS Apple Silicon or Linux + NVIDIA CUDA, CMake, Ninja, MLX ≥ 0.32.5) and every command are in [`native/README.md`](native/README.md). In short:

```bash
cd native && cmake --workflow --preset dev            # configure, build, run tests (CPU and GPU)
cd .. && ./native/build/dev/mixbench_distill --config native/configs/distill-hedgehog-w64-sink4-poc.yaml
./native/build/dev/mixbench_eval --config native/configs/eval-gpt2-baseline.yaml
./native/build/dev/mixbench_probes --config native/configs/probes-hedgehog-w64-sink4-poc.yaml
./native/build/dev/mixbench_leakage --config native/configs/leakage-gpt2-baseline.yaml
```

WikiText-2 / WikiText-103 token files are produced by the C++ app `mixbench_tokenize` (`native/configs/tokenize-wikitext2.yaml`, `tokenize-wikitext103.yaml`).

## Headline results

### Unsquare 3.0 Zero-Weight-Change Metal GPU Kernel Benchmarks (interleaved same-sitting A–B–A)

Reproducible via `ctest --test-dir native/build/release -R Qwen4ZeroWeightKernelsMeasurement -V`:

| Track | Baseline A–B–A (ms) | Optimized (ms) | Speedup | Exactness & Notes |
| --- | ---: | ---: | ---: | --- |
| Track 1 ([#44](https://github.com/aosama/unsquare/issues/44)): 30-layer GDN 8-row chain verify + commit | `1.223` | `1.033` | **`1.18×`** | 0-ULP bit-identical (`180 → 120 MiB`/round) |
| Track 1 ([#44](https://github.com/aosama/unsquare/issues/44)): 30-layer GDN 16-row tree verify + commit | `1.830` | `1.564` | **`1.17×`** | 0-ULP bit-identical (`180 → 120 MiB`/round) |
| Track 2 ([#45](https://github.com/aosama/unsquare/issues/45)): WY triangular inverse (`4096 × 32×32`) | `0.528` | `0.326` | **`1.62×`** | `0` stack `alloca`s + `simdgroup_float8x8` |
| Track 2 ([#45](https://github.com/aosama/unsquare/issues/45)): WY triangular inverse (`2048 × 64×64`) | `1.479` | `0.936` | **`1.58×`** | `0` stack `alloca`s + `simdgroup_float8x8` |
| Track 3 ([#46](https://github.com/aosama/unsquare/issues/46)): 11-layer QSA `Q=8` indexer (`128K` tokens) | `2.427` | `2.085` | **`1.16×`** | `88.1%` super-blocks pruned, `0` mismatches |
| Track 3 ([#46](https://github.com/aosama/unsquare/issues/46)): 11-layer QSA `Q=8` indexer (`256K` tokens) | `4.423` | `2.303` | **`1.92×`** | `91.9%` super-blocks pruned, `0` mismatches |
| Track 3 ([#46](https://github.com/aosama/unsquare/issues/46)): 11-layer QSA `Q=8` indexer (`512K` tokens) | `8.138` | `2.849` | **`2.86×`** | `92.6%` super-blocks pruned, `0` mismatches |
| Track 3 ([#46](https://github.com/aosama/unsquare/issues/46)): 11-layer QSA `Q=8` indexer (`1M` tokens) | `17.371` | `3.463` | **`5.02×`** | `93.4%` super-blocks pruned, `0` mismatches |
| Track 4 ([#47](https://github.com/aosama/unsquare/issues/47)): 5-layer `8:1` GQA drafter round (`w=2048`) | `2.238` | `1.446` | **`1.55×`** | In-place ring buffer + zero-SRAM GQA Flash |

### Historical Unsquare 1.0/2.0: Matched 10M-token WikiText-103 conversion (strict `float32` eval, probes & GPU leakage)

| Model | WikiText-2 test PPL | Ratio vs control | Induction `L=16 / 64` | Induction `L=256` | MQAR `D=16` | GPU Leakage Test D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretrained GPT-2 small | `30.33` | `1.508×` | `95.9% / 98.9%` | `99.2%` | `81.5%` | `0.000000` |
| Matched `softmax` control (10M) | **`20.11`** | `1.000×` | `94.9% / 98.8%` | `98.9%` | `82.0%` | — |
| Converted `hedgehog` (`w=64, s=4`, 10M) | **`22.81`** | **`1.134×`** | **`94.6% / 96.7%`** | `0.5%` | **`82.2%`** | **`0.000000`** |
| Converted intra-layer `gated_delta` (`w=64, s=4`, 10M) | `23.55` | `1.171×` | `92.3% / 93.9%` | `0.5%` | `77.7%` | **`0.000000`** |

### Historical SPECTRE baseline (GPT-2 small on WikiText-2)

| Model | Test perplexity | Ratio vs baseline |
| --- | --- | --- |
| GPT-2 small baseline | 30.33 | 1.000 |
| SPECTRE, frozen backbone (8 epochs) | 49.13 | 1.620 |
| SPECTRE, co-trained backbone (10 epochs) | 47.36 | 1.562 |

Full tables, per-position NLL/KL breakdowns, and diagnostics: [`docs/realmodel-report.md`](docs/realmodel-report.md).

## The SPECTRE causality finding (historical baseline)

The paper's own math (R8 experiment: the vendored implementation, trained honestly) **collapses to a next-token copier**: the circular mixing reads one token from the future (position-0 loss 0.0028 vs 6.4–7.2 for honest models), reaching test PPL 1.00 — which explains the paper's headline number. The honest paths:

- **R9 causal hybrid**: author gate + zero-padded linear convolution — provably leak-free, test PPL 57.94 (1.911×). Measured with the Python reference only; not ported to C++ (recorded in [`docs/deviations.md`](docs/deviations.md)).
- **R10 gate** (`native/methods/spectre/`, `causal_chunk_count` in `methods.spectre`): strictly-causal per-chunk gate — `causal_chunk_count: 0` with `gate_pooling: whole_window_legacy` reproduces R5 exactly; `≥2` (default 4) closes the gate-descriptor future leak that earlier "causal" labels missed (Issue #3). Recipe: `native/configs/train-r10.yaml`.
- **R11 initialization** (`chunk0_initialization: true`, recipe `native/configs/train-r11.yaml`): initializes every R10 chunk from its head's empty-prefix (chunk-0) gate output; gates remain trainable. No training result is measured yet.

Causality is measured directly by `mixbench_leakage` (a port of the Python probe); a naive shuffle-the-future test cannot catch one-step copying — use the position-0 loss, and Tests D and E for prefix consistency. On the trained R5 legacy model the C++ probe reports a leak (Test D 93.5, Test E 183.5) while its position-0 loss of 6.51 looks honest: position-0 loss alone does not catch a gate that pools over the future.

## Key documents

- [`native/README.md`](native/README.md) — the C++ bench: build, test, configs, the leakage probe, adding a method
- [`runs/scaling/scaling.md`](runs/scaling/scaling.md) — measured time-vs-length slopes: SPECTRE 1.12 (fixed N) and 1.14 (N = n) against 1.72 for softmax attention
- [`docs/plan-poc.md`](docs/plan-poc.md) — Phase 1 plan: the paper's math, decision log, and 18 executed tickets
- [`docs/claims-report.md`](docs/claims-report.md) — every reproducible paper claim, verified PASS
- [`docs/plan-realmodel.md`](docs/plan-realmodel.md) — Phase 2 plan: the GPT-2 transplant experiment design
- [`docs/realmodel-report.md`](docs/realmodel-report.md) — the final validation report with the verdict
- [`docs/audit-vs-official.md`](docs/audit-vs-official.md) — our transcription vs the author's code, differences recorded
- [`docs/deviations.md`](docs/deviations.md) — every place reality differed from plan (and from our own experiments), and why
- [`docs/handoff-issue-33.md`](docs/handoff-issue-33.md) — cross-machine Linux/CUDA setup and historical Issue #33 handoff notes
- [`AGENTS.md`](AGENTS.md) — the project's north star and agent guardrails (Unsquare 3.0, Issue #48)

## Development hooks

There is no hosted CI while the research is unstable. A local pre-commit gate runs the relevant builds and tests on each commit: `pre-commit install --allow-missing-config` once per clone, details in `native/README.md`.
