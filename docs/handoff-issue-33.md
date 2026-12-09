# Handoff & Session Notes — Issue #33 (Shortest Path to $O(N)$ / $O(N \log N)$)

This document captures the active research state, empirical findings, architectural decisions, and exact setup/execution steps so a fresh clone (including on a Linux + NVIDIA CUDA machine) can continue **Issue #33** without relying on local agent memory.

---

## 1. Current Project State (2026-12-08)

- **PR #32 is merged on `main`:** All Phase 0 correctness/causality/resume fixes, composable primitives (`CausalFft`, `AttentionProjectionBlock`, `SlidingWindowWithSinks`, `RingSinkKvCache`, `MixerDecodeState`, `Gpt2DecodeSession`), YAML `extends:` + `--set`, and custom Metal kernels are in `main`.
- **Time scaling & causality already pass #15:**
  - `hedgehog` (`w=64`): time slope `0.999`, `0.439s` at 64k (vs. `7.0–8.5s` softmax), `D = 0.000000`.
  - `gated_delta` (`C=64`): time slope `1.003`, `0.466s` at 64k, `D = 0.000000`.
  - `log_linear_gated_delta` (`C=64`): time slope `1.029`, `0.693s` at 64k, `D = 0.000000`.
- **Issue backlog streamlined to the shortest path (#15):**
  - **Closed / Parked:** `#1`, `#2`, `#3` (SPECTRE historical/completed), `#4` (Caracal parked — Toeplitz conv starts uncorrelated with attention, $O(L \log^2 L)$), `#26` (distillation bench complete), `#30` (attention sinks complete), `#31` (closed by PR #32; further non-blocking refactors deferred).
  - **Active shortest-path sequence:**
    1. **#33** *(current)* — Matched WikiText-103 softmax control, `sink_tokens: 4` full recipes, Stage-A recall probe gate, and full E1 conversion + verification.
    2. **#34** — Hybrid E2/E3 path (`layered` checkpoint lifting, extensible E3 `level_mix` past `1024`, and intra-layer DeltaNet + window+sinks option).
    3. **#35** — Training peak memory `<=` softmax at 64k (`bfloat16` compute + state-recomputing Fenwick VJP).
    4. **#36** — Decode latency and state-memory scaling mode at `1k–64k` in `mixbench_scaling`.
    5. **#37** — Long-context `ModelBackbone` (RoPE, RMSNorm, SwiGLU, GQA) to validate quality past the `2k–8k` speed crossover once GPT-2 passes #15.

---

## 2. Decisive Stage-A `sink_tokens: 4` Probe Finding

`mixbench_probes` was run on both existing 5M-token Stage-A `sink_tokens: 4` checkpoints (`float32`, GPU). Reports are committed under `runs/probes/e1-hedgehog-w64-sink4-stage-a-early/probes.md` and `runs/probes/e2-gated-delta-window-hybrid-sink4-stage-a-early/probes.md`:

| Metric | Pretrained GPT-2 | `hedgehog` (`w=64, s=4`, Stage A) | `gated_delta + window` (`w=64, s=4`, Stage A) |
| --- | ---: | ---: | ---: |
| Induction `L = 16` top-1 | `95.94%` | **`95.94%`** | `11.56%` |
| Induction `L = 64` top-1 | `98.86%` | **`97.69%`** | `4.94%` |
| Induction `L = 256` top-1 | `99.17%` | `0.48%` | `0.02%` |
| Induction `L = 511` top-1 | `98.85%` | `0.15%` | `0.03%` |
| MQAR `D = 16` accuracy | `81.45%` | **`81.45%`** | `5.66%` |
| MQAR `D = 32` accuracy | `79.69%` | `39.65%` | `1.46%` |
| MQAR `D = 64` accuracy | `70.17%` | `5.86%` | `0.73%` |
| Pos `0–63` NLL / KL to pretrained | `4.4341` / `0.0000` | **`4.4341` / `0.0000`** | `4.9890` / `0.7606` |
| Pos `64–255` NLL / KL to pretrained | `3.6261` / `0.0000` | **`3.7318` / `0.1023`** | `4.3734` / `0.8256` |
| Pos `256–1022` NLL / KL to pretrained | `3.2731` / `0.0000` | **`3.5348` / `0.2495`** | `3.9964` / `0.7157` |

**Conclusions carried forward:**
1. **`hedgehog` (`w=64, sink_tokens=4`) is the lead #33 candidate.** Every block keeps exact local+sink softmax (`0.0000` KL on positions `0–63`, matching GPT-2 induction up to `L=64` and MQAR up to `D=16`) while Hedgehog's paper (arXiv:2402.04347, Table 10) reports `1.06x` PPL vs. fine-tuned softmax on GPT-2 small / WikiText-103.
2. **Do not pursue alternating `gated_delta` / `sliding_window` layers for GPT-2 conversion.** Dropping local softmax on even blocks breaks GPT-2's 2-layer induction circuits even at `L = 16` (`11.56%`). Any future Gated DeltaNet / Log-Linear hybrid (#34) should combine an **intra-layer** `SlidingWindowWithSinks` branch with the delta-rule far-past branch inside every block.
3. **Why full configs were updated:** Both `native/configs/distill-hedgehog-w64.yaml` (`run_name: e1-hedgehog-w64-sink4`) and `native/configs/distill-gated-delta-window-hybrid.yaml` (`run_name: e2-gated-delta-window-hybrid-sink4`) now enable `sink_tokens: 4` and set `distillation.teacher.checkpoint_path` to the matched fine-tuned WikiText-103 softmax control so Stage B is not capped at zero-shot GPT-2's `30.33` PPL.

---

## 3. Code Changes & Linux/CUDA Portability Notes

Included on this branch alongside the configs:
- `native/src/data/sha256_digest.cpp`: Replaced macOS CommonCrypto with a portable C++20 FIPS 180-4 SHA-256 (verified against existing SHA-256 and WikiText-2/103 digest tests).
- `native/src/math/flash_window_sinks_metal.cpp`, `native/methods/gated_deltanet/src/solve/unit_lower_inverse.cpp`, `native/methods/gated_deltanet/src/state/single_state_carrier.cpp`: Guarded custom Metal kernel dispatch on `mx::metal::is_available()` so NVIDIA CUDA builds automatically use the portable MLX fallback paths while Apple Silicon keeps the fused Metal kernels.
- `native/src/math/activations.cpp`: Fused GPU `gelu_tanh` via `mx::compile` (works on both Metal and CUDA).
- `native/src/model/gpt2_model.cpp`: Sliced off the unused final token before `project_lm_head` in `language_model_mean_nll`.
- `native/src/config/experiment_config.cpp`: Added YAML sequence-index traversal in `--set` (e.g., `--set distillation.stages.0.budget_steps=306`, `--set probes.position_loss.references.1.checkpoint_path=...`).

---

## 4. Setup on a Linux + NVIDIA CUDA Machine

### 4.1 Prerequisites
- CUDA Toolkit (12.x recommended) with a compatible NVIDIA driver (`nvidia-smi` working)
- C++20 compiler (`g++` or `clang++`), `cmake >= 3.27`, `ninja-build`, `git`
- Apache Arrow C++ with Parquet (`libarrow-dev`, `libparquet-dev`) and `libutf8proc-dev`
- Hugging Face CLI (`hf`, authenticated)

### 4.2 Build MLX v0.32.5 with CUDA
```sh
git clone --depth 1 --branch v0.32.5 https://github.com/ml-explore/mlx.git /tmp/mlx-src
cmake -S /tmp/mlx-src -B /tmp/mlx-src/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/mlx-0.32.5-cuda" \
  -DMLX_BUILD_CUDA=ON -DMLX_BUILD_METAL=OFF \
  -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF \
  -DMLX_BUILD_PYTHON_BINDINGS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build /tmp/mlx-src/build --target install
```

### 4.3 Configure `native/CMakeUserPresets.json` (git-ignored) and build `unsquare`
Create `native/CMakeUserPresets.json` (replace `<your-prefix>` with `$HOME/.local/mlx-0.32.5-cuda` expanded):
```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "release-local",
      "inherits": "release",
      "cacheVariables": { "CMAKE_PREFIX_PATH": "<your-prefix>" }
    }
  ],
  "buildPresets": [{ "name": "release-local", "configurePreset": "release-local" }],
  "testPresets": [{ "name": "release-local", "inherits": "release", "configurePreset": "release-local" }]
}
```

Build and verify tests:
```sh
cd native
cmake --preset release-local
cmake --build --preset release-local
ctest --preset release-local --output-on-failure -j 4
```
*(Metal-specific parity tests automatically skip on CUDA via `mx::metal::is_available()`; all core CPU + CUDA GPU tests run.)*

### 4.4 Download GPT-2 weights, tokenizer, and WikiText-2 / WikiText-103
From the repository root:
```sh
hf download gpt2 model.safetensors vocab.json merges.txt
hf download Salesforce/wikitext --repo-type dataset \
  --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --include "wikitext-2-raw-v1/*" --include "wikitext-103-raw-v1/*"

GPT2_DIR=$(find "$HOME/.cache/huggingface/hub/models--gpt2/snapshots" -mindepth 1 -maxdepth 1 | head -n 1)
WT_DIR="$HOME/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3"

mkdir -p weights/gpt2-tokenizer data/wikitext-2-raw-v1 data/wikitext-103-raw-v1
ln -sf "$GPT2_DIR/model.safetensors" weights/gpt2-small.safetensors
ln -sf "$GPT2_DIR/vocab.json" weights/gpt2-tokenizer/vocab.json
ln -sf "$GPT2_DIR/merges.txt" weights/gpt2-tokenizer/merges.txt
for split in train validation test; do
  ln -sf "$WT_DIR/wikitext-2-raw-v1/$split-00000-of-00001.parquet" "data/wikitext-2-raw-v1/$split.parquet"
done
ln -sf "$WT_DIR/wikitext-103-raw-v1/train-00000-of-00002.parquet" data/wikitext-103-raw-v1/
ln -sf "$WT_DIR/wikitext-103-raw-v1/train-00001-of-00002.parquet" data/wikitext-103-raw-v1/
ln -sf "$WT_DIR/wikitext-103-raw-v1/validation-00000-of-00001.parquet" data/wikitext-103-raw-v1/validation.parquet
ln -sf "$WT_DIR/wikitext-103-raw-v1/test-00000-of-00001.parquet" data/wikitext-103-raw-v1/test.parquet

./native/build/release-local/mixbench_tokenize --config native/configs/tokenize-wikitext2.yaml
./native/build/release-local/mixbench_tokenize --config native/configs/tokenize-wikitext103.yaml
```
*(Both tokenizer runs verify pinned SHA-256 digests automatically before writing.)*

---

## 5. Running Issue #33

**VRAM note:** Default configs use `micro_batch: 8, accumulation_steps: 4` (effective batch 32, ~12–16 GB VRAM). On an 8–12 GB GPU, pass `--set distillation.micro_batch=4 --set distillation.accumulation_steps=8` (mathematically identical optimizer steps).

### Option A — Fast Matched PoC (10M tokens / 306 steps per model, `tf32` train, `float32` eval/probes/leakage)
```sh
set -euo pipefail
BIN=./native/build/release-local
LOGDIR=runs/issue-33-poc10m
mkdir -p "$LOGDIR"

# 1. Matched 10M-token WikiText-103 softmax control
"$BIN/mixbench_distill" --config native/configs/distill-softmax-control-wikitext103-poc.yaml | tee "$LOGDIR/01-control-10m.log"
"$BIN/mixbench_eval" --config native/configs/eval-softmax-control-wikitext103.yaml \
  --set eval.checkpoint_path=checkpoints/softmax-control-wikitext103-poc10m.stage-C.safetensors | tee "$LOGDIR/02-eval-control-10m.log"
"$BIN/mixbench_probes" --config native/configs/probes-softmax-control-wikitext103.yaml \
  --set probes.checkpoint_path=checkpoints/softmax-control-wikitext103-poc10m.stage-C.safetensors \
  --set probes.output_directory=runs/probes/softmax-control-wikitext103-poc10m | tee "$LOGDIR/03-probes-control-10m.log"

# 2. Converted Hedgehog w=64, sink_tokens=4 (122 A + 122 B + 62 C = 306 steps)
"$BIN/mixbench_distill" --config native/configs/distill-hedgehog-w64-sink4-poc.yaml | tee "$LOGDIR/04-hedgehog-sink4-10m.log"
"$BIN/mixbench_eval" --config native/configs/eval-hedgehog-w64-sink4-converted.yaml \
  --set eval.checkpoint_path=checkpoints/e1-hedgehog-w64-sink4-poc10m.stage-C.safetensors | tee "$LOGDIR/05-eval-hedgehog-sink4-10m.log"
"$BIN/mixbench_probes" --config native/configs/probes-hedgehog-w64-sink4-converted.yaml \
  --set probes.checkpoint_path=checkpoints/e1-hedgehog-w64-sink4-poc10m.stage-C.safetensors \
  --set probes.output_directory=runs/probes/e1-hedgehog-w64-sink4-poc10m \
  --set probes.position_loss.references.1.checkpoint_path=checkpoints/softmax-control-wikitext103-poc10m.stage-C.safetensors | tee "$LOGDIR/06-probes-hedgehog-sink4-10m.log"
"$BIN/mixbench_leakage" --config native/configs/leakage-hedgehog-w64-sink4-converted.yaml \
  --set leakage.checkpoint_path=checkpoints/e1-hedgehog-w64-sink4-poc10m.stage-C.safetensors | tee "$LOGDIR/07-leakage-hedgehog-sink4-10m.log"
```

### Option B — Full 80M-Token #15 Headline Run (2,443 steps per model; pass `--set compute.matmul_precision=tf32` for ~2x faster training if desired)
```sh
set -euo pipefail
BIN=./native/build/release-local
LOGDIR=runs/issue-33-full80m
mkdir -p "$LOGDIR"

"$BIN/mixbench_distill" --config native/configs/distill-softmax-control-wikitext103.yaml \
  --set distillation.wall_clock_budget_seconds=28800 | tee "$LOGDIR/01-control-80m.log"
"$BIN/mixbench_eval" --config native/configs/eval-softmax-control-wikitext103.yaml | tee "$LOGDIR/02-eval-control-80m.log"
"$BIN/mixbench_probes" --config native/configs/probes-softmax-control-wikitext103.yaml | tee "$LOGDIR/03-probes-control-80m.log"

"$BIN/mixbench_distill" --config native/configs/distill-hedgehog-w64.yaml \
  --set distillation.wall_clock_budget_seconds=28800 | tee "$LOGDIR/04-hedgehog-sink4-80m.log"
"$BIN/mixbench_eval" --config native/configs/eval-hedgehog-w64-sink4-converted.yaml | tee "$LOGDIR/05-eval-hedgehog-sink4-80m.log"
"$BIN/mixbench_probes" --config native/configs/probes-hedgehog-w64-sink4-converted.yaml | tee "$LOGDIR/06-probes-hedgehog-sink4-80m.log"
"$BIN/mixbench_leakage" --config native/configs/leakage-hedgehog-w64-sink4-converted.yaml | tee "$LOGDIR/07-leakage-hedgehog-sink4-80m.log"
```

---

## 6. Post-Run Checklist (Closing #33)
1. Record the matched WikiText-103 softmax control test PPL, converted Hedgehog `w=64, sink_tokens=4` test PPL, ratio (`<= 1.10x` bar), full induction/MQAR/per-position probe tables, and GPU leakage verdict (`D <= 1e-4`, `E <= 1e-1`) in `docs/realmodel-report.md` and on Issue #33.
2. Decide next step from the probe table:
   - If PPL ratio `<= 1.10x` and recall past `w = 64` is still near zero (expected for additive linear attention), move to **#34** (intra-layer `gated_delta` / `log_linear_gated_delta` + `SlidingWindowWithSinks` hybrid) or **#37** (long-context `ModelBackbone` past the `2k–8k` speed crossover).
   - In parallel, **#35** (`bfloat16` compute + state-recomputing Fenwick VJP) cuts 64k peak training memory below softmax and speeds up training ~2.5x–3x.
