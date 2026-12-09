# SPECTRE real-model validation report

## Setup

| item | value |
| --- | --- |
| base model | GPT-2 small (124M, 12 layers, 12 heads, d=768) |
| surgery | all 12 attention blocks -> SPECTRE layers (warm init, D6) |
| trainable (R5) | 31,556,016 (SPECTRE only; backbone frozen) |
| trainable (R5b) | 127,647,408 (all params; backbone at 30x lower LR) |
| data | WikiText-2 raw, 1024-token non-overlapping blocks |
| hardware | Apple Silicon, MPS, float32 |

## Cross-validation (R2, vs Rust PoC)

| check | rel diff | verdict |
| --- | --- | --- |
| full layer | 2.630e-07 | PASS |
| rfft | 7.199e-08 | PASS |

## Perplexity (WikiText-2 test, token-level)

| model | PPL | ratio vs baseline |
| --- | --- | --- |
| GPT-2 small baseline (R4) | 30.3261 | 1.000 |
| SPECTRE, frozen backbone (R5) | 49.1279 | 1.620 |
| SPECTRE, co-trained backbone (R5b) | 47.3649 | 1.562 |
| SPECTRE, official author math (R8) | 1.0028 | 0.033 |
| SPECTRE, official gate + causal mixing (R9) | 57.9415 | 1.911 |

## Training summary (R5, frozen backbone)

| item | value |
| --- | --- |
| best val loss | 3.8837 |
| best step | 584 |
| best epoch | 7 |
| schedule | AdamW 3e-4, warmup 100, cosine to 2e-5, wd 0.05, clip 1.0 |
| effective batch | 32 (micro 8 x grad-accum 4) |

## Co-training summary (R5b)

| item | value |
| --- | --- |
| best val loss | 3.8449 |
| best epoch | 9 |
| schedule | SPECTRE 3e-4 + backbone 1e-5 (30x lower), cosine, patience 3 |
| trainable | 127,647,408 (all params) |
| wall | 84.6 min, 10/10 epochs, no early stop |


## Official-math summary (R8, vendored author implementation)

| item | value |
| --- | --- |
| best val loss | 0.0026 |
| best epoch | 1 |
| arch | vendored SpectreMultiHead: grouped gate G=4, DCT pooling, cubic-interp anchors, smooth modReLU, circular mixing n_fft=1024, wavelet off; block-diagonal warm start |


## Causal-official summary (R9, honest hybrid)

| item | value |
| --- | --- |
| best val loss | 4.0409 |
| best epoch | 9 |
| arch | vendored author gate (grouped G=4 anchors, cubic interp, DCT pooling, smooth modReLU) + strictly causal zero-padded linear convolution (FFT length 2N); near-identity gate warm start; wavelet off |

## Gate adaptivity diagnostics (10 diverse inputs)

| metric | at init (all-pass) | frozen (R5) | co-trained (R5b) |
| --- | --- | --- | --- |
| mean abs(g) | 1.0198 | 0.5908 | 0.5593 |
| bin std of abs(g) | 0.1909 | 0.2242 | 0.2248 |
| pairwise cosine distance | 0.0002 | 0.0175 | 0.0196 |

Soft expectation: after training, higher bin-std (more spectrally
selective) and higher pairwise distance (more input-discriminative).

**Overall: FAIL (ratio 1.620)**

## C++/MLX port (Issue #5, T3.2 and T3.5)

Same data, same blocks and the same recipe, run by `native/` on the Apple GPU through MLX with full float32 matmul (`compute.matmul_precision: float32`). Everything above this section was produced by the Python reference.

| model | PPL (test) | ratio vs baseline | target | verdict |
| --- | --- | --- | --- | --- |
| GPT-2 small baseline, C++ | 30.3261 | 1.000 | 30.33 +/- 0.05 | PASS |
| SPECTRE R5 legacy, frozen backbone, C++, 8 epochs | 47.1945 | 1.556 | 49.13 +/- 5% | PASS (-3.9%) |

R5 in C++: 584 steps (73 per epoch, effective batch 32), 58 min on GPU, best validation loss 3.8476 (ppl 46.88) at the last epoch, against 3.8837 in Python. The run log is `runs/native-r5-legacy-acceptance.log`. The likely cause of the lower loss is the documented T3.4 difference: the C++ trainer applies the configured dropout from epoch 0, while the Python trainer ran its first epoch in eval mode. The port reproduces the result within tolerance; it does not make SPECTRE competitive (still 1.56x the softmax baseline).

## Attention sinks for windowed mixers (Issue #30)

Zero-shot WikiText-2 test perplexity of pretrained GPT-2 small with every attention block windowed. There is no fine-tuning. The first `s` tokens stay visible to every query as attention sinks (StreamingLLM, arXiv:2309.17453). Runs were on the CPU in float32, `native/configs/eval-window-{64,128,256}[-sink{1,4}]-zeroshot.yaml`. Softmax on the same split scores 30.3257.

| window | s = 0 | s = 1 | s = 4 |
| --- | --- | --- | --- |
| 64 | 9290.49 | 77.64 | 66.19 |
| 128 | 4388.58 | 56.86 | 50.75 |
| 256 | 1167.67 | 41.10 | 39.00 |

Hedgehog + 64-token window, zero-shot with untrained feature maps and γ = 0.1: 2350.30 with s = 0 and 1828.97 with s = 4 (`eval-hedgehog-w64-zeroshot.yaml`, `eval-hedgehog-w64-sink4-zeroshot.yaml`). The causality probe (`leakage-window-64-sink4-zeroshot.yaml`, `leakage-hedgehog-w64-sink4.yaml`) gives Test D = 0 for both, causal-consistent.

## Matched WikiText-103 PoC conversion: Hedgehog w=64, sink_tokens=4 (Issue #33)

Matched 10M-token (`306` steps × `32,768` tokens/step) WikiText-103 conversion run on Linux + NVIDIA RTX 3050 Ti (4 GB VRAM, CUDA 13.5, MLX v0.32.5) using `compute.matmul_precision: tf32` during training (`gradient_checkpointing: true`, `cpu_optimizer_offload: true`, effective batch `32`) and strict `float32` for all evaluation, closeness probes, and causality leakage audits. Logs are under `runs/issue-33-poc10m/` and probe reports under `runs/probes/softmax-control-wikitext103-poc10m/` and `runs/probes/e1-hedgehog-w64-sink4-poc10m/`.

- **Matched softmax control (`distill-softmax-control-wikitext103-poc.yaml`):** 306 steps Stage C cross-entropy (`micro_batch: 2, accumulation_steps: 16`, `1,902 tok/s`, val PPL `20.6736`), WikiText-2 test PPL **`20.1094`** (`nll 3.00119`). Sets the matched `#15` `1.10x` target at `22.1203`.
- **Converted Hedgehog `w=64, sink_tokens=4` (`distill-hedgehog-w64-sink4-poc.yaml`):** 122 Stage A (`5,376 tok/s`, val PPL `24.5657`, KL `0.1830`) + 122 Stage B (`1,155 tok/s`, val PPL `23.4517`, KL `0.1388`) + 62 Stage C (`1,354 tok/s`, val PPL `23.3318`, KL `0.1423`), WikiText-2 test PPL **`22.8052`** (`nll 3.12699`).
- **Causality audit (`mixbench_leakage`, GPU `float32`, 24 blocks, split 64, prefixes 100/300/777):** Test A `6.4930`, Test B `3.4845`, Test C `3.4845 vs 3.6319` (`delta 0.1474`), **Test D = `0.000000`** (`<= 1e-4`), **Test E = `0.010849`** (`<= 1e-1`) → **`causal-consistent` (PASS)**.

| metric | pretrained GPT-2 | matched control (`softmax`, 10M) | converted `hedgehog` (`w=64, s=4`, 10M) |
| --- | ---: | ---: | ---: |
| WikiText-2 test NLL | `3.41201` | `3.00119` | `3.12699` |
| WikiText-2 test PPL | `30.3261` | **`20.1094`** | **`22.8052`** (`1.1341x` control, `0.7520x` pretrained) |
| Induction `L = 16` top-1 | `95.94%` | `94.90%` | **`94.58%`** |
| Induction `L = 64` top-1 | `98.86%` | `98.83%` | **`96.65%`** |
| Induction `L = 256` top-1 | `99.17%` | `98.91%` | `0.51%` |
| Induction `L = 511` top-1 | `98.85%` | `98.65%` | `0.22%` |
| MQAR `D = 16` accuracy | `81.45%` | `82.03%` | **`82.23%`** |
| MQAR `D = 32` accuracy | `79.69%` | `78.32%` | `41.02%` |
| MQAR `D = 64` accuracy | `70.17%` | `69.19%` | `6.45%` |
| MQAR `D = 128` accuracy | — | `56.93%` | `2.20%` |
| MQAR `D = 256` accuracy | — | `41.16%` | `0.83%` |
| Pos `0–63` NLL / KL to control | `4.4341` | `3.5788` / `0.0000` | **`3.5648`** / **`0.0083`** |
| Pos `64–255` NLL / KL to control | `3.6261` | `3.1110` / `0.0000` | `3.1697` / `0.0789` |
| Pos `256–1022` NLL / KL to control | `3.2731` | `2.9255` / `0.0000` | `3.0798` / `0.1776` |

**Findings:**
1. At just 10M tokens (1/8th of the full 80M headline budget), Hedgehog `w=64, sink_tokens=4` drops from `1828.97` zero-shot PPL to **`22.8052`** — beating zero-shot pretrained GPT-2 (`30.33`) by `7.52` PPL points and landing at **`1.1341x`** of the matched fine-tuned softmax control (`20.11`), within `3.4%` of the `#15` `<= 1.10x` bar.
2. The per-position breakdown isolates the exact source of the gap: on positions `0–63` Hedgehog matches the fine-tuned control (`3.5648` vs `3.5788` NLL, `KL 0.0083`, `94.58%`/`96.65%` induction, `82.23%` MQAR `D=16`), whereas positions `256–1022` account for `+0.1543` nats (`KL 0.1776`) and near-zero far-past recall (`0.51%`/`0.22%` induction at `L=256/511`, `6.45%` MQAR at `D=64`).
3. Additive linear attention saturates beyond the local window even after full Stage A + B + C distillation against a fine-tuned teacher. This empirically motivates advancing to **#35** (`bfloat16` compute to speed up 80M runs) and **#34** (intra-layer `SlidingWindowWithSinks` + `Gated DeltaNet` / `Log-Linear Gated DeltaNet` to add selective erase/overwrite far-past memory).

## Intra-layer SlidingWindowWithSinks + Gated DeltaNet (Issue #34, 10M PoC)

Matched 10M-token (`122 A + 122 B + 62 C = 306` steps) conversion of intra-layer `gated_delta` (`w=64, sink_tokens=4, window_gate_initial_value=0.85, key_reused_gate_init=true`, `native/configs/distill-gated-delta-intralayer-w64-sink4-poc.yaml`) trained in `compute.dtype: bfloat16` against the same `20.1094` PPL matched control teacher, with strict `float32` eval, closeness probes, and GPU causality audit. Logs are under `runs/issue-34-intralayer-poc10m/` and probe reports under `runs/probes/e2-gated-delta-intralayer-w64-sink4-poc10m/`.

- **Stage progression:** Stage A (`4,098 tok/s`, val PPL `26.8728`, KL `0.2811`) → Stage B (`1,095 tok/s`, val PPL `24.4119`, KL `0.1839`) → Stage C (`1,338 tok/s`, val PPL `24.2333`, KL `0.1885`), WikiText-2 test PPL **`23.5487`** (`nll 3.15907`, **`1.1710x`** matched control, `0.7765x` pretrained GPT-2).
- **Causality audit (`mixbench_leakage`, GPU `float32`):** Test A `6.5211`, Test B `3.4770`, Test C `3.4770 vs 3.6271` (`delta 0.1501`), **Test D = `0.000000`**, **Test E = `0.005844`** → **`causal-consistent` (PASS)**.

| metric | matched control (`softmax`, 10M) | `hedgehog` (`w=64, s=4`, 10M) | intra-layer `gated_delta` (`w=64, s=4`, 10M) |
| --- | ---: | ---: | ---: |
| WikiText-2 test PPL | **`20.1094`** | **`22.8052`** (`1.1341x`) | `23.5487` (`1.1710x`) |
| Induction `L = 16 / 64` top-1 | `94.90% / 98.83%` | **`94.58% / 96.65%`** | `92.29% / 93.87%` |
| Induction `L = 256 / 511` top-1 | `98.91% / 98.65%` | `0.51% / 0.22%` | `0.47% / 0.25%` |
| MQAR `D = 16 / 32 / 64` | `82.03% / 78.32% / 69.19%` | **`82.23% / 41.02% / 6.45%`** | `77.73% / 35.55% / 6.10%` |
| Pos `0–63` NLL / KL to control | `3.5788` / `0.0000` | **`3.5648` / `0.0083`** | `3.5678` / `0.0216` |
| Pos `64–255` NLL / KL to control | `3.1110` / `0.0000` | **`3.1697` / `0.0789`** | `3.1982` / `0.1163` |
| Pos `256–1022` NLL / KL to control | `2.9255` / `0.0000` | **`3.0798` / `0.1776`** | `3.1152` / `0.2239` |
| GPU Leakage Test D / E | — | `0.000000` / `0.010849` | **`0.000000` / `0.005844`** |

**Findings:**
1. Intra-layer window+sinks completely eliminates the alternating-layer recall failure (`92.3%/93.9%` local induction vs `11.6%/4.9%`, `23.55` PPL vs `~64` Stage-A PPL) with `D = 0.000000` causality.
2. At the matched 10M-token WikiText-103 budget, **Hedgehog (`22.81`, `1.134x`) still leads intra-layer Gated DeltaNet (`23.55`, `1.171x`)** across both perplexity and local probes, and neither recovers `L = 256` induction from 10M tokens of WikiText-103 prose alone — suggesting that (a) for pure perplexity conversion, Hedgehog's normalized `exp(q·k)` + `phi(q)·phi(k)` hybrid (especially with `w=128/256` or full 80M tokens) is closer to softmax at low budgets, while (b) teaching DeltaNet to use its selective-overwrite state for exact long-range copying requires larger budgets (80M+) and/or recall-enriched distillation data and excluding in-window tokens from the delta branch.
