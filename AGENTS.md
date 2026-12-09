# Instructions for the Unsquare Project

- **Unsquare** is a native C++20/MLX toolkit (Apple Silicon Metal + Linux CUDA) for eliminating the $O(N^2)$ attention and KV-cache bottleneck on consumer hardware across four pillars tracked in the **Unsquare 2.0 Roadmap** (Issue #42, superseding Issue #15):
  1. **Consumer-hardware hybrid converter:** convert existing dense pretrained checkpoints into fast 3:1 `Gated DeltaNet + Softmax/Sparse` hybrids (or intra-layer linear + window variants) on Apple Silicon or a single GPU.
  2. **Zero-retrain inference-time context booster:** bounded-memory $O(N)$ sparse-cached linear attention (`LoLA`) and true $O(N \log N)$ pyramid block-sparse attention (`PISA`).
  3. **Fast native MLX kernels:** Metal and CUDA kernels for modern hybrid and sparse attention primitives.
  4. **Honest attention microscope (`mixbench`):** reproducible C++20 evaluation under strict `float32` causality leakage audits (`Test D/E`), `L=16..511` induction & MQAR recall probes, and true decode scaling.
- The C++ bench code keeps its `mixbench` namespace and app names; "SPECTRE" names only the first method studied (`native/methods/spectre/`).
- All research code is C++20 on Apple MLX under `native/`; it is the only research language in this repo. The Python reference was retired in Issue #5 T6.1, so do not add Python code. Its results stay recorded in `docs/` and in the committed fixtures under `native/`.
- Build, test, and run instructions are in `native/README.md`. Experiment results and verdicts are in `docs/realmodel-report.md`. Decisions and every place reality differed from plan are in `docs/deviations.md`. Cross-machine Linux/CUDA setup and historical Issue #33 handoff notes are in `docs/handoff-issue-33.md`.
