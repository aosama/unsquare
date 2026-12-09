# Instructions for the Unsquare Project

- **Unsquare** is the project's name: research toward converting a pretrained softmax-attention model into one with no n² layer (O(n log n), or windowed/linear), as close as possible to the original's quality. The roadmap and its acceptance bar are in Issue #15. The C++ bench code keeps its `mixbench` namespace and app names; "SPECTRE" now names only the first method studied (`native/methods/spectre/`).
- The ultimate goal is to reduce the computational coplexity of the attention formual from o(n^2) to become N Log(n) or another method that doesnt have the n^2 penalty when context grows.
- All research code is C++20 on Apple MLX under `native/`; it is the only research language in this repo. The Python reference was retired in Issue #5 T6.1, so do not add Python code. Its results stay recorded in `docs/` and in the committed fixtures under `native/`.
- Build, test and run instructions are in `native/README.md`. Decisions and every place reality differed from plan are in `docs/deviations.md`. Active cross-machine handoff notes and the current Issue #33 execution plan are in `docs/handoff-issue-33.md`.
