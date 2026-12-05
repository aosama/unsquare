cmake_minimum_required(VERSION 3.27)
project(mixbench_native LANGUAGES CXX)

# Issue #5, D2: the newest MLX release is the floor, so the code base starts on
# current fixes and does not need a version-upgrade pass later.
set(MIXBENCH_MINIMUM_MLX_VERSION 0.32.5)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# QUIET plus our own message: CMake's default "could not find package" output
# does not tell a newcomer which version is needed or how to install it.
find_package(MLX ${MIXBENCH_MINIMUM_MLX_VERSION} CONFIG QUIET)
if(NOT MLX_FOUND)
  message(FATAL_ERROR
    "MLX >= ${MIXBENCH_MINIMUM_MLX_VERSION} was not found.\n"
    "  * Homebrew:     brew install mlx   (only if it already ships ${MIXBENCH_MINIMUM_MLX_VERSION}+; check 'brew info mlx')\n"
    "  * From source:  build tag v${MIXBENCH_MINIMUM_MLX_VERSION} of https://github.com/ml-explore/mlx and pass\n"
    "                  -DCMAKE_PREFIX_PATH=<install prefix> (see native/README.md).")
endif()
message(STATUS "Using MLX ${MLX_VERSION}")

# The C++ tokenizer (Issue #5, T6.2) reads the WikiText-2 Parquet files with
# Apache Arrow and classifies Unicode characters with utf8proc. Both are found
# the same way as MLX, with our own message instead of CMake's generic one.
find_package(Arrow CONFIG QUIET)
find_package(Parquet CONFIG QUIET)
if(NOT Arrow_FOUND OR NOT Parquet_FOUND)
  message(FATAL_ERROR
    "Apache Arrow C++ with Parquet was not found (needed by the WikiText-2 reader, T6.2).\n"
    "  * Homebrew:  brew install apache-arrow\n"
    "  * Elsewhere: install Arrow with -DARROW_PARQUET=ON and pass -DCMAKE_PREFIX_PATH=<install prefix>.")
endif()
message(STATUS "Using Arrow ${Arrow_VERSION} with Parquet")
find_package(utf8proc CONFIG QUIET)
if(NOT utf8proc_FOUND)
  message(FATAL_ERROR
    "utf8proc was not found (needed by the GPT-2 pre-tokenizer for Unicode categories, T6.2).\n"
    "  * Homebrew:  brew install utf8proc   (apache-arrow already depends on it)\n"
    "  * Elsewhere: install https://github.com/JuliaStrings/utf8proc and pass -DCMAKE_PREFIX_PATH=<install prefix>.")
endif()
message(STATUS "Using utf8proc ${utf8proc_VERSION}")

include(FetchContent)

# Pinned release tags (D5). Each dependency's own tests and tools are off so
# the configure and build stay fast.
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(yaml-cpp
  GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
  GIT_TAG 0.8.0
  GIT_SHALLOW TRUE)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW TRUE)

# yaml-cpp 0.8.0 (the newest release) declares cmake_minimum_required below 3.5,
# which CMake 4 refuses; 3.10 is also the point below which CMake prints a
# deprecation warning. The floor is set only while yaml-cpp configures so our
# own policies and the other dependencies are untouched.
set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
FetchContent_MakeAvailable(yaml-cpp)
unset(CMAKE_POLICY_VERSION_MINIMUM)
FetchContent_MakeAvailable(googletest)

# Warnings are errors for our code only; third-party targets keep their own flags.
# An option rather than a hard-wired flag so a contributor on a newer compiler,
# whose new warnings are not ours to fix first, can still build with
# -DMIXBENCH_WARNINGS_AS_ERRORS=OFF. The presets keep the default.
option(MIXBENCH_WARNINGS_AS_ERRORS "Treat warnings in mixbench code as errors" ON)
add_library(mixbench_warnings INTERFACE)
target_compile_options(mixbench_warnings INTERFACE -Wall -Wextra -Wpedantic)
if(MIXBENCH_WARNINGS_AS_ERRORS)
  target_compile_options(mixbench_warnings INTERFACE -Werror)
endif()

# Every attention replacement lives in its own folder under methods/ (Issue #5,
# T3.6). Each folder's method.cmake appends its sources, headers and tests to
# the lists below, so adding a paper's method is one folder, one include line
# here, and one row in src/model/mixer_registry.cpp.
set(MIXBENCH_METHOD_SOURCES "")
set(MIXBENCH_METHOD_INCLUDE_DIRECTORIES "")
set(MIXBENCH_UNIT_TEST_SOURCES "")
set(MIXBENCH_COMPONENT_TEST_SOURCES "")
set(MIXBENCH_PERFORMANCE_MEASUREMENT_TEST_SOURCES "")
set(MIXBENCH_PERFORMANCE_TEST_SOURCES "")
set(MIXBENCH_TEST_DEFINITIONS "")
set(MIXBENCH_TEST_LIBRARIES "")
include(methods/softmax_attention/method.cmake)
include(methods/spectre/method.cmake)
include(methods/caracal/method.cmake)
include(methods/hedgehog_linear_attention/method.cmake)
include(methods/sliding_window_attention/method.cmake)
include(methods/gated_deltanet/method.cmake)
include(methods/log_linear_gated_deltanet/method.cmake)

# The scaling benchmark (T4.2) and the layer it shares with the GPU kernel
# profile (T4.3) are not attention methods, so they live under src/bench and are
# wired here rather than in a method.cmake. Its test suite
# is the performance-measurement suite, which the presets exclude and run explicitly.
set(MIXBENCH_BENCH_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/bench/measured_layer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/bench/scaling_report.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/bench/scaling_benchmark.cpp)
set(MIXBENCH_BENCH_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/performance/test_scaling_benchmark.cpp)

add_library(mixbench_core STATIC
  src/math/activations.cpp
  src/math/fft_length.cpp
  src/math/causal_fft.cpp
  src/math/tiled_sequence.cpp
  src/math/sliding_window_sinks.cpp
  src/math/unstacked_axis.cpp
  src/math/affine.cpp
  src/params/parameter_initializers.cpp
  src/params/named_parameters.cpp
  src/params/parameter_io.cpp
  src/config/experiment_config.cpp
  src/config/method_section_yaml.cpp
  src/compute/matmul_precision.cpp
  src/data/token_blocks.cpp
  src/model/dropout.cpp
  src/model/attention_projections.cpp
  src/model/parameter_roles.cpp
  src/model/gpt2_weights.cpp
  src/model/gpt2_model.cpp
  src/model/transplant.cpp
  src/model/layered_mixer.cpp
  src/model/layered_mixer_section.cpp
  src/model/layered_mixer_factory.cpp
  src/model/mixer_registry.cpp
  src/model/model_assembly.cpp
  src/reporting/progress_reporter.cpp
  src/train/lr_schedule.cpp
  src/train/adamw.cpp
  src/train/gradient_clipping.cpp
  src/train/checkpoint.cpp
  src/train/trainer.cpp
  src/eval/perplexity.cpp
  src/eval/leakage_probe.cpp
  src/eval/probe_sequences.cpp
  src/eval/induction_probe.cpp
  src/eval/mqar_probe.cpp
  src/eval/position_loss_probe.cpp
  src/eval/probe_suite.cpp
  src/reporting/probe_report.cpp
  src/reporting/report_file.cpp
  src/reporting/elapsed_time.cpp
  src/compute/host_reduction.cpp
  src/config/probe_section.cpp
  src/cli/command_line.cpp
  ${MIXBENCH_METHOD_SOURCES}
  ${MIXBENCH_BENCH_SOURCES})
target_include_directories(mixbench_core PUBLIC include ${MIXBENCH_METHOD_INCLUDE_DIRECTORIES})
target_link_libraries(mixbench_core PUBLIC mlx PRIVATE yaml-cpp::yaml-cpp mixbench_warnings)

# WikiText-2 reading and GPT-2 tokenization (T6.2) are a separate library so
# Arrow, Parquet and utf8proc are linked only into the tokenizer app and its
# tests, not into every trainer and benchmark binary.
add_library(mixbench_corpus STATIC
  src/data/wikitext2_reader.cpp
  src/data/gpt2_byte_alphabet.cpp
  src/data/gpt2_vocabulary_files.cpp
  src/data/gpt2_pretokenizer.cpp
  src/data/gpt2_tokenizer.cpp
  src/data/sha256_digest.cpp
  src/data/token_block_writer.cpp
  src/data/wikitext_tokenization.cpp)
target_link_libraries(mixbench_corpus
  PUBLIC mixbench_core
  PRIVATE Arrow::arrow_shared Parquet::parquet_shared utf8proc::utf8proc mixbench_warnings)

enable_testing()
include(GoogleTest)

# One executable per test category keeps CTest labels (unit, component,
# integration, ...) accurate: gtest_discover_tests labels a whole executable,
# and the presets include or exclude tests by label.
function(mixbench_add_test_suite suite_name test_label)
  add_executable(${suite_name} ${ARGN})
  target_include_directories(${suite_name} PRIVATE tests/support)
  target_link_libraries(${suite_name} PRIVATE
    mixbench_core ${MIXBENCH_TEST_LIBRARIES} GTest::gtest_main mixbench_warnings)
  target_compile_definitions(${suite_name} PRIVATE
    MIXBENCH_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/configs"
    MIXBENCH_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
    MIXBENCH_REPOSITORY_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
    ${MIXBENCH_TEST_DEFINITIONS})
  # Timing tests assert wall-clock ratios, so a parallel `ctest -j` run that shares the cores makes
  # them fail at random (seen 2026-12-03: both carrier-scaling tests failed under -j 10 and passed
  # alone). RUN_SERIAL keeps every other test off the machine while one of them runs.
  if(test_label MATCHES "^performance")
    gtest_discover_tests(${suite_name} PROPERTIES LABELS ${test_label} RUN_SERIAL TRUE DISCOVERY_MODE PRE_TEST)
  else()
    gtest_discover_tests(${suite_name} PROPERTIES LABELS ${test_label} DISCOVERY_MODE PRE_TEST)
  endif()
endfunction()

mixbench_add_test_suite(mixbench_unit_tests unit
  tests/unit/test_mlx_toolchain.cpp
  tests/unit/test_activations.cpp
  tests/unit/test_affine.cpp
  tests/unit/test_fft_length.cpp
  tests/unit/test_parameter_initializers.cpp
  tests/unit/test_named_parameters.cpp
  tests/unit/test_parameter_io.cpp
  tests/unit/test_token_blocks.cpp
  tests/unit/test_dropout.cpp
  tests/unit/test_adamw.cpp
  tests/unit/test_lr_schedule.cpp
  tests/unit/test_gradient_clipping.cpp
  tests/unit/test_progress_reporter.cpp
  tests/unit/test_experiment_config.cpp
  tests/unit/test_matmul_precision.cpp
  tests/unit/test_gpt2_model.cpp
  tests/unit/test_transplant.cpp
  tests/unit/test_mixer_registry.cpp
  tests/unit/test_layered_mixer.cpp
  tests/unit/test_layered_mixer_section.cpp
  tests/unit/test_layered_mixer_factory.cpp
  tests/unit/test_method_section_yaml.cpp
  tests/unit/test_tiled_sequence.cpp
  tests/unit/test_unstacked_axis.cpp
  tests/unit/test_checkpoint.cpp
  tests/unit/test_trainer.cpp
  tests/unit/test_leakage_probe.cpp
  tests/unit/test_scaling_report.cpp
  tests/unit/test_wikitext2_reader.cpp
  tests/unit/test_gpt2_byte_alphabet.cpp
  tests/unit/test_gpt2_vocabulary_files.cpp
  tests/unit/test_gpt2_pretokenizer.cpp
  tests/unit/test_gpt2_tokenizer.cpp
  tests/unit/test_sha256_digest.cpp
  tests/unit/test_token_block_writer.cpp
  tests/unit/test_wikitext_tokenization.cpp
  tests/unit/test_probe_config.cpp
  tests/unit/test_probe_sequences.cpp
  tests/unit/test_induction_probe.cpp
  tests/unit/test_mqar_probe.cpp
  tests/unit/test_position_loss_probe.cpp
  tests/unit/test_probe_report.cpp
  tests/unit/test_report_file.cpp
  tests/unit/test_host_reduction.cpp
  tests/unit/test_elapsed_time.cpp
  tests/unit/test_probe_suite.cpp
  ${MIXBENCH_UNIT_TEST_SOURCES})
# The reader tests write small Parquet files of their own, so the suite needs
# Arrow and Parquet directly, not only through mixbench_corpus.
target_link_libraries(mixbench_unit_tests PRIVATE mixbench_corpus Arrow::arrow_shared Parquet::parquet_shared)
# test_method_section_yaml.cpp inspects the YAML::Node the shared method-section helper returns, and
# yaml-cpp is otherwise private to mixbench_core.
target_link_libraries(mixbench_unit_tests PRIVATE yaml-cpp::yaml-cpp)

# Component tests exercise several modules against committed fixtures from the Python reference.
mixbench_add_test_suite(mixbench_component_tests component
  tests/component/test_gpt2_fixtures.cpp
  tests/component/test_trainer.cpp
  tests/component/test_leakage_probe.cpp
  tests/component/test_gpt2_tokenizer_fixture.cpp
  ${MIXBENCH_COMPONENT_TEST_SOURCES})
target_link_libraries(mixbench_component_tests PRIVATE mixbench_corpus)

# Acceptance runs need the real inputs (the GPT-2 snapshot and the WikiText-2
# Parquet files behind weights/ and data/ symlinks), so the presets exclude the
# label. Run: ctest --test-dir build/<preset> -L acceptance -R wikitext2 -V
mixbench_add_test_suite(mixbench_acceptance_tests acceptance
  tests/acceptance/test_wikitext2_token_digests.cpp)
target_link_libraries(mixbench_acceptance_tests PRIVATE mixbench_corpus)

# Measurements run one real forward+backward per case; they assert only robust
# structural invariants (all cases measured, slopes finite, softmax grows faster
# than a fixed-window mixer) and never a device-specific slope threshold, which
# would flake. The label is excluded from the presets, so run it explicitly:
#   ctest --test-dir build/<preset> -L performance-measurement -E "/gpu$" -V
mixbench_add_test_suite(mixbench_performance_measurement_tests performance-measurement
  ${MIXBENCH_PERFORMANCE_MEASUREMENT_TEST_SOURCES}
  ${MIXBENCH_BENCH_TEST_SOURCES})

# Performance tests, unlike the measurements above, assert a threshold. They use only robust,
# device-independent ones: a ratio between two sizes of the same CPU computation (for example, a
# linear loop must not take more than 2.6x the time for twice the input), never an absolute time.
# The presets' "acceptance|performance" exclusion covers the label, so run it explicitly:
#   ctest --test-dir build/<preset> -L "^performance$" --output-on-failure -V
mixbench_add_test_suite(mixbench_performance_tests performance
  ${MIXBENCH_PERFORMANCE_TEST_SOURCES})

add_executable(mixbench_train apps/mixbench_train.cpp)
target_link_libraries(mixbench_train PRIVATE mixbench_core mixbench_warnings)

add_executable(mixbench_eval apps/mixbench_eval.cpp)
target_link_libraries(mixbench_eval PRIVATE mixbench_core mixbench_warnings)

add_executable(mixbench_leakage apps/mixbench_leakage.cpp)
target_link_libraries(mixbench_leakage PRIVATE mixbench_core mixbench_warnings)

# T4.2: the scaling-benchmark CLI. --config bench-scaling.yaml times forward and
# backward at growing lengths, writes scaling.csv + scaling.md, and prints the
# slope table against each case's ceiling.
add_executable(mixbench_scaling apps/mixbench_scaling.cpp)
target_link_libraries(mixbench_scaling PRIVATE mixbench_core mixbench_warnings)

# T6.2: --config tokenize-wikitext2.yaml reads the WikiText-2 Parquet files,
# tokenizes them with GPT-2's BPE and writes the token-block file.
add_executable(mixbench_tokenize apps/mixbench_tokenize.cpp)
target_link_libraries(mixbench_tokenize PRIVATE mixbench_corpus mixbench_warnings)

# #25 E0.4: --config probes-*.yaml runs the closeness probes (induction, MQAR, per-position loss and
# logit KL) on one model and writes CSV and Markdown into the config's output directory.
add_executable(mixbench_probes apps/mixbench_probes.cpp)
target_link_libraries(mixbench_probes PRIVATE mixbench_core mixbench_warnings)
# --- Issue #26: staged distillation protocol and WikiText-103 data -----------
# Kept in one section, added with target_sources, so the method folders and the
# other tickets that edit the lists above do not collide with these lines.
target_sources(mixbench_core PRIVATE
  src/eval/logit_divergence.cpp
  src/train/training_batches.cpp
  src/train/training_stop_signals.cpp
  src/train/learning_rate_groups.cpp
  src/train/gradient_accumulation.cpp
  src/train/grouped_adamw.cpp
  src/config/yaml_fields.cpp
  src/config/distillation_section.cpp
  src/model/mixer_comparison.cpp
  src/train/distillation_stage_plan.cpp
  src/train/distillation_losses.cpp
  src/train/distillation_models.cpp
  src/train/distillation_objective.cpp
  src/train/distillation_optimizer_groups.cpp
  src/train/distillation_step.cpp
  src/train/distillation_validation.cpp
  src/train/distillation_checkpoint.cpp
  src/train/distillation_log.cpp
  src/train/distillation_calibration.cpp
  src/train/distillation_runner.cpp)

# --config distill-*.yaml runs the staged distillation protocol.
add_executable(mixbench_distill apps/mixbench_distill.cpp)
target_link_libraries(mixbench_distill PRIVATE mixbench_core mixbench_warnings)
target_sources(mixbench_unit_tests PRIVATE
  tests/unit/test_logit_divergence.cpp
  tests/unit/test_training_batches.cpp
  tests/unit/test_parameter_roles.cpp
  tests/unit/test_grouped_adamw.cpp
  tests/unit/test_learning_rate_groups.cpp
  tests/unit/test_mixer_comparison.cpp
  tests/unit/test_distillation_config.cpp
  tests/unit/test_distillation_stage_plan.cpp
  tests/unit/test_distillation_losses.cpp
  tests/unit/test_distillation_optimizer_groups.cpp
  tests/unit/test_distillation_models.cpp
  tests/unit/test_distillation_calibration.cpp)
target_sources(mixbench_component_tests PRIVATE
  tests/component/test_distillation.cpp)
# Skips, naming the missing file, without the data/wikitext-103-raw-v1 symlinks.
# Run: ctest --test-dir build/<preset> -L acceptance -R WikiText103 -V
target_sources(mixbench_acceptance_tests PRIVATE
  tests/acceptance/test_wikitext103_token_digests.cpp)

# --- Text generation comparison (mixbench_generate) ---------------------------
# Sampling, the decoding loop, model loading and the Markdown report need only MLX, so they join
# mixbench_core. The BPE decoder sits beside the encoder in mixbench_corpus. The run itself encodes
# prompts, so it is its own small library on top of mixbench_corpus, which keeps Arrow, Parquet and
# utf8proc out of every other app.
target_sources(mixbench_core PRIVATE
  src/config/generation_section.cpp
  src/generate/next_token_sampler.cpp
  src/generate/text_generation.cpp
  src/generate/generation_models.cpp
  src/reporting/generation_report.cpp)
target_sources(mixbench_corpus PRIVATE
  src/data/gpt2_detokenizer.cpp)
add_library(mixbench_generation STATIC
  src/generate/generation_run.cpp)
target_link_libraries(mixbench_generation PUBLIC mixbench_corpus PRIVATE mixbench_warnings)

# --config generate-*.yaml writes what each listed model says after each prompt, as Markdown.
add_executable(mixbench_generate apps/mixbench_generate.cpp)
target_link_libraries(mixbench_generate PRIVATE mixbench_generation mixbench_warnings)

target_sources(mixbench_unit_tests PRIVATE
  tests/unit/test_generation_config.cpp
  tests/unit/test_gpt2_detokenizer.cpp
  tests/unit/test_next_token_sampler.cpp
  tests/unit/test_text_generation.cpp
  tests/unit/test_generation_models.cpp
  tests/unit/test_generation_report.cpp)
# The run test drives the whole app on a tiny model; the golden test runs the real GPT-2 small on the
# CPU and skips, naming the missing file, without the weights/ links.
target_sources(mixbench_component_tests PRIVATE
  tests/component/test_generation_run.cpp
  tests/component/test_gpt2_greedy_golden.cpp)
target_link_libraries(mixbench_component_tests PRIVATE mixbench_generation)
