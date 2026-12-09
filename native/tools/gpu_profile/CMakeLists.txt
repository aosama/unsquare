# GPU kernel profiling of one mixbench mixer layer with the MLX performance profiler.
#
# This is a standalone tool, not part of mixbench's main build, because the
# profiler is a separate repo built in its own tree. It links two prebuilt
# static libraries — mixbench_core (every registered mixer and the config loader) and
# the profiler's mlx_perf — plus MLX and yaml-cpp, and compiles the harness in
# ../../apps/mixbench_gpu_profile.cpp.
#
# Configure, build, run. Each path is a required cache variable, not a default:
# this tool links a prebuilt mixbench_core and a separately-built profiler, and
# their locations are machine-specific, so they must be passed on the command
# line. No path is baked in as a CACHE default, so the file stays portable.
#
#   MIXBENCH_GPU_PROFILE_MLX_DIR        MLX install prefix (optional). Omit it
#                                       when find_package(MLX) already succeeds.
#   MIXBENCH_GPU_PROFILE_MLX_PERF_SRC   profiler source tree (contains src/ headers)
#   MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD profiler build tree (contains libmlx_perf.a)
#   MIXBENCH_GPU_PROFILE_BUILD_DIR      mixbench build tree (ci or dev)
#
# Example:
#   cmake -S native/tools/gpu_profile -B native/tools/gpu_profile/build \
#     -DMIXBENCH_GPU_PROFILE_MLX_PERF_SRC=/path/profiler \
#     -DMIXBENCH_GPU_PROFILE_MLX_PERF_BUILD=/path/profiler/build \
#     -DMIXBENCH_GPU_PROFILE_BUILD_DIR=native/build/ci
#   cmake --build native/tools/gpu_profile/build
# Run:
#   native/tools/gpu_profile/build/mixbench_gpu_profile --config native/configs/gpu-profile-spectre.yaml

cmake_minimum_required(VERSION 3.27)
project(mixbench_gpu_profile CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Hold the harness to the same bar as mixbench_core.
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

# --- MLX: the same prefix mixbench was built against ---
# find_package(MLX CONFIG) carries the `mlx` target with its include and link
# setup, so both static libs resolve their MLX symbols from this one import.
set(MIXBENCH_GPU_PROFILE_MLX_DIR "" CACHE PATH "MLX install prefix (contains include/, lib/, share/cmake/MLX)")
if(MIXBENCH_GPU_PROFILE_MLX_DIR)
  find_package(MLX 0.32.5 CONFIG REQUIRED HINTS "${MIXBENCH_GPU_PROFILE_MLX_DIR}/share/cmake/MLX")
else()
  find_package(MLX 0.32.5 CONFIG REQUIRED)
endif()

# --- The MLX performance profiler, built separately ---
# The measurement C++ API lives in the profiler's private src/ headers (its
# source tree), while libmlx_perf.a is produced in its build tree; both are
# needed here, so they are two separate roots.
set(MIXBENCH_GPU_PROFILE_MLX_PERF_SRC "" CACHE PATH "MLX performance profiler SOURCE tree (contains src/ headers)")
set(MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD "" CACHE PATH "MLX performance profiler BUILD tree (contains libmlx_perf.a)")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src/graph_factory.h")
  message(FATAL_ERROR "no profiler src/ at ${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src/graph_factory.h")
endif()
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a")
  message(FATAL_ERROR
    "no libmlx_perf.a at ${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a\n"
    "  build the profiler, or pass -DMIXBENCH_GPU_PROFILE_MLX_PERF_SRC=<src> -DMIXBENCH_GPU_PROFILE_MLX_PERF_BUILD=<build>")
endif()
add_library(mlx_perf STATIC IMPORTED)
set_target_properties(mlx_perf PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/libmlx_perf.a")

# --- yaml-cpp: mixbench_core's only non-MLX dependency ---
# Release archives are libyaml-cpp.a. A Debug tree names the same library
# libyaml-cppd.a, so a dev build needs -DMIXBENCH_GPU_PROFILE_YAML_CPP_LIB
# pointed at that file. The configure example at the top of this file uses the
# Release ci tree, where the archive keeps the name libyaml-cpp.a.
set(MIXBENCH_GPU_PROFILE_BUILD_DIR "" CACHE PATH
  "mixbench build tree that contains libmixbench_core.a and yaml-cpp")
set(_default_yaml_cpp_lib "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-build/libyaml-cpp.a")
if(NOT EXISTS "${_default_yaml_cpp_lib}" AND EXISTS "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-build/libyaml-cppd.a")
  set(_default_yaml_cpp_lib "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-build/libyaml-cppd.a")
endif()
set(MIXBENCH_GPU_PROFILE_YAML_CPP_LIB "${_default_yaml_cpp_lib}"
  CACHE FILEPATH "path to libyaml-cpp.a or libyaml-cppd.a")
set(MIXBENCH_GPU_PROFILE_YAML_CPP_INCLUDE "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/_deps/yaml-cpp-src/include"
  CACHE PATH "path to yaml-cpp headers")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")
  message(FATAL_ERROR "no libyaml-cpp.a at ${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")
endif()
add_library(yaml_cpp STATIC IMPORTED)
set_target_properties(yaml_cpp PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_YAML_CPP_LIB}")

# --- mixbench_core: every registered mixer, the config loader, the measured layer ---
set(MIXBENCH_GPU_PROFILE_CORE_LIB "${MIXBENCH_GPU_PROFILE_BUILD_DIR}/libmixbench_core.a"
  CACHE FILEPATH "path to libmixbench_core.a")
if(NOT EXISTS "${MIXBENCH_GPU_PROFILE_CORE_LIB}")
  message(FATAL_ERROR "no libmixbench_core.a at ${MIXBENCH_GPU_PROFILE_CORE_LIB}")
endif()
add_library(mixbench_core STATIC IMPORTED)
set_target_properties(mixbench_core PROPERTIES IMPORTED_LOCATION "${MIXBENCH_GPU_PROFILE_CORE_LIB}")

# --- The harness ---
# Imported static libs do not propagate their include or link dependencies, so
# the executable carries every include path and the full link order itself:
# the two static libs first (they reference MLX and yaml-cpp, which follow).
add_executable(mixbench_gpu_profile ../../apps/mixbench_gpu_profile.cpp)
target_include_directories(mixbench_gpu_profile PRIVATE
  "${MIXBENCH_GPU_PROFILE_MLX_PERF_SRC}/src"
  "${MIXBENCH_GPU_PROFILE_MLX_PERF_BUILD}/generated/include"
  "${MIXBENCH_GPU_PROFILE_YAML_CPP_INCLUDE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_link_libraries(mixbench_gpu_profile PRIVATE
  mixbench_core
  mlx_perf
  yaml_cpp
  mlx
  # The profiler's GPU device-facts probe reads the IOKit registry. The
  # -framework flag form (not the bare name) is passed verbatim to the linker,
  # which avoids CMake turning it into a -l<name> library lookup.
  "-framework IOKit"
  "-framework CoreFoundation")
