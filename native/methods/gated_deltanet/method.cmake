# Gated DeltaNet (arXiv:2412.06464), converted from GPT-2 with the RADLADS protocol (Issue #28).
# The units are separate files on purpose: the log-linear variant (E3, #29) reuses the gates, the
# chunk-local solve and the readout, and replaces only the state carrier and the decode state.
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/config/gated_delta_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/parameters/gated_delta_parameters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/gates/head_transitions.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/solve/unit_lower_inverse.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/solve/chunk_local_solve.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/readout/chunk_readout.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/state/chunk_state_terms.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/state/single_state_carrier.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/kernel/chunkwise_gated_delta_rule.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/decode/gated_delta_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/decode/draft_tree_verification.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixer/gated_delta_mixer.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# The oracle is plain C++ with NO MLX dependency (Issue #5, trap 12): it must not share a code path
# with what it checks. The support header, which does use MLX arrays, lives apart and is header-only.
add_library(gated_delta_test_oracles STATIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/gated_delta_reference.cpp)
target_include_directories(gated_delta_test_oracles PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}/tests/oracles ${CMAKE_CURRENT_LIST_DIR}/tests/support)
target_link_libraries(gated_delta_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES gated_delta_test_oracles)

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gated_delta_settings.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_head_transitions.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_unit_lower_inverse.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_chunkwise_gated_delta_rule.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gated_delta_decode_state.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_draft_tree_verification.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gated_delta_mixer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_gated_delta_recipes.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_gated_delta_gradients.cpp)
list(APPEND MIXBENCH_PERFORMANCE_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/performance/test_single_state_carrier_scaling.cpp)
