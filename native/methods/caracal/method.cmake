# Caracal's Multi-Head Fourier mixer (arXiv:2605.00292), Issue #4.
list(APPEND MIXBENCH_METHOD_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/src/config/caracal_config.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/convolution_operands.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/full_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/direct_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixing/blocked_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/layer/caracal_parameters.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/layer/caracal_layer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/calibration/caracal_output_calibration.cpp
  ${CMAKE_CURRENT_LIST_DIR}/src/mixer/caracal_mixer.cpp)
list(APPEND MIXBENCH_METHOD_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/include)

# The oracle is plain C++ with NO MLX dependency (Issue #5, trap 12): it must
# not share code paths with what it checks, least of all the FFT.
add_library(caracal_test_oracles STATIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles/caracal_reference.cpp)
target_include_directories(caracal_test_oracles PUBLIC ${CMAKE_CURRENT_LIST_DIR}/tests/oracles)
target_link_libraries(caracal_test_oracles PRIVATE mixbench_warnings)
list(APPEND MIXBENCH_TEST_LIBRARIES caracal_test_oracles)

list(APPEND MIXBENCH_UNIT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_caracal_config.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_full_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_direct_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_channel_paired_fft.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_blocked_causal_convolution.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_caracal_layer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_caracal_mixer.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/unit/test_caracal_output_calibration.cpp)
list(APPEND MIXBENCH_COMPONENT_TEST_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_caracal_layer_gradients.cpp
  ${CMAKE_CURRENT_LIST_DIR}/tests/component/test_causal_convolution_gradients.cpp)
