# SPDX-License-Identifier: Apache-2.0
include(GoogleTest)

add_executable(neuralcore_tests
  unit/activation_test.cpp
  unit/buffer_test.cpp
  unit/elementwise_test.cpp
  unit/linalg_test.cpp
  unit/reduction_test.cpp
  unit/reference_test.cpp
  unit/shape_test.cpp
  unit/tensor_test.cpp)
target_link_libraries(neuralcore_tests PRIVATE NeuralCore::neuralcore GTest::gtest_main)
target_compile_definitions(neuralcore_tests PRIVATE
  NEURALCORE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
neuralcore_configure_target(neuralcore_tests)
# Discover at test time so that building never depends on running the test binary.
gtest_discover_tests(neuralcore_tests DISCOVERY_MODE PRE_TEST)

# Checks a program's exit status and, as a regular expression, its output.
function(neuralcore_add_program_test name status output)
  add_test(NAME ${name}
    COMMAND ${CMAKE_COMMAND} "-DCOMMAND=${ARGN}" -DSTATUS=${status} "-DOUTPUT=${output}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_program.cmake)
endfunction()

if(NEURALCORE_BUILD_CLI)
  set(cli "$<TARGET_FILE:neuralcore_cli>")
  string(REPLACE "." "\\." version_regex "${PROJECT_VERSION}")
  neuralcore_add_program_test(cli.version 0 "^neuralcore ${version_regex}\n$" ${cli} --version)
  neuralcore_add_program_test(cli.help 0 "^Usage: neuralcore" ${cli} --help)
  neuralcore_add_program_test(cli.demo 0 "matmul.a, b. *= ..58, 64., .139, 154.."
    ${cli} demo tensor)
  neuralcore_add_program_test(cli.no_arguments 2 "^Usage: neuralcore" ${cli})
  neuralcore_add_program_test(cli.unknown_argument 2 "^error: unrecognized arguments: generate"
    ${cli} generate)
endif()

if(NEURALCORE_BUILD_EXAMPLES)
  neuralcore_add_program_test(example.tensor_basics 0 "error = matmul requires shapes"
    $<TARGET_FILE:tensor_basics>)
endif()
