# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)

project(NeuralCore
  VERSION 0.1.0
  DESCRIPTION "Educational neural network inference engine in modern C++"
  LANGUAGES CXX)

option(NEURALCORE_BUILD_CLI "Build the neuralcore command-line tool" ${PROJECT_IS_TOP_LEVEL})
option(NEURALCORE_BUILD_EXAMPLES "Build the example programs" ${PROJECT_IS_TOP_LEVEL})
option(NEURALCORE_BUILD_TESTS "Build the tests (fetches GoogleTest)" ${PROJECT_IS_TOP_LEVEL})
option(NEURALCORE_BUILD_BENCHMARKS "Build the benchmarks (fetches Google Benchmark)" OFF)
option(NEURALCORE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(NEURALCORE_SANITIZE "Enable ASan, plus UBSan where the compiler supports it" OFF)

get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(PROJECT_IS_TOP_LEVEL AND NOT multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(cmake/CompilerOptions.cmake)

add_library(neuralcore STATIC
  src/core/buffer.cpp
  src/core/shape.cpp
  src/core/tensor.cpp
  src/core/version.cpp
  src/ops/activation.cpp
  src/ops/elementwise.cpp
  src/ops/linalg.cpp
  src/ops/reduction.cpp)
add_library(NeuralCore::neuralcore ALIAS neuralcore)
target_include_directories(neuralcore PUBLIC include PRIVATE src)
target_compile_features(neuralcore PUBLIC cxx_std_20)
set_source_files_properties(src/core/version.cpp PROPERTIES
  COMPILE_DEFINITIONS "NEURALCORE_VERSION=\"${PROJECT_VERSION}\"")
neuralcore_configure_target(neuralcore)

if(NEURALCORE_BUILD_CLI)
  add_executable(neuralcore_cli apps/neuralcore_cli/main.cpp)
  # The library target already uses the name "neuralcore"; only the file name can match it.
  set_target_properties(neuralcore_cli PROPERTIES OUTPUT_NAME neuralcore)
  if(MSVC)
    # Keep the program database from colliding with the library's.
    set_target_properties(neuralcore_cli PROPERTIES PDB_NAME neuralcore_cli)
  endif()
  target_link_libraries(neuralcore_cli PRIVATE NeuralCore::neuralcore)
  neuralcore_configure_target(neuralcore_cli)
endif()

if(NEURALCORE_BUILD_EXAMPLES)
  add_executable(tensor_basics examples/tensor_basics.cpp)
  target_link_libraries(tensor_basics PRIVATE NeuralCore::neuralcore)
  neuralcore_configure_target(tensor_basics)
endif()

if(NEURALCORE_BUILD_TESTS OR NEURALCORE_BUILD_BENCHMARKS)
  include(cmake/Dependencies.cmake)
endif()

if(NEURALCORE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(NEURALCORE_BUILD_BENCHMARKS)
  add_executable(neuralcore_benchmarks benchmarks/ops_benchmark.cpp)
  target_link_libraries(neuralcore_benchmarks PRIVATE NeuralCore::neuralcore benchmark::benchmark)
  neuralcore_configure_target(neuralcore_benchmarks)
endif()
