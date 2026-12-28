cmake_minimum_required(VERSION 3.16)
project(jepa.cpp VERSION 0.6.0 LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Tools, tests and install rules default to on for this project's own build and off when it is pulled
# in with add_subdirectory / FetchContent, where the parent only wants the library.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(JEPA_STANDALONE ON)
else()
  set(JEPA_STANDALONE OFF)
endif()
option(JEPA_BUILD_TOOLS "Build command-line tools" ${JEPA_STANDALONE})
option(JEPA_BUILD_TESTS "Build tests" ${JEPA_STANDALONE})
option(JEPA_INSTALL     "Generate install rules and the find_package(jepa) config" ${JEPA_STANDALONE})
option(JEPA_NATIVE      "Optimize for the host CPU (-march=native)" ON)
# OFF by default and it stays that way: libggml-cuda.so is ~45 MB for a *single* GPU architecture,
# 30x the CPU backend, which is not something a "CPU inference in plain C/C++ on ggml" project
# should ship by default (docs/getting-started.md "CUDA build"). Configure a CUDA build in its own dir:
#   cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DJEPA_CUDA=ON
option(JEPA_CUDA        "Build with the ggml CUDA backend (adds --gpu to the tools)" OFF)
# OFF by default: the fuzz target is a developer tool, not part of the suite ctest runs. CI builds it
# (never runs it) so it cannot rot. See docs/architecture.md "Robustness".
option(JEPA_FUZZ        "Build tests/fuzz/fuzz-gguf-load (libFuzzer with clang, mutation loop otherwise)" OFF)

# --- ggml (submodule) --------------------------------------------------------
set(GGML_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ${JEPA_NATIVE} CACHE BOOL "" FORCE)
if(JEPA_CUDA)
  # GGML_NATIVE=ON resolves CMAKE_CUDA_ARCHITECTURES to `native`, the architecture of the card it
  # finds: right for a from-source build and wrong for a distributed binary. Pass an explicit
  # -DCMAKE_CUDA_ARCHITECTURES=89-real;80-virtual for one of those.
  set(GGML_CUDA ON CACHE BOOL "" FORCE)
endif()
# 1.3-3.2x faster mul_mat on AVX-512 with identical f16/q8_0 numerics (F32 differs at round-off only);
# measured in docs/ggml-notes.md §5. flash_attn_ext is unaffected by this flag.
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
# EXCLUDE_FROM_ALL also drops ggml's install rules: right for an embedding project and for the wheel,
# wrong for `cmake --install`, where libjepa is useless without the libraries it links.
if(JEPA_INSTALL)
  add_subdirectory(ggml)
else()
  add_subdirectory(ggml EXCLUDE_FROM_ALL)
endif()

# --- compiler flags ----------------------------------------------------------
# MSVC does not speak the GCC/Clang warning spellings, needs /utf-8 for these UTF-8 sources and
# /bigobj for the translation units that include third_party/json.hpp (tools/jepa-worldmodel.cpp,
# tools/jepa-server.cpp, tests/test-parity.cpp, tests/test-video.cpp, tests/test-server.cpp), which
# otherwise overflow the object file's section limit (C1128).
if(MSVC)
  add_compile_options(/utf-8 /bigobj)
  set(JEPA_WARN_FLAGS /W3)
else()
  set(JEPA_WARN_FLAGS -Wall -Wextra -Wno-unused-parameter -Wno-unused-function)
endif()

# --- core library ------------------------------------------------------------
# One directory per layer, each depending only on the ones above it (docs/architecture.md "Source tree").
set(JEPA_PLANNER_SOURCES
  src/planning/cost.cpp
  src/planning/hjepa-plan.cpp
  src/planning/solver.cpp
  src/planning/tape.cpp
  src/planning/weights.cpp
)
add_library(jepa STATIC
  src/core/context.cpp
  src/core/device.cpp
  src/core/family.cpp
  src/core/hparams.cpp
  src/core/library.cpp
  src/core/log.cpp
  src/core/model.cpp
  src/core/output.cpp
  src/loader/gguf-reader.cpp
  src/loader/load.cpp
  src/loader/read-hparams.cpp
  src/loader/validate.cpp
  src/graph/attention.cpp
  src/graph/builders.cpp
  src/graph/exec.cpp
  src/graph/rope3d.cpp
  src/image/image-io.cpp
  src/image/preprocess.cpp
  src/image/resize.cpp
  src/models/ac-predictor.cpp
  src/models/ac-rollout.cpp
  src/models/ac-state.cpp
  src/models/adaln.cpp
  src/models/encode.cpp
  src/models/encoder-image.cpp
  src/models/encoder-video.cpp
  src/models/head.cpp
  src/models/hjepa-bind.cpp
  src/models/hjepa.cpp
  src/models/lewm.cpp
  src/models/patchify.cpp
  src/models/pooling.cpp
  src/models/predictor-masked.cpp
  src/planning/ac-cem.cpp
  ${JEPA_PLANNER_SOURCES}
)
# The H-JEPA planner differentiates through the predictor on the host, in plain loops the compiler
# vectorises; like ggml's own kernels it is built for the host CPU unless JEPA_NATIVE is off.
# Contraction is off for those files whatever the target: a fused multiply-add in a loop's vector
# body and a separate multiply and add in its scalar remainder made the planner's last bits depend
# on buffer alignment. MSVC does not contract under its default /fp:precise.
if(NOT MSVC)
  include(CheckCXXCompilerFlag)
  set(_plan_flags -ffp-contract=off)
  check_cxx_compiler_flag(-march=native JEPA_HAS_MARCH_NATIVE)
  if(JEPA_NATIVE AND JEPA_HAS_MARCH_NATIVE)
    list(APPEND _plan_flags -march=native)
  endif()
  set_source_files_properties(${JEPA_PLANNER_SOURCES} PROPERTIES COMPILE_OPTIONS "${_plan_flags}")
endif()
add_library(jepa::jepa ALIAS jepa)
target_include_directories(jepa PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                       $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(jepa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
# ggml is not in the jepa export set; cmake/jepa-config.cmake.in links the installed ggml package instead
target_link_libraries(jepa PUBLIC $<BUILD_INTERFACE:ggml>)
# src/planning/cost.cpp spreads the planner's candidates over std::thread workers
find_package(Threads REQUIRED)
target_link_libraries(jepa PUBLIC Threads::Threads)
target_compile_options(jepa PRIVATE ${JEPA_WARN_FLAGS})
# jepa_version() reports the project version above, so a release binary cannot disagree with the tag.
# src/core/library.cpp keeps a fallback for a build that does not come through this file.
target_compile_definitions(jepa PUBLIC JEPA_VERSION="${PROJECT_VERSION}")

# --- tools and tests ---------------------------------------------------------
if(JEPA_BUILD_TOOLS)
  add_subdirectory(tools)
endif()
if(JEPA_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# --- fuzz target (-DJEPA_FUZZ=ON) --------------------------------------------
# libFuzzer when the compiler has it (clang), otherwise the deterministic mutation loop the same
# source carries — the coverage is the loader's failure paths either way. Never registered with
# ctest: a fuzz run is measured in hours, not seconds.
if(JEPA_FUZZ AND EXISTS ${PROJECT_SOURCE_DIR}/tests/fuzz/fuzz-gguf-load.cpp)
  add_executable(fuzz-gguf-load ${PROJECT_SOURCE_DIR}/tests/fuzz/fuzz-gguf-load.cpp)
  target_link_libraries(fuzz-gguf-load PRIVATE jepa)
  target_compile_options(fuzz-gguf-load PRIVATE ${JEPA_WARN_FLAGS})
  if(CMAKE_CXX_FLAGS MATCHES "fsanitize=[^ ]*fuzzer")
    target_compile_definitions(fuzz-gguf-load PRIVATE JEPA_FUZZ_LIBFUZZER)
    target_link_options(fuzz-gguf-load PRIVATE -fsanitize=fuzzer)
  endif()
endif()

# --- install -----------------------------------------------------------------
# `cmake --install` gives a prefix that find_package(jepa) understands (docs/integration.md). ggml
# installs itself, headers and package file included, from its own CMakeLists. JEPA_INSTALL=OFF is for a parent project that embeds the library and ships its own.
if(JEPA_INSTALL)
  include(CMakePackageConfigHelpers)
  install(TARGETS jepa EXPORT jepa-targets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES include/jepa.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  set(_jepa_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/jepa)
  install(EXPORT jepa-targets NAMESPACE jepa:: DESTINATION ${_jepa_cmake_dir})
  configure_package_config_file(cmake/jepa-config.cmake.in ${PROJECT_BINARY_DIR}/jepa-config.cmake
                                INSTALL_DESTINATION ${_jepa_cmake_dir})
  # The C API is append-only within a major version (docs/releases.md)
  write_basic_package_version_file(${PROJECT_BINARY_DIR}/jepa-config-version.cmake
                                   VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
  install(FILES ${PROJECT_BINARY_DIR}/jepa-config.cmake ${PROJECT_BINARY_DIR}/jepa-config-version.cmake
          DESTINATION ${_jepa_cmake_dir})
endif()
