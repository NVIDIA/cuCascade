# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

cmake_minimum_required(VERSION 4.0 FATAL_ERROR)

# Set project name and languages
project(
  cuCascade
  VERSION 0.1.0
  LANGUAGES CXX CUDA
  DESCRIPTION "GPU memory management and data representation library")

# Options
option(CUCASCADE_BUILD_TESTS "Build the test suite" ON)
option(CUCASCADE_BUILD_BENCHMARKS "Build the benchmark suite" ON)
option(CUCASCADE_BUILD_SHARED_LIBS "Build shared library" ON)
option(CUCASCADE_BUILD_STATIC_LIBS "Build static library" ON)
option(CUCASCADE_TOPOLOGY_ONLY
       "Build only the topology discovery library (no cudf/rmm dependency)" OFF)
option(
  CUCASCADE_BUILD_CUDF
  "Build the cudf-coupled cucascade-cudf library (representations, converters, profiler)"
  ON)
option(
  CUCASCADE_BUILD_IO
  "Build the cucascade-io library (datasource, uring/rest reactors, prefetching cache)"
  ON)

option(
  CUCASCADE_BUILD_LEGACY_IO
  "Build the legacy I/O of cucascade-io (io contexts, reactors, datasource, leased execution) beside the drivers and the io_executor"
  ON)

option(
  CUCASCADE_BUILD_S3_BENCHMARK
  "Build the S3 parquet benchmark (requires aws-sdk-cpp; NOT a cuCascade dependency)"
  OFF)

# Compile-time floor for the CUCASCADE_LOG_* macros, as the underlying value of
# a cucascade::log::level (0 = trace ... 6 = off). The default keeps every call
# site and leaves filtering to the runtime threshold; raising it strips the
# cheaper levels from the binary. Propagated PUBLIC by every cuCascade target,
# like the other ODR-relevant knobs below, so cuCascade's own sources and its
# CMake consumers compile the macros with one floor: they expand inside inline
# and template functions of installed headers.
set(CUCASCADE_MIN_LOG_LEVEL
    "0"
    CACHE
      STRING
      "Compile out CUCASCADE_LOG_* call sites below this level (0=trace, 1=debug, 2=info, 3=warn, 4=error, 5=fatal, 6=off)"
)
set_property(
  CACHE CUCASCADE_MIN_LOG_LEVEL
  PROPERTY STRINGS
           0
           1
           2
           3
           4
           5
           6)
if(NOT CUCASCADE_MIN_LOG_LEVEL MATCHES "^[0-6]$")
  message(
    FATAL_ERROR
      "CUCASCADE_MIN_LOG_LEVEL must be an integer from 0 (trace) to 6 (off); got '${CUCASCADE_MIN_LOG_LEVEL}'"
  )
endif()
set(CUCASCADE_PUBLIC_COMPILE_DEFS
    CUCASCADE_MIN_LOG_LEVEL=${CUCASCADE_MIN_LOG_LEVEL})

# Swappable third-party backends for the io layer. The io code was ported from a
# codebase with its own vendored dependencies. These knobs let an embedding host
# reuse the copies it already links instead of the standalone-build defaults.

# cucascade::exec::invocable backing: OFF -> in-tree move-only callable; ON ->
# absl::AnyInvocable (reuses a host project's abseil).
option(
  CUCASCADE_USE_ABSEIL_INVOCABLE
  "Back cucascade::exec::invocable with absl::AnyInvocable instead of the built-in implementation"
  OFF)

# Existing abseil any_invocable target to link when
# CUCASCADE_USE_ABSEIL_INVOCABLE is ON. If empty, an already-defined
# absl::any_invocable target is used when present, otherwise find_package(absl)
# is invoked.
set(CUCASCADE_ABSEIL_INVOCABLE_TARGET
    ""
    CACHE
      STRING
      "abseil any_invocable CMake target to link (default: absl::any_invocable)"
)

# How to obtain moodycamel's concurrentqueue headers. Resolution order: 1.
# CUCASCADE_MOODYCAMEL_TARGET  - link an existing CMake target that carries the
# include dirs (e.g. a host-provided interface target). 2.
# CUCASCADE_MOODYCAMEL_INCLUDE_DIR - a directory already holding
# blockingconcurrentqueue.h / concurrentqueue.h (e.g.
# duckdb/third_party/concurrentqueue). Nothing is fetched. 3. neither set -
# fetch cameron314/concurrentqueue.
set(CUCASCADE_MOODYCAMEL_TARGET
    ""
    CACHE
      STRING
      "moodycamel concurrentqueue CMake target to link (default: fetch cameron314/concurrentqueue)"
)

set(CUCASCADE_MOODYCAMEL_INCLUDE_DIR
    ""
    CACHE
      PATH
      "Directory containing moodycamel concurrentqueue headers (skips fetching; ignored if CUCASCADE_MOODYCAMEL_TARGET is set)"
)

# C++ namespace of the moodycamel headers. duckdb's fork renames it to
# duckdb_moodycamel; upstream cameron314 uses moodycamel.
set(CUCASCADE_MOODYCAMEL_NAMESPACE
    "moodycamel"
    CACHE STRING "C++ namespace of the moodycamel concurrentqueue headers")

# The io core is cudf-free (the cudf::io::datasource bridge lives in the
# cucascade-cudf bundle); it only requires a full (non-topology-only) build.
if(CUCASCADE_BUILD_IO AND CUCASCADE_TOPOLOGY_ONLY)
  message(
    STATUS "CUCASCADE_BUILD_IO disabled: requires a non-topology-only build")
  set(CUCASCADE_BUILD_IO
      OFF
      CACHE BOOL "Build the cucascade-io library" FORCE)
endif()

# The cudf layer's DISK-tier converters read and write spill files through the
# io library's io_context, so a cudf build needs the io library.
if(CUCASCADE_BUILD_CUDF
   AND NOT CUCASCADE_TOPOLOGY_ONLY
   AND NOT CUCASCADE_BUILD_IO)
  message(
    FATAL_ERROR
      "CUCASCADE_BUILD_CUDF=ON requires CUCASCADE_BUILD_IO=ON: the DISK-tier converters in cucascade-cudf perform their I/O through cucascade-io. Enable CUCASCADE_BUILD_IO or disable CUCASCADE_BUILD_CUDF."
  )
endif()

# The cudf layer still reaches the legacy I/O: the default DISK and REMOTE io
# contexts and the cudf datasource bridge.
if(CUCASCADE_BUILD_CUDF
   AND NOT CUCASCADE_TOPOLOGY_ONLY
   AND NOT CUCASCADE_BUILD_LEGACY_IO)
  message(
    FATAL_ERROR
      "CUCASCADE_BUILD_LEGACY_IO=OFF requires CUCASCADE_BUILD_CUDF=OFF: cucascade-cudf still uses the legacy io contexts."
  )
endif()

# The S3 benchmark needs the io library (rest backend) and the benchmark tree.
# Checked after the io gating above so a force-disabled io also disables it.
if(CUCASCADE_BUILD_S3_BENCHMARK
   AND (NOT CUCASCADE_BUILD_IO
        OR NOT CUCASCADE_BUILD_BENCHMARKS
        OR NOT CUCASCADE_BUILD_CUDF))
  message(
    STATUS
      "CUCASCADE_BUILD_S3_BENCHMARK disabled: requires CUCASCADE_BUILD_IO=ON, CUCASCADE_BUILD_BENCHMARKS=ON and CUCASCADE_BUILD_CUDF=ON (it links cucascade_cudf)"
  )
  set(CUCASCADE_BUILD_S3_BENCHMARK
      OFF
      CACHE BOOL "Build the S3 parquet benchmark" FORCE)
endif()

# At least one library type must be built
if(NOT CUCASCADE_BUILD_SHARED_LIBS AND NOT CUCASCADE_BUILD_STATIC_LIBS)
  message(
    FATAL_ERROR
      "At least one of CUCASCADE_BUILD_SHARED_LIBS or CUCASCADE_BUILD_STATIC_LIBS must be ON"
  )
endif()

# When topology-only, force off benchmarks (they require the full library)
if(CUCASCADE_TOPOLOGY_ONLY)
  set(CUCASCADE_BUILD_BENCHMARKS
      OFF
      CACHE BOOL "Build the benchmark suite" FORCE)
endif()

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules")

# TODO: Remove vendored FindCUDAToolkit once we require CMake 4.4

# Find required packages
find_package(CUDAToolkit REQUIRED)
if(NOT CUCASCADE_TOPOLOGY_ONLY)
  find_package(Threads REQUIRED)

  # Find RMM (the cudf-free core depends only on RMM, not cudf)
  find_package(rmm REQUIRED CONFIG)

  # Find cudf only when building the cudf-coupled cucascade-cudf library
  if(CUCASCADE_BUILD_CUDF)
    find_package(cudf REQUIRED CONFIG)
    # test/utils/mixed_table.hpp (tests and benchmarks) uses cudf_test column
    # wrappers, which call cudf::test::get_default_stream() from cudf's optional
    # "testing" component. Found once here so both subdirectories see the same
    # imported targets.
    if(CUCASCADE_BUILD_TESTS OR CUCASCADE_BUILD_BENCHMARKS)
      find_package(cudf REQUIRED CONFIG COMPONENTS testing)
    endif()
  endif()

  # Third-party dependencies of the cucascade-io library (datasource layer)
  if(CUCASCADE_BUILD_IO)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
    # OpenSSL: TLS for the REST transport (handshakes, the user-space record
    # layer's AES-GCM and key schedule) and SigV4's HMAC / SHA-256.
    find_package(OpenSSL REQUIRED)

    # cuFile / GPUDirect Storage — the cufile reactor dlopen()s libcufile at run
    # time and needs only cufile.h to build (it ships with the CUDA toolkit;
    # libcufile-dev in conda). It does not depend on cudf, so it is built in a
    # cudf-free build too. Without the header the cufile backend is left out and
    # CUCASCADE_HAS_CUFILE stays undefined.
    find_path(CUCASCADE_CUFILE_INCLUDE_DIR cufile.h
              HINTS ${CUDAToolkit_INCLUDE_DIRS})
    if(CUCASCADE_CUFILE_INCLUDE_DIR)
      message(
        STATUS
          "cufile.h found in ${CUCASCADE_CUFILE_INCLUDE_DIR}: cufile io backend enabled"
      )
    else()
      message(STATUS "cufile.h not found: cufile io backend disabled")
    endif()

    # cucascade_io_thirdparty carries the swappable moodycamel + invocable
    # (abseil) usage requirements from a single place; the io object library,
    # its installable static/shared variants, and their in-tree consumers
    # (cucascade-cudf, benchmarks) all inherit them by linking this target.
    # External targets/include dirs are wrapped in $<BUILD_INTERFACE:...> so the
    # exported package stays clean: an installed consumer supplies its own
    # moodycamel/abseil (as before), while the propagated compile definitions
    # keep the namespace/backend choice consistent across the boundary.
    add_library(cucascade_io_thirdparty INTERFACE)
    add_library(cuCascade::cucascade_io_thirdparty ALIAS
                cucascade_io_thirdparty)

    # moodycamel::ConcurrentQueue — header-only lock-free MPMC queues used by
    # the reactors and the prefetching cache. Reuse a host-provided target or
    # include dir if given, otherwise fetch cameron314's upstream.
    if(CUCASCADE_MOODYCAMEL_TARGET)
      message(
        STATUS
          "cucascade-io: using provided moodycamel target '${CUCASCADE_MOODYCAMEL_TARGET}' (namespace ${CUCASCADE_MOODYCAMEL_NAMESPACE})"
      )
      target_link_libraries(
        cucascade_io_thirdparty
        INTERFACE $<BUILD_INTERFACE:${CUCASCADE_MOODYCAMEL_TARGET}>)
    elseif(CUCASCADE_MOODYCAMEL_INCLUDE_DIR)
      if(NOT EXISTS "${CUCASCADE_MOODYCAMEL_INCLUDE_DIR}/concurrentqueue.h")
        message(
          FATAL_ERROR
            "CUCASCADE_MOODYCAMEL_INCLUDE_DIR does not contain concurrentqueue.h: ${CUCASCADE_MOODYCAMEL_INCLUDE_DIR}"
        )
      endif()
      message(
        STATUS
          "cucascade-io: using provided moodycamel include dir '${CUCASCADE_MOODYCAMEL_INCLUDE_DIR}' (namespace ${CUCASCADE_MOODYCAMEL_NAMESPACE})"
      )
      target_include_directories(
        cucascade_io_thirdparty
        INTERFACE $<BUILD_INTERFACE:${CUCASCADE_MOODYCAMEL_INCLUDE_DIR}>)
    else()
      include(FetchContent)
      # EXCLUDE_FROM_ALL keeps upstream's install() rules out of cuCascade's
      # install: the headers are a build-time dependency only, and installed
      # consumers provide their own copy (see cuCascadeConfig.cmake).
      FetchContent_Declare(
        concurrentqueue
        GIT_REPOSITORY https://github.com/cameron314/concurrentqueue.git
        GIT_TAG v1.0.4
        EXCLUDE_FROM_ALL)
      FetchContent_MakeAvailable(concurrentqueue)
      target_include_directories(
        cucascade_io_thirdparty
        INTERFACE $<BUILD_INTERFACE:${concurrentqueue_SOURCE_DIR}>)
    endif()
    target_compile_definitions(
      cucascade_io_thirdparty
      INTERFACE CUCASCADE_MOODYCAMEL_NAMESPACE=${CUCASCADE_MOODYCAMEL_NAMESPACE}
    )

    # cucascade::exec::invocable backend. When abseil is requested, reuse a
    # provided target, else an already-defined absl::any_invocable, else
    # find_package(absl). The compile definition is propagated to consumers so
    # the header resolves to the same backend on both sides of the boundary.
    if(CUCASCADE_USE_ABSEIL_INVOCABLE)
      if(CUCASCADE_ABSEIL_INVOCABLE_TARGET)
        set(_cucascade_absl_target ${CUCASCADE_ABSEIL_INVOCABLE_TARGET})
      elseif(TARGET absl::any_invocable)
        set(_cucascade_absl_target absl::any_invocable)
      else()
        find_package(absl CONFIG REQUIRED)
        set(_cucascade_absl_target absl::any_invocable)
      endif()
      message(
        STATUS
          "cucascade::exec::invocable backed by absl::AnyInvocable (target '${_cucascade_absl_target}')"
      )
      target_link_libraries(
        cucascade_io_thirdparty
        INTERFACE $<BUILD_INTERFACE:${_cucascade_absl_target}>)
      target_compile_definitions(cucascade_io_thirdparty
                                 INTERFACE CUCASCADE_USE_ABSEIL_INVOCABLE)
    endif()

    # Gates the legacy members of classes the drivers share with it (fs_cache).
    # On the INTERFACE target so that installed consumers see the same classes.
    if(CUCASCADE_BUILD_LEGACY_IO)
      target_compile_definitions(cucascade_io_thirdparty
                                 INTERFACE CUCASCADE_HAS_LEGACY_IO)
    endif()

    # Gates the cufile backend in io_config and the datasource registry. Carried
    # on the same INTERFACE target as the definitions above so the io object
    # library, its installable variants, and installed consumers all agree on
    # the layout of io_config. libcufile itself is never linked (see
    # src/io/cufile/cufile_api).
    if(CUCASCADE_CUFILE_INCLUDE_DIR)
      target_compile_definitions(cucascade_io_thirdparty
                                 INTERFACE CUCASCADE_HAS_CUFILE)
      target_include_directories(
        cucascade_io_thirdparty
        INTERFACE $<BUILD_INTERFACE:${CUCASCADE_CUFILE_INCLUDE_DIR}>)
    endif()
  endif()
endif()

# Set CUDA architectures
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 90)
endif()

# =============================================================================
# Compiler warnings
# =============================================================================
option(CUCASCADE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

# Warning flags for C++
set(CUCASCADE_CXX_WARNING_FLAGS
    -Wall
    -Wextra
    -Wpedantic
    -Wcast-align
    -Wunused
    -Wconversion
    -Wsign-conversion
    -Wdouble-promotion
    -Wformat=2
    -Wimplicit-fallthrough)

if(CUCASCADE_WARNINGS_AS_ERRORS)
  list(APPEND CUCASCADE_CXX_WARNING_FLAGS -Werror)
endif()

# Warning flags for CUDA (passed to host compiler via -Xcompiler)
set(CUCASCADE_CUDA_WARNING_FLAGS)
foreach(flag ${CUCASCADE_CXX_WARNING_FLAGS})
  list(APPEND CUCASCADE_CUDA_WARNING_FLAGS
       "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${flag}>")
endforeach()

# =============================================================================
# Object library (compiles sources once, used by both static and shared libs)
# =============================================================================
add_library(cucascade_topology_discovery_objects OBJECT)

if(NOT CUCASCADE_TOPOLOGY_ONLY)
  add_library(cucascade_objects OBJECT)

  # Apply warning flags to object library
  target_compile_options(
    cucascade_objects
    PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS}>
            ${CUCASCADE_CUDA_WARNING_FLAGS})
endif()

if(NOT CUCASCADE_TOPOLOGY_ONLY AND CUCASCADE_BUILD_CUDF)
  add_library(cucascade_cudf_objects OBJECT)

  # Apply warning flags to the cudf object library
  target_compile_options(
    cucascade_cudf_objects
    PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS}>
            ${CUCASCADE_CUDA_WARNING_FLAGS})
endif()

if(CUCASCADE_BUILD_IO)
  add_library(cucascade_io_objects OBJECT)

  # Apply warning flags to the io object library
  target_compile_options(
    cucascade_io_objects
    PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS}>
            ${CUCASCADE_CUDA_WARNING_FLAGS})
endif()

target_compile_options(
  cucascade_topology_discovery_objects
  PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS}>
          ${CUCASCADE_CUDA_WARNING_FLAGS})

# Add source directories (they will add sources to cucascade_objects)
if(NOT CUCASCADE_TOPOLOGY_ONLY)
  add_subdirectory(src/cuda)
endif()
add_subdirectory(src/memory)
add_subdirectory(src/log)
if(NOT CUCASCADE_TOPOLOGY_ONLY)
  add_subdirectory(src/data)
endif()
if(NOT CUCASCADE_TOPOLOGY_ONLY AND CUCASCADE_BUILD_CUDF)
  add_subdirectory(src/cudf)
endif()
if(CUCASCADE_BUILD_IO)
  add_subdirectory(src/exec)
  add_subdirectory(src/io)
endif()

# Common usage requirements shared by the object library and installable targets
set(CUCASCADE_PUBLIC_INCLUDE_DIRS
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

if(NOT CUCASCADE_TOPOLOGY_ONLY)
  set(CUCASCADE_PUBLIC_LINK_LIBS rmm::rmm CUDA::cudart_static CUDA::nvtx3
                                 Threads::Threads)

  # Set include directories for the object library
  target_include_directories(cucascade_objects
                             PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
  target_compile_definitions(cucascade_objects
                             PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})

  # Link dependencies to object library
  target_link_libraries(cucascade_objects PUBLIC ${CUCASCADE_PUBLIC_LINK_LIBS})

  # cxx_std_20 is PUBLIC so consumers know they need C++20 to use our headers.
  # cuda_std_20 is kept separate and applied PRIVATE to cucascade_objects to
  # avoid propagating it to consumers that have no CUDA compiler requirement.
  target_compile_features(cucascade_objects PUBLIC cxx_std_20)
  target_compile_features(cucascade_objects PRIVATE cuda_std_20)

  set_target_properties(
    cucascade_objects PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE
                                                    ON)
endif()

if(NOT CUCASCADE_TOPOLOGY_ONLY AND CUCASCADE_BUILD_CUDF)
  # The cudf object library inherits the core usage requirements (include dirs,
  # rmm/cuda, C++20, NVTX) by linking the core object library, and adds cudf.
  target_link_libraries(cucascade_cudf_objects PUBLIC cucascade_objects
                                                      cudf::cudf)
  target_include_directories(cucascade_cudf_objects
                             PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
  target_compile_definitions(cucascade_cudf_objects
                             PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
  target_compile_features(cucascade_cudf_objects PUBLIC cxx_std_20)
  target_compile_features(cucascade_cudf_objects PRIVATE cuda_std_20)

  set_target_properties(
    cucascade_cudf_objects PROPERTIES CXX_EXTENSIONS OFF
                                      POSITION_INDEPENDENT_CODE ON)

  # The cudf_datasource adapter (src/cudf/datasource.cpp) compiles against the
  # io core's headers, which need the io usage requirements (concurrentqueue
  # include dir, uring types, ...).
  if(CUCASCADE_BUILD_IO)
    target_link_libraries(cucascade_cudf_objects PUBLIC cucascade_io_objects)
  endif()
endif()

if(CUCASCADE_BUILD_IO)
  # Link libraries shared by the io object library and the installable io
  # targets. PkgConfig::* imported targets are reconstructed on the consumer
  # side by cuCascadeConfig.cmake (same names).
  set(CUCASCADE_IO_LINK_LIBS PkgConfig::LIBURING OpenSSL::SSL OpenSSL::Crypto)

  target_link_libraries(
    cucascade_io_objects PUBLIC cucascade_objects ${CUCASCADE_IO_LINK_LIBS}
                                cucascade_io_thirdparty)
  target_include_directories(cucascade_io_objects
                             PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
  target_compile_definitions(cucascade_io_objects
                             PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
  target_compile_features(cucascade_io_objects PUBLIC cxx_std_20)
  target_compile_features(cucascade_io_objects PRIVATE cuda_std_20)

  set_target_properties(
    cucascade_io_objects PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE
                                                       ON)
endif()

target_include_directories(cucascade_topology_discovery_objects
                           PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
target_compile_definitions(cucascade_topology_discovery_objects
                           PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
target_link_libraries(cucascade_topology_discovery_objects
                      PUBLIC CUDA::nvml_static CUDA::nvtx3 ${CMAKE_DL_LIBS})
# CUDA::nvtx3 only covers the toolkit include directory. Split toolkits (e.g.
# conda) install the NVTX headers elsewhere.
find_path(CUCASCADE_NVTX3_INCLUDE_DIR nvtx3/nvtx3.hpp
          HINTS ${CUDAToolkit_INCLUDE_DIRS})
if(CUCASCADE_NVTX3_INCLUDE_DIR)
  target_include_directories(cucascade_topology_discovery_objects SYSTEM
                             PRIVATE "${CUCASCADE_NVTX3_INCLUDE_DIR}")
endif()
target_compile_features(cucascade_topology_discovery_objects PUBLIC cxx_std_20)
target_compile_features(cucascade_topology_discovery_objects
                        PRIVATE cuda_std_20)
set_target_properties(
  cucascade_topology_discovery_objects PROPERTIES CXX_EXTENSIONS OFF
                                                  POSITION_INDEPENDENT_CODE ON)

# =============================================================================
# Static library
# =============================================================================
if(CUCASCADE_BUILD_STATIC_LIBS)
  add_library(cucascade_topology_discovery_static STATIC
              $<TARGET_OBJECTS:cucascade_topology_discovery_objects>)
  add_library(cuCascade::cucascade_topology_discovery_static ALIAS
              cucascade_topology_discovery_static)

  target_link_libraries(cucascade_topology_discovery_static
                        PRIVATE CUDA::nvml_static CUDA::nvtx3 ${CMAKE_DL_LIBS})
  target_include_directories(cucascade_topology_discovery_static
                             PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
  target_compile_definitions(cucascade_topology_discovery_static
                             PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
  target_compile_features(cucascade_topology_discovery_static PUBLIC cxx_std_20)
  # Work around a bug in libnvidia-ml.so - it attempts to call back into the
  # stub library (https://nvbugspro.nvidia.com/bug/6174166)
  target_link_options(cucascade_topology_discovery_static INTERFACE
                      "LINKER:--exclude-libs,libnvidia-ml")

  set_target_properties(
    cucascade_topology_discovery_static
    PROPERTIES OUTPUT_NAME cucascade_topology_discovery
               EXPORT_NAME cucascade_topology_discovery_static)

  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    add_library(cucascade_static STATIC $<TARGET_OBJECTS:cucascade_objects>)
    add_library(cuCascade::cucascade_static ALIAS cucascade_static)

    target_include_directories(cucascade_static
                               PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
    target_compile_definitions(cucascade_static
                               PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
    target_link_libraries(
      cucascade_static PUBLIC ${CUCASCADE_PUBLIC_LINK_LIBS}
                              cucascade_topology_discovery_static)
    target_compile_features(cucascade_static PUBLIC cxx_std_20)

    set_target_properties(
      cucascade_static PROPERTIES OUTPUT_NAME cucascade EXPORT_NAME
                                                        cucascade_static)

    if(CUCASCADE_BUILD_CUDF)
      add_library(cucascade_cudf_static STATIC
                  $<TARGET_OBJECTS:cucascade_cudf_objects>)
      add_library(cuCascade::cucascade_cudf_static ALIAS cucascade_cudf_static)

      target_include_directories(cucascade_cudf_static
                                 PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
      target_compile_definitions(cucascade_cudf_static
                                 PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
      target_link_libraries(cucascade_cudf_static PUBLIC cudf::cudf
                                                         cucascade_static)
      if(CUCASCADE_BUILD_IO)
        # The cudf_datasource adapter references io-core symbols.
        target_link_libraries(cucascade_cudf_static PUBLIC cucascade_io_static)
      endif()
      target_compile_features(cucascade_cudf_static PUBLIC cxx_std_20)

      set_target_properties(
        cucascade_cudf_static PROPERTIES OUTPUT_NAME cucascade_cudf
                                         EXPORT_NAME cucascade_cudf_static)
    endif()

    if(CUCASCADE_BUILD_IO)
      add_library(cucascade_io_static STATIC
                  $<TARGET_OBJECTS:cucascade_io_objects>)
      add_library(cuCascade::cucascade_io_static ALIAS cucascade_io_static)

      target_include_directories(cucascade_io_static
                                 PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
      target_compile_definitions(cucascade_io_static
                                 PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
      target_link_libraries(
        cucascade_io_static PUBLIC ${CUCASCADE_IO_LINK_LIBS} cucascade_static
                                   cucascade_io_thirdparty)
      target_compile_features(cucascade_io_static PUBLIC cxx_std_20)

      set_target_properties(
        cucascade_io_static PROPERTIES OUTPUT_NAME cucascade_io
                                       EXPORT_NAME cucascade_io_static)
    endif()
  endif()
endif()

# =============================================================================
# Shared library
# =============================================================================
if(CUCASCADE_BUILD_SHARED_LIBS)
  add_library(cucascade_topology_discovery_shared SHARED
              $<TARGET_OBJECTS:cucascade_topology_discovery_objects>)
  add_library(cuCascade::cucascade_topology_discovery_shared ALIAS
              cucascade_topology_discovery_shared)

  target_link_libraries(cucascade_topology_discovery_shared
                        PRIVATE CUDA::nvml_static CUDA::nvtx3 ${CMAKE_DL_LIBS})
  target_include_directories(cucascade_topology_discovery_shared
                             PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
  target_compile_definitions(cucascade_topology_discovery_shared
                             PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
  target_compile_features(cucascade_topology_discovery_shared PUBLIC cxx_std_20)
  # Work around a bug in libnvidia-ml.so - it attempts to call back into the
  # stub library (https://nvbugspro.nvidia.com/bug/6174166)
  target_link_options(cucascade_topology_discovery_shared PRIVATE
                      "LINKER:--exclude-libs,libnvidia-ml")

  set_target_properties(cucascade_topology_discovery_shared
                        PROPERTIES OUTPUT_NAME cucascade_topology_discovery)

  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    add_library(cucascade_shared SHARED $<TARGET_OBJECTS:cucascade_objects>)
    add_library(cuCascade::cucascade_shared ALIAS cucascade_shared)

    target_include_directories(cucascade_shared
                               PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
    target_compile_definitions(cucascade_shared
                               PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
    target_link_libraries(
      cucascade_shared PUBLIC ${CUCASCADE_PUBLIC_LINK_LIBS}
                              cucascade_topology_discovery_shared)
    target_compile_features(cucascade_shared PUBLIC cxx_std_20)

    set_target_properties(cucascade_shared PROPERTIES OUTPUT_NAME cucascade)

    if(CUCASCADE_BUILD_CUDF)
      add_library(cucascade_cudf_shared SHARED
                  $<TARGET_OBJECTS:cucascade_cudf_objects>)
      add_library(cuCascade::cucascade_cudf_shared ALIAS cucascade_cudf_shared)

      target_include_directories(cucascade_cudf_shared
                                 PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
      target_compile_definitions(cucascade_cudf_shared
                                 PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
      target_link_libraries(cucascade_cudf_shared PUBLIC cudf::cudf
                                                         cucascade_shared)
      if(CUCASCADE_BUILD_IO)
        # The cudf_datasource adapter references io-core symbols.
        target_link_libraries(cucascade_cudf_shared PUBLIC cucascade_io_shared)
      endif()
      target_compile_features(cucascade_cudf_shared PUBLIC cxx_std_20)

      set_target_properties(cucascade_cudf_shared PROPERTIES OUTPUT_NAME
                                                             cucascade_cudf)
    endif()

    if(CUCASCADE_BUILD_IO)
      add_library(cucascade_io_shared SHARED
                  $<TARGET_OBJECTS:cucascade_io_objects>)
      add_library(cuCascade::cucascade_io_shared ALIAS cucascade_io_shared)

      target_include_directories(cucascade_io_shared
                                 PUBLIC ${CUCASCADE_PUBLIC_INCLUDE_DIRS})
      target_compile_definitions(cucascade_io_shared
                                 PUBLIC ${CUCASCADE_PUBLIC_COMPILE_DEFS})
      target_link_libraries(
        cucascade_io_shared PUBLIC ${CUCASCADE_IO_LINK_LIBS} cucascade_shared
                                   cucascade_io_thirdparty)
      target_compile_features(cucascade_io_shared PUBLIC cxx_std_20)

      set_target_properties(cucascade_io_shared PROPERTIES OUTPUT_NAME
                                                           cucascade_io)
    endif()
  endif()
endif()

# =============================================================================
# Default target alias (prefer shared if available, else static)
# =============================================================================
if(CUCASCADE_BUILD_SHARED_LIBS)
  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    add_library(cuCascade::cucascade ALIAS cucascade_shared)
    # For backwards compatibility, also create 'cucascade' as an alias
    add_library(cucascade ALIAS cucascade_shared)
    if(CUCASCADE_BUILD_CUDF)
      add_library(cuCascade::cucascade_cudf ALIAS cucascade_cudf_shared)
      add_library(cucascade_cudf ALIAS cucascade_cudf_shared)
    endif()
    if(CUCASCADE_BUILD_IO)
      add_library(cuCascade::cucascade_io ALIAS cucascade_io_shared)
      add_library(cucascade_io ALIAS cucascade_io_shared)
    endif()
  endif()
  add_library(cuCascade::cucascade_topology_discovery ALIAS
              cucascade_topology_discovery_shared)
  add_library(cucascade_topology_discovery ALIAS
              cucascade_topology_discovery_shared)
elseif(CUCASCADE_BUILD_STATIC_LIBS)
  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    add_library(cuCascade::cucascade ALIAS cucascade_static)
    add_library(cucascade ALIAS cucascade_static)
    if(CUCASCADE_BUILD_CUDF)
      add_library(cuCascade::cucascade_cudf ALIAS cucascade_cudf_static)
      add_library(cucascade_cudf ALIAS cucascade_cudf_static)
    endif()
    if(CUCASCADE_BUILD_IO)
      add_library(cuCascade::cucascade_io ALIAS cucascade_io_static)
      add_library(cucascade_io ALIAS cucascade_io_static)
    endif()
  endif()
  add_library(cuCascade::cucascade_topology_discovery ALIAS
              cucascade_topology_discovery_static)
  add_library(cucascade_topology_discovery ALIAS
              cucascade_topology_discovery_static)
endif()

# =============================================================================
# Standalone GDS diagnostics (no cuDF or benchmark-framework dependency)
# =============================================================================
if(CUCASCADE_BUILD_IO AND CUCASCADE_CUFILE_INCLUDE_DIR)
  # Reuse the loader without pulling in the reactor or the core's dependencies.
  add_executable(
    cucascade_cufile_async_qd EXCLUDE_FROM_ALL
    tools/gds/cufile_async_qd.cpp src/io/cufile/cufile_api.cpp
    src/log/logging.cpp)
  target_include_directories(
    cucascade_cufile_async_qd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                      ${CUCASCADE_CUFILE_INCLUDE_DIR})
  target_link_libraries(cucascade_cufile_async_qd
                        PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_features(cucascade_cufile_async_qd PRIVATE cxx_std_20)
  target_compile_options(cucascade_cufile_async_qd
                         PRIVATE ${CUCASCADE_CXX_WARNING_FLAGS})
  set_target_properties(cucascade_cufile_async_qd PROPERTIES CXX_EXTENSIONS OFF)
endif()

# =============================================================================
# Installation
# =============================================================================
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Install headers Without the legacy I/O, the headers of the classes it
# implements are not installed: nothing defines them.
set(CUCASCADE_LEGACY_IO_HEADER_EXCLUDES)
if(NOT CUCASCADE_BUILD_LEGACY_IO)
  foreach(
    _legacy_header
    cucascade/io/io_context.hpp
    cucascade/io/templated_ioctx.hpp
    cucascade/io/datasource.hpp
    cucascade/io/datasource_factory.hpp
    cucascade/io/io_execution.hpp
    cucascade/io/rest/rest_ioctx.hpp
    cucascade/io/rest/rest_reactor.hpp
    cucascade/io/uring/uring_ioctx.hpp
    cucascade/io/uring/uring_reactor.hpp
    cucascade/io/uring/exec_context.hpp
    cucascade/io/cufile/cufile_ioctx.hpp
    cucascade/io/cufile/cufile_reactor.hpp
    cucascade/io/s3rdma
    cucascade/io/execution/managed_ioctx.hpp
    cucascade/io/execution/lane_context.hpp)
    list(APPEND CUCASCADE_LEGACY_IO_HEADER_EXCLUDES PATTERN "${_legacy_header}"
         EXCLUDE)
  endforeach()
endif()

if(CUCASCADE_TOPOLOGY_ONLY)
  # topology_discovery.hpp includes net_topology.hpp (NIC discovery) and
  # gds_topology.hpp (GPUDirect Storage setup), both built into this library, so
  # they are part of the installed API.
  install(
    FILES include/cucascade/memory/topology_discovery.hpp
          include/cucascade/memory/gds_topology.hpp
          include/cucascade/memory/net_topology.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cucascade/memory)
  install(FILES include/cucascade/nvtx.hpp
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cucascade)
  # Topology discovery logs through the sink, so a topology-only consumer must
  # be able to install one.
  install(FILES include/cucascade/log/logging.hpp
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/cucascade/log)
elseif(CUCASCADE_BUILD_CUDF)
  install(
    DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING
    PATTERN "*.hpp"
    PATTERN "*.h")
else()
  # cudf disabled: install all headers except the cudf-coupled subtree, which is
  # unusable without the cucascade-cudf library and its libcudf dependency.
  install(
    DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING
    PATTERN "*.hpp"
    PATTERN "*.h"
    PATTERN "cucascade/cudf" EXCLUDE ${CUCASCADE_LEGACY_IO_HEADER_EXCLUDES})
endif()

# Collect targets to install
set(CUCASCADE_INSTALL_TARGETS)
if(CUCASCADE_BUILD_STATIC_LIBS)
  list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_topology_discovery_static)
  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_static)
    if(CUCASCADE_BUILD_CUDF)
      list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_cudf_static)
    endif()
    if(CUCASCADE_BUILD_IO)
      list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_io_static)
    endif()
  endif()
endif()
if(CUCASCADE_BUILD_SHARED_LIBS)
  list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_topology_discovery_shared)
  if(NOT CUCASCADE_TOPOLOGY_ONLY)
    list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_shared)
    if(CUCASCADE_BUILD_CUDF)
      list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_cudf_shared)
    endif()
    if(CUCASCADE_BUILD_IO)
      list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_io_shared)
    endif()
  endif()
endif()

# The io libraries link the cucascade_io_thirdparty INTERFACE target PUBLIC, so
# it must join the export set. Its build-tree-only include dirs / link libs are
# stripped on export (they are wrapped in $<BUILD_INTERFACE:...>); only the
# moodycamel-namespace / invocable-backend compile definitions carry over.
if(CUCASCADE_BUILD_IO AND NOT CUCASCADE_TOPOLOGY_ONLY)
  list(APPEND CUCASCADE_INSTALL_TARGETS cucascade_io_thirdparty)
endif()

# Install library targets
install(
  TARGETS ${CUCASCADE_INSTALL_TARGETS}
  EXPORT cuCascadeTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Install export targets
install(
  EXPORT cuCascadeTargets
  FILE cuCascadeTargets.cmake
  NAMESPACE cuCascade::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuCascade)

# Generate package config file
if(CUCASCADE_TOPOLOGY_ONLY)
  set(CUCASCADE_CONFIG_TEMPLATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cuCascadeTopologyOnlyConfig.cmake.in)
else()
  set(CUCASCADE_CONFIG_TEMPLATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cuCascadeConfig.cmake.in)
endif()

configure_package_config_file(
  ${CUCASCADE_CONFIG_TEMPLATE} ${CMAKE_CURRENT_BINARY_DIR}/cuCascadeConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuCascade)

# Generate version file
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/cuCascadeConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)

# Install config files
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cuCascadeConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/cuCascadeConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cuCascade)

# =============================================================================
# Tests
# =============================================================================
if(CUCASCADE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

# =============================================================================
# Benchmarks
# =============================================================================
if(CUCASCADE_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()
