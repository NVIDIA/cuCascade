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

# Fetch Google Benchmark
include(FetchContent)
FetchContent_Declare(
  benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.8.3
  GIT_SHALLOW TRUE)

# Configure benchmark options
set(BENCHMARK_ENABLE_TESTING
    OFF
    CACHE BOOL "Disable benchmark tests" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS
    OFF
    CACHE BOOL "Disable gtest tests" FORCE)
set(BENCHMARK_ENABLE_INSTALL
    OFF
    CACHE BOOL "Disable install" FORCE)

FetchContent_MakeAvailable(benchmark)

# Pinned host allocator benchmarks (throughput/latency, peak memory,
# fragmentation). They need only the core library, so they are declared before
# the cudf early return below. Run them through
# scripts/run_pinned_allocator_benchmarks.py.
add_executable(cucascade_pinned_allocator_benchmarks
               ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_pinned_host_allocators.cpp)

target_include_directories(cucascade_pinned_allocator_benchmarks
                           PRIVATE ${benchmark_SOURCE_DIR}/include)

target_compile_options(
  cucascade_pinned_allocator_benchmarks
  PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
    ${CUCASCADE_CUDA_WARNING_FLAGS})

target_link_libraries(
  cucascade_pinned_allocator_benchmarks
  PRIVATE cucascade benchmark::benchmark CUDA::cudart_static ${CMAKE_DL_LIBS})

# fixed_size_host_memory_resource benchmarks (throughput/latency, growth under
# load, slab sparsity), through its public API only. Core library only. Run them
# through scripts/run_fixed_size_benchmarks.py.
add_executable(
  cucascade_fixed_size_benchmarks
  ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_fixed_size_host_memory_resource.cpp)

target_include_directories(cucascade_fixed_size_benchmarks
                           PRIVATE ${benchmark_SOURCE_DIR}/include)

target_compile_options(
  cucascade_fixed_size_benchmarks
  PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
    ${CUCASCADE_CUDA_WARNING_FLAGS})

target_link_libraries(
  cucascade_fixed_size_benchmarks PRIVATE cucascade benchmark::benchmark
                                          CUDA::cudart_static)

# Staging of the REST reactors' device reads: the per-worker staging_arena
# against per-GET allocation from fixed_size_host_memory_resource. It includes a
# src-private header of the io library; no GPU and no cudf.
if(CUCASCADE_BUILD_IO)
  add_executable(cucascade_staging_arena_benchmarks
                 ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_rest_staging_arena.cpp)

  target_include_directories(
    cucascade_staging_arena_benchmarks PRIVATE ${benchmark_SOURCE_DIR}/include
                                               ${PROJECT_SOURCE_DIR}/src)

  target_compile_options(
    cucascade_staging_arena_benchmarks
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(
    cucascade_staging_arena_benchmarks
    PRIVATE cucascade_io benchmark::benchmark CUDA::cudart_static)
endif()

# The benchmarks exercise the cudf-backed representation converters, so they
# require the cucascade-cudf library. Skip them when it is not built.
if(NOT CUCASCADE_BUILD_CUDF)
  message(
    STATUS
      "cuCascade benchmarks require CUCASCADE_BUILD_CUDF=ON (cudf-backed converters); skipping"
  )
  return()
endif()

# Collect all benchmark sources
set(BENCHMARK_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_representation_converter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_disk_converter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_gpu_to_gpu_converter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_pinned_host_pool.cpp)

# Create benchmark executable
add_executable(cucascade_benchmarks ${BENCHMARK_SOURCES})

# Set include directories
target_include_directories(
  cucascade_benchmarks
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../test
          ${benchmark_SOURCE_DIR}/include)

# Apply warning flags to benchmark executable. Suppress -Wnull-dereference:
# triggered by RAPIDS/CCCL system headers
# (cuda/__utility/__basic_any/basic_any_value.h, virtcall.h) which we cannot
# fix.
target_compile_options(
  cucascade_benchmarks
  PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
    ${CUCASCADE_CUDA_WARNING_FLAGS})

# Link dependencies
target_link_libraries(
  cucascade_benchmarks
  PRIVATE cucascade_cudf benchmark::benchmark benchmark::benchmark_main
          CUDA::cudart_static cudf::cudftest_default_stream)

# Add custom target to run benchmarks
add_custom_target(
  run_benchmarks
  COMMAND cucascade_benchmarks
  DEPENDS cucascade_benchmarks
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "Running cuCascade benchmarks")

# =============================================================================
# Standalone parquet read benchmark (CLI, not Google Benchmark): cudf's default
# datasource vs the cucascade-io uring datasource. Requires the io library.
# =============================================================================
if(CUCASCADE_BUILD_IO)
  add_executable(cucascade_parquet_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/parquet_benchmark.cpp)

  target_compile_options(
    cucascade_parquet_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(cucascade_parquet_benchmark
                        PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static)

  # Range-read I/O benchmark: isolates raw column-chunk range reads (io_context
  # vector-io vs cudf datasource) into host/device, without parquet decode.
  add_executable(cucascade_parquet_io_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/parquet_io_benchmark.cpp)

  target_compile_options(
    cucascade_parquet_io_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(cucascade_parquet_io_benchmark
                        PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static)

  # TPC-H column scans from S3 into GPU memory through the REST drivers and
  # their device planners (src-private headers), decoded with cuDF's hybrid scan
  # reader. CLI; needs AWS credentials and a bucket at run time only.
  add_executable(cucascade_tpch_s3_scan_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/tpch_s3_scan_benchmark.cpp)

  target_include_directories(cucascade_tpch_s3_scan_benchmark
                             PRIVATE ${PROJECT_SOURCE_DIR}/src)

  target_compile_options(
    cucascade_tpch_s3_scan_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(cucascade_tpch_s3_scan_benchmark
                        PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static)

  # TPC-H scans from S3 through the io_executor, as Sirius's driver path runs
  # them: per-GPU task threads with driver sets of their own, the pinned cache
  # and its read-ahead. Shares tpch_s3_common.hpp with the scan.
  add_executable(cucascade_tpch_io_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/tpch_io_benchmark.cpp)

  target_include_directories(cucascade_tpch_io_benchmark
                             PRIVATE ${PROJECT_SOURCE_DIR}/src)

  target_compile_options(
    cucascade_tpch_io_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(cucascade_tpch_io_benchmark
                        PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static)

  # The same TPC-H scans through one REST driver alone (host reads, device reads
  # through a device planner and its staging arena, or those decoded).
  add_executable(cucascade_tpch_single_io_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/tpch_single_io_benchmark.cpp)

  target_include_directories(cucascade_tpch_single_io_benchmark
                             PRIVATE ${PROJECT_SOURCE_DIR}/src)

  target_compile_options(
    cucascade_tpch_single_io_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(cucascade_tpch_single_io_benchmark
                        PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static)

  # Spills of GPU tables to S3: fills the GPUs with decoded TPC-H tables,
  # converts them to host tables and writes them with the REST writers. Shares
  # tpch_s3_common.hpp with the scan.
  add_executable(cucascade_tpch_s3_spill_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/tpch_s3_spill_benchmark.cpp)

  target_include_directories(cucascade_tpch_s3_spill_benchmark
                             PRIVATE ${PROJECT_SOURCE_DIR}/src)

  target_compile_options(
    cucascade_tpch_s3_spill_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(
    cucascade_tpch_s3_spill_benchmark
    PRIVATE cucascade_cudf cucascade_io CUDA::cudart_static OpenSSL::Crypto)

  # Resident-cache device reads of a parquet-style range scatter: the
  # fs_cache::device_read_ranges_async lookup path against batching the copies
  # straight from the advised chunks.  Real io_uring context, real cache.
  add_executable(cucascade_fs_cache_device_read_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_fs_cache_device_read.cpp)

  target_include_directories(
    cucascade_fs_cache_device_read_benchmark
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test ${benchmark_SOURCE_DIR}/include)

  target_compile_options(
    cucascade_fs_cache_device_read_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(
    cucascade_fs_cache_device_read_benchmark
    PRIVATE cucascade_cudf cucascade_io benchmark::benchmark
            benchmark::benchmark_main CUDA::cudart_static)
endif()

# =============================================================================
# S3 parquet benchmark (CLI): cucascade-io REST datasource (AWS-SDK presigned
# URLs). Opt-in via CUCASCADE_BUILD_S3_BENCHMARK so aws-sdk-cpp never becomes a
# dependency of cuCascade itself (use the `s3-bench` pixi environment, which
# provides it).
# =============================================================================
if(CUCASCADE_BUILD_S3_BENCHMARK)
  find_package(AWSSDK REQUIRED COMPONENTS s3)

  add_executable(cucascade_s3_parquet_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/s3_parquet_benchmark.cpp)

  target_compile_options(
    cucascade_s3_parquet_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(
    cucascade_s3_parquet_benchmark
    PRIVATE cucascade_cudf cucascade_io ${AWSSDK_LINK_LIBRARIES}
            CUDA::cudart_static)

  # S3 range-read I/O benchmark: raw column-chunk range reads (rest vector-io /
  # host->device) into host/device, without parquet decode.
  add_executable(cucascade_s3_parquet_io_benchmark
                 ${CMAKE_CURRENT_SOURCE_DIR}/parquet_s3_io_benchmark.cpp)

  target_compile_options(
    cucascade_s3_parquet_io_benchmark
    PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${CUCASCADE_CXX_WARNING_FLAGS};-Wno-null-dereference>
      ${CUCASCADE_CUDA_WARNING_FLAGS})

  target_link_libraries(
    cucascade_s3_parquet_io_benchmark
    PRIVATE cucascade_cudf cucascade_io ${AWSSDK_LINK_LIBRARIES}
            CUDA::cudart_static)
endif()
