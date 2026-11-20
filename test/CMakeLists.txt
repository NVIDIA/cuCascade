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

# Fetch Catch2 for testing
include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.8.1
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(Catch2)

if(NOT CUCASCADE_TOPOLOGY_ONLY)
  # Core (cudf-free) test executable - links only the cudf-free cucascade core.
  add_executable(
    cucascade_tests
    # Memory tests
    memory/test_fixed_size_host_memory_resource.cpp
    memory/test_numa_affinity.cpp
    memory/test_memory_reservation_manager.cpp
    memory/test_pool_peer_access.cpp
    memory/test_pool_peer_access_regression.cpp
    memory/test_reservation_aware_resource_adaptor.cpp
    memory/test_reservation_manager_configurator.cpp
    memory/test_small_pinned_host_memory_resource.cpp
    memory/test_gpu_kernels.cu
    # Data tests
    data/test_data_repository.cpp
    data/test_data_repository_manager.cpp
    data/test_disk_memory_space.cpp
    # Logging tests
    log/test_logging.cpp
    log/test_logging_pruned.cpp
    log/test_logging_pruned_all.cpp
    # Utils
    # Replaces the global operator new for the whole test binary
    utils/allocation_counter.cpp
    # Main test runner
    unittest.cpp)
  set_target_properties(cucascade_tests PROPERTIES CUDA_STANDARD 20
                                                   CUDA_STANDARD_REQUIRED ON)

  # Negative compile test: a call site pruned by CUCASCADE_MIN_LOG_LEVEL must
  # still have its format string checked. The object target is excluded from the
  # default build and the test passes only when its compilation fails on the
  # format string.
  add_library(cucascade_log_pruned_ill_formed OBJECT EXCLUDE_FROM_ALL
                                                     log/pruned_ill_formed.cpp)
  target_link_libraries(cucascade_log_pruned_ill_formed PRIVATE cucascade)
  add_test(NAME cucascade_log_pruned_site_checks_format
           COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target
                   cucascade_log_pruned_ill_formed)
  set_tests_properties(
    cucascade_log_pruned_site_checks_format
    PROPERTIES PASS_REGULAR_EXPRESSION
               "basic_format_string.*is not a constant expression")

  # Set include directories
  target_include_directories(
    cucascade_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/utils
            ${PROJECT_SOURCE_DIR}/src)

  # Link dependencies
  target_link_libraries(cucascade_tests PRIVATE cucascade Catch2::Catch2
                                                CUDA::cudart_static)

  # Register tests with CTest
  add_test(NAME cucascade_tests COMMAND cucascade_tests)
endif()

if(NOT CUCASCADE_TOPOLOGY_ONLY AND CUCASCADE_BUILD_IO)
  # IO test executable - links the cudf-free cucascade-io datasource layer.
  add_executable(
    cucascade_io_tests
    exec/test_thread_util.cpp
    io/test_datasource_registry.cpp
    io/test_dispatch_failure_hook.cpp
    io/test_io_utils.cpp
    io/test_object_identity.cpp
    io/test_semi_future_callback.cpp
    io/test_null_stream_ptds.cpp
    io/test_templated_ioctx.cpp
    io/test_thread_pool_construction.cpp
    io/test_tiered_queue.cpp
    io/test_uri_parser.cpp
    io/cufile/transport_simulator.cpp
    io/cufile/transport_simulator_kernels.cu
    io/cufile/test_transport_simulator.cpp
    io/cache/test_buffer_pool.cpp
    io/cache/test_chunk_state.cpp
    io/cache/test_metadata_store.cpp
    io/cache/test_stage_machines.cpp
    io/rest/test_object_store_lister.cpp
    io/rest/test_rest_cache_identity.cpp
    io/rest/test_rest_footer_resolve.cpp
    io/rest/test_rest_https.cpp
    io/rest/test_rest_pool_parity.cpp
    io/rest/test_rest_pool_plan.cpp
    io/rest/test_rest_read_robustness.cpp
    io/rest/test_rest_validation_tag.cpp
    io/rest/test_rest_write_unimplemented.cpp
    io/rest/test_shared_byte_span.cpp
    io/rest/s3/test_sigv4.cpp
    io/rest/s3/test_sigv4_authorizer.cpp
    io/rest/s3/test_static_credentials.cpp
    io/rest/net/test_net_dns.cpp
    io/rest/net/test_net_transport.cpp
    io/uring/test_uring_readv.cpp
    io/uring/test_uring_write.cpp
    # Utils
    # Replaces the global operator new for the whole test binary
    utils/allocation_counter.cpp
    # Main test runner
    unittest.cpp)

  target_sources(
    cucascade_io_tests
    PRIVATE io/rest/test_rest_reactor.cpp io/rest/test_rest_ioctx_contracts.cpp
            io/test_io_request.cpp io/test_range_plan.cpp)
  # A PTDS-built caller must still get legacy null-stream I/O ordering.
  set_source_files_properties(
    io/test_null_stream_ptds.cpp PROPERTIES COMPILE_DEFINITIONS
                                            CUDA_API_PER_THREAD_DEFAULT_STREAM)
  # Tests of the io_uring REST transport modules.
  include(${CMAKE_CURRENT_SOURCE_DIR}/io/tls/tests.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/io/rest/http/tests.cmake)
  # Tests of src-private helpers (io/detail/..., the transport modules) include
  # them from src/.
  target_include_directories(cucascade_io_tests
                             PRIVATE ${PROJECT_SOURCE_DIR}/src)

  # The cuFile backend exists only when cufile.h was found
  # (CUCASCADE_HAS_CUFILE); see src/io/CMakeLists.txt.  It does not depend on
  # cudf.
  if(CUCASCADE_CUFILE_INCLUDE_DIR)
    target_sources(
      cucascade_io_tests
      PRIVATE io/cufile/test_cufile_platform.cpp
              io/cufile/test_cufile_probe.cpp
              io/cufile/test_cufile_reactor.cpp
              io/cufile/test_cufile_staging.cpp
              io/cufile/test_cufile_tune.cpp
              io/cufile/test_cufile_compare.cpp
              io/cufile/test_cufile_write.cpp
              io/cufile/test_cufile_api_optional.cpp
              io/cufile/test_async_engine_config.cpp
              io/cufile/test_device_arena.cpp
              io/cufile/test_capacity.cpp
              io/cufile/test_runtime_params.cpp
              io/cufile/test_parameters_production.cpp
              io/cufile/test_cufile_abi.cpp
              io/cufile/test_cufile_abi_reference.cpp
              io/cufile/test_fused_read_plan.cpp
              io/cufile/test_fused_pool_plan.cpp
              io/cufile/test_topology.cpp
              io/cufile/test_lustre_layout.cpp
              io/cufile/test_lane_pool.cpp
              io/cufile/test_fused_lanes.cpp
              io/cufile/test_fused_ioctx.cpp
              io/cufile/test_operation.cpp
              io/cufile/test_host_batch.cpp
              io/cufile/test_host_batch_ioctx.cpp
              io/cufile/test_mount_policy.cpp
              io/cufile/test_engine_coalesce.cpp
              io/cufile/test_engine_read.cpp
              io/cufile/test_engine_write.cpp
              io/cufile/test_engine_failure.cpp
              io/cufile/test_engine_sched.cpp
              io/cufile/test_engine_hardening.cpp
              io/cufile/test_phase6_review.cpp
              io/cufile/test_engine_ioctx.cpp)
    set_source_files_properties(
      io/cufile/test_lustre_layout.cpp
      PROPERTIES INCLUDE_DIRECTORIES
                 "${CMAKE_CURRENT_SOURCE_DIR}/io/cufile/lustre_shim")
  endif()

  set_target_properties(cucascade_io_tests PROPERTIES CUDA_STANDARD 20
                                                      CUDA_STANDARD_REQUIRED ON)

  target_include_directories(
    cucascade_io_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/utils
            ${Catch2_SOURCE_DIR}/single_include)

  target_link_libraries(cucascade_io_tests PRIVATE cucascade_io Catch2::Catch2
                                                   CUDA::cudart_static)

  add_test(NAME cucascade_io_tests COMMAND cucascade_io_tests)
endif()

if(NOT CUCASCADE_TOPOLOGY_ONLY AND CUCASCADE_BUILD_CUDF)
  # cudf-coupled test executable - links the cucascade-cudf library.
  add_executable(
    cucascade_cudf_tests
    # Utils
    utils/cudf_test_utils.cpp
    # Data tests (cudf-backed representations / converters / profiler)
    data/test_bandwidth_profiler.cpp
    data/test_data_batch.cpp
    data/test_data_representation.cpp
    data/test_disk_host_converters.cpp
    data/test_disk_io_context.cpp
    data/test_disk_randomized.cpp
    data/test_gpu_disk_converters.cpp
    data/test_representation_converter.cpp
    cudf/test_gpu_to_gpu_converter.cpp
    cudf/test_release_table_stream.cpp
    # Main test runner
    unittest.cpp)

  # The datasource bridge and its cache-level tests exist only in an io build.
  if(CUCASCADE_BUILD_IO)
    target_sources(
      cucascade_cudf_tests
      PRIVATE cudf/test_cache_object_identity.cpp
              cudf/test_rest_datasource_contracts.cpp
              cudf/test_cache_read_arbitration.cpp
              cudf/test_datasource_read_lifetime.cpp
              cudf/test_dispose_eviction.cpp
              cudf/test_explicit_eviction.cpp
              cudf/test_write_cache_invalidation.cpp)
  endif()

  set_target_properties(cucascade_cudf_tests
                        PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)

  # Set include directories
  target_include_directories(
    cucascade_cudf_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/utils)

  # Link dependencies
  target_link_libraries(
    cucascade_cudf_tests
    PRIVATE cucascade_cudf Catch2::Catch2 CUDA::cudart_static
            cudf::cudftest_default_stream)

  # Register tests with CTest
  add_test(NAME cucascade_cudf_tests COMMAND cucascade_cudf_tests)
endif()

# Create topology discovery test executable
add_executable(
  cucascade_topology_discovery_tests
  memory/test_path_storage.cpp memory/test_topology_discovery.cpp
  memory/test_net_topology.cpp memory/test_gds_setup.cpp
  memory/test_cpu_constraints.cpp unittest_topology_discovery.cpp)
set_target_properties(cucascade_topology_discovery_tests
                      PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)

# Set include directories
target_include_directories(
  cucascade_topology_discovery_tests
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
          ${CMAKE_CURRENT_SOURCE_DIR}/utils
          # Tests of src-private helpers (memory/detail/...) include them from
          # src/.
          ${PROJECT_SOURCE_DIR}/src)

# Link dependencies
target_link_libraries(
  cucascade_topology_discovery_tests
  PRIVATE cucascade_topology_discovery Catch2::Catch2 CUDA::cuda_driver
          CUDA::cudart CUDA::nvml_static)

# Register tests with CTest
add_test(NAME cucascade_topology_discovery_tests
         COMMAND cucascade_topology_discovery_tests)

# Exercise runtime CUDA loading in separate processes so each case gets an
# independent loader state and search path.
add_library(cucascade_fake_cuda_driver_available SHARED
            fake_cuda_driver_available.cpp)
target_link_libraries(cucascade_fake_cuda_driver_available
                      PRIVATE CUDA::toolkit)
set_target_properties(
  cucascade_fake_cuda_driver_available
  PROPERTIES OUTPUT_NAME cuda
             SOVERSION 1
             LIBRARY_OUTPUT_DIRECTORY
             "${CMAKE_CURRENT_BINARY_DIR}/fake_cuda_driver/available")

add_library(cucascade_fake_cuda_driver_incomplete SHARED
            fake_cuda_driver_incomplete.cpp)
target_link_libraries(cucascade_fake_cuda_driver_incomplete
                      PRIVATE CUDA::toolkit)
set_target_properties(
  cucascade_fake_cuda_driver_incomplete
  PROPERTIES OUTPUT_NAME cuda
             SOVERSION 1
             LIBRARY_OUTPUT_DIRECTORY
             "${CMAKE_CURRENT_BINARY_DIR}/fake_cuda_driver/incomplete")

add_executable(cucascade_cuda_driver_loading_test cuda_driver_loading_test.cpp)
target_link_libraries(cucascade_cuda_driver_loading_test
                      PRIVATE cucascade_topology_discovery ${CMAKE_DL_LIBS})
# The test interposes dlopen to attribute CUDA driver loads to their caller.
# Export it so every module resolves to the interposer, and compile as PIE so
# the address of a shared-library function is its real definition rather than a
# local PLT stub.
set_target_properties(cucascade_cuda_driver_loading_test
                      PROPERTIES ENABLE_EXPORTS ON POSITION_INDEPENDENT_CODE ON)

function(add_cuda_driver_loading_test test_name fake_driver mode)
  add_test(
    NAME ${test_name}
    COMMAND
      ${CMAKE_COMMAND} -E env --modify
      "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${fake_driver}>"
      $<TARGET_FILE:cucascade_cuda_driver_loading_test> ${mode})
endfunction()

add_cuda_driver_loading_test(cucascade_runtime_attributes_use_available_driver
                             cucascade_fake_cuda_driver_available available)
add_cuda_driver_loading_test(
  cucascade_runtime_attributes_tolerate_missing_symbols
  cucascade_fake_cuda_driver_incomplete unavailable)
# NVML may legitimately load the real CUDA driver during nvmlInit, so passive
# discovery runs against the system loader state and the test checks only loads
# requested by cuCascade itself.
add_test(NAME cucascade_passive_discovery_does_not_load_driver
         COMMAND cucascade_cuda_driver_loading_test passive)
add_cuda_driver_loading_test(cucascade_cuda_driver_loader_has_process_lifetime
                             cucascade_fake_cuda_driver_available shutdown)

# Verify that topology discovery remains loadable on systems without the CUDA
# driver. Shared libraries can be inspected directly. Static libraries need a
# small consumer to force their object files and transitive dependencies into a
# dynamic executable before inspection.
function(add_no_cuda_driver_dependency_test test_name target)
  add_test(
    NAME ${test_name}
    COMMAND
      ${CMAKE_COMMAND} "-DBINARY=$<TARGET_FILE:${target}>"
      "-DREADELF=${CMAKE_READELF}" -P
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_no_cuda_driver_dependency.cmake")
endfunction()

if(CUCASCADE_BUILD_SHARED_LIBS)
  add_no_cuda_driver_dependency_test(
    cucascade_topology_discovery_shared_has_no_cuda_driver_dependency
    cucascade_topology_discovery_shared)
endif()

if(CUCASCADE_BUILD_STATIC_LIBS)
  add_executable(cucascade_topology_discovery_link_probe
                 topology_discovery_link_probe.cpp)
  target_link_libraries(cucascade_topology_discovery_link_probe
                        PRIVATE cucascade_topology_discovery_static)
  add_no_cuda_driver_dependency_test(
    cucascade_topology_discovery_static_has_no_cuda_driver_dependency
    cucascade_topology_discovery_link_probe)
endif()

# Check that the install consumer script refuses work directories that would
# make it delete the wrong tree.
add_test(
  NAME cucascade_install_consumer_refuses_unsafe_paths
  COMMAND
    ${CMAKE_COMMAND}
    "-DRUN_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/install_consumer/run.cmake"
    "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/install_consumer_paths" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_install_consumer_paths.cmake")
