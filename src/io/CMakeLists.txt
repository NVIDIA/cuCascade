# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

target_sources(
  cucascade_io_objects
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/uri_parser.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/reactor_affinity.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/object_identity.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/detail/local_descriptor.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/driver/io_uring_driver.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/driver/rest_driver.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/driver/thread_options.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/file/driver_sets.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/file/io_context.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/file/io_executor.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/file/staging.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/config.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/object_store_lister.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/reactor_placement.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/shared_services.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/staging_arena.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/multipart.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/multipart_etag.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/sigv4.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/sigv4_authorizer.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/rest/s3/list_parser.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/types.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/metadata_store.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cache/fs_cache.cpp)

# The legacy I/O: io contexts, reactors, the datasource and the leased execution
# contract.  The drivers and the io_executor do not use it.
if(CUCASCADE_BUILD_LEGACY_IO)
  target_sources(
    cucascade_io_objects
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/io_context.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/datasource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/datasource_factory.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/execution/cuda_copy_engine.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/execution/lane_exec_context.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/execution/managed_ioctx.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/rest/rest_ioctx.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/rest/rest_reactor.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/rest/rest_reactor_write.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/rest/write/upload.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/s3rdma/s3rdma_ioctx.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/uring/uring_exec_context.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/uring/uring_ioctx.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/uring/uring_reactor.cpp)
endif()

# Modules of the io_uring REST transport.  Each fragment adds its own sources to
# cucascade_io_objects.
target_sources(cucascade_io_objects
               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/rest/errc.cpp)
include(${CMAKE_CURRENT_SOURCE_DIR}/tls/sources.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/rest/http/sources.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/rest/net/sources.cmake)

# Sources include src-private headers (io/detail/..., the transport modules'
# headers) from src/.
target_include_directories(cucascade_io_objects
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)

# The cuFile / GDS reactor loads libcufile at run time; building it needs only
# cufile.h (see CUCASCADE_CUFILE_INCLUDE_DIR in the top-level CMakeLists.txt).
if(CUCASCADE_CUFILE_INCLUDE_DIR)
  target_sources(
    cucascade_io_objects
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_api.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/driver/cufile_driver.cpp)
  if(CUCASCADE_BUILD_LEGACY_IO)
    target_sources(
      cucascade_io_objects
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_ioctx.cpp
              ${CMAKE_CURRENT_SOURCE_DIR}/cufile/cufile_reactor.cpp)
  endif()
endif()
