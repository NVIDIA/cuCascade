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

if(TARGET cucascade_objects)
  target_sources(
    cucascade_objects
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/common.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/disk_access_limiter.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/fixed_size_host_memory_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/memory_reservation.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/memory_reservation_manager.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/memory_space.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/notification_channel.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/null_device_memory_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/numa_pinned_host_tcache_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/numa_region_pinned_host_allocator.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/oom_handling_policy.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/pinned_host_mempool_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/pinned_host_pool_memory_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/pinned_host_tcache_heap.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/pinned_host_tcache_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/reservation_aware_resource_adaptor.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/remote_uri.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/reservation_manager_configurator.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/small_pinned_host_memory_resource.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/stream_pool.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/thread_numa.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/error.cpp)
endif()
target_sources(
  cucascade_topology_discovery_objects
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/topology_discovery.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/gds_discovery.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/net_topology.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cpu_constraints.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/path_storage_discovery.cpp)
