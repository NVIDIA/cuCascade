/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

/**
 * @file numa_test_utils.hpp
 * @brief Asks the Linux kernel about host NUMA nodes and page placement without a libnuma
 *        dependency.
 */

#include "memory/numa_affinity.hpp"

#include <catch2/catch_all.hpp>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace cucascade::test {

namespace detail {

/**
 * @brief Parses a kernel node range list such as `0-1,4` into sorted, unique node ids.
 */
[[nodiscard]] inline std::vector<int> parse_node_list(std::string_view text)
{
  auto const mask = cucascade::memory::detail::kernel_bitmask::parse_list(text);
  if (!mask) { throw std::runtime_error{"invalid NUMA node list: '" + std::string{text} + "'"}; }
  return mask->ids();
}

/**
 * @brief Reads one line from @p path and parses it as a kernel node range list, or returns
 *        @c std::nullopt if @p path cannot be opened.
 */
[[nodiscard]] inline std::optional<std::vector<int>> read_node_list_file(char const* path)
{
  std::ifstream file{path};
  if (!file) { return std::nullopt; }
  std::string line;
  std::getline(file, line);
  return parse_node_list(line);
}

/**
 * @brief Reads `Mems_allowed_list` from `/proc/self/status`, or returns @c std::nullopt if
 *        unavailable.
 */
[[nodiscard]] inline std::optional<std::vector<int>> read_mems_allowed()
{
  std::ifstream status{"/proc/self/status"};
  if (!status) { return std::nullopt; }
  constexpr std::string_view prefix{"Mems_allowed_list:"};
  std::string line;
  while (std::getline(status, line)) {
    std::string_view const view{line};
    if (view.starts_with(prefix)) { return parse_node_list(view.substr(prefix.size())); }
  }
  return std::nullopt;
}

/**
 * @brief Keeps only elements of sorted @p nodes that also appear in sorted @p allowed.
 */
inline void intersect_sorted(std::vector<int>& nodes, std::vector<int> const& allowed)
{
  std::erase_if(nodes, [&allowed](int node) {
    return !std::binary_search(allowed.begin(), allowed.end(), node);
  });
}

}  // namespace detail

/**
 * @brief Returns the ids of the process-usable host NUMA nodes, in increasing order.
 *
 * Identifies hardware host-backing NUMA nodes by intersecting `/sys/devices/system/node/has_memory`
 * with `has_cpu` (excluding CPU-less GPU HBM and CXL device-memory nodes), then intersects with
 * `/proc/self/status`'s `Mems_allowed_list` to respect process `cpuset` memory constraints. A
 * kernel built without NUMA support has no `has_memory` file and counts as the single node 0.
 *
 * @throws std::runtime_error if a present node-list file does not hold a valid range list.
 */
[[nodiscard]] inline std::vector<int> host_numa_nodes()
{
  auto nodes = detail::read_node_list_file("/sys/devices/system/node/has_memory");
  if (!nodes) { return {0}; }
  if (auto const cpu_nodes = detail::read_node_list_file("/sys/devices/system/node/has_cpu")) {
    detail::intersect_sorted(*nodes, *cpu_nodes);
  }
  if (auto const allowed = detail::read_mems_allowed()) {
    detail::intersect_sorted(*nodes, *allowed);
  }
  return *nodes;
}

/**
 * @brief Returns the number of process-usable host NUMA nodes.
 */
[[nodiscard]] inline std::size_t numa_node_count() { return host_numa_nodes().size(); }

/**
 * @brief Returns the NUMA node that holds the page containing @p address.
 *
 * Queries the kernel through the raw `move_pages` system call with no target nodes, which reports
 * placement without moving anything. The page must already be backed by memory, for example by
 * having been written or pinned. Skips the calling Catch2 test when the kernel refuses the query
 * with `EPERM` (for example under a seccomp profile) or `ENOSYS` (a kernel without NUMA support).
 *
 * @param address Any address inside the page to look up.
 * @return The NUMA node id holding the page.
 * @throws std::system_error if querying the page size or calling `move_pages` fails for another
 *         reason, or if `move_pages` reports an error for the page.
 * @throws std::runtime_error if `sysconf(_SC_PAGESIZE)` does not report a power-of-two page size.
 */
[[nodiscard]] inline int numa_node_of_page(void const* address)
{
  errno                = 0;
  long const raw_bytes = ::sysconf(_SC_PAGESIZE);
  if (raw_bytes <= 0) {
    int const error = errno;
    if (error != 0) {
      throw std::system_error{error, std::generic_category(), "sysconf(_SC_PAGESIZE)"};
    }
    throw std::runtime_error{"sysconf(_SC_PAGESIZE) returned a non-positive page size"};
  }
  auto const page_bytes = static_cast<std::uintptr_t>(raw_bytes);
  if (!std::has_single_bit(page_bytes)) {
    throw std::runtime_error{"OS page size is not a power of two"};
  }
  void* page = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(address) &
                                       ~(page_bytes - std::uintptr_t{1}));
  int status{};
  long const result =
    ::syscall(SYS_move_pages, 0L, 1UL, &page, static_cast<int const*>(nullptr), &status, 0L);
  if (result != 0) {
    int const error = errno;
    if (error == EPERM || error == ENOSYS) {
      SKIP("the kernel refused move_pages (EPERM or ENOSYS)");
    }
    throw std::system_error{error, std::generic_category(), "move_pages"};
  }
  if (status < 0) {
    throw std::system_error{-status, std::generic_category(), "move_pages page status"};
  }
  return status;
}

}  // namespace cucascade::test
