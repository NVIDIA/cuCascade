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

#include <catch2/catch_all.hpp>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstddef>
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
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' ||
                           text.back() == '\n')) {
    text.remove_suffix(1);
  }
  if (text.empty()) { return {}; }

  auto const parse_id = [text](std::string_view token) {
    int value{};
    auto const [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size() || value < 0) {
      throw std::runtime_error{"invalid NUMA node list: '" + std::string{text} + "'"};
    }
    return value;
  };

  std::vector<int> nodes;
  std::string_view rest = text;
  while (!rest.empty()) {
    auto const comma      = rest.find(',');
    std::string_view item = rest.substr(0, comma);
    rest            = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    auto const dash = item.find('-');
    int const first = parse_id(item.substr(0, dash));
    int const last  = dash == std::string_view::npos ? first : parse_id(item.substr(dash + 1));
    if (last < first) {
      throw std::runtime_error{"invalid NUMA node list: '" + std::string{text} + "'"};
    }
    for (int node = first; node <= last; ++node) {
      nodes.push_back(node);
    }
  }
  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  return nodes;
}

/**
 * @brief Reads one line from `path` and parses it as a kernel node range list, or returns
 *        `std::nullopt` if `path` cannot be opened.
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
 * @brief Reads `Mems_allowed_list` from `/proc/self/status`, or returns `std::nullopt` if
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
 * @brief Keeps only elements of sorted `nodes` that also appear in sorted `allowed`.
 */
inline void intersect_sorted(std::vector<int>& nodes, std::vector<int> const& allowed)
{
  std::erase_if(nodes, [&allowed](int node) {
    return !std::binary_search(allowed.begin(), allowed.end(), node);
  });
}

}  // namespace detail

/**
 * @brief Returns the ids of the host NUMA nodes usable by this process, in increasing order.
 *
 * Intersects `/sys/devices/system/node/has_memory` with `has_cpu` (excluding CPU-less GPU HBM and
 * CXL device-memory nodes) and `/proc/self/status`'s `Mems_allowed_list` (respecting `cpuset`
 * memory constraints). A kernel built without NUMA support has no `has_memory` file and counts as
 * the single node 0.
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
 * @brief Returns the number of host NUMA nodes usable by this process.
 */
[[nodiscard]] inline std::size_t numa_node_count() { return host_numa_nodes().size(); }

/**
 * @brief Returns the NUMA node that holds the page containing `address`.
 *
 * Queries the kernel through the raw `move_pages` system call with no target nodes, which reports
 * placement without moving anything. The page must already be backed by memory, for example by
 * having been written or pinned. Skips the calling Catch2 test when the kernel refuses the query
 * with `EPERM` (for example under a seccomp profile) or `ENOSYS` (a kernel without NUMA support).
 *
 * @param address Any address inside the page to look up.
 * @return The NUMA node id holding the page.
 * @throws std::system_error if the system call fails for another reason or reports an error for the
 *         page.
 */
[[nodiscard]] inline int numa_node_of_page(void const* address)
{
  void* page = const_cast<void*>(address);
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
