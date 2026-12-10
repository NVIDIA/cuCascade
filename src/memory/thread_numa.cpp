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

#include "rseq_cpu.hpp"

#include <cucascade/memory/thread_numa.hpp>

#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <charconv>
#include <cstddef>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cucascade {
namespace memory {

namespace {

/// Calls kernel id-list syntax ("0-3,8,10-11") @p visit for every id in it.
/// Returns false, having visited a prefix, on malformed input.
template <typename Visit>
bool for_each_listed_id(std::string_view list, Visit&& visit)
{
  // Ids beyond this are not CPUs or nodes a kernel can have.
  constexpr int max_id = 1 << 22;
  auto parse           = [](std::string_view text) -> std::optional<int> {
    int id{};
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
    if (error != std::errc{} || end != text.data() + text.size() || id < 0 || id >= max_id) {
      return std::nullopt;
    }
    return id;
  };
  while (!list.empty() && (list.back() == '\n' || list.back() == ' ')) {
    list.remove_suffix(1);
  }
  while (!list.empty()) {
    auto const comma = list.find(',');
    auto const item  = list.substr(0, comma);
    list            = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    auto const dash = item.find('-');
    auto const first = parse(item.substr(0, dash));
    auto const last  = dash == std::string_view::npos ? first : parse(item.substr(dash + 1));
    if (!first || !last || *last < *first) { return false; }
    for (int id = *first; id <= *last; ++id) {
      visit(id);
    }
  }
  return true;
}

std::optional<std::string> read_first_line(std::string const& path)
{
  std::ifstream file(path);
  std::string line;
  if (!std::getline(file, line)) { return std::nullopt; }
  return line;
}

/// cpu id -> NUMA node id (-1 where unknown). Empty when sysfs has no node directory.
std::vector<int> build_cpu_to_node_table()
{
  std::vector<int> table;
  auto const online = read_first_line("/sys/devices/system/node/online");
  if (!online) { return table; }
  for_each_listed_id(*online, [&](int node) {
    auto const cpus =
      read_first_line("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    if (!cpus) { return; }
    for_each_listed_id(*cpus, [&](int cpu) {
      if (static_cast<std::size_t>(cpu) >= table.size()) {
        table.resize(static_cast<std::size_t>(cpu) + 1, -1);
      }
      table[static_cast<std::size_t>(cpu)] = node;
    });
  });
  return table;
}

std::vector<int> const& cpu_to_node_table() noexcept
{
  // Read once per process. A throw here (allocation) would escape a noexcept
  // caller, so a failed build degrades to the getcpu system call instead.
  static std::vector<int> const table = []() noexcept {
    try {
      return build_cpu_to_node_table();
    } catch (...) {
      return std::vector<int>{};
    }
  }();
  return table;
}

int read_thread_numa_node() noexcept
{
  int const cpu = ::sched_getcpu();
  if (cpu >= 0) {
    if (int const node = numa_node_of_cpu(cpu); node >= 0) { return node; }
  }
  // No table entry for this CPU (no sysfs, or a hot-added CPU): ask the kernel.
  unsigned int node{};
  return ::syscall(SYS_getcpu, nullptr, &node, nullptr) == 0 ? static_cast<int>(node) : -1;
}

struct thread_numa_cache {
  int node{-1};
  std::uint32_t calls_left{0};  ///< 0: the next call refreshes
};

thread_local thread_numa_cache tl_numa_cache;

}  // namespace

int numa_node_of_cpu(int cpu) noexcept
{
  auto const& table = cpu_to_node_table();
  if (cpu < 0 || static_cast<std::size_t>(cpu) >= table.size()) { return -1; }
  return table[static_cast<std::size_t>(cpu)];
}

int refresh_thread_numa_node() noexcept
{
  auto& cache      = tl_numa_cache;
  cache.node       = read_thread_numa_node();
  cache.calls_left = default_thread_numa_refresh_interval;
  return cache.node;
}

int cached_thread_numa_node(std::uint32_t refresh_interval) noexcept
{
  auto& cache = tl_numa_cache;
  if (cache.calls_left == 0) {
    cache.node = read_thread_numa_node();
    // An interval of 0 means "every call", not "never again".
    cache.calls_left = refresh_interval == 0 ? 1 : refresh_interval;
  }
  --cache.calls_left;
  return cache.node;
}

int rseq_current_cpu() noexcept
{
  static detail::rseq_location const where = detail::find_rseq();
  if (!where.usable) { return -1; }
  int const cpu = detail::rseq_cpu_at(where.offset);
  return cpu < 0 ? -1 : cpu;
}

}  // namespace memory
}  // namespace cucascade
