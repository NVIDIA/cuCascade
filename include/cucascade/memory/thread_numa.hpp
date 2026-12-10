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

#include <cstdint>

namespace cucascade {
namespace memory {

/// How many calls @ref cached_thread_numa_node answers from its per-thread cache
/// before it asks the kernel again.
inline constexpr std::uint32_t default_thread_numa_refresh_interval = 64;

/**
 * @brief The NUMA node of the CPU the calling thread is running on, cached per thread.
 *
 * Built for allocator hot paths. The first call on a thread, and every
 * @p refresh_interval-th call after it, reads the current CPU with
 * @c sched_getcpu (a load from the thread's rseq area on glibc >= 2.35, a vDSO
 * or system call otherwise) and maps it to its node through a table read once
 * from sysfs; every other call is a thread-local load and a decrement.
 *
 * Threads pinned to one node's CPUs always get that node. An unpinned thread
 * gets the node it ran on at the last refresh, so it may lag a migration by up
 * to @p refresh_interval calls; @ref refresh_thread_numa_node forces a re-read
 * (e.g. right after changing the thread's affinity).
 *
 * @return the node id, or -1 when it cannot be determined (no NUMA support).
 */
[[nodiscard]] int cached_thread_numa_node(
  std::uint32_t refresh_interval = default_thread_numa_refresh_interval) noexcept;

/// Re-read the calling thread's NUMA node now and return it (-1 if unknown).
int refresh_thread_numa_node() noexcept;

/// The NUMA node of @p cpu from the sysfs table, or -1 if it is not listed.
[[nodiscard]] int numa_node_of_cpu(int cpu) noexcept;

/**
 * @brief The CPU the calling thread runs on, read from its rseq area.
 *
 * No system call and no vDSO: one load from the thread's restartable-sequences
 * area, which the kernel keeps current. Exact at the moment of the read (the
 * thread may migrate right after). Requires glibc >= 2.35 with rseq
 * registration enabled (the default) on aarch64 or x86-64.
 *
 * @return the CPU id, or -1 when rseq is unavailable for this thread.
 */
[[nodiscard]] int rseq_current_cpu() noexcept;

}  // namespace memory
}  // namespace cucascade
