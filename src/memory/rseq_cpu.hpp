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
 * @file
 * Reading the current CPU from the calling thread's rseq area (Linux restartable
 * sequences, registered by glibc >= 2.35 for every thread).
 *
 * glibc exports the area's location as `__rseq_offset` (from the thread pointer,
 * i.e. `__builtin_thread_pointer()`: `tpidr_el0` on aarch64, the `%fs` base on
 * x86-64) and its registered size as `__rseq_size` (0 when registration is
 * disabled or failed). The pixi sysroot predates them (no `<sys/rseq.h>`), so
 * they are declared here as weak: on an older glibc their addresses are null at
 * run time and the readers report "unavailable". The kernel keeps `cpu_id`
 * (offset 4 of `struct rseq`) current at every return to user space; it is
 * negative (RSEQ_CPU_ID_UNINITIALIZED / _REGISTRATION_FAILED) when the thread
 * is not registered.
 */

#include <cstddef>
#include <cstdint>

extern "C" {
// NOLINTBEGIN(bugprone-reserved-identifier)
extern std::ptrdiff_t const __rseq_offset __attribute__((weak));
extern unsigned int const __rseq_size __attribute__((weak));
// NOLINTEND(bugprone-reserved-identifier)
}

namespace cucascade {
namespace memory {
namespace detail {

/// Offset of `cpu_id` in `struct rseq` (after the 4-byte `cpu_id_start`).
inline constexpr std::ptrdiff_t rseq_cpu_id_offset = 4;

/// Where the rseq area is, process-wide.
struct rseq_location {
  bool usable{false};        ///< glibc registers rseq areas (and this architecture is supported)
  std::ptrdiff_t offset{0};  ///< From the thread pointer
};

[[nodiscard]] inline rseq_location find_rseq() noexcept
{
#if defined(__GNUC__) && (defined(__aarch64__) || defined(__x86_64__))
  if (&__rseq_size == nullptr || &__rseq_offset == nullptr) { return {}; }
  if (__rseq_size < static_cast<unsigned int>(rseq_cpu_id_offset + 4)) { return {}; }
  return {true, __rseq_offset};
#else
  return {};
#endif
}

/// The calling thread's CPU from its rseq area at @p area_offset (a usable
/// find_rseq() offset); negative if this thread is not registered.
[[nodiscard]] inline int rseq_cpu_at(std::ptrdiff_t area_offset) noexcept
{
#if defined(__GNUC__) && (defined(__aarch64__) || defined(__x86_64__))
  auto const* area = static_cast<char const*>(__builtin_thread_pointer()) + area_offset;
  // The kernel writes it on return to user space; a relaxed atomic load is the
  // read that cannot be torn or cached across calls.
  return __atomic_load_n(reinterpret_cast<std::int32_t const*>(area + rseq_cpu_id_offset),
                         __ATOMIC_RELAXED);
#else
  (void)area_offset;
  return -1;
#endif
}

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
