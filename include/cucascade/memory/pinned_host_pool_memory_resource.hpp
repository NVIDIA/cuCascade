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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/detail/pinned_host_pool_memory_resource_impl.hpp>

#include <cuda/memory_resource>

#include <cstddef>
#include <limits>

namespace cucascade {
namespace memory {

/**
 * @brief Optional settings of a `pinned_host_pool_memory_resource`, fixed at construction.
 *
 * The defaults keep every freed byte for reuse and grow the pool only on demand.
 */
struct pinned_host_pool_options {
  /**
   * @brief The reserved bytes (in use plus idle) the pool holds onto; when `reserved_bytes()`
   *        exceeds this threshold and a stream, event or device is synchronized, the driver tries
   *        to return idle backing memory to the operating system.
   *
   * 0 is legal: each synchronization then tries to release all idle memory. Only whole growth
   * steps with no live allocations can be released, so `reserved_bytes()` may stay above the
   * threshold.
   */
  std::size_t release_threshold = std::numeric_limits<std::size_t>::max();

  /**
   * @brief The bytes reserved at construction, so the first allocations do not pay for growing the
   *        pool.
   *
   * At most `max_pool_bytes` and at most `release_threshold`. Because the driver rounds backing
   * reservations up to whole growth steps and releases whole idle steps when `reserved_bytes()`
   * exceeds `release_threshold`, `initial_pool_bytes <= release_threshold` alone is not enough to
   * retain a rounded pre-grow: keeping the pre-grown memory across later synchronizations requires
   * `release_threshold` to be at least the rounded reservation (`reserved_bytes()` after
   * construction, or `SIZE_MAX`).
   */
  std::size_t initial_pool_bytes = 0;
};

/**
 * @brief A pinned host memory resource backed by a CUDA HostNuma memory pool.
 *
 * The resource requests the constructor's `numa_node` when creating the CUDA pool.
 *
 * The handle is a cheap copyable value: copies share one pool and compare equal, handles over
 * different pools compare unequal, and the pool is destroyed with the last handle. A moved-from
 * handle may only be assigned to or destroyed. Allocation, deallocation, `trim_to` and the counters
 * are thread-safe.
 *
 * `allocate`, `deallocate`, `allocate_sync`, `deallocate_sync` and equality come from
 * `::cuda::mr::shared_resource`, which forwards them to
 * `detail::pinned_host_pool_memory_resource_impl`. Their rules:
 * - `alignment` must be a power of two no larger than `pool_alignment`; returned pointers are
 *   aligned to `pool_alignment`.
 * - Allocation throws `cucascade::logic_error` for invalid alignment. Deallocation asserts
 *   on invalid alignment in debug builds. With valid alignment, allocating 0 bytes returns
 *   `nullptr` and deallocating `nullptr` or 0 bytes is a no-op.
 * - `allocate` and `deallocate` are ordered on the caller's stream. `allocate_sync` and
 *   `deallocate_sync` use a private stream and wait for it.
 * - With valid alignment, a request that would raise `allocated_bytes()` above
 *   `max_pool_bytes()` throws `rmm::out_of_memory`. `allocated_bytes()` drops when a free
 *   succeeds (`deallocate` enqueues it; `deallocate_sync` also waits for the private stream); a
 *   failed free leaves the allocation live and counted. CUDA manages pool growth using the same
 *   size, `reserved_bytes()` may exceed it, and a request within the limit can still throw
 *   `rmm::out_of_memory` from CUDA (for example under fragmentation or host memory exhaustion).
 * - The host may use memory from `allocate(stream, ...)` only after the allocation on `stream`
 *   has completed, and memory from `allocate_sync` at once. `deallocate_sync` requires every use
 *   of the memory to have finished.
 * - Callers must order each use after allocation and each free after allocation and all uses,
 *   including across streams.
 * - Every call uses the CUDA runtime. On a thread with no current CUDA context, a call that reaches
 *   CUDA makes the primary context of the thread's current device current (device 0 unless the
 *   thread called `cudaSetDevice`), as `cudaHostAlloc` does. This includes calls on the legacy
 *   default stream and `cudaStreamPerThread`.
 * - `deallocate` must be passed the `bytes` given to the matching allocation, since
 *   `allocated_bytes()` is updated from it.
 * - Submit a free for every allocation before destroying the last handle; memory still allocated
 *   then stays held by the process until it exits. Handles must not live in static storage.
 */
class pinned_host_pool_memory_resource
  : public ::cuda::mr::shared_resource<detail::pinned_host_pool_memory_resource_impl> {
  using shared_base = ::cuda::mr::shared_resource<detail::pinned_host_pool_memory_resource_impl>;

 public:
  /// Alignment of every pointer the pool returns, and the largest alignment a caller may request.
  static constexpr std::size_t pool_alignment = 256;

  /**
   * @brief Creates a new pool and pre-grows it by `options.initial_pool_bytes`.
   *
   * @param numa_node The NUMA node requested for the pool's memory; 0 or more. Machines without
   *        NUMA use node 0. Unlike `numa_region_pinned_host_memory_resource` and
   *        `host_memory_space_config::numa_id`, -1 ("any node") is not accepted.
   * @param max_pool_bytes The most bytes that may be allocated to callers at once; not 0.
   * @param options The optional retention settings.
   * @throws cucascade::logic_error if `numa_node` is negative, `max_pool_bytes` is 0, or
   *         `options.initial_pool_bytes` exceeds `max_pool_bytes` or `options.release_threshold`.
   * @throws cucascade::cuda_error if CUDA cannot create the pool, set its release threshold, give a
   *         visible device access to it, create the private stream or pre-grow the pool, e.g., when
   *         no GPU is visible, the node does not exist, or the driver lacks HostNuma pool support.
   */
  explicit pinned_host_pool_memory_resource(int numa_node,
                                            std::size_t max_pool_bytes,
                                            pinned_host_pool_options const& options = {});

  /**
   * @brief Returns idle memory to the operating system while keeping at least `bytes` reserved.
   *
   * Does nothing when the pool reserves no more than `bytes`. The driver releases only whole growth
   * steps that hold no live allocation, so the pool may keep more than `bytes`. Memory freed on a
   * stream counts as idle only once the freeing stream has been synchronized.
   *
   * @param bytes The reserved bytes to keep.
   * @throws cucascade::cuda_error if the CUDA call fails.
   */
  void trim_to(std::size_t bytes) { get().trim_to(bytes); }

  /**
   * @brief Returns the configured byte limit.
   *
   * @return `max_pool_bytes` as given at construction.
   */
  [[nodiscard]] std::size_t max_pool_bytes() const noexcept { return get().max_pool_bytes(); }

  /**
   * @brief Returns the bytes allocated to callers and not yet freed.
   *
   * Unlike `used_bytes()`, this counter is exact, never exceeds `max_pool_bytes()`, and changes
   * when a call succeeds rather than when a caller stream reaches it.
   *
   * @return The sum of the sizes of the live allocations, in bytes.
   */
  [[nodiscard]] std::size_t allocated_bytes() const noexcept { return get().allocated_bytes(); }

  /**
   * @brief Returns the bytes the pool currently holds, in use or idle.
   *
   * Synchronize the relevant streams before reading this counter to measure the pool after
   * queued work completes.
   *
   * @return The reserved size of the pool in bytes.
   * @throws cucascade::cuda_error if the CUDA query fails.
   */
  [[nodiscard]] std::size_t reserved_bytes() const { return get().reserved_bytes(); }

  /**
   * @brief Returns the bytes of the pool currently allocated to callers.
   *
   * Follows the same timing rule as `reserved_bytes()`.
   *
   * @return The allocated size of the pool in bytes.
   * @throws cucascade::cuda_error if the CUDA query fails.
   */
  [[nodiscard]] std::size_t used_bytes() const { return get().used_bytes(); }
};

static_assert(::cuda::mr::resource_with<pinned_host_pool_memory_resource,
                                        ::cuda::mr::device_accessible,
                                        ::cuda::mr::host_accessible>);

}  // namespace memory
}  // namespace cucascade
