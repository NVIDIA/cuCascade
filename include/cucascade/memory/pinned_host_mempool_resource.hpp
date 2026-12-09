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
#include <cucascade/memory/thread_numa.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace cucascade {
namespace memory {

/**
 * @brief Thrown when a pinned host pool (or the @c malloc path) cannot supply an allocation.
 *
 * A @c std::bad_alloc, deliberately not an @c rmm::out_of_memory: callers that
 * retry GPU work on @c rmm::out_of_memory (by freeing device memory) cannot
 * help an exhausted host pool.
 */
class pinned_host_pool_exhausted : public std::bad_alloc {
 public:
  explicit pinned_host_pool_exhausted(std::string message) : _message(std::move(message)) {}
  [[nodiscard]] char const* what() const noexcept override { return _message.c_str(); }

 private:
  std::string _message;
};

/// Construction parameters of @ref pinned_host_mempool_resource.
struct pinned_host_mempool_config {
  /// Host NUMA nodes to build a pool for, one pool each. -1 names a host
  /// without NUMA ids and is served from node 0. Must not be empty.
  std::vector<int> numa_nodes;

  /// Pool for threads whose node has no pool of its own. Must be listed in
  /// @ref numa_nodes; -1 (default) picks the first entry.
  int fallback_numa_node{-1};

  /// Allocations larger than this many bytes bypass the pools and come from
  /// plain pageable @c malloc. 0 (default) pools every allocation.
  ///
  /// Pageable memory is reachable from a kernel only on systems with pageable
  /// memory access (HMM or ATS, see @ref pageable_memory_access_supported);
  /// elsewhere only copies may read it, so leave this at 0 unless every
  /// consumer of the large allocations only copies from them.
  std::size_t malloc_threshold{0};

  /// Bytes each pool reserves from the driver at construction, so the first
  /// allocations do not pay for growing the pool. 0 reserves nothing.
  std::size_t initial_pool_size{std::size_t{64} << 20};

  /// Most bytes each pool may reserve; 0 (default) leaves it to the driver.
  std::size_t max_pool_size{0};

  /// See @ref cached_thread_numa_node.
  std::uint32_t numa_refresh_interval{default_thread_numa_refresh_interval};
};

/**
 * @brief Pinned host memory from per-NUMA-node CUDA memory pools.
 *
 * One @c cudaMemPool_t per host NUMA node (@c cudaMemLocationTypeHostNuma),
 * readable and writable by every visible GPU. An allocation is served from the
 * pool of the NUMA node the calling thread runs on (@ref cached_thread_numa_node:
 * a thread-local lookup, no lock, no CUDA call), falling back to
 * @ref pinned_host_mempool_config::fallback_numa_node. The pools never hand
 * memory back to the driver (their release threshold is unbounded), so once a
 * pool has grown to the working set, allocation and deallocation are
 * @c cudaMallocFromPoolAsync / @c cudaFreeAsync on already-pinned memory: no
 * @c cudaHostAlloc, @c cudaFreeHost or page pinning on the hot path.
 *
 * Allocations larger than @ref pinned_host_mempool_config::malloc_threshold
 * (when non-zero) come from @c malloc instead.
 *
 * Stream ordering: like every stream-ordered resource, an allocation is ready
 * for work on @p stream. A freed block may be handed out again before work
 * that was still using it on another stream has finished, with the pool
 * ordering the new allocation's stream behind it; host code must therefore
 * synchronize @p stream before touching new memory with the CPU, which
 * @ref allocate_sync and cuDF's pinned host vectors do. Deallocation is
 * stream-ordered on @p stream, so every use of the memory must be ordered
 * before it on that stream.
 *
 * Satisfies @c cuda::mr::device_accessible and @c cuda::mr::host_accessible,
 * so it can back cuDF's pinned memory resource.
 */
class pinned_host_mempool_resource {
 public:
  /// Largest alignment pool allocations are guaranteed to have.
  static constexpr std::size_t max_pool_alignment = 256;

  /// Per-pool occupancy reported by @ref stats.
  struct pool_stats {
    int numa_node;                 ///< Node as configured (-1 for a non-NUMA host)
    std::uint64_t reserved_bytes;  ///< Bytes the pool holds from the driver
    std::uint64_t used_bytes;      ///< Bytes allocated out of the pool
    std::uint64_t reserved_bytes_high;
    std::uint64_t used_bytes_high;
  };

  /**
   * @brief Whether every visible GPU supports host-NUMA memory pools.
   *
   * The constructor throws where this is false; callers that want a fallback
   * check it first.
   */
  [[nodiscard]] static bool is_supported() noexcept;

  /// Whether every visible GPU can access pageable host memory directly.
  [[nodiscard]] static bool pageable_memory_access_supported() noexcept;

  /**
   * @brief Create one pool per configured NUMA node.
   *
   * @throws std::invalid_argument on an empty node list or a fallback node
   *         that is not listed.
   * @throws cucascade::cuda_error if a pool cannot be created, made accessible
   *         to every GPU, or pre-reserved.
   */
  explicit pinned_host_mempool_resource(pinned_host_mempool_config config);

  pinned_host_mempool_resource(pinned_host_mempool_resource const&)            = delete;
  pinned_host_mempool_resource& operator=(pinned_host_mempool_resource const&) = delete;
  pinned_host_mempool_resource(pinned_host_mempool_resource&&)                 = delete;
  pinned_host_mempool_resource& operator=(pinned_host_mempool_resource&&)      = delete;

  /// Destroys the pools; memory still allocated from them stays valid until it
  /// is freed, then returns to the driver.
  ~pinned_host_mempool_resource();

  /**
   * @brief Allocate @p bytes, stream-ordered on @p stream.
   *
   * @return nullptr when @p bytes is 0.
   * @throws std::invalid_argument if @p alignment exceeds @ref max_pool_alignment
   *         (pool allocations) or is not a power of two.
   * @throws pinned_host_pool_exhausted if the pool, or @c malloc, cannot supply the bytes.
   * @throws rmm::bad_alloc on any other CUDA allocation failure.
   */
  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t));

  /// Free @p ptr, stream-ordered on @p stream (a @c malloc'ed block is freed by
  /// a host function enqueued on @p stream). @p bytes must be what was passed
  /// to @ref allocate.
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept;

  /// Allocate on the calling thread's per-thread default stream and wait for
  /// it, so the memory is ready for host access.
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t));

  /// Free memory that no stream is using any more.
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept;

  [[nodiscard]] bool operator==(pinned_host_mempool_resource const& other) const noexcept
  {
    return this == &other;
  }

  /// The pool an allocation by the calling thread would come from now.
  [[nodiscard]] cudaMemPool_t pool_for_current_thread() const noexcept;

  /// The pool serving @p numa_node (the fallback pool if it has none).
  [[nodiscard]] cudaMemPool_t pool_for_numa_node(int numa_node) const noexcept;

  /// Whether an allocation of @p bytes bypasses the pools for @c malloc.
  [[nodiscard]] bool uses_malloc(std::size_t bytes) const noexcept
  {
    return _malloc_threshold != 0 && bytes > _malloc_threshold;
  }

  /// One entry per pool, in configuration order. Not for hot paths: each
  /// field is a driver query.
  [[nodiscard]] std::vector<pool_stats> stats() const;

  [[nodiscard]] pinned_host_mempool_config const& config() const noexcept { return _config; }

  friend void get_property(pinned_host_mempool_resource const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }
  friend void get_property(pinned_host_mempool_resource const&,
                           ::cuda::mr::host_accessible) noexcept
  {
  }

 private:
  struct pool_entry {
    int numa_node;
    cudaMemPool_t pool;
  };

  void destroy_pools() noexcept;

  pinned_host_mempool_config _config;
  std::size_t _malloc_threshold{0};
  std::uint32_t _numa_refresh_interval{default_thread_numa_refresh_interval};
  std::vector<pool_entry> _pools;
  /// Indexed by NUMA node id; null where that node has no pool.
  std::vector<cudaMemPool_t> _pool_by_node;
  cudaMemPool_t _fallback_pool{nullptr};
};

static_assert(::cuda::mr::resource_with<pinned_host_mempool_resource,
                                        ::cuda::mr::device_accessible,
                                        ::cuda::mr::host_accessible>);

}  // namespace memory
}  // namespace cucascade
