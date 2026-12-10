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
#include <cucascade/memory/detail/pinned_host_tcache_size_classes.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cucascade {
namespace memory {

namespace detail::tcache {
struct heap;
class instance;
}  // namespace detail::tcache
class numa_pinned_host_tcache_resource;

/// How @ref pinned_host_tcache_resource may reuse a block freed on a stream.
enum class tcache_stream_policy : std::uint8_t {
  /**
   * A block freed by `deallocate(S, ...)` may be handed out again by
   * `allocate(S, ...)` on the same thread without any CUDA call, ordered by
   * stream @p S itself. Steady state makes no driver call at all.
   *
   * Caller obligation: stream handle values are recycled by the CUDA runtime
   * while the old stream's work is still pending, so "same handle" is taken to
   * mean "same stream". A stream on which memory was freed while work on that
   * memory was still pending must be synchronized before it is destroyed. Long
   * lived stream pools (Sirius, cuDF's global pool) satisfy this.
   *
   * Under the same assumption, any thread's later call on a handle may record
   * the event that makes blocks freed on it by another (possibly exited)
   * thread reusable. `cudaStreamPerThread` is matched only by its own thread.
   */
  same_stream_reuse,
  /**
   * Every `deallocate(S, ...)` records a CUDA event on @p S at once, and a block
   * is reused only after its event completed (or its device was synchronized).
   * Safe under any stream lifetime, at the cost of one event record per free.
   */
  event_per_free,
};

/// Construction parameters of @ref pinned_host_tcache_resource.
struct pinned_host_tcache_config {
  /// Requests of at most this many bytes use the thread caches; larger ones go
  /// straight to the node's CUDA memory pool. At most 32 KiB (the default).
  /// Instances that free each other's blocks must use the same value.
  std::size_t small_threshold{detail::tcache::max_small_size};

  /// Bytes requested from the pool per growth step. A multiple of 64 KiB, at
  /// least 2 MiB. Spans are the 64 KiB-aligned windows of a superblock; when
  /// the pool returns memory aligned below 64 KiB the superblock is requested
  /// again 64 KiB larger, so at most 64 KiB per superblock is alignment slack
  /// (<= 1.6 % at the default, <= 3.1 % at the minimum; 0 when the pool returns
  /// size-aligned memory, as observed).
  std::size_t superblock_size{std::size_t{4} << 20};

  /// Superblocks pinned at construction, so the first allocations do not pay
  /// for growing (about 9 ms per 4 MiB for the first growth of a pool).
  std::size_t initial_superblocks{0};

  /// Bytes each per-class clean bin may hold; a clean bin holds
  /// `clamp(bin_bytes / block_size, 2, max_bin_blocks)` blocks (about 1.6 MiB
  /// for all 37 classes with the defaults).
  std::size_t bin_bytes{std::size_t{64} << 10};

  /// Most blocks per bin (at least 2, at most 1024).
  std::size_t max_bin_blocks{64};

  /// Most bytes a thread keeps cached for reuse on its current stream before
  /// sealing them behind an event. Also sizes the per-class stream bins:
  /// `clamp(stream_cache_bytes / block_size, 2, max_bin_blocks)` blocks (8 of
  /// 32 KiB with the defaults).
  std::size_t stream_cache_bytes{std::size_t{256} << 10};

  /// Most streams whose cached blocks a thread keeps parked while it works on
  /// another stream, and the most bytes they may hold together. Overflow goes
  /// to the instance's orphan list (reclaimed by a device synchronize), so a
  /// thread that round-robins over more than `max_parked_streams + 1` streams
  /// evicts on most stream changes (stats: `evictions`).
  std::size_t max_parked_streams{4};
  std::size_t max_parked_bytes{std::size_t{1} << 20};

  /// Most sealed batches (and bytes) a thread keeps waiting on their events.
  /// Overflow goes to the instance's orphan list instead of blocking.
  std::size_t max_limbo_batches{4};
  std::size_t max_limbo_bytes{std::size_t{1} << 20};

  /// Fully free spans (64 KiB each) a thread keeps before handing half of them
  /// to the instance in one batch. Larger values help only bursty `_sync`
  /// users of large classes (fewer instance-lock round trips). With the
  /// defaults a thread holds at most about 5.9 MiB of idle pinned memory per
  /// instance: 1.6 MiB clean bins, 0.25 MiB stream bins, 1 MiB parked, 1 MiB
  /// limbo, 2 MiB span cache.
  std::size_t thread_span_cache_spans{32};

  /// Bytes of orphaned blocks that only a device synchronize can reclaim
  /// (parked or thread-exit stream caches) above which an allocation slow path
  /// reclaims them with a blocking device synchronize. Below it, blocking
  /// reclaim happens only before reporting pool exhaustion, in @ref
  /// pinned_host_tcache_resource::trim and in the destructor.
  std::size_t orphan_sync_threshold_bytes{std::size_t{16} << 20};

  /// Same trigger by number of such orphaned block sets (each holds about
  /// 15 KiB of host memory even when it holds a single small block).
  std::size_t orphan_sync_threshold_sets{1024};

  /// Heaps kept pre-created so that a thread whose first calls are frees gets
  /// a heap without allocating. Topped up from allocation slow paths.
  std::size_t spare_heaps{4};

  /// See @ref tcache_stream_policy.
  tcache_stream_policy stream_policy{tcache_stream_policy::same_stream_reuse};
};

/// Occupancy and slow-path counters of a @ref pinned_host_tcache_resource.
///
/// Gathered from per-thread counters without stopping the threads: exact when
/// the resource is quiescent, approximate while other threads use it.
struct pinned_host_tcache_stats {
  /// Where the blocks of one size class are.
  struct size_class {
    std::size_t block_size{};
    std::uint64_t live_blocks{};        ///< Handed out and not freed
    std::uint64_t clean_bin_blocks{};   ///< Free, in thread clean bins
    std::uint64_t stream_bin_blocks{};  ///< Free on a thread's current stream
    std::uint64_t parked_blocks{};      ///< Free on a thread's parked streams
    std::uint64_t limbo_blocks{};       ///< Free, waiting on an event
    std::uint64_t orphaned_blocks{};    ///< Free, in the instance's orphan list
    /// Blocks taken from this instance's spans minus blocks returned through
    /// it. Negative when other instances return its blocks; summed over the
    /// instances that free each other's blocks it makes `live_blocks` exact.
    std::int64_t net_taken_blocks{};
    std::uint64_t assigned_spans{};    ///< Spans currently assigned to this class
    std::uint64_t span_free_blocks{};  ///< Free blocks inside those spans
  };

  std::uint64_t reserved_bytes{};         ///< Superblock bytes held from the pool
  std::uint64_t superblocks{};            ///< Superblocks held
  std::uint64_t spans_total{};            ///< 64 KiB spans carved from them
  std::uint64_t spans_in_use{};           ///< Assigned to a size class
  std::uint64_t spans_heap_cached{};      ///< Fully free, in thread caches
  std::uint64_t spans_instance_cached{};  ///< Fully free, in the instance cache
  std::uint64_t live_bytes{};             ///< Small allocations, class-rounded
  std::uint64_t large_live_bytes{};       ///< Large-path allocations, as requested
  /// Large-path bytes allocated minus freed through this instance (may be
  /// negative under cross-instance frees; see net_taken_blocks).
  std::int64_t large_net_bytes{};
  std::uint64_t heaps{};           ///< Thread heaps created
  std::uint64_t orphaned_heaps{};  ///< Heaps of exited threads awaiting adoption

  // Slow-path counters, cumulative.
  std::uint64_t refills{};                   ///< Clean-bin refills
  std::uint64_t flushes{};                   ///< Clean-bin overflows flushed to spans
  std::uint64_t rebinds{};                   ///< Changes of a thread's current stream
  std::uint64_t seals{};                     ///< Events recorded
  std::uint64_t event_queries{};             ///< cudaEventQuery calls
  std::uint64_t blocking_syncs{};            ///< Stream / device synchronizations
  std::uint64_t blocking_reclaims{};         ///< Reclaims that synchronized devices
  std::uint64_t evictions{};                 ///< Parked streams evicted to the orphan list
  std::uint64_t orphans_sealed_by_stream{};  ///< Event-less orphans given an event by a later call
                                             ///< on their stream
  std::uint64_t shared_heap_frees{};         ///< Frees by threads without a heap (shared, locked)
  std::uint64_t direct_remote_frees{};  ///< Heapless deallocate_sync returned straight to spans
  std::uint64_t allocate_slow_paths{};  ///< Allocations past the inline fast path
  std::uint64_t block_sets{};           ///< Block sets allocated (host memory, ~15 KiB each)
  std::uint64_t sync_orphan_sets{};     ///< Orphaned sets only a device synchronize releases
  /// Reserved bytes that are free but not in any cache, split by where they are:
  /// free blocks inside spans assigned to a class, the unusable tail of those
  /// spans (64 KiB not a multiple of the block size), and superblock bytes
  /// outside aligned spans.
  std::uint64_t span_free_bytes{};
  std::uint64_t span_tail_bytes{};
  std::uint64_t uncarved_bytes{};
  /// Spans (assigned or cached) held by heaps of exited threads, and the free
  /// bytes in them; a sweep (trim, growth, blocking reclaim) returns fully free
  /// ones to the instance.
  std::uint64_t orphan_heap_spans{};
  std::uint64_t orphan_heap_free_bytes{};
  std::uint64_t driver_calls{};  ///< Every CUDA call made by the small path
  std::uint64_t superblock_allocations{};
  std::uint64_t remote_frees{};        ///< Blocks returned to another thread's span
  std::uint64_t orphaned_sets{};       ///< Block sets handed to the orphan list
  std::uint64_t quarantined_blocks{};  ///< Never reused after a CUDA failure
  std::uint64_t events_created{};      ///< CUDA events created (pool fills)
  std::uint64_t events_destroyed{};    ///< CUDA events destroyed before teardown
  std::uint64_t event_pool_misses{};   ///< Seals that found no pooled event (synchronized instead)

  std::vector<size_class> classes;  ///< One entry per size class

  /// Adds @p other field by field (classes element-wise), e.g. to total the
  /// instances of a per-NUMA-node wrapper. Live counts are recomputed from the
  /// summed net counters, so the total is exact even where each instance's
  /// own live counts are not (cross-instance frees).
  pinned_host_tcache_stats& operator+=(pinned_host_tcache_stats const& other);
};

/**
 * @brief Thread-caching pinned host memory resource for one NUMA node.
 *
 * Modeled on rpmalloc. Requests of at most
 * @ref pinned_host_tcache_config::small_threshold bytes are served from
 * per-thread, per-size-class bins of blocks carved from 64 KiB spans of 4 MiB
 * superblocks, which come from the node's @c cudaMemPool_t of an upstream
 * @ref pinned_host_mempool_resource. In steady state an allocation or a free
 * takes no lock, no atomic read-modify-write and no CUDA call. Larger requests
 * go straight to the pool (@c cudaMallocFromPoolAsync / @c cudaFreeAsync on the
 * caller's stream), exactly as @ref pinned_host_mempool_resource serves them.
 *
 * The allocator never reads or writes the memory it hands out: all metadata is
 * out of band, so a freed block can still be read by pending GPU work.
 *
 * Stream contract (the same as @ref pinned_host_mempool_resource's):
 * - `allocate(stream, ...)` returns memory ready for work on @p stream; host
 *   code synchronizes @p stream before touching it (cuDF's pinned host vectors
 *   do). A block freed on a stream is handed out again only on that same stream
 *   by the same thread, or after an event recorded on the freeing stream after
 *   the free has completed, or after its device was synchronized.
 * - `deallocate(stream, ...)`: every use of the memory must be ordered before
 *   the call on @p stream.
 * - `allocate_sync` returns memory that is safe to touch at once;
 *   `deallocate_sync` frees memory no stream is using any more.
 * - A stream handle is passed to the CUDA runtime only during the call that
 *   received it; stored handles are only compared. Under the default
 *   @ref tcache_stream_policy::same_stream_reuse the caller must synchronize a
 *   stream before destroying it if memory was freed on it with work still
 *   pending (see the policy); @ref tcache_stream_policy::event_per_free lifts
 *   that obligation.
 *
 * Instances: any instance may free a block another instance allocated (a NUMA
 * wrapper frees on the calling thread's node), provided both use the same
 * @ref pinned_host_tcache_config::small_threshold, and instances that free each
 * other's blocks are torn down together: @ref quiesce on every one of them,
 * then destroy them, with no allocation in between (a block of a destroyed
 * instance must not sit in a surviving instance's caches).
 *
 * Memory is not returned to the pool before destruction (spans are reused for
 * any size class); @ref trim only reclaims blocks waiting on dead streams.
 *
 * Thread exit makes no CUDA call: a thread's cached blocks go to the instance
 * (clean ones back to their spans, stream-ordered ones to an orphan list that a
 * later allocation slow path, @ref trim or the destructor reclaims) and its heap
 * is adopted by the next new thread.
 *
 * Streams in capture are not supported: a free on a capturing stream may
 * record an event into the capture or synchronize the stream.
 *
 * Streams must belong to primary contexts (every runtime-API stream does, so
 * do cuDF's and Sirius's): blocks whose stream can no longer be named are
 * reclaimed by synchronizing devices, which waits for primary-context work
 * only. A stream of a driver-API or green context passed to deallocate could
 * have its blocks reused while that context still reads them.
 *
 * The library treats stream handle 0 as the process-wide legacy stream. If it
 * is itself compiled with per-thread default-stream semantics
 * (`CUDA_API_PER_THREAD_DEFAULT_STREAM`), 0 is treated like
 * `cudaStreamPerThread` instead (a different stream in every thread).
 *
 * Free memory cached by other threads (their bins, partial spans, remote-free
 * stacks) is not reclaimed before exhaustion is reported.
 *
 * Satisfies @c cuda::mr::device_accessible and @c cuda::mr::host_accessible, so
 * it can back cuDF's pinned memory resource.
 */
class pinned_host_tcache_resource {
 public:
  using config_type = pinned_host_tcache_config;
  using stats_type  = pinned_host_tcache_stats;

  /// Opaque per-thread cache of one instance; see @ref local_cache.
  using thread_cache = detail::tcache::heap;

  /// Largest alignment any allocation can have.
  static constexpr std::size_t max_alignment = detail::tcache::max_alignment;

  /**
   * @brief Serve allocations from the pool of @p numa_node in @p upstream.
   *
   * @p upstream must outlive this resource. It supplies the pool
   * (@ref pinned_host_mempool_resource::pool_for_numa_node), and serves large
   * requests it sends to @c malloc (@ref pinned_host_mempool_resource::uses_malloc)
   * itself. Several instances may share one upstream.
   *
   * @throws std::invalid_argument on an invalid configuration or when the
   *         upstream has no pool for @p numa_node.
   * @throws pinned_host_pool_exhausted if the initial superblocks do not fit.
   * @throws cucascade::cuda_error if the internal stream cannot be created.
   */
  pinned_host_tcache_resource(pinned_host_mempool_resource& upstream,
                              int numa_node,
                              pinned_host_tcache_config config = {});

  pinned_host_tcache_resource(pinned_host_tcache_resource const&)            = delete;
  pinned_host_tcache_resource& operator=(pinned_host_tcache_resource const&) = delete;
  pinned_host_tcache_resource(pinned_host_tcache_resource&&)                 = delete;
  pinned_host_tcache_resource& operator=(pinned_host_tcache_resource&&)      = delete;

  /**
   * @brief Waits for pending GPU work on cached blocks (synchronizing every
   * device with an active primary context) and returns all superblocks to the
   * pool.
   *
   * No thread may use the resource concurrently. Threads that used it may
   * still be running or exit later.
   */
  ~pinned_host_tcache_resource();

  /**
   * @brief First phase of a two-phase teardown of instances that free each
   * other's blocks (a NUMA wrapper).
   *
   * Afterwards threads that exit no longer hand their caches back (they would
   * return blocks into spans of an instance being destroyed); their heaps are
   * simply dropped by the destructor. Call it on every instance of the group,
   * then destroy them. The instance must not be used after this call except
   * by its destructor. Idempotent; the destructor calls it too.
   */
  void quiesce() noexcept;

  /**
   * @brief Allocate @p bytes ready for work on @p stream.
   *
   * @return nullptr when @p bytes is 0.
   * @throws std::invalid_argument if @p alignment is not a power of two or
   *         exceeds @ref max_alignment.
   * @throws pinned_host_pool_exhausted if the pool cannot supply the memory.
   * @throws rmm::bad_alloc on any other CUDA allocation failure.
   * @throws std::bad_alloc if host memory for allocator metadata runs out.
   *
   * May block on a device-wide synchronize, but only right before reporting
   * exhaustion or when orphaned blocks exceed
   * @ref pinned_host_tcache_config::orphan_sync_threshold_bytes; never in
   * steady state.
   */
  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t));

  /// Free @p ptr, stream-ordered on @p stream. @p bytes and @p alignment must
  /// be what was passed to @ref allocate (any instance's).
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept;

  /// Allocate memory the host may touch at once (large requests wait for the
  /// calling thread's per-thread default stream, as the upstream does).
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t));

  /// Free memory that no stream is using any more.
  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept;

  /**
   * @name Cached-heap entry points (for wrappers such as a NUMA dispatcher)
   *
   * A wrapper that already keeps a thread-local block can cache the calling
   * thread's @ref thread_cache of this instance and pass it back, saving this
   * resource's own thread-local lookup. A null cache, a cache obtained on
   * another thread, a stale cache of a live instance (its thread exited and the
   * heap was adopted) or a cache of another live instance is detected and falls
   * back to the lookup. A cache of a destroyed instance must not be passed.
   * The plain entry points look up only the most recently used instance in
   * one compare; a wrapper that alternates instances per call should use these
   * entry points.
   * @{
   */

  /// The calling thread's cache of this instance, or nullptr when the thread
  /// has none yet (it gets one on its first allocation). Never allocates.
  [[nodiscard]] thread_cache* local_cache() noexcept;

  void* allocate(thread_cache* cache,
                 ::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t));
  void deallocate(thread_cache* cache,
                  ::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept;
  void* allocate_sync(thread_cache* cache,
                      std::size_t bytes,
                      std::size_t alignment = alignof(std::max_align_t));
  void deallocate_sync(thread_cache* cache,
                       void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept;
  /// @}

  /**
   * @brief Reclaim blocks waiting on events or on dead threads' streams.
   *
   * Polls the orphaned batches' events, then synchronizes every device with an
   * active primary context, after which every orphaned block without an event
   * is reusable (one with an event once its event completed). Blocks the
   * caller; superblocks are not returned to the pool. A thread that had no
   * heap of this instance has none afterwards either.
   */
  void trim();

  /// Occupancy and counters; not for hot paths (takes the instance lock).
  [[nodiscard]] pinned_host_tcache_stats stats() const;

  [[nodiscard]] pinned_host_tcache_config const& config() const noexcept;
  [[nodiscard]] int numa_node() const noexcept { return _numa_node; }
  [[nodiscard]] cudaMemPool_t pool() const noexcept { return _pool; }

  [[nodiscard]] bool operator==(pinned_host_tcache_resource const& other) const noexcept
  {
    return this == &other;
  }

  friend void get_property(pinned_host_tcache_resource const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }
  friend void get_property(pinned_host_tcache_resource const&, ::cuda::mr::host_accessible) noexcept
  {
  }

 private:
  // Runs the inline fast paths on a thread cache it validated itself.
  friend class numa_pinned_host_tcache_resource;

  void* allocate_impl(
    thread_cache* cache, cudaStream_t stream, bool sync, std::size_t bytes, std::size_t alignment);
  void deallocate_impl(thread_cache* cache,
                       cudaStream_t stream,
                       bool sync,
                       void* ptr,
                       std::size_t bytes,
                       std::size_t alignment) noexcept;
  [[nodiscard]] thread_cache* validate(thread_cache* cache) const noexcept;
  void* allocate_large(cudaStream_t stream, std::size_t bytes, std::size_t alignment);
  void deallocate_large(cudaStream_t stream, void* ptr, std::size_t bytes) noexcept;

  /// Unique for the life of the process (never reused, unlike addresses).
  std::uint64_t _id;
  std::size_t _small_threshold;
  std::size_t _stream_cache_bytes;
  int _numa_node;
  cudaMemPool_t _pool;
  pinned_host_mempool_resource* _upstream;
  detail::tcache::instance* _impl;
};

static_assert(::cuda::mr::resource_with<pinned_host_tcache_resource,
                                        ::cuda::mr::device_accessible,
                                        ::cuda::mr::host_accessible>);

}  // namespace memory
}  // namespace cucascade
