/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <cucascade/error.hpp>
#include <cucascade/memory/chunked_resource_info.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/utils/atomics.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace cucascade {
namespace memory {

// TODO: this doesn't handle multiple numa domains yet. We need to make our own
// pinned allocator that allocates numa local memory and then registers it with cuda

/**
 * @brief A host memory resource that allocates fixed-size blocks using pinned host memory as
 * upstream.
 *
 * Blocks come from slabs: one upstream allocation of @c pool_size blocks each.  "Slab" and
 * "pool" mean the same thing (the constructor and the older getters say pool, the slab API says
 * slab).  The resource pre-allocates @c initial_pools slabs and adds one slab at a time when an
 * allocation finds no free block.  Allocations are a whole number of blocks.
 *
 * The slabs are divided among shards (see the constructor's @c shards): each thread works on
 * the shard of its thread index, which owns some slabs and holds a small byte credit, so threads
 * on different shards share no lock and no counter in the common case.  A shard takes its
 * leftmost free blocks first (lowest slab first, lowest addresses inside a slab), so its live
 * blocks pack into its first slabs.  A shard that runs dry takes a completely free slab from the
 * pool (initial slabs start there), then a completely free slab of another shard, then single
 * blocks of another shard's slabs; a slab is added only when no free block is left anywhere.  A
 * thread adding a slab (an upstream call that may pin memory for a long time) does not stall
 * other threads' allocations and returns.  The blocks of one allocation are not necessarily
 * adjacent: an allocation may be split over several slabs and over the gaps inside a slab.  A
 * completely free slab can be given back upstream with release_free_slabs(), or automatically
 * (see set_slab_release_policy(); off by default).
 *
 * Costs of the sharding: each shard packs only within its own slabs, so after churn somewhat
 * more slabs are partly used than with one global leftmost order; with fewer slabs than busy
 * shards, threads take blocks from other shards' slabs and contend on those shards' locks.
 *
 * Thread safety: every member function may be called concurrently from any thread, including
 * the returns made by the destructors and members of @c multiple_blocks_allocation.  The
 * destructor needs quiescence: no other call in flight and no allocation still live that will be
 * returned later.
 *
 * Based on the implementation from:
 * https://github.com/felipeblazing/memory_spilling/blob/main/include/fixed_size_host_memory_resource.hpp
 * Modified to derive from device_memory_resource instead of host_memory_resource for RMM
 * compatibility.
 */
class fixed_size_host_memory_resource : public chunked_resource_info {
 public:
  static constexpr std::size_t default_block_size = 1 << 20;  ///< Default block size (1MB)
  static constexpr std::size_t default_pool_size  = 128;      ///< Default number of blocks in pool
  static constexpr std::size_t default_initial_number_pools =
    4;  ///< Default number of pools to pre-allocate

  /// The reservation uuid of blocks allocated under no reservation.  Never a reservation's own:
  /// chunked_reserved_area::create_uid() starts at 1.
  static constexpr std::size_t no_reservation_uuid = 0;

 private:
  /// Accounting of one reservation (defined in the implementation).
  struct reservation_tracker;
  /// The slabs, their shards and pool, the pointer lookup and the growth lock (implementation).
  struct slab_index;
  /// Slabs unmapped under the growth lock whose memory goes upstream after it is unlocked.
  struct release_batch;
  /// Holds the growth lock; on leaving runs a deferred automatic release (implementation).
  class growth_section;
  /// Marks a reclaim of the shards' byte credits in progress (implementation).
  class drain_scope;

  static constexpr std::size_t cache_line_bytes = 64;

 public:
  /**
   * @brief When to give completely free slabs back upstream without being asked.
   *
   * Checked when a return makes a slab completely free: while the policy is on, such a slab
   * leaves its shard for the shared pool at once, and pool slabs are released (rightmost first)
   * while at least @c retain_free_bytes of free blocks would remain and more than @c min_slabs
   * slabs are mapped.  (With the policy off, a completely free slab stays with its shard.)  The
   * returning thread does the release if no other thread is growing or releasing; it never waits
   * for one that is, which then does the release before it finishes. With an upstream that unpins
   * on deallocation (e.g. numa_region_pinned_host_memory_resource) a release unpins the slab and a
   * later growth pins it again; with a CUDA memory pool upstream (pinned_host_mempool_node_view)
   * the memory stays pinned in the pool.
   *
   * While the policy is on, a return (an allocation's destructor, @c trim_to, return_blocks())
   * may call the upstream resource's deallocate (e.g. @c cudaFreeAsync, @c cudaHostUnregister,
   * @c munmap).  So such a return must not run inside a CUDA host callback
   * (@c cudaLaunchHostFunc), where CUDA calls are not allowed, and a block must not be returned
   * while GPU work may still use it: its slab can be given back upstream at once.  The same
   * holds for release_free_slabs().
   */
  struct slab_release_policy {
    bool enabled{false};  ///< Off by default: slabs are kept until destruction
    /// Free bytes to keep when releasing; unset: one slab's bytes, so that allocating and
    /// freeing across a slab boundary does not release and regrow a slab every time.
    std::optional<std::size_t> retain_free_bytes{};
    std::optional<std::size_t> min_slabs{};  ///< Slabs to keep mapped; unset: the initial pools
  };

  /// A snapshot of the slabs (counts may lag concurrent operations).
  struct slab_stats {
    std::size_t block_size{0};        ///< Bytes per block
    std::size_t blocks_per_slab{0};   ///< Blocks per slab (the pool size)
    std::size_t max_slabs{0};         ///< Slabs the index has room for
    std::size_t mapped_slabs{0};      ///< Slabs currently held from upstream
    std::size_t fully_free_slabs{0};  ///< Mapped slabs with no live block
    std::size_t free_blocks{0};       ///< Free blocks over all mapped slabs
    std::size_t slabs_grown{0};       ///< Slabs taken from upstream so far (initial ones included)
    std::size_t slabs_released{0};    ///< Slabs given back upstream so far (destructor excluded)
    std::size_t bytes_held{0};        ///< Bytes currently held from upstream
    /// Bytes of the capacity the upstream could not supply, charged as allocated (see
    /// get_unbacked_bytes()); 0 unless a growth failed
    std::size_t unbacked_bytes{0};
    /// Entry i: mapped slabs with exactly i live blocks (blocks_per_slab + 1 entries).
    std::vector<std::size_t> occupancy_histogram;
  };

  struct chunked_reserved_area : public reserved_arena {
    explicit chunked_reserved_area(fixed_size_host_memory_resource& mr,
                                   std::size_t bytes,
                                   std::unique_ptr<event_notifier> notify_on_exit,
                                   std::optional<std::size_t> expected_residual = std::nullopt)
      : reserved_arena(static_cast<int64_t>(bytes), std::move(notify_on_exit), expected_residual),
        _mr(&mr),
        _uuid(create_uid()),
        _tracker(mr.make_reservation_tracker(*this))
    {
    }

    ~chunked_reserved_area() noexcept { _mr->release_reservation(this); }

    std::size_t uuid() const noexcept { return _uuid; }

    bool grow_by(std::size_t additional_bytes) final
    {
      return _mr->grow_reservation_by(*this, additional_bytes);
    }

    void shrink_to_fit() final { _mr->shrink_reservation_to_fit(*this); }

   private:
    static std::size_t create_uid()
    {
      static std::atomic<std::size_t> uid_counter{0};
      return uid_counter.fetch_add(1) + 1;
    }

    friend class fixed_size_host_memory_resource;

    fixed_size_host_memory_resource* _mr;
    const std::size_t _uuid;
    /// The reservation's accounting, shared with the allocations made under it so that they can
    /// settle without looking the reservation up (and after it is gone).
    std::shared_ptr<reservation_tracker> _tracker;
  };

  /**
   * @brief Simple RAII wrapper for multiple block allocations.
   */
  struct multiple_blocks_allocation {
    static std::unique_ptr<multiple_blocks_allocation> empty()
    {
      return std::unique_ptr<multiple_blocks_allocation>(
        new multiple_blocks_allocation(nullptr, nullptr));
    }

    /**
     * @brief Wrap blocks allocated from @p m, so they are given back when the wrapper goes.
     *
     * Takes the blocks only once nothing can fail: if it throws, @p b is left as it was and the
     * caller still owns the blocks (it can give them back with return_blocks()).
     *
     * @param b Blocks allocated from @p m and not returned since
     * @param m The resource the blocks came from
     * @param res The reservation they were allocated under, or null
     * @throws std::invalid_argument if @p res is not a reservation of a host resource
     * @throws std::bad_alloc if the wrapper cannot be allocated
     */
    static std::unique_ptr<multiple_blocks_allocation> create(std::vector<std::byte*>&& b,
                                                              fixed_size_host_memory_resource& m,
                                                              reservation* res = nullptr)
    {
      chunked_reserved_area* arena = nullptr;
      if (res) {
        arena = dynamic_cast<chunked_reserved_area*>(res->_arena.get());
        if (!arena)
          throw std::invalid_argument("need host reservation for allocation multiple blocks");
      }
      std::unique_ptr<multiple_blocks_allocation> allocation(new multiple_blocks_allocation(
        std::addressof(m), arena != nullptr ? arena->_tracker : nullptr));
      allocation->_blocks = std::move(b);  // cannot throw
      return allocation;
    }

    ~multiple_blocks_allocation()
    {
      if (_mr && !_blocks.empty()) { _mr->return_allocated_chunks(_blocks, _tracker.get()); }
    }

    // Disable copy to prevent double deallocation
    multiple_blocks_allocation(const multiple_blocks_allocation&)            = delete;
    multiple_blocks_allocation& operator=(const multiple_blocks_allocation&) = delete;
    multiple_blocks_allocation(multiple_blocks_allocation&&)                 = delete;
    multiple_blocks_allocation& operator=(multiple_blocks_allocation&&)      = delete;

    std::size_t size_bytes() const noexcept { return _blocks.size() * _block_size; }

    std::size_t size() const noexcept { return _blocks.size(); }

    [[nodiscard]] std::vector<std::byte*> release_blocks() noexcept { return std::move(_blocks); }

    std::span<std::byte*> get_blocks() noexcept { return _blocks; }

    std::span<std::byte> operator[](std::size_t i) const
    {
      return std::span<std::byte>{_blocks.at(i), _block_size};
    }

    std::span<std::byte> at(std::size_t i) const
    {
      return std::span<std::byte>{_blocks.at(i), _block_size};
    }

    std::size_t block_size() const noexcept { return _block_size; }

    bool grow_by(std::size_t additional_bytes) noexcept
    {
      std::vector<std::byte*> blocks;
      try {
        blocks = _mr->allocate_multiple_blocks_internal(additional_bytes, _tracker.get());
        _blocks.insert(_blocks.end(), blocks.begin(), blocks.end());
        return true;
      } catch (const std::exception&) {
        // A failed insert leaves _blocks unchanged: give back what this call took, with its
        // byte and reservation accounting (nothing to give back if the allocation threw).
        if (!blocks.empty()) { _mr->return_allocated_chunks(blocks, _tracker.get()); }
        return false;
      }
    }

    /// Return excess blocks beyond `needed_bytes`, freeing them back to the memory pool.
    /// This allows the scan to pre-allocate for the worst case but release unused blocks
    /// after the actual data size is known.
    void trim_to(std::size_t needed_bytes) noexcept
    {
      if (!_mr || _blocks.empty()) return;
      std::size_t needed_blocks = (needed_bytes + _block_size - 1) / _block_size;
      if (needed_blocks >= _blocks.size()) return;
      // Return the tail in place, then drop it; neither step allocates.
      _mr->return_allocated_chunks(std::span<std::byte* const>(_blocks).subspan(needed_blocks),
                                   _tracker.get());
      _blocks.resize(needed_blocks);
    }

   private:
    multiple_blocks_allocation(fixed_size_host_memory_resource* m,
                               std::shared_ptr<reservation_tracker> tracker) noexcept
      : _mr(m), _block_size(m ? m->get_block_size() : 0), _tracker(std::move(tracker))
    {
    }

    std::vector<std::byte*> _blocks;
    fixed_size_host_memory_resource* _mr;
    std::size_t _block_size;
    // The accounting of the reservation it was allocated under (null for none), held directly so
    // that settling needs no lookup.  The reservation may be released before this allocation: the
    // tracker then says so, and the blocks go back as unreserved.
    std::shared_ptr<reservation_tracker> _tracker;
  };

  using fixed_multiple_blocks_allocation = std::unique_ptr<multiple_blocks_allocation>;

  /**
   * @brief Construct with custom upstream resource.
   *
   * @param device_id The device ID associated with this resource
   * @param upstream_mr Upstream memory resource to use
   * @param mem_limit The memory limit for reservations
   * @param capacity The total capacity of the resource
   * @param block_size Size of each block in bytes
   * @param pool_size Number of blocks to pre-allocate
   * @param initial_pools Number of pools to pre-allocate
   * @param initial_pool_threads Threads that allocate the initial pools. Above 1, @p upstream_mr
   *        is called concurrently, so it must be thread-safe.
   * @param shards Number of shards; 0 picks <tt>min(bit_ceil(hardware_concurrency), 64,
   *        bit_floor(max_slabs))</tt> (see get_max_slabs()), so a small resource does not get
   *        more shards than slabs.  An explicit value is kept; values above 1024 are treated as
   *        1024.  A thread uses shard <tt>thread index % shards</tt>, its index being assigned
   *        process-wide on first use and never reused.
   *        Each shard keeps up to two credit chunks of bytes counted as allocated but not handed
   *        out (a chunk is <tt>max(block_size, min(32 * block_size, 16 MiB))</tt>), so that its
   *        allocations need not touch the shared byte counter; get_total_allocated_bytes() and
   *        get_available_memory() leave the credits out, and an allocation or reservation that
   *        would exceed the capacity or limit only because of credits takes them back first.
   *        Spending credit is checked against the capacity (allocations) and the limit
   *        (reservations) like any other charge, also when @p mem_limit exceeds @p capacity.
   *        When <tt>min(capacity, mem_limit)</tt> is not larger than <tt>shards * 2</tt> chunks,
   *        credits are never kept and every charge is exact.
   *
   * The slab index is sized here, for at most
   * <tt>initial_pools + ceil(max(capacity, mem_limit) / (block_size * pool_size)) + 1</tt> slabs,
   * clamped to 2^20 slabs; its memory (per slab: 64 bytes of state for up to 384 blocks per slab,
   * 4 bytes for its owner, 40 bytes for the pointer lookup and its base; per shard one bit per
   * slab and a 64-byte reader counter of the lookup) is allocated up front.  If the clamp applies
   * (a capacity of more than 2^20 slabs, e.g. 64 KiB blocks, one per slab and 64 GiB or more),
   * growth stops with rmm::out_of_memory at 2^20 slabs, below the capacity: choose a larger pool
   * size for such capacities.
   */
  explicit fixed_size_host_memory_resource(int device_id,
                                           rmm::device_async_resource_ref upstream_mr,
                                           std::size_t mem_limit,
                                           std::size_t capacity,
                                           std::size_t block_size    = default_block_size,
                                           std::size_t pool_size     = default_pool_size,
                                           std::size_t initial_pools = default_initial_number_pools,
                                           std::size_t initial_pool_threads = 1,
                                           std::size_t shards               = 0);

  // Disable copy and move
  fixed_size_host_memory_resource(const fixed_size_host_memory_resource&)            = delete;
  fixed_size_host_memory_resource& operator=(const fixed_size_host_memory_resource&) = delete;
  fixed_size_host_memory_resource(fixed_size_host_memory_resource&&)                 = delete;
  fixed_size_host_memory_resource& operator=(fixed_size_host_memory_resource&&)      = delete;

  /**
   * @brief Destructor - frees all allocated blocks.
   */
  ~fixed_size_host_memory_resource();

  /**
   * @brief Bytes charged: live allocations beyond their reservations, plus the reservations,
   * plus get_unbacked_bytes().
   *
   * The shards' byte credits are not included.  Exact when no call is in flight.
   */
  [[nodiscard]] std::size_t get_total_allocated_bytes() const noexcept;

  /**
   * @brief Bytes currently materialized in allocated blocks, with or without active reservations.
   */
  [[nodiscard]] std::size_t get_total_materialized_bytes() const noexcept;

  /**
   * @brief Allocated/materialized bytes not currently covered by any active reservation.
   */
  [[nodiscard]] std::size_t get_total_unclaimed_bytes() const noexcept;

  /**
   * @brief Sum of expected residual bytes across active reservations — memory expected to remain
   * alive after those reservations are released.
   */
  [[nodiscard]] std::size_t get_expected_residual_reserved_bytes() const noexcept;

  /**
   * @brief The capacity minus get_total_allocated_bytes().
   *
   * After a failed growth this is what the mapped slabs can still supply (see
   * get_unbacked_bytes()).
   */
  [[nodiscard]] std::size_t get_available_memory() const noexcept;

  /**
   * @brief Bytes of the capacity the upstream resource could not supply.
   *
   * 0 until a growth fails.  When the upstream throws (or returns null) while the pool grows
   * towards its capacity, the allocation still throws, an error is logged, and from then on
   * <tt>capacity - mapped slabs' bytes</tt> stay charged as allocated, so that
   * get_available_memory(), get_total_allocated_bytes() and the capacity and limit checks of
   * allocations and reservations reflect the memory that is actually there.  The slabs mapped at
   * that point are kept (neither the release policy nor release_free_slabs() gives them back),
   * so the charge stays exact.  A later growth that succeeds (only an allocation under a
   * reservation granted before the failure can need one) lowers it by the slab it adds; once
   * the mapped slabs cover the capacity it is 0 and the slabs are no longer kept.  Reservations
   * granted before the failure keep their size and may still fail to allocate.
   */
  [[nodiscard]] std::size_t get_unbacked_bytes() const noexcept;

  /**
   * @brief Get the block size.
   *
   * @return std::size_t The size of each block in bytes
   */
  [[nodiscard]] std::size_t get_block_size() const noexcept;

  /**
   * @brief Advertise the per-allocation chunk size for chunked-allocator probes.
   *
   * Implements `chunked_resource_info::max_chunk_bytes()` by forwarding to `get_block_size()`.
   */
  [[nodiscard]] std::size_t max_chunk_bytes() const override { return get_block_size(); }

  /**
   * @brief Get the number of free blocks.
   *
   * @return std::size_t Number of available blocks
   */
  [[nodiscard]] std::size_t get_free_blocks() const noexcept;

  /**
   * @brief Get the total number of blocks in the pool.
   *
   * @return std::size_t Total number of blocks
   */
  [[nodiscard]] std::size_t get_total_blocks() const noexcept;

  /**
   * @brief Get the upstream memory resource.
   *
   * @return rmm::device_async_resource_ref Reference to the upstream resource
   */
  [[nodiscard]] rmm::device_async_resource_ref get_upstream_resource() noexcept;

  /**
   * @brief Get total reserved bytes.
   * @return return total reserved bytes in the fixed memory resource
   */
  [[nodiscard]] std::size_t get_total_reserved_bytes() const noexcept;

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param notifier used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after the reservation is
   *        released (defaults to the block-aligned reservation size, clamped to it)
   */
  std::unique_ptr<reserved_arena> reserve(
    std::size_t bytes,
    std::unique_ptr<event_notifier> notifier     = nullptr,
    std::optional<std::size_t> expected_residual = std::nullopt);

  /**
   * @brief makes reservations upto the given size
   * @param bytes the size of reservation
   * @param notifier used to hook callbacks for when the reservation is released
   * @param expected_residual optional expected bytes remaining live after the reservation is
   *        released (defaults to the granted reservation size, clamped to it)
   */
  std::unique_ptr<reserved_arena> reserve_upto(
    std::size_t bytes,
    std::unique_ptr<event_notifier> notifier     = nullptr,
    std::optional<std::size_t> expected_residual = std::nullopt);

  /**
   * @brief the number of active reservation
   */
  std::size_t get_active_reservation_count() const noexcept;

  /**
   * @brief Shrink a reservation of this resource to @p bytes (rounded up to whole blocks).
   *
   * Unlike reservation::shrink_to_fit(), the new size is the caller's choice: it may leave
   * unused room in the reservation, or be smaller than what is allocated under it.  Bytes
   * allocated past the new end stay allocated and become ordinary charged bytes, exactly as if
   * they had been allocated past the end of the reservation to begin with.  A size at or above
   * the current one changes nothing.  Never throws on accounting; allocation-free.
   *
   * @param res A live reservation of this resource
   * @param bytes The size to shrink to
   * @return The reservation's size afterwards
   * @throws std::invalid_argument if @p res is not a reservation of a host resource
   */
  std::size_t shrink_reservation_to(reservation& res, std::size_t bytes);

  /**
   * @brief Allocate multiple blocks to satisfy a large allocation request.
   *
   * This method allocates the minimum number of blocks needed to satisfy the requested size.
   * The blocks are returned as a RAII wrapper that automatically deallocates all blocks
   * when it goes out of scope, preventing memory leaks.
   *
   * @param total_bytes Total size in bytes to allocate across multiple blocks
   * @param res Optional reservation to allocate from
   * @return multiple_blocks_allocation RAII wrapper for the allocated blocks
   * @throws rmm::out_of_memory if the request does not fit in the resource's capacity or the
   *         pool cannot supply the blocks
   * @throws std::runtime_error if @p res is not a live reservation of this resource
   * @throws std::bad_alloc if the bookkeeping or the wrapper cannot be allocated.  Whatever the
   *         upstream resource throws when a pool expansion fails propagates unchanged (e.g.
   *         rmm::bad_alloc).  On any throw the blocks and accounting this call took are given
   *         back.
   */
  [[nodiscard]] fixed_multiple_blocks_allocation allocate_multiple_blocks(
    std::size_t total_bytes, reservation* res = nullptr);

  /**
   * @brief Return blocks taken out of an allocation with `release_blocks()`.
   *
   * Settles them as the allocation's destructor would: bytes still inside @p res stay charged
   * to it and only the excess is credited back.  Allocation-free, so it is safe on paths that
   * must not fail.
   *
   * @param blocks Blocks allocated from this resource and not returned since
   * @param res The reservation they were allocated under.  Null, or anything other than a live
   *        reservation of this resource, credits all their bytes back.
   */
  void return_blocks(std::span<std::byte* const> blocks, reservation* res = nullptr) noexcept;

  /**
   * @brief Gets the peak total allocated bytes across all streams.
   *
   * Exact while one thread uses the resource; with several, it may exceed the true peak by at
   * most the byte credits other shards held at the time (see the constructor's @c shards).
   *
   * @return The peak total allocated bytes
   */
  std::size_t get_peak_total_allocated_bytes() const;

  /**
   * @brief Give completely free slabs back upstream, rightmost first.
   *
   * Releases a slab only while at least @p keep_free_bytes of free blocks remain afterwards.
   * Ignores the policy's @c min_slabs, but keeps the slabs mapped when a growth failed (see
   * get_unbacked_bytes()).  Waits for a concurrent growth or release to finish, but
   * never for allocations or returns, which keep running.  The memory goes upstream after the
   * growth lock is released, so growth by other threads does not wait for the upstream's
   * deallocation.  Blocks must not be returned while GPU work may still use them, since their
   * slab can go upstream here (see slab_release_policy).
   *
   * @param keep_free_bytes Free bytes to keep
   * @return The bytes this call gave back upstream.  With the automatic policy on, a policy run
   *         deferred to this call (it holds the growth lock) may release more, not counted here.
   */
  std::size_t release_free_slabs(std::size_t keep_free_bytes = 0);

  /**
   * @brief Set the automatic slab release policy (any thread, any time).
   *
   * Turning the policy on runs it once immediately, unless another thread is growing or releasing
   * (which then runs it): completely free slabs may go back upstream synchronously, calling the
   * upstream's deallocate (see slab_release_policy).  So, like a return with the policy on, it
   * must not be called inside a CUDA host callback.
   */
  void set_slab_release_policy(slab_release_policy const& policy) noexcept;

  /// The automatic slab release policy, with @c retain_free_bytes and @c min_slabs resolved.
  [[nodiscard]] slab_release_policy get_slab_release_policy() const noexcept;

  /// A snapshot of the slabs (allocates the histogram).
  [[nodiscard]] slab_stats get_slab_stats() const;

  /// Blocks per slab (the pool size).
  [[nodiscard]] std::size_t get_blocks_per_slab() const noexcept { return _pool_size; }

  /// Most slabs the resource can map at once (fixed at construction from capacity and limit).
  [[nodiscard]] std::size_t get_max_slabs() const noexcept;

  /// Number of shards (fixed at construction).
  [[nodiscard]] std::size_t get_shard_count() const noexcept;

  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t));

  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept;

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    auto* ptr = allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
    ::cuda::stream_ref{cudaStream_t{cudaStreamDefault}}.sync();
    return ptr;
  }

  void deallocate_sync(void* ptr,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, ptr, bytes, alignment);
    CUCASCADE_ASSERT_CUDA_SUCCESS(::cudaStreamSynchronize(cudaStreamDefault));
  }

  [[nodiscard]] bool operator==(fixed_size_host_memory_resource const& other) const noexcept;

  friend void get_property(fixed_size_host_memory_resource const&,
                           ::cuda::mr::device_accessible) noexcept
  {
  }

 protected:
  /**
   * @brief grows reservation by a `bytes` size
   * @param res current_reservation
   * @param bytes the size of reservation
   */
  bool grow_reservation_by(reserved_arena& res, std::size_t bytes);

  /**
   * @brief grows reservation by a `bytes` size
   * @param res current_reservation
   */
  void shrink_reservation_to_fit(reserved_arena& res);

  bool do_reserve(std::size_t bytes, std::size_t mem_limit);

  std::size_t do_reserve_upto(std::size_t bytes, std::size_t mem_limit);

 private:
  /// Create the accounting of a new reservation (called by its constructor).
  std::shared_ptr<reservation_tracker> make_reservation_tracker(chunked_reserved_area& arena);

  /**
   * @brief Allocate @p n_pools pools from upstream on up to @p n_threads threads, for the
   * constructor.
   *
   * Pinning is dominated by faulting in and zeroing pages, which the upstream does in the
   * calling thread; spreading the pools over threads overlaps that work. On failure, frees
   * every pool allocated so far and rethrows.
   */
  void expand_pools_parallel(std::size_t n_pools, std::size_t n_threads);

  /**
   * @brief registers reservation with the memory resource
   * @param res reserved bytes that is registered with the memory resource
   */
  void register_reservation(chunked_reserved_area* res);

  /**
   * @brief release reservation and returns the unused bytes to back to the memory resource
   * @param res reserved bytes that is registered with the memory resource
   */
  void release_reservation(chunked_reserved_area* res);

  // Byte accounting (design comment, 6).  "Locked" members need the named shard's lock held.

  /// The calling thread's shard.
  [[nodiscard]] std::size_t own_shard() const noexcept;
  /// Whether credits are being reclaimed or kept off (read under a shard lock).
  [[nodiscard]] bool draining() const noexcept;
  /// Sum of the shards' byte credits (lock-free).
  [[nodiscard]] std::size_t credit_held() const noexcept;
  /// Raise the peak to @p counter - @p own_credit (shard @p sid locked).
  void note_peak(std::size_t sid, std::size_t counter, std::size_t own_credit) noexcept;
  /// Subtract @p bytes from the counter; clears the sticky drain flag when far enough below
  /// the bounds.  @return The counter after
  std::size_t subtract_bytes(std::size_t bytes) noexcept;
  /// Move every shard's credit back to the counter (no shard lock held).
  void drain_credits() noexcept;

  /// Charge @p bytes against the capacity through shard @p sid's credit (locked).
  /// @return false if the capacity does not allow it (nothing changed)
  bool charge_locked(std::size_t sid, std::size_t bytes) noexcept;
  /// After charge_locked() failed and @p sid's lock was dropped: reclaim every credit and
  /// charge again.  Returns with the lock held, or throws rmm::out_of_memory without it.
  void charge_after_drain(std::size_t sid, std::size_t bytes);
  /// Charge @p bytes (not an allocation's blocks: the part of a reserved one beyond its
  /// reservation) through the calling thread's shard.  @throws rmm::out_of_memory
  void charge_bytes(std::size_t bytes);
  /// Charge an allocation of @p bytes (whole blocks) under @p tracker.
  void charge(reservation_tracker& tracker, std::size_t bytes);
  /// Reserve @p bytes against @p limit, using shard @p sid's credit first (locked).
  bool reserve_locked(std::size_t sid, std::size_t bytes, std::size_t limit) noexcept;
  /// Reserve up to @p bytes against @p limit, using shard @p sid's credit first (locked).
  std::size_t reserve_upto_locked(std::size_t sid, std::size_t bytes, std::size_t limit) noexcept;
  /// Credit @p bytes to shard @p sid (locked).
  void credit_locked(std::size_t sid, std::size_t bytes) noexcept;
  /// Credit @p bytes through the calling thread's shard.
  void credit_bytes(std::size_t bytes) noexcept;
  /// Credit @p bytes (whole blocks) given back under @p tracker (null: unreserved).
  void credit(reservation_tracker* tracker, std::size_t bytes) noexcept;

  // Blocks (design comment, 3 to 5).

  /// Take @p n blocks for shard @p sid into @p out (which has room for them), growing if the
  /// free ones are too few.  Entered with @p sid's lock held; leaves without it.  On a throw,
  /// @p out holds the blocks taken so far.
  void take_blocks(std::size_t sid, std::size_t n, std::vector<std::byte*>& out);
  /// Take up to @p n blocks for shard @p sid: its own slabs, the pool, then other shards (no lock
  /// held).  @return The number taken
  std::size_t search_blocks(std::size_t sid, std::size_t n, std::vector<std::byte*>& out) noexcept;
  /// Take up to @p n blocks from other shards for shard @p sid (no lock held).
  std::size_t steal_blocks(std::size_t sid, std::size_t n, std::vector<std::byte*>& out) noexcept;
  /// Take @p n blocks under the growth lock, adding slabs while none is free (no lock held).
  void grow_blocks(std::size_t sid, std::size_t n, std::vector<std::byte*>& out);
  /// After a failed growth: charge the capacity the mapped slabs do not cover as allocated
  /// and keep those slabs mapped; after a later growth, lower that charge.  The growth lock is
  /// held.  @return Whether the charge rose
  bool settle_unbacked_locked() noexcept;
  /// Log a growth failure recorded by settle_unbacked_locked(), once (no lock held).
  void log_growth_failure() noexcept;
  /// Put @p blocks back, and credit @p bytes_to_credit to the shard of the last of them.
  /// @return Whether a slab went to the pool for the automatic release policy.
  bool give_back_blocks(std::span<std::byte* const> blocks, std::size_t bytes_to_credit) noexcept;

  /// Apply the automatic release policy now if no growth or release is running, else leave it to
  /// the thread that holds the growth lock (never waits).
  void maybe_release_slabs() noexcept;

  /// Hand the shards' completely free slabs to the pool, then unmap pool slabs, rightmost first,
  /// while at least @p keep_free_bytes of free blocks remain and more than @p min_slabs slabs are
  /// mapped; their memory goes into @p batch.  The growth lock is held.
  /// @return Whether it stopped because @p batch is full (more slabs may be releasable)
  bool release_slabs_locked(std::size_t keep_free_bytes,
                            std::size_t min_slabs,
                            release_batch& batch) noexcept;

  /// release_slabs_locked() with the automatic policy's parameters, if the policy is on.
  bool release_by_policy_locked(release_batch& batch) noexcept;

  /// Give the memory of the slabs in @p batch back upstream and empty it (no lock held).
  void deallocate_released(release_batch& batch) noexcept;

  /// Leave a growth section: run a deferred automatic release, unlock, deallocate @p batch.
  void leave_growth_section(std::unique_lock<std::mutex>& lock, release_batch& batch) noexcept;

  /**
   * @brief Put allocated blocks back and credit their bytes.
   *
   * Bytes still inside the reservation stay charged to it; only the excess is credited back.
   * Allocation-free; takes the owning shards' locks and the reservation's own lock, never the
   * growth lock.
   *
   * @param chunks blocks allocated from this resource
   * @param tracker the accounting of the reservation they were allocated under, or null.  A
   * reservation released since then (or one of another resource) credits everything back.
   */
  void return_allocated_chunks(std::span<std::byte* const> chunks,
                               reservation_tracker* tracker) noexcept;

  /**
   * @brief Allocate multiple blocks to satisfy a large allocation request.
   *
   * This method allocates the minimum number of blocks needed to satisfy the requested size.
   * The caller owns the returned blocks and must give them back with
   * return_allocated_chunks() under the same reservation.
   *
   * @param total_bytes Total size in bytes to allocate across multiple blocks
   * @param tracker the accounting of the reservation to allocate from, or null
   * @return The allocated blocks
   * @throws rmm::out_of_memory if the request does not fit in the resource's capacity or the
   *         pool cannot supply the blocks
   * @throws std::runtime_error if @p tracker is not a live reservation of this resource
   * @throws std::bad_alloc if the bookkeeping cannot grow.  Whatever the upstream resource
   *         throws when a pool expansion fails propagates unchanged (e.g. rmm::bad_alloc).
   *         On any throw the blocks and accounting this call took are given back.
   */
  [[nodiscard]] std::vector<std::byte*> allocate_multiple_blocks_internal(
    std::size_t total_bytes, reservation_tracker* tracker);

  /// allocate_multiple_blocks_internal() without its NVTX range (the callers have one).
  [[nodiscard]] std::vector<std::byte*> allocate_blocks(std::size_t total_bytes,
                                                        reservation_tracker* tracker);

  // Read on every call, written only by the constructor.
  memory_space_id _space_id;
  std::size_t _memory_limit;
  std::size_t _memory_capacity;
  std::size_t _block_size;                      ///< Size of each block
  std::size_t _pool_size;                       ///< Number of blocks in pool
  std::size_t _initial_pools;                   ///< Pools allocated by the constructor
  rmm::device_async_resource_ref _upstream_mr;  ///< Upstream memory resource
  std::unique_ptr<slab_index> _slabs;           ///< Slabs, shards, pool, growth lock

  /// Bytes charged plus the shards' credits.  Written when a shard's credit runs out or
  /// overflows, and by reservations: alone on its cache line, so that those writes do not evict
  /// the fields above from other threads' caches.
  alignas(cache_line_bytes) utils::atomic_bounded_counter<size_t> _allocated_bytes{0};
  /// Written only when the peak rises; off the counter's line.
  alignas(cache_line_bytes) utils::atomic_peak_tracker<size_t> _peak_allocated_bytes{0};
  /// Bit 0: credits are kept off (sticky until the counter falls well below the bounds, or for
  /// good when the bounds leave no room for credits); above it, twice the number of credit
  /// reclaims in progress.  Non-zero: no shard takes or keeps credit (design comment, 6).
  alignas(cache_line_bytes) std::atomic<std::size_t> _drain_state{0};

  /// Capacity the upstream could not supply, charged in _allocated_bytes (see
  /// get_unbacked_bytes()).  Written under the growth lock.
  alignas(cache_line_bytes) std::atomic<std::size_t> _unbacked_bytes{0};
  /// Slabs no release goes below while _unbacked_bytes is non-zero.  Written under the growth
  /// lock.
  std::atomic<std::size_t> _kept_slabs{0};
  /// A growth failure raised _unbacked_bytes and has not been logged yet.
  std::atomic<bool> _growth_failure_unlogged{false};

  // Automatic slab release policy (see slab_release_policy).  Off the lines above.
  alignas(cache_line_bytes) std::atomic<bool> _release_enabled{false};
  std::atomic<std::size_t> _release_retain_bytes{0};
  std::atomic<std::size_t> _release_min_slabs{0};
  /// Set by a return whose automatic release may not have run; cleared by a growth lock holder
  /// that runs the policy (see the design comment, 8).  Off the line above, which every return
  /// reads.
  alignas(cache_line_bytes) std::atomic<bool> _release_pending{false};

  /// Guards _active_reservations and the reservations' sizes (taken by reserve, release, grow,
  /// shrink and the reservation getters; never by allocation or return).
  mutable std::mutex _reservations_mutex;
  std::atomic<std::size_t> _total_reserved_bytes{0};
  std::atomic<std::size_t> _total_expected_residual_bytes{0};
  /// Live reservations by uuid.  Not by address: a released reservation's address can be reused by
  /// a new one.
  std::unordered_map<std::size_t, std::shared_ptr<reservation_tracker>> _active_reservations;
};

using fixed_multiple_blocks_allocation =
  fixed_size_host_memory_resource::fixed_multiple_blocks_allocation;

}  // namespace memory
}  // namespace cucascade
