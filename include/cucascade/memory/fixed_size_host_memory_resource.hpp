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

#include <cuda/memory_resource>

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cucascade {
namespace memory {

// TODO: this doesn't handle multiple numa domains yet. We need to make our own
// pinned allocator that allocates numa local memory and then registers it with cuda

/**
 * @brief A host memory resource that allocates fixed-size blocks using pinned host memory as
 * upstream.
 *
 * This memory resource pre-allocates a pool of fixed-size blocks from the pinned host memory
 * resource and manages them in a free list. Allocations are limited to the configured block size.
 *
 * The pool is allocated as a single large allocation from the upstream resource and then split
 * into individual blocks for efficient memory management and reduced allocation overhead.
 *
 * When the pool is exhausted, it automatically expands by allocating additional blocks from
 * the upstream resource, making it suitable for workloads with varying memory requirements.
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

  struct chunked_reserved_area : public reserved_arena {
    friend class fixed_size_host_memory_resource;

   private:
    /// Passkey restricting unarmed @c chunked_reserved_area construction to
    /// @c fixed_size_host_memory_resource.
    struct unarmed_tag {
      explicit unarmed_tag() = default;
    };

   public:
    explicit chunked_reserved_area(fixed_size_host_memory_resource& mr,
                                   std::size_t bytes,
                                   std::unique_ptr<event_notifier> notify_on_exit) noexcept
      : reserved_arena(static_cast<int64_t>(bytes), std::move(notify_on_exit)),
        _mr(&mr),
        _uuid(create_uid())
    {
    }

    /**
     * @brief Constructs an unarmed @c chunked_reserved_area with a unique identifier, zero size,
     * and no owning resource.
     *
     * Allows @c fixed_size_host_memory_resource::reserve() and
     * @c fixed_size_host_memory_resource::reserve_upto() to allocate the arena and register its
     * identifier in @c _active_reservations before charging accounting counters. Destroying an
     * unarmed arena does not call @c fixed_size_host_memory_resource::release_reservation().
     */
    explicit chunked_reserved_area(unarmed_tag) noexcept
      : reserved_arena(0, nullptr), _mr(nullptr), _uuid(create_uid())
    {
    }

    ~chunked_reserved_area() noexcept
    {
      if (_mr != nullptr) { _mr->release_reservation(this); }
    }

    std::size_t uuid() const noexcept { return _uuid; }

    bool grow_by(std::size_t additional_bytes) final
    {
      return _mr->grow_reservation_by(*this, additional_bytes);
    }

    void shrink_to_fit() final { _mr->shrink_reservation_to_fit(*this); }

   private:
    /**
     * @brief Binds an unarmed @c chunked_reserved_area to @p mr after registration and
     * reservation accounting have been committed.
     *
     * Sets the reported reservation size to @p bytes, transfers @p notify_on_exit to the base
     * @c reserved_arena, and records @p mr so destruction calls
     * @c fixed_size_host_memory_resource::release_reservation().
     *
     * @param mr The @c fixed_size_host_memory_resource that admitted and registered the
     *        reservation.
     * @param bytes The number of reserved bytes committed in @p mr.
     * @param notify_on_exit The @c event_notifier to post when this @c chunked_reserved_area is
     *        destroyed, or null.
     */
    void arm(fixed_size_host_memory_resource& mr,
             std::size_t bytes,
             std::unique_ptr<event_notifier> notify_on_exit) noexcept
    {
      set_size(static_cast<int64_t>(bytes));
      set_notifier(std::move(notify_on_exit));
      _mr = &mr;
    }

    static std::size_t create_uid() noexcept
    {
      static std::atomic<std::size_t> uid_counter{0};
      return uid_counter.fetch_add(1) + 1;
    }

    fixed_size_host_memory_resource* _mr;
    const std::size_t _uuid;
  };

  /**
   * @brief Simple RAII wrapper for multiple block allocations.
   */
  struct multiple_blocks_allocation {
    static std::unique_ptr<multiple_blocks_allocation> empty()
    {
      return std::unique_ptr<multiple_blocks_allocation>(
        new multiple_blocks_allocation(nullptr, no_reservation_uuid));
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
        std::addressof(m), arena != nullptr ? arena->uuid() : no_reservation_uuid));
      allocation->_blocks = std::move(b);  // cannot throw
      return allocation;
    }

    ~multiple_blocks_allocation()
    {
      if (_mr && !_blocks.empty()) { _mr->return_allocated_chunks(_blocks, _reserved_uuid); }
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
        blocks = _mr->allocate_multiple_blocks_internal(additional_bytes, _reserved_uuid);
        _blocks.insert(_blocks.end(), blocks.begin(), blocks.end());
        return true;
      } catch (const std::exception&) {
        // A failed insert leaves _blocks unchanged: give back what this call took, with its
        // byte and reservation accounting (nothing to give back if the allocation threw).
        if (!blocks.empty()) { _mr->return_allocated_chunks(blocks, _reserved_uuid); }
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
                                   _reserved_uuid);
      _blocks.resize(needed_blocks);
    }

   private:
    multiple_blocks_allocation(fixed_size_host_memory_resource* m,
                               std::size_t reservation_uuid) noexcept
      : _mr(m), _block_size(m ? m->get_block_size() : 0), _reserved_uuid(reservation_uuid)
    {
    }

    std::vector<std::byte*> _blocks;
    fixed_size_host_memory_resource* _mr;
    std::size_t _block_size;
    // The reservation it was allocated under, by uuid (no_reservation_uuid for none).  The
    // reservation may be released before this allocation, and its address reused by a new one: a
    // uuid is never reused.
    std::size_t _reserved_uuid;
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
   */
  explicit fixed_size_host_memory_resource(int device_id,
                                           ::cuda::mr::device_resource_ref upstream_mr,
                                           std::size_t mem_limit,
                                           std::size_t capacity,
                                           std::size_t block_size    = default_block_size,
                                           std::size_t pool_size     = default_pool_size,
                                           std::size_t initial_pools = default_initial_number_pools,
                                           std::size_t initial_pool_threads = 1);

  // Disable copy and move
  fixed_size_host_memory_resource(const fixed_size_host_memory_resource&)            = delete;
  fixed_size_host_memory_resource& operator=(const fixed_size_host_memory_resource&) = delete;
  fixed_size_host_memory_resource(fixed_size_host_memory_resource&&)                 = delete;
  fixed_size_host_memory_resource& operator=(fixed_size_host_memory_resource&&)      = delete;

  /**
   * @brief Destructor - frees all allocated blocks.
   */
  ~fixed_size_host_memory_resource();

  [[nodiscard]] std::size_t get_total_allocated_bytes() const noexcept
  {
    return _allocated_bytes.load();
  }

  /**
   * @brief return the total available memory in the memory resource
   */
  [[nodiscard]] std::size_t get_available_memory() const noexcept;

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
   * @return ::cuda::mr::device_resource_ref Reference to the upstream resource
   */
  [[nodiscard]] ::cuda::mr::device_resource_ref get_upstream_resource() noexcept;

  /**
   * @brief Get total reserved bytes.
   * @return return total reserved bytes in the fixed memory resource
   */
  [[nodiscard]] std::size_t get_total_reserved_bytes() const noexcept;

  /**
   * @brief makes reservations
   * @param bytes the size of reservation
   * @param notifier used to hook callbacks for when the reservation is released
   */
  std::unique_ptr<reserved_arena> reserve(std::size_t bytes,
                                          std::unique_ptr<event_notifier> notifier = nullptr);

  /**
   * @brief makes reservations upto the given size
   * @param bytes the size of reservation
   * @param notifier used to hook callbacks for when the reservation is released
   */
  std::unique_ptr<reserved_arena> reserve_upto(std::size_t bytes,
                                               std::unique_ptr<event_notifier> notifier = nullptr);

  /**
   * @brief the number of active reservation
   */
  std::size_t get_active_reservation_count() const noexcept;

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
   * @return The peak total allocated bytes
   */
  std::size_t get_peak_total_allocated_bytes() const;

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
  /**
   * @brief Expand the pool by allocating more blocks from upstream.
   *
   * Allocates a new chunk of blocks and adds them to the free list.
   */
  void expand_pool();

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
   * @brief Make room in the bookkeeping for @p n_new_pools more pools.
   *
   * Called before their upstream memory is taken, so a failure here leaves nothing behind and
   * add_pool() cannot fail afterwards.  Keeps the @c _free_blocks capacity invariant.
   *
   * @throws std::bad_alloc if the bookkeeping vectors cannot grow
   * @throws std::length_error if the new capacity exceeds their maximum size
   */
  void reserve_for_pools(std::size_t n_new_pools);

  /// Add one upstream allocation of @c _block_size * @c _pool_size bytes to the free list.
  /// The room for it was made by reserve_for_pools().
  void add_pool(void* large_allocation) noexcept;

  /**
   * @brief release reservation and returns the unused bytes to back to the memory resource
   * @param res reserved bytes that is registered with the memory resource
   */
  void release_reservation(chunked_reserved_area* res);

  /**
   * @brief Put allocated blocks back on the free list and credit their bytes.
   *
   * Bytes still inside @p res stay charged to it; only the excess is credited back.
   * Allocation-free: the free list already has room for every block (see @c _free_blocks).
   *
   * @param chunks blocks allocated from this resource
   * @param reservation_uuid uuid of the reservation they were allocated under, or
   * no_reservation_uuid. A reservation released since then is no longer registered: the blocks go
   * back as unreserved.
   */
  void return_allocated_chunks(std::span<std::byte* const> chunks,
                               std::size_t reservation_uuid) noexcept;

  /**
   * @brief Allocate multiple blocks to satisfy a large allocation request.
   *
   * This method allocates the minimum number of blocks needed to satisfy the requested size.
   * The caller owns the returned blocks and must give them back with
   * return_allocated_chunks() under the same reservation.
   *
   * @param total_bytes Total size in bytes to allocate across multiple blocks
   * @param reservation_uuid uuid of the reservation to allocate from, or no_reservation_uuid
   * @return The allocated blocks
   * @throws rmm::out_of_memory if the request does not fit in the resource's capacity or the
   *         pool cannot supply the blocks
   * @throws std::runtime_error if @p reservation_uuid is not a live reservation
   * @throws std::bad_alloc if the bookkeeping cannot grow.  Whatever the upstream resource
   *         throws when a pool expansion fails propagates unchanged (e.g. rmm::bad_alloc).
   *         On any throw the blocks and accounting this call took are given back.
   */
  [[nodiscard]] std::vector<std::byte*> allocate_multiple_blocks_internal(
    std::size_t total_bytes, std::size_t reservation_uuid);

  memory_space_id _space_id;
  std::size_t _memory_limit;
  std::size_t _memory_capacity;
  std::size_t _block_size;                       ///< Size of each block
  std::size_t _pool_size;                        ///< Number of blocks in pool
  ::cuda::mr::device_resource_ref _upstream_mr;  ///< Upstream memory resource
  std::vector<void*> _allocated_blocks;          ///< All allocated blocks
  /// Currently free blocks.  Invariant: `capacity() >= _allocated_blocks.size() * _pool_size`,
  /// room for every block the resource owns, so returning blocks never allocates.
  /// reserve_for_pools() keeps it before a pool's upstream memory is taken.
  std::vector<void*> _free_blocks;
  mutable std::mutex _mutex;
  utils::atomic_bounded_counter<size_t> _allocated_bytes{0};
  utils::atomic_peak_tracker<size_t> _peak_allocated_bytes{0};

  struct allocation_tracker {
    explicit allocation_tracker(chunked_reserved_area* a) : arena(a) {}

    chunked_reserved_area* const arena;  ///< alive while it is registered
    std::atomic<int64_t> allocated_bytes{0};
  };
  /// Live reservations by uuid.  Not by address: a released reservation's address can be reused by
  /// a new one.
  std::unordered_map<std::size_t, allocation_tracker> _active_reservations;
};

using fixed_multiple_blocks_allocation =
  fixed_size_host_memory_resource::fixed_multiple_blocks_allocation;

}  // namespace memory
}  // namespace cucascade
