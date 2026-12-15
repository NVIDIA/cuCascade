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

#include <cucascade/memory/detail/host_reservation_ledger_decl.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace cucascade {
namespace memory {

class pinned_host_pool_memory_resource;

/// GLOSSARY:
/// - slab: a fixed-size block allocator for pinned host memory layered on a
///         @c pinned_host_pool_memory_resource.
/// - chunk: a contiguous allocation of pinned host memory drawn from @c
///          pinned_host_pool_memory_resource.
/// - block: a fixed-size aligned slice of a chunk, handed out by @c pinned_host_slab_resource.

/**
 * @brief Optional configuration settings for a @c pinned_host_slab_resource, fixed at construction.
 */
struct pinned_host_slab_options {
  /**
   * @brief Number of fixed-size blocks carved out of each pool chunk; must be non-zero.
   */
  std::size_t blocks_per_chunk = 128;

  /**
   * @brief Byte alignment of every block pointer; must be a power of two at least @c
   * pinned_host_pool_memory_resource::pool_alignment (256).
   */
  std::size_t block_alignment = 4096;

  /**
   * @brief Optional @c host_reservation_ledger backed by the same @c
   * pinned_host_pool_memory_resource for block-byte admission accounting; when @c std::nullopt, the
   * slab performs no ledger accounting.
   *
   * Include @c <cucascade/memory/host_reservation_ledger.hpp> when constructing a
   * @c host_reservation_ledger or calling its reservation methods; @c pinned_host_slab_resource.hpp
   * pulls only the lightweight ledger handle declaration so host-only translation units stay free
   * of CUDA headers.
   *
   * Slab construction verifies that @c ledger is backed by the same pool as the slab, not that no
   * other ledger exists over that pool. To enforce a single shared reservation budget on a pool,
   * construct one @c host_reservation_ledger per @c pinned_host_pool_memory_resource and pass
   * copies of that handle to every @c pinned_host_slab_resource sharing it.
   */
  std::optional<host_reservation_ledger> ledger{};
};

//===--------------------------------------------------------------------------------------===//
// pinned_host_slab_resource
//===--------------------------------------------------------------------------------------===//
/**
 * @brief Fixed-size block allocator for pinned host memory layered on a @c
 * pinned_host_pool_memory_resource.
 *
 * A @c pinned_host_slab_resource sub-allocates fixed-size aligned blocks out of contiguous chunks
 * drawn from an underlying @c pinned_host_pool_memory_resource on demand. Unlike @c
 * pinned_host_pool_memory_resource, it is not an RMM stream-ordered byte resource: callers request
 * non-contiguous @c block_handle spans wrapped in an RAII @c allocation via @c allocate_blocks, or
 * detach individual handles via @c allocation::release_blocks and return them explicitly via @c
 * return_blocks. When @c pinned_host_slab_options::ledger supplies a @c host_reservation_ledger
 * over the same @c pinned_host_pool_memory_resource, block allocations and returns are charged and
 * credited in whole-block multiples against that ledger; multiple @c pinned_host_slab_resource
 * instances on one pool may share a single @c host_reservation_ledger.
 *
 * Handle copies are cheap values sharing one underlying slab implementation (chunks, free lists,
 * counters, private stream, optional @c host_reservation_ledger handle, and backing @c
 * pinned_host_pool_memory_resource handle) and compare equal via @c operator==; distinct slabs
 * compare unequal, even when backed by the same @c pinned_host_pool_memory_resource. A moved-from
 * @c pinned_host_slab_resource may only be assigned to or destroyed. All operations on a live
 * handle are thread-safe.
 *
 * Chunk growth and slab teardown execute on a private non-blocking stream bound to the retained
 * primary context of the lowest device id in @c
 * pinned_host_pool_memory_resource::accessing_devices(), restoring the calling thread's prior CUDA
 * context and current device (including having no active context). Each live chunk reserves
 *   @c chunk_bytes() + @c block_alignment - @c pinned_host_pool_memory_resource::pool_alignment
 * bytes from the backing pool so the chunk base can be aligned to @c block_alignment; sizing a pool
 * for @c K live chunks requires
 *   @c max_pool_bytes >= @c K * ( @c chunk_bytes() +
 *                                 @c block_alignment -
 *                                 @c pinned_host_pool_memory_resource::pool_alignment ).
 * All blocks detached via @c allocation::release_blocks must be returned via @c return_blocks
 * before the last @c pinned_host_slab_resource or @c allocation referencing the slab is destroyed,
 * and any GPU or asynchronous I/O work touching slab memory must finish before its blocks are
 * returned or destroyed.
 */
class pinned_host_slab_resource {
 private:
  class impl;

 public:
  /// Identifies the ledger balance charged for a group of blocks.
  using charge_token = host_reservation_ledger::charge_token;

  //===--------------------------------------------------------------------------------------===//
  // pinned_host_slab_resource::block_handle
  //===--------------------------------------------------------------------------------------===//
  /**
   * @brief Trivially copyable token naming one fixed-size pinned block within a @c
   * pinned_host_slab_resource.
   *
   * Default construction yields a null handle (@c data() == @c nullptr) suitable for empty
   * fixed-sizslots; non-null handles can only be minted by @c pinned_host_slab_resource.
   * Passing
   *  - a default-constructed handle,
   *  - a handle belonging to another slab, or
   *  - a handle whose block has already been returned to @c return_blocks
   * is undefined behavior.
   */
  class block_handle {
   public:
    /**
     * @brief Constructs a null block handle.
     */
    constexpr block_handle() noexcept = default;

    /**
     * @brief Returns the aligned start address of the block, or @c nullptr if null.
     *
     * @return Pointer to @c block_size() pinned bytes, or @c nullptr.
     */
    [[nodiscard]] constexpr std::byte* data() const noexcept { return _data; }

   private:
    friend class pinned_host_slab_resource;
    friend class impl;

    constexpr block_handle(std::byte* data, std::size_t slot) noexcept : _data{data}, _slot{slot} {}

    std::byte* _data{nullptr};
    std::size_t _slot{0};
  };

  //===--------------------------------------------------------------------------------------===//
  // pinned_host_slab_resource::allocation
  //===--------------------------------------------------------------------------------------===//
  /**
   * @brief Move-only RAII owner of zero or more @c block_handle tokens allocated from a @c
   * pinned_host_slab_resource.
   *
   * Destroying or move-assigning over a non-empty @c allocation returns its blocks to the
   * originating slab and, when the slab is wired to a @c host_reservation_ledger, credits those
   * block bytes without heap allocation. Every @c allocation returned by @c allocate_blocks
   * (including @c allocate_blocks(0) and after @c release_blocks) retains shared ownership of the
   * slab, its backing @c pinned_host_pool_memory_resource, any configured @c
   * host_reservation_ledger, and the charge token. The reservation may therefore be destroyed
   * before the allocation that drew from it.
   * Default-constructed and moved-from instances hold no slab reference and report a block size of
   * 0.
   */
  class allocation {
   public:
    /**
     * @brief Constructs an empty allocation associated with no slab.
     */
    allocation() noexcept = default;

    /**
     * @brief Returns any still-owned blocks to the originating slab.
     */
    ~allocation() noexcept;

    /**
     * @brief Transfers block ownership and the slab reference from @p other.
     *
     * @param other Source allocation to move from.
     */
    allocation(allocation&& other) noexcept;

    /**
     * @brief Returns any currently owned blocks, then transfers state from @p other; self-move is a
     * no-op.
     *
     * @param other Source allocation to move from.
     * @return Reference to @c *this.
     */
    allocation& operator=(allocation&& other) noexcept;

    allocation(allocation const&)            = delete;
    allocation& operator=(allocation const&) = delete;

    /**
     * @brief Reports whether this allocation currently owns zero blocks.
     *
     * @return @c true if @c size() == 0.
     */
    [[nodiscard]] bool empty() const noexcept { return _blocks.empty(); }

    /**
     * @brief Returns the number of currently owned blocks.
     *
     * @return Owned block count.
     */
    [[nodiscard]] std::size_t size() const noexcept { return _blocks.size(); }

    /**
     * @brief Returns the total usable capacity across all owned blocks (@c size() * @c
     * block_size()).
     *
     * @return Total bytes across owned blocks.
     */
    [[nodiscard]] std::size_t size_bytes() const noexcept { return _blocks.size() * _block_size; }

    /**
     * @brief Returns the byte size of each block in this allocation.
     *
     * @return Block size in bytes.
     */
    [[nodiscard]] std::size_t block_size() const noexcept { return _block_size; }

    /**
     * @brief Returns a read-only view of the owned @c block_handle tokens.
     *
     * @return Contiguous span of @c size() handles.
     */
    [[nodiscard]] std::span<block_handle const> blocks() const noexcept { return _blocks; }

    /**
     * @brief Returns the writable byte span for block @p index without bounds checking in release
     * builds.
     *
     * @param index Block index in `[0, size())`; checked with @c assert in debug builds.
     * @return Span of @c block_size() bytes starting at @c blocks()[index].data().
     */
    [[nodiscard]] std::span<std::byte> operator[](std::size_t index) const noexcept;

    /**
     * @brief Returns the writable byte span for block @p index with bounds checking.
     *
     * @param index Block index in `[0, size())`.
     * @return Span of @c block_size() bytes starting at @c blocks()[index].data().
     * @throws std::out_of_range if @p index >= @c size().
     */
    [[nodiscard]] std::span<std::byte> at(std::size_t index) const;

    /**
     * @brief Detaches and returns all owned @c block_handle tokens so the caller can return them
     * individually via @c pinned_host_slab_resource::return_blocks.
     *
     * Leaves this @c allocation empty while retaining its slab reference and @c block_size().
     * Keep the token passed to @c allocate_blocks for every detached return, even after the
     * reservation has been destroyed. Individual handles carry no accounting information.
     *
     * @return Vector of detached block handles.
     */
    [[nodiscard]] std::vector<block_handle> release_blocks() noexcept;

   private:
    friend class pinned_host_slab_resource;

    allocation(std::shared_ptr<impl> slab,
               charge_token token,
               std::size_t block_size,
               std::vector<block_handle> blocks) noexcept;

    std::shared_ptr<impl> _slab;
    charge_token _token;
    std::size_t _block_size{0};
    std::vector<block_handle> _blocks;
  };

  /**
   * @brief Constructs an empty slab backed by @p pool without pre-allocating any chunks.
   *
   * Validates configuration before making any CUDA or driver call, then retains the primary context
   * of the lowest device id in @c pool.accessing_devices() and creates the slab's private
   * non-blocking stream without altering the calling thread's current device or context.
   *
   * @param pool Backing pinned host pool from which chunks are allocated.
   * @param block_size Fixed byte size of every block; must be a positive multiple of @p
   * options.block_alignment.
   * @param options Chunk block count, block alignment, and optional @c host_reservation_ledger
   * settings.
   * @throws cucascade::logic_error if
   *  - @p options.ledger is backed by a different @c pinned_host_pool_memory_resource than @p pool,
   *  - @p options.block_alignment is not a power of two,
   *  - @p options.block_alignment is less than @c pinned_host_pool_memory_resource::pool_alignment,
   *  - @p block_size is 0 or not a multiple of @p options.block_alignment, or
   *  - @p options.blocks_per_chunk is 0 or overflows @c std::size_t when multiplied by @p
   *    block_size.
   * @throws cucascade::cuda_error if driver entry-point lookup, primary-context retention, context
   * switching, or private-stream creation fails.
   */
  explicit pinned_host_slab_resource(pinned_host_pool_memory_resource pool,
                                     std::size_t block_size,
                                     pinned_host_slab_options const& options = {});

  /**
   * @brief Allocates @c ceil(total_bytes / block_size()) blocks, growing chunks from the backing
   * pool as needed.
   *
   * When a ledger is configured, the slab charges whole blocks before taking them. Only bytes
   * beyond the live reservation increase the counter. An empty token or a token whose reservation
   * has been released charges the full rounded size. The allocation keeps a copy of the token.
   * Zero bytes returns an empty owner without heap allocation, slab locking or CUDA calls.
   *
   * On failure the slab returns any blocks already taken and credits any successful charge after
   * unlocking. Newly committed chunks remain free. Live and peak allocation counts are unchanged.
   *
   * @param total_bytes Minimum usable byte capacity required across the returned blocks.
   * @param token Token from this slab's ledger, or an empty token for unreserved bytes.
   * @return RAII allocation owning the blocks.
   * @throws cucascade::logic_error if a non-empty token is supplied without a ledger or belongs
   * to a different ledger.
   * @throws rmm::out_of_memory if the rounded block byte count exceeds @c pool.max_pool_bytes(),
   * charging the @c host_reservation_ledger would exceed its capacity, or the backing pool or host
   * pinned memory is exhausted during chunk growth.
   * @throws rmm::bad_alloc if another CUDA runtime or driver error (including switching to or
   * restoring from the private stream's context) occurs during chunk growth.
   * @throws std::bad_alloc if host bookkeeping or handle-vector reservation runs out of heap
   * memory.
   */
  [[nodiscard]] allocation allocate_blocks(std::size_t total_bytes, charge_token const& token = {});

  /**
   * @brief Returns detached @c block_handle tokens to their originating chunks in O(1) time per
   * block with zero heap allocations.
   *
   * Each handle must be returned exactly once, before the last slab owner is destroyed.
   * Returning a handle invalidates all copies. Handles from different allocations and chunks
   * may be combined in any order if they were charged to the same token on this slab.
   *
   * The slab credits the ledger after unlocking. The ledger posts only when counted bytes drop.
   * A token from a different ledger asserts in debug builds. In release builds the blocks are
   * returned but the ledger logs the error and ignores the credit. The slab cannot detect a
   * different reservation on the same ledger or a missing token.
   *
   * @param blocks Handles detached from this slab by @c allocation::release_blocks.
   * @param token The token used to allocate every block, even after its reservation is gone.
   * Use the empty token only for unreserved blocks.
   */
  void return_blocks(std::span<block_handle const> blocks, charge_token const& token = {}) noexcept;

  /**
   * @brief Returns the fixed byte size of each block.
   *
   * @return Configured @c block_size in bytes.
   */
  [[nodiscard]] std::size_t block_size() const noexcept;

  /**
   * @brief Returns the usable block bytes per chunk (@c block_size() * @c blocks_per_chunk),
   * excluding alignment slack.
   *
   * @return Usable bytes per chunk.
   */
  [[nodiscard]] std::size_t chunk_bytes() const noexcept;

  /**
   * @brief Returns the number of currently unallocated blocks across all live chunks.
   *
   * @return Free block count.
   */
  [[nodiscard]] std::size_t free_blocks() const noexcept;

  /**
   * @brief Returns the total number of blocks across all live chunks (@c free_blocks() + @c
   * allocated_blocks()).
   *
   * @return Total block count across live chunks.
   */
  [[nodiscard]] std::size_t total_blocks() const noexcept;

  /**
   * @brief Returns the number of blocks currently held by callers.
   *
   * @return Live allocated block count.
   */
  [[nodiscard]] std::size_t allocated_blocks() const noexcept;

  /**
   * @brief Returns the high-water mark of @c allocated_blocks() across all completed @c
   * allocate_blocks calls.
   *
   * @return Peak simultaneously allocated block count.
   */
  [[nodiscard]] std::size_t peak_allocated_blocks() const noexcept;

  /**
   * @brief Compares two slab handles for shared identity.
   *
   * @param other Handle to compare against.
   * @return @c true iff both handles refer to the same slab instance.
   */
  [[nodiscard]] bool operator==(pinned_host_slab_resource const& other) const noexcept = default;

 private:
  std::shared_ptr<impl> _impl;
};

static_assert(std::is_trivially_copyable_v<pinned_host_slab_resource::block_handle>);

}  // namespace memory
}  // namespace cucascade
