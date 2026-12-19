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

#include <cucascade/memory/notification_channel.hpp>

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {

// Keep the slab header CUDA-free. Include host_reservation_ledger.hpp for the complete
// pool and arena types when constructing a ledger or owning a reservation.
class pinned_host_pool_memory_resource;
struct reserved_arena;

/**
 * @brief Admission-control accounting for block bytes taken from one
 * @c pinned_host_pool_memory_resource.
 *
 * The ledger does not allocate blocks, own block allocations, or set physical memory aside; it
 * retains a handle to the backing @c pinned_host_pool_memory_resource for authoritative capacity,
 * resource identity, lifetime, and @c pinned_host_pool_memory_resource::allocated_bytes()
 * observation. It keeps one byte counter: the sizes of the live reservations plus the block bytes
 * charged outside them. Free blocks cached by a slab, chunk slack and contiguous pool allocations
 * are not counted. The ledger counts exact bytes and never rounds; callers that hand out whole
 * blocks round before they charge.
 *
 * A reservation is admission control only: it bounds how much block memory callers may claim, but a
 * block allocation made under it can still fail with @c rmm::out_of_memory when the pool is
 * physically full (due to what's not counted by the ledger -- see the above comment).
 *
 * - @c reserve() and @c reserve_upto() admit reservations against @p mem_limit. Each returns a
 *   @c reserved_arena that releases its reservation when destroyed. A non-zero
 *   @c reserved_arena::grow_by() requires both the grown reservation and the counter to stay within
 *   @p mem_limit (@c grow_by(0) is a no-op returning @c true), so temporary overflow charges past
 *   @p mem_limit cannot be converted into permanent reservations above it.
 * - @c token_for(), @c charge() and @c credit() account for bytes handed out and given back. Given
 *   a @c charge_token minted by @c token_for() for a live reservation from this ledger, bytes that
 *   fit inside the reservation are not charged again; only the overflow past it is. Charges are
 *   bounded by the capacity (the pool's @c max_pool_bytes()), not by @p mem_limit.
 * - A reservation need not outlive the bytes charged under it. Releasing it credits only its unused
 *   part; bytes still charged stay counted until they are credited back with the @c charge_token
 *   obtained from @c token_for(), which stays valid across concurrent or prior destruction of the
 *   @c reserved_arena.
 * - Whenever an operation lowers the counter (@c credit() when it lowers counted bytes, the release
 *   of a reservation with unused bytes, and @c shrink_to_fit() when it releases unused bytes), the
 *   ledger posts to its @c notification_channel, if it has one, after releasing its lock, so the
 *   receiver may call back into the ledger. Credits absorbed inside a live reservation, zero-byte
 *   credits, and releases with no unused bytes do not lower the counter and do not post. While any
 *   reservation is live (including size-0 arenas) or any bytes are counted, the ledger keeps an
 *   active notifier on the channel; once both reach 0, it releases that notifier so
 *   @c notification_channel::scoped_waiter::wait() returns
 *   @c notification_channel::wait_status::IDLE.
 *
 * Each arena and non-empty @c charge_token retains the ledger's shared state, so the ledger
 * outlives its arenas and tokens, and the ledger holds a copy of the pool handle. A moved-from
 * handle may only be assigned to or destroyed. Reserving, charging, crediting and reading the
 * counters are thread-safe across handle copies or on a single handle that is not concurrently
 * moved from, assigned to or destroyed; an arena, like any object, must not be resized by one
 * thread while another uses it.
 */
class host_reservation_ledger {
 private:
  class impl;
  struct allocation_state;

 public:
  /**
   * @brief Copyable handle identifying the credit target of bytes charged to a
   * @c host_reservation_ledger.
   *
   * Default construction yields an empty token representing unreserved accounting. A non-empty
   * token retains the shared allocation state of one reservation (and its owning ledger) so
   * @c credit() and @c charge() remain thread-safe before, during, and after destruction of the
   * originating @c reserved_arena.
   */
  class charge_token {
   public:
    /**
     * @brief Constructs an empty token representing unreserved accounting.
     */
    charge_token() noexcept = default;

    charge_token(charge_token const&) noexcept            = default;
    charge_token& operator=(charge_token const&) noexcept = default;
    charge_token(charge_token&&) noexcept                 = default;
    charge_token& operator=(charge_token&&) noexcept      = default;
    ~charge_token() noexcept                              = default;

    /**
     * @brief Reports whether this token represents unreserved accounting.
     *
     * @return @c true if default-constructed; @c false if minted for a reservation (even after
     *         that reservation's @c reserved_arena has been destroyed).
     */
    [[nodiscard]] bool empty() const noexcept { return _state == nullptr; }

    /**
     * @brief Compares two tokens for shared allocation-state identity.
     */
    [[nodiscard]] bool operator==(charge_token const&) const noexcept = default;

   private:
    friend class host_reservation_ledger;

    explicit charge_token(std::shared_ptr<allocation_state> state) noexcept
      : _state(std::move(state))
    {
    }

    std::shared_ptr<allocation_state> _state;
  };

  /**
   * @brief Creates a ledger over @p pool.
   *
   * @param pool The pool whose block bytes the ledger accounts for.
   * @param mem_limit The most bytes reservations may claim; at least 1 and at most the capacity.
   * @param channel The channel posted to whenever counted bytes decrease, or null for none.
   * @throws cucascade::logic_error if @p mem_limit is 0 or above the capacity.
   * @throws std::bad_alloc if the shared state cannot be allocated.
   */
  explicit host_reservation_ledger(pinned_host_pool_memory_resource pool,
                                   std::size_t mem_limit,
                                   std::shared_ptr<notification_channel> channel = nullptr);

  /**
   * @brief Returns the backing @c pinned_host_pool_memory_resource.
   *
   * @return Reference to the pool handle owned by this ledger.
   */
  [[nodiscard]] pinned_host_pool_memory_resource const& pool() const noexcept;

  /**
   * @brief Reserves @p bytes if they fit under @p mem_limit now.
   *
   * @param bytes The bytes to reserve; 0 gives a size-0 arena.
   * @param on_release Posted once when the returned arena is destroyed, or null for none.
   * @return An arena reserving @p bytes in the ledger (@c reserved_arena::size() saturates at
   *         @c INT64_MAX if @p bytes exceeds it), or null if the counter has too little room under
   *         @p mem_limit.
   * @throws cucascade::logic_error if @p bytes alone is above @p mem_limit.
   * @throws std::bad_alloc if the arena cannot be allocated; nothing stays reserved.
   */
  [[nodiscard]] std::unique_ptr<reserved_arena> reserve(
    std::size_t bytes, std::unique_ptr<event_notifier> on_release = nullptr);

  /**
   * @brief Reserves the smaller of @p bytes and the room left under @p mem_limit.
   *
   * @param bytes The most bytes to reserve.
   * @param on_release Posted once when the returned arena is destroyed, or null for none.
   * @return An arena, never null; its size may be 0 (including when the counter is at or above
   *         @p mem_limit), and @c reserved_arena::size() saturates at @c INT64_MAX if the granted
   *         bytes exceed it.
   * @throws std::bad_alloc if the arena cannot be allocated; nothing stays reserved.
   */
  [[nodiscard]] std::unique_ptr<reserved_arena> reserve_upto(
    std::size_t bytes, std::unique_ptr<event_notifier> on_release = nullptr);

  /**
   * @brief Validates @p arena against this ledger and returns its @c charge_token.
   *
   * @param arena A live arena from this ledger, or null for unreserved accounting.
   * @return An empty @c charge_token if @p arena is null, or a non-empty @c charge_token retaining
   *         @p arena's shared allocation state.
   * @throws cucascade::logic_error if @p arena is non-null and was not reserved from this ledger.
   */
  [[nodiscard]] charge_token token_for(reserved_arena* arena) const;

  /**
   * @brief Charges @p bytes against @p token (or outside any reservation if @p token is empty).
   *
   * Obtain a non-empty @p token from @c token_for() when charging under a reservation, and pass the
   * same token back to @c credit() when returning those bytes. If the reservation's
   * @c reserved_arena has already been destroyed, its reserved size in @p token is 0 so every
   * additional byte is charged against capacity. A successful charge does not allocate on the
   * heap; if @c charge() throws, ledger state is unchanged.
   *
   * @param bytes The bytes handed out.
   * @param token A @c charge_token from this ledger, or @c {} for unreserved accounting.
   * @throws cucascade::logic_error if @p token is non-empty and was not created by this ledger.
   * @throws rmm::out_of_memory if the charge would raise the counter above the capacity.
   */
  void charge(std::size_t bytes, charge_token const& token = {});

  /**
   * @brief Credits @p bytes given back against @p token, posting to the channel when the counter
   * decreases.
   *
   * Pass the @c charge_token returned by @c token_for() (or @c {} if charged without a
   * reservation). A non-empty token remains valid even while or after its originating
   * @c reserved_arena is destroyed on another thread.
   *
   * Passing a token created by a different ledger asserts in debug builds; in release builds it
   * leaves this ledger unchanged, posts no notification, and logs an error. Crediting more bytes
   * than are currently charged on @p token (or more unreserved bytes than are currently charged
   * when @p token is empty) asserts in debug builds; in release builds it clamps the credit to the
   * charged amount and logs an error.
   *
   * @param bytes The bytes given back; at most the bytes currently charged against @p token.
   * @param token The @c charge_token the bytes were charged under, or @c {} if unreserved.
   */
  void credit(std::size_t bytes, charge_token const& token = {}) noexcept;

  /**
   * @brief Returns the sum of the sizes of the live reservations.
   *
   * @return The reserved bytes.
   */
  [[nodiscard]] std::size_t get_total_reserved_bytes() const noexcept;

  /**
   * @brief Returns the number of live arenas, including size-0 arenas.
   *
   * @return The active reservation count.
   */
  [[nodiscard]] std::size_t get_active_reservation_count() const noexcept;

  /**
   * @brief Returns the counter: reserved bytes plus block bytes charged outside a reservation.
   *
   * @return The counted bytes.
   */
  [[nodiscard]] std::size_t get_total_allocated_bytes() const noexcept;

  /**
   * @brief Returns capacity minus the maximum of the counter and @c pool().allocated_bytes().
   *
   * Direct ontiguous allocations on @c pool() bypass the ledger and update @c
   * pool().allocated_bytes() immediately. They reduce reported availability when @c
   * pool().allocated_bytes() exceeds the ledger's counted bytes. Because outstanding reservations
   * and pool allocations can overlap (combined via @c max rather than summed), reported
   * availability is an optimistic estimate of headroom (for example, a 30 MiB reservation with
   * nothing drawn yet plus a 30 MiB contiguous allocation in a 64 MiB pool reports 34 MiB
   * available). @c reserve() and @c reserve_upto() check only the counter.
   *
   * @return The optimistic available bytes.
   */
  [[nodiscard]] std::size_t get_available_memory() const noexcept;

 private:
  std::shared_ptr<impl> _impl;
};

static_assert(std::is_nothrow_default_constructible_v<host_reservation_ledger::charge_token>);
static_assert(std::is_nothrow_copy_constructible_v<host_reservation_ledger::charge_token>);
static_assert(std::is_nothrow_move_constructible_v<host_reservation_ledger::charge_token>);
static_assert(std::is_nothrow_destructible_v<host_reservation_ledger::charge_token>);

}  // namespace memory
}  // namespace cucascade
