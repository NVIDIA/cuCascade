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

namespace cucascade {
namespace memory {

class pinned_host_pool_memory_resource;
struct reserved_arena;

namespace detail {
struct host_reservation_ledger_access;
}  // namespace detail

/**
 * @brief Admission-control accounting for block bytes taken from one
 * @c pinned_host_pool_memory_resource.
 *
 * Include @c <cucascade/memory/host_reservation_ledger.hpp> when constructing a
 * @c host_reservation_ledger or owning the @c std::unique_ptr<reserved_arena> handles returned by
 * @c reserve() and @c reserve_upto(). This declaration header forward-declares @c reserved_arena
 * and @c pinned_host_pool_memory_resource so @c <cucascade/memory/pinned_host_slab_resource.hpp>
 * can store @c std::optional<host_reservation_ledger> without transitively including CUDA headers.
 *
 * The ledger holds no memory. It keeps one byte counter: the sizes of the live reservations plus
 * the block bytes charged outside them. Free blocks cached by a slab, chunk slack and contiguous
 * pool allocations are not counted. The ledger counts exact bytes and never rounds; callers that
 * hand out whole blocks round before they charge.
 *
 * A reservation is admission control only: it bounds how much block memory callers may claim, but a
 * block allocation made under it can still fail with @c rmm::out_of_memory when the pool is
 * physically full (due to what's not counted by the ledger -- see the above comment).
 *
 * - @c reserve() and @c reserve_upto() admit reservations against @p mem_limit. Each returns a
 *   @c reserved_arena that releases its reservation when destroyed.
 * - @c charge() and @c credit() account for bytes handed out and given back. Given an arena of this
 *   ledger, bytes that fit inside the reservation are not charged again; only the overflow past it
 *   is. Charges are bounded by the capacity (the pool's @c max_pool_bytes()), not by @p mem_limit.
 * - A reservation need not outlive the bytes charged under it. Releasing it credits only its unused
 *   part; the rest stays charged until it is credited with a null arena (or until a @c
 *   pinned_host_slab_resource::allocation created under the arena returns its blocks).
 * - One or more @c pinned_host_slab_resource instances over the same @c
 *   pinned_host_pool_memory_resource may wire to the ledger via @c
 *   pinned_host_slab_options::ledger. Each wired @c pinned_host_slab_resource::allocate_blocks call
 *   rounds up to whole blocks before charging, retains the arena's shared allocation state inside
 *   the returned @c pinned_host_slab_resource::allocation, and credits the ledger (thereby posting
 *   to @c notification_channel) when @c pinned_host_slab_resource::allocation or @c
 *   pinned_host_slab_resource::return_blocks gives blocks back.
 * - After every credit (@c credit(), the release of a reservation, and @c shrink_to_fit() when it
 *   releases unused bytes), the ledger posts to its @c notification_channel, if it has one, after
 *   releasing its lock, so the receiver may call back into the ledger. While any reservation is
 *   live (including size-0 arenas) or any bytes are counted, the ledger keeps an active notifier on
 *   the channel; once both reach 0, it releases that notifier so
 *   @c notification_channel::scoped_waiter::wait() returns
 *   @c notification_channel::wait_status::IDLE.
 *
 * Each arena holds a copy of the @c host_reservation_ledger handle, so the ledger outlives its
 * arenas, and the ledger holds a copy of the pool handle. A moved-from handle may only be assigned
 * to or destroyed. Reserving, charging, crediting and reading the counters are thread-safe across
 * handle copies or on a single handle that is not concurrently moved from, assigned to or
 * destroyed; an arena, like any object, must not be resized by one thread while another uses it.
 */
class host_reservation_ledger {
 public:
  /**
   * @brief Creates a ledger over @p pool.
   *
   * @param pool The pool whose block bytes the ledger accounts for.
   * @param mem_limit The most bytes reservations may claim; at least 1 and at most the capacity.
   * @param channel The channel posted to after every credit, or null for none.
   * @throws cucascade::logic_error if @p mem_limit is 0 or above the capacity.
   * @throws std::bad_alloc if the shared state cannot be allocated.
   */
  explicit host_reservation_ledger(pinned_host_pool_memory_resource pool,
                                   std::size_t mem_limit,
                                   std::shared_ptr<notification_channel> channel = nullptr);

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
   * @brief Charges @p bytes handed out under @p arena, or outside any reservation if it is null.
   *
   * If it throws, nothing has changed.
   *
   * @param bytes The bytes handed out.
   * @param arena A live arena from this ledger, or null.
   * @throws cucascade::logic_error if @p arena is not an arena from this ledger.
   * @throws rmm::out_of_memory if the charge would raise the counter above the capacity.
   */
  void charge(std::size_t bytes, reserved_arena* arena);

  /**
   * @brief Credits @p bytes given back, then posts to the channel.
   *
   * Pass the arena under which the bytes were charged while it is alive, and null once it is
   * destroyed or if they were charged without one. Null credits all @p bytes. An arena that is not
   * from this ledger asserts in debug builds and credits all @p bytes otherwise.
   *
   * @param bytes The bytes given back; at most the bytes charged and not yet credited.
   * @param arena The arena the bytes were charged under, or null.
   */
  void credit(std::size_t bytes, reserved_arena* arena) noexcept;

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
   * @brief Returns capacity minus the maximum of the counter and the pool's @c used_bytes().
   *
   * The second term makes contiguous pool allocations, which the counter does not see, lower the
   * result. @c reserve() and @c reserve_upto() check only the counter.
   *
   * @return The available bytes.
   * @throws cucascade::cuda_error if the pool's @c used_bytes() query fails.
   */
  [[nodiscard]] std::size_t get_available_memory() const;

 private:
  friend struct detail::host_reservation_ledger_access;
  class impl;

  std::shared_ptr<impl> _impl;
};

}  // namespace memory
}  // namespace cucascade
