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
 * @file host_reservation_ledger_detail.hpp
 * @brief Internal bridge between @c pinned_host_slab_resource and @c host_reservation_ledger.
 *
 * Shared by `src/memory/host_reservation_ledger.cpp` and `src/memory/pinned_host_slab_resource.cpp`
 * to expose per-arena accounting state (@c detail::ledger_allocation_state) and private ledger
 * hooks (@c detail::host_reservation_ledger_access) without adding them to the public headers
 * (`host_reservation_ledger_decl.hpp` and `pinned_host_slab_resource.hpp`).
 */

#include <cucascade/memory/host_reservation_ledger.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <memory>

namespace cucascade {
namespace memory {
namespace detail {

//===------------------------------------------------------------------------------------------===//
// ledger_allocation_state
//===------------------------------------------------------------------------------------------===//

/**
 * @brief Shared reservation and charge accounting state associated with one @c reserved_arena of a
 * @c host_reservation_ledger.
 *
 * Every method and member is guarded by the owning @c host_reservation_ledger mutex. This state
 * contributes `std::max(_reserved_bytes, _allocated_bytes)` bytes to the ledger's counted-bytes
 * total: charges within @c _reserved_bytes are already covered by the reservation, and only
 * overflow past @c _reserved_bytes adds to the ledger total. Both the live arena and every @c
 * pinned_host_slab_resource::allocation created under it retain a @c std::shared_ptr to this state
 * so outstanding charges remain tracked even if the arena is destroyed first (which sets @c
 * _reserved_bytes to 0).
 */
struct ledger_allocation_state {
 public:
  /**
   * @brief Returns the arena's current reservation size in bytes (0 after the arena is released).
   *
   * @return Reserved byte count.
   */
  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return _reserved_bytes; }

  /**
   * @brief Returns the bytes currently charged under this arena and not yet credited.
   *
   * @return Charged byte count.
   */
  [[nodiscard]] std::size_t allocated_bytes() const noexcept { return _allocated_bytes; }

  /**
   * @brief Updates the recorded reservation size without modifying @c allocated_bytes().
   *
   * @param bytes New reservation size in bytes (0 when releasing the arena).
   */
  void set_reserved_bytes(std::size_t bytes) noexcept { _reserved_bytes = bytes; }

  /**
   * @brief Returns this arena's contribution (`std::max(_reserved_bytes, _allocated_bytes)`) to the
   * ledger's counted-bytes total.
   *
   * @return Counted byte contribution.
   */
  [[nodiscard]] std::size_t counted_bytes() const noexcept
  {
    return std::max(_reserved_bytes, _allocated_bytes);
  }

  /**
   * @brief Returns the reserved bytes not covered by active charges (0 when @c allocated_bytes() >=
   * @c reserved_bytes()).
   *
   * Used when shrinking or releasing the arena to determine how much the ledger's counted-bytes
   * total decreases.
   *
   * @return Unused reserved byte count.
   */
  [[nodiscard]] std::size_t unused_bytes() const noexcept
  {
    return counted_bytes() - _allocated_bytes;
  }

  /**
   * @brief Computes the net increase in @c counted_bytes() if @p bytes were charged, without
   * modifying state.
   *
   * Bytes that fit within @c unused_bytes() contribute 0; only overflow beyond @c reserved_bytes()
   * increases the total.
   *
   * @param bytes Byte count to evaluate; must not overflow @c std::size_t when added to @c
   * allocated_bytes() (checked with @c assert in debug builds).
   * @return Additional bytes that would be added to @c counted_bytes().
   */
  [[nodiscard]] std::size_t charge_increase(std::size_t bytes) const noexcept
  {
    assert(bytes <= std::numeric_limits<std::size_t>::max() - _allocated_bytes);
    return std::max(_reserved_bytes, _allocated_bytes + bytes) - counted_bytes();
  }

  /**
   * @brief Adds @p bytes to @c allocated_bytes().
   *
   * Callers must verify capacity and non-overflow (e.g., via @c charge_increase()) before calling.
   *
   * @param bytes Byte count to charge.
   */
  void add_charge(std::size_t bytes) noexcept { _allocated_bytes += bytes; }

  /**
   * @brief Subtracts @p bytes from @c allocated_bytes() and returns the resulting decrease in @c
   * counted_bytes().
   *
   * Returns 0 when the credited bytes remain covered by @c reserved_bytes().
   *
   * @param bytes Byte count to credit; must not exceed @c allocated_bytes() (checked with @c assert
   * in debug builds).
   * @return Net decrease in @c counted_bytes().
   */
  [[nodiscard]] std::size_t remove_charge(std::size_t bytes) noexcept
  {
    assert(bytes <= _allocated_bytes);
    auto const before = counted_bytes();
    _allocated_bytes -= bytes;
    return before - counted_bytes();
  }

  /**
   * @brief Computes the net increase in @c counted_bytes() if the reservation grew to @p new_size,
   * without modifying state.
   *
   * Bytes already accounted for by overflow (@c allocated_bytes() > @c reserved_bytes()) are not
   * counted again.
   *
   * @param new_size Proposed reservation size in bytes; must be at least @c reserved_bytes().
   * @return Additional bytes that would be added to @c counted_bytes().
   */
  [[nodiscard]] std::size_t growth_increase(std::size_t new_size) const noexcept
  {
    return std::max(new_size, _allocated_bytes) - counted_bytes();
  }

 private:
  /**
   * @brief Current reservation size in bytes held by the live arena, or 0 once released.
   */
  std::size_t _reserved_bytes{0};

  /**
   * @brief Total bytes currently charged under this arena and not yet credited.
   */
  std::size_t _allocated_bytes{0};
};

//===------------------------------------------------------------------------------------------===//
// host_reservation_ledger_access
//===------------------------------------------------------------------------------------------===//

/**
 * @brief Internal friend bridge giving @c pinned_host_slab_resource access to @c
 * host_reservation_ledger internals.
 *
 * Allows @c pinned_host_slab_resource to verify pool identity, validate @c reserved_arena
 * ownership, and charge or credit a @c ledger_allocation_state directly without exposing these
 * hooks on the public @c host_reservation_ledger API. All operations are thread-safe and require
 * the @c host_reservation_ledger argument to be a live (non-moved-from) handle (checked with @c
 * assert in debug builds).
 */
struct host_reservation_ledger_access {
  /**
   * @brief Returns the @c pinned_host_pool_memory_resource backing @p ledger.
   *
   * Used by @c pinned_host_slab_resource at construction to verify that the slab and its configured
   * ledger share the same pool.
   *
   * @param ledger Ledger handle to query.
   * @return Backing pool handle.
   */
  [[nodiscard]] static pinned_host_pool_memory_resource const& pool(
    host_reservation_ledger const& ledger) noexcept;

  /**
   * @brief Reports whether @p arena is @c nullptr or a live @c reserved_arena owned by @p ledger.
   *
   * Used in @c noexcept block-return paths such as @c pinned_host_slab_resource::return_blocks() to
   * check arena ownership without throwing.
   *
   * @param ledger Ledger handle to check against.
   * @param arena Candidate arena pointer, or @c nullptr for unreserved accounting.
   * @return @c true if @p arena is @c nullptr or belongs to @p ledger; @c false otherwise.
   */
  [[nodiscard]] static bool accepts_arena(host_reservation_ledger const& ledger,
                                          reserved_arena* arena) noexcept;

  /**
   * @brief Validates @p arena against @p ledger and returns shared ownership of its @c
   * ledger_allocation_state.
   *
   * Called by @c pinned_host_slab_resource::allocate_blocks() so the returned @c
   * pinned_host_slab_resource::allocation can retain the arena's accounting state even if @p arena
   * is destroyed first.
   *
   * @param ledger Ledger handle that must own a non-null @p arena.
   * @param arena Live @c reserved_arena from @p ledger, or @c nullptr for an unreserved allocation.
   * @return Shared ownership of @p arena's @c ledger_allocation_state, or @c nullptr when @p arena
   * is @c nullptr.
   * @throws cucascade::logic_error if @p arena is non-null and was not reserved from @p ledger.
   */
  [[nodiscard]] static std::shared_ptr<ledger_allocation_state> validate_arena(
    host_reservation_ledger const& ledger, reserved_arena* arena);

  /**
   * @brief Charges @p bytes to @p ledger against @p state, or as unreserved bytes when @p state is
   * @c nullptr.
   *
   * Only overflow past @p state's reservation raises the ledger's counted-bytes total. If this
   * function throws, neither @p ledger nor @p state is modified.
   *
   * @param ledger Ledger handle to charge.
   * @param bytes Exact byte count to charge (rounded to whole blocks by @c
   * pinned_host_slab_resource).
   * @param state Non-owning pointer to a @c ledger_allocation_state from @p ledger (kept alive by
   * the caller), or @c nullptr for unreserved accounting.
   * @throws rmm::out_of_memory if charging @p bytes would exceed @p ledger's capacity.
   */
  static void charge_state(host_reservation_ledger& ledger,
                           std::size_t bytes,
                           ledger_allocation_state* state);

  /**
   * @brief Credits @p bytes back to @p ledger against @p state (or as unreserved bytes when @p
   * state is @c nullptr) and posts to the ledger's @c notification_channel.
   *
   * Posts to the configured @c notification_channel after releasing the ledger mutex even if @p
   * state's reservation absorbs the credit and the counted-bytes total does not decrease.
   *
   * @param ledger Ledger handle to credit.
   * @param bytes Byte count to credit; must not exceed the outstanding charge on @p state (or on @p
   * ledger when @p state is @c nullptr).
   * @param state Non-owning pointer to the @c ledger_allocation_state originally charged, or @c
   * nullptr for unreserved bytes.
   */
  static void credit_state(host_reservation_ledger& ledger,
                           std::size_t bytes,
                           ledger_allocation_state* state) noexcept;

  /**
   * @brief Undoes a prior @c charge_state() call after a failed allocation, posting to the ledger's
   * @c notification_channel only if the counted-bytes total decreases.
   *
   * Used by @c pinned_host_slab_resource::allocate_blocks() to roll back a ledger charge when chunk
   * growth fails. Unlike @c credit_state(), suppresses channel notification when the rolled-back
   * bytes were fully covered by @p state's reservation.
   *
   * @param ledger Ledger handle whose prior charge is being rolled back.
   * @param bytes Byte count previously passed to @c charge_state().
   * @param state Non-owning pointer to the same @c ledger_allocation_state passed to @c
   * charge_state(), or @c nullptr if unreserved.
   */
  static void rollback_state(host_reservation_ledger& ledger,
                             std::size_t bytes,
                             ledger_allocation_state* state) noexcept;
};

}  // namespace detail
}  // namespace memory
}  // namespace cucascade
