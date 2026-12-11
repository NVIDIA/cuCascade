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

#include "host_reservation_ledger_detail.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/host_reservation_ledger.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace cucascade {
namespace memory {

namespace {

/**
 * @brief The largest byte count @c reserved_arena::size() [int64_t] can represent; larger
 * reservations stay exact in the ledger and saturate @c size() here rather than wrapping negative.
 */
[[nodiscard]] constexpr std::int64_t clamp_arena_size(std::size_t bytes) noexcept
{
  constexpr auto max_i64 = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  return static_cast<std::int64_t>(std::min(bytes, max_i64));
}

}  // namespace

//===----------------------------------------------------------------------===//
// host_reservation_ledger::impl
//===----------------------------------------------------------------------===//

/**
 * @brief The state shared by every @c host_reservation_ledger handle.
 *
 * One mutex guards the counters and the allocated bytes of every arena. An arena of size S with
 * A bytes charged under it adds max(S, A) to the counter: the bytes inside the reservation are
 * counted once, and only the overflow past it is added.
 */
class host_reservation_ledger::impl : public std::enable_shared_from_this<impl> {
 public:
  using allocation_state = detail::ledger_allocation_state;

  class arena;

  /**
   * @brief What @c reserve() does when the requested bytes do not fit under @p mem_limit.
   */
  enum class reserve_mode {
    EXACT,  ///< Refuse the reservation.
    UP_TO   ///< Reserve the room that is left.
  };

  impl(pinned_host_pool_memory_resource pool,
       std::size_t mem_limit,
       std::shared_ptr<notification_channel> channel)
    : _pool(std::move(pool)),
      _capacity(_pool.max_pool_bytes()),
      _mem_limit(mem_limit),
      _channel(std::move(channel))
  {
    if (_mem_limit == 0 || _mem_limit > _capacity) {
      CUCASCADE_FAIL("host_reservation_ledger: mem_limit must be between 1 and the pool's " +
                     std::to_string(_capacity) + " bytes, got " + std::to_string(_mem_limit));
    }
  }

  std::unique_ptr<reserved_arena> reserve(std::size_t bytes,
                                          std::unique_ptr<event_notifier> on_release,
                                          reserve_mode mode);
  void charge(std::size_t bytes, reserved_arena* arena);
  void credit(std::size_t bytes, reserved_arena* arena) noexcept;
  [[nodiscard]] bool accepts_arena(reserved_arena* candidate) const noexcept
  {
    return candidate == nullptr || own_arena(candidate) != nullptr;
  }
  [[nodiscard]] std::shared_ptr<allocation_state> validate_arena(reserved_arena* candidate) const;
  void charge_state(std::size_t bytes, allocation_state* state);
  void credit_state(std::size_t bytes,
                    allocation_state* state,
                    bool notify_when_unchanged = true) noexcept;
  bool grow(arena& target, std::size_t additional_bytes);
  void shrink(arena& target) noexcept;
  void release(arena& target) noexcept;

  [[nodiscard]] pinned_host_pool_memory_resource const& pool() const noexcept { return _pool; }

  [[nodiscard]] std::size_t total_reserved_bytes() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _reserved_bytes;
  }

  [[nodiscard]] std::size_t active_reservation_count() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _active_reservations;
  }

  [[nodiscard]] std::size_t counted_bytes() const noexcept
  {
    std::scoped_lock lock(_mutex);
    return _counted_bytes;
  }

  [[nodiscard]] std::size_t available_memory() const;

 private:
  /**
   * @brief The amounts by which one call lowers the ledger's totals.
   */
  struct decrease {
    std::size_t counted_bytes{0};
    std::size_t reserved_bytes{0};
    std::size_t reservations{0};
    bool notify{true};
  };

  /**
   * @brief Returns @p candidate as an arena of this ledger, or null if it is not one.
   */
  [[nodiscard]] arena* own_arena(reserved_arena* candidate) const noexcept;

  /**
   * @brief Returns how many more bytes reservations may claim. Requires @c _mutex.
   */
  [[nodiscard]] std::size_t room_under_limit() const noexcept
  {
    return _counted_bytes >= _mem_limit ? 0 : _mem_limit - _counted_bytes;
  }

  [[noreturn]] void throw_out_of_memory(std::size_t bytes) const
  {
    throw rmm::out_of_memory{"host_reservation_ledger: charging " + std::to_string(bytes) +
                             " bytes would exceed the capacity of " + std::to_string(_capacity) +
                             " bytes; " + std::to_string(_counted_bytes) + " bytes are counted"};
  }

  /**
   * @brief Applies the decrease that @p compute returns under @c _mutex, then posts to the channel
   * after releasing it when @c amounts.notify is true.
   *
   * @param compute A @c noexcept callable, run under @c _mutex, that updates the arena involved and
   * returns the decrease.
   */
  template <typename Compute>
  void apply_decrease(Compute&& compute) noexcept;

  pinned_host_pool_memory_resource _pool;
  std::size_t const _capacity;
  std::size_t const _mem_limit;
  std::shared_ptr<notification_channel> const _channel;

  mutable std::mutex _mutex;
  std::optional<event_notifier> _active_notifier;  ///< Keeps @c _channel non-IDLE while non-empty.
  std::size_t _counted_bytes{
    0};  ///< The total number of bytes counted (reserved + charged[unreserved])
  std::size_t _reserved_bytes{0};       ///< The total number of bytes reserved.
  std::size_t _active_reservations{0};  ///< The number of active reservations (arenas).
};

//===----------------------------------------------------------------------===//
// host_reservation_ledger::impl::arena <reserved_arena>
//===----------------------------------------------------------------------===//

/**
 * @brief A reservation admitted by a @c host_reservation_ledger.
 *
 * Resizing and releasing go through the owning ledger under its mutex. Shared @c
 * detail::ledger_allocation_state holds @c reserved_bytes and @c allocated_bytes and computes the
 * @c max(S, A) deltas to the ledger's counter so slab allocations can outlive the arena, while @c
 * arena keeps @c reserved_arena::size() synchronized with @c reserved_bytes while the reservation
 * is live.
 */
class host_reservation_ledger::impl::arena final : public reserved_arena {
 public:
  arena(std::shared_ptr<impl> ledger,
        std::size_t bytes,
        std::shared_ptr<allocation_state> state,
        std::unique_ptr<event_notifier> on_release) noexcept
    : reserved_arena(clamp_arena_size(bytes), std::move(on_release)),
      _ledger(std::move(ledger)),
      _state(std::move(state))
  {
    _state->set_reserved_bytes(bytes);
  }

  arena(arena const&)            = delete;
  arena& operator=(arena const&) = delete;
  arena(arena&&)                 = delete;
  arena& operator=(arena&&)      = delete;

  // The base class posts the per-arena notifier after this body has released the reservation.
  ~arena() override { _ledger->release(*this); }

  bool grow_by(std::size_t additional_bytes) override
  {
    return _ledger->grow(*this, additional_bytes);
  }

  void shrink_to_fit() override { _ledger->shrink(*this); }

  [[nodiscard]] impl const* ledger() const noexcept { return _ledger.get(); }

  [[nodiscard]] std::shared_ptr<allocation_state> const& state() const noexcept { return _state; }

  [[nodiscard]] std::size_t reserved_bytes() const noexcept { return _state->reserved_bytes(); }

  void set_reserved_bytes(std::size_t bytes) noexcept
  {
    _state->set_reserved_bytes(bytes);
    set_size(clamp_arena_size(bytes));
  }

  void clear_reserved_bytes() noexcept { _state->set_reserved_bytes(0); }

  /**
   * @brief Shrinks the reservation to the charged bytes and returns the bytes released.
   */
  [[nodiscard]] std::size_t shrink_to_charged() noexcept
  {
    auto const unused = _state->unused_bytes();
    set_reserved_bytes(_state->reserved_bytes() - unused);
    return unused;
  }

 private:
  std::shared_ptr<impl> _ledger;
  std::shared_ptr<allocation_state> _state;
};

std::unique_ptr<reserved_arena> host_reservation_ledger::impl::reserve(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release, reserve_mode mode)
{
  static_assert(std::is_nothrow_constructible_v<arena,
                                                std::shared_ptr<impl>,
                                                std::size_t,
                                                std::shared_ptr<allocation_state>,
                                                std::unique_ptr<event_notifier>>);
  CUCASCADE_FUNC_RANGE();
  if (mode == reserve_mode::EXACT && bytes > _mem_limit) {
    CUCASCADE_FAIL("host_reservation_ledger: reservation of " + std::to_string(bytes) +
                   " bytes exceeds the memory limit of " + std::to_string(_mem_limit) + " bytes");
  }

  std::scoped_lock lock(_mutex);
  auto const room     = room_under_limit();
  std::size_t granted = 0;
  if (mode == reserve_mode::UP_TO) {
    granted = std::min(bytes, room);
  } else if (bytes <= room) {
    granted = bytes;
  } else {
    return nullptr;
  }

  // Prepare all potentially throwing resources before mutating ledger state; arena construction
  // after operator new is noexcept, so nothing below can unwind ~arena() while _mutex is held.
  auto state          = std::make_shared<allocation_state>();
  bool const emplaced = _channel != nullptr && !_active_notifier.has_value();
  if (emplaced) { _active_notifier.emplace(*_channel); }
  std::unique_ptr<arena> result;
  try {
    result =
      std::make_unique<arena>(shared_from_this(), granted, std::move(state), std::move(on_release));
  } catch (...) {
    if (emplaced) { _active_notifier.reset(); }
    throw;
  }

  _counted_bytes += granted;
  _reserved_bytes += granted;
  ++_active_reservations;
  return result;
}

void host_reservation_ledger::impl::charge(std::size_t bytes, reserved_arena* reservation)
{
  CUCASCADE_FUNC_RANGE();
  arena* const target = own_arena(reservation);
  if (reservation != nullptr && target == nullptr) {
    CUCASCADE_FAIL("host_reservation_ledger: the arena was not reserved from this ledger");
  }
  charge_state(bytes, target != nullptr ? target->state().get() : nullptr);
}

void host_reservation_ledger::impl::credit(std::size_t bytes, reserved_arena* reservation) noexcept
{
  CUCASCADE_FUNC_RANGE();
  arena* const target = own_arena(reservation);
  assert((reservation == nullptr || target != nullptr) &&
         "host_reservation_ledger: the arena was not reserved from this ledger");
  credit_state(bytes, target != nullptr ? target->state().get() : nullptr);
}

std::shared_ptr<detail::ledger_allocation_state> host_reservation_ledger::impl::validate_arena(
  reserved_arena* candidate) const
{
  if (candidate == nullptr) { return nullptr; }
  arena* const target = own_arena(candidate);
  if (target == nullptr) {
    CUCASCADE_FAIL("host_reservation_ledger: the arena was not reserved from this ledger");
  }
  return target->state();
}

void host_reservation_ledger::impl::charge_state(std::size_t bytes, allocation_state* state)
{
  std::scoped_lock lock(_mutex);
  if (state != nullptr && bytes > _capacity - state->allocated_bytes()) {
    throw_out_of_memory(bytes);
  }
  auto const increase = state != nullptr ? state->charge_increase(bytes) : bytes;
  if (increase > _capacity - _counted_bytes) { throw_out_of_memory(bytes); }

  if ((_counted_bytes + increase > 0 || _active_reservations > 0) && _channel != nullptr &&
      !_active_notifier.has_value()) {
    _active_notifier.emplace(*_channel);
  }
  if (state != nullptr) { state->add_charge(bytes); }
  _counted_bytes += increase;
}

void host_reservation_ledger::impl::credit_state(std::size_t bytes,
                                                 allocation_state* state,
                                                 bool notify_when_unchanged) noexcept
{
  apply_decrease([bytes, state, notify_when_unchanged]() noexcept {
    auto const counted = state != nullptr ? state->remove_charge(bytes) : bytes;
    return decrease{counted, 0, 0, notify_when_unchanged || counted > 0};
  });
}

bool host_reservation_ledger::impl::grow(arena& target, std::size_t additional_bytes)
{
  CUCASCADE_FUNC_RANGE();
  if (additional_bytes == 0) { return true; }
  std::scoped_lock lock(_mutex);
  if (additional_bytes > _mem_limit - target.reserved_bytes()) { return false; }
  auto const new_size = target.reserved_bytes() + additional_bytes;
  auto const increase = target.state()->growth_increase(new_size);
  if (_counted_bytes > _mem_limit || increase > _mem_limit - _counted_bytes) { return false; }
  target.set_reserved_bytes(new_size);
  _counted_bytes += increase;
  _reserved_bytes += additional_bytes;
  return true;
}

void host_reservation_ledger::impl::shrink(arena& target) noexcept
{
  CUCASCADE_FUNC_RANGE();
  apply_decrease([&target]() noexcept {
    auto const freed = target.shrink_to_charged();
    return decrease{freed, freed, 0, freed > 0};
  });
}

void host_reservation_ledger::impl::release(arena& target) noexcept
{
  CUCASCADE_FUNC_RANGE();
  // Bytes still charged under the arena stay counted until they are credited without it.
  apply_decrease([&target]() noexcept {
    auto const unused   = target.state()->unused_bytes();
    auto const reserved = target.reserved_bytes();
    target.clear_reserved_bytes();
    return decrease{unused, reserved, 1};
  });
}

std::size_t host_reservation_ledger::impl::available_memory() const
{
  CUCASCADE_FUNC_RANGE();
  auto const used    = std::min(_pool.used_bytes(), _capacity);
  auto const counted = counted_bytes();
  return std::min(_capacity - counted, _capacity - used);
}

host_reservation_ledger::impl::arena* host_reservation_ledger::impl::own_arena(
  reserved_arena* candidate) const noexcept
{
  auto* const target = dynamic_cast<arena*>(candidate);
  return target != nullptr && target->ledger() == this ? target : nullptr;
}

template <typename Compute>
void host_reservation_ledger::impl::apply_decrease(Compute&& compute) noexcept
{
  static_assert(std::is_nothrow_invocable_r_v<decrease, Compute>);
  std::optional<event_notifier> to_post;
  {
    std::scoped_lock lock(_mutex);
    decrease const amounts = std::forward<Compute>(compute)();
    assert(amounts.counted_bytes <= _counted_bytes &&
           "host_reservation_ledger: lowering the counter below 0");
    assert(amounts.reserved_bytes <= _reserved_bytes &&
           "host_reservation_ledger: lowering reserved bytes below 0");
    assert(amounts.reservations <= _active_reservations &&
           "host_reservation_ledger: lowering active reservations below 0");
    _counted_bytes -= amounts.counted_bytes;
    _reserved_bytes -= amounts.reserved_bytes;
    _active_reservations -= amounts.reservations;
    if (amounts.notify && _channel != nullptr) {
      try {
        to_post.emplace(*_channel);
      } catch (...) {
      }
    }
    if (_counted_bytes == 0 && _active_reservations == 0) { _active_notifier.reset(); }
  }
  if (to_post.has_value()) {
    try {
      to_post->post();
      to_post.reset();
    } catch (...) {
    }
  }
}

//===----------------------------------------------------------------------===//
// host_reservation_ledger
//===----------------------------------------------------------------------===//

host_reservation_ledger::host_reservation_ledger(pinned_host_pool_memory_resource pool,
                                                 std::size_t mem_limit,
                                                 std::shared_ptr<notification_channel> channel)
  : _impl(std::make_shared<impl>(std::move(pool), mem_limit, std::move(channel)))
{
}

std::unique_ptr<reserved_arena> host_reservation_ledger::reserve(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  return _impl->reserve(bytes, std::move(on_release), impl::reserve_mode::EXACT);
}

std::unique_ptr<reserved_arena> host_reservation_ledger::reserve_upto(
  std::size_t bytes, std::unique_ptr<event_notifier> on_release)
{
  return _impl->reserve(bytes, std::move(on_release), impl::reserve_mode::UP_TO);
}

void host_reservation_ledger::charge(std::size_t bytes, reserved_arena* arena)
{
  _impl->charge(bytes, arena);
}

void host_reservation_ledger::credit(std::size_t bytes, reserved_arena* arena) noexcept
{
  _impl->credit(bytes, arena);
}

std::size_t host_reservation_ledger::get_total_reserved_bytes() const noexcept
{
  return _impl->total_reserved_bytes();
}

std::size_t host_reservation_ledger::get_active_reservation_count() const noexcept
{
  return _impl->active_reservation_count();
}

std::size_t host_reservation_ledger::get_total_allocated_bytes() const noexcept
{
  return _impl->counted_bytes();
}

std::size_t host_reservation_ledger::get_available_memory() const
{
  return _impl->available_memory();
}

namespace detail {

pinned_host_pool_memory_resource const& host_reservation_ledger_access::pool(
  host_reservation_ledger const& ledger) noexcept
{
  assert(ledger._impl != nullptr);
  return ledger._impl->pool();
}

bool host_reservation_ledger_access::accepts_arena(host_reservation_ledger const& ledger,
                                                   reserved_arena* arena) noexcept
{
  assert(ledger._impl != nullptr);
  return ledger._impl->accepts_arena(arena);
}

std::shared_ptr<ledger_allocation_state> host_reservation_ledger_access::validate_arena(
  host_reservation_ledger const& ledger, reserved_arena* arena)
{
  assert(ledger._impl != nullptr);
  return ledger._impl->validate_arena(arena);
}

void host_reservation_ledger_access::charge_state(host_reservation_ledger& ledger,
                                                  std::size_t bytes,
                                                  ledger_allocation_state* state)
{
  assert(ledger._impl != nullptr);
  ledger._impl->charge_state(bytes, state);
}

void host_reservation_ledger_access::credit_state(host_reservation_ledger& ledger,
                                                  std::size_t bytes,
                                                  ledger_allocation_state* state) noexcept
{
  assert(ledger._impl != nullptr);
  ledger._impl->credit_state(bytes, state, /*notify_when_unchanged=*/true);
}

void host_reservation_ledger_access::rollback_state(host_reservation_ledger& ledger,
                                                    std::size_t bytes,
                                                    ledger_allocation_state* state) noexcept
{
  assert(ledger._impl != nullptr);
  ledger._impl->credit_state(bytes, state, /*notify_when_unchanged=*/false);
}

}  // namespace detail

}  // namespace memory
}  // namespace cucascade
