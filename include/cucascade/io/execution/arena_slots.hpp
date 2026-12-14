/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cucascade/io/execution/ledger.hpp>
#include <cucascade/io/execution/notifier.hpp>
#include <cucascade/io/execution/owned_span.hpp>
#include <cucascade/io/execution/storage.hpp>
#include <cucascade/io/execution/types.hpp>

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file arena_slots.hpp
 * @brief The equally sized slots of one arena, shared by everything that stages through it.
 *
 * A GPU's cuFile arena is one piece of registered device memory cut into slots, and every reactor
 * and context of the GPU draws on it.  The pool is its accounting: which slots are free, which
 * are a lease's, which are out for unleased work, which are retired.  It is an
 * @c execution_ledger whose units are slots plus the free lists of the slots themselves, so a
 * reservation is real -- a lease that reserved two slots finds two, whatever else is waiting --
 * and nothing admitted ever parks in a wait for a slot.
 *
 *  - A lease reserves slots through the pool's ledger (see @c execution_lease::attach_slots) and
 *    checks them out with @ref checkout: never waits, never fails for a slot it reserved.
 *  - Unleased users (the legacy lanes) take what no lease reserved: @ref try_take without
 *    waiting, @ref take waiting for one.  They never see a reserved slot, idle or not.
 *
 * A slot checked out as a span is storage: it returns when the last copy of the span is gone.
 * The pool holds no memory itself; it hands out offsets from a base set with @ref set_base.
 *
 * Thread safety: every member may be called from any thread, except @ref set_base, @ref lay_out
 * and @ref keep_alive, which belong to setup (no slot out).
 */

namespace cucascade::io {

class arena_slots final : public storage_pool {
 public:
  /**
   * @param slots      how many slots the arena has for this pool
   * @param slot_bytes size of each
   * @param first      offset of the first of them from the arena's base
   * @param placement  where the arena lives (reported with every span)
   *
   * Allocates everything the pool ever needs; taking and giving a raw slot allocates nothing.
   */
  arena_slots(std::size_t slots,
              std::size_t slot_bytes,
              std::size_t first           = 0,
              storage_placement placement = {})
    : _ledger(execution_ledger::create(slots, 0, 0)),
      _slots(slots),
      _slot_bytes(slot_bytes),
      _first(first),
      _placement(placement)
  {
    for (auto& list : _free) {
      list.reserve(slots);
    }
    _preferred.assign(slots, 1);
    lay_out([](std::size_t) { return true; });
  }

  arena_slots(arena_slots const&)            = delete;
  arena_slots& operator=(arena_slots const&) = delete;

  // ---- setup ----------------------------------------------------------------------------------

  /// The address offsets are counted from.  Before any span is checked out.
  void set_base(std::uint8_t* base) noexcept { _base = base; }
  [[nodiscard]] std::uint8_t* base() const noexcept { return _base; }

  /// What every span keeps alive besides the pool's own accounting: the owner of the arena's
  /// memory (and of this pool).  Before any span is checked out.
  void keep_alive(std::weak_ptr<void> owner) noexcept { _keeper = std::move(owner); }

  /**
   * @brief Sort the free slots into preferred ones, handed out first, and the rest.
   *
   * @p preferred is called as <tt>bool preferred(std::size_t offset)</tt> for every slot (a slot
   * its registration with the transport succeeded for).  Only while no slot is out.  Allocates
   * nothing.
   */
  template <class Preferred>
  void lay_out(Preferred&& preferred) noexcept
  {
    std::lock_guard lock(_mutex);
    for (auto& list : _free) {
      list.clear();
    }
    // Pushed from the last, so that slots are handed out from the first.
    for (std::size_t i = _slots; i != 0; --i) {
      auto const offset = _first + (i - 1) * _slot_bytes;
      _preferred[i - 1] = preferred(offset) ? 1 : 0;
      _free[_preferred[i - 1]].push_back(offset);
    }
  }

  // ---- accounting -----------------------------------------------------------------------------

  /// The units of this ledger are the slots in service: reserve them with its @c try_acquire,
  /// keep some for leases only with its @c set_protected_units.
  [[nodiscard]] std::shared_ptr<execution_ledger> const& ledger() const noexcept { return _ledger; }

  [[nodiscard]] std::size_t slot_bytes() const noexcept { return _slot_bytes; }
  /// Slots the pool was built with, retired ones included.
  [[nodiscard]] std::size_t slots() const noexcept { return _slots; }
  /// Slots that were not retired.
  [[nodiscard]] std::size_t in_service() const noexcept { return _ledger->counts().units; }
  /// Slots a lease could reserve right now.
  [[nodiscard]] std::size_t reservable() const noexcept
  {
    return _ledger->counts().reservable_units();
  }

  /// The offset of the slot holding arena offset @p offset.
  [[nodiscard]] std::size_t slot_of(std::size_t offset) const noexcept
  {
    return _first + (offset - _first) / _slot_bytes * _slot_bytes;
  }

  /// Whether @p address lies in one of this pool's slots.
  [[nodiscard]] bool contains(std::uint8_t const* address) const noexcept
  {
    if (_base == nullptr || address < _base + _first) { return false; }
    return static_cast<std::size_t>(address - (_base + _first)) < _slots * _slot_bytes;
  }

  // ---- raw slots (unleased users: the legacy lanes) -------------------------------------------

  /// The offset of a free slot no lease reserved -- a preferred one while there is one -- or
  /// nullopt.  The caller gives it back with @ref give or keeps it out for good with @ref retire.
  [[nodiscard]] std::optional<std::size_t> try_take() noexcept
  {
    auto const unit = _ledger->try_begin(traffic_class::legacy, nullptr);
    if (unit == unit_source::none) { return std::nullopt; }
    if (auto const offset = pop()) { return offset; }
    _ledger->end(unit, nullptr);  // cannot happen: a unit that was granted has a slot
    return std::nullopt;
  }

  /**
   * @brief @ref try_take, waiting for a slot while leases and other users hold them all.
   *
   * @return nullopt once @p stopping is set (see @ref wake_all) or once every slot is retired.
   */
  [[nodiscard]] std::optional<std::size_t> take(std::atomic<bool> const& stopping)
  {
    auto const& returned = _ledger->execution_returned();
    for (;;) {
      auto const seen = returned.generation();
      if (stopping.load(std::memory_order_acquire)) { return std::nullopt; }
      if (auto const offset = try_take()) { return offset; }
      if (in_service() == 0) { return std::nullopt; }
      // Every change that can free a slot moves the generation; the bound only guards a waiter
      // against a wake-up this pool does not know about.
      std::ignore = returned.wait_for_change(seen, std::chrono::milliseconds{250});
    }
  }

  /// Make every thread waiting in @ref take look at its stop flag.
  void wake_all() noexcept { _ledger->execution_returned().notify(); }

  /// Give back a slot @ref try_take or @ref take handed out.  Allocates nothing.
  void give(std::size_t offset) noexcept { give_back(offset, unit_source::general, nullptr); }

  /// Keep a slot @ref try_take or @ref take handed out away for good.
  /// @return slots still in service.
  std::size_t retire() noexcept { return _ledger->retire(unit_source::general, nullptr); }

  // ---- slots as storage -----------------------------------------------------------------------

  [[nodiscard]] std::size_t block_bytes() const noexcept override { return _slot_bytes; }

  /// Up to @p blocks slots no lease reserved, like unleased work takes them.
  [[nodiscard]] std::vector<owned_span> checkout(std::size_t blocks) override
  {
    return checkout(lease_ref{}, blocks);
  }

  /**
   * @brief Up to @p blocks slots without waiting, each a whole slot.
   *
   * With a @p lease whose slots were reserved from this pool they come out of that reservation:
   * as many as it has idle are there.  With any other reference they are taken from what no lease
   * reserved.  A slot returns when the last copy of its span is gone, and then to the reservation
   * it came out of while that lease still stands.
   */
  [[nodiscard]] std::vector<owned_span> checkout(lease_ref const& lease, std::size_t blocks)
  {
    std::vector<owned_span> out;
    out.reserve(blocks);
    std::shared_ptr<detail::lease_state> reserved;
    if (lease.valid() && lease.state()->slots != nullptr &&
        lease.state()->slots->ledger.get() == _ledger.get()) {
      reserved = lease.state()->slots;
    }
    auto const traffic = reserved != nullptr ? reserved->traffic : traffic_class::legacy;
    auto keeper        = _keeper.lock();
    while (out.size() < blocks) {
      auto const unit = _ledger->try_begin(traffic, reserved.get());
      if (unit == unit_source::none) { break; }
      auto const offset = pop();
      if (!offset) {  // cannot happen: a unit that was granted has a slot
        _ledger->end(unit, reserved.get());
        break;
      }
      auto* const data = _base + *offset;
      // If the control block cannot be allocated the deleter runs: the slot is back.
      std::shared_ptr<void> owner(static_cast<void*>(data),
                                  returner{this, keeper, reserved, *offset, unit});
      out.emplace_back(data, _slot_bytes, std::move(owner), _placement);
    }
    return out;
  }

  /// Slots out right now, raw or as spans.
  [[nodiscard]] std::size_t outstanding_blocks() const noexcept override
  {
    auto const counts = _ledger->counts();
    return counts.leased_busy_units + counts.unleased_busy_units + counts.control_busy_units;
  }

  /// Fires whenever a slot came back, to a reservation or to everyone.
  [[nodiscard]] capacity_notifier& storage_returned() noexcept override { return _returned; }

 private:
  /// What the owner of a span does when its last copy goes.
  struct returner {
    arena_slots* pool;
    std::shared_ptr<void> keeper;  ///< the arena: the pool and its memory outlive the span
    std::shared_ptr<detail::lease_state> lease;
    std::size_t offset;
    unit_source unit;

    void operator()(void*) const noexcept { pool->give_back(offset, unit, lease.get()); }
  };

  [[nodiscard]] std::optional<std::size_t> pop() noexcept
  {
    std::lock_guard lock(_mutex);
    auto& from = _free[1].empty() ? _free[0] : _free[1];
    assert(!from.empty());
    if (from.empty()) { return std::nullopt; }
    auto const offset = from.back();
    from.pop_back();
    return offset;
  }

  void give_back(std::size_t offset, unit_source unit, detail::lease_state* lease) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      // The slot first, so that whoever gets its unit finds it.  Never grows past its first size.
      _free[_preferred[(offset - _first) / _slot_bytes]].push_back(offset);
    }
    _ledger->end(unit, lease);
    _returned.notify();
  }

  std::shared_ptr<execution_ledger> _ledger;
  std::size_t _slots;
  std::size_t _slot_bytes;
  std::size_t _first;
  storage_placement _placement;
  std::uint8_t* _base{nullptr};
  std::weak_ptr<void> _keeper;

  std::mutex _mutex;
  /// Offsets of the free slots: the rest ([0]) apart from the preferred ones ([1]).
  std::array<std::vector<std::size_t>, 2> _free;
  /// Per slot: which of the two lists it belongs to.
  std::vector<std::uint8_t> _preferred;
  capacity_notifier _returned;
};

}  // namespace cucascade::io
