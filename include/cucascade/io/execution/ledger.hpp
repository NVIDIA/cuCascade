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

#include <cucascade/io/execution/notifier.hpp>
#include <cucascade/io/execution/types.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

/**
 * @file ledger.hpp
 * @brief Who holds each execution unit of one driver.
 *
 * A driver (a REST worker's connections, a ring's operations, a GPU's cuFile lanes) has a fixed
 * number of units.  The ledger splits them into three pools and counts every unit in exactly one
 * place:
 *
 *     units = control + general
 *     general >= reserved + unleased_busy              (I1)
 *     unleased_busy <= general - protected             (I2, checked when an operation starts)
 *     control_busy <= control                          (I3)
 *     leased_busy <= reserved                          (I4)
 *
 *  - control: only metadata work runs here (see @c traffic_class::metadata).  Nothing else can
 *    occupy it, so a footer read or a HEAD always has a unit however busy scans are.  Metadata
 *    work that finds the pool full may also take a free general unit, like unleased work.
 *  - reserved: units of live exclusive leases.  An admitter that holds a lease holds the units:
 *    nothing else can start on them between the grant and the submission, or between two
 *    submissions.  A reserved unit is busy only while an operation of its lease runs.
 *  - unleased_busy: units unleased (legacy) operations occupy right now.  An unleased operation
 *    takes its unit when it starts and gives it back when the transport is done with it, so a
 *    backlog holds no units; (I2) keeps @c protected units out of its reach altogether.
 *
 * The driver calls @ref execution_ledger::try_begin before starting a physical operation and
 * @ref execution_ledger::end when the transport has finished with it; the admitter calls
 * @ref execution_ledger::try_acquire.  Both sides are safe to call from any thread.
 */

namespace cucascade::io {

class execution_ledger;
class execution_lease;

/// The pool the unit of a running operation came from.
enum class unit_source : std::uint8_t {
  none,     ///< no unit: the operation cannot start now
  general,  ///< an unreserved general unit (unleased work, metadata overflow)
  control,  ///< a unit of the metadata pool
  lease,    ///< a reserved unit of the operation's own lease
};

namespace detail {

/// Shared between a lease and every operation submitted under it.  Guarded by the ledger's mutex.
struct lease_state {
  std::shared_ptr<execution_ledger> ledger;
  traffic_class traffic{traffic_class::demand};
  bool exclusive{true};  ///< false for a metadata lease: a ticket for the shared control pool
  std::size_t units{0};  ///< reserved units (exclusive) or the holder's concurrency cap
  std::size_t busy{0};   ///< operations of this lease running right now
  bool released{false};  ///< the holder dropped it; busy units return as they finish
  /// The same for the GPU slots a cuFile lease reserves from the shared arena's ledger.
  std::shared_ptr<lease_state> slots;
};

}  // namespace detail

/**
 * @brief Move-only claim on execution units of one context.
 *
 * Holding the lease is what keeps other callers off the capacity: the units were taken when
 * @c try_acquire returned and stay taken until the lease is released, whether or not anything was
 * submitted yet.  Releasing it returns the idle units at once; a unit still running an operation
 * returns when that operation's physical I/O is over.  An operation submitted under a lease keeps
 * the lease's state alive by itself, so dropping the lease never invalidates work in flight.
 */
class execution_lease {
 public:
  execution_lease() noexcept = default;
  execution_lease(execution_lease&& other) noexcept : _state(std::move(other._state)) {}
  execution_lease& operator=(execution_lease&& other) noexcept
  {
    if (this != &other) {
      release();
      _state = std::move(other._state);
    }
    return *this;
  }
  execution_lease(execution_lease const&)            = delete;
  execution_lease& operator=(execution_lease const&) = delete;
  ~execution_lease() { release(); }

  [[nodiscard]] explicit operator bool() const noexcept { return _state != nullptr; }
  [[nodiscard]] bool valid() const noexcept { return _state != nullptr; }

  [[nodiscard]] traffic_class traffic() const noexcept
  {
    return _state ? _state->traffic : traffic_class::legacy;
  }
  /// Whether the units are this lease's alone (every class but metadata).
  [[nodiscard]] bool exclusive() const noexcept { return _state && _state->exclusive; }

  /// Units this lease may run operations on at once.
  [[nodiscard]] inline std::size_t units() const noexcept;
  /// Units running a physical operation right now.
  [[nodiscard]] inline std::size_t busy_units() const noexcept;
  /// Units free for a submission to start on immediately.
  [[nodiscard]] std::size_t idle_units() const noexcept
  {
    auto const total = units();
    auto const busy  = busy_units();
    return total > busy ? total - busy : 0;
  }
  /// GPU slots reserved with the units (cuFile); 0 otherwise.
  [[nodiscard]] inline std::size_t device_slots() const noexcept;

  /// Add @p extra_units, all or nothing.  A failed extension leaves the lease as it was.
  [[nodiscard]] inline bool try_extend(std::size_t extra_units);
  /// Give back up to @p count idle units; busy ones are never taken.  @return units given back.
  inline std::size_t shrink(std::size_t count) noexcept;
  /// Return everything.  Idle units go back now, busy ones as their operations finish.
  inline void release() noexcept;

  /// The ledger the units belong to, or null.
  [[nodiscard]] execution_ledger const* ledger() const noexcept
  {
    return _state ? _state->ledger.get() : nullptr;
  }

  /// For contexts: the state an operation submitted under this lease must hold.
  [[nodiscard]] std::shared_ptr<detail::lease_state> const& state() const noexcept
  {
    return _state;
  }

  /**
   * @brief For contexts: make @p slots (a lease of the shared arena's slot ledger) part of this
   *        lease, so that both are held and released together.
   *
   * @return false, leaving @p slots untouched, when this lease is empty or holds slots already.
   */
  bool attach_slots(execution_lease&& slots) noexcept
  {
    if (_state == nullptr || _state->slots != nullptr || slots._state == nullptr) { return false; }
    _state->slots = std::move(slots._state);
    return true;
  }

 private:
  friend class execution_ledger;
  explicit execution_lease(std::shared_ptr<detail::lease_state> state) noexcept
    : _state(std::move(state))
  {
  }
  std::shared_ptr<detail::lease_state> _state;
};

/**
 * @brief Names a lease without owning it.
 *
 * What a submission carries: copyable, and safe to keep for as long as work is outstanding.  It
 * keeps the lease's bookkeeping alive, not its units -- only the @c execution_lease holds those.
 * Work submitted through a reference whose lease was released meanwhile still runs, on unreserved
 * capacity like unleased work.
 */
class lease_ref {
 public:
  lease_ref() noexcept = default;
  // NOLINTNEXTLINE(google-explicit-constructor): a lease is passed wherever a reference is taken
  lease_ref(execution_lease const& lease) noexcept : _state(lease.state()) {}

  [[nodiscard]] explicit operator bool() const noexcept { return _state != nullptr; }
  [[nodiscard]] bool valid() const noexcept { return _state != nullptr; }
  [[nodiscard]] traffic_class traffic() const noexcept
  {
    return _state ? _state->traffic : traffic_class::legacy;
  }
  [[nodiscard]] execution_ledger const* ledger() const noexcept
  {
    return _state ? _state->ledger.get() : nullptr;
  }
  /// Units of the lease free for a submission to start on right now.
  [[nodiscard]] inline std::size_t idle_units() const noexcept;
  [[nodiscard]] std::shared_ptr<detail::lease_state> const& state() const noexcept
  {
    return _state;
  }

 private:
  std::shared_ptr<detail::lease_state> _state;
};

/// Every counter of a ledger, read under one lock.
struct ledger_counts {
  std::size_t units{0};
  std::size_t control_units{0};
  std::size_t protected_units{0};
  std::size_t reserved_units{0};
  std::size_t unleased_busy_units{0};
  std::size_t control_busy_units{0};
  std::size_t leased_busy_units{0};
  std::uint64_t generation{0};

  [[nodiscard]] constexpr std::size_t general_units() const noexcept
  {
    return units - control_units;
  }
  /// What an exclusive lease could take right now.
  [[nodiscard]] constexpr std::size_t reservable_units() const noexcept
  {
    auto const used = reserved_units + unleased_busy_units;
    return general_units() > used ? general_units() - used : 0;
  }
  /// Most general units unleased work may hold at once.
  [[nodiscard]] constexpr std::size_t unleased_limit() const noexcept
  {
    return general_units() - protected_units;
  }
  /// General units unleased work could start on right now.
  [[nodiscard]] constexpr std::size_t unleased_available() const noexcept
  {
    auto const limit = unleased_limit();
    auto const used  = reserved_units + unleased_busy_units;
    auto const open  = limit > unleased_busy_units ? limit - unleased_busy_units : 0;
    auto const idle  = general_units() > used ? general_units() - used : 0;
    return open < idle ? open : idle;
  }
  /// Whether (I1), (I3) and (I4) hold.  (I2) can be exceeded for a moment after
  /// @c set_protected_units, until running unleased operations finish.
  [[nodiscard]] constexpr bool consistent() const noexcept
  {
    return control_units <= units && protected_units <= general_units() &&
           reserved_units + unleased_busy_units <= general_units() &&
           control_busy_units <= control_units && leased_busy_units <= reserved_units;
  }
};

/**
 * @brief The unit accounting of one driver.  See the file comment for the invariants.
 */
class execution_ledger : public std::enable_shared_from_this<execution_ledger> {
 public:
  /**
   * @param units           everything the driver can run at once
   * @param control_units   set aside for metadata; clamped to @p units
   * @param protected_units general units only leases may take; clamped to what is left
   */
  [[nodiscard]] static std::shared_ptr<execution_ledger> create(std::size_t units,
                                                                std::size_t control_units,
                                                                std::size_t protected_units = 0)
  {
    return std::shared_ptr<execution_ledger>(
      new execution_ledger(units, control_units, protected_units));
  }

  execution_ledger(execution_ledger const&)            = delete;
  execution_ledger& operator=(execution_ledger const&) = delete;

  // ---- admitter side --------------------------------------------------------------------------

  /**
   * @brief Reserve @p request.units, whole or not at all.
   *
   * Metadata: a shared ticket for the control pool, granted while the pool exists and the request
   * fits in it.  It reserves nothing exclusively: the pool is every metadata caller's, and what it
   * guarantees is that metadata never waits for anything but other metadata.
   *
   * Every other class: @p request.units general units become this lease's alone, taken only from
   * units that are neither reserved nor busy.
   *
   * @return the lease, or an empty one when the request cannot be met right now.
   */
  [[nodiscard]] execution_lease try_acquire(execution_request const& request)
  {
    if (request.units == 0) { return {}; }
    auto state       = std::make_shared<detail::lease_state>();
    state->ledger    = shared_from_this();
    state->traffic   = request.traffic;
    state->units     = request.units;
    state->exclusive = request.traffic != traffic_class::metadata;
    std::lock_guard lock(_mutex);
    if (_closed) { return {}; }
    if (!state->exclusive) {
      if (request.units > _control) { return {}; }
      return execution_lease{std::move(state)};
    }
    if (request.units > reservable_locked()) { return {}; }
    _reserved += request.units;
    return execution_lease{std::move(state)};
  }

  /**
   * @brief Keep @p count general units for leases only.
   *
   * Unleased work never starts while it already holds <tt>general - protected</tt> units, so a
   * lease can always be granted from the protected units whatever the legacy backlog.  Raising
   * the value does not interrupt running operations; it stops new unleased ones from starting
   * until enough of them finished.
   *
   * @return the value in force, clamped to the general units.
   */
  std::size_t set_protected_units(std::size_t count) noexcept
  {
    std::size_t in_force = 0;
    bool lowered         = false;
    {
      std::lock_guard lock(_mutex);
      auto const before = _protected;
      _protected        = std::min(count, _units - _control);
      in_force          = _protected;
      lowered           = in_force < before;
    }
    // Unleased work may start on what was given up: its driver has to look again.
    if (lowered) { _returned.notify(); }
    return in_force;
  }

  /**
   * @brief Resize the metadata pool to @p count units, as far as that is possible right now.
   *
   * The pool grows only into general units that are neither reserved nor busy, and shrinks only
   * down to the control units that are running an operation: no lease loses a unit and nothing
   * running is interrupted.  Call again (for example from an @ref execution_returned
   * subscription) to get the rest of the way.  The protected units stay within the general units
   * that are left.
   *
   * A driver starts with the pool its configuration names, often none: existing callers then
   * keep every unit.  An admitter that issues leases sets one aside first, so that metadata never
   * waits for scans it admitted itself.
   *
   * @return the pool size in force.
   */
  std::size_t set_control_units(std::size_t count) noexcept
  {
    std::size_t in_force = 0;
    bool freed           = false;
    {
      std::lock_guard lock(_mutex);
      auto const target = std::min(count, _units);
      if (target > _control) {
        _control += std::min(target - _control, reservable_locked());
      } else if (target < _control) {
        auto const before = _control;
        _control          = std::max(target, _control_busy);
        freed             = _control < before;
      }
      _protected = std::min(_protected, _units - _control);
      in_force   = _control;
    }
    if (freed) { _returned.notify(); }
    return in_force;
  }

  // ---- driver side ----------------------------------------------------------------------------

  /**
   * @brief Take the unit a physical operation is about to run on.
   *
   * @param traffic  the class of the operation (its lease's class when it has one)
   * @param lease    the state of the lease it was submitted under, or null for unleased work
   * @param overflow whether metadata may take a free general unit when the control pool is busy.
   *                 A driver passes false to apply a fairness rule of its own to that overflow
   *                 (REST lets control-plane work hold at most half of the connections while data
   *                 waits); the control pool itself is never subject to it.
   * @return where the unit came from, or @c unit_source::none when the operation must wait.
   *         Pass the value to @ref end when the transport is done with the operation.
   */
  [[nodiscard]] unit_source try_begin(traffic_class traffic,
                                      detail::lease_state* lease,
                                      bool overflow = true) noexcept
  {
    std::lock_guard lock(_mutex);
    if (lease != nullptr && lease->exclusive && !lease->released) {
      // Its units are reserved: nothing but the lease's own operations can be in the way.
      if (lease->busy >= lease->units) { return unit_source::none; }
      ++lease->busy;
      ++_leased_busy;
      return unit_source::lease;
    }
    // Unleased work, metadata, and what was still queued under a lease its holder released: that
    // work lost its reservation with the lease and competes for a unit like unleased work.
    bool const metadata =
      traffic == traffic_class::metadata || (lease != nullptr && !lease->exclusive);
    if (lease != nullptr && !lease->exclusive && !lease->released && lease->busy >= lease->units) {
      return unit_source::none;  // the holder's own concurrency cap
    }
    if (metadata && _control_busy < _control) {
      ++_control_busy;
      if (lease != nullptr) { ++lease->busy; }
      return unit_source::control;
    }
    if (metadata && !overflow) { return unit_source::none; }
    auto const general = _units - _control;
    if (_unleased_busy < general - std::min(_protected, general) &&
        _reserved + _unleased_busy < general) {
      ++_unleased_busy;
      if (lease != nullptr) { ++lease->busy; }
      return unit_source::general;
    }
    return unit_source::none;
  }

  /// Give back the unit @ref try_begin handed out.  Allocates nothing.
  void end(unit_source source, detail::lease_state* lease) noexcept
  {
    bool returned = false;
    {
      std::lock_guard lock(_mutex);
      switch (source) {
        case unit_source::none: return;
        case unit_source::general:
          assert(_unleased_busy > 0);
          --_unleased_busy;
          returned = true;
          break;
        case unit_source::control:
          assert(_control_busy > 0);
          --_control_busy;
          returned = true;
          break;
        case unit_source::lease:
          assert(lease != nullptr && _leased_busy > 0);
          --_leased_busy;
          if (lease != nullptr && lease->released) {
            // The holder is gone: this unit was only waiting for its operation.  (Operations
            // that started after the release took a general unit and never get here.)
            assert(lease->units > 0 && _reserved > 0);
            --lease->units;
            --_reserved;
            returned = true;
          }
          break;
      }
      if (lease != nullptr) {
        assert(lease->busy > 0);
        --lease->busy;
      }
    }
    if (returned) { _returned.notify(); }
  }

  /**
   * @brief Take the unit @ref try_begin handed out away for good instead of giving it back.
   *
   * For a unit that stands for something that can go out of service while it is held: a GPU slot
   * whose last use cannot be shown to have ended is never handed out again.  The ledger shrinks
   * by the unit (and the unit's lease, if it has one, by its reservation); waiters are told, so
   * one that waits for the last unit of a ledger gives up.
   *
   * @return units still in service.
   */
  std::size_t retire(unit_source source, detail::lease_state* lease) noexcept
  {
    std::size_t left = 0;
    {
      std::lock_guard lock(_mutex);
      switch (source) {
        case unit_source::none: return _units;
        case unit_source::general:
          assert(_unleased_busy > 0);
          --_unleased_busy;
          break;
        case unit_source::control:
          assert(_control_busy > 0 && _control > 0);
          --_control_busy;
          --_control;
          break;
        case unit_source::lease:
          assert(lease != nullptr && _leased_busy > 0 && _reserved > 0);
          --_leased_busy;
          --_reserved;
          if (lease != nullptr) {
            assert(lease->units > 0);
            --lease->units;
          }
          break;
      }
      if (lease != nullptr) {
        assert(lease->busy > 0);
        --lease->busy;
      }
      assert(_units > 0);
      --_units;
      _protected = std::min(_protected, _units - _control);
      left       = _units;
    }
    _returned.notify();
    return left;
  }

  /// Refuse new leases (shutdown).  Units already held stay accounted until they are returned.
  void close() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _closed = true;
    }
    _returned.notify();
  }

  // ---- observation ----------------------------------------------------------------------------

  [[nodiscard]] ledger_counts counts() const noexcept
  {
    std::lock_guard lock(_mutex);
    return {_units,
            _control,
            _protected,
            _reserved,
            _unleased_busy,
            _control_busy,
            _leased_busy,
            _returned.generation()};
  }

  /// Fires whenever a unit becomes available to someone else: an unleased or control operation
  /// finished, a lease was released or shrunk, or a released lease's operation finished.
  [[nodiscard]] capacity_notifier& execution_returned() noexcept { return _returned; }
  [[nodiscard]] capacity_notifier const& execution_returned() const noexcept { return _returned; }

 private:
  friend class execution_lease;
  friend class lease_ref;

  execution_ledger(std::size_t units, std::size_t control_units, std::size_t protected_units)
    : _units(units),
      _control(std::min(control_units, units)),
      _protected(std::min(protected_units, units - std::min(control_units, units)))
  {
  }

  [[nodiscard]] std::size_t reservable_locked() const noexcept
  {
    auto const general = _units - _control;
    auto const used    = _reserved + _unleased_busy;
    return general > used ? general - used : 0;
  }

  [[nodiscard]] bool extend(detail::lease_state& lease, std::size_t extra) noexcept
  {
    std::lock_guard lock(_mutex);
    if (lease.released || _closed) { return false; }
    if (!lease.exclusive) {
      if (lease.units + extra > _control) { return false; }
      lease.units += extra;
      return true;
    }
    if (extra > reservable_locked()) { return false; }
    lease.units += extra;
    _reserved += extra;
    return true;
  }

  /// Return up to @p count idle units of @p lease; with @p all, mark it released as well.
  std::size_t give_back(detail::lease_state& lease, std::size_t count, bool all) noexcept
  {
    std::size_t given = 0;
    {
      std::lock_guard lock(_mutex);
      if (lease.released) { return 0; }
      auto const idle = lease.units > lease.busy ? lease.units - lease.busy : 0;
      given           = all ? idle : std::min(idle, count);
      if (lease.exclusive) {
        assert(_reserved >= given);
        lease.units -= given;
        _reserved -= given;
      } else if (!all) {
        lease.units -= given;  // a metadata ticket only lowers its own cap
      }
      if (all) { lease.released = true; }
    }
    if (given != 0 && lease.exclusive) { _returned.notify(); }
    return given;
  }

  [[nodiscard]] std::size_t units_of(detail::lease_state const& lease) const noexcept
  {
    std::lock_guard lock(_mutex);
    return lease.units;
  }

  [[nodiscard]] std::size_t busy_of(detail::lease_state const& lease) const noexcept
  {
    std::lock_guard lock(_mutex);
    return lease.busy;
  }

  [[nodiscard]] std::size_t idle_of(detail::lease_state const& lease) const noexcept
  {
    std::lock_guard lock(_mutex);
    if (lease.released) { return 0; }
    return lease.units > lease.busy ? lease.units - lease.busy : 0;
  }

  mutable std::mutex _mutex;
  std::size_t _units;  ///< shrinks only by @ref retire
  std::size_t _control;
  std::size_t _protected{0};
  std::size_t _reserved{0};
  std::size_t _unleased_busy{0};
  std::size_t _control_busy{0};
  std::size_t _leased_busy{0};
  bool _closed{false};
  capacity_notifier _returned;
};

inline std::size_t execution_lease::units() const noexcept
{
  return _state ? _state->ledger->units_of(*_state) : 0;
}

inline std::size_t execution_lease::busy_units() const noexcept
{
  return _state ? _state->ledger->busy_of(*_state) : 0;
}

inline std::size_t lease_ref::idle_units() const noexcept
{
  return _state ? _state->ledger->idle_of(*_state) : 0;
}

inline std::size_t execution_lease::device_slots() const noexcept
{
  return _state && _state->slots ? _state->slots->ledger->units_of(*_state->slots) : 0;
}

inline bool execution_lease::try_extend(std::size_t extra_units)
{
  if (_state == nullptr) { return false; }
  return extra_units == 0 || _state->ledger->extend(*_state, extra_units);
}

inline std::size_t execution_lease::shrink(std::size_t count) noexcept
{
  return _state ? _state->ledger->give_back(*_state, count, false) : 0;
}

inline void execution_lease::release() noexcept
{
  if (_state == nullptr) { return; }
  if (_state->slots != nullptr) { _state->slots->ledger->give_back(*_state->slots, 0, true); }
  _state->ledger->give_back(*_state, 0, true);
  _state.reset();
}

/// The counters of @p ledger in the public capacity form.
[[nodiscard]] inline usable_capacity to_capacity(ledger_counts const& counts) noexcept
{
  usable_capacity out;
  out.units               = counts.units;
  out.control_units       = counts.control_units;
  out.protected_units     = counts.protected_units;
  out.reserved_units      = counts.reserved_units;
  out.unleased_busy_units = counts.unleased_busy_units;
  out.control_busy_units  = counts.control_busy_units;
  out.leased_busy_units   = counts.leased_busy_units;
  out.reservable_units    = counts.reservable_units();
  out.ready_units         = counts.units;
  out.generation          = counts.generation;
  return out;
}

}  // namespace cucascade::io
