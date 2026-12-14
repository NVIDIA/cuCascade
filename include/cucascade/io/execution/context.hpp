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
#include <cucascade/io/execution/operation.hpp>
#include <cucascade/io/execution/staged_result.hpp>
#include <cucascade/io/execution/types.hpp>

#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

/**
 * @file context.hpp
 * @brief The RX and TX contexts: one driver's execution, without any staging of its own.
 *
 * A context is one physical execution resource -- the connections of a REST worker, the ring of a
 * local io_uring worker, the lanes of a cuFile reactor -- seen from one direction.  It owns the
 * transport (connections, signing, TLS, retries, validation, alignment handling, its scratch) and
 * nothing else: the bytes go to storage the submitter attached and still owns.
 *
 * How an admitter holds capacity across its own admission (no window in which someone else can
 * take it):
 *
 *     auto lease = ctx.try_acquire({traffic_class::demand, units});  // the units are taken NOW
 *     if (!lease) { ... wait on ctx.execution_returned(), retry ... }
 *     ctx.warm(lease);          // optional: connect / register for exactly these units
 *     ... admit storage, publish, whatever else, for as long as needed ...
 *     auto op = ctx.submit(lease, std::move(request));  // starts on the lease's own units
 *     ... op completes: the units are idle again and still the lease's ...
 *     lease.release();          // or let it go out of scope
 *
 * @c warmup (without a lease) only prepares transport state and reports capacity.  It reserves
 * nothing, so what it reports can be gone a moment later: reserve first, then warm.
 *
 * Execution is returned before the result is delivered: when an operation's callbacks run (and
 * when @c ready() turns true) the units it ran on are idle in its lease, or back in the ledger if
 * the lease was released, and the transport no longer touches the storage.
 */

namespace cucascade::io {

using rx_operation = io_operation<staged_result>;
using tx_operation = io_operation<tx_result>;

/// What RX and TX contexts share: capability discovery, capacity and leases.
class execution_context {
 public:
  virtual ~execution_context() = default;

  /// What this context can do.  Constant for its lifetime.
  [[nodiscard]] virtual io_capabilities capabilities() const noexcept = 0;

  /// Every unit counter of the driver, read at one instant.
  [[nodiscard]] virtual usable_capacity capacity() const noexcept = 0;

  /**
   * @brief Start the driver if needed and prepare transport state for @p units of them
   *        (connections, ring registration, lanes), independently of any staging.
   *
   * Idempotent; call again to ask for more.  Reserves nothing.
   *
   * @return the capacity as of the end of the call; @c ready_units says how much is prepared.
   */
  virtual usable_capacity warmup(std::size_t units) = 0;

  /**
   * @brief Prepare transport state for the units @p lease holds.
   * @return how many of them are ready; the rest still run, after their setup.
   */
  virtual std::size_t warm(execution_lease const& lease) = 0;

  /**
   * @brief Keep @p units general units for leases only, out of reach of unleased traffic.
   * @return the value in force (see @c execution_ledger::set_protected_units).
   */
  virtual std::size_t set_protected_units(std::size_t units) noexcept = 0;

  /**
   * @brief Resize the metadata pool: units only @c traffic_class::metadata runs on.
   *
   * A driver that serves existing callers starts with the pool its configuration names, often
   * none, so that they keep every unit.  An admitter that issues leases sets a unit aside before
   * it reserves the rest: control-plane calls and unleased metadata reads then never wait for
   * the scans it admitted.  The change takes effect as far as idle, unreserved units allow (see
   * @c execution_ledger::set_control_units); call again after execution returned to complete it.
   *
   * @return the pool size in force.  A context that cannot resize its pool returns the size it
   *         has.
   */
  virtual std::size_t set_control_units(std::size_t units) noexcept
  {
    (void)units;
    return capacity().control_units;
  }

  /**
   * @brief Reserve execution, whole or not at all, without waiting.
   *
   * The returned lease holds the units from this moment on.  Metadata leases are tickets for the
   * shared control pool (see @c execution_ledger::try_acquire).
   *
   * @return the lease, or an empty one when the request cannot be met now.  Subscribe to
   *         @ref execution_returned and recheck its generation to wait without a lost wakeup.
   */
  [[nodiscard]] virtual execution_lease try_acquire(execution_request const& request) = 0;

  /**
   * @brief Check out GPU slots of the device staging this context moves bytes through, without
   *        waiting.
   *
   * Only a context that reports @c usable_capacity::device_slots has any (cuFile).  Under a lease
   * that reserved @c execution_request::device_slots the slots come out of that reservation, so
   * they are there; otherwise (an empty reference, or a lease without slots) they are taken like
   * unleased work takes them, from what no lease reserved.  A slot is storage: it goes back to
   * the arena when the last copy of its span is gone -- after the last copy out of it retired --
   * and that has nothing to do with when the lane that filled it was returned.
   *
   * @return the slots obtained, each one whole slot of @c usable_capacity::device_slot_bytes:
   *         fewer than asked, possibly none.  Empty for a host backend.
   */
  [[nodiscard]] virtual std::vector<owned_span> checkout_slots(lease_ref const& lease,
                                                               std::size_t slots)
  {
    (void)lease;
    (void)slots;
    return {};
  }

  /**
   * @brief Drive the context for a bounded turn.
   *
   * For a context with a fixed driver (@c io_capabilities::fixed_driver) the backend thread does
   * the work and this only reports whether anything is outstanding.  For a context its owner
   * drives, this submits what is runnable and reaps up to @p max_completions completions.
   *
   * @return completions delivered by this call.
   */
  virtual std::size_t progress(
    std::size_t max_completions = std::numeric_limits<std::size_t>::max()) = 0;

  /// Fires when execution units became available to others (see @c execution_ledger).
  [[nodiscard]] virtual capacity_notifier& execution_returned() noexcept = 0;

  /// Stop accepting work.  Operations already accepted settle (as @c io_exec_errc::shutdown if
  /// they were never issued); leases stay valid objects but grant nothing further.
  virtual void shutdown() noexcept = 0;
};

/**
 * @brief Reads into attached storage.
 *
 * A submission must carry everything the read needs: once accepted it completes without another
 * allocation, another admission or a turn behind unrelated queued requests.  Whatever the context
 * needs per operation (descriptors, retry state, completion capacity) is set aside while it
 * accepts the request, so @ref submit either throws before anything was published (out of memory,
 * nothing accepted, nothing to clean up) or returns an operation that will settle.
 */
class rx_context : public execution_context {
 public:
  /**
   * @brief Read @p request on the units of @p lease.
   *
   * @p lease is usually the @c execution_lease itself (it converts); a @c lease_ref lets a
   * component that issues several requests over time (a windowed reader) keep naming the lease
   * without owning it.
   *
   * The request starts on the driver's next turn, ahead of all unleased backlog.  When it needs
   * more physical operations than the lease has idle units, the rest wait for the lease's own
   * units only.  Problems with the request are reported through the operation, completed before
   * this returns: @c no_lease (empty lease or one of another context), @c invalid_request,
   * @c not_supported, @c shutdown.
   */
  [[nodiscard]] virtual std::shared_ptr<rx_operation> submit(lease_ref const& lease,
                                                             rx_request request) = 0;

  /**
   * @brief Read @p request without a lease, as @p traffic.
   *
   * @c traffic_class::metadata runs on the control pool (a footer read after a stash miss): it
   * waits only for other metadata, never for scans or legacy backlog.  Every other class shares
   * the unreserved general units with legacy traffic, in arrival order.
   */
  [[nodiscard]] virtual std::shared_ptr<rx_operation> submit_unleased(
    rx_request request, traffic_class traffic = traffic_class::legacy) = 0;

  /// Drive (or wait for the fixed driver) until @p operation completed or @p timeout passed.
  /// @return whether it completed.
  template <class Rep, class Period>
  bool run_until_complete(rx_operation const& operation, std::chrono::duration<Rep, Period> timeout)
  {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (!operation.ready()) {
      auto const now = std::chrono::steady_clock::now();
      if (now >= deadline) { return false; }
      if (progress() == 0) {
        auto const left = deadline - now;
        auto const turn = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::milliseconds(1));
        (void)operation.wait_for(std::min(left, turn));
      }
    }
    return true;
  }
};

/**
 * @brief Writes from attached storage.  The same acceptance rule as @ref rx_context.
 */
class tx_context : public execution_context {
 public:
  /// Write @p request on the units of @p lease (see @c rx_context::submit).
  [[nodiscard]] virtual std::shared_ptr<tx_operation> submit(lease_ref const& lease,
                                                             tx_request request) = 0;

  /// Write @p request without a lease, as @p traffic (see @c rx_context::submit_unleased).
  [[nodiscard]] virtual std::shared_ptr<tx_operation> submit_unleased(
    tx_request request, traffic_class traffic = traffic_class::legacy) = 0;

  /// Drive (or wait for the fixed driver) until @p operation completed or @p timeout passed.
  template <class Rep, class Period>
  bool run_until_complete(tx_operation const& operation, std::chrono::duration<Rep, Period> timeout)
  {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (!operation.ready()) {
      auto const now = std::chrono::steady_clock::now();
      if (now >= deadline) { return false; }
      if (progress() == 0) {
        auto const left = deadline - now;
        auto const turn = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::milliseconds(1));
        (void)operation.wait_for(std::min(left, turn));
      }
    }
    return true;
  }
};

}  // namespace cucascade::io
