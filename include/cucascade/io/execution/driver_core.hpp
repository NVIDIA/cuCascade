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

#include <cucascade/io/execution/context.hpp>
#include <cucascade/io/execution/request_state.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

/**
 * @file driver_core.hpp
 * @brief The bookkeeping a context's driver needs, apart from its transport.
 *
 * A context that owns its driver (a dedicated ring, a set of lanes) accepts requests here and asks
 * for the physical operations that may start.  The core validates and plans a request on the
 * submitter's thread, keeps the queues (leased, metadata, unleased, background), takes a ledger
 * unit for every operation it hands out and returns it before the request's result is delivered.
 *
 *   - Leased requests go first and wait only for the units of their own lease.
 *   - Unleased metadata waits only for other metadata (the control pool, then free general units).
 *   - Other unleased requests share what is left, in arrival order.
 *   - Unleased @c traffic_class::speculative requests (a managed read of @c io_priority::low) come
 *     last, in arrival order among themselves: they run on what every other queue left idle.
 *
 * Nothing is allocated on the driver's side: a request arrives as a list node that is spliced
 * from queue to queue, and @ref take writes only into capacity the driver reserved.
 */

namespace cucascade::io {

/// What a transport keeps with one accepted request (descriptors, iovecs).  Built while the
/// request is accepted, on the submitter's thread.
struct driver_payload {
  virtual ~driver_payload() = default;
};

/// One accepted request of either direction.
struct driver_request {
  io_direction direction{io_direction::rx};
  traffic_class traffic{traffic_class::legacy};
  std::shared_ptr<detail::lease_state> lease;
  std::size_t max_parallel{0};
  std::unique_ptr<driver_payload> payload;

  std::unique_ptr<rx_request_state> rx;  ///< a read: its plan and its result
  std::shared_ptr<rx_operation> rx_op;

  tx_request tx;  ///< a write: one physical operation per extent, then the flush
  std::shared_ptr<tx_operation> tx_op;

  /// Physical operations of the request.
  [[nodiscard]] std::size_t ops() const noexcept
  {
    return direction == io_direction::rx ? rx->plan().ops.size()
                                         : tx.extents.size() + (tx.flush ? 1u : 0u);
  }

 private:
  friend class driver_core;
  [[nodiscard]] bool cancel_requested() const noexcept
  {
    return direction == io_direction::rx ? rx_op->cancel_requested() : tx_op->cancel_requested();
  }

  // Guarded by the core's mutex.
  std::size_t next{0};     ///< next physical operation to hand out
  std::size_t running{0};  ///< physical operations handed out and not finished
  tx_result tx_outcome;
  bool delivered{false};
};

/// One physical operation a driver was handed.  It holds a ledger unit until it is finished.
struct driver_flight {
  std::shared_ptr<driver_request> owner;
  std::size_t index{0};
  unit_source unit{unit_source::none};

  [[nodiscard]] bool is_read() const noexcept { return owner->direction == io_direction::rx; }
  /// The planned read (a read flight).
  [[nodiscard]] planned_op const& read() const noexcept { return owner->rx->plan().ops[index]; }
  /// Whether this is the flush that ends a write request.
  [[nodiscard]] bool is_flush() const noexcept
  {
    return !is_read() && index == owner->tx.extents.size();
  }
  /// The extent to write (a write flight that is not the flush).
  [[nodiscard]] tx_extent const& write() const noexcept { return owner->tx.extents[index]; }
};

/**
 * @brief Queues, ledger accounting and delivery for one driver.
 *
 * Thread safety: submissions come from any thread; @ref take and @ref finish may be called from
 * any thread as well (a ring has one driver thread, lanes have several).
 */
class driver_core {
 public:
  /**
   * @param ledger the units of the driver
   * @param wake   called outside the core's lock whenever the driver has something to look at
   *               (new work, a cancellation).  It must stay callable for as long as operations
   *               of this core exist, so it should hold the driver weakly.
   */
  driver_core(std::shared_ptr<execution_ledger> ledger, std::function<void()> wake)
    : _ledger(std::move(ledger)), _wake(std::move(wake))
  {
  }

  driver_core(driver_core const&)            = delete;
  driver_core& operator=(driver_core const&) = delete;

  [[nodiscard]] std::shared_ptr<execution_ledger> const& ledger() const noexcept { return _ledger; }

  /**
   * @brief Accept a read.
   *
   * @param prepare called as <tt>std::exception_ptr prepare(driver_request&)</tt> once the request
   *                is planned: it builds the transport's payload and returns null, or the error
   *                to refuse the request with.  If it throws, nothing was accepted.
   */
  template <class Prepare>
  [[nodiscard]] std::shared_ptr<rx_operation> submit_rx(lease_ref const* lease,
                                                        rx_request request,
                                                        traffic_class traffic,
                                                        io_capabilities const& capabilities,
                                                        std::size_t object_size,
                                                        Prepare&& prepare)
  {
    auto operation = std::make_shared<rx_operation>();
    auto refuse    = [&](std::exception_ptr error) {
      staged_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    };
    if (auto error = check_lease(lease)) { return refuse(std::move(error)); }
    if (auto error = validate(request)) { return refuse(std::move(error)); }

    request_list staged;
    staged.push_back(std::make_shared<driver_request>());
    auto& entry        = *staged.back();
    entry.direction    = io_direction::rx;
    entry.traffic      = traffic;
    entry.max_parallel = request.max_parallel;
    entry.rx_op        = operation;
    if (lease != nullptr) { entry.lease = lease->state(); }
    // A leased request is sized for the units its lease has idle; unleased work holds no
    // capacity, so it is planned for one unit.  Never from backlog.
    auto const usable =
      lease != nullptr ? std::max<std::size_t>(lease->idle_units(), 1) : std::size_t{1};
    auto const limits = limits_for(capabilities, request, usable, object_size);
    entry.rx          = std::make_unique<rx_request_state>(std::move(request), limits);
    if (entry.rx->settled()) {  // nothing to read: every extent lies past the end
      entry.rx->deliver(*operation);
      return operation;
    }
    if (auto error = prepare(entry)) { return refuse(std::move(error)); }
    operation->set_cancel_hook(_wake);
    if (!enqueue(staged)) {
      return refuse(make_exec_error(io_exec_errc::shutdown, "the execution context was shut down"));
    }
    return operation;
  }

  /// Accept a write.  @p prepare as for @ref submit_rx.
  template <class Prepare>
  [[nodiscard]] std::shared_ptr<tx_operation> submit_tx(lease_ref const* lease,
                                                        tx_request request,
                                                        traffic_class traffic,
                                                        Prepare&& prepare)
  {
    auto operation = std::make_shared<tx_operation>();
    auto refuse    = [&](std::exception_ptr error) {
      tx_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    };
    if (auto error = check_lease(lease)) { return refuse(std::move(error)); }
    if (auto error = validate(request)) { return refuse(std::move(error)); }

    request_list staged;
    staged.push_back(std::make_shared<driver_request>());
    auto& entry     = *staged.back();
    entry.direction = io_direction::tx;
    entry.traffic   = traffic;
    entry.tx_op     = operation;
    entry.tx_outcome.extents.assign(request.extents.size(), extent_status::pending);
    entry.tx = std::move(request);
    if (lease != nullptr) { entry.lease = lease->state(); }
    if (auto error = prepare(entry)) { return refuse(std::move(error)); }
    operation->set_cancel_hook(_wake);
    if (!enqueue(staged)) {
      return refuse(make_exec_error(io_exec_errc::shutdown, "the execution context was shut down"));
    }
    return operation;
  }

  /**
   * @brief Hand out the operations that can start now.
   *
   * Appends to @p out without growing it: at most <tt>out.capacity() - out.size()</tt> operations
   * (and at most @p max) are taken, so reserve the driver's width once.  Requests that are over
   * without any operation left on the transport (cancelled, stopped, an earlier operation
   * failed) are delivered here.
   *
   * @return operations appended.
   */
  std::size_t take(std::vector<driver_flight>& out,
                   std::size_t max = std::numeric_limits<std::size_t>::max()) noexcept
  {
    request_list finished;
    request_list issued;  // nodes of fully issued requests, freed outside the lock
    std::size_t taken = 0;
    {
      std::lock_guard lock(_mutex);
      for (auto* queue : {&_leased, &_metadata, &_unleased, &_background}) {
        bool const fifo = queue == &_unleased || queue == &_background;
        for (auto it = queue->begin(); it != queue->end();) {
          auto const at = it++;
          auto& entry   = **at;
          bool blocked  = false;
          while (entry.next < entry.ops()) {
            bool const cancelled = entry.cancel_requested();
            if (_stopped || cancelled || failed(entry)) {
              drop_rest(entry, cancelled);
              break;
            }
            if (entry.max_parallel != 0 && entry.running >= entry.max_parallel) {
              blocked = true;
              break;
            }
            // The flush follows every write of its request.
            bool const flush =
              entry.direction == io_direction::tx && entry.next == entry.tx.extents.size();
            if ((flush && entry.running != 0) || taken == max || out.size() == out.capacity()) {
              blocked = true;
              break;
            }
            auto const unit = _ledger->try_begin(entry.traffic, entry.lease.get());
            if (unit == unit_source::none) {
              blocked = true;
              break;
            }
            out.push_back(driver_flight{*at, entry.next++, unit});
            ++entry.running;
            ++_in_flight;
            ++taken;
          }
          if (entry.next == entry.ops()) {
            if (entry.running == 0 && !entry.delivered) {
              entry.delivered = true;
              finished.splice(finished.end(), *queue, at);
            } else {
              issued.splice(issued.end(), *queue, at);
            }
          } else if (fifo && blocked) {
            break;
          }
        }
      }
    }
    for (auto& entry : finished) {
      deliver(*entry);
    }
    return taken;
  }

  /**
   * @brief Report @p flight: success when @p error is null, a terminal failure otherwise.
   *
   * The unit goes back first; then, if this was the last operation of its request, the result is
   * delivered.  The flight is empty afterwards.
   */
  void finish(driver_flight& flight, std::exception_ptr error) noexcept
  {
    auto owner  = std::move(flight.owner);
    auto& entry = *owner;
    bool done   = false;
    if (entry.direction == io_direction::rx) {
      if (error != nullptr) {
        entry.rx->op_failed(flight.index, std::move(error));
      } else {
        entry.rx->op_succeeded(flight.index);
      }
    }
    {
      std::lock_guard lock(_mutex);
      if (entry.direction == io_direction::tx) { record_write(entry, flight.index, error); }
      --entry.running;
      --_in_flight;
      done = entry.next == entry.ops() && entry.running == 0 && !entry.delivered;
      if (done) { entry.delivered = true; }
    }
    // Execution goes back before anything is delivered.
    _ledger->end(flight.unit, entry.lease.get());
    flight.unit = unit_source::none;
    if (done) { deliver(entry); }
  }

  /// Stop accepting work.  What is queued is dropped (as @c shutdown) by the next @ref take.
  void stop() noexcept
  {
    std::lock_guard lock(_mutex);
    _stopped = true;
  }

  /// Accept work again after @ref stop (a driver that is restarted).
  void resume() noexcept
  {
    std::lock_guard lock(_mutex);
    _stopped = false;
  }

  [[nodiscard]] bool stopped() const noexcept
  {
    std::lock_guard lock(_mutex);
    return _stopped;
  }

  /// Operations handed out and not finished.
  [[nodiscard]] std::size_t in_flight() const noexcept
  {
    std::lock_guard lock(_mutex);
    return _in_flight;
  }

  /// Whether a request still has operations to hand out.
  [[nodiscard]] bool has_queued() const noexcept
  {
    std::lock_guard lock(_mutex);
    return !_leased.empty() || !_metadata.empty() || !_unleased.empty() || !_background.empty();
  }

 private:
  using request_list = std::list<std::shared_ptr<driver_request>>;

  /// The error to refuse a submission with, or null: a lease must be a live one of this ledger.
  [[nodiscard]] std::exception_ptr check_lease(lease_ref const* lease) const
  {
    if (lease == nullptr) { return nullptr; }
    if (!lease->valid() || lease->ledger() != _ledger.get()) {
      return make_exec_error(io_exec_errc::no_lease, "submission carries no lease of this context");
    }
    return nullptr;
  }

  /// Queue the request in @p staged.  @return false when the core stopped.
  [[nodiscard]] bool enqueue(request_list& staged)
  {
    {
      std::lock_guard lock(_mutex);
      if (_stopped) { return false; }
      auto const& entry = *staged.front();
      auto& queue       = entry.lease != nullptr                        ? _leased
                          : entry.traffic == traffic_class::metadata    ? _metadata
                          : entry.traffic == traffic_class::speculative ? _background
                                                                        : _unleased;
      queue.splice(queue.end(), staged);
    }
    _wake();
    return true;
  }

  [[nodiscard]] static bool failed(driver_request const& entry) noexcept
  {
    return entry.direction == io_direction::rx ? entry.rx->failed()
                                               : entry.tx_outcome.error != nullptr;
  }

  /// Report every operation of @p entry not handed out yet as never issued.
  void drop_rest(driver_request& entry, bool cancelled) noexcept
  {
    std::exception_ptr error;
    try {
      error =
        _stopped ? make_exec_error(io_exec_errc::shutdown, "the execution context was shut down")
        : cancelled
          ? make_exec_error(io_exec_errc::cancelled, "interest was cancelled")
          : make_exec_error(io_exec_errc::cancelled, "not issued: an earlier operation failed");
    } catch (...) {
      error = std::current_exception();
    }
    while (entry.next < entry.ops()) {
      auto const index = entry.next++;
      if (entry.direction == io_direction::rx) {
        entry.rx->op_dropped(index, error);
        continue;
      }
      if (index < entry.tx_outcome.extents.size()) {
        entry.tx_outcome.extents[index] = extent_status::cancelled;
      }
      if (entry.tx_outcome.error == nullptr) { entry.tx_outcome.error = error; }
    }
  }

  /// Account one finished write operation.  Caller holds @c _mutex.
  static void record_write(driver_request& entry,
                           std::size_t index,
                           std::exception_ptr const& error) noexcept
  {
    bool const flush = index == entry.tx.extents.size();
    if (error != nullptr) {
      if (!flush) { entry.tx_outcome.extents[index] = extent_status::failed; }
      if (entry.tx_outcome.error == nullptr) { entry.tx_outcome.error = error; }
      ++entry.tx_outcome.physical_ops;
      return;
    }
    ++entry.tx_outcome.physical_ops;
    if (flush) {
      entry.tx_outcome.flushed = true;
      return;
    }
    entry.tx_outcome.extents[index] = extent_status::valid;
    entry.tx_outcome.bytes += entry.tx.extents[index].file.size;
  }

  static void deliver(driver_request& entry) noexcept
  {
    if (entry.direction == io_direction::rx) {
      entry.rx->deliver(*entry.rx_op);
      return;
    }
    // The sources are only read while their writes run: let go of them before the completion.
    entry.tx.extents.clear();
    try {
      entry.tx_op->complete(std::move(entry.tx_outcome));
    } catch (...) {  // a consumer's callback failed; the result itself was delivered
    }
  }

  std::shared_ptr<execution_ledger> _ledger;
  std::function<void()> _wake;

  mutable std::mutex _mutex;
  request_list _leased;
  request_list _metadata;
  request_list _unleased;
  /// Unleased speculative work: served in order, after every other queue had its turn.
  request_list _background;
  std::size_t _in_flight{0};
  bool _stopped{false};
};

}  // namespace cucascade::io
