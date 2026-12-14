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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

/**
 * @file fake_backend.hpp
 * @brief A backend with no transport: the execution contract, exactly as the real contexts keep
 *        it, over bytes computed from the file offset.
 *
 * For host-only tests of anything built on @c rx_context / @c tx_context (admission, windows,
 * copies, handles).  It uses the same ledger, planner and request state as the real backends, so
 * unit accounting and request geometry are the ones production code sees.  Completions can be
 * held to make a test deterministic: an operation is issued (it holds its unit) and stays on the
 * "transport" until the test releases it.
 */

namespace cucascade::io::testing {

/// The byte the fake object holds at @p offset.
[[nodiscard]] constexpr std::uint8_t fake_byte(std::uint64_t seed, std::size_t offset) noexcept
{
  auto const mixed = (static_cast<std::uint64_t>(offset) + seed) * 0x9E3779B97F4A7C15ull;
  return static_cast<std::uint8_t>(mixed >> 56);
}

/// Configuration of a @c fake_backend.
struct fake_backend_config {
  std::size_t units{4};
  std::size_t control_units{1};
  std::size_t protected_units{0};
  /// Size of the object every request reads; reads are cut here.
  std::size_t object_size{std::numeric_limits<std::size_t>::max()};
  std::uint64_t seed{0};
  /// Run a driver thread (a fixed driver).  Otherwise the owner drives with @c progress().
  bool fixed_driver{false};
  std::size_t alignment{1};
  std::size_t min_op_bytes{0};
  std::size_t target_op_bytes{std::size_t{8} << 20};
  std::size_t max_op_bytes{0};
  std::size_t max_spans_per_op{0};
  std::size_t max_gap_bytes{0};
};

/// One physical operation the fake issued, for assertions on geometry and accounting.
struct fake_physical_op {
  std::uint64_t sequence{0};
  io_direction direction{io_direction::rx};
  range file;
  std::size_t spans{0};
  std::size_t logical_bytes{0};
  std::size_t gap_bytes{0};
  traffic_class traffic{traffic_class::legacy};
  unit_source unit{unit_source::none};
  bool leased{false};
};

/**
 * @brief One fake driver with an RX and a TX context over the same units.
 *
 * Thread safety: every member may be called from any thread.  With @c fixed_driver false the
 * owner's @c progress() calls do all the work, on the calling thread.
 */
class fake_backend : public std::enable_shared_from_this<fake_backend> {
 public:
  [[nodiscard]] static std::shared_ptr<fake_backend> create(fake_backend_config config = {})
  {
    auto backend = std::shared_ptr<fake_backend>(new fake_backend(config));
    backend->_rx = std::make_shared<rx_side>(backend.get());
    backend->_tx = std::make_shared<tx_side>(backend.get());
    // Units coming back (a lease released, an operation of another request done) can unblock
    // queued work, so the driver has to hear about them.
    backend->_on_return = backend->_ledger->execution_returned().subscribe(
      [weak = std::weak_ptr<fake_backend>(backend)](std::uint64_t) {
        if (auto alive = weak.lock()) { alive->wake(); }
      });
    if (config.fixed_driver) {
      backend->_driver = std::thread([raw = backend.get()] { raw->drive_loop(); });
    }
    return backend;
  }

  fake_backend(fake_backend const&)            = delete;
  fake_backend& operator=(fake_backend const&) = delete;
  ~fake_backend() { stop(); }

  /// The contexts.  They are valid while the backend is.
  [[nodiscard]] rx_context& rx() noexcept { return *_rx; }
  [[nodiscard]] tx_context& tx() noexcept { return *_tx; }
  [[nodiscard]] std::shared_ptr<rx_context> rx_shared()
  {
    return std::shared_ptr<rx_context>(shared_from_this(), _rx.get());
  }
  [[nodiscard]] std::shared_ptr<tx_context> tx_shared()
  {
    return std::shared_ptr<tx_context>(shared_from_this(), _tx.get());
  }
  [[nodiscard]] std::shared_ptr<execution_ledger> const& ledger() const noexcept { return _ledger; }

  // ---- test controls --------------------------------------------------------------------------

  /// While held, issued operations keep their unit and do not complete until @ref release.
  void hold_completions(bool hold)
  {
    {
      std::lock_guard lock(_mutex);
      _held_classes = hold ? all_classes : 0u;
      if (!hold) { _release_credits = 0; }
      _dirty = true;
    }
    _wake.notify_all();
  }

  /// Hold (or stop holding) the operations of one traffic class only: the rest complete as the
  /// driver turns.
  void hold_traffic(traffic_class traffic, bool hold)
  {
    {
      std::lock_guard lock(_mutex);
      auto const bit = 1u << static_cast<unsigned>(traffic);
      _held_classes  = hold ? (_held_classes | bit) : (_held_classes & ~bit);
      _dirty         = true;
    }
    _wake.notify_all();
  }

  /// Let @p count held operations complete (oldest first) on the next driver turn.
  void release(std::size_t count = std::numeric_limits<std::size_t>::max())
  {
    {
      std::lock_guard lock(_mutex);
      _release_credits = count > std::numeric_limits<std::size_t>::max() - _release_credits
                           ? std::numeric_limits<std::size_t>::max()
                           : _release_credits + count;
      _dirty           = true;
    }
    _wake.notify_all();
  }

  /// Fail every physical operation that touches @p where, until cleared with an empty range.
  void fail_range(range where, std::error_code error = std::make_error_code(std::errc::io_error))
  {
    std::lock_guard lock(_mutex);
    _fail_range = where;
    _fail_error = error;
  }

  /// Fail the next @p count physical operations issued.
  void fail_next(std::size_t count,
                 std::error_code error = std::make_error_code(std::errc::io_error))
  {
    std::lock_guard lock(_mutex);
    _fail_next  = count;
    _fail_error = error;
  }

  void set_object_size(std::size_t size)
  {
    std::lock_guard lock(_mutex);
    _object_size = size;
  }

  /// Bytes written through the TX context so far, as one image of the file (holes are zero).
  [[nodiscard]] std::vector<std::uint8_t> written() const
  {
    std::lock_guard lock(_mutex);
    return _store;
  }

  /// Every physical operation issued so far, in issue order.
  [[nodiscard]] std::vector<fake_physical_op> issued() const
  {
    std::lock_guard lock(_mutex);
    return _issued;
  }

  /// Operations on the "transport" right now (each holds a unit).
  [[nodiscard]] std::size_t in_flight() const
  {
    std::lock_guard lock(_mutex);
    return _flights.size();
  }

  /// Physical operations accepted and not issued yet.
  [[nodiscard]] std::size_t queued() const
  {
    std::lock_guard lock(_mutex);
    std::size_t count = 0;
    for (auto const* queue : {&_leased, &_metadata, &_unleased}) {
      for (auto const& request : *queue) {
        count += request->ops() - request->next;
      }
    }
    return count;
  }

  /// Flushes completed through the TX context.
  [[nodiscard]] std::size_t flushes() const
  {
    std::lock_guard lock(_mutex);
    return _flushes;
  }

  /// Stop the driver and settle everything outstanding as @c shutdown.
  void stop() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      if (_stopped) { return; }
      _stopped = true;
    }
    _on_return.reset();
    _ledger->close();
    _wake.notify_all();
    if (_driver.joinable() && _driver.get_id() != std::this_thread::get_id()) { _driver.join(); }
    drive(std::numeric_limits<std::size_t>::max());
  }

 private:
  /// One accepted request of either direction.
  struct request {
    io_direction direction{io_direction::rx};
    std::shared_ptr<detail::lease_state> lease;
    traffic_class traffic{traffic_class::legacy};
    std::size_t next{0};     ///< next physical operation to issue
    std::size_t running{0};  ///< physical operations on the transport
    std::size_t max_parallel{0};
    bool delivered{false};
    // rx
    std::unique_ptr<rx_request_state> rx;
    std::shared_ptr<rx_operation> rx_op;
    // tx: one physical operation per extent, then the flush
    tx_request tx;
    tx_result tx_outcome;
    std::shared_ptr<tx_operation> tx_op;
    std::size_t tx_done{0};

    [[nodiscard]] std::size_t ops() const noexcept
    {
      return direction == io_direction::rx ? rx->plan().ops.size()
                                           : tx.extents.size() + (tx.flush ? 1u : 0u);
    }
    [[nodiscard]] bool cancel_requested() const noexcept
    {
      return direction == io_direction::rx ? rx_op->cancel_requested() : tx_op->cancel_requested();
    }
    [[nodiscard]] bool failed() const noexcept
    {
      return direction == io_direction::rx ? rx->failed() : tx_outcome.error != nullptr;
    }
  };

  /// One physical operation on the "transport".
  struct flight {
    std::shared_ptr<request> owner;
    std::size_t index{0};
    unit_source unit{unit_source::none};
    bool fail{false};
    std::error_code error;
  };

  /// What both contexts answer the same way.
  template <class Base>
  class side : public Base {
   public:
    explicit side(fake_backend* backend) noexcept : _backend(backend) {}

    [[nodiscard]] io_capabilities capabilities() const noexcept override
    {
      return _backend->capabilities();
    }
    [[nodiscard]] usable_capacity capacity() const noexcept override
    {
      return to_capacity(_backend->_ledger->counts());
    }
    usable_capacity warmup(std::size_t) override { return capacity(); }
    std::size_t warm(execution_lease const& lease) override { return lease.units(); }
    std::size_t set_protected_units(std::size_t units) noexcept override
    {
      return _backend->_ledger->set_protected_units(units);
    }
    std::size_t set_control_units(std::size_t units) noexcept override
    {
      auto const in_force = _backend->_ledger->set_control_units(units);
      _backend->wake();
      return in_force;
    }
    [[nodiscard]] execution_lease try_acquire(execution_request const& request) override
    {
      return _backend->_ledger->try_acquire(request);
    }
    std::size_t progress(std::size_t max_completions) override
    {
      return _backend->_config.fixed_driver ? 0 : _backend->drive(max_completions);
    }
    [[nodiscard]] capacity_notifier& execution_returned() noexcept override
    {
      return _backend->_ledger->execution_returned();
    }
    void shutdown() noexcept override { _backend->stop(); }

   protected:
    fake_backend* _backend;
  };

  class rx_side final : public side<rx_context> {
   public:
    using side<rx_context>::side;
    [[nodiscard]] std::shared_ptr<rx_operation> submit(lease_ref const& lease,
                                                       rx_request request) override
    {
      return _backend->submit_rx(&lease, std::move(request), lease.traffic());
    }
    [[nodiscard]] std::shared_ptr<rx_operation> submit_unleased(rx_request request,
                                                                traffic_class traffic) override
    {
      return _backend->submit_rx(nullptr, std::move(request), traffic);
    }
  };

  class tx_side final : public side<tx_context> {
   public:
    using side<tx_context>::side;
    [[nodiscard]] std::shared_ptr<tx_operation> submit(lease_ref const& lease,
                                                       tx_request request) override
    {
      return _backend->submit_tx(&lease, std::move(request), lease.traffic());
    }
    [[nodiscard]] std::shared_ptr<tx_operation> submit_unleased(tx_request request,
                                                                traffic_class traffic) override
    {
      return _backend->submit_tx(nullptr, std::move(request), traffic);
    }
  };

  explicit fake_backend(fake_backend_config const& config)
    : _config(config),
      _ledger(execution_ledger::create(config.units, config.control_units, config.protected_units)),
      _object_size(config.object_size)
  {
  }

  [[nodiscard]] io_capabilities capabilities() const noexcept
  {
    io_capabilities caps;
    caps.backend          = execution_backend::fake;
    caps.rx_host          = true;
    caps.tx_host          = true;
    caps.leases           = true;
    caps.fixed_driver     = _config.fixed_driver;
    caps.gather           = true;
    caps.gap_fusion       = _config.max_gap_bytes != 0;
    caps.cache_eligible   = true;
    caps.alignment        = _config.alignment;
    caps.min_op_bytes     = _config.min_op_bytes;
    caps.target_op_bytes  = _config.target_op_bytes;
    caps.max_op_bytes     = _config.max_op_bytes;
    caps.max_spans_per_op = _config.max_spans_per_op;
    caps.max_gap_bytes    = _config.max_gap_bytes;
    return caps;
  }

  /// The error to refuse a submission with, or null: a lease must be a live one of this ledger.
  [[nodiscard]] std::exception_ptr check_lease(lease_ref const* lease) const
  {
    if (lease == nullptr) { return nullptr; }
    if (!lease->valid() || lease->ledger() != _ledger.get()) {
      return make_exec_error(io_exec_errc::no_lease, "submission carries no lease of this context");
    }
    return nullptr;
  }

  /// Queue @p entry, or report that the backend stopped.
  [[nodiscard]] bool enqueue(std::shared_ptr<request> entry)
  {
    {
      std::lock_guard lock(_mutex);
      if (_stopped) { return false; }
      auto& queue = entry->lease != nullptr                     ? _leased
                    : entry->traffic == traffic_class::metadata ? _metadata
                                                                : _unleased;
      queue.push_back(std::move(entry));
      _dirty = true;
    }
    _wake.notify_all();
    return true;
  }

  [[nodiscard]] std::shared_ptr<rx_operation> submit_rx(lease_ref const* lease,
                                                        rx_request request,
                                                        traffic_class traffic)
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

    auto entry          = std::make_shared<fake_backend::request>();
    entry->direction    = io_direction::rx;
    entry->traffic      = traffic;
    entry->max_parallel = request.max_parallel;
    entry->rx_op        = operation;
    if (lease != nullptr) { entry->lease = lease->state(); }
    std::size_t object_size = 0;
    {
      std::lock_guard lock(_mutex);
      object_size = _object_size;
    }
    // Unleased work holds no capacity, so it is planned for one unit.
    auto const usable = lease != nullptr ? lease->idle_units() : std::size_t{1};
    auto const limits = limits_for(capabilities(), request, usable, object_size);
    entry->rx         = std::make_unique<rx_request_state>(std::move(request), limits);
    if (entry->rx->settled()) {  // nothing to read: every extent lies past the end
      entry->rx->deliver(*operation);
      return operation;
    }
    if (!enqueue(entry)) {
      return refuse(make_exec_error(io_exec_errc::shutdown, "fake backend was shut down"));
    }
    return operation;
  }

  [[nodiscard]] std::shared_ptr<tx_operation> submit_tx(lease_ref const* lease,
                                                        tx_request request,
                                                        traffic_class traffic)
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

    auto entry       = std::make_shared<fake_backend::request>();
    entry->direction = io_direction::tx;
    entry->traffic   = traffic;
    entry->tx_op     = operation;
    entry->tx_outcome.extents.assign(request.extents.size(), extent_status::pending);
    entry->tx = std::move(request);
    if (lease != nullptr) { entry->lease = lease->state(); }
    if (!enqueue(entry)) {
      return refuse(make_exec_error(io_exec_errc::shutdown, "fake backend was shut down"));
    }
    return operation;
  }

  /// Report physical operation @p index of @p entry as never issued.
  static void drop(request& entry, std::size_t index, std::exception_ptr const& error) noexcept
  {
    if (entry.direction == io_direction::rx) {
      entry.rx->op_dropped(index, error);
      return;
    }
    if (index < entry.tx_outcome.extents.size()) {
      entry.tx_outcome.extents[index] = extent_status::cancelled;
    }
    if (entry.tx_outcome.error == nullptr) { entry.tx_outcome.error = error; }
    ++entry.tx_done;
  }

  /// Start whatever can start.  Leased work first, then unleased metadata, then legacy in arrival
  /// order.  Requests that are over go to @p finished.  Caller holds @c _mutex.
  void issue_locked(std::vector<std::shared_ptr<request>>& finished)
  {
    for (auto* queue : {&_leased, &_metadata, &_unleased}) {
      bool const fifo = queue == &_unleased;
      for (auto it = queue->begin(); it != queue->end();) {
        auto& entry  = **it;
        bool blocked = false;
        while (entry.next < entry.ops()) {
          bool const cancelled = entry.cancel_requested();
          if (_stopped || cancelled || entry.failed()) {
            auto const error =
              _stopped    ? make_exec_error(io_exec_errc::shutdown, "fake backend was shut down")
              : cancelled ? make_exec_error(io_exec_errc::cancelled, "interest was cancelled")
                          : make_exec_error(io_exec_errc::cancelled,
                                            "not issued: an earlier operation failed");
            while (entry.next < entry.ops()) {
              drop(entry, entry.next++, error);
            }
            break;
          }
          if (entry.max_parallel != 0 && entry.running >= entry.max_parallel) {
            blocked = true;
            break;
          }
          bool const flush =
            entry.direction == io_direction::tx && entry.next == entry.tx.extents.size();
          if (flush && entry.running != 0) {  // the flush follows every write
            blocked = true;
            break;
          }
          auto const unit = _ledger->try_begin(entry.traffic, entry.lease.get());
          if (unit == unit_source::none) {
            blocked = true;
            break;
          }
          flight started;
          started.owner = *it;
          started.index = entry.next++;
          started.unit  = unit;

          fake_physical_op record;
          record.sequence  = _sequence++;
          record.direction = entry.direction;
          record.traffic   = entry.traffic;
          record.unit      = unit;
          record.leased    = entry.lease != nullptr;
          if (entry.direction == io_direction::rx) {
            auto const& op       = entry.rx->plan().ops[started.index];
            record.file          = op.file;
            record.spans         = op.parts.size();
            record.logical_bytes = op.logical_bytes;
            record.gap_bytes     = op.gap_bytes;
          } else if (!flush) {
            record.file          = entry.tx.extents[started.index].file;
            record.spans         = 1;
            record.logical_bytes = record.file.size;
          }
          if (_fail_next != 0) {
            --_fail_next;
            started.fail = true;
          } else if (!_fail_range.empty() && !intersect(_fail_range, record.file).empty()) {
            started.fail = true;
          }
          started.error = _fail_error;
          ++entry.running;
          _issued.push_back(record);
          _flights.push_back(std::move(started));
        }
        if (entry.next == entry.ops()) {
          if (entry.running == 0 && !entry.delivered) {
            entry.delivered = true;
            finished.push_back(*it);
          }
          it = queue->erase(it);
        } else {
          ++it;
          if (fifo && blocked) { break; }
        }
      }
    }
  }

  /// Do the "I/O" of @p landed.  Caller holds @c _mutex.
  void perform_locked(flight const& landed)
  {
    auto& entry = *landed.owner;
    if (entry.direction == io_direction::rx) {
      if (landed.fail) {
        entry.rx->op_failed(landed.index,
                            std::make_exception_ptr(std::system_error(landed.error, "fake read")));
        return;
      }
      auto const& op = entry.rx->plan().ops[landed.index];
      auto offset    = op.file.offset;
      for (auto const& part : op.parts) {
        auto* out = entry.rx->address_of(part);
        for (std::size_t i = 0; i < part.size; ++i, ++offset) {
          out[i] = offset < _store.size() ? _store[offset] : fake_byte(_config.seed, offset);
        }
      }
      entry.rx->op_succeeded(landed.index);
      return;
    }
    ++entry.tx_done;
    if (landed.fail) {
      if (landed.index < entry.tx_outcome.extents.size()) {
        entry.tx_outcome.extents[landed.index] = extent_status::failed;
      }
      if (entry.tx_outcome.error == nullptr) {
        entry.tx_outcome.error =
          std::make_exception_ptr(std::system_error(landed.error, "fake write"));
      }
      ++entry.tx_outcome.physical_ops;
      return;
    }
    if (landed.index == entry.tx.extents.size()) {
      ++_flushes;
      entry.tx_outcome.flushed = true;
      return;
    }
    auto const& extent = entry.tx.extents[landed.index];
    if (_store.size() < extent.file.end()) { _store.resize(extent.file.end(), std::uint8_t{0}); }
    std::memcpy(_store.data() + extent.file.offset, extent.source.data, extent.file.size);
    entry.tx_outcome.extents[landed.index] = extent_status::valid;
    entry.tx_outcome.bytes += extent.file.size;
    ++entry.tx_outcome.physical_ops;
  }

  /// One driver turn: issue, complete what is not held, deliver.  @return completions delivered.
  std::size_t drive(std::size_t max_completions)
  {
    std::vector<std::shared_ptr<request>> finished;
    std::size_t completed = 0;
    {
      std::unique_lock lock(_mutex);
      _dirty = false;
      issue_locked(finished);
      while (completed < max_completions) {
        // The oldest operation that may land: one whose class is not held, or a held one a
        // release credit pays for.
        auto next = _flights.begin();
        for (; next != _flights.end(); ++next) {
          auto const bit = 1u << static_cast<unsigned>(next->owner->traffic);
          if (_stopped || (_held_classes & bit) == 0) { break; }
          if (_release_credits != 0) {
            if (_release_credits != std::numeric_limits<std::size_t>::max()) { --_release_credits; }
            break;
          }
        }
        if (next == _flights.end()) { break; }
        auto landed = std::move(*next);
        _flights.erase(next);
        perform_locked(landed);
        auto& entry = *landed.owner;
        --entry.running;
        // Execution goes back before anything is delivered.  The ledger notifies outside our
        // lock: a waiter may submit from its callback.
        lock.unlock();
        _ledger->end(landed.unit, entry.lease.get());
        lock.lock();
        ++completed;
        if (entry.next == entry.ops() && entry.running == 0 && !entry.delivered) {
          entry.delivered = true;
          finished.push_back(landed.owner);
        }
        issue_locked(finished);
      }
    }
    for (auto& entry : finished) {
      if (entry->direction == io_direction::rx) {
        entry->rx->deliver(*entry->rx_op);
      } else {
        try {
          entry->tx_op->complete(std::move(entry->tx_outcome));
        } catch (...) {  // a consumer's callback failed; the result itself was delivered
        }
      }
    }
    return completed;
  }

  void drive_loop()
  {
    for (;;) {
      {
        std::unique_lock lock(_mutex);
        _wake.wait_for(lock, std::chrono::milliseconds(20), [&] { return _dirty || _stopped; });
        if (_stopped) { return; }
      }
      drive(std::numeric_limits<std::size_t>::max());
    }
  }

  void wake()
  {
    {
      std::lock_guard lock(_mutex);
      _dirty = true;
    }
    _wake.notify_all();
  }

  fake_backend_config const _config;
  std::shared_ptr<execution_ledger> _ledger;
  std::shared_ptr<rx_side> _rx;
  std::shared_ptr<tx_side> _tx;
  capacity_notifier::subscription _on_return;

  mutable std::mutex _mutex;
  std::condition_variable _wake;
  std::deque<std::shared_ptr<request>> _leased;
  std::deque<std::shared_ptr<request>> _metadata;
  std::deque<std::shared_ptr<request>> _unleased;
  std::deque<flight> _flights;
  std::vector<fake_physical_op> _issued;
  std::vector<std::uint8_t> _store;
  std::size_t _object_size;
  std::size_t _release_credits{0};
  std::size_t _fail_next{0};
  std::size_t _flushes{0};
  range _fail_range{};
  std::error_code _fail_error;
  std::uint64_t _sequence{0};
  static constexpr unsigned all_classes = ~0u;
  unsigned _held_classes{0};
  bool _stopped{false};
  bool _dirty{false};
  std::thread _driver;
};

}  // namespace cucascade::io::testing
