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

#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/execution/driver_core.hpp>
#include <cucascade/io/execution/lane_context.hpp>
#include <cucascade/io/reactor_affinity.hpp>
#include <cucascade/log/logging.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace {

/**
 * @brief What idle lanes of one direction sleep on.
 *
 * Shared with every operation's cancel hook and with the ledger's subscription, so it is safe to
 * signal after the context is gone.
 */
class lane_signal {
 public:
  [[nodiscard]] std::uint64_t generation() const noexcept
  {
    std::lock_guard lock(_mutex);
    return _generation;
  }

  /// One lane should look at the queues.  A lane that finds work passes the call on, so a burst
  /// wakes as many lanes as it has operations and no more.
  void one() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      ++_generation;
    }
    _changed.notify_one();
  }

  /// Every lane should look (the context stops).
  void all() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      ++_generation;
    }
    _changed.notify_all();
  }

  /// Sleep until someone signalled after @p seen was read.
  void wait(std::uint64_t seen) const noexcept
  {
    std::unique_lock lock(_mutex);
    _changed.wait(lock, [&] { return _generation != seen; });
  }

 private:
  mutable std::mutex _mutex;
  mutable std::condition_variable _changed;
  std::uint64_t _generation{0};
};

[[nodiscard]] std::exception_ptr io_failure(int errc, char const* what) noexcept
{
  try {
    return std::make_exception_ptr(
      std::system_error(std::error_code{errc, std::generic_category()}, what));
  } catch (...) {
    return std::current_exception();
  }
}

/// The lane context whose lane the calling thread is, or null.
thread_local void const* t_lane_of = nullptr;

}  // namespace

class lane_exec_context::impl : public std::enable_shared_from_this<lane_exec_context::impl> {
  /// The lanes of one direction: their units, their queues and what they sleep on.
  struct lane_set {
    lane_set(io_direction which, std::size_t count)
      : direction(which),
        lanes(count),
        ledger(execution_ledger::create(count, 0, 0)),
        signal(std::make_shared<lane_signal>()),
        core(ledger, [wake = signal] { wake->one(); })
    {
      // Units that come back on another thread (a lease released) can unblock queued work.
      on_capacity =
        ledger->execution_returned().subscribe([wake = signal](std::uint64_t) { wake->one(); });
    }

    io_direction direction;
    std::size_t lanes;
    std::shared_ptr<execution_ledger> ledger;
    std::shared_ptr<lane_signal> signal;
    driver_core core;
    capacity_notifier::subscription on_capacity;
    std::vector<std::thread> threads;  ///< guarded by @c _start_mutex
  };

 public:
  impl(lane_context_config config, std::shared_ptr<lane_transport> transport)
    : _config(std::move(config)),
      _transport(std::move(transport)),
      _sets{lane_set{io_direction::rx, _config.read_lanes},
            lane_set{io_direction::tx, _config.write_lanes}},
      _rx(this),
      _tx(this)
  {
  }

  impl(impl const&)            = delete;
  impl& operator=(impl const&) = delete;

  [[nodiscard]] lane_context_config const& config() const noexcept { return _config; }
  [[nodiscard]] rx_context& rx() noexcept { return _rx; }
  [[nodiscard]] tx_context& tx() noexcept { return _tx; }

  void bind_slots(std::shared_ptr<arena_slots> read_slots, std::shared_ptr<arena_slots> write_slots)
  {
    std::lock_guard lock(_slots_mutex);
    _slots[0] = std::move(read_slots);
    _slots[1] = std::move(write_slots);
  }

  [[nodiscard]] std::shared_ptr<arena_slots> slots(io_direction direction) const
  {
    std::lock_guard lock(_slots_mutex);
    return _slots[index_of(direction)];
  }

  [[nodiscard]] io_capabilities capabilities(io_direction direction) const noexcept
  {
    bool const device = _config.memory == storage_kind::device;
    bool const served = set(direction).lanes != 0 && _transport != nullptr;
    io_capabilities caps;
    caps.backend = _config.backend;
    if (direction == io_direction::rx) {
      caps.rx_device = served && device;
      caps.rx_host   = served && !device;
    } else {
      caps.tx_device = served && device;
      caps.tx_host   = served && !device;
    }
    caps.leases       = true;
    caps.fixed_driver = true;
    caps.alignment    = std::max<std::size_t>(_config.alignment, 1);
    // One transport call per operation and per span, never cut for the sake of parallelism: a
    // slot is read by one call at a time.
    caps.max_op_bytes     = std::max<std::size_t>(_config.max_op_bytes, caps.alignment);
    caps.min_op_bytes     = caps.max_op_bytes;
    caps.target_op_bytes  = caps.max_op_bytes;
    caps.max_spans_per_op = 1;
    return caps;
  }

  [[nodiscard]] usable_capacity capacity(io_direction direction) const noexcept
  {
    auto capacity      = to_capacity(set(direction).ledger->counts());
    capacity.device    = _config.device;
    capacity.numa_node = _config.numa_node;
    // The lanes start together, or not at all (before the first use, after a stop).
    capacity.ready_units = _running.load(std::memory_order_acquire) ? capacity.units : 0;
    std::shared_ptr<arena_slots> pool;
    try {
      pool = slots(direction);
    } catch (...) {  // a mutex that cannot be locked: report no slots
    }
    if (pool != nullptr) {
      auto const counts                = pool->ledger()->counts();
      capacity.device_slots            = counts.units;
      capacity.reservable_device_slots = counts.reservable_units();
      capacity.device_slot_bytes       = pool->slot_bytes();
    }
    return capacity;
  }

  /// Start the lanes.  @return null, or why the context cannot run.
  [[nodiscard]] std::exception_ptr ensure_started() noexcept
  {
    std::lock_guard lock(_start_mutex);
    if (_started) { return nullptr; }
    if (_start_error != nullptr) { return _start_error; }
    try {
      if (_final) {
        return make_exec_error(io_exec_errc::shutdown, "the execution context was shut down");
      }
      if (_transport == nullptr) {
        return make_exec_error(io_exec_errc::not_supported, "the lane context has no transport");
      }
      auto startup = std::make_shared<startup_state>(_sets[0].lanes + _sets[1].lanes);
      for (auto& lanes : _sets) {
        lanes.core.resume();
        lanes.threads.reserve(lanes.lanes);
      }
      _running.store(true, std::memory_order_release);
      for (auto& lanes : _sets) {
        for (std::size_t i = 0; i < lanes.lanes; ++i) {
          // What a lane takes its next operation into: set aside before the thread exists.
          std::vector<driver_flight> hand;
          hand.reserve(1);
          lanes.threads.emplace_back(
            [self = shared_from_this(), &lanes, i, startup, hand = std::move(hand)]() mutable {
              self->run(lanes, i, *startup, hand);
            });
        }
      }
      startup->wait();
      if (auto error = startup->error()) {
        // Some lane could not enter: none of them serves.  They exit as they see the stop.
        halt_locked();
        _start_error = std::move(error);
      } else {
        _started = true;
      }
    } catch (...) {
      halt_locked();
      _start_error = std::current_exception();
    }
    if (_start_error != nullptr) {
      try {
        std::rethrow_exception(_start_error);
      } catch (std::exception const& e) {
        CUCASCADE_LOG_ERROR("lane exec_context cannot start: {}", e.what());
      } catch (...) {
      }
    }
    return _start_error;
  }

  /// @ref ensure_started for an explicit caller: a failed attempt may be tried again.
  void start()
  {
    {
      std::lock_guard lock(_start_mutex);
      if (!_started) { _start_error = nullptr; }
    }
    if (auto error = ensure_started()) { std::rethrow_exception(error); }
  }

  /**
   * @brief Stop the lanes: what was never handed to one settles as @c shutdown, a lane inside a
   *        transport call finishes it.
   *
   * @param final whether the context is gone for good.  Otherwise the next @ref ensure_started
   *              starts new lanes.
   */
  void stop(bool final) noexcept
  {
    bool const on_lane = t_lane_of == this;
    std::array<std::vector<std::thread>, 2> threads;
    {
      std::lock_guard lock(_start_mutex);
      for (std::size_t i = 0; i < _sets.size(); ++i) {
        _sets[i].core.stop();
        threads[i] = std::move(_sets[i].threads);
        _sets[i].threads.clear();
      }
      // Stopped from a completion callback: the lanes drain on their own and then let go of
      // this state, so there is nothing to restart.
      if (final || on_lane) { _final = true; }
      final = _final;
    }
    if (final) {
      for (auto& lanes : _sets) {
        lanes.ledger->close();
        lanes.on_capacity.reset();
      }
    }
    for (auto& lanes : _sets) {
      lanes.signal->all();
    }
    _running.store(false, std::memory_order_release);
    bool joined = false;
    for (auto& list : threads) {
      for (auto& thread : list) {
        if (!thread.joinable()) { continue; }
        if (on_lane) {
          thread.detach();
        } else {
          thread.join();
          joined = true;
        }
      }
    }
    // Only once the old lanes are gone may new ones start: until then a submission finds the
    // queues stopped and settles as shutdown.
    if (joined) {
      std::lock_guard lock(_start_mutex);
      _started = false;
    }
  }

  [[nodiscard]] lane_context_stats stats() const noexcept
  {
    lane_context_stats out;
    out.reads       = _reads.load(std::memory_order_relaxed);
    out.read_bytes  = _read_bytes.load(std::memory_order_relaxed);
    out.writes      = _writes.load(std::memory_order_relaxed);
    out.write_bytes = _write_bytes.load(std::memory_order_relaxed);
    out.flushes     = _flushes.load(std::memory_order_relaxed);
    out.failures    = _failures.load(std::memory_order_relaxed);
    out.resumed     = _resumed.load(std::memory_order_relaxed);
    return out;
  }

 private:
  /// What @ref ensure_started waits for: every lane entering (selecting its GPU).
  class startup_state {
   public:
    explicit startup_state(std::size_t lanes) : _pending(lanes) {}

    void report(std::exception_ptr error) noexcept
    {
      {
        std::lock_guard lock(_mutex);
        if (error != nullptr && _error == nullptr) { _error = std::move(error); }
        --_pending;
      }
      _done.notify_all();
    }

    void wait() noexcept
    {
      std::unique_lock lock(_mutex);
      _done.wait(lock, [this] { return _pending == 0; });
    }

    [[nodiscard]] std::exception_ptr error() const noexcept
    {
      std::lock_guard lock(_mutex);
      return _error;
    }

   private:
    mutable std::mutex _mutex;
    std::condition_variable _done;
    std::size_t _pending;
    std::exception_ptr _error;
  };

  [[nodiscard]] static constexpr std::size_t index_of(io_direction direction) noexcept
  {
    return direction == io_direction::rx ? 0 : 1;
  }
  [[nodiscard]] lane_set& set(io_direction direction) noexcept
  {
    return _sets[index_of(direction)];
  }
  [[nodiscard]] lane_set const& set(io_direction direction) const noexcept
  {
    return _sets[index_of(direction)];
  }

  /// Stop and join the lanes of a start that failed.  Caller holds @c _start_mutex.
  void halt_locked() noexcept
  {
    for (auto& lanes : _sets) {
      lanes.core.stop();
      lanes.signal->all();
    }
    for (auto& lanes : _sets) {
      for (auto& thread : lanes.threads) {
        if (thread.joinable()) { thread.join(); }
      }
      lanes.threads.clear();
    }
    _running.store(false, std::memory_order_release);
  }

  /// What both contexts answer the same way.
  template <class Base, io_direction Direction>
  class side : public Base {
   public:
    explicit side(impl* owner) noexcept : _owner(owner) {}

    [[nodiscard]] io_capabilities capabilities() const noexcept override
    {
      return _owner->capabilities(Direction);
    }
    [[nodiscard]] usable_capacity capacity() const noexcept override
    {
      return _owner->capacity(Direction);
    }
    usable_capacity warmup(std::size_t) override
    {
      std::ignore = _owner->ensure_started();
      return _owner->capacity(Direction);
    }
    std::size_t warm(execution_lease const& lease) override
    {
      if (!lease.valid() || lease.ledger() != ledger().get()) { return 0; }
      return _owner->ensure_started() == nullptr ? lease.units() : 0;
    }
    std::size_t set_protected_units(std::size_t units) noexcept override
    {
      return ledger()->set_protected_units(units);
    }
    std::size_t set_control_units(std::size_t units) noexcept override
    {
      auto const in_force = ledger()->set_control_units(units);
      // Queued metadata may have a lane now, or queued unleased work one fewer to wait for.
      _owner->set(Direction).signal->all();
      return in_force;
    }
    [[nodiscard]] execution_lease try_acquire(execution_request const& request) override
    {
      if (request.device_slots == 0) { return ledger()->try_acquire(request); }
      // Lanes and slots, both or neither.  Slots are always a lease's own: a metadata ticket
      // reserves nothing.
      auto const pool = _owner->slots(Direction);
      if (pool == nullptr || request.traffic == traffic_class::metadata) { return {}; }
      auto lease = ledger()->try_acquire(request);
      if (!lease.valid()) { return {}; }
      auto slots = pool->ledger()->try_acquire({request.traffic, request.device_slots});
      if (!slots.valid() || !lease.attach_slots(std::move(slots))) { return {}; }
      return lease;
    }
    [[nodiscard]] std::vector<owned_span> checkout_slots(lease_ref const& lease,
                                                         std::size_t slots) override
    {
      auto const pool = _owner->slots(Direction);
      if (pool == nullptr) { return {}; }
      // A lease of another context reserved nothing here.
      if (lease.valid() && lease.ledger() != ledger().get()) { return pool->checkout(slots); }
      return pool->checkout(lease, slots);
    }
    std::size_t progress(std::size_t) override { return 0; }  // the lanes do the work
    [[nodiscard]] capacity_notifier& execution_returned() noexcept override
    {
      return ledger()->execution_returned();
    }
    void shutdown() noexcept override { _owner->stop(true); }

   protected:
    [[nodiscard]] std::shared_ptr<execution_ledger> const& ledger() const noexcept
    {
      return _owner->set(Direction).ledger;
    }

    impl* _owner;
  };

  class rx_side final : public side<rx_context, io_direction::rx> {
   public:
    using side<rx_context, io_direction::rx>::side;
    [[nodiscard]] std::shared_ptr<rx_operation> submit(lease_ref const& lease,
                                                       rx_request request) override
    {
      return _owner->submit_rx(&lease, std::move(request), lease.traffic());
    }
    [[nodiscard]] std::shared_ptr<rx_operation> submit_unleased(rx_request request,
                                                                traffic_class traffic) override
    {
      return _owner->submit_rx(nullptr, std::move(request), traffic);
    }
  };

  class tx_side final : public side<tx_context, io_direction::tx> {
   public:
    using side<tx_context, io_direction::tx>::side;
    [[nodiscard]] std::shared_ptr<tx_operation> submit(lease_ref const& lease,
                                                       tx_request request) override
    {
      return _owner->submit_tx(&lease, std::move(request), lease.traffic());
    }
    [[nodiscard]] std::shared_ptr<tx_operation> submit_unleased(tx_request request,
                                                                traffic_class traffic) override
    {
      return _owner->submit_tx(nullptr, std::move(request), traffic);
    }
  };

  /// Why a request of @p direction for @p object cannot be accepted at all, or null.
  [[nodiscard]] std::exception_ptr refusal(std::shared_ptr<const io_object> const& object,
                                           io_direction direction)
  {
    if (set(direction).lanes == 0 || _transport == nullptr) {
      return make_exec_error(io_exec_errc::not_supported,
                             "the lane context has no lanes in this direction");
    }
    if (object == nullptr) {
      return make_exec_error(io_exec_errc::invalid_request, "the request names no object");
    }
    if (auto error = _transport->accepts(*object, direction)) { return error; }
    return ensure_started();
  }

  [[nodiscard]] std::shared_ptr<rx_operation> submit_rx(lease_ref const* lease,
                                                        rx_request request,
                                                        traffic_class traffic)
  {
    if (auto error = refusal(request.object, io_direction::rx)) {
      auto operation = std::make_shared<rx_operation>();
      staged_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    }
    auto const size = request.object->size();
    return set(io_direction::rx)
      .core.submit_rx(lease,
                      std::move(request),
                      traffic,
                      capabilities(io_direction::rx),
                      size,
                      [](driver_request&) { return std::exception_ptr{}; });
  }

  [[nodiscard]] std::shared_ptr<tx_operation> submit_tx(lease_ref const* lease,
                                                        tx_request request,
                                                        traffic_class traffic)
  {
    auto error = refusal(request.object, io_direction::tx);
    if (error == nullptr && !request.object->writable()) {
      error = io_failure(EBADF, "lane exec_context: the object is not open for writing");
    }
    if (error != nullptr) {
      auto operation = std::make_shared<tx_operation>();
      tx_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    }
    return set(io_direction::tx)
      .core.submit_tx(lease, std::move(request), traffic, [](driver_request& entry) {
        // Two writes of one request must not race for the same bytes.
        std::vector<range> sorted;
        sorted.reserve(entry.tx.extents.size());
        for (auto const& extent : entry.tx.extents) {
          sorted.push_back(extent.file);
        }
        std::sort(sorted.begin(), sorted.end(), [](range const& lhs, range const& rhs) {
          return lhs.offset < rhs.offset;
        });
        for (std::size_t i = 1; i < sorted.size(); ++i) {
          if (sorted[i].offset < sorted[i - 1].end()) {
            return make_exec_error(io_exec_errc::invalid_request, "tx extents must not overlap");
          }
        }
        return std::exception_ptr{};
      });
  }

  // ---- lane threads ---------------------------------------------------------------------------

  void run(lane_set& lanes,
           std::size_t index,
           startup_state& startup,
           std::vector<driver_flight>& hand) noexcept
  {
    std::ignore = cucascade::exec::thread_util::set_current_thread_name(
      _config.thread_name + (lanes.direction == io_direction::rx ? "-r" : "-w") +
      std::to_string(index));
    if (!_config.cpus.empty()) {
      try {
        reactor_thread_features features;
        features.cpus = _config.cpus;
        features.apply();
      } catch (...) {  // placement is best effort
      }
    }
    t_lane_of = this;
    std::exception_ptr entered;
    try {
      _transport->enter_lane(lanes.direction, index);
    } catch (...) {
      entered = std::current_exception();
    }
    startup.report(entered);
    if (entered == nullptr) {
      for (;;) {
        auto const seen = lanes.signal->generation();
        hand.clear();
        if (lanes.core.take(hand, 1) != 0) {
          // More may be runnable than this lane can take: let another one look.
          lanes.signal->one();
          serve(lanes, hand.front());
          continue;
        }
        if (lanes.core.stopped()) { break; }
        lanes.signal->wait(seen);
      }
      _transport->leave_lane(lanes.direction, index);
    }
    t_lane_of = nullptr;
  }

  /// Run one operation to its end and report it.
  void serve(lane_set& lanes, driver_flight& flight) noexcept
  {
    std::exception_ptr error;
    try {
      auto& request = *flight.owner;
      if (flight.is_read()) {
        auto const& object = *request.rx->object();
        auto const& op     = flight.read();
        auto offset        = static_cast<std::uint64_t>(op.file.offset);
        for (auto const& part : op.parts) {
          auto* const dst = request.rx->address_of(part);
          for (std::size_t done = 0; done < part.size;) {
            if (done != 0) { _resumed.fetch_add(1, std::memory_order_relaxed); }
            auto const got = _transport->read(object, offset + done, dst + done, part.size - done);
            if (got == 0) {
              // The plan was cut at the object's size, so the bytes should be there.
              throw std::system_error(std::error_code{ENODATA, std::generic_category()},
                                      "lane exec_context: unexpected end of the object");
            }
            done += std::min(got, part.size - done);
          }
          offset += part.size;
        }
        _reads.fetch_add(1, std::memory_order_relaxed);
        _read_bytes.fetch_add(op.file.size, std::memory_order_relaxed);
      } else if (flight.is_flush()) {
        _transport->flush(*request.tx.object);
        _flushes.fetch_add(1, std::memory_order_relaxed);
      } else {
        auto const& object = *request.tx.object;
        auto const& extent = flight.write();
        for (std::size_t done = 0; done < extent.file.size;) {
          if (done != 0) { _resumed.fetch_add(1, std::memory_order_relaxed); }
          auto const put = _transport->write(
            object, extent.file.offset + done, extent.source.data + done, extent.file.size - done);
          if (put == 0) {
            throw std::system_error(std::error_code{ENOSPC, std::generic_category()},
                                    "lane exec_context: write made no progress");
          }
          done += std::min(put, extent.file.size - done);
        }
        object.note_written(extent.file.end());
        _writes.fetch_add(1, std::memory_order_relaxed);
        _write_bytes.fetch_add(extent.file.size, std::memory_order_relaxed);
      }
    } catch (...) {
      error = std::current_exception();
      _failures.fetch_add(1, std::memory_order_relaxed);
    }
    // The lane goes back before the result: the next operation of its lease can start while
    // this one's bytes are still being copied out of their slot.
    lanes.core.finish(flight, std::move(error));
  }

  lane_context_config _config;
  std::shared_ptr<lane_transport> _transport;
  std::array<lane_set, 2> _sets;  ///< reading lanes, writing lanes
  rx_side _rx;
  tx_side _tx;

  mutable std::mutex _slots_mutex;
  std::array<std::shared_ptr<arena_slots>, 2> _slots;

  std::mutex _start_mutex;
  bool _started{false};
  bool _final{false};  ///< shut down for good
  std::exception_ptr _start_error;
  std::atomic<bool> _running{false};

  std::atomic<std::uint64_t> _reads{0};
  std::atomic<std::uint64_t> _read_bytes{0};
  std::atomic<std::uint64_t> _writes{0};
  std::atomic<std::uint64_t> _write_bytes{0};
  std::atomic<std::uint64_t> _flushes{0};
  std::atomic<std::uint64_t> _failures{0};
  std::atomic<std::uint64_t> _resumed{0};
};

lane_exec_context::lane_exec_context(std::shared_ptr<impl> state) noexcept : _impl(std::move(state))
{
}

std::shared_ptr<lane_exec_context> lane_exec_context::create(
  lane_context_config config, std::shared_ptr<lane_transport> transport)
{
  return std::shared_ptr<lane_exec_context>(
    new lane_exec_context(std::make_shared<impl>(std::move(config), std::move(transport))));
}

lane_exec_context::~lane_exec_context() { _impl->stop(true); }

rx_context& lane_exec_context::rx() noexcept { return _impl->rx(); }
tx_context& lane_exec_context::tx() noexcept { return _impl->tx(); }

std::shared_ptr<rx_context> lane_exec_context::rx_shared()
{
  return std::shared_ptr<rx_context>(shared_from_this(), &_impl->rx());
}

std::shared_ptr<tx_context> lane_exec_context::tx_shared()
{
  return std::shared_ptr<tx_context>(shared_from_this(), &_impl->tx());
}

void lane_exec_context::bind_slots(std::shared_ptr<arena_slots> read_slots,
                                   std::shared_ptr<arena_slots> write_slots)
{
  _impl->bind_slots(std::move(read_slots), std::move(write_slots));
}

std::shared_ptr<arena_slots> lane_exec_context::read_slots() const
{
  return _impl->slots(io_direction::rx);
}

std::shared_ptr<arena_slots> lane_exec_context::write_slots() const
{
  return _impl->slots(io_direction::tx);
}

void lane_exec_context::start() { _impl->start(); }
void lane_exec_context::stop() noexcept { _impl->stop(false); }
void lane_exec_context::shutdown() noexcept { _impl->stop(true); }
lane_context_stats lane_exec_context::stats() const noexcept { return _impl->stats(); }
lane_context_config const& lane_exec_context::config() const noexcept { return _impl->config(); }

}  // namespace cucascade::io
