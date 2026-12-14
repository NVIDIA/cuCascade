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
#include <cucascade/io/reactor_affinity.hpp>
#include <cucascade/io/uring/exec_context.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/log/logging.hpp>

#include <liburing.h>
#include <sys/eventfd.h>
#include <sys/uio.h>
#include <unistd.h>

// <liburing.h> includes <linux/fs.h>, whose BLOCK_SIZE macro breaks other headers.
#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io::uring {

namespace {

/// Spans one readv may fill (IOV_MAX).
constexpr std::size_t max_iovecs = 1024;
/// Completions reaped per turn.
constexpr unsigned reap_batch = 64;
/// Times one operation is repeated after the kernel reported it interrupted.
constexpr unsigned max_interrupted_retries = 64;
/// @c user_data of the read that waits on the wake descriptor; slots use their index plus one.
constexpr std::uint64_t wake_token = 0;

[[nodiscard]] bool block_aligned(std::uint64_t value) noexcept
{
  return value % IO_BLOCK_SIZE == 0;
}

[[nodiscard]] bool block_aligned(void const* pointer) noexcept
{
  return reinterpret_cast<std::uintptr_t>(pointer) % IO_BLOCK_SIZE == 0;
}

[[nodiscard]] std::exception_ptr io_failure(int errc, char const* what) noexcept
{
  try {
    return std::make_exception_ptr(
      std::system_error(std::error_code{errc, std::generic_category()}, what));
  } catch (...) {
    return std::current_exception();
  }
}

/**
 * @brief Wakes the driver out of its wait on the ring.
 *
 * Shared with every operation's cancel hook, so it is safe to signal after the context is gone:
 * the descriptor closes with the last holder.
 */
class waker {
 public:
  waker() : _fd(::eventfd(0, EFD_CLOEXEC))
  {
    if (_fd < 0) {
      throw std::system_error(std::error_code{errno, std::generic_category()},
                              "uring exec_context: eventfd");
    }
  }
  ~waker()
  {
    if (_fd >= 0) { ::close(_fd); }
  }
  waker(waker const&)            = delete;
  waker& operator=(waker const&) = delete;

  [[nodiscard]] int fd() const noexcept { return _fd; }

  /// Ask the driver to look at its queues.
  void signal() noexcept
  {
    if (t_driving == this) {
      // The driver itself (a completion callback submitted, a unit came back): it looks again
      // before it waits, no system call needed.
      _again = true;
      return;
    }
    if (_pending.exchange(true, std::memory_order_acq_rel)) { return; }
    write_one();
  }

  /// Wake the driver whatever it believes is pending (shutdown).
  void signal_always() noexcept
  {
    _pending.store(true, std::memory_order_release);
    write_one();
  }

  // ---- driver thread only -------------------------------------------------------------------
  void enter() noexcept { t_driving = this; }
  void leave() noexcept { t_driving = nullptr; }
  /// The wake was received: later signals write again.
  void acknowledge() noexcept { _pending.store(false, std::memory_order_release); }
  /// Whether the driver signalled itself since the last call.
  [[nodiscard]] bool take_again() noexcept { return std::exchange(_again, false); }

 private:
  void write_one() const noexcept
  {
    std::uint64_t const one = 1;
    ssize_t rc              = 0;
    do {
      rc = ::write(_fd, &one, sizeof(one));
    } while (rc < 0 && errno == EINTR);
  }

  static thread_local waker const* t_driving;
  int _fd{-1};
  std::atomic<bool> _pending{false};
  bool _again{false};
};

thread_local waker const* waker::t_driving = nullptr;

/// What the ring needs of one accepted request.
struct uring_payload final : driver_payload {
  int fd{-1};
  int fd_direct{-1};
  std::shared_ptr<const io_object> object;  ///< keeps the descriptors open
  std::vector<iovec> iov;                   ///< the iovecs of every operation, back to back
  std::vector<std::size_t> first;           ///< per operation: where its iovecs start
  std::vector<std::uint8_t> direct;         ///< per operation: whether it may go O_DIRECT
};

/// One operation on the ring.
struct ring_slot {
  driver_flight flight;
  iovec* iov{nullptr};  ///< what is left to transfer
  unsigned iov_count{0};
  std::uint64_t offset{0};   ///< file offset of the next byte
  std::size_t remaining{0};  ///< bytes left
  std::size_t moved{0};      ///< bytes transferred so far
  int fd_buffered{-1};
  int fd_direct{-1};
  unsigned retries{0};  ///< interrupted submissions repeated
  bool direct{false};
  bool write{false};
  bool flush{false};
};

}  // namespace

class exec_context::impl : public std::enable_shared_from_this<exec_context::impl> {
 public:
  explicit impl(exec_context_config config)
    : _config(std::move(config)),
      _ledger(execution_ledger::create(
        std::max<std::size_t>(_config.queue_depth, 1),
        std::min(_config.metadata_units, std::max<std::size_t>(_config.queue_depth, 1) - 1),
        0)),
      _waker(std::make_shared<waker>()),
      _core(_ledger, [waker = _waker] { waker->signal(); }),
      _rx(this),
      _tx(this)
  {
    _config.queue_depth = std::max<std::size_t>(_config.queue_depth, 1);
    // Units that come back on another thread (a lease released, a pool resized) can unblock
    // queued work.
    _on_capacity =
      _ledger->execution_returned().subscribe([waker = _waker](std::uint64_t) { waker->signal(); });
  }

  ~impl()
  {
    if (_ring_ready) { io_uring_queue_exit(&_ring); }
  }

  impl(impl const&)            = delete;
  impl& operator=(impl const&) = delete;

  [[nodiscard]] exec_context_config const& config() const noexcept { return _config; }
  [[nodiscard]] rx_context& rx() noexcept { return _rx; }
  [[nodiscard]] tx_context& tx() noexcept { return _tx; }

  [[nodiscard]] io_capabilities capabilities() const noexcept
  {
    io_capabilities caps;
    caps.backend         = execution_backend::uring;
    caps.rx_host         = true;
    caps.tx_host         = true;
    caps.leases          = true;
    caps.fixed_driver    = true;
    caps.gather          = true;
    caps.gap_fusion      = _config.max_gap_bytes != 0;
    caps.cache_eligible  = true;
    caps.alignment       = IO_BLOCK_SIZE;
    caps.max_op_bytes    = std::max<std::size_t>(_config.max_op_bytes, IO_BLOCK_SIZE);
    caps.min_op_bytes    = std::min(_config.min_op_bytes, caps.max_op_bytes);
    caps.target_op_bytes = std::clamp(
      _config.target_op_bytes, std::max<std::size_t>(caps.min_op_bytes, 1), caps.max_op_bytes);
    caps.max_spans_per_op = max_iovecs;
    caps.max_gap_bytes    = _config.max_gap_bytes;
    return caps;
  }

  [[nodiscard]] usable_capacity capacity() const noexcept
  {
    auto capacity      = to_capacity(_ledger->counts());
    capacity.device    = _config.device;
    capacity.numa_node = _config.numa_node;
    // A ring is ready as a whole, or not at all (before its first use, after a stop).
    capacity.ready_units = _running.load(std::memory_order_acquire) ? capacity.units : 0;
    return capacity;
  }

  /// Set up the ring and start the driver.  @return null, or why the context cannot run.
  [[nodiscard]] std::exception_ptr ensure_started() noexcept
  {
    std::lock_guard lock(_start_mutex);
    if (_started) { return nullptr; }
    if (_start_error != nullptr) { return _start_error; }
    try {
      if (_final) {
        return make_exec_error(io_exec_errc::shutdown, "the execution context was shut down");
      }
      auto const depth = static_cast<unsigned>(_config.queue_depth);
      // One entry per unit, one for the wake read, one to spare.
      auto const rc = io_uring_queue_init(depth + 2, &_ring, 0);
      if (rc < 0) {
        throw std::system_error(std::error_code{-rc, std::generic_category()},
                                uring_reactor::init_error_hint(-rc));
      }
      _ring_ready = true;
      _slots.assign(_config.queue_depth, ring_slot{});
      _free.clear();
      _free.reserve(_config.queue_depth);
      for (std::size_t i = _config.queue_depth; i != 0; --i) {
        _free.push_back(i - 1);
      }
      _batch.clear();
      _batch.reserve(_config.queue_depth);
      _busy = 0;
      _core.resume();
      _driver  = std::thread([self = shared_from_this()]() noexcept { self->run(); });
      _started = true;
      _running.store(true, std::memory_order_release);
    } catch (...) {
      _start_error = std::current_exception();
      if (_ring_ready) {
        io_uring_queue_exit(&_ring);
        _ring_ready = false;
      }
      try {
        std::rethrow_exception(_start_error);
      } catch (std::exception const& e) {
        CUCASCADE_LOG_ERROR("uring exec_context cannot start: {}", e.what());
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
   * @brief Stop the driver: what was never issued settles as @c shutdown, what is on the ring
   *        finishes.
   *
   * @param final whether the context is gone for good.  Otherwise the next @ref ensure_started
   *              sets up a new ring and driver (a reactor that is shut down and started again).
   */
  void stop(bool final) noexcept
  {
    std::thread driver;
    bool on_driver = false;
    {
      std::lock_guard lock(_start_mutex);
      _core.stop();
      driver    = std::move(_driver);
      on_driver = driver.joinable() && driver.get_id() == std::this_thread::get_id();
      // Stopped from a completion callback: the driver drains on its own and then lets go of
      // this state, so there is nothing to restart.
      if (final || on_driver) { _final = true; }
      final = _final;
    }
    if (final) {
      _ledger->close();
      _on_capacity.reset();
    }
    _waker->signal_always();
    if (!driver.joinable()) { return; }
    if (on_driver) {
      driver.detach();
      return;
    }
    driver.join();
    std::lock_guard lock(_start_mutex);
    if (_ring_ready) {
      io_uring_queue_exit(&_ring);
      _ring_ready = false;
    }
    _started = false;
  }

  [[nodiscard]] exec_context_stats stats() const noexcept
  {
    exec_context_stats out;
    out.reads        = _reads.load(std::memory_order_relaxed);
    out.read_bytes   = _read_bytes.load(std::memory_order_relaxed);
    out.writes       = _writes.load(std::memory_order_relaxed);
    out.write_bytes  = _write_bytes.load(std::memory_order_relaxed);
    out.flushes      = _flushes.load(std::memory_order_relaxed);
    out.direct_ops   = _direct_ops.load(std::memory_order_relaxed);
    out.buffered_ops = _buffered_ops.load(std::memory_order_relaxed);
    out.resubmits    = _resubmits.load(std::memory_order_relaxed);
    out.fallbacks    = _fallbacks.load(std::memory_order_relaxed);
    return out;
  }

 private:
  /// What both contexts answer the same way.
  template <class Base>
  class side : public Base {
   public:
    explicit side(impl* owner) noexcept : _owner(owner) {}

    [[nodiscard]] io_capabilities capabilities() const noexcept override
    {
      return _owner->capabilities();
    }
    [[nodiscard]] usable_capacity capacity() const noexcept override { return _owner->capacity(); }
    usable_capacity warmup(std::size_t) override
    {
      std::ignore = _owner->ensure_started();
      return _owner->capacity();
    }
    std::size_t warm(execution_lease const& lease) override
    {
      if (!lease.valid() || lease.ledger() != _owner->_ledger.get()) { return 0; }
      return _owner->ensure_started() == nullptr ? lease.units() : 0;
    }
    std::size_t set_protected_units(std::size_t units) noexcept override
    {
      return _owner->_ledger->set_protected_units(units);
    }
    std::size_t set_control_units(std::size_t units) noexcept override
    {
      auto const in_force = _owner->_ledger->set_control_units(units);
      _owner->_waker->signal();
      return in_force;
    }
    [[nodiscard]] execution_lease try_acquire(execution_request const& request) override
    {
      if (request.device_slots != 0) { return {}; }  // a host backend has no GPU slots
      return _owner->_ledger->try_acquire(request);
    }
    std::size_t progress(std::size_t) override { return 0; }  // the driver thread does the work
    [[nodiscard]] capacity_notifier& execution_returned() noexcept override
    {
      return _owner->_ledger->execution_returned();
    }
    void shutdown() noexcept override { _owner->stop(true); }

   protected:
    impl* _owner;
  };

  class rx_side final : public side<rx_context> {
   public:
    using side<rx_context>::side;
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

  class tx_side final : public side<tx_context> {
   public:
    using side<tx_context>::side;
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

  /// The local file behind @p object, or null.
  [[nodiscard]] static local_io_object const* local_file(
    std::shared_ptr<const io_object> const& object) noexcept
  {
    return dynamic_cast<local_io_object const*>(object.get());
  }

  [[nodiscard]] std::shared_ptr<rx_operation> submit_rx(lease_ref const* lease,
                                                        rx_request request,
                                                        traffic_class traffic)
  {
    auto object       = request.object;
    auto const* file  = local_file(object);
    auto const refuse = [](std::exception_ptr error) {
      auto operation = std::make_shared<rx_operation>();
      staged_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    };
    if (file == nullptr) {
      return refuse(
        make_exec_error(io_exec_errc::not_supported, "uring exec_context reads local files only"));
    }
    if (auto error = ensure_started()) { return refuse(std::move(error)); }
    return _core.submit_rx(
      lease, std::move(request), traffic, capabilities(), file->size(), [&](driver_request& entry) {
        auto payload       = std::make_unique<uring_payload>();
        payload->fd        = file->fd();
        payload->fd_direct = _config.use_odirect ? file->fd_direct() : -1;
        payload->object    = object;
        auto const& ops    = entry.rx->plan().ops;
        payload->first.reserve(ops.size() + 1);
        payload->direct.reserve(ops.size());
        for (auto const& op : ops) {
          payload->first.push_back(payload->iov.size());
          bool direct =
            payload->fd_direct >= 0 && block_aligned(op.file.offset) && block_aligned(op.file.size);
          for (auto const& part : op.parts) {
            auto* const address = entry.rx->address_of(part);
            direct              = direct && block_aligned(address) && block_aligned(part.size);
            payload->iov.push_back(iovec{address, part.size});
          }
          payload->direct.push_back(direct ? 1 : 0);
        }
        payload->first.push_back(payload->iov.size());
        entry.payload = std::move(payload);
        return std::exception_ptr{};
      });
  }

  [[nodiscard]] std::shared_ptr<tx_operation> submit_tx(lease_ref const* lease,
                                                        tx_request request,
                                                        traffic_class traffic)
  {
    auto object       = request.object;
    auto const* file  = local_file(object);
    auto const refuse = [](std::exception_ptr error) {
      auto operation = std::make_shared<tx_operation>();
      tx_result result;
      result.error = std::move(error);
      operation->complete(std::move(result));
      return operation;
    };
    if (file == nullptr) {
      return refuse(
        make_exec_error(io_exec_errc::not_supported, "uring exec_context writes local files only"));
    }
    if (!file->writable()) {
      return refuse(io_failure(EBADF, "uring exec_context: the object is not open for writing"));
    }
    if (auto error = ensure_started()) { return refuse(std::move(error)); }
    return _core.submit_tx(lease, std::move(request), traffic, [&](driver_request& entry) {
      auto const& extents = entry.tx.extents;
      // Two writes of one request must not race for the same bytes.
      std::vector<range> sorted;
      sorted.reserve(extents.size());
      for (auto const& extent : extents) {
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
      auto payload       = std::make_unique<uring_payload>();
      payload->fd        = file->fd();
      payload->fd_direct = _config.use_odirect ? file->fd_direct() : -1;
      payload->object    = object;
      payload->iov.reserve(extents.size());
      payload->direct.reserve(extents.size());
      for (auto const& extent : extents) {
        payload->iov.push_back(iovec{extent.source.data, extent.file.size});
        payload->direct.push_back(payload->fd_direct >= 0 && block_aligned(extent.file.offset) &&
                                      block_aligned(extent.file.size) &&
                                      block_aligned(extent.source.data)
                                    ? 1
                                    : 0);
      }
      entry.payload = std::move(payload);
      return std::exception_ptr{};
    });
  }

  // ---- driver thread --------------------------------------------------------------------------

  void run() noexcept
  {
    std::ignore = cucascade::exec::thread_util::set_current_thread_name(_config.thread_name);
    if (!_config.cpus.empty()) {
      try {
        reactor_thread_features features;
        features.cpus = _config.cpus;
        features.apply();
      } catch (...) {  // placement is best effort
      }
    }
    _waker->enter();
    arm_wake();
    for (;;) {
      do {
        _batch.clear();
        _core.take(_batch, _free.size());
        for (auto& flight : _batch) {
          begin(flight);
        }
      } while (_waker->take_again());
      if (_busy == 0 && _core.stopped()) { break; }
      auto const rc = io_uring_submit_and_wait(&_ring, 1);
      if (rc < 0 && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY) {
        fail_all(-rc);
        break;
      }
      reap();
    }
    _waker->leave();
    _running.store(false, std::memory_order_release);
  }

  /// Queue the read that completes when someone signals the waker.
  void arm_wake() noexcept
  {
    auto* const sqe = io_uring_get_sqe(&_ring);
    if (sqe == nullptr) { return; }  // cannot happen: the ring has an entry for it
    _wake_iov = iovec{&_wake_value, sizeof(_wake_value)};
    io_uring_prep_readv(sqe, _waker->fd(), &_wake_iov, 1, 0);
    io_uring_sqe_set_data64(sqe, wake_token);
  }

  /// Put @p flight on the ring.
  void begin(driver_flight& flight) noexcept
  {
    auto const index = _free.back();
    _free.pop_back();
    ++_busy;
    auto& slot       = _slots[index];
    slot             = ring_slot{};
    slot.flight      = std::move(flight);
    auto& payload    = static_cast<uring_payload&>(*slot.flight.owner->payload);
    auto const at    = slot.flight.index;
    slot.fd_buffered = payload.fd;
    slot.fd_direct   = payload.fd_direct;
    if (slot.flight.is_read()) {
      auto const& op = slot.flight.read();
      slot.iov       = payload.iov.data() + payload.first[at];
      slot.iov_count = static_cast<unsigned>(payload.first[at + 1] - payload.first[at]);
      slot.offset    = op.file.offset;
      slot.remaining = op.file.size;
      slot.direct    = payload.direct[at] != 0;
    } else if (slot.flight.is_flush()) {
      slot.flush = true;
    } else {
      auto const& extent = slot.flight.write();
      slot.write         = true;
      slot.iov           = payload.iov.data() + at;
      slot.iov_count     = 1;
      slot.offset        = extent.file.offset;
      slot.remaining     = extent.file.size;
      slot.direct        = payload.direct[at] != 0;
    }
    issue(index);
  }

  /// Queue the transfer of what is left of slot @p index.
  void issue(std::size_t index) noexcept
  {
    auto& slot = _slots[index];
    auto* sqe  = io_uring_get_sqe(&_ring);
    if (sqe == nullptr) {
      // Every slot has an entry of its own; flush what is queued and try once more.
      std::ignore = io_uring_submit(&_ring);
      sqe         = io_uring_get_sqe(&_ring);
    }
    if (sqe == nullptr) {
      complete(index, io_failure(EBUSY, "uring exec_context: no submission entry"));
      return;
    }
    auto const fd = slot.direct ? slot.fd_direct : slot.fd_buffered;
    if (slot.flush) {
      io_uring_prep_fsync(sqe, slot.fd_buffered, IORING_FSYNC_DATASYNC);
    } else if (slot.write) {
      io_uring_prep_writev(sqe, fd, slot.iov, slot.iov_count, slot.offset);
    } else {
      io_uring_prep_readv(sqe, fd, slot.iov, slot.iov_count, slot.offset);
    }
    io_uring_sqe_set_data64(sqe, index + 1);
    if (!slot.flush) {
      (slot.direct ? _direct_ops : _buffered_ops).fetch_add(1, std::memory_order_relaxed);
    }
  }

  void reap() noexcept
  {
    for (;;) {
      io_uring_cqe* cqes[reap_batch];
      auto const count = io_uring_peek_batch_cqe(&_ring, cqes, reap_batch);
      if (count == 0) { return; }
      for (unsigned i = 0; i < count; ++i) {
        auto const token  = io_uring_cqe_get_data64(cqes[i]);
        auto const result = cqes[i]->res;
        io_uring_cqe_seen(&_ring, cqes[i]);
        if (token == wake_token) {
          _waker->acknowledge();
          arm_wake();
          continue;
        }
        landed(static_cast<std::size_t>(token - 1), result);
      }
    }
  }

  /// The kernel answered slot @p index with @p result.
  void landed(std::size_t index, int result) noexcept
  {
    auto& slot = _slots[index];
    if (slot.flush) {
      if (result < 0) {
        complete(index, io_failure(-result, "uring exec_context: fdatasync"));
      } else {
        _flushes.fetch_add(1, std::memory_order_relaxed);
        complete(index, nullptr);
      }
      return;
    }
    if ((result == -EINTR || result == -EAGAIN) && slot.retries < max_interrupted_retries) {
      ++slot.retries;
      _resubmits.fetch_add(1, std::memory_order_relaxed);
      issue(index);
      return;
    }
    if (result < 0) {
      if (slot.direct && result == -EINVAL) {
        // The filesystem refuses this transfer on the direct descriptor: use the page cache.
        slot.direct = false;
        _fallbacks.fetch_add(1, std::memory_order_relaxed);
        issue(index);
        return;
      }
      complete(
        index,
        io_failure(-result, slot.write ? "uring exec_context: write" : "uring exec_context: read"));
      return;
    }
    auto const moved = std::min(static_cast<std::size_t>(result), slot.remaining);
    if (moved == 0) {
      // The plan was cut at the object's size, so the bytes should be there: the file shrank.
      complete(index,
               io_failure(slot.write ? ENOSPC : ENODATA,
                          slot.write ? "uring exec_context: write made no progress"
                                     : "uring exec_context: unexpected end of file"));
      return;
    }
    slot.moved += moved;
    slot.remaining -= moved;
    slot.offset += moved;
    if (slot.remaining == 0) {
      if (slot.write) {
        _writes.fetch_add(1, std::memory_order_relaxed);
        _write_bytes.fetch_add(slot.moved, std::memory_order_relaxed);
        slot.flight.owner->tx.object->note_written(static_cast<std::size_t>(slot.offset));
      } else {
        _reads.fetch_add(1, std::memory_order_relaxed);
        _read_bytes.fetch_add(slot.moved, std::memory_order_relaxed);
      }
      complete(index, nullptr);
      return;
    }
    // A short transfer: continue where it stopped, on the same unit.
    auto left = moved;
    while (left != 0 && slot.iov_count != 0) {
      if (left >= slot.iov->iov_len) {
        left -= slot.iov->iov_len;
        ++slot.iov;
        --slot.iov_count;
        continue;
      }
      slot.iov->iov_base = static_cast<std::uint8_t*>(slot.iov->iov_base) + left;
      slot.iov->iov_len -= left;
      left = 0;
    }
    if (slot.iov_count == 0) {
      complete(index, io_failure(EIO, "uring exec_context: transfer ran past its buffers"));
      return;
    }
    if (slot.direct && (!block_aligned(slot.offset) || !block_aligned(slot.iov->iov_base) ||
                        !block_aligned(slot.iov->iov_len))) {
      slot.direct = false;  // the rest no longer meets the direct constraints
    }
    _resubmits.fetch_add(1, std::memory_order_relaxed);
    issue(index);
  }

  /// Slot @p index is over: free it, then report it (the unit goes back, the result may follow).
  void complete(std::size_t index, std::exception_ptr error) noexcept
  {
    auto flight   = std::move(_slots[index].flight);
    _slots[index] = ring_slot{};
    _free.push_back(index);
    --_busy;
    _core.finish(flight, std::move(error));
  }

  /// The ring itself failed: nothing on it can be trusted to complete.
  void fail_all(int errc) noexcept
  {
    CUCASCADE_LOG_ERROR("uring exec_context: io_uring_submit_and_wait failed: {}",
                        std::generic_category().message(errc));
    _core.stop();
    _ledger->close();
    for (std::size_t index = 0; index < _slots.size(); ++index) {
      if (_slots[index].flight.owner != nullptr) {
        complete(index, io_failure(errc, "uring exec_context: the ring failed"));
      }
    }
    _batch.clear();
    _core.take(_batch, 0);  // settles what was queued, as shutdown
  }

  exec_context_config _config;
  std::shared_ptr<execution_ledger> _ledger;
  std::shared_ptr<waker> _waker;
  driver_core _core;
  capacity_notifier::subscription _on_capacity;
  rx_side _rx;
  tx_side _tx;

  std::mutex _start_mutex;
  bool _started{false};
  bool _final{false};  ///< shut down for good
  std::exception_ptr _start_error;
  std::thread _driver;
  std::atomic<bool> _running{false};

  // Driver thread only (set up before it starts).
  io_uring _ring{};
  bool _ring_ready{false};
  std::vector<ring_slot> _slots;
  std::vector<std::size_t> _free;
  std::vector<driver_flight> _batch;
  std::size_t _busy{0};
  std::uint64_t _wake_value{0};
  iovec _wake_iov{};

  std::atomic<std::uint64_t> _reads{0};
  std::atomic<std::uint64_t> _read_bytes{0};
  std::atomic<std::uint64_t> _writes{0};
  std::atomic<std::uint64_t> _write_bytes{0};
  std::atomic<std::uint64_t> _flushes{0};
  std::atomic<std::uint64_t> _direct_ops{0};
  std::atomic<std::uint64_t> _buffered_ops{0};
  std::atomic<std::uint64_t> _resubmits{0};
  std::atomic<std::uint64_t> _fallbacks{0};
};

exec_context::exec_context(std::shared_ptr<impl> state) noexcept : _impl(std::move(state)) {}

std::shared_ptr<exec_context> exec_context::create(exec_context_config config)
{
  return std::shared_ptr<exec_context>(new exec_context(std::make_shared<impl>(std::move(config))));
}

exec_context::~exec_context() { _impl->stop(true); }

rx_context& exec_context::rx() noexcept { return _impl->rx(); }
tx_context& exec_context::tx() noexcept { return _impl->tx(); }

std::shared_ptr<rx_context> exec_context::rx_shared()
{
  return std::shared_ptr<rx_context>(shared_from_this(), &_impl->rx());
}

std::shared_ptr<tx_context> exec_context::tx_shared()
{
  return std::shared_ptr<tx_context>(shared_from_this(), &_impl->tx());
}

void exec_context::start() { _impl->start(); }
void exec_context::stop() noexcept { _impl->stop(false); }
void exec_context::shutdown() noexcept { _impl->stop(true); }
exec_context_stats exec_context::stats() const noexcept { return _impl->stats(); }
exec_context_config const& exec_context::config() const noexcept { return _impl->config(); }

}  // namespace cucascade::io::uring
