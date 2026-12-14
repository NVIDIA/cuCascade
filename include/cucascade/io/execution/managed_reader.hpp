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
#include <cucascade/io/execution/copy.hpp>
#include <cucascade/io/execution/operation.hpp>
#include <cucascade/io/execution/request_state.hpp>
#include <cucascade/io/execution/storage.hpp>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

/**
 * @file managed_reader.hpp
 * @brief The managed adapter: reads for callers that supply no storage.
 *
 * It owns default staging -- a floor of backed windows taken when it is built, so that HOST
 * pressure later cannot take them away -- and joins the three lifetimes for the caller:
 *
 *   1. a window of pinned blocks is attached to an RX submission;
 *   2. the read completes and its execution units are back with the context;
 *   3. the bytes are copied from the window to the logical destinations;
 *   4. when the copy retired, the window is free for the next part of the read.
 *
 * The operation it returns completes only when every destination is usable (the public device
 * read contract), with the logical byte count, after every window it issued has drained.  A read
 * larger than one window advances window by window and never needs a second window to finish the
 * current one; a second window is used when one is backed and idle, which lets the next read
 * overlap the previous copy.
 */

namespace cucascade::io {

/// When staged bytes are copied to their destinations.
enum class copy_mode : std::uint8_t {
  window_batched,  ///< one batch of copies when a window has filled
  immediate,       ///< a window is one physical operation: copy each read as it completes
};

/// Configuration of a @c managed_reader.
struct managed_reader_config {
  /// Staging per window, rounded up to whole blocks of the pool.
  std::size_t window_bytes{std::size_t{64} << 20};
  /// Windows backed at construction and kept for the reader's life.  At least one.
  std::size_t floor_windows{1};
  /// Windows that may exist at once.  Windows above the floor are taken when the pool can back a
  /// whole one and are given back as soon as they are idle.
  std::size_t max_windows{2};
  copy_mode copies{copy_mode::window_batched};
  /**
   * @brief How far apart two wanted ranges may lie and still share one aligned window.
   *
   * Only for a context with a direct path for aligned operations
   * (@c io_capabilities::alignment above 1: local @c O_DIRECT, cuFile).  There each block of a
   * window holds a block-aligned file window (@c backed_window::lay_out_aligned) so that every
   * operation takes the direct path, and a gap this small is read rather than started over.
   * Other contexts keep the packed layout, where a gap costs scratch, not staging.
   */
  std::size_t aligned_gap_bytes{4096};
};

/// One read through default staging.
struct managed_read {
  std::shared_ptr<const io_object> object;
  /// Where each file range goes.  Ranges may repeat or overlap: every byte is read once and
  /// copied to each destination that names it.
  std::vector<logical_destination> destinations;
  copy_kind kind{copy_kind::host_to_device};
  stream_handle stream{nullptr};  ///< resolved by the caller, never a per-thread default
  int device{-1};
  /// Class of an unleased read; ignored when a lease is given (it has its own).
  traffic_class traffic{traffic_class::legacy};
  std::size_t target_op_bytes{0};  ///< 0 = the context's target
};

/// Outcome of a managed read.
struct managed_read_result {
  std::size_t bytes{0};           ///< logical bytes delivered to destinations
  std::size_t windows{0};         ///< windows the read used
  std::size_t physical_ops{0};    ///< physical operations issued
  std::size_t physical_bytes{0};  ///< bytes the transport moved
  std::exception_ptr error;

  [[nodiscard]] bool ok() const noexcept { return error == nullptr; }
};

using managed_read_operation = io_operation<managed_read_result>;

/**
 * @brief Default staging over an RX context and a copy engine.
 *
 * Thread safety: every member may be called from any thread.  Completion callbacks of the context
 * and of the copy engine drive it; nothing here blocks.
 */
class managed_reader : public std::enable_shared_from_this<managed_reader> {
 public:
  /**
   * @throws std::runtime_error if the pool cannot back even one block for the floor: a reader
   *         that cannot stage anything must not be handed out.
   */
  [[nodiscard]] static std::shared_ptr<managed_reader> create(std::shared_ptr<rx_context> rx,
                                                              std::shared_ptr<copy_engine> copies,
                                                              std::shared_ptr<storage_pool> staging,
                                                              managed_reader_config config = {})
  {
    auto reader = std::shared_ptr<managed_reader>(
      new managed_reader(std::move(rx), std::move(copies), std::move(staging), config));
    reader->back_floor();
    return reader;
  }

  managed_reader(managed_reader const&)            = delete;
  managed_reader& operator=(managed_reader const&) = delete;

  /**
   * @brief Read @p request through default staging.
   *
   * @param lease the lease to read under, or an empty reference for an unleased read of class
   *              @c request.traffic.  The read keeps the reference, not the units.
   */
  [[nodiscard]] std::shared_ptr<managed_read_operation> read(managed_read request,
                                                             lease_ref const& lease = {})
  {
    auto state       = std::make_shared<read_state>();
    state->operation = std::make_shared<managed_read_operation>();
    state->lease     = lease;
    state->needed    = merge_ranges(request.destinations);
    state->request   = std::move(request);
    auto operation   = state->operation;
    if (state->needed.empty()) {
      operation->complete(managed_read_result{});
      return operation;
    }
    {
      std::lock_guard lock(_mutex);
      if (!_closed) {
        _waiting.push_back(std::move(state));
        state = nullptr;
      }
    }
    if (state != nullptr) {
      operation->complete(closed_result());
      return operation;
    }
    pump();
    return operation;
  }

  /**
   * @brief Read straight into host memory the caller keeps alive: no staging and no copy.
   *
   * The destinations must not overlap in the file (use @ref read with
   * @c copy_kind::host_to_host for ranges wanted at several addresses).  This is the path of an
   * ordinary host read, including a footer read submitted as @c traffic_class::metadata.
   */
  [[nodiscard]] std::shared_ptr<managed_read_operation> read_host(
    std::shared_ptr<const io_object> object,
    std::vector<logical_destination> destinations,
    traffic_class traffic  = traffic_class::legacy,
    lease_ref const& lease = {})
  {
    std::sort(destinations.begin(), destinations.end(), [](auto const& lhs, auto const& rhs) {
      return lhs.file.offset < rhs.file.offset;
    });
    std::vector<rx_extent> extents;
    extents.reserve(destinations.size());
    for (auto const& destination : destinations) {
      if (destination.file.empty()) { continue; }
      rx_extent extent;
      extent.file    = destination.file;
      extent.storage = owned_span{destination.dst, destination.file.size};
      extents.push_back(std::move(extent));
    }
    return read_attached(std::move(object), std::move(extents), traffic, lease);
  }

  /**
   * @brief Read into storage the caller attached: no staging of this reader and no copy.
   *
   * @p extents are sorted by file offset and do not overlap; each span is kept alive by the
   * read until the transport stopped touching it.  The result's bytes are the bytes of the
   * extents; an error means some extent was not filled.
   */
  [[nodiscard]] std::shared_ptr<managed_read_operation> read_attached(
    std::shared_ptr<const io_object> object,
    std::vector<rx_extent> extents,
    traffic_class traffic  = traffic_class::legacy,
    lease_ref const& lease = {})
  {
    auto operation = std::make_shared<managed_read_operation>();
    if (closed()) {
      operation->complete(closed_result());
      return operation;
    }
    if (extents.empty()) {
      operation->complete(managed_read_result{});
      return operation;
    }
    rx_request request;
    request.object  = std::move(object);
    request.extents = std::move(extents);
    auto submitted  = lease.valid() ? _rx->submit(lease, std::move(request))
                                    : _rx->submit_unleased(std::move(request), traffic);
    submitted->on_complete([operation](staged_result const& staged) {
      managed_read_result result;
      result.bytes          = staged.logical_bytes;
      result.physical_ops   = staged.physical_ops;
      result.physical_bytes = staged.physical_bytes;
      result.error          = staged.error;
      operation->complete(std::move(result));
    });
    return operation;
  }

  /**
   * @brief Stop issuing: the owner of the context is going away.
   *
   * Reads that still wait for a window, or for their next one, fail with
   * @c io_exec_errc::shutdown once whatever they have on the transport or in a copy has drained;
   * later reads fail at once.  Nothing is submitted to the context after this returns, except by
   * a call that is inside @ref read or @ref read_host right now: the owner must not race those
   * with its own teardown.  Never blocks on I/O or on a copy.  Idempotent.
   */
  void close()
  {
    {
      std::unique_lock lock(_mutex);
      if (!_closed) {
        _closed = true;
        for (auto& state : _waiting) {
          if (state->result.error == nullptr) { state->result.error = closed_error(); }
        }
      }
      // Reads another thread is starting right now were laid out before this call: let them
      // reach the context, so that nothing is submitted once this returns.
      _pump_idle.wait(lock,
                      [&] { return !_pumping || _pump_thread == std::this_thread::get_id(); });
    }
    pump();
  }

  [[nodiscard]] bool closed() const
  {
    std::lock_guard lock(_mutex);
    return _closed;
  }

  /// Windows that exist right now (floor and extra).
  [[nodiscard]] std::size_t windows() const
  {
    std::lock_guard lock(_mutex);
    return _total_windows;
  }

  /// Windows nothing is reading into or copying out of.
  [[nodiscard]] std::size_t idle_windows() const
  {
    std::lock_guard lock(_mutex);
    return _free.size();
  }

  /// Blocks of one window.
  [[nodiscard]] std::size_t window_blocks() const noexcept { return _window_blocks; }

  [[nodiscard]] rx_context& context() noexcept { return *_rx; }
  [[nodiscard]] copy_engine& copies() noexcept { return *_copies; }

 private:
  struct read_state {
    std::shared_ptr<managed_read_operation> operation;
    managed_read request;
    lease_ref lease;
    std::vector<range> needed;  ///< the destinations' ranges, merged: what is read
    std::size_t next_range{0};  ///< layout cursor into @c needed
    std::size_t next_offset{0};
    std::size_t in_flight{0};  ///< windows reading or copying
    managed_read_result result;
    bool completed{false};

    [[nodiscard]] bool laid_out() const noexcept { return next_range >= needed.size(); }
  };

  struct launch {
    std::shared_ptr<read_state> state;
    backed_window window;
    backed_window::layout layout;
    bool extra{false};
  };

  managed_reader(std::shared_ptr<rx_context> rx,
                 std::shared_ptr<copy_engine> copies,
                 std::shared_ptr<storage_pool> staging,
                 managed_reader_config config)
    : _rx(std::move(rx)), _copies(std::move(copies)), _staging(std::move(staging)), _config(config)
  {
    if (_rx == nullptr || _copies == nullptr || _staging == nullptr) {
      throw std::invalid_argument("managed_reader needs a context, a copy engine and staging");
    }
    auto const block = _staging->block_bytes();
    if (block == 0) { throw std::invalid_argument("managed_reader: staging has no block size"); }
    auto bytes = std::max<std::size_t>(_config.window_bytes, 1);
    if (_config.copies == copy_mode::immediate) {
      auto const target = _rx->capabilities().target_op_bytes;
      if (target != 0) { bytes = std::min(bytes, target); }
    }
    _window_blocks        = 1 + (bytes - 1) / block;
    auto const alignment  = _rx->capabilities().alignment;
    _alignment            = alignment > 1 && block % alignment == 0 ? alignment : 1;
    _config.floor_windows = std::max<std::size_t>(_config.floor_windows, 1);
    _config.max_windows   = std::max(_config.max_windows, _config.floor_windows);
  }

  [[nodiscard]] static std::exception_ptr closed_error()
  {
    return make_exec_error(io_exec_errc::shutdown, "managed_reader was closed");
  }

  [[nodiscard]] static managed_read_result closed_result()
  {
    managed_read_result result;
    result.error = closed_error();
    return result;
  }

  /// Take the floor now, while the arena has room, so pressure later cannot shorten reads.
  void back_floor()
  {
    for (std::size_t i = 0; i < _config.floor_windows; ++i) {
      auto blocks = _staging->checkout(_window_blocks);
      if (blocks.empty()) {
        if (i == 0) {
          throw std::runtime_error("managed_reader: staging cannot back a single block");
        }
        break;
      }
      // A first window shorter than asked is still a window; reads advance in smaller steps.
      _free.emplace_back(std::move(blocks));
      ++_total_windows;
    }
    _floor = _total_windows;
  }

  /// The destinations' file ranges, sorted and merged where they touch or overlap.
  [[nodiscard]] static std::vector<range> merge_ranges(
    std::vector<logical_destination> const& destinations)
  {
    std::vector<range> ranges;
    ranges.reserve(destinations.size());
    for (auto const& destination : destinations) {
      if (!destination.file.empty()) { ranges.push_back(destination.file); }
    }
    std::sort(ranges.begin(), ranges.end(), [](range const& lhs, range const& rhs) {
      return lhs.offset < rhs.offset;
    });
    std::vector<range> merged;
    merged.reserve(ranges.size());
    for (auto const& next : ranges) {
      if (!merged.empty() && next.offset <= merged.back().end()) {
        auto const end     = std::max(merged.back().end(), next.end());
        merged.back().size = end - merged.back().offset;
      } else {
        merged.push_back(next);
      }
    }
    return merged;
  }

  /// A window to read into, or an empty one.  Blocks that came back short of a whole window go
  /// to @p discard, for the caller to drop once it released @c _mutex (returning a block
  /// notifies waiters, which must not run under our lock).  Caller holds @c _mutex.
  [[nodiscard]] backed_window take_window_locked(bool& extra, std::vector<owned_span>& discard)
  {
    extra = false;
    if (!_free.empty()) {
      auto window = std::move(_free.back());
      _free.pop_back();
      return window;
    }
    if (_total_windows >= _config.max_windows) { return {}; }
    // Overlap is optional: only a whole extra window is worth taking.
    auto blocks = _staging->checkout(_window_blocks);
    if (blocks.size() < _window_blocks) {
      for (auto& block : blocks) {
        discard.push_back(std::move(block));
      }
      return {};
    }
    ++_total_windows;
    extra = true;
    return backed_window{std::move(blocks)};
  }

  /// Hand windows to waiting reads, oldest first, and start what was handed out.
  void pump()
  {
    {
      std::lock_guard lock(_mutex);
      if (_pumping) {
        _pump_again = true;
        return;
      }
      _pumping     = true;
      _pump_thread = std::this_thread::get_id();
    }
    for (;;) {
      std::vector<launch> launches;
      std::vector<std::shared_ptr<read_state>> finished;
      std::vector<owned_span> discard;  // destroyed after the lock is released
      {
        std::lock_guard lock(_mutex);
        while (!_waiting.empty()) {
          auto& state = _waiting.front();
          if (state->laid_out() || state->result.error != nullptr) {
            if (state->in_flight == 0 && !state->completed) {
              state->completed = true;
              finished.push_back(state);
            }
            _waiting.pop_front();
            continue;
          }
          bool extra  = false;
          auto window = take_window_locked(extra, discard);
          if (window.empty()) { break; }
          launch next;
          next.layout        = _alignment > 1
                                 ? window.lay_out_aligned(state->needed,
                                                   state->next_range,
                                                   state->next_offset,
                                                   _alignment,
                                                   _config.aligned_gap_bytes)
                                 : window.lay_out(state->needed, state->next_range, state->next_offset);
          next.window        = std::move(window);
          next.extra         = extra;
          next.state         = state;
          state->next_range  = next.layout.next_range;
          state->next_offset = next.layout.next_offset;
          ++state->in_flight;
          ++state->result.windows;
          launches.push_back(std::move(next));
        }
        if (launches.empty() && finished.empty()) {
          if (!_pump_again) {
            _pumping     = false;
            _pump_thread = std::thread::id{};
            _pump_idle.notify_all();
            return;
          }
          _pump_again = false;
          continue;
        }
      }
      discard.clear();
      for (auto& state : finished) {
        complete(*state);
      }
      for (auto& next : launches) {
        start(std::move(next));
      }
    }
  }

  void start(launch next)
  {
    auto state  = next.state;
    auto window = std::make_shared<backed_window>(std::move(next.window));
    auto self   = shared_from_this();
    rx_request request;
    request.object          = state->request.object;
    request.extents         = std::move(next.layout.extents);
    request.target_op_bytes = state->request.target_op_bytes;
    std::shared_ptr<rx_operation> submitted;
    try {
      submitted = state->lease.valid()
                    ? _rx->submit(state->lease, std::move(request))
                    : _rx->submit_unleased(std::move(request), state->request.traffic);
    } catch (...) {
      window_done(state, std::move(*window), 0, std::current_exception());
      return;
    }
    submitted->on_complete(
      [self, state, window](staged_result const& staged) { self->on_read(state, window, staged); });
  }

  /// The window's read is over and its execution units are back: queue the copies.
  void on_read(std::shared_ptr<read_state> const& state,
               std::shared_ptr<backed_window> const& window,
               staged_result const& staged)
  {
    {
      std::lock_guard lock(_mutex);
      state->result.physical_ops += staged.physical_ops;
      state->result.physical_bytes += staged.physical_bytes;
    }
    if (!staged.ok()) {
      window_done(state, std::move(*window), 0, staged.error);
      return;
    }
    std::shared_ptr<copy_operation> copy;
    try {
      copy_request request;
      request.plan = plan_copies(staged.extents, state->request.destinations);
      // Bytes of the destinations this window does not hold belong to another window.
      request.plan.uncovered.clear();
      request.kind   = state->request.kind;
      request.stream = state->request.stream;
      request.device = state->request.device;
      request.sources.reserve(staged.extents.size());
      for (auto const& extent : staged.extents) {
        request.sources.push_back(extent.storage);
      }
      auto& engine = state->request.kind == copy_kind::host_to_host ? _host_copies : *_copies;
      copy         = engine.submit(std::move(request));
    } catch (...) {
      window_done(state, std::move(*window), 0, std::current_exception());
      return;
    }
    auto self = shared_from_this();
    copy->on_complete([self, state, window](copy_result const& copied) {
      self->window_done(state, std::move(*window), copied.bytes, copied.error);
    });
  }

  /// A window drained (its copy retired) or failed: free it and move the read on.
  void window_done(std::shared_ptr<read_state> const& state,
                   backed_window window,
                   std::size_t bytes,
                   std::exception_ptr error)
  {
    bool finished = false;
    backed_window dropped;  // destroyed after the lock is released: returning blocks notifies
    {
      std::lock_guard lock(_mutex);
      state->result.bytes += bytes;
      if (error != nullptr && state->result.error == nullptr) { state->result.error = error; }
      --state->in_flight;
      // The read settles once nothing of it is on the transport or in a copy: after a failure
      // its siblings still drain first.
      bool const over = state->laid_out() || state->result.error != nullptr;
      if (over && state->in_flight == 0 && !state->completed) {
        state->completed = true;
        finished         = true;
        auto const it    = std::find(_waiting.begin(), _waiting.end(), state);
        if (it != _waiting.end()) { _waiting.erase(it); }
      }
      if (_total_windows > _floor && _waiting.empty()) {
        --_total_windows;  // an extra window nobody waits for goes back to the pool
        dropped = std::move(window);
      } else {
        _free.push_back(std::move(window));
      }
    }
    dropped = backed_window{};
    if (finished) { complete(*state); }
    pump();
  }

  static void complete(read_state& state)
  {
    try {
      state.operation->complete(std::move(state.result));
    } catch (...) {  // a consumer's callback failed; the result itself was delivered
    }
  }

  std::shared_ptr<rx_context> _rx;
  std::shared_ptr<copy_engine> _copies;
  std::shared_ptr<storage_pool> _staging;
  host_copy_engine _host_copies;
  managed_reader_config _config;
  std::size_t _window_blocks{0};
  std::size_t _alignment{1};  ///< above 1: windows are laid out block-aligned

  mutable std::mutex _mutex;
  std::vector<backed_window> _free;
  std::deque<std::shared_ptr<read_state>> _waiting;
  std::size_t _total_windows{0};
  std::size_t _floor{0};
  bool _pumping{false};
  bool _pump_again{false};
  bool _closed{false};
  std::thread::id _pump_thread;  ///< the thread inside @c pump(), while @c _pumping
  std::condition_variable _pump_idle;
};

}  // namespace cucascade::io
