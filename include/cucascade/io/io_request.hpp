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

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/types.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime.h>

#include <sys/uio.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io {

/**
 * @brief Fan-in shared by every physical operation derived from one logical read.
 *
 * The initial task count is one credit per prepared slice. Before a reactor
 * expands a slice into N physical operations it adds N-1 credits, then every
 * success, failure, or cancellation settles exactly one credit. The first
 * error stops further dispatch immediately, but the future is not fulfilled
 * until all already-published operations have drained.
 *
 * A successful future resolves with @c bytes_requested, the bytes of the
 * slices as clamped to EOF at dispatch, so a reactor reports a slice as
 * successful only once every one of those bytes was delivered: a transfer that
 * comes up short of them (the file shrank after it was opened) settles its
 * credit with an error, never with success.
 */
class grouped_coordinator final {
 public:
  using error_type = std::variant<std::exception_ptr, cudaError_t, std::error_code>;

  grouped_coordinator(std::size_t bytes_requested, std::size_t initial_tasks)
    : _bytes_requested(bytes_requested), _tasks_remaining(initial_tasks)
  {
  }

  grouped_coordinator(grouped_coordinator const&)            = delete;
  grouped_coordinator& operator=(grouped_coordinator const&) = delete;

  [[nodiscard]] bool should_continue() const noexcept
  {
    return _continue.load(std::memory_order_acquire);
  }

  [[nodiscard]] bool has_error() const noexcept { return !should_continue(); }

  [[nodiscard]] std::size_t bytes_requested() const noexcept { return _bytes_requested; }

  [[nodiscard]] std::size_t tasks_remaining() const noexcept
  {
    return _tasks_remaining.load(std::memory_order_acquire);
  }

  /**
   * @brief Add credits for a slice expansion.
   *
   * This must happen before any derived operation can become visible to a
   * worker. The original slice credit keeps the count non-zero while it is
   * being expanded.
   */
  void add_tasks(std::size_t count) noexcept
  {
    if (count == 0) return;

    auto current = _tasks_remaining.load(std::memory_order_acquire);
    while (current != 0) {
      assert(current <= std::numeric_limits<std::size_t>::max() - count);
      if (_tasks_remaining.compare_exchange_weak(
            current, current + count, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return;
      }
    }
    assert(false && "cannot expand a completed grouped I/O request");
  }

  void on_complete() noexcept { settle_one(); }

  /// The request resolves with the first error reported -- unless a later one is a CUDA failure
  /// that put the device's context out of service (see terminal_cuda_status), which replaces an
  /// ordinary first error: it is the one a caller must not miss.
  void report_error(error_type const& error,
                    std::source_location loc = std::source_location::current()) noexcept
  {
    bool expected    = true;
    bool const first = _continue.compare_exchange_strong(
      expected, false, std::memory_order_acq_rel, std::memory_order_acquire);
    bool const terminal = is_terminal(error);
    if (first || terminal) {
      std::exception_ptr converted;
      try {
        converted = to_exception_ptr(error, loc);
        if (converted == nullptr) {
          converted = std::make_exception_ptr(std::runtime_error("unknown I/O error"));
        }
      } catch (...) {
        converted = std::current_exception();
      }

      std::lock_guard lock(_state_mutex);
      if (_first_exception == nullptr || (terminal && !_first_terminal)) {
        _first_exception = std::move(converted);
        _first_terminal  = terminal;
      }
    }
    settle_one();
  }
  [[nodiscard]] exec::semi_future<std::size_t> get_future()
  {
    exec::semi_future<std::size_t> future;
    {
      std::lock_guard lock(_state_mutex);
      assert(!_future_taken && "grouped coordinator future may only be retrieved once");
      future        = _promise.get_semi_future();
      _future_taken = true;
    }
    resolve_if_ready();
    return future;
  }

 private:
  /// Whether @p error is a CUDA failure that put the device's context out of service.
  [[nodiscard]] static bool is_terminal(error_type const& error) noexcept
  {
    if (auto const* status = std::get_if<cudaError_t>(&error)) {
      return terminal_cuda_status(*status);
    }
    if (auto const* thrown = std::get_if<std::exception_ptr>(&error); thrown && *thrown) {
      try {
        std::rethrow_exception(*thrown);
      } catch (cuda_status_error const& e) {
        return terminal_cuda_status(e.error_code());
      } catch (...) {
      }
    }
    return false;
  }

  [[nodiscard]] static std::exception_ptr to_exception_ptr(error_type const& error,
                                                           std::source_location loc)
  {
    if (std::holds_alternative<std::exception_ptr>(error)) {
      return std::get<std::exception_ptr>(error);
    }
    if (std::holds_alternative<cudaError_t>(error)) {
      // Typed, so the status survives: a caller tells a fatal (sticky) error apart by it.
      auto const value = std::get<cudaError_t>(error);
      return std::make_exception_ptr(
        cuda_status_error(value,
                          "CUDA error: " + std::string(cudaGetErrorString(value)) + " at " +
                            loc.file_name() + ":" + std::to_string(loc.line())));
    }

    auto const value = std::get<std::error_code>(error);
    return std::make_exception_ptr(std::system_error(
      value, "System error at " + std::string(loc.file_name()) + ":" + std::to_string(loc.line())));
  }

  void settle_one() noexcept
  {
    auto current = _tasks_remaining.load(std::memory_order_acquire);
    while (current != 0) {
      if (_tasks_remaining.compare_exchange_weak(
            current, current - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        if (current == 1) resolve_if_ready();
        return;
      }
    }
    assert(false && "a grouped I/O task was completed more than once");
  }

  void resolve_if_ready() noexcept
  {
    std::exception_ptr error;
    {
      std::lock_guard lock(_state_mutex);
      if (_tasks_remaining.load(std::memory_order_acquire) != 0 || !_future_taken || _fulfilled) {
        return;
      }
      _fulfilled = true;
      error      = _first_exception;
    }

    if (error != nullptr) {
      _promise.set_exception(std::move(error));
    } else {
      _promise.set_value(_bytes_requested);
    }
  }

  std::size_t const _bytes_requested;
  std::atomic<std::size_t> _tasks_remaining;
  std::atomic<bool> _continue{true};

  mutable std::mutex _state_mutex;
  std::exception_ptr _first_exception;
  /// Whether @c _first_exception is a terminal CUDA failure (see report_error).
  bool _first_terminal{false};
  bool _future_taken{false};
  bool _fulfilled{false};
  exec::promise<std::size_t> _promise;
};

/**
 * @brief A queue entry containing logical slices and their shared fan-in.
 *
 * The object and fragment-pointer arrays are owned for the full asynchronous
 * lifetime. Reactors keep an active request locally and consume its slices in
 * order; they do not explode the group into queue entries before slot capacity
 * is known.
 */
class grouped_io_request final {
 public:
  static std::unique_ptr<grouped_io_request> create(
    std::shared_ptr<const io_object> object,
    std::vector<prepared_io_slice> slices,
    std::shared_ptr<grouped_coordinator> coordinator)
  {
    if (object == nullptr || coordinator == nullptr) {
      throw std::invalid_argument("grouped_io_request requires an object and coordinator");
    }
    return std::unique_ptr<grouped_io_request>(
      new grouped_io_request(std::move(object), std::move(slices), std::move(coordinator)));
  }

  static std::unique_ptr<grouped_io_request> create(std::shared_ptr<const io_object> object,
                                                    std::vector<prepared_io_slice> slices)
  {
    std::size_t bytes = 0;
    for (auto const& slice : slices) {
      if (slice.size() > std::numeric_limits<std::size_t>::max() - bytes) {
        throw std::overflow_error("grouped I/O byte count overflow");
      }
      bytes += slice.size();
    }
    auto coordinator = std::make_shared<grouped_coordinator>(bytes, slices.size());
    return create(std::move(object), std::move(slices), std::move(coordinator));
  }

  [[nodiscard]] bool empty() const noexcept { return _next == slices.size(); }

  [[nodiscard]] std::size_t remaining_slices() const noexcept { return slices.size() - _next; }

  [[nodiscard]] std::size_t remaining_bytes() const noexcept
  {
    std::size_t bytes = 0;
    for (std::size_t i = _next; i < slices.size(); ++i) {
      bytes += slices[i].size();
    }
    return bytes;
  }

  [[nodiscard]] prepared_io_slice& front() noexcept
  {
    assert(!empty());
    return slices[_next];
  }

  [[nodiscard]] prepared_io_slice take_front() noexcept
  {
    assert(!empty());
    return std::move(slices[_next++]);
  }

  void cancel_remaining(grouped_coordinator::error_type const& error) noexcept
  {
    while (!empty()) {
      auto slice = take_front();
      if (slice.on_complete != nullptr) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
      coordinator->report_error(error);
    }
  }

  /// True until the first slice has been taken (expanded) by a reactor.
  [[nodiscard]] bool not_started() const noexcept { return _next == 0; }

  /// Reject a misrouted group before any GPU work or completion callback is published.
  [[nodiscard]] bool targets_device(int device) const noexcept
  {
    return std::ranges::all_of(slices, [device](auto const& slice) {
      return !slice.has_device_request() || (device >= 0 && slice.d_buffer.device_id == device);
    });
  }

  std::shared_ptr<const io_object> obj;
  std::vector<prepared_io_slice> slices;
  std::shared_ptr<grouped_coordinator> coordinator;
  /// Queue this request waits in; never @c automatic once a templated_ioctx has
  /// dispatched it (it resolves that before enqueueing).
  io_priority priority{io_priority::high};
  /// Stamped by the reactor at enqueue; diagnostic (queue-delay gauge) only.
  std::chrono::steady_clock::time_point enqueued_at{};

 private:
  grouped_io_request(std::shared_ptr<const io_object> object,
                     std::vector<prepared_io_slice> request_slices,
                     std::shared_ptr<grouped_coordinator> group)
    : obj(std::move(object)), slices(std::move(request_slices)), coordinator(std::move(group))
  {
    if (!slices.empty()) {
      priority = resolve_priority(slices.front().hint.priority, io_priority::high);
    }
  }

  std::size_t _next{0};
};

struct device_cpy_request {
  range req_rng;
  device_buffer d_buffer;
  int device_id{-1};
  /// Scattered destinations of the slice (@c prepared_io_slice::d_parts), or null when every
  /// byte of @c req_rng lands at @c d_buffer.data.
  std::shared_ptr<std::vector<device_part> const> parts{};

  /**
   * @brief Copy the logical request window out of physical I/O buffers.
   *
   * @p host_buf represents all bytes in @p io_rng in order. Aligned physical
   * over-read is skipped, fragmented sources are batched, and the optional
   * event is recorded after the final copy on the destination stream.
   */
  [[nodiscard]] cudaError_t copy_async(range io_rng,
                                       std::span<iovec const> host_buf,
                                       cudaEvent_t event = nullptr) const noexcept
  {
    try {
      int target_device = device_id >= 0 ? device_id : d_buffer.device_id;
      if (target_device < 0) {
        auto const status = cudaGetDevice(&target_device);
        if (status != cudaSuccess) return status;
      }
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{target_device}};
      return copy_on_current_device(io_rng, host_buf, event);
    } catch (...) {
      return cudaErrorUnknown;
    }
  }

  /// Copy with the owning device already current on this worker.
  [[nodiscard]] cudaError_t copy_on_current_device(range io_rng,
                                                   std::span<iovec const> host_buf,
                                                   cudaEvent_t event = nullptr) const noexcept
  {
    try {
      if (d_buffer.data == nullptr) return cudaErrorInvalidValue;
      if (parts != nullptr) return copy_parts_on_current_device(io_rng, host_buf, event);

      auto const copy_rng = intersect(req_rng, io_rng);
      if (copy_rng.empty()) return req_rng.empty() ? cudaSuccess : cudaErrorInvalidValue;

      std::size_t skip      = copy_rng.offset - io_rng.offset;
      std::size_t copied    = 0;
      auto* device_dst      = d_buffer.data + (copy_rng.offset - req_rng.offset);
      std::size_t remaining = copy_rng.size;

      cucascade::cuda::device_copy_batch batch;
      batch.reserve(host_buf.size());
      for (auto const& entry : host_buf) {
        auto const length = entry.iov_len;
        if (skip >= length) {
          skip -= length;
          continue;
        }

        auto const available = length - skip;
        auto const bytes     = std::min(available, remaining);
        auto const* source   = static_cast<std::uint8_t const*>(entry.iov_base) + skip;
        batch.add(device_dst + copied, source, bytes);
        copied += bytes;
        remaining -= bytes;
        skip = 0;
        if (remaining == 0) break;
      }

      if (remaining != 0) return cudaErrorInvalidValue;
      auto const copy_status = batch.enqueue(d_buffer.stream);
      if (copy_status != cudaSuccess) return copy_status;
      return event == nullptr ? cudaSuccess : cudaEventRecord(event, d_buffer.stream.get());
    } catch (...) {
      return cudaErrorUnknown;
    }
  }

  /**
   * @brief The scattered form of @ref copy_on_current_device.
   *
   * Copies the bytes of @p io_rng each part names to that part's destination, all in one
   * batch.  The parts are sorted by offset, so the source cursor only moves forward.  A
   * physical range no part touches (bridged bytes only) copies nothing and still records the
   * event.
   */
  [[nodiscard]] cudaError_t copy_parts_on_current_device(range io_rng,
                                                         std::span<iovec const> host_buf,
                                                         cudaEvent_t event) const
  {
    cucascade::cuda::device_copy_batch batch;
    batch.reserve(host_buf.size() + parts->size());
    std::size_t entry      = 0;              // current iovec
    std::size_t entry_base = io_rng.offset;  // file offset of its first byte
    for (auto const& part : *parts) {
      if (part.rng.offset >= io_rng.end()) break;
      auto const copy_rng = intersect(part.rng, io_rng);
      if (copy_rng.empty()) continue;
      while (entry < host_buf.size() && entry_base + host_buf[entry].iov_len <= copy_rng.offset) {
        entry_base += host_buf[entry].iov_len;
        ++entry;
      }
      auto* device_dst      = part.dst + (copy_rng.offset - part.rng.offset);
      std::size_t offset    = copy_rng.offset;
      std::size_t remaining = copy_rng.size;
      // Walk on a copy: the next part may start inside the iovec this one ends in.
      auto at      = entry;
      auto at_base = entry_base;
      while (remaining != 0) {
        if (at >= host_buf.size()) return cudaErrorInvalidValue;
        auto const skip      = offset - at_base;
        auto const available = host_buf[at].iov_len - skip;
        auto const bytes     = std::min(available, remaining);
        batch.add(
          device_dst, static_cast<std::uint8_t const*>(host_buf[at].iov_base) + skip, bytes);
        device_dst += bytes;
        offset += bytes;
        remaining -= bytes;
        if (bytes == available) {
          at_base += host_buf[at].iov_len;
          ++at;
        }
      }
    }
    auto const copy_status = batch.enqueue(d_buffer.stream);
    if (copy_status != cudaSuccess) return copy_status;
    return event == nullptr ? cudaSuccess : cudaEventRecord(event, d_buffer.stream.get());
  }

  /**
   * @brief Copy the device source bytes of @p io_rng into host staging (writes).
   *
   * The mirror of @ref copy_async: @p io_rng must lie inside @c req_rng, and
   * @p host_buf receives its bytes in order.  The copies are enqueued on
   * @c d_buffer.stream, so they read the source after all work queued there
   * before this call; the optional @p event is recorded after the last copy.
   */
  [[nodiscard]] cudaError_t copy_to_host_async(range io_rng,
                                               std::span<iovec const> host_buf,
                                               cudaEvent_t event = nullptr) const noexcept
  {
    try {
      int target_device = device_id >= 0 ? device_id : d_buffer.device_id;
      if (target_device < 0) {
        auto const status = cudaGetDevice(&target_device);
        if (status != cudaSuccess) return status;
      }
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{target_device}};
      return copy_to_host_on_current_device(io_rng, host_buf, event);
    } catch (...) {
      return cudaErrorUnknown;
    }
  }

  /// Copy with the owning device already current on this worker.
  [[nodiscard]] cudaError_t copy_to_host_on_current_device(
    range io_rng, std::span<iovec const> host_buf, cudaEvent_t event = nullptr) const noexcept
  {
    try {
      if (d_buffer.data == nullptr) return cudaErrorInvalidValue;
      if (io_rng.empty()) return cudaErrorInvalidValue;
      if (io_rng.offset < req_rng.offset || io_rng.end() > req_rng.end()) {
        return cudaErrorInvalidValue;
      }

      auto const* device_src = d_buffer.data + (io_rng.offset - req_rng.offset);
      std::size_t copied     = 0;
      std::size_t remaining  = io_rng.size;

      cucascade::cuda::device_copy_batch batch;
      batch.reserve(host_buf.size());
      for (auto const& entry : host_buf) {
        if (remaining == 0) break;
        auto const bytes = std::min(entry.iov_len, remaining);
        if (bytes == 0) continue;
        batch.add(entry.iov_base, device_src + copied, bytes);
        copied += bytes;
        remaining -= bytes;
      }

      if (remaining != 0) return cudaErrorInvalidValue;
      auto const copy_status = batch.enqueue(d_buffer.stream);
      if (copy_status != cudaSuccess) return copy_status;
      return event == nullptr ? cudaSuccess : cudaEventRecord(event, d_buffer.stream.get());
    } catch (...) {
      return cudaErrorUnknown;
    }
  }
};

/**
 * @brief Validate the write slices of one request.
 *
 * Every slice must be a non-empty write with exactly one non-null source: a
 * contiguous host buffer or a device buffer (never fragmented, never both).
 * Ranges must neither overflow nor exceed the largest @c off_t, and must not
 * overlap each other (any order is accepted).
 *
 * @return Total bytes over all slices.
 * @throws std::invalid_argument when a slice breaks one of the rules above.
 * @throws std::overflow_error when the total byte count overflows.
 */
[[nodiscard]] inline std::size_t validate_write_slices(std::span<prepared_io_slice const> slices)
{
  constexpr auto max_end = static_cast<std::size_t>(std::numeric_limits<off_t>::max());
  std::vector<range> ranges;
  ranges.reserve(slices.size());
  std::size_t total = 0;
  for (auto const& slice : slices) {
    if (!slice.is_write()) throw std::invalid_argument("write request holds a non-write slice");
    if (slice.size() == 0) throw std::invalid_argument("write slice is empty");
    if (slice.is_fragmented()) {
      throw std::invalid_argument("write slice source cannot be a cache buffer");
    }
    bool const host   = slice.is_contiguous();
    bool const device = slice.has_device_request();
    if (host == device) {
      throw std::invalid_argument("write slice needs exactly one host or device source");
    }
    if (host && std::get<std::uint8_t*>(slice.h_buffer.buffer) == nullptr) {
      throw std::invalid_argument("write slice source is null");
    }
    if (slice.size() > max_end || slice.offset() > max_end - slice.size()) {
      throw std::invalid_argument("write slice range exceeds the largest file offset");
    }
    if (slice.size() > std::numeric_limits<std::size_t>::max() - total) {
      throw std::overflow_error("write byte count overflow");
    }
    total += slice.size();
    ranges.push_back(slice.rng);
  }
  std::sort(ranges.begin(), ranges.end(), [](range const& lhs, range const& rhs) {
    return lhs.offset < rhs.offset;
  });
  for (std::size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].offset < ranges[i - 1].end()) {
      throw std::invalid_argument("write slices overlap");
    }
  }
  return total;
}

struct io_op_request;

/**
 * @brief Follows one physical operation to its end (see @c io_op_request::observer).
 *
 * A request's coordinator reports one outcome for the whole request.  An observer is told the
 * outcome of each operation it was attached to, with the error that ended it.
 */
class io_op_observer {
 public:
  io_op_observer()                                 = default;
  io_op_observer(io_op_observer const&)            = delete;
  io_op_observer& operator=(io_op_observer const&) = delete;
  virtual ~io_op_observer()                        = default;

  /**
   * @brief @p op ended: successfully when @p error is null, else with @p error.
   *
   * Runs exactly once per operation, on the thread that completes it (a reactor worker), after
   * the operation's @c on_complete callback and before its coordinator is credited.  Must not
   * throw and must not block on the completing reactor.
   */
  virtual void on_outcome(io_op_request const& op,
                          grouped_coordinator::error_type const* error) noexcept = 0;
};

/**
 * @brief Backend-neutral physical operation produced by a reactor worker.
 *
 * Reactor-specific transfer state may be retained through @ref staging_owner.
 * Every terminal path must call exactly one of finish_success/finish_error;
 * the cache callback runs before the final coordinator decrement.
 *
 * For a write (@c kind == io_op_kind::write) @ref io_rng is the exact file
 * range the operation wrote; @ref finish_success first raises the object's
 * size to its end (@c io_object::note_written), so a reactor reports a write
 * as successful only once every byte of @ref io_rng is in the file.
 *
 * An operation may name an @ref observer: whoever follows operations one by
 * one rather than through the request's coordinator (a write of the I/O
 * execution contract, which reports each extent on its own).
 */
struct io_op_request {
  std::shared_ptr<const io_object> obj;
  io_op_kind kind{io_op_kind::read};
  range io_rng;
  std::vector<iovec> iovecs;
  std::shared_ptr<void> staging_owner;
  std::unique_ptr<device_cpy_request> device_copy;
  std::shared_ptr<grouped_coordinator> coordinator;
  std::shared_ptr<prepared_io_completion> on_complete;
  std::vector<cache::cached_chunk*> completion_chunks;
  /// Told how this operation ended, or null (see @ref io_op_observer).
  std::shared_ptr<io_op_observer> observer;

  void finish_success() noexcept
  {
    if (_terminal.exchange(true, std::memory_order_acq_rel)) return;
    if (kind == io_op_kind::write && obj != nullptr) { obj->note_written(io_rng.end()); }
    if (on_complete != nullptr) { (*on_complete)(completion_chunks, true); }
    if (observer != nullptr) { observer->on_outcome(*this, nullptr); }
    coordinator->on_complete();
  }

  void finish_error(grouped_coordinator::error_type const& error,
                    bool host_data_valid = false) noexcept
  {
    if (_terminal.exchange(true, std::memory_order_acq_rel)) return;
    if (on_complete != nullptr) { (*on_complete)(completion_chunks, host_data_valid); }
    if (observer != nullptr) { observer->on_outcome(*this, &error); }
    coordinator->report_error(error);
  }

  [[nodiscard]] bool terminal() const noexcept { return _terminal.load(std::memory_order_acquire); }

 private:
  std::atomic<bool> _terminal{false};
};

}  // namespace cucascade::io
