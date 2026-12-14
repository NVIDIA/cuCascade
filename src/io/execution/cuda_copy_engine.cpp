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

#include "io/execution/cuda_copy_engine.hpp"

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/execution/types.hpp>
#include <cucascade/log/logging.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io {

namespace detail {

cudaError_t enqueue_copy_plan(copy_plan const& plan, cudaStream_t stream)
{
  cucascade::cuda::device_copy_batch batch;
  batch.reserve(plan.segments.size());
  for (auto const& segment : plan.segments) {
    batch.add(segment.dst, segment.src, segment.size);
  }
  return batch.enqueue(::cuda::stream_ref{stream});
}

cudaError_t create_copy_event(cudaEvent_t* event)
{
  return cudaEventCreateWithFlags(event, cudaEventDisableTiming);
}

}  // namespace detail

namespace {

using clock_type = std::chrono::steady_clock;

/// Events kept pooled per device at most, whatever the options ask for.
constexpr std::size_t max_pooled_events = std::size_t{1} << 16;

[[nodiscard]] std::string describe(cudaError_t status, char const* what)
{
  return std::string{"cuda_copy_engine: "} + what + ": " + cudaGetErrorName(status) + " " +
         cudaGetErrorString(status);
}

[[nodiscard]] std::exception_ptr cuda_failure(cudaError_t status, char const* what) noexcept
{
  try {
    return std::make_exception_ptr(cucascade::cuda_status_error(status, describe(status, what)));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] std::exception_ptr shutdown_failure() noexcept
{
  try {
    return std::make_exception_ptr(
      std::system_error(make_error_code(io_exec_errc::shutdown),
                        "cuda_copy_engine: destroyed with the copy still in flight"));
  } catch (...) {
    return std::current_exception();
  }
}

/// Makes devices current for a run of CUDA calls and puts the caller's device back at the end.
class device_cursor {
 public:
  explicit device_cursor(detail::copy_cuda_api const& api) noexcept : _api(api) {}
  ~device_cursor() { restore(); }
  device_cursor(device_cursor const&)            = delete;
  device_cursor& operator=(device_cursor const&) = delete;

  /// The device current on this thread.
  [[nodiscard]] cudaError_t current(int& device) noexcept
  {
    if (!_known) {
      auto const status = _api.get_device(&_original);
      if (status != cudaSuccess) { return status; }
      _known   = true;
      _current = _original;
    }
    device = _current;
    return cudaSuccess;
  }

  /// Make @p device current.
  [[nodiscard]] cudaError_t enter(int device) noexcept
  {
    int now = -1;
    if (auto const status = current(now); status != cudaSuccess) { return status; }
    if (now == device) { return cudaSuccess; }
    auto const status = _api.set_device(device);
    if (status == cudaSuccess) { _current = device; }
    return status;
  }

  void restore() noexcept
  {
    if (_known && _current != _original) {
      std::ignore = _api.set_device(_original);
      _current    = _original;
    }
  }

 private:
  detail::copy_cuda_api const& _api;
  int _original{-1};
  int _current{-1};
  bool _known{false};
};

/// One submitted request whose copies are queued on its stream.
struct copy_job {
  std::shared_ptr<copy_operation> operation;
  /// Heap-held so that a quarantine can let go of them without freeing and without allocating.
  std::unique_ptr<std::vector<owned_span>> sources;
  cudaEvent_t done{nullptr};
  cudaStream_t stream{nullptr};
  int device{-1};
  std::size_t bytes{0};
  cudaError_t failure{cudaSuccess};  ///< why the destinations are unusable, when they are
  bool by_stream{false};             ///< the event cannot tell: the stream is asked
  bool undecided{false};             ///< neither could tell at the last sweep
  bool quarantine{false};            ///< failed without proof that the DMA stopped
  bool abandoned{false};             ///< still in flight when the engine was destroyed
  clock_type::time_point undecided_since{};
};

/**
 * @brief The state of the engine, shared with its completion thread.
 *
 * Kept apart from the engine object because the last reference to the engine can be dropped by a
 * completion callback, that is on the completion thread itself: the thread then outlives the
 * engine by the rest of its drain, on this state.
 */
class copy_core {
 public:
  copy_core(cuda_copy_options options, detail::copy_cuda_api api) noexcept
    : _options(options), _api(api)
  {
    _options.poll_interval = std::max(_options.poll_interval, std::chrono::microseconds{1});
    _options.max_pending   = std::min(_options.max_pending, max_pooled_events);
  }

  copy_core(copy_core const&)            = delete;
  copy_core& operator=(copy_core const&) = delete;

  ~copy_core()
  {
    // Nothing is in flight here: drain() retired or quarantined it.
    device_cursor devices(_api);
    for (auto& [device, pool] : _events) {
      if (pool.empty()) { continue; }
      if (devices.enter(device) != cudaSuccess) {
        std::ignore = _api.clear_error();
        continue;
      }
      for (auto const event : pool) {
        std::ignore = _api.event_destroy(event);
      }
    }
  }

  [[nodiscard]] std::shared_ptr<copy_operation> submit(copy_request request)
  {
    auto operation = std::make_shared<copy_operation>();
    bool empty     = true;
    for (auto const& segment : request.plan.segments) {
      if (segment.size == 0) { continue; }
      if (segment.src == nullptr || segment.dst == nullptr) {
        throw std::system_error(make_error_code(io_exec_errc::invalid_request),
                                "cuda_copy_engine: a copy segment has no address");
      }
      empty = false;
    }
    if (empty) {
      request.sources.clear();
      operation->complete(copy_result{0, nullptr});
      return operation;
    }
    if (request.kind == copy_kind::host_to_host) {
      for (auto const& segment : request.plan.segments) {
        if (segment.size != 0) { std::memcpy(segment.dst, segment.src, segment.size); }
      }
      auto const bytes = request.plan.bytes;
      request.sources.clear();
      operation->complete(copy_result{bytes, nullptr});
      return operation;
    }
    CUCASCADE_FUNC_RANGE();

    // Everything the retirement needs exists before the first copy is queued: the list node is
    // spliced, never copied, and the event's way back to its pool is reserved.
    std::list<copy_job> staged;
    auto& job     = staged.emplace_back();
    job.operation = operation;
    job.sources   = std::make_unique<std::vector<owned_span>>(std::move(request.sources));
    job.bytes     = request.plan.bytes;
    job.stream =
      request.stream == nullptr ? cudaStreamLegacy : static_cast<cudaStream_t>(request.stream);

    device_cursor devices(_api);
    job.device  = request.device;
    auto status = job.device < 0 ? devices.current(job.device) : devices.enter(job.device);
    if (status != cudaSuccess) {
      std::ignore = _api.clear_error();
      throw cucascade::cuda_status_error(status,
                                         describe(status, "cannot select the device of a copy"));
    }
    job.done = take_event(job.device);
    try {
      status = _api.enqueue(request.plan, job.stream);
    } catch (...) {
      give_event(job.device, job.done);  // preparing the batch failed: nothing is queued
      throw;
    }
    if (status != cudaSuccess) {
      // Part of the batch may be queued.  The sources stay alive until the stream has passed
      // this point, and the operation settles with the error then.
      std::ignore = _api.clear_error();
      job.failure = status;
    }
    auto const recorded = _api.event_record(job.done, job.stream);
    if (recorded != cudaSuccess) {
      std::ignore = _api.clear_error();
      if (job.failure == cudaSuccess) { job.failure = recorded; }
      job.by_stream = true;
    }
    devices.restore();

    _pending.fetch_add(1, std::memory_order_acq_rel);
    {
      std::lock_guard lock(_mutex);
      _incoming.splice(_incoming.end(), staged);
    }
    _wake.notify_one();
    return operation;
  }

  /// Retire the copies that finished.  One sweeper at a time; a second caller finds nothing.
  std::size_t sweep() noexcept
  {
    if (_sweeping.exchange(true, std::memory_order_acquire)) { return 0; }
    std::list<copy_job> finished;
    {
      std::lock_guard lock(_mutex);
      _active.splice(_active.end(), _incoming);
    }
    {
      device_cursor devices(_api);
      for (auto it = _active.begin(); it != _active.end();) {
        auto const at = it++;
        if (!settled(*at, devices)) { continue; }
        if (at->by_stream || at->failure != cudaSuccess) {
          // The event is not known good: it does not go back to the pool.
          std::ignore = _api.event_destroy(at->done);
          std::ignore = _api.clear_error();
        } else {
          give_event(at->device, at->done);
        }
        at->done = nullptr;
        finished.splice(finished.end(), _active, at);
      }
    }
    _sweeping.store(false, std::memory_order_release);
    // Outside every lock: releasing storage and completing an operation both run callbacks.
    for (auto& job : finished) {
      finish(job);
    }
    return finished.size();
  }

  /// The completion thread.
  void run() noexcept
  {
    std::ignore = cucascade::exec::thread_util::set_current_thread_name("cucs-copy");
    auto pause  = _options.poll_interval;
    for (;;) {
      {
        std::unique_lock lock(_mutex);
        _wake.wait(lock,
                   [&] { return _stopping || _pending.load(std::memory_order_acquire) != 0; });
        if (_stopping) { break; }
      }
      if (sweep() != 0) {
        pause = _options.poll_interval;
        continue;
      }
      if (_pending.load(std::memory_order_acquire) == 0) { continue; }
      std::unique_lock lock(_mutex);
      if (_wake.wait_for(lock, pause, [&] { return _stopping; })) { break; }
      pause = std::min(pause * 2, _options.poll_interval * 8);
    }
    drain();
  }

  void stop() noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _stopping = true;
    }
    _wake.notify_all();
  }

  /// Teardown: wait for what is in flight, then give up on the rest without freeing it.
  void drain() noexcept
  {
    auto const deadline = clock_type::now() + _options.shutdown_timeout;
    while (_pending.load(std::memory_order_acquire) != 0 && clock_type::now() < deadline) {
      if (sweep() == 0) { std::this_thread::sleep_for(_options.poll_interval * 8); }
    }
    if (_pending.load(std::memory_order_acquire) == 0) { return; }
    while (_sweeping.exchange(true, std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::list<copy_job> abandoned;
    {
      std::lock_guard lock(_mutex);
      abandoned.splice(abandoned.end(), _active);
      abandoned.splice(abandoned.end(), _incoming);
    }
    _sweeping.store(false, std::memory_order_release);
    for (auto& job : abandoned) {
      job.quarantine = true;
      job.abandoned  = true;
      finish(job);  // its event stays recorded and is left alone
    }
  }

  [[nodiscard]] std::size_t pending() const noexcept
  {
    return _pending.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::size_t quarantined() const noexcept
  {
    return _quarantined.load(std::memory_order_acquire);
  }

 private:
  /// A completion event for @p device, which is current.  @throws if none can be created.
  [[nodiscard]] cudaEvent_t take_event(int device)
  {
    {
      std::lock_guard lock(_mutex);
      auto& pool = _events[device];
      // Room for events to come back at retirement without allocating there.
      if (pool.capacity() < _options.max_pending) { pool.reserve(_options.max_pending); }
      if (!pool.empty()) {
        auto const event = pool.back();
        pool.pop_back();
        return event;
      }
    }
    cudaEvent_t event = nullptr;
    auto const status = _api.event_create(&event);
    if (status != cudaSuccess) {
      std::ignore = _api.clear_error();
      throw cucascade::cuda_status_error(status,
                                         describe(status, "cannot create a completion event"));
    }
    return event;
  }

  /// Pool @p event, or destroy it when the pool is full.  The device is current.
  void give_event(int device, cudaEvent_t event) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      auto const it = _events.find(device);
      if (it != _events.end() && it->second.size() < it->second.capacity()) {
        it->second.push_back(event);
        return;
      }
    }
    std::ignore = _api.event_destroy(event);
  }

  /// Whether @p job is over, with @c failure and @c quarantine saying how.
  [[nodiscard]] bool settled(copy_job& job, device_cursor& devices) noexcept
  {
    auto status = devices.enter(job.device);
    if (status == cudaSuccess) {
      status = cudaErrorNotReady;
      if (!job.by_stream) {
        status = _api.event_query(job.done);
        // An event query also reports errors of earlier asynchronous work, so an error says
        // neither that the copies are done nor that they failed: their stream is asked instead.
        if (status != cudaSuccess && status != cudaErrorNotReady) {
          std::ignore   = _api.clear_error();
          job.by_stream = true;
        }
      }
      if (job.by_stream) { status = _api.stream_query(job.stream); }
    }
    if (status == cudaSuccess) { return true; }
    if (status == cudaErrorNotReady) {
      job.undecided = false;
      return false;
    }
    std::ignore = _api.clear_error();
    if (cucascade::terminal_cuda_status(status)) {
      // The GPU's context is out of service: nothing queued there runs any more.
      job.failure = status;
      return true;
    }
    // Not shown done, and the context is not shown out of service: the copies may still read the
    // sources and write the destinations.  Keep watching, up to the limit.
    auto const now = clock_type::now();
    if (!job.undecided) {
      job.undecided       = true;
      job.undecided_since = now;
    }
    if (_options.undecided_timeout.count() <= 0 ||
        now - job.undecided_since < _options.undecided_timeout) {
      return false;
    }
    job.failure    = status;
    job.quarantine = true;
    return true;
  }

  /// Release (or set aside) the sources of @p job, then complete its operation.
  void finish(copy_job& job) noexcept
  {
    copy_result result;
    if (job.quarantine) {
      // A DMA may still read these: they are never freed and never go back to their pool.
      std::ignore = job.sources.release();
      _quarantined.fetch_add(1, std::memory_order_acq_rel);
      try {
        CUCASCADE_LOG_ERROR(
          "cuda_copy_engine: quarantined the sources of a {}-byte copy on device {}: {}",
          job.bytes,
          job.device,
          job.abandoned ? "engine destroyed with the copy in flight"
                        : cudaGetErrorName(job.failure));
      } catch (...) {
      }
    } else {
      job.sources.reset();  // before the completion, which may want the storage back
    }
    if (job.abandoned) {
      result.error = shutdown_failure();
    } else if (job.failure != cudaSuccess) {
      result.error = cuda_failure(job.failure,
                                  job.quarantine ? "the state of a copy cannot be established"
                                                 : "copy to its destinations failed");
    } else {
      result.bytes = job.bytes;
    }
    _pending.fetch_sub(1, std::memory_order_acq_rel);
    try {
      job.operation->complete(std::move(result));
    } catch (...) {  // a consumer's callback failed; the result itself was delivered
    }
  }

  cuda_copy_options _options;
  detail::copy_cuda_api _api;

  mutable std::mutex _mutex;
  std::condition_variable _wake;
  std::list<copy_job> _incoming;                    ///< submitted, not seen by a sweep yet
  std::map<int, std::vector<cudaEvent_t>> _events;  ///< idle completion events per device
  bool _stopping{false};

  std::list<copy_job> _active;  ///< being watched; touched only by the thread that sweeps
  std::atomic<bool> _sweeping{false};
  std::atomic<std::size_t> _pending{0};
  std::atomic<std::size_t> _quarantined{0};
};

class cuda_copy_engine final : public copy_engine {
 public:
  cuda_copy_engine(cuda_copy_options options, detail::copy_cuda_api api)
    : _core(std::make_shared<copy_core>(options, api))
  {
    if (options.driver) {
      _driver = std::thread([core = _core]() noexcept { core->run(); });
    }
  }

  ~cuda_copy_engine() override
  {
    _core->stop();
    if (!_driver.joinable()) {
      _core->drain();
    } else if (_driver.get_id() == std::this_thread::get_id()) {
      // Destroyed from a completion callback: the thread finishes its drain on the shared state.
      _driver.detach();
    } else {
      _driver.join();
    }
  }

  cuda_copy_engine(cuda_copy_engine const&)            = delete;
  cuda_copy_engine& operator=(cuda_copy_engine const&) = delete;

  [[nodiscard]] std::shared_ptr<copy_operation> submit(copy_request request) override
  {
    return _core->submit(std::move(request));
  }

  std::size_t poll() override { return _core->sweep(); }

  [[nodiscard]] std::size_t pending() const noexcept override { return _core->pending(); }

  [[nodiscard]] std::size_t quarantined() const noexcept override { return _core->quarantined(); }

 private:
  std::shared_ptr<copy_core> _core;
  std::thread _driver;
};

}  // namespace

namespace detail {

std::shared_ptr<copy_engine> make_cuda_copy_engine(cuda_copy_options options, copy_cuda_api api)
{
  return std::make_shared<cuda_copy_engine>(options, api);
}

}  // namespace detail

std::shared_ptr<copy_engine> make_cuda_copy_engine(cuda_copy_options options)
{
  return detail::make_cuda_copy_engine(options, detail::copy_cuda_api{});
}

}  // namespace cucascade::io
