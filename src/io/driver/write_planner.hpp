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

#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/concurrent_queue.hpp>
#include <cucascade/io/driver/planner_options.hpp>
#include <cucascade/io/driver/segment.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file write_planner.hpp
 * @brief Writes of device memory to a file through staging: a read planner (device_planner.hpp)
 *        in reverse, shared by the planners of the file writers.
 *
 * A request is cut into chunks.  A chunk takes a lease of staging, has the bytes of the
 * caller's segments copied into it on the caller's stream, and, once those copies have run,
 * has the writer write the staging to the file.  The lease goes back when the write is over,
 * and the request's future is ready with its last write.
 *
 * A chunk is a run of whole 4 KiB blocks of the file, so the file may be open for direct I/O:
 * the bytes of a block that no segment of the request names are written as zeros, and a file
 * whose last block is partly named ends up a whole number of blocks long (its owner cuts it to
 * size).  Blocks the request names nothing of are not written.  Every block is in one chunk
 * only, so one request may name a block in several segments; two requests in flight must not.
 *
 * Like a read planner it has no thread: it runs on its writer's worker, from the reap hook,
 * queues the copies only once the work the caller had on its stream is over, and never waits
 * for a copy: it asks after an event behind them as it passes.
 *
 * The planner (@c derived_t) owns the staging and the writer, and gives the planning:
 *  - `lease_t acquire(std::size_t bytes)`: staging for a chunk, empty when there is none; its
 *    `blocks()` are of `block_size()` bytes each, a multiple of 4 KiB;
 *  - `void shrink(lease_t&, std::size_t bytes)`: what a chunk did not need goes back;
 *  - `void zero(std::byte*, std::size_t, cudaStream_t)`: zeros in staging, at once or queued
 *    on the stream;
 *  - `write(file_t const&, std::span<segment>)`: the writer's future of the staged segments;
 *  - `void after_pass(bool idle)` and `bool poke()`.
 *
 * This header is private to the io library.
 */

namespace cucascade::io::driver::detail {

inline constexpr std::size_t write_alignment = 4096;

template <class derived_t, class file_t, class lease_t>
class write_planner {
 protected:
  explicit write_planner(int device) : _device(device) {}
  ~write_planner() = default;

  write_planner(write_planner const&)            = delete;
  write_planner& operator=(write_planner const&) = delete;

  /// Make @p chunks chunks of @p blocks staging blocks at most, on the planner's GPU, which is
  /// current.  On a throw, destroy() gives back what was made.
  void prepare(std::size_t chunks, std::size_t blocks)
  {
    CUCASCADE_CUDA_TRY(cudaStreamCreate(&_own));  // blocking: the default stream waits for it
    _chunks = std::vector<chunk>(chunks);
    _idle.reserve(chunks);
    _copying.reserve(chunks);
    _writing.reserve(chunks);
    for (auto& c : _chunks) {
      CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&c.copied, cudaEventDisableTiming));
      c.staged.reserve(blocks);
      c.to.reserve(2 * blocks);
      c.from.reserve(2 * blocks);
      c.sizes.reserve(2 * blocks);
      _idle.push_back(&c);
    }
  }

  /// Wait until every request already made is over.
  void finish() noexcept
  {
    for (auto live = _live.load(std::memory_order_acquire); live != 0;
         live      = _live.load(std::memory_order_acquire)) {
      _live.wait(live, std::memory_order_acquire);
    }
  }

  /// Queue a request (see the planners' device_writev_async).
  [[nodiscard]] exec::semi_future<std::size_t> submit(file_t file,
                                                      std::span<segment const> segments,
                                                      cudaStream_t stream,
                                                      std::shared_ptr<void const> keep,
                                                      staging_budget* budget)
  {
    auto request    = std::make_unique<job>();
    request->file   = file;
    request->stream = stream;
    request->keep   = std::move(keep);
    request->budget = budget;
    request->segments.reserve(segments.size());
    for (auto const& seg : segments) {
      if (seg.size == 0) { continue; }
      if (seg.buffer == nullptr) {
        throw std::invalid_argument("write planner: a segment without memory");
      }
      request->segments.push_back(seg);
      request->left += seg.size;
    }
    std::ranges::sort(request->segments, {}, &segment::offset);
    auto result = request->done.get_semi_future();
    if (request->segments.empty()) {
      request->done.set_value(std::size_t{0});
      return result;
    }

    // As a read planner: the copies are queued once the stream is past where it is now.
    if (stream == nullptr || cudaStreamQuery(stream) != cudaSuccess) {
      std::ignore = cudaGetLastError();
      rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
      if (!_gates.try_dequeue(request->gate)) {
        CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&request->gate, cudaEventDisableTiming));
      }
      if (auto const status = cudaEventRecord(request->gate, stream); status != cudaSuccess) {
        recycle(request->gate);
        throw cuda_status_error(status,
                                std::string{"write planner: cannot mark the request's stream: "} +
                                  cudaGetErrorString(status));
      }
    }
    _live.fetch_add(1, std::memory_order_relaxed);
    if (!_inbox.enqueue(request.get())) {
      _live.fetch_sub(1, std::memory_order_relaxed);
      recycle(request->gate);
      throw std::bad_alloc();
    }
    std::ignore = request.release();  // the worker's now
    while (!self().poke()) {          // out of memory: the worker frees some as it drains
      std::this_thread::yield();
    }
    return result;
  }

  static constexpr std::size_t alignment = write_alignment;

  /// One request.
  struct job {
    file_t file{};
    std::vector<segment> segments;  ///< with bytes, in file order
    exec::promise<std::size_t> done;
    job* next{nullptr};         ///< the request made after this one
    cudaStream_t stream{};      ///< where its sources are read
    cudaEvent_t gate{nullptr};  ///< where the caller's stream was, when it had work queued
    std::size_t index{0};       ///< the first segment with bytes no chunk has yet,
    std::size_t planned{0};     ///< and how many of its bytes some chunk has
    std::size_t left{0};        ///< bytes no chunk has yet
    std::size_t inflight{0};    ///< chunks out
    std::size_t bytes{0};       ///< bytes of the chunks made so far
    std::exception_ptr error;   ///< of the first copy or write that failed
    std::shared_ptr<void const> keep;
    staging_budget* budget{nullptr};
  };

  /// One lease of staging: a run of blocks of the file.
  struct chunk {
    job* owner{nullptr};
    lease_t lease;
    std::vector<segment> staged;  ///< what the writer writes: a segment for every staging block
    std::vector<void*> to;        ///< the copies into the staging,
    std::vector<void const*> from;
    std::vector<std::size_t> sizes;
    exec::semi_future<std::span<segment>> write;
    std::size_t held{0};          ///< staging bytes of its lease, counted in its request's budget
    cudaEvent_t copied{nullptr};  ///< recorded behind its copies
  };

  struct ticker {
    write_planner* self;
    bool operator()(std::size_t free_slots) const noexcept { return self->tick(free_slots); }
  };

  [[nodiscard]] static constexpr std::uint64_t down(std::uint64_t at) noexcept
  {
    return at - at % alignment;
  }
  [[nodiscard]] static constexpr std::uint64_t up(std::uint64_t at) noexcept
  {
    return down(at + alignment - 1);
  }

  /// Give back what prepare() made, on the planner's GPU.
  void destroy() noexcept
  {
    for (auto const& c : _chunks) {
      if (c.copied != nullptr) { std::ignore = cudaEventDestroy(c.copied); }
    }
    if (_own != nullptr) { std::ignore = cudaStreamDestroy(_own); }
    cudaEvent_t gate = nullptr;
    while (_gates.try_dequeue(gate)) {
      std::ignore = cudaEventDestroy(gate);
    }
    _chunks.clear();
    _own = nullptr;
  }

  /// One pass, on the writer's worker.  True when the worker is to come back rather than sleep:
  /// copies are in flight, or a request waits for its caller's stream.
  bool tick(std::size_t /*free_slots*/) noexcept  // NOLINT(readability-function-size)
  {
    if (!std::exchange(_entered, true)) { std::ignore = cudaSetDevice(_device); }

    for (job* arrived = nullptr; _inbox.try_dequeue(arrived);) {
      (_pending == nullptr ? _pending : _last->next) = arrived;
      _last                                          = arrived;
    }

    // Writes that are over: their staging goes back.
    for (std::size_t i = 0; i < _writing.size();) {
      auto* const c = _writing[i];
      if (!c->write.is_ready()) {
        ++i;
        continue;
      }
      _writing[i] = _writing.back();
      _writing.pop_back();
      written(*c);
    }

    // Copies that have run: the writer takes their staging.  It queues what its ring has no
    // room for, so a chunk is not held back for slots.
    for (std::size_t i = 0; i < _copying.size();) {
      auto* const c     = _copying[i];
      auto const status = mark_status(c->copied);
      if (status == cudaErrorNotReady) {
        ++i;
        continue;
      }
      _copying[i] = _copying.back();
      _copying.pop_back();
      if (status != cudaSuccess) { fail(*c->owner, copy_error(status)); }
      if (c->owner->error != nullptr) {
        release(*c);
        continue;
      }
      try {
        c->write = self().write(c->owner->file, std::span<segment>{c->staged});
        _writing.push_back(c);
      } catch (...) {
        fail(*c->owner, std::current_exception());
        release(*c);
      }
    }

    // Start chunks of the oldest request, for as long as there is staging.
    while (_pending != nullptr && !_idle.empty()) {
      auto* const request = _pending;
      if (request->gate != nullptr) {
        auto const status = mark_status(request->gate);
        if (status == cudaErrorNotReady) { break; }
        recycle(std::exchange(request->gate, nullptr));
        if (status != cudaSuccess) {
          fail(*request, copy_error(status));
          settle(request);
          continue;
        }
      }
      auto want = request->left + 2 * alignment;
      if (auto const* const budget = request->budget; budget != nullptr) {
        // A budget that is spent still lets one chunk of a block go at a time.
        if (budget->held != 0 && budget->held >= budget->cap) { break; }
        want = std::min(
          want, std::max(budget->cap - std::min(budget->cap, budget->held), self().block_size()));
      }
      auto lease = self().acquire(want);
      if (!lease) { break; }  // none to be had: some comes back with a chunk
      auto& c = *_idle.back();
      _idle.pop_back();
      c.owner = request;
      c.lease = std::move(lease);
      ++request->inflight;
      try {
        plan(c, *request);
        if (request->budget != nullptr) {
          c.held = c.lease.blocks().size() * self().block_size();
          request->budget->held += c.held;
        }
        copy(c);
        _copying.push_back(&c);
        if (request->index == request->segments.size()) { _pending = request->next; }
      } catch (...) {
        fail(*request, std::current_exception());
        release(c);
      }
    }

    self().after_pass(_copying.empty() && _writing.empty());
    return !_copying.empty() || (_pending != nullptr && _pending->gate != nullptr);
  }

  /// Lay the next bytes of @p request out in the lease of @p c: the blocks of the file around
  /// them, end to end, until the lease is full or a block follows that the request names
  /// nothing of.  What is left of the lease goes back.  Zeros of device staging are queued on
  /// the request's stream, ahead of its copies.
  void plan(chunk& c, job& request)
  {
    auto const block  = self().block_size();
    auto const blocks = c.lease.blocks();
    auto const stream = c.owner->stream != nullptr ? c.owner->stream : _own;
    c.staged.clear();
    c.to.clear();
    c.from.clear();
    c.sizes.clear();

    auto const first  = request.segments[request.index];
    auto const begin  = down(first.offset + request.planned);
    auto const cap    = begin + blocks.size() * block;
    auto cursor       = begin;  // the staging is laid out for the file up to here
    auto const spread = [&](std::uint64_t at, std::size_t bytes, auto&& each) {
      for (auto s = at - begin; bytes != 0;) {
        auto const take = std::min<std::size_t>(bytes, block - s % block);
        each(blocks[s / block] + s % block, take);
        s += take;
        bytes -= take;
      }
    };
    auto const zero = [&](std::uint64_t at, std::uint64_t end) {
      if (end > at) {
        spread(at, end - at, [&](std::byte* to, std::size_t n) { self().zero(to, n, stream); });
      }
    };
    while (request.index < request.segments.size()) {
      auto const& seg = request.segments[request.index];
      auto const at   = seg.offset + request.planned;
      if (at >= cap || down(at) > up(cursor)) { break; }
      zero(cursor, at);
      auto const bytes = std::min<std::uint64_t>(seg.offset + seg.size, cap) - at;
      auto const* src  = static_cast<std::byte const*>(seg.buffer) + request.planned;
      spread(at, bytes, [&](std::byte* to, std::size_t n) {
        c.to.push_back(to);
        c.from.push_back(src);
        c.sizes.push_back(n);
        src += n;
      });
      cursor = std::max(cursor, at + bytes);
      request.planned += bytes;
      request.bytes += bytes;
      request.left -= bytes;
      if (request.planned != seg.size) { break; }  // the lease is full
      ++request.index;
      request.planned = 0;
    }
    auto const end = up(cursor);
    zero(cursor, end);
    self().shrink(c.lease, end - begin);
    for (std::uint64_t at = begin; at < end; at += block) {
      c.staged.push_back(
        {at, std::min<std::uint64_t>(block, end - at), blocks[(at - begin) / block]});
    }
  }

  /// Queue the copies of @p c into its staging on its request's stream, and an event behind
  /// them.
  void copy(chunk& c)
  {
    auto const stream = c.owner->stream != nullptr ? c.owner->stream : _own;
    auto status       = cudaSuccess;
#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attributes.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
    std::size_t from_first    = 0;  // the copy the attributes hold from: all of them
    status                    = cudaMemcpyBatchAsync(
      c.to.data(), c.from.data(), c.sizes.data(), c.to.size(), &attributes, &from_first, 1, stream);
#else
    for (std::size_t i = 0; i < c.to.size() && status == cudaSuccess; ++i) {
      status = cudaMemcpyAsync(c.to[i], c.from[i], c.sizes[i], cudaMemcpyDefault, stream);
    }
#endif
    if (status == cudaSuccess) { status = cudaEventRecord(c.copied, stream); }
    if (status != cudaSuccess) {
      // Copies that were queued still write the staging: it goes back only once they have run.
      std::ignore = cudaStreamSynchronize(stream);
      std::ignore = cudaGetLastError();
      throw cuda_status_error(
        status, std::string{"write planner: device copy: "} + cudaGetErrorString(status));
    }
  }

  /// The write of @p c is over.
  void written(chunk& c) noexcept
  {
    try {
      std::size_t asked = 0;
      for (auto const& seg : c.staged) {
        asked += seg.size;
      }
      std::size_t moved = 0;
      for (auto const& seg : std::move(c.write).get()) {
        moved += seg.size;
      }
      if (moved != asked) {
        throw std::system_error(std::make_error_code(std::errc::io_error),
                                "write planner: a write moved less than asked");
      }
    } catch (...) {
      fail(*c.owner, std::current_exception());
    }
    release(c);
  }

  /// As device_planner::mark_status.
  [[nodiscard]] static cudaError_t mark_status(cudaEvent_t mark) noexcept
  {
    auto const status = cudaEventQuery(mark);
    if (status == cudaSuccess || status == cudaErrorNotReady || terminal_cuda_status(status)) {
      return status;
    }
    std::ignore = cudaGetLastError();
    return cudaErrorNotReady;
  }

  [[nodiscard]] static std::exception_ptr copy_error(cudaError_t status) noexcept
  {
    try {
      return std::make_exception_ptr(cuda_status_error(
        status, std::string{"write planner: device copy: "} + cudaGetErrorString(status)));
    } catch (...) {
      return std::current_exception();
    }
  }

  /// @p request fails with @p error unless it already has: no more of it is started.
  void fail(job& request, std::exception_ptr error) noexcept
  {
    if (request.error != nullptr) { return; }
    request.error = std::move(error);
    if (&request == _pending) { _pending = request.next; }
  }

  void recycle(cudaEvent_t gate) noexcept
  {
    if (gate != nullptr && !_gates.enqueue(gate)) { std::ignore = cudaEventDestroy(gate); }
  }

  /// Give the caller of @p request its answer once nothing of it is in flight and nothing of
  /// it is left to start.
  void settle(job* request) noexcept
  {
    if (request->inflight != 0) { return; }
    if (request->error == nullptr && request->index != request->segments.size()) { return; }
    recycle(request->gate);
    if (request->error != nullptr) {
      request->done.set_exception(request->error);
    } else {
      request->done.set_value(std::size_t{request->bytes});
    }
    delete request;
    if (_live.fetch_sub(1, std::memory_order_release) == 1) { _live.notify_all(); }
  }

  /// @p c is over: its staging goes back, and its request is over with its last chunk.
  void release(chunk& c) noexcept
  {
    auto* const request = c.owner;
    c.owner             = nullptr;
    if (request->budget != nullptr) { request->budget->held -= std::exchange(c.held, 0); }
    c.lease.reset();
    _idle.push_back(&c);
    --request->inflight;
    settle(request);
  }

  [[nodiscard]] derived_t& self() noexcept { return static_cast<derived_t&>(*this); }

  int const _device;
  ticker const _tick{this};
  std::vector<chunk> _chunks;            ///< as many as the staging has leases
  std::vector<chunk*> _idle;             ///< not in use
  std::vector<chunk*> _copying;          ///< copies into the staging queued
  std::vector<chunk*> _writing;          ///< write in flight
  cudaStream_t _own{nullptr};            ///< for the copies of requests on the default stream
  job* _pending{nullptr};                ///< requests with bytes no chunk has yet, oldest first
  job* _last{nullptr};                   ///< the newest of them
  bool _entered{false};                  ///< the worker has made the GPU current
  concurrent_queue<job*> _inbox;         ///< requests the worker has not seen yet
  concurrent_queue<cudaEvent_t> _gates;  ///< idle stream marks, recycled
  std::atomic<std::size_t> _live{0};     ///< requests not done
};

}  // namespace cucascade::io::driver::detail
