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

#include "io/rest/staging_arena.hpp"

#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/concurrent_queue.hpp>
#include <cucascade/io/driver/planner_options.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/driver/segment.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <sys/uio.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file rest_write_planner.hpp
 * @brief Writes of device memory to objects of an S3 store, a part at a time.
 *
 * An object is one request: its bytes in offset order, with zeros where the request names
 * none.  The planner is the source of the writer's
 * upload (@c rest_write_source): it takes a lease of pinned staging for a part, has the part's
 * bytes copied into it on the caller's stream, and gives the staging to the writer when the
 * writer asks for the part and the copies have run.  The lease goes back when the store has
 * the part, so an object holds at most `slots` parts of staging however large it is.
 *
 * Every lease covers a part: the staging keeps a part's worth of blocks for each of its slots
 * from the planner's first request on, so a request never waits for memory that only another
 * owner can give back.
 *
 * Like the other planners it has no thread: it runs on its writer's worker, from the reap hook
 * and from the writer's calls for parts, queues the copies only once the work the caller had
 * on its stream is over, and never waits for a copy.
 *
 * This header is private to the io library.
 */

namespace cucascade::io::driver {

class rest_write_planner {
 public:
  using arena_type = rest::detail::staging_arena;

  /**
   * @param staging Where the staging blocks come from; it outlives the planner.
   * @param device The GPU of the sources and of the callers' streams.
   * @param slots Parts in staging at once, one at least.
   * @param rest The writer's options; a part is `rest.config.write_split_bytes`.
   * @throws whatever the writer or the creation of a CUDA stream or event throws
   */
  rest_write_planner(arena_type::resource_type& staging,
                     int device,
                     std::size_t slots,
                     rest_options rest)
    : _device(device),
      _staging(staging),
      _part(rest.config.write_split_bytes),
      _writer(std::in_place, std::move(rest))
  {
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    try {
      CUCASCADE_CUDA_TRY(cudaStreamCreate(&_own));  // blocking: the default stream waits for it
      _chunks = std::vector<chunk>(std::max<std::size_t>(slots, 1));
      _idle.reserve(_chunks.size());
      _copying.reserve(_chunks.size());
      for (auto& c : _chunks) {
        CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&c.copied, cudaEventDisableTiming));
        _idle.push_back(&c);
      }
    } catch (...) {
      destroy();
      throw;
    }
    _writer->on_reap(_tick);
  }

  /// Finishes every request already made, then stops the writer.
  ~rest_write_planner()
  {
    for (auto live = _live.load(std::memory_order_acquire); live != 0;
         live      = _live.load(std::memory_order_acquire)) {
      _live.wait(live, std::memory_order_acquire);
    }
    _writer.reset();  // its worker is gone: nothing runs the planner any more
    int caller       = -1;
    bool const moved = cudaGetDevice(&caller) == cudaSuccess && caller != _device &&
                       cudaSetDevice(_device) == cudaSuccess;
    destroy();
    if (moved) { std::ignore = cudaSetDevice(caller); }
  }

  rest_write_planner(rest_write_planner const&)            = delete;
  rest_write_planner& operator=(rest_write_planner const&) = delete;

  /**
   * @brief Write @p object: @p segments are its bytes, in offset order, each in the device
   *        memory its @c buffer names.  The object ends where the last of them does, and the
   *        bytes that none names are zeros.
   *
   * Never blocks; any thread.  The sources are read on @p stream (null: the default stream),
   * behind the work the caller has queued there.  The future is ready once the store has
   * committed the object, with the bytes of the segments; @c object.size and @c object.etag are
   * then those of the object.  It fails with the error of the first copy or request that failed for
   * good, once nothing of the request is in flight; the upload is aborted.  @p segments is copied;
   * @p object and the sources are the caller's, and alive and unchanged until the future is
   * ready.
   *
   * @param create_new Fail with @c std::errc::file_exists when the key is taken.
   * @param keep Held until the request is over: what keeps @p object alive, say.
   * @param budget The staging the request's parts may hold at once (null: no bound), but for
   *               one part; @p keep keeps it alive.  Not one a read planner counts in.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument when
   *         the segments are not in offset order, overlap or one has no memory,
   *         std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    rest_object& object,
    std::span<segment const> segments,
    bool create_new,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {},
    staging_budget* budget           = nullptr)
  {
    auto request        = std::make_unique<job>();
    request->self       = this;
    request->object     = &object;
    request->create_new = create_new;
    request->stream     = stream;
    request->keep       = std::move(keep);
    request->budget     = budget;
    request->segments.reserve(segments.size());
    for (auto const& seg : segments) {
      if (seg.size == 0) { continue; }
      if (seg.offset < request->bytes) {
        throw std::invalid_argument("rest_write_planner: segments out of order, or that overlap");
      }
      if (seg.buffer == nullptr) {
        throw std::invalid_argument("rest_write_planner: a segment without memory");
      }
      request->segments.push_back(seg);
      request->bytes = seg.offset + seg.size;
      request->named += seg.size;
    }
    request->left = request->bytes;
    auto result   = request->done.get_semi_future();

    // As a read planner: the copies are queued once the stream is past where it is now.
    if (request->bytes != 0 && (stream == nullptr || cudaStreamQuery(stream) != cudaSuccess)) {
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
    while (!_writer->poke()) {        // out of memory: the worker frees some as it drains
      std::this_thread::yield();
    }
    return result;
  }

  /// The writer, for writes of host memory and removals.
  [[nodiscard]] rest_writer& writer() noexcept { return *_writer; }

 private:
  struct chunk;

  /// One device_writev_async(): the source of its upload.
  struct job final : rest_write_source {
    bool take(unsigned part,
              std::uint64_t /*offset*/,
              std::uint64_t size,
              std::vector<iovec>& memory) override
    {
      if (error != nullptr) { std::rethrow_exception(error); }  // the upload ends with it
      if (part_bytes == 0) {
        // Of every part but the last.  The planner stages them from its next pass on: an
        // object of one request has no answer on its way to bring one.
        part_bytes = size;
        if (!self->_writer->poke()) { throw std::bad_alloc(); }
      }
      for (auto const& c : self->_chunks) {
        if (c.owner == this && c.part == part && c.ready) {
          memory.insert(memory.end(), c.memory.begin(), c.memory.end());
          return true;
        }
      }
      return false;
    }

    void landed(unsigned part) noexcept override
    {
      for (auto& c : self->_chunks) {
        if (c.owner == this && c.part == part) { self->release(c); }
      }
    }

    rest_write_planner* self{nullptr};
    rest_object* object{nullptr};
    bool create_new{false};
    std::vector<segment> segments;  ///< with bytes, in object order
    exec::promise<std::size_t> done;
    exec::semi_future<std::span<segment>> write;  ///< of the upload, once `sent`
    job* next{nullptr};                           ///< the request made after this one
    cudaStream_t stream{};                        ///< where its sources are read
    cudaEvent_t gate{nullptr};    ///< where the caller's stream was, when it had work queued
    std::uint64_t bytes{0};       ///< of the object
    std::size_t named{0};         ///< of its segments
    std::uint64_t part_bytes{0};  ///< of a part, once the writer has asked for one
    std::uint64_t left{0};        ///< bytes no chunk has yet
    std::size_t index{0};         ///< the first segment with such bytes,
    std::size_t planned{0};       ///< and how many of its bytes some chunk has
    std::size_t inflight{0};      ///< chunks out
    unsigned staged{0};           ///< parts some chunk has, or had
    bool sent{false};             ///< the writer has the upload
    bool over{false};             ///< the upload is: nothing more of it is staged
    std::exception_ptr error;     ///< of the first copy or request that failed
    std::shared_ptr<void const> keep;
    staging_budget* budget{nullptr};
  };

  /// One lease of staging: a part of an object.
  struct chunk {
    job* owner{nullptr};
    rest::detail::staging_lease lease;
    std::vector<iovec> memory;  ///< what the writer sends: the blocks of the lease
    std::vector<void*> to;      ///< the copies into the staging,
    std::vector<void const*> from;
    std::vector<std::size_t> sizes;
    std::size_t held{0};          ///< staging bytes of its lease, counted in its request's budget
    unsigned part{0};             ///< its number, from 1
    bool copying{false};          ///< its copies are queued and may not have run
    bool ready{false};            ///< they have: the writer may take it
    cudaEvent_t copied{nullptr};  ///< recorded behind its copies
  };

  struct ticker {
    rest_write_planner* self;
    bool operator()(std::size_t free_slots) const noexcept { return self->tick(free_slots); }
  };

  /// Give back what the constructor made, on the planner's GPU.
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

  /// The staging: a part for good for every slot, so a lease always covers one.
  [[nodiscard]] rest::detail::staging_arena_options staging_options() const noexcept
  {
    rest::detail::staging_arena_options options;
    options.slots       = _chunks.size();
    options.floor_bytes = _part;
    options.soft_bytes  = _part;
    options.max_bytes   = _part;
    return options;
  }

  /// One pass, on the writer's worker.  True when the worker is to come back rather than sleep:
  /// copies are in flight, a part became ready for the writer, a request waits for its caller's
  /// stream, or a failed one for the writer to ask and be told.
  bool tick(std::size_t /*free_slots*/) noexcept
  {
    if (!std::exchange(_entered, true)) { std::ignore = cudaSetDevice(_device); }
    bool again = false;

    for (job* arrived = nullptr; _inbox.try_dequeue(arrived);) {
      (_jobs == nullptr ? _jobs : _last->next) = arrived;
      _last                                    = arrived;
      try {
        if (!_arena) { _arena.emplace(_staging, staging_options()); }
        arrived->write =
          _writer->enqueue({arrived->object, {}, arrived->create_new, arrived, arrived->bytes});
        arrived->sent = true;
      } catch (...) {
        arrived->error = std::current_exception();
      }
    }

    // Copies that have run: the writer may have their parts.
    for (std::size_t i = 0; i < _copying.size();) {
      auto* const c     = _copying[i];
      auto const status = mark_status(c->copied);
      if (status == cudaErrorNotReady) {
        ++i;
        continue;
      }
      _copying[i] = _copying.back();
      _copying.pop_back();
      c->copying = false;
      if (status != cudaSuccess) { fail(*c->owner, copy_error(status)); }
      if (c->owner->error != nullptr || c->owner->over) {
        release(*c);
      } else {
        c->ready = again = true;
      }
    }

    job* last = nullptr;
    for (job** link = &_jobs; *link != nullptr;) {
      auto* const request = *link;
      if (!request->over && (!request->sent || request->write.is_ready())) { finish(*request); }
      if (request->over) {
        if (request->inflight == 0) {
          *link = request->next;
          settle(request);
          continue;
        }
      } else if (request->error != nullptr || stage(*request)) {
        again = true;
      }
      last = request;
      link = &request->next;
    }
    _last = last;
    return again || !_copying.empty();
  }

  /// The upload of @p request is over, or never began: what it holds that no copy still writes
  /// goes back.
  void finish(job& request) noexcept
  {
    request.over = true;
    if (request.sent) {
      try {
        std::ignore = std::move(request.write).get();
      } catch (...) {
        fail(request, std::current_exception());
      }
    }
    for (auto& c : _chunks) {
      if (c.owner == &request && !c.copying) { release(c); }
    }
  }

  /// Start parts of @p request, in order, for as long as there is staging.  True when it waits
  /// for its caller's stream.
  [[nodiscard]] bool stage(job& request) noexcept
  {
    if (request.gate != nullptr) {
      auto const status = mark_status(request.gate);
      if (status == cudaErrorNotReady) { return true; }
      recycle(std::exchange(request.gate, nullptr));
      if (status != cudaSuccess) {
        fail(request, copy_error(status));
        return false;
      }
    }
    if (request.part_bytes == 0) { return false; }  // the writer has not asked yet
    while (request.left != 0 && !_idle.empty()) {
      auto const size = static_cast<std::size_t>(std::min(request.part_bytes, request.left));
      if (auto const* const budget = request.budget;
          budget != nullptr && budget->held != 0 && budget->held >= budget->cap) {
        break;
      }
      try {
        if (size > _arena->max_lease_bytes()) {
          throw std::system_error(std::make_error_code(std::errc::file_too_large),
                                  "write planner: an object whose parts exceed the staging");
        }
        auto lease = _arena->acquire(size);
        if (!lease || lease.size_bytes() < size) { break; }  // some comes back with a part
        auto& c = *_idle.back();
        _idle.pop_back();
        c.owner = &request;
        c.part  = ++request.staged;
        c.lease = std::move(lease);
        ++request.inflight;
        try {
          plan(c, request, size);
          c.held = c.lease.size_bytes();
          if (request.budget != nullptr) { request.budget->held += c.held; }
          copy(c);
          c.copying = true;
          _copying.push_back(&c);
        } catch (...) {
          release(c);
          throw;
        }
      } catch (...) {
        fail(request, std::current_exception());
        break;
      }
    }
    return false;
  }

  /// Lay the next @p size bytes of @p request out in the lease of @p c, from its first block:
  /// copies for those its segments name, zeros for the others.
  void plan(chunk& c, job& request, std::size_t size)
  {
    auto const block  = _arena->block_size();
    auto const blocks = c.lease.blocks();
    c.memory.clear();
    c.to.clear();
    c.from.clear();
    c.sizes.clear();
    auto const begin = request.bytes - request.left;  // of the part, in the object
    for (std::size_t at = 0; at < size;) {
      auto const& seg  = request.segments[request.index];
      auto* const to   = blocks[at / block] + at % block;
      auto const room  = std::min(block - at % block, size - at);
      auto const named = seg.offset + request.planned;  // the next byte a segment names
      if (named > begin + at) {
        auto const n = static_cast<std::size_t>(std::min<std::uint64_t>(named - begin - at, room));
        std::memset(to, 0, n);
        at += n;
        continue;
      }
      auto const n = std::min(seg.size - request.planned, room);
      c.to.push_back(to);
      c.from.push_back(static_cast<std::byte const*>(seg.buffer) + request.planned);
      c.sizes.push_back(n);
      at += n;
      request.planned += n;
      if (request.planned == seg.size) {
        ++request.index;
        request.planned = 0;
      }
    }
    for (std::size_t at = 0; at < size; at += block) {
      c.memory.push_back(iovec{blocks[at / block], std::min(block, size - at)});
    }
    request.left -= size;
    c.lease.shrink(size);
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

  /// @p request fails with @p error unless it already has: the writer is told when it asks for
  /// the next part, and ends the upload.
  static void fail(job& request, std::exception_ptr error) noexcept
  {
    if (request.error == nullptr) { request.error = std::move(error); }
  }

  void recycle(cudaEvent_t gate) noexcept
  {
    if (gate != nullptr && !_gates.enqueue(gate)) { std::ignore = cudaEventDestroy(gate); }
  }

  /// Give the caller of @p request, which is over and has nothing out, its answer.
  void settle(job* request) noexcept
  {
    recycle(request->gate);
    if (request->error != nullptr) {
      request->done.set_exception(request->error);
    } else {
      request->done.set_value(std::size_t{request->named});
    }
    delete request;
    if (_live.fetch_sub(1, std::memory_order_release) == 1) { _live.notify_all(); }
  }

  /// @p c is over: its staging goes back.
  void release(chunk& c) noexcept
  {
    auto* const request = c.owner;
    c.owner             = nullptr;
    c.ready             = false;
    if (request->budget != nullptr) { request->budget->held -= c.held; }
    c.held = 0;
    c.lease.reset();
    _idle.push_back(&c);
    --request->inflight;
  }

  int const _device;
  arena_type::resource_type& _staging;
  std::size_t const _part;  ///< bytes of a part
  std::optional<rest_writer> _writer;
  std::optional<arena_type> _arena;  ///< the worker's, made with the first request
  ticker const _tick{this};
  std::vector<chunk> _chunks;            ///< as many as parts are staged at once
  std::vector<chunk*> _idle;             ///< not in use
  std::vector<chunk*> _copying;          ///< copies into the staging queued
  cudaStream_t _own{nullptr};            ///< for the copies of requests on the default stream
  job* _jobs{nullptr};                   ///< requests not answered, oldest first
  job* _last{nullptr};                   ///< the newest of them
  bool _entered{false};                  ///< the worker has made the GPU current
  concurrent_queue<job*> _inbox;         ///< requests the worker has not seen yet
  concurrent_queue<cudaEvent_t> _gates;  ///< idle stream marks, recycled
  std::atomic<std::size_t> _live{0};     ///< requests not done
};

}  // namespace cucascade::io::driver
