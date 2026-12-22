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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

/**
 * @file device_planner.hpp
 * @brief What io_uring_device_planner and cufile_device_planner share: reads of a file into
 *        device memory, through staging, in chunks.
 *
 * A caller's segments have any offset and size and end in device memory of the caller's.  A
 * reader wants whole 4 KiB blocks and memory it can read into: pinned host blocks for io_uring,
 * device memory registered with cuFile for cuFile.  The planner cuts a request into chunks.  A
 * chunk takes a lease of staging, has the reader fill it with the block-aligned file ranges
 * around the bytes wanted (as many transfers as the lease takes at once), and then queues the
 * copies of those bytes to their destinations on the caller's stream.  The request's future is
 * ready once the copies of its last chunk are queued: the bytes are there for whatever the
 * caller queues on that stream next, and anything else waits for that stream first.  The lease
 * goes back once its copies have run, which the planner learns from an event recorded behind
 * them, and the next read starts on it.
 *
 * A planner has no thread.  It runs on its reader's worker, from the reader's reap hook: that is
 * where it takes new requests, sees reads finish, queues copies and asks after them, so its
 * staging is confined to one thread and the bytes of a read are on their way to the device in
 * the pass that reaped it.  Each time the reader says it has room for transfers, the planner
 * starts chunks, for as long as the reader has room and there is staging: the reader is never
 * idle while a request waits.
 *
 * A request never waits for staging it could not have and never fails for want of it: a lease
 * may be smaller than asked, and what it does not cover goes on in further chunks.
 *
 * A reader of an object store differs in three ways, which its planner states (see
 * `alignment`, `scatters` and `bridge` below): it reads any range, one transfer fills as many
 * staging blocks as the range spans, and a transfer costs a round trip, so that reading the
 * bytes between two ranges can be cheaper than a transfer more.
 *
 * The chunk is the unit the device is copied to in: a chunk of a megabyte or more is one call
 * to CUDA with one event behind it, so its staging is free as soon as its own copy has run.
 * Smaller chunks whose reads a pass finds finished share a call and an event where they are for
 * one stream, up to a megabyte or so of them (a call costs microseconds, which is what many
 * small chunks would otherwise spend their time on).  With `device_copy_options::batch_wait` the
 * chunks that are read wait for each other instead, until `batch_bytes` of them are (or no read
 * is in flight, or the staging a request needs is theirs), so that a call moves a batch however
 * small the leases are; the batch is queued in pieces of `release_bytes`, whole chunks each, with
 * an event behind each, and the staging of a piece goes back when its own event has run.
 * Queueing is all the worker does for a copy.  It never waits for one: it asks after the events
 * as it passes, and keeps passing, rather than sleep, while a request waits for staging that a
 * copy holds, while chunks wait for a batch, and while copies are all that is left in flight.
 *
 * A copy queued behind unfinished work of its stream waits in one of the few queues CUDA's copy
 * engines take the copies of all streams in (four, measured), and holds up those of other
 * streams behind it.  So the worker queues a request's copies only once the work that was on
 * the caller's stream when the request was made is over: it asks after a mark on the stream,
 * and its reads go on meanwhile.  Work the caller queues on the stream after its request and
 * ahead of the copies holds them up the same way, and the planner does not see it.
 *
 * A request on the default stream has its copies queued on a blocking stream of the planner's,
 * which the default stream waits for as it does for every blocking stream: CUDA takes no batch
 * of copies on the default stream itself.
 *
 * The copies are asked to overlap with compute whatever their size.  From host memory that
 * changes nothing.  Between device memories a copy otherwise runs as a kernel, behind the
 * kernels of every other stream: measured with the GPU busy, 10 us (64 KiB) and 60 us (1 MiB)
 * with the hint, 1 to 3 ms without.
 */

namespace cucascade::io::driver {

/**
 * @brief How a device planner groups the copies of its chunks to the device.
 *
 * The defaults queue the copies of the chunks a pass finds read together, up to a megabyte or so
 * of them, in one call with one event behind it: a chunk of a megabyte or more is a call and an
 * event of its own, and its staging is free as soon as its copy has run.
 *
 * With `batch_wait` the planner instead lets read chunks wait for each other, so that one call
 * moves `batch_bytes` or more however small the chunks are (a chunk is as large as a lease, and
 * a lease as the staging a connection may hold), and splits that call in `release_bytes` pieces
 * with an event behind each, so that the staging of a piece goes back as soon as its own copies
 * have run, not when the last of the call has.
 */
struct device_copy_options {
  /// Queue the copies once the chunks waiting for them hold this many bytes (what the reads
  /// got, not what they could).
  std::size_t batch_bytes{1UL << 20};
  /// A call is made of pieces of this many bytes at least (but for the last one), whole chunks
  /// each, with an event behind each piece: a piece's staging goes back when its event is.  0 is
  /// one piece for all that is queued at once.
  std::size_t release_bytes{0};
  /// The longest a read chunk waits for others to reach `batch_bytes`.  Chunks also go once no
  /// read is in flight, or when the staging a request waits for is held by chunks that wait.  0
  /// does not wait: the copies of the chunks a pass finds read are queued at the end of the pass
  /// (and, mid-pass, once they reach `batch_bytes`).
  std::chrono::microseconds batch_wait{0};
};

/// What a device planner has queued to the device since it was made.
struct device_copy_stats {
  std::uint64_t calls{0};   ///< calls to CUDA that queued copies, each with an event behind it
  std::uint64_t chunks{0};  ///< chunks whose copies they queued
  std::uint64_t bytes{0};   ///< bytes those copies move
};

namespace detail {

/// What readers want file offsets, sizes and buffers to be multiples of.
inline constexpr std::size_t planner_alignment = 4096;

/**
 * @tparam derived_t The planner, which owns the reader and the staging and gives the planning:
 *   - `alignment`, `scatters` and `bridge`, when the defaults here are not its reader's
 *   - `lease_t acquire(std::size_t bytes) noexcept`: staging for the next chunk of a request
 *     that still needs @p bytes of it, of whole blocks: as much as one copy is to move, less
 *     when that is all there is, and empty when there is none to be had now
 *   - `void detach(lease_t&) noexcept`: the lease's chunk has stopped reading
 *   - `void trim(lease_t&, std::size_t bytes) noexcept`, optionally: the chunk lays out only the
 *     first @p bytes of its lease; the rest may go back
 *   - `bool whole_runs() const noexcept`, optionally: see the default below
 *   - `void after_pass(bool idle) noexcept`: a pass is over; @p idle when nothing is in flight
 *   - `std::size_t block_size() const noexcept`: of the staging, a multiple of 4 KiB
 *   - `std::size_t chunk_transfers(std::size_t free_slots) const noexcept`: the most
 *     transfers a chunk may be when the reader has room for @p free_slots
 *   - `read(file_t const&, std::span<segment>)`: has the reader fill the segments; a
 *     `semi_future<std::span<segment>>`
 *   - `bool poke() noexcept`: has the reader's worker call the reap hook
 * @tparam file_t What names the file of a request to the reader.
 * @tparam lease_t Staging of one chunk: movable, `blocks()` (not adjacent in general), `reset()`
 *                 and true while it holds blocks.
 */
template <class derived_t, class file_t, class lease_t>
class device_planner {
 protected:
  /// For a file whose end a read may pass (it then moves less).
  static constexpr auto no_limit = std::numeric_limits<std::uint64_t>::max();

  /// What the reader wants file offsets, sizes and buffers to be multiples of.
  static constexpr std::size_t alignment = planner_alignment;
  /// Whether one transfer fills every staging block that its file range spans; else one each.
  static constexpr bool scatters = false;

  /// The most bytes between two ranges that a transfer reads through, when the reader has no
  /// room for a transfer more.
  [[nodiscard]] std::size_t bridge() const noexcept { return 0; }

  /// The chunk of @p lease uses only its first @p bytes: a planner whose staging can take the
  /// rest back says so here.  By default the lease keeps it until the chunk is over.
  void trim(lease_t& /*lease*/, std::size_t /*bytes*/) noexcept {}

  /// Whether a chunk ends before a run of the file that it cannot hold whole (and the next
  /// chunk can), instead of reading part of it: for a planner that trims its leases, so that
  /// the room left costs nothing.
  [[nodiscard]] bool whole_runs() const noexcept { return false; }

  /// @param device The GPU of the destinations and of the callers' streams.
  /// @param copies False: no copy to the device is made.  A chunk's bytes stay in its staging,
  ///               which goes back as soon as its reads are over, and a request is done with
  ///               its last read: what the reads and the staging cost without the copies, for
  ///               measurements.  The destinations are left alone.
  /// @param policy How the copies are grouped (see device_copy_options).
  explicit device_planner(int device, bool copies = true, device_copy_options policy = {})
    : _device(device), _copies(copies), _policy(policy)
  {
  }

  ~device_planner()
  {
    int caller       = -1;
    bool const moved = cudaGetDevice(&caller) == cudaSuccess && caller != _device &&
                       cudaSetDevice(_device) == cudaSuccess;
    for (auto const& c : _chunks) {
      if (c.copied != nullptr) { std::ignore = cudaEventDestroy(c.copied); }
    }
    if (_own != nullptr) { std::ignore = cudaStreamDestroy(_own); }
    cudaEvent_t gate = nullptr;
    while (_gates.try_dequeue(gate)) {
      std::ignore = cudaEventDestroy(gate);
    }
    if (moved) { std::ignore = cudaSetDevice(caller); }
  }

  device_planner(device_planner const&)            = delete;
  device_planner& operator=(device_planner const&) = delete;

  /**
   * @brief Make everything a chunk needs, so that nothing on the worker allocates.
   *
   * @param leases How many leases the staging hands out at once: as many chunks there are.
   * @param lease_blocks The most blocks one lease has.
   * @throws cucascade::cuda_error when a stream or an event cannot be created, std::bad_alloc
   */
  void prepare(std::size_t leases, std::size_t lease_blocks)
  {
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    CUCASCADE_CUDA_TRY(cudaStreamCreate(&_own));  // blocking: the default stream waits for it
    _chunks = std::vector<chunk>(leases);
    _idle.reserve(leases);
    _reading.reserve(leases);
    _waiting.reserve(leases);
    _copying.reserve(leases);
    _staged.reserve(leases);
    _to.reserve(leases * (lease_blocks + windows_per_chunk));  // every chunk's copies at once
    _from.reserve(_to.capacity());
    _sizes.reserve(_to.capacity());
    for (auto& c : _chunks) {
      CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&c.copied, cudaEventDisableTiming));
      c.host.reserve(lease_blocks + windows_per_chunk);
      c.parts.reserve(lease_blocks + windows_per_chunk);
      _idle.push_back(&c);
    }
  }

  /**
   * @brief Queue a read of @p segments of @p file, each into the device memory its @c buffer
   *        names.  Never blocks; any thread.
   *
   * The future is ready once the last copy is queued (see the file comment), with the bytes
   * those copies move.  A request that fails says so once nothing of it is in flight.
   *
   * @param limit No read reaches this offset of the file, and bytes from there on are not read.
   * @param stream The stream the copies are queued on, behind the work the caller has queued
   *               there (null: the default stream).
   * @param keep Held until the request is over, its copies too: what keeps @p file open, say.
   * @param budget The staging the request's chunks may hold at once, shared with the other
   *               requests that name it (null: no bound).  @p keep keeps it alive.
   * @throws std::invalid_argument when a segment with bytes to read names no memory (the copies
   *         of several requests are queued in one call, which such a one would fail for all)
   */
  [[nodiscard]] exec::semi_future<std::size_t> submit(file_t file,
                                                      std::uint64_t limit,
                                                      std::span<segment const> segments,
                                                      cudaStream_t stream,
                                                      std::shared_ptr<void const> keep = {},
                                                      staging_budget* budget           = nullptr)
  {
    std::size_t staging = 0;
    for (auto const& seg : segments) {
      auto const bytes = need(seg.offset, std::min<std::uint64_t>(seg.offset + seg.size, limit));
      if (bytes != 0 && seg.buffer == nullptr) {
        throw std::invalid_argument("device planner: a segment without memory");
      }
      staging += bytes;
    }
    if (staging == 0) { return exec::make_semi_future(std::size_t{0}); }
    auto request = std::make_unique<job>(
      std::move(file), limit, segments, staging, stream != nullptr ? stream : _own);
    request->keep   = std::move(keep);
    request->budget = budget;
    // Bytes that follow each other in the file are one transfer only when they come one after
    // the other: a request whose segments are out of order (cuDF lists a row group's column
    // chunks in the order the columns were selected) is planned from a copy in file order.
    auto const by_offset = [](segment const& a, segment const& b) { return a.offset < b.offset; };
    if (!std::is_sorted(segments.begin(), segments.end(), by_offset)) {
      request->sorted.assign(segments.begin(), segments.end());
      std::stable_sort(request->sorted.begin(), request->sorted.end(), by_offset);
      request->segments = request->sorted;
    }
    return post(std::move(request), stream);
  }

  /**
   * @brief Queue copies of bytes that are in pinned host memory already (a cache's, say) to
   *        the device memory each names.  Never blocks; any thread.
   *
   * No staging and no read: the copies are queued like those of a read whose bytes have
   * arrived, behind the work the caller has on @p stream and in the same calls.  The future is
   * ready once the last of them is queued, with the bytes they move.
   *
   * @param copies The caller's, alive until the future is ready.
   * @param keep Held until the copies have run: what keeps the host memory as it is.
   * @throws std::invalid_argument for a copy with bytes and no memory
   */
  [[nodiscard]] exec::semi_future<std::size_t> submit_copies(std::span<host_copy const> copies,
                                                             cudaStream_t stream,
                                                             std::shared_ptr<void const> keep = {})
  {
    std::size_t bytes = 0;
    for (auto const& copy : copies) {
      if (copy.size != 0 && (copy.from == nullptr || copy.to == nullptr)) {
        throw std::invalid_argument("device planner: a copy without memory");
      }
      bytes += copy.size;
    }
    if (bytes == 0) { return exec::make_semi_future(std::size_t{0}); }
    auto request = std::make_unique<job>(
      file_t{}, 0, std::span<segment const>{}, 0, stream != nullptr ? stream : _own);
    request->copies = copies;
    request->keep   = std::move(keep);
    return post(std::move(request), stream);
  }

 private:
  struct job;

  /// Hand @p request, made for the caller's @p stream, to the worker.
  [[nodiscard]] exec::semi_future<std::size_t> post(std::unique_ptr<job> request,
                                                    cudaStream_t stream)
  {
    auto result = request->done.get_semi_future();

    // A copy queued behind unfinished work of its stream holds up the copies of other streams.
    // Mark where the stream is now; the worker queues the copies once the stream is past the
    // mark.  A stream with nothing queued needs none (the default stream is not asked: it
    // stands for every blocking stream of the device).
    if (stream == nullptr || cudaStreamQuery(stream) != cudaSuccess) {
      std::ignore = cudaGetLastError();
      rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
      if (!_gates.try_dequeue(request->gate)) {
        CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&request->gate, cudaEventDisableTiming));
      }
      if (auto const status = cudaEventRecord(request->gate, stream); status != cudaSuccess) {
        recycle(request->gate);
        throw cuda_status_error(status,
                                std::string{"device planner: cannot mark the request's stream: "} +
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

 protected:
  /// Wait until every request made is done, its copies too.  The worker needs no wake-up for
  /// it: it sleeps only while a read is in flight, and the end of that read wakes it.
  void finish() noexcept
  {
    for (auto live = _live.load(std::memory_order_acquire); live != 0;
         live      = _live.load(std::memory_order_acquire)) {
      _live.wait(live, std::memory_order_acquire);
    }
  }

  /// What the planner has queued to the device so far.  Any thread.
  [[nodiscard]] device_copy_stats copy_stats() const noexcept
  {
    return {_copy_calls.load(std::memory_order_relaxed),
            _copy_chunks.load(std::memory_order_relaxed),
            _copy_bytes.load(std::memory_order_relaxed)};
  }

  /// The reader's reap hook.
  struct ticker {
    device_planner* self;
    bool operator()(std::size_t free_slots) const noexcept { return self->tick(free_slots); }
  };
  ticker const _tick{this};

 private:
  /// The most file ranges one chunk reads, beyond one per staging block.
  static constexpr std::size_t windows_per_chunk = 64;
  /// Whether read chunks wait for each other (see device_copy_options::batch_wait).
  [[nodiscard]] bool holding() const noexcept { return _policy.batch_wait.count() != 0; }

  [[nodiscard]] static constexpr std::uint64_t down(std::uint64_t at) noexcept
  {
    return at - at % derived_t::alignment;
  }
  [[nodiscard]] static constexpr std::uint64_t up(std::uint64_t at) noexcept
  {
    return down(at + derived_t::alignment - 1);
  }
  /// The staging the bytes [begin, end) of a file take: the whole blocks around them.
  [[nodiscard]] static constexpr std::size_t need(std::uint64_t begin, std::uint64_t end) noexcept
  {
    return begin < end ? up(end) - down(begin) : 0;
  }

  /// One submit().
  struct job {
    job(file_t from,
        std::uint64_t end,
        std::span<segment const> list,
        std::size_t stage,
        cudaStream_t copies)
      : file(std::move(from)), limit(end), segments(list), stream(copies), staging(stage)
    {
    }

    /// Where the bytes of @p seg to read end.
    [[nodiscard]] std::uint64_t end_of(segment const& seg) const noexcept
    {
      return std::min<std::uint64_t>(seg.offset + seg.size, limit);
    }

    file_t file;
    std::uint64_t limit;
    std::span<segment const> segments;  ///< the caller's, or `sorted`: not read once told
    std::vector<segment> sorted;        ///< the caller's in file order, when they were not
    exec::promise<std::size_t> done;
    job* next{nullptr};                 ///< the request made after this one
    cudaStream_t stream;                ///< where its copies are queued
    cudaEvent_t gate{nullptr};          ///< where the caller's stream was, when it had work queued
    std::size_t index{0};               ///< the first segment with bytes no chunk has yet,
    std::size_t planned{0};             ///< and how many of its bytes some chunk has
    std::size_t staging;                ///< staging bytes the rest needs
    std::size_t inflight{0};            ///< chunks out,
    std::size_t unqueued{0};            ///< and how many of them have no copy queued yet
    std::size_t bytes{0};               ///< bytes of the copies queued so far
    std::span<host_copy const> copies;  ///< instead of segments: bytes in host memory already,
    std::size_t copy_index{0};          ///< and the first of them no chunk has yet
    std::exception_ptr error;           ///< of the first read or copy that failed
    bool told{false};                   ///< the caller has its answer
    std::shared_ptr<void const> keep;   ///< the caller's, until the request is deleted
    staging_budget* budget{nullptr};    ///< what its chunks may hold at once, or null
  };

  /// `size` bytes for `dst`, found `offset` bytes into what host segment `host` read.
  struct part {
    std::byte* dst;
    std::size_t host;
    std::size_t offset;
    std::size_t size;
  };

  /// One lease of staging: what the reader reads into it and where the bytes then go.
  struct chunk {
    job* owner{nullptr};
    lease_t lease;
    std::vector<segment> host;
    std::vector<part> parts;
    exec::semi_future<std::span<segment>> read;
    std::size_t runs{0};        ///< file ranges it reads that do not follow each other
    std::size_t bytes{0};       ///< what the read got of the bytes wanted: to copy
    std::size_t held{0};        ///< staging bytes of its lease, counted in its request's budget
    chunk* batched{nullptr};    ///< the next chunk whose copies were queued with this one's
    std::size_t part_begin{0};  ///< its copies, among those of the chunks waiting to be queued
    std::size_t part_end{0};
    cudaEvent_t copied{nullptr};  ///< recorded behind its copies and those queued with them
  };

  [[nodiscard]] derived_t& self() noexcept { return static_cast<derived_t&>(*this); }

  /// The transfers the reader makes of @p c.
  [[nodiscard]] static std::size_t transfers(chunk const& c) noexcept
  {
    return derived_t::scatters ? c.runs : c.host.size();
  }

  /// One pass of the planner, on the reader's worker, which has room for @p free_slots more
  /// transfers.  True when the worker is to come back on its next pass rather than sleep: a
  /// chunk waits for its caller's stream, a request waits for staging that a copy holds, or
  /// copies are all that is in flight (nothing else would wake the worker to give their staging
  /// back).
  bool tick(std::size_t free_slots) noexcept
  {
    // The worker may be shared by the planners of several GPUs (see shared_rest_reader): make
    // this planner's GPU current on every pass, not once.
    if (int current = -1; cudaGetDevice(&current) != cudaSuccess || current != _device) {
      std::ignore = cudaSetDevice(_device);
    }

    for (job* arrived = nullptr; _inbox.try_dequeue(arrived);) {
      (_pending == nullptr ? _pending : _last->next) = arrived;
      _last                                          = arrived;
    }

    // Reads that finished: their copies are queued, at once unless the caller's stream still
    // has the work it had when the request was made.
    for (std::size_t i = 0; i < _reading.size();) {
      auto* const c = _reading[i];
      if (!c->read.is_ready()) {
        ++i;
        continue;
      }
      _reading[i] = _reading.back();
      _reading.pop_back();
      stage(*c);
    }
    for (std::size_t i = 0; i < _waiting.size();) {
      auto* const c = _waiting[i];
      if (!passed(*c->owner)) {
        ++i;
        continue;
      }
      _waiting[i] = _waiting.back();
      _waiting.pop_back();
      batch(*c);
    }
    if (!holding()) { flush(); }

    // Copies that have run: their staging goes back, for the reads started below.
    for (std::size_t i = 0; i < _copying.size();) {
      auto* const c     = _copying[i];
      auto const status = mark_status(c->copied);
      if (status == cudaErrorNotReady) {
        ++i;
        continue;
      }
      _copying[i] = _copying.back();
      _copying.pop_back();
      for (auto* of_batch = c; of_batch != nullptr;) {
        auto* const next = std::exchange(of_batch->batched, nullptr);
        if (status != cudaSuccess) { fail(*of_batch->owner, copy_error(status)); }
        release(*of_batch);
        of_batch = next;
      }
    }

    // Start chunks of the oldest request for the transfers the reader has room for, for as
    // long as there is staging.  Copies of bytes in host memory need neither.
    while (_pending != nullptr && !_idle.empty()) {
      auto* const request = _pending;
      if (!request->copies.empty()) {
        auto& c = *_idle.back();
        _idle.pop_back();
        attach(c, *request);
        continue;
      }
      if (free_slots == 0) { break; }
      auto want = request->staging;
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
      auto const used = plan(c, *request, std::move(lease), self().chunk_transfers(free_slots));
      // A lease is taken for what the request still needs; the chunk may hold less (as many
      // ranges as the reader had room for), and the rest of the lease serves the next chunk.
      self().trim(c.lease, used);
      if (request->budget != nullptr) {
        c.held = c.lease.blocks().size() * self().block_size();
        request->budget->held += c.held;
      }
      free_slots -= std::min(free_slots, transfers(c));
      if (request->index == request->segments.size()) { _pending = request->next; }
      try {
        c.read = self().read(request->file, std::span<segment>{c.host});
        _reading.push_back(&c);
      } catch (...) {
        fail(*request, std::current_exception());
        drop(c);
      }
    }
    // A request the reader has room for waits for staging: the end of a copy is what frees it.
    auto const starved = _pending != nullptr && free_slots != 0;

    // Chunks that wait for others go now if they have waited long enough, if nothing is left to
    // wait for, or if the staging a request waits for is theirs.
    if (!_staged.empty() && holding() &&
        (starved || _reading.empty() ||
         std::chrono::steady_clock::now() - _batch_since >= _policy.batch_wait)) {
      flush();
    }

    self().after_pass(_reading.empty() && _waiting.empty() && _copying.empty() && _staged.empty());
    // Waiting chunks keep the worker passing: nothing else would wake it at their deadline.
    return !_waiting.empty() || !_staged.empty() ||
           (!_copying.empty() && (starved || _reading.empty()));
  }

  /// Fill @p c with the next bytes of @p request that fit @p lease and @p reads transfers: the
  /// block-aligned file ranges around them, laid end to end in the lease's blocks.  Returns the
  /// staging bytes laid out, from the start of the lease.
  std::size_t plan(chunk& c, job& request, lease_t lease, std::size_t reads) noexcept
  {
    c.owner = &request;
    c.lease = std::move(lease);
    c.host.clear();
    c.parts.clear();
    c.runs = 0;
    ++request.inflight;
    ++request.unqueued;
    auto const blocks = c.lease.blocks();
    auto const block  = self().block_size();
    auto const room =
      (derived_t::scatters ? blocks.size() : std::min(blocks.size(), reads)) * block;
    std::size_t used = 0;  // staging bytes laid out, whole units of the alignment

    for (;;) {
      while (request.index < request.segments.size() &&
             request.segments[request.index].offset + request.planned >=
               request.end_of(request.segments[request.index])) {
        ++request.index;
        request.planned = 0;
      }
      // Every transfer has a part, so the parts bound the transfers too.
      if (request.index == request.segments.size() || c.parts.size() == c.parts.capacity()) {
        break;
      }
      auto const& seg  = request.segments[request.index];
      auto const begin = seg.offset + request.planned;
      auto const end   = request.end_of(seg);
      auto* dst        = static_cast<std::byte*>(seg.buffer) + request.planned;

      // The last transfer already reads where these bytes start (a neighbour's block, or a
      // range read before): they are taken from it, and the rest goes on behind.
      if (!c.host.empty()) {
        auto const& last = c.host.back();
        auto const stop  = last.offset + last.size;
        if (begin >= last.offset && begin < stop) {
          auto const here = std::min<std::uint64_t>(end, stop) - begin;
          c.parts.push_back({dst, c.host.size() - 1, begin - last.offset, here});
          request.staging -= need(begin, end) - need(begin + here, end);
          request.planned += here;
          continue;
        }
      }

      // The blocks around the bytes, as far as the file may be read and the staging goes.  With
      // no transfer left for them, they may share the last one, which then reads the bytes in
      // between as well.
      auto low           = down(begin);
      auto const stop    = c.host.empty() ? no_limit : c.host.back().offset + c.host.back().size;
      auto const bridged = stop < low && transfers(c) == reads && begin - stop <= self().bridge() &&
                           begin - stop < room - used;
      if (bridged) { low = stop; }
      // A new transfer whose run (the bytes that follow each other in the file from here) does
      // not fit what is left of the lease, but would fit a lease of its own, starts the next
      // chunk rather than being cut in two (two shorter transfers instead of one).  For a
      // planner that takes back what a chunk leaves of its lease (`whole_runs`).
      if (self().whole_runs() && !c.host.empty() && stop != low && !bridged) {
        auto run_end = std::min(up(end), request.limit);
        for (auto j = request.index + 1;
             j < request.segments.size() && run_end - low <= room - used;
             ++j) {
          auto const& next = request.segments[j];
          if (down(next.offset) > run_end) { break; }
          run_end = std::max(run_end, std::min(up(request.end_of(next)), request.limit));
        }
        if (run_end - low > room - used && run_end - low <= room) { break; }
      }
      auto const window =
        std::min<std::uint64_t>(std::min(up(end), request.limit) - low, room - used);
      if (window == 0) { break; }
      // The window is cut where a staging block ends.  Each piece is one transfer, but for a
      // first piece that goes on where the last transfer ends, in the file and in memory: that
      // one is the last transfer made longer.  A reader that scatters makes one transfer of
      // all that follows the last one in the file.
      auto const joins =
        stop == low && static_cast<std::byte*>(c.host.back().buffer) + c.host.back().size ==
                         blocks[used / block] + used % block;
      auto const pieces = (used + window - 1) / block - used / block + 1;
      auto const more   = derived_t::scatters ? std::size_t{stop != low} : pieces - joins;
      if (c.parts.size() + pieces > c.parts.capacity() || transfers(c) + more > reads) { break; }
      c.runs += more;

      auto const take = std::min<std::uint64_t>(end, low + window) - begin;
      auto skip       = begin - low;  // window bytes before the first one wanted
      auto left       = take;         // wanted bytes not placed yet
      for (std::uint64_t at = 0; at < window;) {
        auto const position = used + at;
        auto* const memory  = blocks[position / block] + position % block;
        auto const size     = std::min<std::uint64_t>(window - at, block - position % block);
        // A piece that goes on where the last transfer ends, in the file and in memory (the
        // first when it joins, a later one when two staging blocks are neighbours), is that
        // transfer made longer.
        if (!c.host.empty() && c.host.back().offset + c.host.back().size == low + at &&
            static_cast<std::byte*>(c.host.back().buffer) + c.host.back().size == memory) {
          c.host.back().size += size;
        } else {
          c.host.push_back({low + at, size, memory});
        }
        // A piece may hold nothing wanted: bytes read through to get to the range (bridge).
        if (auto const here = skip < size ? std::min<std::uint64_t>(left, size - skip) : 0;
            here != 0) {
          c.parts.push_back({dst, c.host.size() - 1, low + at + skip - c.host.back().offset, here});
          dst += here;
          left -= here;
        }
        skip -= std::min<std::uint64_t>(skip, size);
        at += size;
      }
      used += up(window);
      request.staging -= need(begin, end) - need(begin + take, end);
      request.planned += take;
    }
    return used;
  }

  /// Give @p c the next copies of @p request, whose bytes are in host memory: as many as a
  /// chunk has parts for.  They join the pass's batch like those of a chunk that was read.
  void attach(chunk& c, job& request) noexcept
  {
    c.owner = &request;
    c.host.clear();
    c.parts.clear();
    c.runs  = 0;
    c.bytes = 0;
    ++request.inflight;
    ++request.unqueued;
    while (request.copy_index < request.copies.size() && c.parts.size() < c.parts.capacity()) {
      auto const& copy = request.copies[request.copy_index++];
      if (copy.size == 0) { continue; }
      c.host.push_back({0, copy.size, const_cast<std::byte*>(copy.from)});
      c.parts.push_back({copy.to, c.host.size() - 1, 0, copy.size});
      c.bytes += copy.size;
    }
    if (request.copy_index == request.copies.size()) { _pending = request.next; }
    if (c.bytes == 0 || request.error != nullptr) {
      drop(c);
    } else if (!_copies) {
      --request.unqueued;
      request.bytes += c.bytes;
      release(c);
    } else if (passed(request)) {
      batch(c);
    } else {
      _waiting.push_back(&c);
    }
  }

  /// The read of @p c is over: its copies join the pass's batch, unless the caller's stream is
  /// not past its mark yet.
  void stage(chunk& c) noexcept
  {
    auto& request = *c.owner;
    try {
      std::ignore = std::move(c.read).get();  // each host segment's size is now the bytes read
    } catch (...) {
      fail(request, std::current_exception());
    }
    c.bytes = 0;
    if (request.error == nullptr) {
      for (auto const& p : c.parts) {
        auto const got = c.host[p.host].size;
        if (got > p.offset) { c.bytes += std::min(p.size, got - p.offset); }
      }
    }
    if (c.bytes == 0) {  // the request failed, or the file ended before these bytes
      drop(c);
      return;
    }
    if (!_copies) {  // the bytes are where they stay: the staging goes back now
      --request.unqueued;
      request.bytes += c.bytes;
      release(c);
      return;
    }
    self().detach(c.lease);  // the staging no longer needs a reader's place
    if (passed(request)) {
      batch(c);
    } else {
      _waiting.push_back(&c);
    }
  }

  /// Whether the work the caller of @p request had queued on its stream is over, so that its
  /// copies may be queued; the mark is then given up.  A status that put the GPU's context out
  /// of service fails the request.
  [[nodiscard]] bool passed(job& request) noexcept
  {
    if (request.gate == nullptr) { return true; }
    auto const status = mark_status(request.gate);
    if (status == cudaErrorNotReady) { return false; }
    if (status != cudaSuccess) { fail(request, copy_error(status)); }
    recycle(request.gate);
    request.gate = nullptr;
    return true;
  }

  /// Add the copies of @p c, whose request's stream is past its mark, to the chunks waiting to
  /// be queued.  They are for one stream.
  void batch(chunk& c) noexcept
  {
    if (c.owner->error != nullptr) {  // it failed while this chunk waited
      drop(c);
      return;
    }
    if (!_staged.empty() && _staged.front()->owner->stream != c.owner->stream) { flush(); }
    c.part_begin = _to.size();
    for (auto const& p : c.parts) {
      auto const& from = c.host[p.host];
      if (from.size <= p.offset) { continue; }  // the file ended before it
      _to.push_back(p.dst);
      _from.push_back(static_cast<std::byte const*>(from.buffer) + p.offset);
      _sizes.push_back(std::min(p.size, from.size - p.offset));
    }
    c.part_end = _to.size();
    if (_staged.empty() && holding()) { _batch_since = std::chrono::steady_clock::now(); }
    _staged.push_back(&c);
    _batch_bytes += c.bytes;
    if (_batch_bytes >= _policy.batch_bytes) { flush(); }
  }

  /// Queue the copies of the waiting chunks on their stream, in pieces of `release_bytes` or so,
  /// each with the event of its first chunk behind it, which then stands for the piece.  A
  /// request whose last copies these are has its answer.
  void flush() noexcept
  {
    if (_staged.empty()) { return; }
    auto const stream = _staged.front()->owner->stream;
    auto const limit  = _policy.release_bytes;
    for (std::size_t first = 0; first < _staged.size();) {
      // The piece: whole chunks, until it holds `limit` bytes (all of them when there is none).
      std::size_t last  = first;
      std::size_t bytes = 0;
      do {
        bytes += _staged[last]->bytes;
        if (last != first) { _staged[last - 1]->batched = _staged[last]; }
        ++last;
      } while (last < _staged.size() && (limit == 0 || bytes < limit));
      _staged[last - 1]->batched = nullptr;
      auto* const head           = _staged[first];
      auto const begin           = head->part_begin;
      auto const end             = _staged[last - 1]->part_end;
      first                      = last;

      // Part of a piece that failed may be queued all the same, and will read the staging and
      // write the destinations: its chunks wait for the event like any other.
      auto status       = enqueue(stream, begin, end - begin);
      auto const marked = cudaEventRecord(head->copied, stream);
      if (status == cudaSuccess) { status = marked; }
      if (status != cudaSuccess) { std::ignore = cudaGetLastError(); }
      std::uint64_t chunks = 0;
      for (auto* c = head; c != nullptr; c = c->batched) {
        auto& request = *c->owner;
        --request.unqueued;
        ++chunks;
        if (status == cudaSuccess) {
          request.bytes += c->bytes;
        } else {
          fail(request, copy_error(status));
        }
        tell(request);
      }
      _copy_calls.fetch_add(1, std::memory_order_relaxed);
      _copy_chunks.fetch_add(chunks, std::memory_order_relaxed);
      _copy_bytes.fetch_add(bytes, std::memory_order_relaxed);
      if (marked == cudaSuccess) {
        _copying.push_back(head);
        continue;
      }
      // Nothing to ask after: wait here for what was queued, before the staging goes back.
      std::ignore = cudaStreamSynchronize(stream);
      std::ignore = cudaGetLastError();
      for (auto* c = head; c != nullptr;) {
        auto* const next = std::exchange(c->batched, nullptr);
        release(*c);
        c = next;
      }
    }
    _staged.clear();
    _to.clear();
    _from.clear();
    _sizes.clear();
    _batch_bytes = 0;
  }

  /// The @p count copies from @p first of those of the waiting chunks, on @p stream: one call
  /// where CUDA has it, and through the copy engines (see the file comment).  Each source is
  /// read when the stream reaches its copy.
  [[nodiscard]] cudaError_t enqueue(cudaStream_t stream,
                                    std::size_t first,
                                    std::size_t count) const noexcept
  {
    if (count == 0) { return cudaSuccess; }
#if CUDART_VERSION >= 13000
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attributes.flags          = cudaMemcpyFlagPreferOverlapWithCompute;
    std::size_t from_first    = 0;  // the copy the attributes hold from: all of them
    return cudaMemcpyBatchAsync(_to.data() + first,
                                _from.data() + first,
                                _sizes.data() + first,
                                count,
                                &attributes,
                                &from_first,
                                1,
                                stream);
#else
    for (std::size_t i = first; i < first + count; ++i) {
      auto const status = cudaMemcpyAsync(_to[i], _from[i], _sizes[i], cudaMemcpyDefault, stream);
      if (status != cudaSuccess) { return status; }
    }
    return cudaSuccess;
#endif
  }

  /// Where a stream stands with the work queued ahead of @p mark, an event recorded on it:
  /// cudaSuccess once it has all run, cudaErrorNotReady while some may still run, else the
  /// status that put the GPU's context out of service.  Any other error may be earlier
  /// asynchronous work's and shows neither, so it is cleared and the work counts as running.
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
        status, std::string{"device planner: device copy: "} + cudaGetErrorString(status)));
    } catch (...) {
      return std::current_exception();
    }
  }

  /// @p request fails with @p error unless it already has, or its caller already has its
  /// answer: no more of it is started.
  void fail(job& request, std::exception_ptr error) noexcept
  {
    if (request.error != nullptr || request.told) { return; }
    request.error = std::move(error);
    if (&request == _pending) { _pending = request.next; }
  }

  void recycle(cudaEvent_t gate) noexcept
  {
    if (gate != nullptr && !_gates.enqueue(gate)) { std::ignore = cudaEventDestroy(gate); }
  }

  /// Give the caller of @p request its answer when it is due: the bytes, once the copies of its
  /// last chunk are queued; the error, once nothing of it is in flight, so that no copy still
  /// writes memory the caller takes back.
  void tell(job& request) noexcept
  {
    if (request.told) { return; }
    if (request.error != nullptr) {
      if (request.inflight != 0) { return; }
      request.done.set_exception(request.error);
    } else {
      if (request.unqueued != 0 || request.index != request.segments.size() ||
          request.copy_index != request.copies.size()) {
        return;
      }
      request.done.set_value(std::size_t{request.bytes});
    }
    request.told = true;
  }

  /// @p c ends without a copy: its read failed or found nothing, or its request failed.
  void drop(chunk& c) noexcept
  {
    --c.owner->unqueued;
    release(c);
  }

  /// @p c is over, its copies too: its staging goes back, and its request is over with its
  /// last chunk.
  void release(chunk& c) noexcept
  {
    auto* const request = c.owner;
    c.owner             = nullptr;
    if (request->budget != nullptr) { request->budget->held -= std::exchange(c.held, 0); }
    c.lease.reset();
    _idle.push_back(&c);
    --request->inflight;
    tell(*request);
    if (request->inflight != 0 || !request->told) { return; }  // not told: more of it to start
    recycle(request->gate);
    delete request;
    if (_live.fetch_sub(1, std::memory_order_release) == 1) { _live.notify_all(); }
  }

  int const _device;
  bool const _copies;                 ///< see the constructor
  device_copy_options const _policy;  ///< how the copies are grouped
  std::vector<chunk> _chunks;         ///< as many as the staging has leases
  std::vector<chunk*> _idle;          ///< not in use
  std::vector<chunk*> _reading;       ///< read in flight
  std::vector<chunk*> _waiting;       ///< read over, the caller's stream not past its mark
  std::vector<chunk*> _copying;       ///< copies queued: the first chunk of each batch
  cudaStream_t _own{nullptr};         ///< for the copies of requests on the default stream
  std::vector<chunk*> _staged;        ///< chunks whose copies are not queued yet, in order,
  std::size_t _batch_bytes{0};        ///< how much they copy,
  std::chrono::steady_clock::time_point _batch_since{};  ///< since when the first has waited,
  std::vector<void*> _to;                                ///< and the copies: their destinations,
  std::vector<void const*> _from;                        ///< where their bytes are in the staging,
  std::vector<std::size_t> _sizes;                       ///< and how many each
  job* _pending{nullptr};                ///< requests with bytes no chunk has yet, oldest first
  job* _last{nullptr};                   ///< the newest of them
  concurrent_queue<job*> _inbox;         ///< requests the worker has not seen yet
  concurrent_queue<cudaEvent_t> _gates;  ///< idle stream marks, recycled
  std::atomic<std::size_t> _live{0};     ///< requests not done
  std::atomic<std::uint64_t> _copy_calls{0};  ///< see copy_stats
  std::atomic<std::uint64_t> _copy_chunks{0};
  std::atomic<std::uint64_t> _copy_bytes{0};
};

}  // namespace detail
}  // namespace cucascade::io::driver
