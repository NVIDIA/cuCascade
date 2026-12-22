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

#include "io/driver/device_planner.hpp"
#include "io/rest/staging_arena.hpp"

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/driver/segment.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>

/**
 * @file rest_device_planner.hpp
 * @brief Reads of an object into device memory: GETs into pinned staging, and device copies.
 *
 * A chunk (see device_planner.hpp) takes a lease of pinned host blocks from the staging arena,
 * has the reader fetch the bytes wanted into them, and copies them host to device.  The chunk
 * is what one copy moves, and its size has nothing to do with that of a GET: bytes that follow
 * each other in the object are one run of the chunk, into as many blocks as they fill, and the
 * reader cuts a run across the connections it has free, into GETs of the size it finds best.
 * With every connection busy, ranges a little apart share a GET, which then fetches the bytes
 * between them too: a round trip more costs more than they do.
 *
 * This header is private to the io library for as long as the staging arena is.
 */

namespace cucascade::io::driver {

struct rest_planner_options {
  /// The GPU of the destinations and of the callers' streams.
  int device{0};
  /// The staging: `slots` chunks of `max_bytes`.  `max_bytes` is the chunk, and so the most
  /// one copy to the device moves: a request is cut into chunks of that size, less where the
  /// staging is short or the request ends.  A chunk has its staging from the start of its
  /// fetch until its copy has run.  `slots` is also how many chunks can be fetching at once;
  /// where they are smaller than `max_bytes`, as many again can be copying.  0 is one for every
  /// connection of the reader.  Every slot keeps `floor_bytes` for good.
  rest::detail::staging_arena_options staging{};
  /// The most bytes between two ranges that a GET fetches through when no connection is free
  /// for a GET more.
  std::size_t bridge_bytes{512UL << 10};
  /// Give back the part of a lease its chunk does not lay out (a chunk holds as many ranges as
  /// the reader has connections for, which may be far less than the lease), so that staging is
  /// held for bytes in flight only.  False keeps whole leases until their chunks are over.
  bool trim_leases{true};
  /// With `trim_leases`: a chunk ends before a run of the object it cannot hold whole (and a
  /// chunk of its own can), rather than cutting it into two GETs.
  bool whole_runs{true};
  /// False: no copy to the device; a chunk's staging goes back as soon as its GETs are in, and
  /// the destinations are left alone.  What the GETs and the staging cost without the copies,
  /// for measurements.
  bool copy_to_device{true};
  /// How the copies to the device are grouped: a call per pass of the worker by default, or
  /// calls of `batch_bytes` and more however small the chunks (and so the leases) are, with the
  /// staging going back piece by piece as the copies run (see device_copy_options).
  device_copy_options copy{};
};

/**
 * @tparam reader_t A reader of objects: `enqueue`, `on_reap`, `poke` and `depth` as
 *                  @c rest_reader has them.
 */
template <class reader_t = rest_reader>
class rest_device_planner : private detail::device_planner<rest_device_planner<reader_t>,
                                                           rest_object const*,
                                                           rest::detail::staging_lease> {
  using planning = detail::
    device_planner<rest_device_planner<reader_t>, rest_object const*, rest::detail::staging_lease>;
  friend planning;

 public:
  using arena_type = rest::detail::staging_arena;

  /**
   * @param staging Where the staging blocks come from; it outlives the planner.
   * @param reader_args What the reader is built from.
   * @throws whatever the reader, the arena or the creation of a CUDA stream throws
   */
  template <class... reader_args_t>
  rest_device_planner(arena_type::resource_type& staging,
                      rest_planner_options const& options,
                      reader_args_t&&... reader_args)
    : planning(options.device, options.copy_to_device, options.copy),
      _reader(std::in_place, std::forward<reader_args_t>(reader_args)...),
      _arena(staging, sized(options.staging, _reader->depth())),
      _bridge(options.bridge_bytes),
      _trim_leases(options.trim_leases),
      _whole_runs(options.trim_leases && options.whole_runs)
  {
    // A lease is out while its chunk fetches and, detached, while it copies.
    this->prepare(2 * _arena.slots(), _arena.max_lease_bytes() / _arena.block_size());
    _reader->on_reap(this->_tick);
  }

  /// Finishes every request already made, then stops the reader.
  ~rest_device_planner()
  {
    this->finish();
    _reader.reset();  // its worker is gone: nothing runs the planner any more
  }

  /**
   * @brief Read @p segments of @p object, each into the device memory its @c buffer names.
   *
   * Never blocks; any thread.  The copies to the destinations are queued on @p stream (null:
   * the default stream), and the future is ready once the last of them is: the bytes are there
   * for whatever is queued on @p stream after that, and anything else waits for @p stream
   * first.  It yields the bytes those copies move: less than asked only where a segment passes
   * the end of the object.  It fails with the error of the first GET or copy that failed, once
   * nothing of the request is in flight.
   *
   * @p object and @p segments are the caller's, and alive until the future is ready; the
   * destinations, until the copies have run.
   *
   * @param keep Held until the request is over, its copies too: what keeps @p object alive,
   *             say.
   * @param budget The staging the request's chunks may hold at once (null: no bound); @p keep
   *               keeps it alive.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument when a
   *         segment with bytes to read names no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    rest_object const& object,
    std::span<segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {},
    staging_budget* budget           = nullptr)
  {
    return this->submit(&object, object.size, segments, stream, std::move(keep), budget);
  }

  /**
   * @brief Queue copies of bytes that are in pinned host memory already to the device memory
   *        each names: no staging, no read.  Never blocks; any thread.
   *
   * They are queued on @p stream behind the work the caller has there, in the calls that
   * carry the copies of the planner's reads.  The future is ready once the last of them is
   * queued, with the bytes they move.  @p copies is the caller's, alive until then.
   *
   * @param keep Held until the copies have run: what keeps the host memory as it is.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument for a
   *         copy with bytes and no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_copyv_async(
    std::span<host_copy const> copies, cudaStream_t stream, std::shared_ptr<void const> keep = {})
  {
    return this->submit_copies(copies, stream, std::move(keep));
  }

  /// What the planner has queued to the device so far.  Any thread.
  using planning::copy_stats;

  /// The reader, for what is not a read into device memory: `stat`, `tail`, `list`, `warm`.
  [[nodiscard]] reader_t& reader() noexcept { return *_reader; }

  /// The most staging bytes out in leases at once (fetching or copying) since the last call,
  /// as the worker saw it at the end of its passes; and the staging held now.  Any thread.
  [[nodiscard]] std::pair<std::size_t, std::size_t> take_staging_peak() noexcept
  {
    return {_leased_peak.exchange(0, std::memory_order_relaxed),
            _held.load(std::memory_order_relaxed)};
  }

 private:
  [[nodiscard]] static rest::detail::staging_arena_options sized(
    rest::detail::staging_arena_options options, std::size_t connections) noexcept
  {
    if (options.slots == 0) { options.slots = connections; }
    return options;
  }

  // What the planning asks of its planner (see device_planner.hpp).
  static constexpr std::size_t alignment = 1;  // a GET names any range
  static constexpr bool scatters         = true;
  [[nodiscard]] std::size_t bridge() const noexcept { return _bridge; }
  [[nodiscard]] rest::detail::staging_lease acquire(std::size_t bytes) noexcept
  {
    return _arena.acquire(bytes);
  }
  void detach(rest::detail::staging_lease& lease) noexcept { std::ignore = _arena.detach(lease); }
  void trim(rest::detail::staging_lease& lease, std::size_t bytes) noexcept
  {
    if (_trim_leases) { lease.shrink(bytes); }
  }
  [[nodiscard]] bool whole_runs() const noexcept { return _whole_runs; }
  void after_pass(bool idle) noexcept
  {
    auto const now    = _arena.stats();
    auto const leased = now.leased * _arena.block_size();
    if (leased > _leased_peak.load(std::memory_order_relaxed)) {
      _leased_peak.store(leased, std::memory_order_relaxed);  // only this thread raises it
    }
    _held.store(now.held * _arena.block_size(), std::memory_order_relaxed);
    if (idle) {
      _arena.settle();  // what a burst grew the staging by goes back
    } else {
      _arena.decay(std::chrono::steady_clock::now());
      _arena.heed();
    }
  }
  [[nodiscard]] std::size_t block_size() const noexcept { return _arena.block_size(); }
  // A GET for each range of the chunk, as far as connections are free; ranges beyond that are
  // bridged or wait for the next chunk.
  [[nodiscard]] std::size_t chunk_transfers(std::size_t free_slots) const noexcept
  {
    return free_slots;
  }
  [[nodiscard]] auto read(rest_object const* object, std::span<segment> host)
  {
    return _reader->enqueue({object, host});
  }
  [[nodiscard]] bool poke() noexcept { return _reader->poke(); }

  std::optional<reader_t> _reader;
  arena_type _arena;  ///< the worker's: touched from the reap hook only
  std::size_t const _bridge;
  bool const _trim_leases;
  bool const _whole_runs;
  std::atomic<std::size_t> _leased_peak{0};  ///< see take_staging_peak
  std::atomic<std::size_t> _held{0};
};

}  // namespace cucascade::io::driver
