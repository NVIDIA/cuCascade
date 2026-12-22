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
#include <cucascade/io/driver/segment.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>

/**
 * @file io_uring_device_planner.hpp
 * @brief Reads of a file into device memory: a host reader, pinned staging and device copies.
 *
 * A chunk (see device_planner.hpp) takes a lease of pinned host blocks from the staging arena,
 * has the host reader read the 4 KiB-aligned file ranges around the bytes wanted into them, one
 * read per block, and copies the bytes host to device.  The reads are aligned in the file, in
 * size and in memory, so the file may be open with O_DIRECT.
 *
 * The chunk is what one copy moves, whatever room the ring has: the reader takes the reads of a
 * whole chunk and starts those the ring has no room for as others finish.
 *
 * This header is private to the io library for as long as the staging arena is.
 */

namespace cucascade::io::driver {

struct device_planner_options {
  /// The GPU of the destinations and of the callers' streams.
  int device{0};
  /// The staging: `slots` chunks of `max_bytes`.  `max_bytes` is the chunk, and so the most
  /// one copy to the device moves: a request is cut into chunks of that size, less where the
  /// staging is short or the request ends.  A chunk has its staging from the start of its read
  /// until its copy has run.  `slots` is also how many chunks can be reading at once; where they
  /// are smaller than `max_bytes`, as many again can be copying.  0 is one for every transfer
  /// the reader runs at once, so that it is kept full by requests of a block each too.  Every
  /// slot keeps `floor_bytes` for good.
  rest::detail::staging_arena_options staging{};
};

/**
 * @tparam reader_t A host reader: `enqueue`, `on_reap`, `poke` and `depth` as @c io_uring_reader
 *                  has them.
 */
template <class reader_t>
class io_uring_device_planner : private detail::device_planner<io_uring_device_planner<reader_t>,
                                                               int,
                                                               rest::detail::staging_lease> {
  using planning =
    detail::device_planner<io_uring_device_planner<reader_t>, int, rest::detail::staging_lease>;
  friend planning;

 public:
  using arena_type = rest::detail::staging_arena;

  /**
   * @param staging Where the staging blocks come from; it outlives the planner.  Its block size
   *                is a multiple of 4 KiB.
   * @param reader_args What the reader is built from.
   * @throws whatever the reader, the arena or the creation of a CUDA stream throws
   */
  template <class... reader_args_t>
  io_uring_device_planner(arena_type::resource_type& staging,
                          device_planner_options const& options,
                          reader_args_t&&... reader_args)
    : planning(options.device),
      _reader(std::in_place, std::forward<reader_args_t>(reader_args)...),
      _arena(staging, sized(options.staging, _reader->depth()))
  {
    if (_arena.block_size() % detail::planner_alignment != 0) {
      throw std::invalid_argument("io_uring_device_planner: staging blocks must be whole 4 KiB");
    }
    // A lease is out while its chunk reads and, detached, while it copies.
    this->prepare(2 * _arena.slots(), _arena.max_lease_bytes() / _arena.block_size());
    _reader->on_reap(this->_tick);
  }

  /// Finishes every request already made, then stops the reader.
  ~io_uring_device_planner()
  {
    this->finish();
    _reader.reset();  // its worker is gone: nothing runs the planner any more
  }

  /**
   * @brief Read @p segments of @p fd, each into the device memory its @c buffer names.
   *
   * Never blocks; any thread.  The copies to the destinations are queued on @p stream (null:
   * the default stream), and the future is ready once the last of them is: the bytes are there
   * for whatever is queued on @p stream after that, and anything else waits for @p stream
   * first.  It yields the bytes those copies move: less than asked only where the file ended.
   * It fails with the error of the first read or copy that failed, once nothing of the request
   * is in flight.
   *
   * @p fd may be open with O_DIRECT or without.  @p segments is the caller's, and alive until
   * the future is ready; the destinations, until the copies have run.
   *
   * @param keep Held until the request is over, its copies too: what keeps @p fd open, say.
   * @param budget The staging the request's chunks may hold at once (null: no bound); @p keep
   *               keeps it alive.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument when a
   *         segment with bytes to read names no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    int fd,
    std::span<segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {},
    staging_budget* budget           = nullptr)
  {
    return this->submit(fd, planning::no_limit, segments, stream, std::move(keep), budget);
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

  /// The reader, for reads into host memory.
  [[nodiscard]] reader_t& reader() noexcept { return *_reader; }

 private:
  [[nodiscard]] static rest::detail::staging_arena_options sized(
    rest::detail::staging_arena_options options, std::size_t transfers) noexcept
  {
    if (options.slots == 0) { options.slots = transfers; }
    return options;
  }

  // What the planning asks of its planner (see device_planner.hpp).
  [[nodiscard]] rest::detail::staging_lease acquire(std::size_t bytes) noexcept
  {
    return _arena.acquire(bytes);
  }
  void detach(rest::detail::staging_lease& lease) noexcept { std::ignore = _arena.detach(lease); }
  void after_pass(bool idle) noexcept
  {
    if (idle) {
      _arena.settle();  // what a burst grew the staging by goes back
    } else {
      _arena.decay(std::chrono::steady_clock::now());
      _arena.heed();
    }
  }
  [[nodiscard]] std::size_t block_size() const noexcept { return _arena.block_size(); }
  // Every block of the lease: the reader starts the reads the ring has no room for as others
  // finish, so the chunk does not shrink to what the ring has free.
  [[nodiscard]] std::size_t chunk_transfers(std::size_t) const noexcept
  {
    return std::numeric_limits<std::size_t>::max();
  }
  [[nodiscard]] auto read(int fd, std::span<segment> host) { return _reader->enqueue({fd, host}); }
  [[nodiscard]] bool poke() noexcept { return _reader->poke(); }

  std::optional<reader_t> _reader;
  arena_type _arena;  ///< the worker's: touched from the reap hook only
};

}  // namespace cucascade::io::driver
