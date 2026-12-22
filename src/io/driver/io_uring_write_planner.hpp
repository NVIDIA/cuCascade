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

#include "io/driver/write_planner.hpp"
#include "io/rest/staging_arena.hpp"

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/io_uring_driver.hpp>
#include <cucascade/io/driver/planner_options.hpp>
#include <cucascade/io/driver/segment.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>

/**
 * @file io_uring_write_planner.hpp
 * @brief Writes of device memory to a local file through io_uring: pinned host staging and
 *        device-to-host copies (see write_planner.hpp for the planning).
 *
 * This header is private to the io library.
 */

namespace cucascade::io::driver {

class io_uring_write_planner
  : private detail::write_planner<io_uring_write_planner, int, rest::detail::staging_lease> {
  using planning = detail::write_planner<io_uring_write_planner, int, rest::detail::staging_lease>;
  friend planning;

 public:
  using arena_type = rest::detail::staging_arena;

  /**
   * @param staging Where the staging blocks come from; it outlives the planner.  Its block size
   *                is a multiple of 4 KiB.
   * @param options The GPU of the sources and of the callers' streams, and the staging: a chunk
   *                is `staging.max_bytes` at most, and `staging.slots` (0: the ring's depth) of
   *                them are out at once.
   * @throws whatever the writer, the arena or the creation of a CUDA stream or event throws
   */
  io_uring_write_planner(arena_type::resource_type& staging,
                         device_planner_options const& options,
                         io_uring_options ring)
    : planning(options.device),
      _writer(std::in_place, std::move(ring)),
      _arena(staging, sized(options.staging, _writer->depth()))
  {
    if (_arena.block_size() % alignment != 0) {
      throw std::invalid_argument("io_uring_write_planner: staging blocks must be whole 4 KiB");
    }
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    try {
      prepare(_arena.slots(), _arena.max_lease_bytes() / _arena.block_size());
    } catch (...) {
      destroy();
      throw;
    }
    _writer->on_reap(_tick);
  }

  /// Finishes every request already made, then stops the writer.
  ~io_uring_write_planner()
  {
    finish();
    _writer.reset();  // its worker is gone: nothing runs the planner any more
    int caller       = -1;
    bool const moved = cudaGetDevice(&caller) == cudaSuccess && caller != _device &&
                       cudaSetDevice(_device) == cudaSuccess;
    destroy();
    if (moved) { std::ignore = cudaSetDevice(caller); }
  }

  /**
   * @brief Write @p segments to @p fd, each from the device memory its @c buffer names.
   *
   * Never blocks; any thread.  The sources are read on @p stream (null: the default stream),
   * behind the work the caller has queued there.  The future is ready once the bytes are
   * written, with how many, and fails with the error of the first copy or write that failed,
   * once nothing of the request is in flight.  @p segments is copied; the sources are the
   * caller's, and alive and unchanged until the future is ready.  See write_planner.hpp for
   * the blocks a request writes.
   *
   * @param keep Held until the request is over: what keeps @p fd open, say.
   * @param budget The staging the request's chunks may hold at once (null: no bound); @p keep
   *               keeps it alive.  Not one a read planner counts in.
   * @throws cucascade::cuda_error when @p stream cannot be marked, std::invalid_argument for a
   *         segment with bytes and no memory, std::bad_alloc
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    int fd,
    std::span<segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep = {},
    staging_budget* budget           = nullptr)
  {
    return submit(fd, segments, stream, std::move(keep), budget);
  }

  /// The writer, for writes of host memory.
  [[nodiscard]] io_uring_writer& writer() noexcept { return *_writer; }

 private:
  [[nodiscard]] static rest::detail::staging_arena_options sized(
    rest::detail::staging_arena_options options, std::size_t transfers) noexcept
  {
    if (options.slots == 0) { options.slots = transfers; }
    return options;
  }

  // What the planning asks of its planner (see write_planner.hpp).
  [[nodiscard]] rest::detail::staging_lease acquire(std::size_t bytes) noexcept
  {
    return _arena.acquire(bytes);
  }
  [[nodiscard]] std::size_t block_size() const noexcept { return _arena.block_size(); }
  static void shrink(rest::detail::staging_lease& lease, std::size_t bytes) noexcept
  {
    lease.shrink(bytes);
  }
  static void zero(std::byte* to, std::size_t bytes, cudaStream_t /*stream*/) noexcept
  {
    std::memset(to, 0, bytes);
  }
  [[nodiscard]] auto write(int fd, std::span<segment> staged)
  {
    return _writer->enqueue({fd, staged});
  }
  void after_pass(bool idle) noexcept
  {
    if (idle) {
      _arena.settle();  // what a burst grew the staging by goes back
    } else {
      _arena.decay(std::chrono::steady_clock::now());
      _arena.heed();
    }
  }
  [[nodiscard]] bool poke() noexcept { return _writer->poke(); }

  std::optional<io_uring_writer> _writer;
  arena_type _arena;  ///< the worker's: touched from the reap hook only
};

}  // namespace cucascade::io::driver
