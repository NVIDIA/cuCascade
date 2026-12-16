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

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/concurrent_queue.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/driver/thread_options.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

/**
 * @file cufile_driver.hpp
 * @brief cufile_reader and cufile_writer: cuFile's asynchronous calls on lanes, one worker each.
 *
 * A lane runs one segment at a time, with @c cuFileReadAsync or @c cuFileWriteAsync, so the
 * lane count is the I/O depth.  It has two CUDA streams of the driver's own, both registered
 * with cuFile (@c cuFileStreamRegister) as carrying transfers whose file offset, size and buffer
 * offset are known when they are submitted, and one of them as carrying only multiples of 4 KiB
 * as well (all four flags, 0xf).  A transfer that keeps that promise, into or out of a buffer
 * registered with cuFile (@c cufile_options::registered_buffers), runs on that one: cuFile then
 * sets nothing up per call (a few microseconds a submission).  Any other transfer runs on the
 * lane's other stream: the end of a file that is not whole blocks, and a buffer cuFile does not
 * know, which it moves through its bounce buffers (libcufile in compatibility mode does that
 * inside the call, at about 10 ms a MiB: register the buffers, or read through
 * @c cufile_device_planner).
 *
 * A driver does what a request says and nothing else: one cuFile transfer per segment, between
 * the segment's offset in the file and the segment's buffer in device memory.  It does not
 * align, split, merge or stage anything (see @c cufile_device_planner for that).
 *
 * The worker keeps the lanes busy.  While a transfer is queued or in flight it never sleeps: it
 * asks each busy lane's stream whether it has finished, starts queued segments on the lanes that
 * freed, tells the feeder how many lanes are left (@ref reap_hook), in a loop.  With nothing
 * queued and nothing in flight it sleeps on the request queue, and the next @c enqueue or
 * @c poke wakes it.
 *
 * libcufile is loaded at run time (see @c cufile::cufile_api), never linked.
 */

namespace cucascade::io::driver {

/// The segments to read into, or write from, device memory through one file's cuFile handle.
struct cufile_request {
  /// The @c CUfileHandle_t of the file, from @c cuFileHandleRegister.
  void* handle{nullptr};
  /// The stream the caller has queued its work on the buffers on (null: the default stream).
  /// The transfers start once what was queued on it when @c enqueue was called has finished, and
  /// never hold it up.
  cudaStream_t stream{nullptr};
  /// The caller's, and alive until the future is ready.  A read does not reach past the end of
  /// the file.
  std::span<segment> segments;
};

struct cufile_options {
  /// Transfers in flight at once, each on a stream of its own.
  unsigned lanes{16};
  /// The GPU of the buffers and of the requests' streams.
  int device{0};
  /// How the worker thread runs.
  thread_options thread{};
  /// Device memory the caller has registered with @c cuFileBufRegister.  cuFile takes an address
  /// inside a registered buffer only as that buffer's base and an offset, which is what a
  /// segment that lies in one of these is passed as, on the lane's aligned stream when its
  /// offsets and size are multiples of 4 KiB.  Any other buffer goes as it is and cuFile moves
  /// it through its own bounce buffers.  Registered, and alive, as long as the driver.
  ///
  /// Have one transfer at a time in flight per registered buffer: libcufile in compatibility
  /// mode mixes up the bytes of two.
  std::vector<std::span<std::byte>> registered_buffers{};
};

class cufile_driver {
 public:
  /// Finishes every request already queued, then stops the worker.
  ~cufile_driver();

  cufile_driver(cufile_driver const&)            = delete;
  cufile_driver& operator=(cufile_driver const&) = delete;

  /// Install the free-lane callback (see @ref reap_hook), once.  @p hook must outlive the driver.
  void on_reap(reap_hook hook) noexcept;

  /// Have the worker call the reap hook, waking it if it sleeps.  Any thread.  False when the
  /// queue could not grow to take the wake-up (out of memory): try again.
  [[nodiscard]] bool poke() noexcept;

  /// Transfers in flight at once.
  [[nodiscard]] unsigned lanes() const noexcept { return _lanes; }

  /**
   * @brief Queue @p request.  Never blocks; any thread.
   *
   * The future yields @c request.segments with each @c size set to the bytes moved: less than
   * asked only where a read met the end of the file.  It fails with the error of the first
   * segment that failed, once the request has nothing left in flight.
   *
   * @throws cucascade::cuda_error when the request's stream cannot be marked
   */
  [[nodiscard]] exec::semi_future<std::span<segment>> enqueue(cufile_request request);

 protected:
  /// @throws std::runtime_error when libcufile, its driver or its asynchronous calls are missing,
  ///         cucascade::cuda_error when the lanes cannot be set up, std::invalid_argument for no
  ///         lanes
  cufile_driver(bool write, cufile_options options);

 private:
  struct operation;
  struct region {
    std::uintptr_t begin;
    std::uintptr_t end;
  };

  void worker_loop();

  bool const _write;
  unsigned const _lanes;
  int const _device;
  thread_options const _thread;
  std::vector<region> _regions;  ///< the registered buffers, by address
  /// Null is the destructor's signal, the driver's own address a poke.
  blocking_concurrent_queue<operation*> _queue;
  concurrent_queue<cudaEvent_t> _events;  ///< idle stream marks, recycled
  std::optional<reap_hook> _hook;
  std::atomic<bool> _has_hook{false};
  std::atomic<int> _start{-1};  ///< -1 while the lanes are being set up, then the CUDA status
  std::thread _worker;
};

class cufile_reader final : public cufile_driver {
 public:
  explicit cufile_reader(cufile_options options = {}) : cufile_driver(false, std::move(options)) {}
};

class cufile_writer final : public cufile_driver {
 public:
  explicit cufile_writer(cufile_options options = {}) : cufile_driver(true, std::move(options)) {}
};

}  // namespace cucascade::io::driver
