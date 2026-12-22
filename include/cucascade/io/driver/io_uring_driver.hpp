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

#include <atomic>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <utility>

/**
 * @file io_uring_driver.hpp
 * @brief io_uring_reader and io_uring_writer: one ring and one worker thread each.
 *
 * A driver does what a request says and nothing else: one ring operation per segment, at the
 * segment's offset, on the segment's buffer.  It does not align, split, merge, stage or order
 * anything.  Whether the descriptor is O_DIRECT, and the alignment that needs, is the caller's.
 *
 * The worker keeps the ring full.  While a transfer is queued or in flight it never sleeps: it
 * reaps what finished, starts queued segments in the slots that freed, tells the feeder how many
 * slots are left (@ref reap_hook) and submits, in a loop.  With nothing queued and nothing in
 * flight it sleeps on the request queue, and the next @c enqueue or @c poke wakes it.
 */

namespace cucascade::io::driver {

/// The segments to read from, or write to, one open file.
struct io_uring_request {
  int fd{-1};
  /// The caller's, and alive until the future is ready.
  std::span<segment> segments;
  /// Held until the request has nothing left on the ring: what keeps @c fd open, say.
  std::shared_ptr<void const> keep{};
};

struct io_uring_options {
  /// Ring operations in flight at once.
  unsigned depth{128};
  /// How the worker thread runs.
  thread_options thread{};
};

class io_uring_driver {
 public:
  /// Finishes every request already queued, then stops the worker.
  ~io_uring_driver();

  io_uring_driver(io_uring_driver const&)            = delete;
  io_uring_driver& operator=(io_uring_driver const&) = delete;

  /// Install the free-slot callback (see @ref reap_hook), once.  @p hook must outlive the driver.
  void on_reap(reap_hook hook) noexcept;

  /// Have the worker call the reap hook, waking it if it sleeps.  Any thread.  False when the
  /// queue could not grow to take the wake-up (out of memory): try again.
  [[nodiscard]] bool poke() noexcept;

  /// Ring operations in flight at once.
  [[nodiscard]] unsigned depth() const noexcept { return _depth; }

  /**
   * @brief Queue @p request.  Never blocks; any thread.
   *
   * The future yields @c request.segments with each @c size set to the bytes moved: less than
   * asked only where a read met the end of the file.  It fails with the @c std::system_error of
   * the first segment that failed, once the request has nothing left on the ring.
   */
  [[nodiscard]] exec::semi_future<std::span<segment>> enqueue(io_uring_request request);

 protected:
  /// @throws std::system_error when the ring cannot be set up, std::invalid_argument for no depth
  io_uring_driver(bool write, io_uring_options options);

 private:
  struct operation;

  void worker_loop();

  bool const _write;
  unsigned const _depth;
  thread_options const _thread;
  /// Null is the destructor's signal, the driver's own address a poke.
  blocking_concurrent_queue<operation*> _queue;
  std::optional<reap_hook> _hook;
  std::atomic<bool> _has_hook{false};
  std::atomic<int> _start{1};  ///< 1 while the ring is being set up, then 0 or -errno
  std::thread _worker;
};

class io_uring_reader final : public io_uring_driver {
 public:
  explicit io_uring_reader(io_uring_options options = {})
    : io_uring_driver(false, std::move(options))
  {
  }
};

class io_uring_writer final : public io_uring_driver {
 public:
  explicit io_uring_writer(io_uring_options options = {})
    : io_uring_driver(true, std::move(options))
  {
  }
};

}  // namespace cucascade::io::driver
