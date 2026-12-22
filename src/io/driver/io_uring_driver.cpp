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

#include <cucascade/io/driver/io_uring_driver.hpp>

#include <liburing.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io::driver {

namespace {

/// Most bytes one ring operation asks for.  The kernel moves less than 2 GiB per call anyway;
/// a larger segment continues like any short transfer.
constexpr std::size_t max_transfer = std::size_t{1} << 30;

/// Times one segment is reissued after the kernel said "interrupted" or "try again".
constexpr std::uint8_t max_retries = 16;

/// A hint to the CPU that the caller is spinning.
inline void cpu_relax() noexcept
{
#if defined(__aarch64__)
  asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

/// A ring that belongs to the calling thread.  Completions are delivered when the thread looks
/// for them, never by interrupting it, and the kernel flags pending ones in memory the thread
/// can see, so looking costs a system call only when there is something to collect.
int open_ring(io_uring& ring, unsigned depth) noexcept
{
  io_uring_params params{};
  params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
                 IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
  auto rc = io_uring_queue_init_params(depth, &ring, &params);
  if (rc == -EINVAL) { rc = io_uring_queue_init(depth, &ring, 0); }  // a kernel before 6.1
  if (rc == 0) { std::ignore = io_uring_register_ring_fd(&ring); }   // saves a lookup per call
  return rc;
}

}  // namespace

/// One enqueue().
struct io_uring_driver::operation {
  operation(int file, std::span<segment> list, std::shared_ptr<void const> held)
    : fd(file), segments(list), keep(std::move(held))
  {
  }

  int fd;
  std::span<segment> segments;
  std::shared_ptr<void const> keep;
  exec::promise<std::span<segment>> done;
  operation* next{nullptr};  ///< the request queued behind this one
  std::size_t issued{0};     ///< segments put on the ring so far
  std::size_t inflight{0};   ///< of which still there
  int error{0};              ///< errno of the first segment that failed
};

io_uring_driver::io_uring_driver(bool write, io_uring_options options)
  : _write(write), _depth(options.depth), _thread(std::move(options.thread))
{
  if (_depth == 0) { throw std::invalid_argument("io_uring driver: depth must be positive"); }
  _worker = std::thread([this] { worker_loop(); });
  _start.wait(1);
  if (auto const rc = _start.load(); rc != 0) {
    _worker.join();
    throw std::system_error(-rc, std::generic_category(), "io_uring driver: no ring");
  }
}

io_uring_driver::~io_uring_driver()
{
  while (!_queue.enqueue(nullptr)) {  // out of memory: the worker frees some as it drains
    std::this_thread::yield();
  }
  _worker.join();
}

void io_uring_driver::on_reap(reap_hook hook) noexcept
{
  _hook.emplace(hook);
  _has_hook.store(true, std::memory_order_release);
}

bool io_uring_driver::poke() noexcept { return _queue.enqueue(reinterpret_cast<operation*>(this)); }

exec::semi_future<std::span<segment>> io_uring_driver::enqueue(io_uring_request request)
{
  auto op     = std::make_unique<operation>(request.fd, request.segments, std::move(request.keep));
  auto result = op->done.get_semi_future();
  if (!_queue.enqueue(op.get())) { throw std::bad_alloc(); }
  std::ignore = op.release();  // the worker's now
  return result;
}

void io_uring_driver::worker_loop()
{
  _thread.apply(_write ? "cucs-uring-wr" : "cucs-uring-rd");

  /// One ring operation: segment `index` of `owner`, `moved` bytes in.
  struct slot {
    operation* owner{nullptr};
    std::size_t index{0};
    std::size_t moved{0};
    std::uint8_t retries{0};
  };
  std::vector<slot> slots;
  std::vector<std::uint32_t> free;      // slots not in use
  std::vector<operation*> incoming;     // requests just taken off the queue
  std::vector<io_uring_cqe*> finished;  // completions just taken off the ring
  io_uring ring{};
  int rc = 0;
  try {
    slots.resize(_depth);
    free.resize(_depth);
    incoming.resize(_depth);
    finished.resize(_depth);
    std::iota(free.begin(), free.end(), 0U);
    rc = open_ring(ring, _depth);
  } catch (std::bad_alloc const&) {
    rc = -ENOMEM;
  }
  _start.store(rc);
  _start.notify_one();
  if (rc != 0) { return; }

  operation* head = nullptr;  // requests with segments not on the ring yet, oldest first;
  operation* tail = nullptr;  // only `head` can have some there already
  int broken      = 0;        // errno that took the ring out of service
  bool again      = false;    // the feeder asked to be called on the next pass too
  bool poked      = false;    // a poke has come off the queue since the feeder was last called
  bool stopping   = false;

  auto const finish = [this](operation* op) {
    if (op->error != 0) {
      op->done.set_exception(std::system_error(
        op->error, std::generic_category(), _write ? "io_uring_writer" : "io_uring_reader"));
    } else {
      op->done.set_value(op->segments);
    }
    delete op;
  };

  // Queue the ring operation of `id`: what is left of its segment.  A slot has at most one entry
  // queued, so the submission queue always has room.
  auto const issue = [&](std::uint32_t id) {
    auto& at          = slots[id];
    auto const& seg   = at.owner->segments[at.index];
    auto* const data  = static_cast<std::byte*>(seg.buffer) + at.moved;
    auto const size   = static_cast<unsigned>(std::min(seg.size - at.moved, max_transfer));
    auto const offset = seg.offset + at.moved;
    auto* const sqe   = io_uring_get_sqe(&ring);
    if (_write) {
      io_uring_prep_write(sqe, at.owner->fd, data, size, offset);
    } else {
      io_uring_prep_read(sqe, at.owner->fd, data, size, offset);
    }
    io_uring_sqe_set_data64(sqe, id);
  };

  // The segment of `id` is over: free the slot, and settle the request once nothing of it is on
  // the ring and nothing more will go there.
  auto const release = [&](std::uint32_t id) {
    auto* const op                     = slots[id].owner;
    op->segments[slots[id].index].size = slots[id].moved;
    slots[id].owner                    = nullptr;
    free.push_back(id);
    --op->inflight;
    if (op->error != 0 && op == head) { head = op->next; }  // its other segments are not started
    if (op->inflight == 0 && (op->error != 0 || op->issued == op->segments.size())) { finish(op); }
  };

  auto const complete = [&](std::uint32_t id, int result) {
    auto& at          = slots[id];
    auto* const op    = at.owner;
    auto const wanted = op->segments[at.index].size;
    if (result > 0) { at.moved += static_cast<std::size_t>(result); }
    if (op->error == 0) {
      bool const again = (result == -EINTR || result == -EAGAIN) && at.retries++ < max_retries;
      if (again || (result > 0 && at.moved < wanted)) {  // short or interrupted: go on from here
        issue(id);
        return;
      }
      if (result < 0) {
        op->error = -result;
      } else if (result == 0 && _write && at.moved < wanted) {
        op->error = EIO;  // a write that moves nothing
      }  // a read that moves nothing met the end of the file: the segment keeps what it got
    }
    release(id);
  };

  // Start what is queued: take requests while a slot is free for one (sleeping until one
  // arrives when asked to @p wait), then fill the ring, one slot per segment, in request order.
  // Returns how many came off the queue.
  auto const drain = [&](bool wait) {
    std::size_t taken = 0;
    if (head == nullptr && !free.empty()) {
      taken = wait ? _queue.wait_dequeue_bulk(incoming.data(), free.size())
                   : _queue.try_dequeue_bulk(incoming.data(), free.size());
      for (std::size_t i = 0; i < taken; ++i) {
        auto* const op = incoming[i];
        if (op == nullptr) {
          stopping = true;
        } else if (op == reinterpret_cast<operation*>(this)) {
          poked = true;  // it is here to get the hook called
        } else if (broken != 0 || op->segments.empty()) {
          op->error = broken;
          finish(op);
        } else {
          (head == nullptr ? head : tail->next) = op;
          tail                                  = op;
        }
      }
    }
    while (head != nullptr && !free.empty()) {
      auto const id = free.back();
      free.pop_back();
      slots[id] = slot{.owner = head, .index = head->issued};
      ++head->inflight;
      issue(id);
      if (++head->issued == head->segments.size()) { head = head->next; }
    }
    return taken;
  };

  for (;;) {
    // Reap: finished segments give their slots back, short ones go on.
    unsigned reaped = 0;
    if (broken == 0) {
      reaped = io_uring_peek_batch_cqe(&ring, finished.data(), _depth);
      for (unsigned i = 0; i < reaped; ++i) {
        complete(static_cast<std::uint32_t>(finished[i]->user_data), finished[i]->res);
      }
      io_uring_cq_advance(&ring, reaped);
    }

    // The worker sleeps here and nowhere else: nothing is queued, nothing is in flight, and the
    // feeder has been told of the last transfer to finish and of every poke, and has nothing to
    // poll.
    bool const idle = reaped == 0 && free.size() == _depth && head == nullptr && !again && !poked;
    auto taken      = drain(idle && !stopping);
    if (idle && stopping && taken == 0) { break; }

    // Tell the feeder how much room is left; what it queues goes out in the same submission.  A
    // poke that comes off the queue behind the call is for the next pass: the feeder may have
    // been past what the poke is about.
    if (reaped != 0 || taken != 0 || again || poked) {
      poked = false;
      if (_has_hook.load(std::memory_order_acquire)) {
        again = (*_hook)(free.size());
        taken += drain(false);
      }
    }

    if (broken == 0 && io_uring_sq_ready(&ring) != 0) {
      auto const sent = io_uring_submit(&ring);
      if (sent < 0 && sent != -EINTR && sent != -EAGAIN && sent != -EBUSY) {
        // The ring is out of service.  Fail what is on it and what waits for it; requests that
        // arrive later fail on arrival.  The kernel may still be moving bytes of the failed
        // segments: it is done with them once the driver is destroyed.
        broken = -sent;
        for (std::uint32_t id = 0; id < _depth; ++id) {
          if (auto* const op = slots[id].owner; op != nullptr) {
            if (op->error == 0) { op->error = broken; }
            release(id);
          }
        }
        while (head != nullptr) {
          auto* const op = head;
          head           = op->next;
          op->error      = broken;
          finish(op);
        }
      }
    } else if (reaped == 0 && taken == 0) {
      cpu_relax();
    }
  }
  io_uring_queue_exit(&ring);
}

}  // namespace cucascade::io::driver
