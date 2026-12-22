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

#include <cucascade/error.hpp>
#include <cucascade/io/cufile/cufile_api.hpp>
#include <cucascade/io/driver/cufile_driver.hpp>
#include <cucascade/log/logging.hpp>

#include <rmm/cuda_device.hpp>

#include <sys/types.h>

#include <algorithm>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade::io::driver {

namespace {

/// What a lane's two streams are registered with cuFile as carrying.  Both: transfers whose
/// buffer offset, file offset and size are fixed when they are submitted.  The aligned one: all
/// three multiples of 4 KiB as well.
///
/// Neither is left unregistered, though cuFile would move a buffer it does not know faster on
/// such a stream: once one has carried a transfer, libcufile 1.17 in compatibility mode loses
/// the bytes of transfers on registered streams into buffers registered after another was
/// deregistered (their results still say every byte was moved).
constexpr unsigned fixed_flags = CU_FILE_STREAM_FIXED_BUF_OFFSET |
                                 CU_FILE_STREAM_FIXED_FILE_OFFSET | CU_FILE_STREAM_FIXED_FILE_SIZE;
constexpr unsigned aligned_flags = fixed_flags | CU_FILE_STREAM_PAGE_ALIGNED_INPUTS;
static_assert(aligned_flags == 0xf);

/// What cuFile moves in on the aligned streams.
constexpr std::size_t granule = 4096;

/// Times a read is submitted before its failure is the request's, as the cuFile reactor does.
constexpr std::uint8_t read_attempts = 3;

/// Requests waiting for their caller's stream that one pass of the worker asks about.
constexpr std::size_t gates_per_pass = 8;

/// A hint to the CPU that the caller is spinning.
inline void cpu_relax() noexcept
{
#if defined(__aarch64__)
  asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
  __builtin_ia32_pause();
#endif
}

/// Where work queued on @p stream stands: cudaSuccess once it has all finished, cudaErrorNotReady
/// while some may still run, else the status that put the GPU's context out of service.  Any
/// other error may be earlier asynchronous work's and shows neither, so it is cleared and the
/// stream counts as still running.
cudaError_t stream_status(cudaStream_t stream) noexcept
{
  auto const status = cudaStreamQuery(stream);
  if (status == cudaSuccess || status == cudaErrorNotReady || terminal_cuda_status(status)) {
    return status;
  }
  std::ignore = cudaGetLastError();
  return cudaErrorNotReady;
}

/// The two streams of a lane, registered with cuFile.
struct lane_streams {
  cudaStream_t aligned{nullptr};
  cudaStream_t loose{nullptr};
  bool promised{false};
  bool fixed{false};
};

/// The lane streams of drivers that are gone, by GPU, for the drivers to come.  They are never
/// deregistered: libcufile 1.17 in compatibility mode gives a deregistered stream's transfer
/// count to the stream it registers next, whose first transfer into a registered buffer then
/// moves nothing while its result says every byte was moved.
struct idle_lanes {
  std::mutex lock;
  std::vector<std::pair<int, lane_streams>> streams;
};

[[nodiscard]] idle_lanes& spare_lanes() noexcept
{
  static idle_lanes spare;
  return spare;
}

}  // namespace

/// One enqueue().
struct cufile_driver::operation {
  explicit operation(cufile_request const& request)
    : handle(request.handle),
      stream(request.stream == nullptr ? cudaStreamLegacy : request.stream),
      segments(request.segments)
  {
  }

  void* handle;
  cudaStream_t stream;
  std::span<segment> segments;
  exec::promise<std::span<segment>> done;
  operation* next{nullptr};   ///< the request queued behind this one
  cudaEvent_t gate{nullptr};  ///< where `stream` was at enqueue(), when it had work queued
  std::size_t issued{0};      ///< segments given a lane so far
  std::size_t inflight{0};    ///< of which still on one
  std::exception_ptr error;   ///< of the first segment that failed
};

cufile_driver::cufile_driver(bool write, cufile_options options)
  : _write(write),
    _lanes(options.lanes),
    _device(options.device),
    _thread(std::move(options.thread))
{
  if (_lanes == 0) { throw std::invalid_argument("cufile driver: needs at least one lane"); }
  auto const* const api = cufile::cufile_api::get();
  if (api == nullptr || !cufile::cufile_api::open_driver() ||
      !(write ? api->has_async_write : api->has_async_read)) {
    throw std::runtime_error(
      "cufile driver: libcufile, its driver or its asynchronous calls are unavailable");
  }
  for (auto const& buffer : options.registered_buffers) {
    auto const begin = reinterpret_cast<std::uintptr_t>(buffer.data());
    _regions.push_back({begin, begin + buffer.size()});
  }
  std::ranges::sort(_regions, {}, &region::begin);

  _worker = std::thread([this] { worker_loop(); });
  _start.wait(-1);
  if (auto const status = static_cast<cudaError_t>(_start.load()); status != cudaSuccess) {
    _worker.join();
    throw cuda_status_error(
      status, std::string{"cufile driver: cannot set up its lanes: "} + cudaGetErrorString(status));
  }
}

cufile_driver::~cufile_driver()
{
  while (!_queue.enqueue(nullptr)) {  // out of memory: the worker frees some as it drains
    std::this_thread::yield();
  }
  _worker.join();
}

void cufile_driver::on_reap(reap_hook hook) noexcept
{
  _hook.emplace(hook);
  _has_hook.store(true, std::memory_order_release);
}

bool cufile_driver::poke() noexcept { return _queue.enqueue(reinterpret_cast<operation*>(this)); }

exec::semi_future<std::span<segment>> cufile_driver::enqueue(cufile_request request)
{
  auto op     = std::make_unique<operation>(request);
  auto result = op->done.get_semi_future();

  // The transfers must not touch the buffers before the work the caller has queued on its
  // stream.  Mark where the stream is now; the worker starts the request once it got there.  A
  // stream with nothing queued needs no mark (the default stream is not asked: it stands for
  // every blocking stream of the device).
  auto const state =
    op->stream == cudaStreamLegacy ? cudaErrorNotReady : cudaStreamQuery(op->stream);
  if (state != cudaSuccess) {
    if (state != cudaErrorNotReady) { std::ignore = cudaGetLastError(); }
    rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{_device}};
    if (!_events.try_dequeue(op->gate)) {
      CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&op->gate, cudaEventDisableTiming));
    }
    if (auto const status = cudaEventRecord(op->gate, op->stream); status != cudaSuccess) {
      if (!_events.enqueue(op->gate)) { std::ignore = cudaEventDestroy(op->gate); }
      throw cuda_status_error(status,
                              std::string{"cufile driver: cannot mark the request's stream: "} +
                                cudaGetErrorString(status));
    }
  }
  if (!_queue.enqueue(op.get())) {
    if (op->gate != nullptr && !_events.enqueue(op->gate)) {
      std::ignore = cudaEventDestroy(op->gate);
    }
    throw std::bad_alloc();
  }
  std::ignore = op.release();  // the worker's now
  return result;
}

void cufile_driver::worker_loop()
{
  _thread.apply(_write ? "cucs-cufile-wr" : "cucs-cufile-rd");
  auto const* const api = cufile::cufile_api::get();  // there: the constructor looked

  /// One transfer at a time, segment `index` of `owner`, `moved` bytes in, on one of two
  /// streams.  cuFile is given the addresses of `size`, `file_offset`, `buffer_offset` and
  /// `result`.
  struct lane {
    cudaStream_t aligned{nullptr};  ///< carries transfers of whole 4 KiB, into registered buffers
    cudaStream_t loose{nullptr};    ///< carries any transfer
    cudaStream_t busy{nullptr};     ///< the one the transfer is on
    bool promised{false};           ///< cuFile registered `aligned` as such
    bool fixed{false};              ///< cuFile registered `loose`
    bool handed{false};             ///< its streams go to the next driver (see idle_lanes)
    operation* owner{nullptr};
    std::size_t index{0};
    std::size_t moved{0};
    std::size_t size{0};
    off_t file_offset{0};
    off_t buffer_offset{0};
    ssize_t result{0};  ///< bytes the transfer moved, or less than zero: why it failed
    std::uint8_t attempts{0};
  };
  std::vector<lane> lanes;
  std::vector<std::uint32_t> free;   // lanes not in use
  std::vector<operation*> incoming;  // requests just taken off the queue
  auto status = cudaSuccess;
  try {
    lanes.resize(_lanes);
    free.resize(_lanes);
    incoming.resize(_lanes);
    std::iota(free.begin(), free.end(), 0U);
    status = cudaSetDevice(_device);
    // Only streams libcufile itself registered are handed on: a table a test put in its place
    // gets streams of the driver's own.
    auto const kept = api == cufile::cufile_api::loaded();
    for (auto& at : lanes) {
      at.handed = kept;
      if (kept) {
        auto& spare = spare_lanes();
        std::lock_guard const guard{spare.lock};
        auto const found =
          std::ranges::find(spare.streams, _device, &std::pair<int, lane_streams>::first);
        if (found != spare.streams.end()) {
          at.aligned  = found->second.aligned;
          at.loose    = found->second.loose;
          at.promised = found->second.promised;
          at.fixed    = found->second.fixed;
          *found      = spare.streams.back();
          spare.streams.pop_back();
          continue;
        }
      }
      for (auto* const stream : {&at.loose, &at.aligned}) {
        if (status == cudaSuccess) {
          status = cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
        }
      }
      if (status != cudaSuccess || !api->has_stream_register) { continue; }
      at.fixed    = api->stream_register(at.loose, fixed_flags).err == CU_FILE_SUCCESS;
      at.promised = api->stream_register(at.aligned, aligned_flags).err == CU_FILE_SUCCESS;
    }
  } catch (std::bad_alloc const&) {
    status = cudaErrorMemoryAllocation;
  }
  auto const close = [&]() noexcept {
    for (auto const& at : lanes) {
      if (at.handed && at.aligned != nullptr && at.loose != nullptr) {
        try {
          auto& spare = spare_lanes();
          std::lock_guard const guard{spare.lock};
          spare.streams.emplace_back(_device,
                                     lane_streams{at.aligned, at.loose, at.promised, at.fixed});
          continue;
        } catch (...) {  // no memory to keep them: cuFile lets go of them after all
        }
      }
      if (at.promised) { std::ignore = api->stream_deregister(at.aligned); }
      if (at.fixed) { std::ignore = api->stream_deregister(at.loose); }
      if (at.aligned != nullptr) { std::ignore = cudaStreamDestroy(at.aligned); }
      if (at.loose != nullptr) { std::ignore = cudaStreamDestroy(at.loose); }
    }
  };
  if (status == cudaSuccess && !(lanes.back().promised && lanes.back().fixed)) {
    CUCASCADE_LOG_WARN(
      "cufile driver: cuFile did not register the lanes' streams; every transfer pays its "
      "per-call setup");
  }
  if (status != cudaSuccess) { close(); }
  _start.store(status);
  _start.notify_one();
  if (status != cudaSuccess) { return; }

  operation* head       = nullptr;  // requests with segments not on a lane yet, oldest first;
  operation* tail       = nullptr;  // only `head` can have some there already
  operation* gated      = nullptr;  // requests whose stream had work queued at enqueue(),
  operation* gated_tail = nullptr;  // oldest first
  std::size_t waiting   = 0;        // how many
  bool again            = false;    // the feeder asked to be called on the next pass too
  bool poked            = false;    // a poke has come off the queue since it was last called
  bool stopping         = false;

  auto const finish = [](operation* op) {
    if (op->error != nullptr) {
      op->done.set_exception(op->error);
    } else {
      op->done.set_value(op->segments);
    }
    delete op;
  };

  auto const fail = [this](operation* op, char const* what) {
    if (op->error != nullptr) { return; }
    op->error = std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::io_error),
                        std::string{_write ? "cufile_writer: " : "cufile_reader: "} + what));
  };

  auto const push = [](operation*& first, operation*& last, operation* op) {
    op->next                                = nullptr;
    (first == nullptr ? first : last->next) = op;
    last                                    = op;
  };

  // Submit what is left of the segment of `id` on its lane.  False when cuFile refuses it.
  auto const start = [&](std::uint32_t id) {
    auto& at         = lanes[id];
    auto const& seg  = at.owner->segments[at.index];
    auto const data  = reinterpret_cast<std::uintptr_t>(seg.buffer) + at.moved;
    at.size          = seg.size - at.moved;
    at.file_offset   = static_cast<off_t>(seg.offset + at.moved);
    at.buffer_offset = 0;
    at.result        = 0;
    // An address inside a registered buffer goes as that buffer's base and an offset, and on
    // the lane's aligned stream when it keeps what that stream promises cuFile.  Anything else
    // goes on the other: where a file ends short of a block, and a buffer cuFile does not know,
    // which it moves through its bounce buffers.
    auto base       = data;
    at.busy         = at.loose;
    auto const next = std::ranges::upper_bound(_regions, data, {}, &region::begin);
    if (next != _regions.begin() && data + at.size <= std::prev(next)->end) {
      base             = std::prev(next)->begin;
      at.buffer_offset = static_cast<off_t>(data - base);
      if (at.promised && (static_cast<std::size_t>(at.file_offset) |
                          static_cast<std::size_t>(at.buffer_offset) | at.size) %
                             granule ==
                           0) {
        at.busy = at.aligned;
      }
    }
    auto const submit = _write ? api->write_async : api->read_async;
    auto const sent   = submit(at.owner->handle,
                             reinterpret_cast<void*>(base),
                             &at.size,
                             &at.file_offset,
                             &at.buffer_offset,
                             &at.result,
                             at.busy);
    if (sent.err == CU_FILE_SUCCESS) { return true; }
    fail(at.owner, cufileop_status_error(sent.err));
    return false;
  };

  // The segment of `id` is over: free the lane, and settle the request once nothing of it is on
  // a lane and nothing more will go there.
  auto const release = [&](std::uint32_t id) {
    auto* const op                     = lanes[id].owner;
    op->segments[lanes[id].index].size = lanes[id].moved;
    lanes[id].owner                    = nullptr;
    free.push_back(id);
    --op->inflight;
    if (op->error != nullptr && op == head) { head = op->next; }  // the rest is not started
    if (op->inflight == 0 && (op->error != nullptr || op->issued == op->segments.size())) {
      finish(op);
    }
  };

  // The stream of `id` has run everything on it, or its context went out of service.
  auto const complete = [&](std::uint32_t id, cudaError_t stream) {
    auto& at          = lanes[id];
    auto* const op    = at.owner;
    auto const wanted = op->segments[at.index].size;
    if (stream != cudaSuccess) {
      fail(op, cudaGetErrorString(stream));
    } else if (at.result < 0) {
      if (!_write && ++at.attempts < read_attempts && op->error == nullptr && start(id)) { return; }
      fail(op,
           at.result == -1 ? "I/O error"
                           : cufileop_status_error(static_cast<CUfileOpError>(-at.result)));
    } else if (auto const got = static_cast<std::size_t>(at.result);
               _write && at.moved + got < wanted && op->error == nullptr) {
      // A short write goes on from the last whole granule it wrote: the lane takes aligned
      // offsets only.
      if (got >= granule) {
        at.moved += got - got % granule;
        if (start(id)) { return; }
      } else {
        fail(op, "wrote less than 4 KiB");
      }
    } else {
      at.moved += got;  // a short read met the end of the file: the segment keeps what it got
    }
    release(id);
  };

  // Start what is ready: take requests while a lane is free for one (sleeping until one arrives
  // when asked to @p wait), then give every free lane a segment, in request order.  Returns how
  // many came off the queue.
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
        } else if (op->gate != nullptr) {
          push(gated, gated_tail, op);
          ++waiting;
        } else if (op->segments.empty()) {
          finish(op);
        } else {
          push(head, tail, op);
        }
      }
    }
    while (head != nullptr && !free.empty()) {
      auto* const op   = head;
      auto const index = op->issued;
      if (++op->issued == op->segments.size()) { head = op->next; }
      if (op->segments[index].size == 0) {  // nothing to move: not cuFile's to see
        if (op->inflight == 0 && op->issued == op->segments.size()) { finish(op); }
        continue;
      }
      auto const id = free.back();
      free.pop_back();
      auto& at    = lanes[id];
      at.owner    = op;
      at.index    = index;
      at.moved    = 0;
      at.attempts = 0;
      ++op->inflight;
      if (!start(id)) { release(id); }
    }
    return taken;
  };

  for (;;) {
    // Reap: a lane whose stream has nothing left to run has finished its transfer.
    std::size_t reaped = 0;  // transfers finished and requests made ready in this pass
    auto busy          = _lanes - free.size();
    for (std::uint32_t id = 0; busy != 0; ++id) {
      if (lanes[id].owner == nullptr) { continue; }
      --busy;
      if (auto const stream = stream_status(lanes[id].busy); stream != cudaErrorNotReady) {
        complete(id, stream);
        ++reaped;
      }
    }

    // Requests waiting for their caller's stream become ready once it reached their mark.  A
    // few are asked per pass, and one that is not there yet goes to the back, so that a stream
    // that is slow holds up neither the lanes nor the requests of other streams.
    for (auto left = std::min(waiting, gates_per_pass); left != 0; --left) {
      auto* const op = gated;
      gated          = op->next;
      auto state     = cudaEventQuery(op->gate);
      if (state != cudaSuccess && state != cudaErrorNotReady) {
        // Maybe the error of earlier work, which says nothing about the mark: ask the stream.
        std::ignore = cudaGetLastError();
        state       = stream_status(op->stream);
      }
      if (state == cudaErrorNotReady) {
        push(gated, gated_tail, op);
        continue;
      }
      --waiting;
      ++reaped;
      if (!_events.enqueue(op->gate)) { std::ignore = cudaEventDestroy(op->gate); }
      op->gate = nullptr;
      if (state != cudaSuccess) {
        fail(op, cudaGetErrorString(state));
        finish(op);
      } else if (op->segments.empty()) {
        finish(op);
      } else {
        push(head, tail, op);
      }
    }

    // The worker sleeps here and nowhere else: nothing is queued, waiting or in flight, and the
    // feeder has been told of the last transfer to finish and of every poke, and has nothing to
    // poll.
    bool const idle =
      reaped == 0 && free.size() == _lanes && head == nullptr && waiting == 0 && !again && !poked;
    auto taken = drain(idle && !stopping);
    if (idle && stopping && taken == 0) { break; }

    // Tell the feeder how much room is left; what it queues is started in the same pass.  A
    // poke that comes off the queue behind the call is for the next pass: the feeder may have
    // been past what the poke is about.
    if (reaped != 0 || taken != 0 || again || poked) {
      poked = false;
      if (_has_hook.load(std::memory_order_acquire)) {
        again = (*_hook)(free.size());
        taken += drain(false);
      }
    }
    if (reaped == 0 && taken == 0) { cpu_relax(); }
  }

  cudaEvent_t mark = nullptr;
  while (_events.try_dequeue(mark)) {
    std::ignore = cudaEventDestroy(mark);
  }
  close();
}

}  // namespace cucascade::io::driver
