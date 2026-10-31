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

#include "io/rest/errc.hpp"
#include "io/rest/net/uring_transport.hpp"
#include "io/rest/staging_arena.hpp"
#include "io/rest/write/s3_call.hpp"
#include "io/rest/write/upload.hpp"

#include <cucascade/cuda/event.hpp>
#include <cucascade/error.hpp>
#include <cucascade/io/execution/request_state.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/tiered_queue.hpp>

#include <cuda_runtime_api.h>

#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

/**
 * @file reactor_worker.hpp
 * @brief The REST reactor's worker (internal): the per-thread scheduler state of
 *        rest_reactor.cpp (reads, control plane, pool upkeep, the execution contract) and
 *        rest_reactor_write.cpp (S3 writes), the control-plane job and the intake it serves, and
 *        the shared helpers of both.
 */

namespace cucascade::io::rest {

using clock_type = std::chrono::steady_clock;

namespace detail {

/// Presigned-URL TTL for one attempt: the whole-request timeout plus clock-skew headroom.
inline std::chrono::seconds presign_ttl(config const& cfg) noexcept
{
  long const base = cfg.request_timeout_s > 0 ? cfg.request_timeout_s + 60 : 300;
  return std::chrono::seconds{base};
}

/// Whole-exchange bound of a control-plane request (HEAD / probe / LIST / warm-up).
inline std::chrono::milliseconds control_timeout(config const& cfg) noexcept
{
  return std::chrono::milliseconds{cfg.request_timeout_s > 0 ? cfg.request_timeout_s * 1000 : 0};
}

/// HTTP statuses worth retrying (transient server / throttling).  Permanent 5xx (501, 505, ...)
/// are not: they would burn the retry budget on an error that cannot succeed.
inline bool is_retriable_status(unsigned status) noexcept
{
  return status == 408 || status == 429 || status == 500 || status == 502 || status == 503 ||
         status == 504;
}

/// Transport failures worth retrying (libcurl's COULDNT_CONNECT / RESOLVE / OPERATION_TIMEDOUT /
/// GOT_NOTHING / RECV_ERROR / SEND_ERROR / PARTIAL_FILE / SSL_CONNECT_ERROR equivalents).
/// Verification failures, malformed or unsupported HTTP and policy errors are final.
inline bool is_retriable(std::error_code ec) noexcept
{
  if (!ec) { return false; }
  if (ec.category() == error_category()) {
    switch (static_cast<errc>(ec.value())) {
      case errc::dns_failed:
      case errc::connect_failed:
      case errc::connect_timeout:
      case errc::tls_handshake_failed:
      case errc::tls_protocol_error:
      case errc::tls_bad_record_mac:
      case errc::stale_connection:
      case errc::http_length_mismatch:
      case errc::request_timeout:
      case errc::io_error: return true;
      default: return false;
    }
  }
  if (ec.category() == std::system_category() || ec.category() == std::generic_category()) {
    switch (ec.value()) {
      case EINVAL:
      case EBADF:
      case ENOMEM:
      case EFAULT: return false;
      default: return true;
    }
  }
  return false;
}

/// Backoff before the next attempt: a numeric Retry-After (capped at 30 s) when present and
/// honoured, else exponential base << attempt plus uniform jitter.
inline std::chrono::milliseconds compute_backoff(std::size_t attempt,
                                                 http::response_meta const& meta,
                                                 config const& cfg)
{
  if (cfg.honor_retry_after && meta.retry_after_present) {
    return std::min(std::chrono::milliseconds{meta.retry_after_ms},
                    std::chrono::milliseconds{30'000});
  }
  std::size_t const shift = std::min<std::size_t>(attempt, 16);
  auto const base         = cfg.retry_backoff_base * (std::size_t{1} << shift);
  std::chrono::milliseconds jitter{0};
  if (cfg.retry_jitter.count() > 0) {
    thread_local std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<long> dist(0, static_cast<long>(cfg.retry_jitter.count()));
    jitter = std::chrono::milliseconds{dist(rng)};
  }
  return base + jitter;
}

/// Never throws: when building the exception itself fails (allocation), that failure is the
/// error delivered, so completion paths cannot lose the job they are completing.
inline std::exception_ptr canceled_exception(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled), what));
  } catch (...) {
    return std::current_exception();
  }
}

/// A std::runtime_error, or the allocation failure that prevented building it.
inline std::exception_ptr runtime_error_ptr(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(std::runtime_error(what));
  } catch (...) {
    return std::current_exception();
  }
}

/// An error of the execution contract, or the allocation failure that prevented building it.
inline std::exception_ptr exec_error(io_exec_errc code, char const* what) noexcept
{
  try {
    return make_exec_error(code, what);
  } catch (...) {
    return std::current_exception();
  }
}

/// A reactor error as the exception an operation of the execution contract is completed with.
inline std::exception_ptr to_exception(grouped_coordinator::error_type const& error) noexcept
{
  try {
    if (auto const* thrown = std::get_if<std::exception_ptr>(&error)) {
      return *thrown != nullptr ? *thrown : runtime_error_ptr("rest_reactor: unknown I/O error");
    }
    if (auto const* status = std::get_if<cudaError_t>(&error)) {
      return std::make_exception_ptr(cuda_status_error(
        *status, std::string("rest_reactor: CUDA error: ") + cudaGetErrorString(*status)));
    }
    return std::make_exception_ptr(
      std::system_error(std::get<std::error_code>(error), "rest_reactor"));
  } catch (...) {
    return std::current_exception();
  }
}

/// Grow @p v ahead of a push_back that must not fail: the growth throws while the caller still
/// owns the element, and the push itself then cannot (no reallocation, nothrow move).
template <typename T>
void reserve_one_more(std::vector<T>& v)
{
  static_assert(std::is_nothrow_move_constructible_v<T>);
  if (v.size() == v.capacity()) { v.reserve(std::max<std::size_t>(8, v.capacity() * 2)); }
}

inline file_descriptor make_event_fd()
{
  int const fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (fd < 0) { throw std::system_error(errno, std::system_category(), "rest: eventfd"); }
  return file_descriptor{fd};
}

/// The HTTP method token of @p m for the transport's request head.
inline http::method http_method_of(request_method m) noexcept
{
  switch (m) {
    case request_method::GET: return http::method::get;
    case request_method::HEAD: return http::method::head;
    case request_method::PUT: return http::method::put;
    case request_method::POST: return http::method::post;
    case request_method::DELETE: return http::method::delete_;
  }
  return http::method::get;
}

}  // namespace detail

// =================================================================================================
// worker-side state shared with callers
// =================================================================================================

struct rest_reactor::control_job {
  /// Released with the job: a footer probe's budget reservation, set by the caller before the
  /// job is posted (never touched by the worker).  Declared first, so it is destroyed last:
  /// the response storage it accounts for (`result`) is freed before the credit returns.
  std::shared_ptr<void> retained;

  /// @c abort: DELETE <key>?uploadId=U (AbortMultipartUpload, best effort, one attempt);
  /// @c delete_object: DELETE <key> (DeleteObject, retried like the other control jobs).  Both are
  /// signed through @c request_authorizer::authorize_request from @c method / @c query like any
  /// other object-level request.
  enum class kind : std::uint8_t { head, probe, list, warm, abort, delete_object };
  kind k{kind::head};
  object_ref object;
  request_method method{request_method::GET};  ///< abort / delete: the signed request's method
  bool has_body{false};                        ///< abort / delete: the request carries a body
  std::string bucket;                          ///< list / warm
  std::string query;  ///< list / warm: canonical query; abort: the sub-resource query
  std::size_t probe_bytes{0};
  int slot{-1};                  ///< warm: the slot it runs on
  bool fresh_connection{false};  ///< warm-up: close an idle connection in the slot first
  /// warm: the lease whose connections it prepares (it runs on one of the lease's units).
  std::shared_ptr<io::detail::lease_state> lease;
  std::size_t tag{0};  ///< caller's bookkeeping (batch entry index)
  std::size_t attempt{0};
  bool stale_retried{false};
  /// Started only when no data work is waiting (@c io_priority::low deletes): queued behind reads
  /// and writes instead of ahead of them like the blocking control-plane calls.
  bool background{false};
  std::atomic<bool> canceled{false};

  // outcome (written by the worker before `done`)
  net::exchange_result result;
  std::error_code ec;  ///< final transport failure
  bool exhausted{false};
  std::string last_error;
  std::exception_ptr error;  ///< authorizer / setup failure, or cancellation

  /// Called on the worker thread once the job is done (after `done` is published).
  std::function<void(std::shared_ptr<control_job> const&)> on_done;

  std::mutex m;
  std::condition_variable cv;
  bool done{false};

  void wait()
  {
    std::unique_lock lock{m};
    cv.wait(lock, [&] { return done; });
  }
};

namespace detail {

/// Publish @p job as done and run its completion hook (worker thread, or the thread that
/// closes an intake).
inline void complete_job(std::shared_ptr<rest_reactor::control_job> const& job) noexcept
{
  {
    std::lock_guard lock{job->m};
    job->done = true;
  }
  job->cv.notify_all();
  if (job->on_done) {
    try {
      job->on_done(job);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the batch owner records its own errors
    }
  }
}

}  // namespace detail

/// Reads of the execution contract waiting in a queue.  A list, so that they move between
/// queues by splicing: only the submitter allocates (its one node, before anything is published).
using exec_list = std::list<std::shared_ptr<rest_reactor::exec_read>>;
/// The same for writes of the execution contract on their way to the worker.
using exec_write_list = std::list<std::shared_ptr<rest_reactor::exec_write>>;

struct rest_reactor::intake {
  file_descriptor wakeup{detail::make_event_fd()};
  tiered_blocking_queue<std::unique_ptr<grouped_io_request>> requests;
  /// Write and flush requests: their own queue, so they are expanded whatever read backlog
  /// waits in `requests`.
  tiered_blocking_queue<std::unique_ptr<grouped_io_request>> writes;
  std::mutex control_mtx;
  std::deque<std::shared_ptr<control_job>> controls;
  /// Write work parked on an object by this reactor and handed back by another reactor's
  /// settlement (guarded by control_mtx).
  std::deque<std::pair<std::shared_ptr<detail::upload_session>, detail::parked_write>> resumed;
  std::deque<std::shared_ptr<control_job>> background_controls;  ///< control_job::background
  /// Reads accepted through the reactor's rx_context, in arrival order.
  std::mutex exec_mtx;
  exec_list exec;
  /// Writes accepted through the reactor's tx_context, in arrival order, and the ones whose
  /// extents all settled and that now commit (guarded by exec_mtx).
  exec_write_list exec_writes;
  bool exec_closed{false};  ///< guarded by exec_mtx: no more reads or writes are accepted
  std::atomic<bool> warm_requested{false};
  /// A caller canceled control jobs that may be in flight: the worker aborts their exchanges.
  std::atomic<bool> abort_requested{false};
  /// A caller asked for the pinned staging back (rest_reactor::trim_staging).
  std::atomic<bool> trim_requested{false};
  std::mutex warm_mtx;
  std::string warm_bucket;
  // Guarded by warm_mtx, with warm_requested: what the next warm-up covers.
  bool warm_all{false};       ///< every idle slot, each on a fresh connection (warmup(bucket))
  std::size_t warm_units{0};  ///< connections wanted through the execution contract
  std::shared_ptr<io::detail::lease_state> warm_lease;  ///< the lease whose units to prepare

  void interrupt() noexcept
  {
    std::uint64_t one = 1;
    std::ignore       = ::write(wakeup.get(), &one, sizeof(one));
  }

  bool closed{false};  ///< guarded by control_mtx: no more control jobs are accepted

  /// Ask the worker to abort the exchanges of canceled control jobs.  Never allocates.
  void request_abort() noexcept
  {
    abort_requested.store(true, std::memory_order_release);
    interrupt();
  }

  bool take_control(std::shared_ptr<control_job>& out, bool background = false)
  {
    std::lock_guard lock{control_mtx};
    auto& queue = background ? background_controls : controls;
    if (queue.empty()) { return false; }
    out = std::move(queue.front());
    queue.pop_front();
    return true;
  }

  [[nodiscard]] bool has_control(bool background = false)
  {
    std::lock_guard lock{control_mtx};
    return !(background ? background_controls : controls).empty();
  }

  /// Queue the read in @p node (a one-element list).  False once the intake is closed: @p node
  /// is untouched.  Allocates nothing.
  bool post_exec(exec_list& node) noexcept
  {
    {
      std::lock_guard lock{exec_mtx};
      if (exec_closed) { return false; }
      exec.splice(exec.end(), node);
    }
    interrupt();
    return true;
  }

  /// Move every queued read to the end of @p out.  With @p close, refuse further ones.
  void take_exec(exec_list& out, bool close = false) noexcept
  {
    std::lock_guard lock{exec_mtx};
    if (close) { exec_closed = true; }
    out.splice(out.end(), exec);
  }

  /// Queue the write in @p node (a one-element list): a new one, or one that is ready to commit.
  /// False once the intake is closed: @p node is untouched.  Allocates nothing.
  bool post_exec_write(exec_write_list& node) noexcept
  {
    {
      std::lock_guard lock{exec_mtx};
      if (exec_closed) { return false; }
      exec_writes.splice(exec_writes.end(), node);
    }
    interrupt();
    return true;
  }

  /// Move every queued write to the end of @p out.  With @p close, refuse further ones.
  void take_exec_writes(exec_write_list& out, bool close = false) noexcept
  {
    std::lock_guard lock{exec_mtx};
    if (close) { exec_closed = true; }
    out.splice(out.end(), exec_writes);
  }

  /// Queue @p job.  False once the intake is closed (the job is untouched).
  bool post_control(std::shared_ptr<control_job> job)
  {
    {
      std::lock_guard lock{control_mtx};
      if (closed) { return false; }
      auto& queue = job != nullptr && job->background ? background_controls : controls;
      queue.push_back(std::move(job));
    }
    interrupt();
    return true;
  }

  /// Refuse further control jobs and fail the queued ones with @p error.  Takes them one at a
  /// time (completed outside the lock) rather than swapping into a temporary deque, whose
  /// construction allocates: this runs on cleanup paths, including after an allocation failure.
  void close(std::exception_ptr const& error) noexcept
  {
    {
      std::lock_guard lock{control_mtx};
      closed = true;
    }
    for (;;) {
      std::shared_ptr<control_job> job;
      {
        std::lock_guard lock{control_mtx};
        auto& queue = controls.empty() ? background_controls : controls;
        if (queue.empty()) { return; }
        job = std::move(queue.front());
        queue.pop_front();
      }
      if (job == nullptr) { continue; }
      job->error = error;
      detail::complete_job(job);
    }
  }
};

// =================================================================================================
// reactor_worker: the per-worker state (one per worker thread)
// =================================================================================================

/// The worker loop of a reactor (or of a private helper serving control-plane jobs while the
/// reactor is not running).  Thread-confined.
class reactor_worker {
 public:
  reactor_worker(rest_reactor& r, rest_reactor::intake& in, bool private_mode);
  ~reactor_worker();

  reactor_worker(reactor_worker const&)            = delete;
  reactor_worker& operator=(reactor_worker const&) = delete;

  void run(std::stop_token const& stop);

  using exec_read  = rest_reactor::exec_read;
  using exec_write = rest_reactor::exec_write;

  /// One physical GET (the retry envelope around a backend-neutral operation).  Public for
  /// @c rest_reactor::exec_read, which builds the GETs of a read when it is accepted.
  struct data_op {
    object_ref object;
    std::unique_ptr<io_op_request> op;
    std::size_t attempt{0};
    std::size_t auth_attempt{0};
    bool needs_staging{false};
    bool stale_retried{false};
    bool fresh{false};  ///< the free stale-connection retry: run on a fresh connection
    std::size_t logical_bytes{0};
    /// Pinned staging of a staged read, held only while the GET occupies a connection or its
    /// device copy is pending: a retry gives it back for the backoff and takes it again.
    detail::staging_lease lease;
    /// A GET of a read of the execution contract: the read it belongs to (set when it is issued,
    /// so a read does not own itself through the GETs it has not issued) and its index in the
    /// read's plan.  Such a GET has no coordinator, staging or device copy: its bytes go to the
    /// storage the submitter attached and its outcome to @c exec->state.
    std::shared_ptr<exec_read> exec;
    std::size_t exec_index{0};
    /// The connection it occupies, SIZE_MAX while it waits (fresh, or for a retry).
    std::size_t slot{SIZE_MAX};

    [[nodiscard]] bool is_device() const noexcept
    {
      return op != nullptr && op->device_copy != nullptr;
    }
  };

  /// Report every GET of @p entry that was not issued as dropped, and deliver the read if that
  /// was the last thing it waited for.  @p entry must be in no queue.  Also used without a
  /// worker, for reads queued on a reactor whose worker could not start.
  static void drop_exec(std::shared_ptr<exec_read> const& entry,
                        std::exception_ptr const& error) noexcept;
  /// Complete the operation of @p entry once every GET of it was reported.  At most once.
  static void deliver_exec(std::shared_ptr<exec_read> const& entry) noexcept;
  /// End @p entry, a write of the execution contract no worker will run (or run further), with
  /// @p error: every operation of it not handed to the write path yet fails with it.  Also used
  /// without a worker.
  static void drop_exec_write(std::shared_ptr<exec_write> const& entry,
                              std::exception_ptr const& error) noexcept;
  /// Fail the write work handed back to @p in that no worker will run (the reactor never
  /// started).
  static void fail_handed_back(rest_reactor::intake& in, std::error_code ec) noexcept;

 private:
  using control_job = rest_reactor::control_job;
  using lease_state = io::detail::lease_state;

  /// Runnable work: a data GET, a control-plane job or an S3 write call, with the ledger unit it
  /// was given once it was picked to start (none while it waits in a queue).
  struct work {
    std::unique_ptr<data_op> data;
    std::shared_ptr<control_job> ctl;
    std::unique_ptr<detail::s3_call> call;
    unit_source unit{unit_source::none};
    explicit operator bool() const noexcept
    {
      return data != nullptr || ctl != nullptr || call != nullptr;
    }
  };

  struct slot_state {
    std::unique_ptr<data_op> data;
    std::shared_ptr<control_job> ctl;
    std::unique_ptr<detail::s3_call> call;
    bool held{false};  ///< kept during a device copy
    /// The ledger unit the slot's work runs on, and the lease it was begun under.  Held from the
    /// moment the work is picked until the transport is done with it: the slot is released, the
    /// operation leaves it for a retry, or work of the execution contract settles (which returns
    /// the unit before the result is delivered).
    unit_source unit{unit_source::none};
    std::shared_ptr<lease_state> lease;
    [[nodiscard]] bool free() const noexcept
    {
      return data == nullptr && ctl == nullptr && call == nullptr && !held;
    }
  };

  struct retry_entry {
    clock_type::time_point due;
    work w;
  };
  static bool retry_later(retry_entry const& a, retry_entry const& b) { return a.due > b.due; }

  /// The part buffers this worker allocated and still out (attached to an object's upload).  A
  /// buffer is released on any thread -- where the upload state drops it: a settlement, a commit,
  /// the last reference to the object -- so its release sets `released` and wakes the loop,
  /// which lets the writes parked for a buffer try again.
  struct part_buffer_tracker {
    std::atomic<bool> released{false};
    std::atomic<std::uint64_t> live{0};
    std::mutex wake_mutex;
    std::function<void()> wake;  ///< cleared when the worker goes

    void signal_release() noexcept
    {
      released.store(true, std::memory_order_release);
      std::lock_guard lock{wake_mutex};
      if (wake) { wake(); }
    }
  };

  /// The part buffer of an assembled part: blocks of the context's host resource (or pageable
  /// memory without one), released wherever the upload state drops the last reference.
  struct part_buffer_lease {
    using allocation_type =
      cucascade::memory::fixed_size_host_memory_resource::multiple_blocks_allocation;
    std::unique_ptr<allocation_type> allocation;
    std::unique_ptr<std::byte[]> pageable;
    std::shared_ptr<part_buffer_tracker> tracker;
    explicit part_buffer_lease(std::shared_ptr<part_buffer_tracker> t) : tracker(std::move(t))
    {
      tracker->live.fetch_add(1, std::memory_order_relaxed);
    }
    ~part_buffer_lease()
    {
      allocation.reset();
      pageable.reset();
      tracker->live.fetch_sub(1, std::memory_order_relaxed);
      tracker->signal_release();
    }
    part_buffer_lease(part_buffer_lease const&)            = delete;
    part_buffer_lease& operator=(part_buffer_lease const&) = delete;
    part_buffer_lease(part_buffer_lease&&)                 = delete;
    part_buffer_lease& operator=(part_buffer_lease&&)      = delete;
  };

  /// A write being assembled into a part buffer (a D2H copy in flight, or waiting for a buffer).
  struct pending_write {
    std::shared_ptr<detail::upload_session> up;
    std::unique_ptr<io_op_request> op;
    s3::write_plan plan;
    std::shared_ptr<s3::assembly_buffer const> buffer;  ///< held through the copy
  };

  struct parked_copy {
    std::size_t slot{SIZE_MAX};  ///< held slot, SIZE_MAX when released at once
    std::unique_ptr<cuda::cuda_event> event;
    std::unique_ptr<data_op> op;           ///< H2D: a staged device read
    std::unique_ptr<pending_write> write;  ///< D2H: a device write into a part buffer
  };

  // ---- setup ----
  void epoll_add(int fd);
  [[nodiscard]] net::transport_options transport_options() const;

  // ---- slots ----
  [[nodiscard]] int pick_slot() const;
  [[nodiscard]] int pick_empty_slot() const;
  [[nodiscard]] std::size_t overflow_metadata_slots() const noexcept;
  [[nodiscard]] std::size_t free_slots() const;
  [[nodiscard]] std::size_t legacy_free_slots() const;
  void release_slot(std::size_t index) noexcept;

  // ---- ledger units ----
  [[nodiscard]] bool begin_unit(work& w) noexcept;
  [[nodiscard]] bool take_unit(std::size_t index,
                               traffic_class traffic,
                               std::shared_ptr<lease_state> const& lease) noexcept;
  void hold_unit(std::size_t index, work& w) noexcept;
  void release_unit(std::size_t index) noexcept;

  // ---- reads of the execution contract ----
  void admit_exec() noexcept;
  [[nodiscard]] bool take_exec(exec_list& queue, work& w, bool overflow) noexcept;
  [[nodiscard]] bool take_control_job(work& w, bool overflow);
  [[nodiscard]] bool take_background_job(work& w);
  [[nodiscard]] bool take_metadata(work& w, bool overflow);
  [[nodiscard]] bool take_data(work& w, std::size_t free_connections);
  void settle_exec(data_op& op, std::exception_ptr error, bool dropped = false) noexcept;
  void cancel_data(std::unique_ptr<data_op>& op) noexcept;
  void warm_slots(std::string const& bucket,
                  std::size_t wanted,
                  bool fresh,
                  std::shared_ptr<lease_state> const& lease);

  // ---- intake ----
  work next_work(std::size_t free_connections);
  std::unique_ptr<data_op> next_fresh(std::size_t free_connections);
  void expand_active(std::size_t free_connections);

  // ---- submission ----
  void submit();
  void start_data(std::size_t index, std::unique_ptr<data_op> op);
  void start_control(std::size_t index, std::shared_ptr<control_job> job);
  void maybe_warm();
  void maybe_upkeep();
  void abort_canceled() noexcept;

  // ---- completion ----
  void process_completions();
  bool finish_data(std::size_t index, net::exchange_result& r);
  void finish_control(std::size_t index, net::exchange_result& r) noexcept;
  void complete_control(std::shared_ptr<control_job> const& job) noexcept;
  bool start_copy(std::size_t index);
  void poll_copies();
  void fail_data(std::unique_ptr<data_op>& op,
                 grouped_coordinator::error_type const& error,
                 bool host_data_valid = false) noexcept;
  void fail_work(work& w,
                 grouped_coordinator::error_type const& data_error,
                 std::exception_ptr const& control_error) noexcept;
  // Ownership hand-offs: each one either queues the work or, when the queue cannot grow, fails
  // it with that error; none can drop an operation whose caller is waiting.
  void push_ready(work w, bool front) noexcept;
  void schedule_retry(work& w, clock_type::duration delay);
  void retry_data(std::unique_ptr<data_op> op,
                  http::response_meta const& meta,
                  bool is_auth,
                  std::string const& reason) noexcept;
  void arm_retry_timer();
  void collect_due_retries();
  [[nodiscard]] bool stage(data_op& op) noexcept;
  void split_tail(data_op& head, std::size_t head_bytes);
  static void unstage(data_op& op) noexcept;
  void service_staging();
  std::unique_ptr<cuda::cuda_event> take_event();
  void recycle_event(std::unique_ptr<cuda::cuda_event> event) noexcept;

  // ---- waiting ----
  void wait();
  [[nodiscard]] bool runnable() const;
  [[nodiscard]] bool idle() const noexcept;
  void publish_stats() noexcept;
  void count_status(unsigned status) noexcept;
  void drain(std::exception_ptr failure) noexcept;

  // ---- writes (rest_reactor_write.cpp) ----
  [[nodiscard]] std::size_t write_slots() const noexcept;
  [[nodiscard]] bool write_slot_allowed() const noexcept;
  [[nodiscard]] bool calls_runnable() const;
  bool take_ready(work& w);
  [[nodiscard]] bool take_call(work& w, bool leased) noexcept;
  void charge(detail::s3_call& c, io_op_request const* op) const noexcept;
  void expand_write();
  void start_write(std::unique_ptr<io_op_request> op) noexcept;
  void assemble(std::unique_ptr<pending_write> pw) noexcept;
  void assembled(std::unique_ptr<pending_write> pw) noexcept;
  void requeue_part_waiters() noexcept;
  std::optional<std::string> ensure_upload_id(std::shared_ptr<detail::upload_session> const& up,
                                              detail::parked_write& item) noexcept;
  void continue_direct(std::shared_ptr<detail::upload_session> up,
                       detail::parked_write item) noexcept;
  void continue_part_upload(std::shared_ptr<detail::upload_session> up,
                            detail::parked_write item) noexcept;
  void send_part(std::shared_ptr<detail::upload_session> const& up,
                 s3::part_upload pu,
                 std::unique_ptr<io_op_request> op,
                 std::shared_ptr<detail::flush_job> flush,
                 std::string const& upload_id) noexcept;
  void part_done(detail::part_job& job, detail::s3_call& c) noexcept;
  void create_done(detail::create_job& job, detail::s3_call& c) noexcept;
  void run_flush(std::shared_ptr<detail::upload_session> up,
                 std::unique_ptr<io_op_request> op) noexcept;
  void continue_flush(std::shared_ptr<detail::flush_job> job) noexcept;
  void flush_part_done(std::shared_ptr<detail::flush_job> const& job,
                       std::error_code ec,
                       std::exception_ptr const& error) noexcept;
  void send_complete(std::shared_ptr<detail::flush_job> job) noexcept;
  void complete_done(std::shared_ptr<detail::flush_job> const& job, detail::s3_call& c) noexcept;
  void recover_commit(std::shared_ptr<detail::flush_job> const& job, std::string reason) noexcept;
  void finish_flush(detail::flush_job& job, std::string etag, std::exception_ptr error) noexcept;
  void resume(std::shared_ptr<detail::upload_session> const& up,
              std::vector<s3::waiter_id> const& ids,
              std::error_code ec = {}) noexcept;
  void run_resumed() noexcept;
  void post_local_abort(object_ref object, std::string const& upload_id) noexcept;
  void queue_call(std::unique_ptr<detail::s3_call> c) noexcept;
  void start_call(std::size_t index, std::unique_ptr<detail::s3_call> c);
  void finish_call(std::size_t index, net::exchange_result& r);
  void settle_call(std::unique_ptr<detail::s3_call> c) noexcept;
  void retry_call(std::unique_ptr<detail::s3_call> c,
                  http::response_meta const& meta,
                  bool is_auth,
                  std::error_code ec,
                  std::string const& reason);
  void fail_call(detail::s3_call& c, std::error_code ec, std::string const& reason) noexcept;
  void d2h_copied(parked_copy& copy, bool ok) noexcept;
  void drain_writes(grouped_coordinator::error_type const& error) noexcept;
  void take_writes() noexcept;

  // ---- writes of the execution contract (rest_reactor_write.cpp) ----
  void admit_exec_writes() noexcept;

  rest_reactor& _r;
  rest_reactor::intake& _in;
  bool _private;
  config const& _cfg;
  bool _uring_wait{false};
  std::unique_ptr<net::uring_transport> _transport;
  /// Declared before every queue that owns operations: their leases go back to it first.
  std::unique_ptr<detail::staging_arena> _arena;
  std::optional<clock_type::time_point> _idle_since;
  file_descriptor _epoll_fd;
  file_descriptor _retry_timer;
  std::vector<slot_state> _slots;
  std::vector<retry_entry> _retry_heap;
  std::deque<work> _ready;
  std::deque<std::unique_ptr<data_op>> _pending;
  std::unique_ptr<grouped_io_request> _active;
  std::vector<parked_copy> _copying;
  std::vector<std::unique_ptr<cuda::cuda_event>> _events;
  std::size_t _inflight{0};
  /// Control jobs admitted in a row while fresh data waited (next_work).
  std::size_t _control_streak{0};
  /// The reactor's connection ledger; null for a private helper, whose transport is its own.
  execution_ledger* _ledger{nullptr};
  /// Ledger units this worker cannot run (its staging covers fewer connections than configured):
  /// held busy for its lifetime so that no lease is granted a connection that does not exist.
  std::size_t _withheld{0};
  /// Reads of the execution contract with GETs still to issue: leased, unleased metadata, and
  /// the unleased rest.  A read leaves its queue with its last GET; its GETs own it from there.
  exec_list _xleased;
  exec_list _xmeta;
  exec_list _xunleased;
  /// Whose turn it is when both kinds wait: control-plane jobs or unleased metadata reads, and
  /// unleased reads or the managed backlog.
  bool _metadata_jobs_first{true};
  bool _exec_data_first{true};
  /// submit() stopped with work waiting and a free slot: what waits has no ledger unit to run on
  /// (or, a write call, no connection under the write cap).  It becomes runnable only when
  /// capacity returns, which wakes the worker.
  bool _starved{false};
  // writes
  std::shared_ptr<part_buffer_tracker> _parts{std::make_shared<part_buffer_tracker>()};
  std::deque<std::unique_ptr<detail::s3_call>> _calls;  ///< write requests born on this worker
  /// Parked work handed back by settlements on this worker, with the session it belongs to.
  std::deque<std::pair<std::shared_ptr<detail::upload_session>, detail::parked_write>> _resumed;
  std::deque<std::unique_ptr<pending_write>> _part_wait;  ///< assembly waiting for a buffer
  std::size_t _write_inflight{0};  ///< S3 calls and D2H copies of this worker not settled
  bool _draining{false};
  std::string _upkeep_bucket;
  clock_type::time_point _next_upkeep{};
  std::size_t _upkeep_cursor{0};
  transport_stats _s{};
};

/// One read accepted through the reactor's rx_context.  Built whole on the submitter's thread
/// (the plan, the result, every GET with its destination iovecs); from then on only the worker
/// touches it, and nothing it does to complete the read allocates on its behalf.
struct rest_reactor::exec_read {
  std::shared_ptr<io::detail::lease_state> lease;  ///< null: unleased
  traffic_class traffic{traffic_class::legacy};
  std::shared_ptr<rx_operation> operation;
  std::unique_ptr<rx_request_state> state;
  /// One GET per operation of the plan, in plan order; null once issued.
  std::vector<std::unique_ptr<reactor_worker::data_op>> ops;
  std::size_t next{0};     ///< the next GET to issue
  std::size_t running{0};  ///< GETs issued and not settled (on a connection or awaiting a retry)
  std::size_t max_parallel{0};
  bool delivered{false};

  /// Whether the GETs not issued yet must not be: the interest was cancelled, or a GET failed.
  [[nodiscard]] bool stop_requested() const noexcept
  {
    return operation->cancel_requested() || state->failed();
  }
};

/**
 * @brief One write accepted through the reactor's tx_context.
 *
 * Built whole on the submitter's thread: every extent cut into pieces at the part boundaries of
 * the object's upload, one write operation per piece, and the commit operation when the request
 * asks for a flush.  The worker hands the pieces to the write path, where they are served like
 * the write slices of the managed path (a whole part uploads straight from the attached source, a
 * partial one is copied into a part buffer); the requests they cause run on the units of the
 * write's lease.  Once every piece settled, the commit runs, and then the result is delivered.
 *
 * The write observes its own operations: the outcome of a piece can arrive on the worker of any
 * reactor of the pool (wherever the settlement it waited for landed), so what the outcomes touch
 * is guarded by @c mutex.
 */
struct rest_reactor::exec_write final : io_op_observer, std::enable_shared_from_this<exec_write> {
  /// One piece of an extent: the bytes of one part.
  struct piece {
    range file;
    std::size_t extent{0};
  };

  std::shared_ptr<io::detail::lease_state> lease;  ///< null: unleased
  traffic_class traffic{traffic_class::legacy};
  std::shared_ptr<tx_operation> operation;
  /// Where the commit is queued once the pieces settled: the intake of the reactor that
  /// accepted the write (weak: an outcome can arrive after that reactor is gone).
  std::weak_ptr<intake> home;
  /// The extents as submitted: their sources stay attached until the result is delivered.
  std::vector<tx_extent> extents;
  std::vector<piece> pieces;  ///< sorted by file offset
  /// The operation of each piece, in the order of @c pieces; null once handed to the write path.
  std::vector<std::unique_ptr<io_op_request>> ops;
  /// The commit; null when the request asked for none, or once it was handed over.
  std::unique_ptr<io_op_request> commit;
  /// The list node the write is queued with for its commit, allocated by the submitter: queuing
  /// it from an outcome then allocates nothing.  Its element names the write only while queued.
  exec_write_list commit_node;
  bool flush{false};

  std::mutex mutex;
  std::vector<std::size_t> open;      ///< pieces of each extent not settled
  std::vector<extent_status> status;  ///< of each extent
  std::size_t outstanding{0};         ///< pieces not settled
  std::size_t physical_ops{0};        ///< operations that reached the object's upload
  std::exception_ptr error;           ///< the first failure
  bool committing{false};             ///< the pieces settled without an error: the commit runs
  bool flushed{false};
  bool delivered{false};

  void on_outcome(io_op_request const& op,
                  grouped_coordinator::error_type const* failure) noexcept override;
  /// Complete the operation with what was recorded.  At most once.
  void deliver() noexcept;
};

}  // namespace cucascade::io::rest
