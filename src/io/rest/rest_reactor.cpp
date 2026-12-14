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

/// @file rest_reactor.cpp
/// @brief The REST reactor: a scheduler (adaptive
/// physical GET planning, retries with backoff and Retry-After, bounded 403 re-sign retries,
/// Content-Range validation, staged device copies parked on CUDA events) over the io_uring
/// transport (io/rest/net/uring_transport.hpp), with cuCascade's request contract: fs_cache
/// fills, footer stashes, strong-ETag If-Match reads, the control plane (HEAD, footer probe,
/// LIST, batched footer resolve) on the same connections, and curl-parity pool behaviour
/// (lazy replacement of idle-expired or dead connections, the free stale-connection retry,
/// exchange-based warm-up, optional HTTP/1.1 upkeep).

#include "io/rest/errc.hpp"
#include "io/rest/net/uring_transport.hpp"
#include "io/rest/reactor_placement.hpp"
#include "io/rest/reactor_test_hooks.hpp"
#include "io/rest/shared_services.hpp"
#include "io/rest/staging_arena.hpp"

#include <cucascade/cuda/event.hpp>
#include <cucascade/error.hpp>
#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/execution/request_state.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/io_utils.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/net_topology.hpp>

#include <rmm/error.hpp>

#include <pthread.h>
#include <signal.h>  // NOLINT(modernize-deprecated-headers): POSIX sigset_t / pthread_sigmask
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io::rest {

using clock_type = std::chrono::steady_clock;

/// How long a worker stays idle before its staging arena returns what it holds above its keep.
constexpr std::chrono::milliseconds staging_idle_trim_delay{200};

namespace testing {
namespace {
std::atomic<reactor_events const*> g_events{nullptr};
}  // namespace

void set_reactor_events(reactor_events const* events) noexcept
{
  g_events.store(events, std::memory_order_release);
}
}  // namespace testing

namespace {

/// Set on every thread that runs a reactor loop (a pool worker or a private helper): a blocking
/// control-plane call from such a thread must not wait on a reactor loop, which could be its own.
thread_local bool t_reactor_thread = false;

/// The intake of the pool worker running on this thread, or null.  Capacity that comes back on
/// the worker's own thread needs no wake-up: the worker submits again before it waits.
thread_local void const* t_worker_intake = nullptr;

// ---- shared helpers ---------------------------------------------------------

char ascii_lower(char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }

/// Presigned-URL TTL for one attempt: the whole-request timeout plus clock-skew headroom.
std::chrono::seconds presign_ttl(config const& cfg) noexcept
{
  long const base = cfg.request_timeout_s > 0 ? cfg.request_timeout_s + 60 : 300;
  return std::chrono::seconds{base};
}

/// Whole-exchange bound of a control-plane request (HEAD / probe / LIST / warm-up).
std::chrono::milliseconds control_timeout(config const& cfg) noexcept
{
  return std::chrono::milliseconds{cfg.request_timeout_s > 0 ? cfg.request_timeout_s * 1000 : 0};
}

/// HTTP statuses worth retrying (transient server / throttling).  Permanent 5xx (501, 505, ...)
/// are not: they would burn the retry budget on an error that cannot succeed.
bool is_retriable_status(unsigned status) noexcept
{
  return status == 408 || status == 429 || status == 500 || status == 502 || status == 503 ||
         status == 504;
}

/// Transport failures worth retrying (libcurl's COULDNT_CONNECT / RESOLVE / OPERATION_TIMEDOUT /
/// GOT_NOTHING / RECV_ERROR / SEND_ERROR / PARTIAL_FILE / SSL_CONNECT_ERROR equivalents).
/// Verification failures, malformed or unsupported HTTP and policy errors are final.
bool is_retriable(std::error_code ec) noexcept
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

/// "bytes a-b/c" for messages.
std::string describe_range(http::response_meta const& meta)
{
  if (!meta.range) { return "<missing or malformed>"; }
  auto const& r = *meta.range;
  if (r.unsatisfied) { return "bytes */" + std::to_string(r.complete); }
  return "bytes " + std::to_string(r.first) + "-" + std::to_string(r.last) + "/" +
         (r.complete == http::unknown_length ? std::string{"*"} : std::to_string(r.complete));
}

/// Backoff before the next attempt: a numeric Retry-After (capped at 30 s) when present and
/// honoured, else exponential base << attempt plus uniform jitter.
std::chrono::milliseconds compute_backoff(std::size_t attempt,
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

/// The validator a data GET for @p obj is conditioned on and checked against: the open's
/// strong ETag, or empty (such a generation reads unconditionally and is never reused).
std::string_view conditional_tag(io_object const* obj) noexcept
{
  if (obj == nullptr) { return {}; }
  auto const tag = obj->validation_tag();
  return rest_io_object::is_strong_tag(tag) ? tag : std::string_view{};
}

/// dynamic_segment_target: spread the backlog over the free connections.  Unclamped: what a
/// read is clamped to depends on the slice (physical_ranges).
std::size_t dynamic_segment_target(std::size_t backlog, std::size_t free_connections) noexcept
{
  return std::max<std::size_t>(backlog / std::max<std::size_t>(free_connections, 1), 1);
}

/// Equal parts of @p rng of about @p target bytes, none above @p max_bytes.
void split_evenly(range rng, std::size_t target, std::size_t max_bytes, std::vector<range>& out)
{
  auto const preferred_count = std::max<std::size_t>(1, rng.size / target);
  auto const max_bound_count = 1 + (rng.size - 1) / max_bytes;
  auto const count           = std::max(preferred_count, max_bound_count);
  auto const base            = rng.size / count;
  auto const rem             = rng.size % count;
  out.reserve(out.size() + count);
  auto offset = rng.offset;
  for (std::size_t i = 0; i < count; ++i) {
    auto const bytes = base + (i < rem ? 1 : 0);
    out.push_back(range{offset, bytes});
    offset += bytes;
  }
}

/// Physical GET ranges of one logical slice.  @p backlog_share is the queued backlog per free
/// connection (dynamic_segment_target); the GET size it is clamped to is at most
/// max_segment_bytes and at least the slice's own minimum, min_segment_bytes unless the slice
/// names one (a slice the cache fused from chunk-sized reads names the chunk size, so it is
/// read in larger pieces only when connections are short).
///  - A contiguous or single-destination device slice: equal parts of about the target.
///  - A device slice that scatters (d_parts) into staging: neighbouring parts share a GET while
///    the GET is still below the backlog share, bridging the bytes between them; with
///    connections to spare every part keeps its own GET and nothing is bridged.
///  - An fs_cache fill: the chunks' fill spans, fused while contiguous up to the target (one
///    fill may reach the cache block size: a chunk is published atomically by its completion).
std::vector<range> physical_ranges(prepared_io_slice const& slice,
                                   std::size_t backlog_share,
                                   std::size_t cache_block_size,
                                   config const& cfg)
{
  if (slice.rng.empty()) { return {}; }
  auto const floor =
    std::min(slice.min_read_bytes != 0 ? slice.min_read_bytes : cfg.min_segment_bytes,
             cfg.max_segment_bytes);
  auto const target = std::clamp(backlog_share, floor, cfg.max_segment_bytes);

  if (!slice.is_fragmented()) {
    std::vector<range> result;
    if (slice.d_parts == nullptr) {
      split_evenly(slice.rng, target, cfg.max_segment_bytes, result);
      return result;
    }
    auto const fuse_below = std::min(backlog_share, cfg.max_segment_bytes);
    range current{};
    for (auto const& part : *slice.d_parts) {
      auto const wanted = intersect(part.rng, slice.rng);
      if (wanted.empty()) { continue; }
      if (!current.empty() && wanted.offset >= current.end() && current.size < fuse_below &&
          wanted.end() - current.offset <= cfg.max_segment_bytes) {
        current.size = wanted.end() - current.offset;
        continue;
      }
      if (!current.empty()) { split_evenly(current, target, cfg.max_segment_bytes, result); }
      current = wanted;
    }
    if (!current.empty()) { split_evenly(current, target, cfg.max_segment_bytes, result); }
    return result;
  }

  if (cache_block_size == 0) {
    throw std::runtime_error("rest_reactor: fragmented read requires a cache block size");
  }
  auto const max_segment_bytes = std::max(cfg.max_segment_bytes, cache_block_size);
  std::vector<range> result;
  range current{};
  for (auto* chunk : slice.h_buffer.fragments()) {
    if (chunk == nullptr || chunk->data == nullptr) {
      throw std::runtime_error("rest_reactor: fragmented read has no cache buffer");
    }
    auto const [fill_lo, fill_hi] =
      cache::fill_span(chunk->state.get_fill(), chunk->offset, cache_block_size);
    auto const fill = range{fill_lo, fill_hi - fill_lo};
    if (fill.empty()) { continue; }
    if (fill.size > max_segment_bytes) {
      throw std::runtime_error("rest_reactor: one cache fill exceeds the REST segment maximum");
    }
    bool const contiguous = !current.empty() && current.end() == fill.offset;
    if (current.empty()) {
      current = fill;
    } else if (contiguous && current.size < target &&
               current.size + fill.size <= max_segment_bytes) {
      current.size += fill.size;
    } else {
      result.push_back(current);
      current = fill;
    }
  }
  if (!current.empty()) { result.push_back(current); }
  if (result.empty()) {
    throw std::runtime_error("rest_reactor: fragmented read has no physical fill ranges");
  }
  return result;
}

std::vector<iovec> operation_iovecs(prepared_io_slice const& slice,
                                    range io_rng,
                                    std::size_t cache_block_size)
{
  std::vector<iovec> result;
  if (slice.is_contiguous()) {
    auto* base = std::get<std::uint8_t*>(slice.h_buffer.buffer);
    result.push_back(iovec{base + (io_rng.offset - slice.rng.offset), io_rng.size});
    return result;
  }
  if (slice.needs_staging()) { return result; }

  std::size_t covered = 0;
  for (auto* chunk : slice.h_buffer.fragments()) {
    auto const [fill_lo, fill_hi] =
      cache::fill_span(chunk->state.get_fill(), chunk->offset, cache_block_size);
    auto const overlap = intersect(io_rng, range{fill_lo, fill_hi - fill_lo});
    if (overlap.empty()) { continue; }
    result.push_back(iovec{chunk->data + (overlap.offset - chunk->offset), overlap.size});
    covered += overlap.size;
  }
  if (covered != io_rng.size) {
    throw std::runtime_error("rest_reactor: cache fragments do not cover the physical range");
  }
  return result;
}

std::vector<cache::cached_chunk*> operation_chunks(prepared_io_slice const& slice,
                                                   range io_rng,
                                                   std::size_t cache_block_size)
{
  std::vector<cache::cached_chunk*> result;
  if (!slice.is_fragmented()) { return result; }
  for (auto* chunk : slice.h_buffer.fragments()) {
    auto const [fill_lo, fill_hi] =
      cache::fill_span(chunk->state.get_fill(), chunk->offset, cache_block_size);
    if (!intersect(io_rng, range{fill_lo, fill_hi - fill_lo}).empty()) { result.push_back(chunk); }
  }
  return result;
}

/// Backing storage of a footer payload delivered by resolve_footer_batch: the bytes plus the
/// entry's budget reservation.  `lease` is declared after `budget`, so it is destroyed first and
/// returns its bytes to a still-alive admission_control even when this outlives the ioctx.
struct leased_byte_storage {
  std::shared_ptr<exec::admission_control> budget;
  exec::admission_control::slot lease;
  std::vector<std::uint8_t> bytes;
  std::span<const std::uint8_t> view;

  leased_byte_storage(std::shared_ptr<exec::admission_control> b,
                      exec::admission_control::slot l,
                      std::vector<std::uint8_t> data)
    : budget(std::move(b)), lease(std::move(l)), bytes(std::move(data)), view(bytes)
  {
  }

  leased_byte_storage(leased_byte_storage const&)            = delete;
  leased_byte_storage& operator=(leased_byte_storage const&) = delete;
  leased_byte_storage(leased_byte_storage&&)                 = delete;
  leased_byte_storage& operator=(leased_byte_storage&&)      = delete;
};

shared_byte_span make_leased_byte_span(std::shared_ptr<exec::admission_control> budget,
                                       exec::admission_control::slot lease,
                                       std::vector<std::uint8_t> bytes)
{
  auto owner =
    std::make_shared<leased_byte_storage>(std::move(budget), std::move(lease), std::move(bytes));
  return shared_byte_span{owner, &owner->view};
}

/// Never throws: when building the exception itself fails (allocation), that failure is the
/// error delivered, so completion paths cannot lose the job they are completing.
std::exception_ptr canceled_exception(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled), what));
  } catch (...) {
    return std::current_exception();
  }
}

/// A std::runtime_error, or the allocation failure that prevented building it.
std::exception_ptr runtime_error_ptr(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(std::runtime_error(what));
  } catch (...) {
    return std::current_exception();
  }
}

/// An error of the execution contract, or the allocation failure that prevented building it.
std::exception_ptr exec_error(io_exec_errc code, char const* what) noexcept
{
  try {
    return make_exec_error(code, what);
  } catch (...) {
    return std::current_exception();
  }
}

/// A reactor error as the exception an operation of the execution contract is completed with.
std::exception_ptr to_exception(grouped_coordinator::error_type const& error) noexcept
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

file_descriptor make_event_fd()
{
  int const fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (fd < 0) { throw std::system_error(errno, std::system_category(), "rest: eventfd"); }
  return file_descriptor{fd};
}

void drain_fd(int fd) noexcept
{
  std::uint64_t value = 0;
  while (::read(fd, &value, sizeof(value)) > 0) {}
}

/// epoll_pwait2 (a timespec timeout: sub-millisecond copy polling) through the raw syscall,
/// which older C libraries do not wrap; epoll_pwait with the timeout rounded up otherwise.
int epoll_wait_precise(int epfd, std::span<epoll_event> events, timespec const* timeout) noexcept
{
#ifdef SYS_epoll_pwait2
  static std::atomic<bool> unsupported{false};
  if (!unsupported.load(std::memory_order_relaxed)) {
    auto const n = ::syscall(SYS_epoll_pwait2,
                             epfd,
                             events.data(),
                             static_cast<int>(events.size()),
                             timeout,
                             nullptr,
                             std::size_t{0});
    if (n >= 0 || errno != ENOSYS) { return static_cast<int>(n); }
    unsupported.store(true, std::memory_order_relaxed);
  }
#endif
  int ms = -1;
  if (timeout != nullptr) {
    auto const total_ns =
      static_cast<std::int64_t>(timeout->tv_sec) * 1'000'000'000 + timeout->tv_nsec;
    ms = static_cast<int>(std::min<std::int64_t>((total_ns + 999'999) / 1'000'000, INT32_MAX));
  }
  return ::epoll_pwait(epfd, events.data(), static_cast<int>(events.size()), ms, nullptr);
}

}  // namespace

// =================================================================================================
// public helpers
// =================================================================================================

shared_byte_span make_shared_byte_span(std::vector<std::uint8_t> bytes)
{
  auto owner = std::make_shared<detail::byte_storage>(std::move(bytes));
  // Aliasing constructor: shares `owner`'s control block (keeping the buffer alive) while the
  // pointer itself refers to the span member inside it.
  return shared_byte_span{owner, &owner->view};
}

std::optional<size_t> content_range_total(std::string_view cr)
{
  constexpr std::string_view kUnit = "bytes";
  std::string_view sv{cr};
  if (sv.size() < kUnit.size()) { return std::nullopt; }
  for (size_t i = 0; i < kUnit.size(); ++i) {
    if (ascii_lower(sv[i]) != kUnit[i]) { return std::nullopt; }
  }
  sv.remove_prefix(kUnit.size());
  while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
    sv.remove_prefix(1);
  }
  // The range part must be a satisfied "<first>-<last>", never "*": a leading digit both
  // rejects "bytes */..." and confirms a total follows the '/'.
  if (sv.empty() || sv.front() < '0' || sv.front() > '9') { return std::nullopt; }
  auto const slash = sv.find('/');
  if (slash == std::string_view::npos) { return std::nullopt; }
  std::string_view const total = sv.substr(slash + 1);
  if (total.empty() || total.front() < '0' || total.front() > '9') { return std::nullopt; }
  size_t value = 0;
  for (char const c : total) {
    if (c < '0' || c > '9') { break; }
    value = value * 10 + static_cast<size_t>(c - '0');
  }
  return value;
}

void transport_stats::merge(transport_stats const& o) noexcept
{
#define CUCASCADE_REST_SUM(f) f += o.f;
  CUCASCADE_REST_SUM(requests_started)
  CUCASCADE_REST_SUM(gets)
  CUCASCADE_REST_SUM(get_bytes)
  CUCASCADE_REST_SUM(exec_reads)
  CUCASCADE_REST_SUM(exec_gets)
  CUCASCADE_REST_SUM(heads)
  CUCASCADE_REST_SUM(control_requests)
  CUCASCADE_REST_SUM(warmups)
  CUCASCADE_REST_SUM(upkeeps)
  CUCASCADE_REST_SUM(retries)
  CUCASCADE_REST_SUM(auth_retries)
  CUCASCADE_REST_SUM(stale_retries)
  CUCASCADE_REST_SUM(failures)
  CUCASCADE_REST_SUM(h2d_copies)
  CUCASCADE_REST_SUM(staging_splits)
  CUCASCADE_REST_SUM(staging_refills)
  CUCASCADE_REST_SUM(staging_refill_failures)
  CUCASCADE_REST_SUM(staging_held_bytes)
  CUCASCADE_REST_SUM(passes)
  CUCASCADE_REST_SUM(waits)
  CUCASCADE_REST_SUM(established)
  CUCASCADE_REST_SUM(responses_2xx)
  CUCASCADE_REST_SUM(responses_3xx)
  CUCASCADE_REST_SUM(responses_4xx)
  CUCASCADE_REST_SUM(responses_5xx)
  CUCASCADE_REST_SUM(connects)
  CUCASCADE_REST_SUM(connect_failures)
  CUCASCADE_REST_SUM(handshakes)
  CUCASCADE_REST_SUM(ktls_sessions)
  CUCASCADE_REST_SUM(userspace_tls_sessions)
  CUCASCADE_REST_SUM(ktls_fallbacks)
  CUCASCADE_REST_SUM(reused)
  CUCASCADE_REST_SUM(closed)
  CUCASCADE_REST_SUM(idle_closes)
  CUCASCADE_REST_SUM(dead_closes)
  CUCASCADE_REST_SUM(stale_failures)
  CUCASCADE_REST_SUM(sends)
  CUCASCADE_REST_SUM(recvs)
  CUCASCADE_REST_SUM(bytes_sent)
  CUCASCADE_REST_SUM(recv_direct_bytes)
  CUCASCADE_REST_SUM(recv_scratch_bytes)
  CUCASCADE_REST_SUM(timeouts)
  CUCASCADE_REST_SUM(stalls)
  CUCASCADE_REST_SUM(net_errors)
  CUCASCADE_REST_SUM(control_records)
  CUCASCADE_REST_SUM(mtu_rejects)
  CUCASCADE_REST_SUM(mtu_fallbacks)
#undef CUCASCADE_REST_SUM
  max_inflight = std::max(max_inflight, o.max_inflight);
  if (o.mss_min != 0) { mss_min = mss_min == 0 ? o.mss_min : std::min(mss_min, o.mss_min); }
  mss_max = std::max(mss_max, o.mss_max);
}

detail::shared_services& rest_reactor::reactor_context::services() const
{
  std::lock_guard lock{_services_mutex};
  if (!_services) { _services = std::make_shared<detail::shared_services>(_config); }
  return *_services;
}

// =================================================================================================
// worker-side state shared with callers
// =================================================================================================

struct rest_reactor::control_job {
  /// Released with the job: a footer probe's budget reservation, set by the caller before the
  /// job is posted (never touched by the worker).  Declared first, so it is destroyed last:
  /// the response storage it accounts for (`result`) is freed before the credit returns.
  std::shared_ptr<void> retained;

  enum class kind : std::uint8_t { head, probe, list, warm };
  kind k{kind::head};
  object_ref object;
  std::string bucket;  ///< list / warm
  std::string query;   ///< list / warm: canonical query
  std::size_t probe_bytes{0};
  int slot{-1};                  ///< warm: the slot it runs on
  bool fresh_connection{false};  ///< warm-up: close an idle connection in the slot first
  /// warm: the lease whose connections it prepares (it runs on one of the lease's units).
  std::shared_ptr<io::detail::lease_state> lease;
  std::size_t tag{0};  ///< caller's bookkeeping (batch entry index)
  std::size_t attempt{0};
  bool stale_retried{false};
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

namespace {

/// Publish @p job as done and run its completion hook (worker thread, or the thread that
/// closes an intake).
void complete_job(std::shared_ptr<rest_reactor::control_job> const& job) noexcept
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

}  // namespace

/// Reads of the execution contract waiting in a queue.  A list, so that they move between
/// queues by splicing: only the submitter allocates (its one node, before anything is published).
using exec_list = std::list<std::shared_ptr<rest_reactor::exec_read>>;

struct rest_reactor::intake {
  file_descriptor wakeup{make_event_fd()};
  tiered_blocking_queue<std::unique_ptr<grouped_io_request>> requests;
  std::mutex control_mtx;
  std::deque<std::shared_ptr<control_job>> controls;
  /// Reads accepted through the reactor's rx_context, in arrival order.
  std::mutex exec_mtx;
  exec_list exec;
  bool exec_closed{false};  ///< guarded by exec_mtx: no more reads are accepted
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

  bool take_control(std::shared_ptr<control_job>& out)
  {
    std::lock_guard lock{control_mtx};
    if (controls.empty()) { return false; }
    out = std::move(controls.front());
    controls.pop_front();
    return true;
  }

  [[nodiscard]] bool has_control()
  {
    std::lock_guard lock{control_mtx};
    return !controls.empty();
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

  /// Queue @p job.  False once the intake is closed (the job is untouched).
  bool post_control(std::shared_ptr<control_job> job)
  {
    {
      std::lock_guard lock{control_mtx};
      if (closed) { return false; }
      controls.push_back(std::move(job));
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
        if (controls.empty()) { return; }
        job = std::move(controls.front());
        controls.pop_front();
      }
      if (job == nullptr) { continue; }
      job->error = error;
      complete_job(job);
    }
  }
};

// clang-format off
#define CUCASCADE_REST_STATS(X) \
  X(requests_started) \
  X(gets) \
  X(get_bytes) \
  X(exec_reads) \
  X(exec_gets) \
  X(heads) \
  X(control_requests) \
  X(warmups) \
  X(upkeeps) \
  X(retries) \
  X(auth_retries) \
  X(stale_retries) \
  X(failures) \
  X(h2d_copies) \
  X(staging_splits) \
  X(staging_refills) \
  X(staging_refill_failures) \
  X(staging_held_bytes) \
  X(passes) \
  X(waits) \
  X(max_inflight) \
  X(established) \
  X(responses_2xx) \
  X(responses_3xx) \
  X(responses_4xx) \
  X(responses_5xx) \
  X(connects) \
  X(connect_failures) \
  X(handshakes) \
  X(ktls_sessions) \
  X(userspace_tls_sessions) \
  X(ktls_fallbacks) \
  X(reused) \
  X(closed) \
  X(idle_closes) \
  X(dead_closes) \
  X(stale_failures) \
  X(sends) \
  X(recvs) \
  X(bytes_sent) \
  X(recv_direct_bytes) \
  X(recv_scratch_bytes) \
  X(timeouts) \
  X(stalls) \
  X(net_errors) \
  X(control_records) \
  X(mtu_rejects) \
  X(mtu_fallbacks) \
  X(mss_min) \
  X(mss_max)
// clang-format on

struct rest_reactor::atomic_stats {
#define CUCASCADE_REST_FIELD(n) std::atomic<std::uint64_t> n{0};
  CUCASCADE_REST_STATS(CUCASCADE_REST_FIELD)
#undef CUCASCADE_REST_FIELD

  void store(transport_stats const& s) noexcept
  {
#define CUCASCADE_REST_STORE(n) n.store(s.n, std::memory_order_relaxed);
    CUCASCADE_REST_STATS(CUCASCADE_REST_STORE)
#undef CUCASCADE_REST_STORE
  }

  [[nodiscard]] transport_stats load() const noexcept
  {
    transport_stats s;
#define CUCASCADE_REST_LOAD(n) s.n = n.load(std::memory_order_relaxed);
    CUCASCADE_REST_STATS(CUCASCADE_REST_LOAD)
#undef CUCASCADE_REST_LOAD
    return s;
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

  using exec_read = rest_reactor::exec_read;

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

 private:
  using control_job = rest_reactor::control_job;
  using lease_state = io::detail::lease_state;

  /// Runnable work: a data GET or a control-plane job, with the ledger unit it was given once
  /// it was picked to start (none while it waits in a queue).
  struct work {
    std::unique_ptr<data_op> data;
    std::shared_ptr<control_job> ctl;
    unit_source unit{unit_source::none};
    explicit operator bool() const noexcept { return data != nullptr || ctl != nullptr; }
  };

  struct slot_state {
    std::unique_ptr<data_op> data;
    std::shared_ptr<control_job> ctl;
    bool held{false};  ///< kept during a device copy
    /// The ledger unit the slot's work runs on, and the lease it was begun under.  Held from the
    /// moment the work is picked until the transport is done with it: the slot is released, the
    /// operation leaves it for a retry, or a read of the execution contract settles (which
    /// returns the unit before the result is delivered).
    unit_source unit{unit_source::none};
    std::shared_ptr<lease_state> lease;
    [[nodiscard]] bool free() const noexcept { return data == nullptr && ctl == nullptr && !held; }
  };

  struct retry_entry {
    clock_type::time_point due;
    work w;
  };
  static bool retry_later(retry_entry const& a, retry_entry const& b) { return a.due > b.due; }

  struct parked_copy {
    std::size_t slot{SIZE_MAX};  ///< held slot, SIZE_MAX when released at once
    std::unique_ptr<cuda::cuda_event> event;
    std::unique_ptr<data_op> op;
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
  /// submit() stopped with a retry waiting and a free slot: the retry has no ledger unit to run
  /// on.  It becomes runnable only when capacity returns, which wakes the worker.
  bool _starved{false};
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

reactor_worker::reactor_worker(rest_reactor& r, rest_reactor::intake& in, bool private_mode)
  : _r(r), _in(in), _private(private_mode), _cfg(r._config)
{
  _ledger     = _private ? nullptr : _r._ledger.get();
  _uring_wait = _cfg.wait_mode == reactor_wait_mode::uring;
  _transport  = std::make_unique<net::uring_transport>(
    transport_options(), net::transport_services{&_r._ctx->services().dns(), [ctx = _r._ctx] {
                                                   return ctx->services().tls();
                                                 }});
  std::size_t connections = _cfg.max_connections;
  if (auto* host = _r._ctx->host_memory_resource(); !_private && host != nullptr) {
    // The staging floor of every connection, taken now and kept: no staged GET that gets a
    // connection can then be left without staging.  A resource too short for all of them runs
    // the worker on the connections it covers (and on none: the worker cannot start).
    detail::staging_arena_options options;
    options.slots       = _cfg.max_connections;
    options.floor_bytes = _cfg.staging_floor_bytes;
    options.soft_bytes  = _cfg.min_segment_bytes;
    options.max_bytes   = _cfg.max_segment_bytes;
    options.pressure    = &_r._ctx->staging_pressure();
    _arena              = std::make_unique<detail::staging_arena>(*host, options);
    connections         = _arena->slots();
    if (connections < _cfg.max_connections) {
      CUCASCADE_LOG_ERROR(
        "rest_reactor {}: the host resource covers the {}-byte staging floor of only {} of {} "
        "connections; running on those",
        _r._tname,
        _cfg.staging_floor_bytes,
        connections,
        _cfg.max_connections);
    }
  }
  _slots.resize(connections);
  if (_ledger != nullptr) {
    // The ledger counts the configured connections.  The ones this worker cannot run are taken
    // out of circulation, so that the ledger never grants what the transport does not have.
    for (std::size_t i = connections; i < _cfg.max_connections; ++i) {
      if (_ledger->try_begin(traffic_class::legacy, nullptr) != unit_source::general) { break; }
      ++_withheld;
    }
    if (connections + _withheld < _cfg.max_connections) {
      CUCASCADE_LOG_ERROR(
        "rest_reactor {}: {} connections are reserved or protected for leases although the "
        "worker runs only {}; leased reads may wait for a connection",
        _r._tname,
        _cfg.max_connections - connections - _withheld,
        connections);
    }
  }
  _retry_heap.reserve(_cfg.max_connections);
  _copying.reserve(_cfg.max_connections);
  if (_uring_wait) {
    _transport->watch_fd(_in.wakeup.get());
  } else {
    _epoll_fd    = file_descriptor{::epoll_create1(EPOLL_CLOEXEC)};
    _retry_timer = file_descriptor{::timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC)};
    if (!_epoll_fd || !_retry_timer) {
      throw std::system_error(errno, std::system_category(), "rest_reactor: epoll/timerfd");
    }
    epoll_add(_in.wakeup.get());
    epoll_add(_retry_timer.get());
    epoll_add(_transport->completion_fd());
  }
}

reactor_worker::~reactor_worker()
{
  for (; _withheld != 0; --_withheld) {
    _ledger->end(unit_source::general, nullptr);
  }
}

net::transport_options reactor_worker::transport_options() const
{
  net::transport_options o;
  o.max_connections      = _cfg.max_connections;
  o.queue_depth          = _cfg.queue_depth;
  o.receive_buffer_bytes = _cfg.receive_buffer_bytes;
  o.max_recv_iovecs      = _cfg.max_recv_iovecs;
  o.recv_waitall         = _cfg.recv_waitall;
  o.sqpoll               = _cfg.sqpoll;
  o.single_issuer        = _cfg.single_issuer;
  o.defer_taskrun        = _cfg.defer_taskrun;
  o.register_ring_fd     = _cfg.register_ring_fd;
  o.iowq_max_unbound     = _cfg.iowq_max_unbound;
  o.iowq_max_bound       = _cfg.iowq_max_bound;
  o.iowq_cpus            = _r._iowq_cpus;
  o.sq_thread_cpu        = _r._pinned_cpu;
  o.defer_flush          = _cfg.wait_mode == reactor_wait_mode::uring;
  o.keepalive_idle_s     = _cfg.keepalive_idle_s;
  o.keepalive_interval_s = _cfg.keepalive_interval_s;
  o.keepalive_count      = _cfg.keepalive_count;
  o.so_rcvbuf            = _cfg.so_rcvbuf;
  o.so_sndbuf            = _cfg.so_sndbuf;
  o.busy_poll_us         = _cfg.busy_poll_us;
  o.tcp_user_timeout_ms  = _cfg.tcp_user_timeout_ms;
  if (_r._placement && _r._pool_index < _r._placement->nic_indices.size()) {
    auto const i    = _r._placement->nic_indices[_r._pool_index];
    auto const& nic = _r._placement->routed_nics[i];
    o.source_ipv4   = nic.source_ipv4;
    o.source_ipv6   = nic.source_ipv6;
  }
  o.connect_timeout      = _cfg.connect_timeout;
  o.conn_max_age         = std::chrono::duration_cast<std::chrono::milliseconds>(_cfg.conn_max_age);
  auto const tls         = _cfg.effective_tls();
  o.max_connection_bytes = tls.max_connection_bytes;
  o.ktls_recv_async      = net::ktls_recv_async(tls.placement, _r._ctx->services().on_ec2());
  o.user_space.waitall   = _cfg.recv_waitall;
  o.user_space.rx_record_layer = tls.fallback_rx == tls::user_space_rx::record_layer;

  o.close_with_rst          = _cfg.close_with_rst;
  o.min_mtu                 = _cfg.min_mtu;
  o.mtu_reject_max_attempts = _cfg.mtu_reject_max_attempts;
  return o;
}

void reactor_worker::epoll_add(int fd)
{
  epoll_event ev{};
  ev.events  = EPOLLIN;
  ev.data.fd = fd;
  if (::epoll_ctl(_epoll_fd.get(), EPOLL_CTL_ADD, fd, &ev) != 0) {
    throw std::system_error(errno, std::system_category(), "rest_reactor: epoll_ctl");
  }
}

// ---- slots ----------------------------------------------------------------------------------

int reactor_worker::pick_slot() const
{
  // Prefer a slot holding an idle connection (reuse; the transport checks its age and health),
  // then an empty one: connections are opened lazily, one slot at a time.
  int empty = -1;
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    if (!_slots[i].free() || _transport->busy(i)) { continue; }
    if (_transport->established(i)) { return static_cast<int>(i); }
    if (empty < 0) { empty = static_cast<int>(i); }
  }
  return empty;
}

int reactor_worker::pick_empty_slot() const
{
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    if (_slots[i].free() && !_transport->busy(i) && !_transport->established(i)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

/// Connections running metadata outside the metadata pool: control-plane jobs and unleased
/// metadata reads that overflowed into the connections data runs on.  (A private helper has no
/// ledger: every one of its control jobs counts, as before.)
std::size_t reactor_worker::overflow_metadata_slots() const noexcept
{
  return static_cast<std::size_t>(std::count_if(_slots.begin(), _slots.end(), [](auto const& s) {
    if (s.unit == unit_source::control || s.lease != nullptr) { return false; }
    return s.ctl != nullptr || (s.data != nullptr && s.data->exec != nullptr &&
                                s.data->exec->traffic == traffic_class::metadata);
  }));
}

std::size_t reactor_worker::free_slots() const
{
  std::size_t n = 0;
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    if (_slots[i].free() && !_transport->busy(i)) { ++n; }
  }
  return n;
}

/// Free connections the managed backlog could start on: the free slots, less what leases hold
/// in reserve or have protected for them.
std::size_t reactor_worker::legacy_free_slots() const
{
  auto const free = free_slots();
  return _ledger == nullptr ? free : std::min(free, _ledger->counts().unleased_available());
}

void reactor_worker::release_slot(std::size_t index) noexcept
{
  release_unit(index);
  auto& s = _slots[index];
  s.data.reset();
  s.ctl.reset();
  s.held = false;
}

// ---- ledger units -------------------------------------------------------------------------------

/// Take the unit @p w runs on (work that waited in a queue: a retry).  False: it has to wait.
bool reactor_worker::begin_unit(work& w) noexcept
{
  if (_ledger == nullptr) { return true; }
  if (w.ctl != nullptr) {
    auto* lease = w.ctl->lease.get();
    w.unit = _ledger->try_begin(lease != nullptr ? lease->traffic : traffic_class::metadata, lease);
  } else if (w.data->exec != nullptr) {
    w.unit = _ledger->try_begin(w.data->exec->traffic, w.data->exec->lease.get());
  } else {
    w.unit = _ledger->try_begin(traffic_class::legacy, nullptr);
  }
  return w.unit != unit_source::none;
}

/// Take a unit for work that starts on slot @p index at once (a warm-up or upkeep exchange).
bool reactor_worker::take_unit(std::size_t index,
                               traffic_class traffic,
                               std::shared_ptr<lease_state> const& lease) noexcept
{
  if (_ledger == nullptr) { return true; }
  auto const unit = _ledger->try_begin(traffic, lease.get());
  if (unit == unit_source::none) { return false; }
  _slots[index].unit  = unit;
  _slots[index].lease = lease;
  return true;
}

/// Slot @p index holds the unit of @p w from here on.
void reactor_worker::hold_unit(std::size_t index, work& w) noexcept
{
  auto& s = _slots[index];
  s.unit  = std::exchange(w.unit, unit_source::none);
  if (s.unit == unit_source::none) { return; }
  if (w.ctl != nullptr) {
    s.lease = w.ctl->lease;
  } else if (w.data != nullptr && w.data->exec != nullptr) {
    s.lease = w.data->exec->lease;
  }
}

/// Return the unit of slot @p index to the ledger (to its lease, when it has one).  Idempotent.
void reactor_worker::release_unit(std::size_t index) noexcept
{
  auto& s = _slots[index];
  if (s.unit == unit_source::none) { return; }
  auto const unit  = std::exchange(s.unit, unit_source::none);
  auto const lease = std::move(s.lease);
  s.lease.reset();
  _ledger->end(unit, lease.get());
}

// ---- reads of the execution contract
// --------------------------------------------------------------

/// Take newly accepted reads into the worker's queues and settle the queued ones whose GETs
/// must not be issued any more.  Runs every pass, connection or not: dropping interest must not
/// wait for one.  Allocates nothing (the reads move by splicing).
void reactor_worker::admit_exec() noexcept
{
  if (_private) { return; }
  exec_list fresh;
  _in.take_exec(fresh);
  while (!fresh.empty()) {
    auto const it = fresh.begin();
    auto& entry   = **it;
    auto& queue   = entry.lease != nullptr                     ? _xleased
                    : entry.traffic == traffic_class::metadata ? _xmeta
                                                               : _xunleased;
    ++_s.exec_reads;
    queue.splice(queue.end(), fresh, it);
  }
  for (auto* queue : {&_xleased, &_xmeta, &_xunleased}) {
    for (auto it = queue->begin(); it != queue->end();) {
      if (!(*it)->stop_requested()) {
        ++it;
        continue;
      }
      auto const entry = std::move(*it);
      it               = queue->erase(it);
      drop_exec(entry,
                entry->operation->cancel_requested()
                  ? exec_error(io_exec_errc::cancelled, "rest_reactor: interest was cancelled")
                  : exec_error(io_exec_errc::cancelled,
                               "rest_reactor: not issued, an earlier GET of the read failed"));
    }
  }
}

void reactor_worker::drop_exec(std::shared_ptr<exec_read> const& entry,
                               std::exception_ptr const& error) noexcept
{
  for (; entry->next < entry->ops.size(); ++entry->next) {
    entry->state->op_dropped(entry->next, error);
    entry->ops[entry->next].reset();
  }
  deliver_exec(entry);
}

void reactor_worker::deliver_exec(std::shared_ptr<exec_read> const& entry) noexcept
{
  if (entry->delivered || entry->running != 0 || entry->next < entry->ops.size()) { return; }
  entry->delivered = true;
  entry->state->deliver(*entry->operation);
}

/// The GET @p op of a read of the execution contract is over: success (@p error null), terminal
/// failure, or @p dropped (it was issued once but must not run again).  Execution goes back
/// first: when the read's callbacks run, the connection is idle in its lease or free in the
/// ledger, and the transport no longer touches the read's storage.
void reactor_worker::settle_exec(data_op& op, std::exception_ptr error, bool dropped) noexcept
{
  auto const entry = std::move(op.exec);
  op.exec.reset();
  if (op.slot != SIZE_MAX) {
    release_unit(op.slot);
    op.slot = SIZE_MAX;
  }
  --entry->running;
  if (dropped) {
    entry->state->op_dropped(op.exec_index, std::move(error));
  } else if (error != nullptr) {
    entry->state->op_failed(op.exec_index, std::move(error));
  } else {
    ++_s.exec_gets;
    entry->state->op_succeeded(op.exec_index);
  }
  if (entry->next < entry->ops.size() && entry->stop_requested()) {
    // The read is still queued with GETs to issue, and now must not issue them: it leaves its
    // queue here rather than at the next pass, which nothing may trigger soon.
    auto& queue = entry->lease != nullptr                     ? _xleased
                  : entry->traffic == traffic_class::metadata ? _xmeta
                                                              : _xunleased;
    queue.remove(entry);
    drop_exec(entry,
              exec_error(io_exec_errc::cancelled,
                         entry->operation->cancel_requested()
                           ? "rest_reactor: interest was cancelled"
                           : "rest_reactor: not issued, an earlier GET of the read failed"));
    return;
  }
  deliver_exec(entry);
}

/// A GET that was picked to start but must not: its request was cancelled (or, for a read of
/// the execution contract, a sibling failed).  It holds no unit any more.
void reactor_worker::cancel_data(std::unique_ptr<data_op>& op) noexcept
{
  if (op == nullptr) { return; }
  if (op->exec != nullptr) {
    settle_exec(*op,
                exec_error(io_exec_errc::cancelled, "rest_reactor: interest was cancelled"),
                /*dropped=*/true);
    op.reset();
    return;
  }
  fail_data(op, std::make_error_code(std::errc::operation_canceled));
}

/// The next GET of a read in @p queue that has a unit to run on.  A read that cannot start one
/// now (its lease is busy, its own parallelism is reached) does not hold up the reads behind it.
bool reactor_worker::take_exec(exec_list& queue, work& w, bool overflow) noexcept
{
  for (auto it = queue.begin(); it != queue.end(); ++it) {
    auto& entry = **it;
    if (entry.max_parallel != 0 && entry.running >= entry.max_parallel) { continue; }
    auto const unit = _ledger->try_begin(entry.traffic, entry.lease.get(), overflow);
    if (unit == unit_source::none) { continue; }
    w.data       = std::move(entry.ops[entry.next]);
    w.data->exec = *it;
    w.unit       = unit;
    ++entry.next;
    ++entry.running;
    // With its last GET the read leaves the queue: the GETs in flight own it from here.
    if (entry.next == entry.ops.size()) { queue.erase(it); }
    return true;
  }
  return false;
}

/// The next control-plane job, if one waits and metadata has a unit: of the metadata pool, or
/// (with @p overflow) a free unreserved connection.
bool reactor_worker::take_control_job(work& w, bool overflow)
{
  if (!_in.has_control()) { return false; }
  auto unit = unit_source::none;
  if (_ledger != nullptr) {
    unit = _ledger->try_begin(traffic_class::metadata, nullptr, overflow);
    if (unit == unit_source::none) { return false; }
  } else if (!overflow) {
    return false;
  }
  while (_in.take_control(w.ctl)) {
    if (w.ctl != nullptr) {
      w.unit = unit;
      return true;
    }
  }
  if (_ledger != nullptr) { _ledger->end(unit, nullptr); }
  return false;
}

/// Metadata: control-plane jobs and unleased metadata reads, in turn when both wait.
bool reactor_worker::take_metadata(work& w, bool overflow)
{
  for (int pass = 0; pass < 2; ++pass) {
    if ((pass == 0) == _metadata_jobs_first) {
      if (take_control_job(w, overflow)) {
        _metadata_jobs_first = false;
        return true;
      }
    } else if (_ledger != nullptr && take_exec(_xmeta, w, overflow)) {
      _metadata_jobs_first = true;
      return true;
    }
  }
  return false;
}

/// Data without a lease: unleased reads of the execution contract and the managed backlog, in
/// turn when both wait, on the connections neither reserved nor protected for leases.
bool reactor_worker::take_data(work& w, std::size_t free_connections)
{
  for (int pass = 0; pass < 2; ++pass) {
    if ((pass == 0) == _exec_data_first) {
      if (_ledger != nullptr && take_exec(_xunleased, w, /*overflow=*/true)) {
        _exec_data_first = false;
        return true;
      }
      continue;
    }
    if (_pending.empty() && _active == nullptr && _in.requests.size_approx() == 0) { continue; }
    auto unit = unit_source::none;
    if (_ledger != nullptr) {
      unit = _ledger->try_begin(traffic_class::legacy, nullptr);
      if (unit == unit_source::none) { continue; }
    }
    try {
      w.data = next_fresh(free_connections);
    } catch (...) {
      if (_ledger != nullptr) { _ledger->end(unit, nullptr); }
      throw;
    }
    if (w.data != nullptr) {
      w.unit           = unit;
      _exec_data_first = true;
      return true;
    }
    if (_ledger != nullptr) { _ledger->end(unit, nullptr); }
  }
  return false;
}

// ---- intake -----------------------------------------------------------------------------------

void reactor_worker::expand_active(std::size_t free_connections)
{
  if (_active == nullptr || _active->empty()) { return; }
  auto slice            = _active->take_front();
  auto const slice_size = slice.size();
  try {
    if (slice.needs_staging() && !slice.has_device_request()) {
      throw std::invalid_argument("rest_reactor: a staged read must have a device destination");
    }
    auto const* file = dynamic_cast<rest_io_object const*>(_active->obj.get());
    if (file == nullptr) {
      throw std::invalid_argument("rest_reactor: logical request belongs to another backend");
    }
    // Footer-probe opens already fetched this suffix: a contiguous host-only slice inside the
    // stash is served from it instead of a second GET.
    if (slice.is_host_request() && slice.is_contiguous()) {
      auto const& stash = file->stash();
      auto const lo     = file->stash_window_lo();
      auto const hi     = stash == nullptr ? lo : lo + stash->size();
      if (stash != nullptr && slice.rng.offset >= lo && slice.rng.offset <= hi &&
          slice.rng.size <= hi - slice.rng.offset) {
        auto* dst = std::get<std::uint8_t*>(slice.h_buffer.buffer);
        std::memcpy(dst, stash->data() + (slice.rng.offset - lo), slice.rng.size);
        _r._queued_bytes.fetch_sub(slice_size, std::memory_order_relaxed);
        if (slice.on_complete != nullptr) { (*slice.on_complete)({}, true); }
        _active->coordinator->on_complete();
        if (_active->empty()) { _active.reset(); }
        return;
      }
    }
    _upkeep_bucket        = file->bucket();
    auto const block_size = _r.staging_block_size();
    auto const target =
      dynamic_segment_target(_r._queued_bytes.load(std::memory_order_relaxed), free_connections);
    auto ranges = physical_ranges(slice, target, block_size, _cfg);
    for (auto& io_rng : ranges) {
      io_rng.size =
        io_rng.offset >= file->size() ? 0 : std::min(io_rng.size, file->size() - io_rng.offset);
    }
    std::erase_if(ranges, [](range const& io_rng) { return io_rng.empty(); });
    if (ranges.empty()) { throw std::runtime_error("rest_reactor: empty physical plan"); }

    std::vector<std::unique_ptr<data_op>> expanded;
    expanded.reserve(ranges.size());
    std::size_t logical_bytes = 0;
    for (auto const io_rng : ranges) {
      auto op               = std::make_unique<io_op_request>();
      op->obj               = _active->obj;
      op->io_rng            = io_rng;
      op->iovecs            = operation_iovecs(slice, io_rng, block_size);
      op->coordinator       = _active->coordinator;
      op->on_complete       = slice.on_complete;
      op->completion_chunks = operation_chunks(slice, io_rng, block_size);
      if (slice.has_device_request()) {
        op->device_copy = std::make_unique<device_cpy_request>(
          device_cpy_request{slice.rng, slice.d_buffer, slice.d_buffer.device_id, slice.d_parts});
        // A null stream handle means the legacy default stream to the caller; on this thread
        // it could mean the per-thread one, so name it explicitly.
        if (op->device_copy->d_buffer.stream.get() == nullptr) {
          op->device_copy->d_buffer.stream = ::cuda::stream_ref{cudaStreamLegacy};
        }
      }
      auto request           = std::make_unique<data_op>();
      request->object        = file->get_object_ref();
      request->needs_staging = slice.needs_staging();
      request->logical_bytes = intersect(slice.rng, io_rng).size;
      logical_bytes += request->logical_bytes;
      request->op = std::move(op);
      expanded.push_back(std::move(request));
    }
    // A scattered staged read may leave out the bytes between its parts; any other plan covers
    // its slice exactly.
    bool const may_skip = slice.d_parts != nullptr && slice.needs_staging();
    if (logical_bytes != slice_size && !(may_skip && logical_bytes < slice_size)) {
      throw std::runtime_error("rest_reactor: physical plan does not cover logical slice");
    }
    // All or nothing: a failed append rolls the queue back and the catch below settles the
    // slice's one credit.  The extra credits are added only once every operation is queued (none
    // can run before this thread's next submit()), so no credit is ever left without an owner.
    auto const pending_before = _pending.size();
    try {
      for (auto& request : expanded) {
        _pending.push_back(std::move(request));
      }
    } catch (...) {
      while (_pending.size() != pending_before) {
        _pending.pop_back();
      }
      throw;
    }
    _active->coordinator->add_tasks(expanded.size() - 1);
    // The slice was queued at its full size; the bytes no GET will fetch leave the backlog now.
    _r._queued_bytes.fetch_sub(slice_size - logical_bytes, std::memory_order_relaxed);
  } catch (...) {
    _r._queued_bytes.fetch_sub(slice_size, std::memory_order_relaxed);
    if (slice.on_complete != nullptr) { (*slice.on_complete)(slice.h_buffer.fragments(), false); }
    _active->coordinator->report_error(std::current_exception());
  }
  if (_active->empty()) { _active.reset(); }
}

std::unique_ptr<reactor_worker::data_op> reactor_worker::next_fresh(std::size_t free_connections)
{
  auto const canceled = std::make_error_code(std::errc::operation_canceled);
  for (;;) {
    while (!_pending.empty() && !_pending.front()->op->coordinator->should_continue()) {
      auto op = std::move(_pending.front());
      _pending.pop_front();
      _r._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
      fail_data(op, canceled);
    }
    if (!_pending.empty()) {
      auto op = std::move(_pending.front());
      _pending.pop_front();
      _r._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
      return op;
    }
    if (_active != nullptr && !_active->coordinator->should_continue()) {
      _r._queued_bytes.fetch_sub(_active->remaining_bytes(), std::memory_order_relaxed);
      _active->cancel_remaining(canceled);
      _active.reset();
    }
    if (_active == nullptr) {
      if (!_in.requests.try_dequeue(_active)) { return nullptr; }
      if (_active == nullptr) { continue; }
      ++_s.requests_started;
      // A group with no slices owes no completions; expanding it would spin forever.
      if (_active->empty()) {
        _active.reset();
        continue;
      }
    }
    expand_active(free_connections);
  }
}

reactor_worker::work reactor_worker::next_work(std::size_t free_connections)
{
  work w;
  // Retries that came due and free stale-connection retries: the first with a unit to run on.
  // One that waits for a unit of its lease (or for an unreserved one) does not hold up the rest.
  for (auto it = _ready.begin(); it != _ready.end(); ++it) {
    if (!begin_unit(*it)) { continue; }
    w = std::move(*it);
    _ready.erase(it);
    return w;
  }
  // Leased reads: their connections are reserved, so nothing queued is in their way.
  if (_ledger != nullptr && take_exec(_xleased, w, /*overflow=*/true)) { return w; }
  // Metadata -- control-plane jobs (blocking callers) and unleased metadata reads -- goes before
  // data.  On the metadata pool it waits for nothing else.  Beyond the pool it overflows into
  // the connections data runs on, but while data is waiting it may hold at most half of the
  // connections there and take at most that many free slots in a row, so neither a footer batch
  // nor a stream of metadata calls can starve demand reads (on a one-connection worker the two
  // alternate).
  bool const data_waiting = !_pending.empty() || _active != nullptr ||
                            _in.requests.size_approx() != 0 || !_xunleased.empty();
  if (!data_waiting) { _control_streak = 0; }
  std::size_t const control_cap =
    data_waiting ? std::max<std::size_t>(1, _slots.size() / 2) : _slots.size();
  bool const overflow = overflow_metadata_slots() < control_cap && _control_streak < control_cap;
  if (take_metadata(w, overflow)) {
    if (data_waiting && w.unit != unit_source::control) { ++_control_streak; }
    return w;
  }
  if (take_data(w, free_connections)) {
    _control_streak = 0;
    return w;
  }
  // No data could start: metadata takes whatever is free.
  if (!overflow) { std::ignore = take_metadata(w, /*overflow=*/true); }
  return w;
}

// ---- submission -------------------------------------------------------------------------------

void reactor_worker::submit()
{
  admit_exec();
  _starved = false;
  for (;;) {
    int slot = pick_slot();
    if (slot < 0) { break; }
    auto w = next_work(legacy_free_slots());
    if (!w) {
      // A slot is free and yet nothing started: what waits has no ledger unit to run on.
      _starved = !_ready.empty();
      break;
    }
    // The free stale-connection retry goes to an empty slot (a fresh connection), not to another
    // pooled one that may be just as stale; with none empty, the slot's connection is replaced.
    if ((w.data != nullptr && w.data->fresh) || (w.ctl != nullptr && w.ctl->fresh_connection)) {
      if (int const empty = pick_empty_slot(); empty >= 0) { slot = empty; }
    }
    auto const index = static_cast<std::size_t>(slot);
    // The slot holds the unit from here: every way out of it (release_slot, a retry, the
    // settling of a read of the execution contract) returns it.
    hold_unit(index, w);
    if (w.ctl != nullptr) {
      start_control(index, std::move(w.ctl));
      continue;
    }
    auto& op = w.data;
    if (op->exec != nullptr ? op->exec->stop_requested()
                            : !op->op->coordinator->should_continue()) {
      release_unit(index);
      cancel_data(op);
      continue;
    }
    // Staging is taken with the connection, so it is always there (the arena keeps a floor per
    // connection); a lease smaller than the GET shortens it and queues the rest (stage).
    if (op->needs_staging && !op->lease && !stage(*op)) {
      release_unit(index);
      op.reset();
      continue;
    }
    start_data(index, std::move(op));
  }
  if (!_uring_wait) { _transport->flush(); }
}

bool reactor_worker::stage(data_op& request) noexcept
{
  try {
    if (_arena == nullptr) {
      throw std::runtime_error("rest_reactor: staged device read requires host memory resource");
    }
    auto& op   = *request.op;
    auto lease = _arena->acquire(op.io_rng.size);
    if (!lease) {
      // Only with more staged GETs than connections, which submit() never starts.  It stays an
      // rmm::out_of_memory, which the engine retries (a runtime_error is fatal there).
      throw rmm::out_of_memory("rest_reactor: no pinned staging for " + request.object.bucket +
                               "/" + request.object.key);
    }
    auto const blocks     = lease.blocks();
    auto const block_size = _arena->block_size();
    auto const granted    = std::min(op.io_rng.size, lease.size_bytes());
    op.iovecs.clear();
    op.iovecs.reserve(blocks.size());
    // The last step that can fail: past it the operation is this GET, whole or shortened.
    if (granted < op.io_rng.size) {
      split_tail(request, granted);
      ++_s.staging_splits;
    }
    auto remaining = op.io_rng.size;
    for (auto* block : blocks) {
      if (remaining == 0) { break; }
      auto const bytes = std::min(block_size, remaining);
      op.iovecs.push_back(iovec{block, bytes});
      remaining -= bytes;
    }
    request.lease = std::move(lease);
    return true;
  } catch (...) {
    request.op->finish_error(std::current_exception());
    ++_s.failures;
    return false;
  }
}

/// Shorten @p head to its first @p head_bytes and queue the rest of its range as the next GET
/// to start.  All or nothing: on a throw @p head and the queues are as they were.
void reactor_worker::split_tail(data_op& head, std::size_t head_bytes)
{
  auto& op = *head.op;
  range const head_rng{op.io_rng.offset, head_bytes};
  range const tail_rng{op.io_rng.offset + head_bytes, op.io_rng.size - head_bytes};
  // A staged read always has a device destination (expand_active).
  auto const head_logical = intersect(op.device_copy->req_rng, head_rng).size;

  auto tail_op               = std::make_unique<io_op_request>();
  tail_op->obj               = op.obj;
  tail_op->kind              = op.kind;
  tail_op->io_rng            = tail_rng;
  tail_op->coordinator       = op.coordinator;
  tail_op->on_complete       = op.on_complete;
  tail_op->completion_chunks = op.completion_chunks;
  tail_op->device_copy       = std::make_unique<device_cpy_request>(*op.device_copy);
  auto tail                  = std::make_unique<data_op>();
  tail->object               = head.object;
  tail->needs_staging        = true;
  tail->logical_bytes        = head.logical_bytes - std::min(head.logical_bytes, head_logical);
  tail->op                   = std::move(tail_op);
  auto const tail_logical    = tail->logical_bytes;

  // Front of the fresh queue: the rest of a range goes out before anything planned after it.
  _pending.push_front(std::move(tail));
  // Its credit, while the head still holds its own (the count cannot be zero).
  op.coordinator->add_tasks(1);
  _r._queued_bytes.fetch_add(tail_logical, std::memory_order_relaxed);
  op.io_rng          = head_rng;
  head.logical_bytes = head_logical;
}

void reactor_worker::unstage(data_op& op) noexcept
{
  if (!op.lease) { return; }
  op.lease.reset();
  op.op->iovecs.clear();
}

void reactor_worker::service_staging()
{
  if (_arena == nullptr) { return; }
  // A trim asked for from outside (rest_reactor::trim_staging): down to the floor.
  if (_in.trim_requested.exchange(false, std::memory_order_acq_rel)) {
    _arena->trim(/*to_floor=*/true);
  }
  // Another reactor of the pool was refused staging: give back what this one has free above
  // its keep, now that submit() has started what it could (each lease looks too; this covers a
  // worker that takes none for a while).
  _arena->heed();
  if (!_arena->above_retained()) {
    _idle_since.reset();
    return;
  }
  // What it has not needed lately goes back while it works...
  auto const now = clock_type::now();
  _arena->decay(now);
  // ...and all it holds above its keep once the worker has been idle a while (not at once: a
  // scan's GETs come in bursts, and each gap would return and re-take it).
  if (!_arena->above_retained() || !idle()) {
    _idle_since.reset();
    return;
  }
  if (!_idle_since) {
    _idle_since = now;
  } else if (now - *_idle_since >= staging_idle_trim_delay) {
    _arena->settle();
    _idle_since.reset();
  }
}

void reactor_worker::start_data(std::size_t index, std::unique_ptr<data_op> op)
{
  auto& s = _slots[index];
  s.data  = std::move(op);
  auto& d = *s.data;
  d.slot  = index;
  try {
    // The endpoint a later warm-up or upkeep goes to (expand_active does this for a managed
    // read).
    if (d.exec != nullptr && _upkeep_bucket != d.object.bucket) {
      _upkeep_bucket = d.object.bucket;
    }
    auto auth = _r._ctx->authorizer()->authorize(d.object, request_method::GET, presign_ttl(_cfg));
    net::exchange x;
    x.method         = http::method::get;
    x.url            = std::move(auth.url);
    x.headers        = std::move(auth.headers);
    x.range          = std::pair{d.op->io_rng.offset, d.op->io_rng.offset + d.op->io_rng.size - 1};
    x.if_match       = std::string(conditional_tag(d.op->obj.get()));
    x.target         = net::body_target::sink;
    x.sink           = d.op->iovecs;
    x.accept_status  = 0;
    x.require_length = true;
    if (_cfg.stall_speed_limit_bytes > 0 && _cfg.stall_time_s > 0) {
      x.stall_bytes_per_s = static_cast<std::uint64_t>(_cfg.stall_speed_limit_bytes);
      x.stall_time        = std::chrono::seconds{_cfg.stall_time_s};
    }
    x.fresh_connection = d.fresh;
    d.fresh            = false;
    auto const* ev     = testing::g_events.load(std::memory_order_acquire);
    if (ev != nullptr && ev->on_get_started) {
      ev->on_get_started(d.object.key, d.attempt + d.auth_attempt, _s.waits);
    }
    if (ev != nullptr && ev->before_get_submit) { ev->before_get_submit(d.object.key); }
    _transport->submit(index, std::move(x));
    // Counted once the transport took it (a throw above leaves nothing in flight); a synchronous
    // failure inside submit() is a completion the next poll() reports, which decrements.
    ++_inflight;
    _s.max_inflight = std::max<std::uint64_t>(_s.max_inflight, _inflight);
  } catch (net::transport_fatal_error const&) {
    throw;
  } catch (...) {
    fail_data(s.data, std::current_exception());
    release_slot(index);
  }
}

void reactor_worker::start_control(std::size_t index, std::shared_ptr<control_job> job)
{
  using kind = control_job::kind;
  if (job->canceled.load(std::memory_order_acquire)) {
    release_unit(index);
    job->error = canceled_exception("rest_reactor: control request canceled");
    complete_control(job);
    return;
  }
  auto& s = _slots[index];
  s.ctl   = job;
  try {
    net::exchange x;
    x.timeout = control_timeout(_cfg);
    authorized_request auth;
    switch (job->k) {
      case kind::head:
        auth =
          _r._ctx->authorizer()->authorize(job->object, request_method::HEAD, presign_ttl(_cfg));
        x.method        = http::method::head;
        x.target        = net::body_target::discard;
        x.accept_status = 200;
        break;
      case kind::probe:
        auth =
          _r._ctx->authorizer()->authorize(job->object, request_method::GET, presign_ttl(_cfg));
        x.method         = http::method::get;
        x.suffix_bytes   = job->probe_bytes;
        x.target         = net::body_target::buffer;
        x.buffer_limit   = job->probe_bytes;
        x.accept_status  = 206;
        x.require_length = true;
        break;
      case kind::list:
      case kind::warm:
        auth = _r._ctx->authorizer()->authorize_list(job->bucket, job->query, presign_ttl(_cfg));
        x.method = http::method::get;
        x.target = job->k == kind::list ? net::body_target::buffer : net::body_target::discard;
        x.buffer_limit     = std::size_t{256} << 20;
        x.accept_status    = job->k == kind::list ? 200 : 0;
        x.fresh_connection = job->fresh_connection;
        break;
    }
    x.url     = std::move(auth.url);
    x.headers = std::move(auth.headers);
    _transport->submit(index, std::move(x));
  } catch (net::transport_fatal_error const&) {
    throw;
  } catch (...) {
    job->error = std::current_exception();
    release_slot(index);
    complete_control(job);
  }
}

void reactor_worker::abort_canceled() noexcept
{
  // A canceled control job still holds its slot (and, for a footer probe, its budget) until its
  // exchange retires.  Without a request timeout that could be never: cut it short instead.
  if (!_in.abort_requested.exchange(false, std::memory_order_acq_rel)) { return; }
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto const& job = _slots[i].ctl;
    if (job != nullptr && job->canceled.load(std::memory_order_acquire)) { _transport->abort(i); }
  }
}

void reactor_worker::maybe_warm()
{
  if (_private || !_in.warm_requested.exchange(false, std::memory_order_acq_rel)) { return; }
  std::string bucket;
  bool all          = false;
  std::size_t units = 0;
  std::shared_ptr<lease_state> lease;
  {
    std::lock_guard lock{_in.warm_mtx};
    bucket = _in.warm_bucket;
    all    = std::exchange(_in.warm_all, false);
    units  = std::exchange(_in.warm_units, 0);
    lease  = std::move(_in.warm_lease);
    _in.warm_lease.reset();
  }
  // A warm-up asked for through the execution contract names no bucket: it goes to the one this
  // worker was last warmed against or last read from.  Before either there is no endpoint to
  // connect to, and the first GETs open the connections themselves.
  if (bucket.empty()) { bucket = _upkeep_bucket; }
  if (bucket.empty()) { return; }
  _upkeep_bucket = bucket;
  // One real exchange per idle slot, each on a fresh connection, so TCP, TLS and HTTP are
  // validated and the whole pool is hot before the reads arrive.
  if (all) { warm_slots(bucket, _slots.size(), /*fresh=*/true, nullptr); }
  // The connections of a lease, on the lease's own units...
  if (lease != nullptr) { warm_slots(bucket, lease->units, /*fresh=*/false, lease); }
  // ...and connections of the pool at large, as metadata: only what is not connected yet.
  if (units != 0) { warm_slots(bucket, units, /*fresh=*/false, nullptr); }
}

/// Start warm-up exchanges until @p wanted connections are (being) established, as far as idle
/// slots and ledger units allow.  With @p fresh every idle slot counts and gets a new connection;
/// otherwise the connections that exist count and only empty slots are connected.  Under
/// @p lease the exchanges run on the lease's units; else they run as metadata.
void reactor_worker::warm_slots(std::string const& bucket,
                                std::size_t wanted,
                                bool fresh,
                                std::shared_ptr<lease_state> const& lease)
{
  std::size_t have = 0;
  if (!fresh) {
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      if (_transport->established(i)) { ++have; }
    }
  }
  for (std::size_t i = 0; i < _slots.size() && have < wanted; ++i) {
    if (!_slots[i].free() || _transport->busy(i)) { continue; }
    if (!fresh && _transport->established(i)) { continue; }
    auto job              = std::make_shared<control_job>();
    job->k                = control_job::kind::warm;
    job->bucket           = bucket;
    job->query            = "list-type=2&max-keys=0";
    job->slot             = static_cast<int>(i);
    job->fresh_connection = fresh;
    job->lease            = lease;
    // Everything that can fail to allocate is done: the unit is taken last, and start_control
    // gives it back on every path.
    if (!take_unit(i, lease != nullptr ? lease->traffic : traffic_class::metadata, lease)) {
      break;
    }
    ++_s.warmups;
    ++have;
    start_control(i, std::move(job));
  }
}

bool reactor_worker::idle() const noexcept
{
  if (_inflight != 0 || !_copying.empty() || !_ready.empty() || !_pending.empty() ||
      _active != nullptr || !_retry_heap.empty() || !_xleased.empty() || !_xmeta.empty() ||
      !_xunleased.empty()) {
    return false;
  }
  return std::all_of(_slots.begin(), _slots.end(), [](auto const& s) { return s.free(); });
}

void reactor_worker::maybe_upkeep()
{
  // HTTP/1.1 idle upkeep (off by default: libcurl's upkeep is a no-op on HTTP/1.1).  While idle,
  // each established connection gets one zero-key LIST per interval, staggered so the pool never
  // bursts.
  if (_private || !_cfg.upkeep_http1 || _cfg.upkeep_interval.count() <= 0 ||
      _upkeep_bucket.empty()) {
    return;
  }
  auto const now = clock_type::now();
  if (now < _next_upkeep) { return; }
  if (!idle()) {
    // Busy: nothing to keep alive; look again an interval later (never a zero wait timeout).
    _next_upkeep = now + _cfg.upkeep_interval;
    return;
  }
  auto const established = std::max<std::size_t>(1, _transport->established_count());
  _next_upkeep           = now + _cfg.upkeep_interval / static_cast<long>(established);
  for (std::size_t k = 0; k < _slots.size(); ++k) {
    auto const i = (_upkeep_cursor + k) % _slots.size();
    if (!_transport->established(i) || _transport->busy(i) || !_slots[i].free()) { continue; }
    if (now - _transport->idle_since(i) < _cfg.upkeep_interval / 2) { continue; }
    _upkeep_cursor = i + 1;
    auto job       = std::make_shared<control_job>();
    job->k         = control_job::kind::warm;
    job->bucket    = _upkeep_bucket;
    job->query     = "list-type=2&max-keys=0";
    job->slot      = static_cast<int>(i);
    // Upkeep is metadata; with every unit reserved or busy it waits for the next interval.
    if (!take_unit(i, traffic_class::metadata, nullptr)) { break; }
    ++_s.upkeeps;
    start_control(i, std::move(job));
    // Not a fresh connection: the point is to use the one that is there.
    break;
  }
  if (!_uring_wait) { _transport->flush(); }
}

// ---- completion -------------------------------------------------------------------------------

void reactor_worker::count_status(unsigned status) noexcept
{
  switch (status / 100) {
    case 2: ++_s.responses_2xx; break;
    case 3: ++_s.responses_3xx; break;
    case 4: ++_s.responses_4xx; break;
    case 5: ++_s.responses_5xx; break;
    default: break;
  }
}

void reactor_worker::process_completions()
{
  for (auto& c : _transport->poll()) {
    auto& s = _slots[c.slot];
    count_status(c.result.meta.status);
    if (s.data != nullptr) {
      --_inflight;
      bool held = false;
      try {
        held = finish_data(c.slot, c.result);
      } catch (...) {
        // An allocation failure while judging the response (its diagnostics): every hand-off
        // out of the slot is nothrow, so the operation is still here; fail just this one.
        fail_data(s.data, std::current_exception());
      }
      if (!held) { release_slot(c.slot); }
    } else if (s.ctl != nullptr) {
      finish_control(c.slot, c.result);
    }
  }
}

void reactor_worker::fail_data(std::unique_ptr<data_op>& op,
                               grouped_coordinator::error_type const& error,
                               bool host_data_valid) noexcept
{
  if (op == nullptr) { return; }
  ++_s.failures;
  if (op->exec != nullptr) {
    settle_exec(*op, to_exception(error));
    op.reset();
    return;
  }
  op->op->finish_error(error, host_data_valid);
  op.reset();
}

void reactor_worker::fail_work(work& w,
                               grouped_coordinator::error_type const& data_error,
                               std::exception_ptr const& control_error) noexcept
{
  if (w.data != nullptr) { fail_data(w.data, data_error); }
  if (w.ctl != nullptr) {
    w.ctl->error = control_error;
    complete_control(w.ctl);
    w.ctl.reset();
  }
}

void reactor_worker::push_ready(work w, bool front) noexcept
{
  try {
    // Strong guarantee: a failed growth leaves `w` untouched.
    if (front) {
      _ready.push_front(std::move(w));
    } else {
      _ready.push_back(std::move(w));
    }
  } catch (...) {
    auto const error = std::current_exception();
    fail_work(w, error, error);
  }
}

/// Throws (a failed heap growth) with @p w untouched, so the caller can still fail it.
void reactor_worker::schedule_retry(work& w, clock_type::duration delay)
{
  reserve_one_more(_retry_heap);
  ++_s.retries;
  _retry_heap.push_back(retry_entry{clock_type::now() + delay, std::move(w)});
  std::push_heap(_retry_heap.begin(), _retry_heap.end(), retry_later);
  arm_retry_timer();
}

void reactor_worker::retry_data(std::unique_ptr<data_op> op,
                                http::response_meta const& meta,
                                bool is_auth,
                                std::string const& reason) noexcept
{
  // The operation stays owned by `w` until the heap holds it: a failure anywhere in between
  // (the diagnostic text, the backoff, the heap growth) fails it instead of dropping it.
  work w{std::move(op), nullptr};
  // The connection goes back for the backoff, and with it the ledger unit: the retry takes one
  // again when it is due (a leased read's, from its lease).
  if (w.data->slot != SIZE_MAX) {
    release_unit(w.data->slot);
    w.data->slot = SIZE_MAX;
  }
  if (w.data->exec != nullptr && w.data->exec->stop_requested()) {
    // Nobody wants the bytes any more (or a sibling GET failed): not worth another attempt.
    cancel_data(w.data);
    return;
  }
  try {
    auto& d = *w.data;
    // The staging goes back for the backoff: the retry fetches the whole range again.
    unstage(d);
    auto& attempt    = is_auth ? d.auth_attempt : d.attempt;
    auto const limit = is_auth ? _cfg.max_auth_retry_attempts : _cfg.max_retry_attempts;
    if (attempt + 1 >= limit) {
      fail_data(w.data,
                std::make_exception_ptr(std::runtime_error("rest_reactor: exhausted retries (" +
                                                           reason + ") for " + d.object.bucket +
                                                           "/" + d.object.key)));
      return;
    }
    auto const delay = compute_backoff(d.attempt, meta, _cfg);
    CUCASCADE_LOG_WARN("rest_reactor: retrying {}/{} after {} (attempt {}/{})",
                       d.object.bucket,
                       d.object.key,
                       reason,
                       attempt + 1,
                       limit);
    ++attempt;
    if (is_auth) { ++_s.auth_retries; }
    schedule_retry(w, delay);
  } catch (...) {
    auto const error = std::current_exception();
    fail_work(w, error, error);
  }
}

/// @return true when the slot stays occupied (a held device copy).
bool reactor_worker::finish_data(std::size_t index, net::exchange_result& r)
{
  auto& slot              = _slots[index];
  auto& request           = *slot.data;
  auto& op                = *request.op;
  auto const io_rng       = op.io_rng;
  auto const status       = static_cast<unsigned>(r.meta.status);
  auto const& ec          = r.ec;
  std::string const where = request.object.bucket + "/" + request.object.key;
  if (auto const* ev = testing::g_events.load(std::memory_order_acquire);
      ev != nullptr && ev->on_get_finished) {
    ev->on_get_finished(
      request.object.key, request.attempt + request.auth_attempt, status, _s.waits);
  }

  // A pooled connection that died before any response byte: one free retry on a fresh one
  // (curl's retry of a reused connection), not counted against max_retry_attempts.
  if (ec == make_error_code(errc::stale_connection) && !request.stale_retried) {
    request.stale_retried = true;
    request.fresh         = true;
    ++_s.stale_retries;
    unstage(request);     // it leaves the connection; submit() stages it again
    release_unit(index);  // and takes a unit again when it is picked
    request.slot = SIZE_MAX;
    push_ready(work{std::move(slot.data), nullptr}, /*front=*/true);
    return false;
  }

  bool const full_object = io_rng.offset == 0 && op.obj != nullptr && io_rng.size == op.obj->size();
  bool const range_status = status == 206 || (status == 200 && full_object);
  if (!ec && status == 206) {
    // The range must be exactly the one requested (start, end and object size): a body of the
    // requested length under a different range is not the requested bytes.  io_rng is never
    // empty and lies within the object (expand_active), so the server cannot shorten it.
    auto const& cr        = r.meta.range;
    auto const want_first = static_cast<std::uint64_t>(io_rng.offset);
    auto const want_last  = want_first + io_rng.size - 1;
    if (!cr || cr->unsatisfied || cr->first != want_first || cr->last != want_last ||
        (op.obj != nullptr && cr->complete != op.obj->size())) {
      fail_data(slot.data,
                std::make_exception_ptr(std::runtime_error(
                  "rest_reactor: 206 Content-Range mismatch (got '" + describe_range(r.meta) +
                  "', requested bytes " + std::to_string(want_first) + "-" +
                  std::to_string(want_last) + ") for " + where)));
      return false;
    }
  }
  bool const complete_body    = r.body_complete && r.body_bytes == io_rng.size;
  std::string_view const etag = r.meta.etag.view();
  if (auto const expected = conditional_tag(op.obj.get()); !expected.empty()) {
    bool const accepted = !ec && range_status && complete_body;
    // The status line is enough: whatever the refusal's body, the precondition failed and no
    // retry can change that.
    if (!ec && status == 412) {
      fail_data(slot.data,
                std::make_exception_ptr(
                  object_changed_error(op.obj->object_path(), std::string(expected), {})));
      return false;
    }
    if (accepted && etag != expected) {
      fail_data(slot.data,
                std::make_exception_ptr(object_changed_error(
                  op.obj->object_path(), std::string(expected), std::string(etag))));
      return false;
    }
  }
  if (!ec && range_status && complete_body) {
    ++_s.gets;
    _s.get_bytes += io_rng.size;
    if (request.exec != nullptr) {
      // Validated: the connection is free again before the read's consumer hears of it, and
      // whatever the consumer does with the bytes (a device copy) holds no connection.
      settle_exec(request, nullptr);
      return false;
    }
    if (!request.is_device()) {
      op.finish_success();
      return false;
    }
    return start_copy(index);
  }
  if (!ec && status == 200 && !full_object) {
    fail_data(slot.data,
              std::make_exception_ptr(
                std::runtime_error("rest_reactor: server ignored Range for " + where)));
    return false;
  }
  bool const short_read = !ec && range_status && !complete_body;
  bool const retriable =
    short_read || (ec && is_retriable(ec)) || (!ec && is_retriable_status(status));
  bool const auth_retriable = !ec && status == 403;
  auto const reason         = ec           ? ec.message()
                              : short_read ? std::string("short read")
                                           : "HTTP " + std::to_string(status);
  if (retriable || auth_retriable) {
    retry_data(std::move(slot.data), r.meta, auth_retriable && !retriable, reason);
    return false;
  }
  fail_data(
    slot.data,
    std::make_exception_ptr(std::runtime_error("rest_reactor: " + reason + " for " + where)));
  return false;
}

void reactor_worker::complete_control(std::shared_ptr<control_job> const& job) noexcept
{
  complete_job(job);
}

void reactor_worker::finish_control(std::size_t index, net::exchange_result& r) noexcept
{
  // `w` owns the job until it is completed or handed to a queue: a failure in between (the
  // diagnostic text, the backoff, the heap growth) completes it with that error, so its waiting
  // caller is never left without an answer.
  work w{nullptr, std::move(_slots[index].ctl)};
  release_slot(index);
  try {
    auto& job  = *w.ctl;
    using kind = control_job::kind;
    if (job.k == kind::warm) {
      // Warm-up / upkeep: the exchange is what was bought; failures never fail a read.
      if (r.ec) {
        CUCASCADE_LOG_DEBUG(
          "rest_reactor: warm-up exchange to {} failed: {}", job.bucket, r.ec.message());
      }
      job.result = std::move(r);
      complete_control(w.ctl);
      return;
    }
    if (r.ec == make_error_code(errc::stale_connection) && !job.stale_retried) {
      job.stale_retried    = true;
      job.fresh_connection = true;
      ++_s.stale_retries;
      push_ready(std::move(w), /*front=*/true);
      return;
    }
    auto const status    = static_cast<unsigned>(r.meta.status);
    bool const retriable = (r.ec && is_retriable(r.ec)) || (!r.ec && is_retriable_status(status));
    if (retriable && !job.canceled.load(std::memory_order_acquire)) {
      job.last_error = r.ec ? r.ec.message() : "HTTP " + std::to_string(status);
      if (job.attempt + 1 < _cfg.max_retry_attempts) {
        CUCASCADE_LOG_WARN("rest_reactor: retrying control request after {} (attempt {}/{})",
                           job.last_error,
                           job.attempt + 1,
                           _cfg.max_retry_attempts);
        auto const delay = compute_backoff(job.attempt, r.meta, _cfg);
        ++job.attempt;
        schedule_retry(w, delay);
        return;
      }
      job.exhausted = true;
    }
    if (!r.ec && job.k == kind::head && status == 200) { ++_s.heads; }
    if (!r.ec) { ++_s.control_requests; }
    job.ec     = r.ec;
    job.result = std::move(r);
    complete_control(w.ctl);
  } catch (...) {
    auto const error = std::current_exception();
    fail_work(w, error, error);
  }
}

std::unique_ptr<cuda::cuda_event> reactor_worker::take_event()
{
  auto& pool = _events;
  if (!pool.empty()) {
    auto event = std::move(pool.back());
    pool.pop_back();
    return event;
  }
  pool.reserve(pool.capacity() + 1);
  return std::make_unique<cuda::cuda_event>(cudaEventDisableTiming);
}

void reactor_worker::recycle_event(std::unique_ptr<cuda::cuda_event> event) noexcept
{
  if (event == nullptr) { return; }
  _events.push_back(std::move(event));
}

bool reactor_worker::start_copy(std::size_t index)
{
  auto& slot = _slots[index];
  auto& op   = *slot.data;
  auto& copy = *op.op->device_copy;
  std::unique_ptr<cuda::cuda_event> event;
  try {
    event = take_event();
    // Room for the parked copy before the DMA starts: once it reads the staging, parking it
    // must not fail, or the blocks would go back to the pool under the copy.
    reserve_one_more(_copying);
  } catch (...) {
    recycle_event(std::move(event));
    fail_data(slot.data, std::current_exception(), true);
    return false;
  }
  auto const copy_status = copy.copy_on_current_device(op.op->io_rng, op.op->iovecs, event->get());
  if (copy_status != cudaSuccess) {
    // Part of the batch may be queued already: let it finish reading the staging first.
    std::ignore = cudaStreamSynchronize(copy.d_buffer.stream.get());
    recycle_event(std::move(event));
    fail_data(slot.data, copy_status, true);
    return false;
  }
  ++_s.h2d_copies;
  // Without the hold the staging outlives its connection, which the arena allows only while it
  // can cover that connection's floor again; else the slot stays with the copy after all.
  bool const hold =
    _cfg.hold_slot_during_copy || (op.lease && (_arena == nullptr || !_arena->detach(op.lease)));
  // Capacity reserved above and parked_copy moves without throwing: this cannot fail.
  _copying.push_back(parked_copy{hold ? index : SIZE_MAX, std::move(event), std::move(slot.data)});
  slot.held = hold;
  return hold;
}

void reactor_worker::poll_copies()
{
  using query_result = cuda::event::query_result;
  for (auto it = _copying.begin(); it != _copying.end();) {
    auto const result = it->event->query();
    if (result == query_result::in_progress) {
      ++it;
      continue;
    }
    if (result == query_result::success) {
      it->op->op->finish_success();
    } else {
      fail_data(it->op, runtime_error_ptr("rest_reactor: device H2D copy failed"), true);
    }
    recycle_event(std::move(it->event));
    if (it->slot != SIZE_MAX) { release_slot(it->slot); }
    it->op.reset();  // returns the staging blocks
    it = _copying.erase(it);
  }
}

void reactor_worker::arm_retry_timer()
{
  if (_uring_wait) { return; }  // the wait timeout covers the heap
  itimerspec timer{};
  if (!_retry_heap.empty()) {
    auto const now = clock_type::now();
    auto nanos =
      _retry_heap.front().due > now
        ? std::chrono::duration_cast<std::chrono::nanoseconds>(_retry_heap.front().due - now)
            .count()
        : std::int64_t{1};
    nanos                  = std::max<std::int64_t>(nanos, 1);
    timer.it_value.tv_sec  = nanos / 1'000'000'000;
    timer.it_value.tv_nsec = nanos % 1'000'000'000;
  }
  ::timerfd_settime(_retry_timer.get(), 0, &timer, nullptr);
}

void reactor_worker::collect_due_retries()
{
  auto const now = clock_type::now();
  bool popped    = false;
  while (!_retry_heap.empty() && _retry_heap.front().due <= now) {
    std::pop_heap(_retry_heap.begin(), _retry_heap.end(), retry_later);
    work w = std::move(_retry_heap.back().w);
    _retry_heap.pop_back();
    push_ready(std::move(w), /*front=*/false);
    popped = true;
  }
  if (popped) { arm_retry_timer(); }
}

// ---- waiting ----------------------------------------------------------------------------------

bool reactor_worker::runnable() const
{
  // Ready work with a free slot to run on -- and, as far as submit() could tell, a ledger unit.
  return !_ready.empty() && !_starved && pick_slot() >= 0;
}

void reactor_worker::wait()
{
  // Block only when nothing is runnable: work queued during the pass (a retry due now, a
  // control job, a request that arrived while submitting) was started by submit() already, or
  // its producer wrote the wake-up eventfd.  What submit() could not start for want of a slot
  // waits for a completion, which wakes the loop; anything else runnable is polled for at once.
  std::int64_t timeout_us = _copying.empty() ? -1 : _cfg.copy_poll_interval.count();
  auto const net_ms       = _transport->timeout_ms();
  if (net_ms >= 0) {
    timeout_us =
      timeout_us < 0 ? net_ms * 1000LL : std::min<std::int64_t>(timeout_us, net_ms * 1000LL);
  }
  if (!_private && _cfg.upkeep_http1 && _cfg.upkeep_interval.count() > 0 &&
      !_upkeep_bucket.empty() && idle()) {
    auto const due = std::max<std::int64_t>(
      0,
      std::chrono::duration_cast<std::chrono::microseconds>(_next_upkeep - clock_type::now())
        .count());
    timeout_us = timeout_us < 0 ? due : std::min(timeout_us, due);
  }
  if (_uring_wait && !_retry_heap.empty()) {
    auto const due = std::max<std::int64_t>(0,
                                            std::chrono::duration_cast<std::chrono::microseconds>(
                                              _retry_heap.front().due - clock_type::now())
                                              .count());
    timeout_us     = timeout_us < 0 ? due : std::min(timeout_us, due);
  }
  if (_idle_since) {
    // An idle worker wakes once more to return what its staging arena holds above its keep.
    auto const due =
      std::max<std::int64_t>(0,
                             std::chrono::duration_cast<std::chrono::microseconds>(
                               *_idle_since + staging_idle_trim_delay - clock_type::now())
                               .count());
    timeout_us = timeout_us < 0 ? due : std::min(timeout_us, due);
  }
  if (runnable()) { timeout_us = 0; }
  ++_s.waits;
  if (_uring_wait) {
    _transport->wait(timeout_us < 0 ? -1 : static_cast<int>((timeout_us + 999) / 1000));
    return;
  }
  timespec ts{};
  timespec* tsp = nullptr;
  if (timeout_us >= 0) {
    ts.tv_sec  = timeout_us / 1'000'000;
    ts.tv_nsec = (timeout_us % 1'000'000) * 1000;
    tsp        = &ts;
  }
  std::array<epoll_event, 8> events{};
  auto const n = epoll_wait_precise(_epoll_fd.get(), events, tsp);
  if (n < 0 && errno != EINTR) {
    throw std::system_error(errno, std::system_category(), "rest_reactor: epoll_pwait2");
  }
  for (int i = 0; i < n; ++i) {
    auto const fd = events[static_cast<std::size_t>(i)].data.fd;
    if (fd == _in.wakeup.get() || fd == _retry_timer.get()) { drain_fd(fd); }
  }
}

void reactor_worker::publish_stats() noexcept
{
  if (_private) { return; }
  auto const& t            = _transport->counters();
  auto s                   = _s;
  s.established            = _transport->established_count();
  s.connects               = t.connects;
  s.connect_failures       = t.connect_failures;
  s.handshakes             = t.handshakes;
  s.ktls_sessions          = t.ktls_sessions;
  s.userspace_tls_sessions = t.userspace_tls_sessions;
  s.ktls_fallbacks         = t.ktls_fallbacks;
  s.reused                 = t.reused;
  s.closed                 = t.closed;
  s.idle_closes            = t.idle_closes;
  s.dead_closes            = t.dead_closes;
  s.stale_failures         = t.stale_failures;
  s.sends                  = t.sends;
  s.recvs                  = t.recvs;
  s.bytes_sent             = t.bytes_sent;
  s.recv_direct_bytes      = t.recv_direct_bytes;
  s.recv_scratch_bytes     = t.recv_scratch_bytes;
  s.timeouts               = t.timeouts;
  s.stalls                 = t.stalls;
  s.net_errors             = t.errors;
  s.control_records        = t.control_records;

  if (_arena != nullptr) {
    auto const staging        = _arena->stats();
    s.staging_refills         = staging.refills;
    s.staging_refill_failures = staging.refill_failures;
    s.staging_held_bytes      = staging.held * _arena->block_size();
  }

  s.mtu_rejects   = t.mtu_rejects;
  s.mtu_fallbacks = t.mtu_fallbacks;
  s.mss_min       = t.mss_min;
  s.mss_max       = t.mss_max;
  _r._stats->store(s);
}

void reactor_worker::run(std::stop_token const& stop)
{
  std::exception_ptr failure;
  try {
    maybe_warm();
    submit();
    service_staging();
    while (!stop.stop_requested()) {
      ++_s.passes;
      publish_stats();
      wait();
      process_completions();
      if (_uring_wait && _transport->take_watch_events()) { drain_fd(_in.wakeup.get()); }
      abort_canceled();
      collect_due_retries();
      poll_copies();
      maybe_warm();
      maybe_upkeep();
      submit();
      service_staging();
    }
  } catch (...) {
    failure = std::current_exception();
    try {
      std::rethrow_exception(failure);
    } catch (std::exception const& e) {
      CUCASCADE_LOG_ERROR("rest_reactor worker: {}", e.what());
    } catch (...) {  // NOLINT(bugprone-empty-catch): logged above for std::exception only
    }
  }
  drain(failure);
  publish_stats();
}

void reactor_worker::drain(std::exception_ptr failure) noexcept
{
  auto const canceled                         = std::make_error_code(std::errc::operation_canceled);
  grouped_coordinator::error_type const error = failure != nullptr
                                                  ? grouped_coordinator::error_type{failure}
                                                  : grouped_coordinator::error_type{canceled};
  std::exception_ptr const control_error =
    failure != nullptr ? failure : canceled_exception("rest_reactor: shut down");
  // What a read of the execution contract is told: the failure, or that the reactor shut down.
  std::exception_ptr const exec_failure =
    failure != nullptr ? failure : exec_error(io_exec_errc::shutdown, "rest_reactor: shut down");
  grouped_coordinator::error_type const exec_data_error{exec_failure};
  auto const error_for =
    [&](std::unique_ptr<data_op> const& op) -> grouped_coordinator::error_type const& {
    return op != nullptr && op->exec != nullptr ? exec_data_error : error;
  };
  if (!_private) {
    std::lock_guard lock(_r._enqueue_mutex);
    _r._accepting = false;
  }
  // The kernel may still write into staging or caller memory: reap everything first.
  _transport->shutdown();
  for (auto& copy : _copying) {
    if (copy.op == nullptr) { continue; }
    try {
      copy.event->synchronize();
      if (failure == nullptr) {
        copy.op->op->finish_success();
      } else {
        fail_data(copy.op, error, true);
      }
    } catch (...) {
      fail_data(copy.op, std::current_exception(), true);
    }
  }
  _copying.clear();
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto& s = _slots[i];
    if (s.data != nullptr) { fail_data(s.data, error_for(s.data)); }
    if (s.ctl != nullptr) {
      s.ctl->error = control_error;
      complete_control(s.ctl);
      s.ctl.reset();
    }
    s.held = false;
    release_unit(i);
  }
  for (auto& entry : _retry_heap) {
    fail_work(entry.w, error_for(entry.w.data), control_error);
  }
  _retry_heap.clear();
  for (auto& w : _ready) {
    fail_work(w, error_for(w.data), control_error);
  }
  _ready.clear();
  for (auto& op : _pending) {
    if (op == nullptr) { continue; }
    _r._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
    fail_data(op, error);
  }
  _pending.clear();
  if (_active != nullptr) {
    _r._queued_bytes.fetch_sub(_active->remaining_bytes(), std::memory_order_relaxed);
    _active->cancel_remaining(error);
    _active.reset();
  }
  _in.close(control_error);
  if (!_private) {
    std::unique_ptr<grouped_io_request> group;
    while (_in.requests.try_dequeue(group)) {
      if (group == nullptr) { continue; }
      _r._queued_bytes.fetch_sub(group->remaining_bytes(), std::memory_order_relaxed);
      group->cancel_remaining(error);
      group.reset();
    }
    // Reads of the execution contract with GETs never issued: the queued ones and what arrived
    // since the last pass.  The intake accepts no more of them.
    exec_list rest;
    _in.take_exec(rest, /*close=*/true);
    rest.splice(rest.end(), _xleased);
    rest.splice(rest.end(), _xmeta);
    rest.splice(rest.end(), _xunleased);
    while (!rest.empty()) {
      auto const entry = std::move(rest.front());
      rest.pop_front();
      drop_exec(entry, exec_failure);
    }
  }
}

// =================================================================================================
// private_driver: control-plane work while the reactor is not running
// =================================================================================================

/// Runs a reactor_worker on a short-lived helper thread with its own intake and transport, so a
/// control-plane call never runs io_uring on the caller's thread.  Construction throws when the
/// thread cannot be started; the destructor stops the helper (its transport cancels and reaps
/// whatever is in flight) and joins it.
class private_driver {
 public:
  explicit private_driver(rest_reactor& r) : _in(std::make_unique<rest_reactor::intake>())
  {
    _thread = std::jthread([this, &r](std::stop_token const& st) { run(r, st); });
  }

  ~private_driver()
  {
    _thread.request_stop();
    _in->interrupt();
    if (_thread.joinable()) { _thread.join(); }
    _in->close(canceled_exception("rest_reactor: helper stopped"));
  }

  private_driver(private_driver const&)            = delete;
  private_driver& operator=(private_driver const&) = delete;
  private_driver(private_driver&&)                 = delete;
  private_driver& operator=(private_driver&&)      = delete;

  bool post(std::shared_ptr<rest_reactor::control_job> job)
  {
    return _in->post_control(std::move(job));
  }

 private:
  void run(rest_reactor& r, std::stop_token const& st)
  {
    std::stop_callback const wake{st, [this] { _in->interrupt(); }};
    t_reactor_thread = true;
    try {
      r._features.apply(r._local_cpus);
      reactor_worker worker{r, *_in, /*private_mode=*/true};
      worker.run(st);
    } catch (...) {
      _in->close(std::current_exception());
    }
  }

  std::unique_ptr<rest_reactor::intake> _in;
  std::jthread _thread;
};

// =================================================================================================
// rest_reactor
// =================================================================================================

// =================================================================================================
// the I/O execution contract: this reactor's connections as an rx_context
// =================================================================================================

class rest_reactor::rx_side final : public rx_context {
 public:
  explicit rx_side(rest_reactor& r) noexcept : _r(r) {}

  [[nodiscard]] io_capabilities capabilities() const noexcept override
  {
    return _r.exec_capabilities();
  }
  [[nodiscard]] usable_capacity capacity() const noexcept override { return _r.exec_capacity(); }

  usable_capacity warmup(std::size_t units) override
  {
    _r.start();
    if (units != 0) { _r.warm_exec(units, nullptr); }
    return capacity();
  }

  std::size_t warm(execution_lease const& lease) override
  {
    if (!lease || lease.ledger() != _r._ledger.get()) { return 0; }
    _r.start();
    _r.warm_exec(0, lease.state());
    return std::min(lease.units(), capacity().ready_units);
  }

  std::size_t set_protected_units(std::size_t units) noexcept override
  {
    return _r._ledger->set_protected_units(units);
  }

  std::size_t set_control_units(std::size_t units) noexcept override
  {
    // Never every connection: data could not run at all.
    return _r._ledger->set_control_units(std::min(units, _r._config.max_connections - 1));
  }

  [[nodiscard]] execution_lease try_acquire(execution_request const& request) override
  {
    return _r._ledger->try_acquire(request);
  }

  /// The worker thread drives the connections: nothing for the caller to turn.
  std::size_t progress(std::size_t /*max_completions*/) override { return 0; }

  [[nodiscard]] capacity_notifier& execution_returned() noexcept override
  {
    return _r._ledger->execution_returned();
  }

  /// Stops what goes through this context: no new leases, no new reads.  Reads already accepted
  /// run to their end, and the reactor keeps serving its other callers.
  void shutdown() noexcept override
  {
    {
      std::lock_guard lock(_r._enqueue_mutex);
      _r._exec_closed = true;
    }
    _r._ledger->close();
  }

  [[nodiscard]] std::shared_ptr<rx_operation> submit(lease_ref const& lease,
                                                     rx_request request) override
  {
    return _r.submit_exec(&lease, std::move(request), lease.traffic());
  }

  [[nodiscard]] std::shared_ptr<rx_operation> submit_unleased(rx_request request,
                                                              traffic_class traffic) override
  {
    return _r.submit_exec(nullptr, std::move(request), traffic);
  }

 private:
  rest_reactor& _r;
};

rest_reactor::rest_reactor(std::shared_ptr<reactor_context> ctx,
                           std::string_view tname,
                           std::size_t pool_index,
                           std::shared_ptr<detail::pool_placement const> placement)
  : _ctx(std::move(ctx)), _tname(tname), _pool_index(pool_index), _placement(std::move(placement))
{
  if (!_ctx) { throw std::invalid_argument("rest_reactor: reactor_context must be non-null"); }
  _config = _ctx->cfg();
  if (_placement && pool_index < _placement->affinities.size()) {
    _affinity = _placement->affinities[pool_index];
  } else {
    int current{};
    if (cudaGetDevice(&current) == cudaSuccess)
      _affinity = affinity_for_device(current);
    else
      std::ignore = cudaGetLastError();
  }
  _features = worker_features(_config.workers, pool_index);
  if (_affinity.numa_node >= 0) _local_cpus = memory::cpus_of_numa_node(_affinity.numa_node);
  _worker_node.store(_affinity.numa_node, std::memory_order_relaxed);
  if (!_ctx->authorizer()) {
    throw std::invalid_argument("rest_reactor: context authorizer must be non-null");
  }
  try {
    _config.validate();
  } catch (std::invalid_argument const& e) {
    throw std::invalid_argument(std::string("rest_reactor: ") + e.what());
  }
  // The intake (wake-up eventfd and queues) is cheap; the worker thread and its ring are
  // created in start().
  _intake = std::make_shared<intake>();
  _stats  = std::make_unique<atomic_stats>();
  // One unit per configured connection.  Leases can be taken before the worker starts.
  _ledger = execution_ledger::create(_config.max_connections, _config.metadata_connections);
  _rx     = std::make_unique<rx_side>(*this);
  // Capacity that comes back on another thread (a lease released, protected or metadata units
  // changed) can make queued work runnable: the worker has to look.  What comes back on the
  // worker's own thread needs no wake-up, since it submits again before it waits.  The callback
  // can still be running when the reactor is gone, so it reaches the worker only through a weak
  // reference to the intake.
  _on_capacity =
    _ledger->execution_returned().subscribe([in = std::weak_ptr<intake>(_intake)](std::uint64_t) {
      auto const target = in.lock();
      if (target != nullptr && t_worker_intake != target.get()) { target->interrupt(); }
    });
}

rest_reactor::~rest_reactor() { shutdown(); }

void rest_reactor::start()
{
  std::lock_guard lock(_enqueue_mutex);
  if (_running || _stopped) { return; }
  _running   = true;
  _accepting = true;
  try {
    _worker = std::jthread([this](std::stop_token const& st) { worker_loop(st); },
                           _stop_source.get_token());
  } catch (...) {
    _running   = false;
    _accepting = false;
    throw;
  }
  if (!_tname.empty()) {
    std::ignore = cucascade::exec::thread_util::set_thread_name(_worker, _tname + "_worker");
  }
}

void rest_reactor::worker_loop(std::stop_token const& stop_token)
{
  std::stop_callback const wake(stop_token, [this] { interrupt(); });
  t_reactor_thread = true;
  t_worker_intake  = _intake.get();
  try {
    // Placement first, before the ring exists, so its memory lands on the pinned CPU's node.
    _features.apply(_local_cpus);
    if (_placement != nullptr && _features.cpus.empty()) {
      auto const placed = place_current_reactor_thread(
        _placement->plan,
        _pool_index,
        _config.raise_reactor_priority && !_features.scheduling && !_features.niceness);
      _iowq_cpus  = placed.iowq_cpus;
      _pinned_cpu = placed.pinned ? placed.cpu : -1;
      if (_pool_index == 0 && _placement->routed_nics.empty()) {
        CUCASCADE_LOG_INFO("{}",
                           describe_rest_pool(_placement->plan, _placement->nic, placed.priority));
      }
    }
    if (_pool_index == 0 && _placement != nullptr && !_placement->routed_nics.empty()) {
      CUCASCADE_LOG_INFO(
        "rest: {} reactors; {}", _placement->plan.n_reactors, _placement->plan.reason);
    }
    _worker_node.store(current_worker_numa_node(), std::memory_order_relaxed);
    if (_affinity.device >= 0) CUCASCADE_CUDA_TRY(cudaSetDevice(_affinity.device));
    reactor_worker worker{*this, *_intake, /*private_mode=*/false};
    worker.run(stop_token);
  } catch (std::exception const& e) {
    CUCASCADE_LOG_ERROR("rest_reactor {}: cannot start: {}", _tname, e.what());
    auto const error = std::current_exception();
    {
      std::lock_guard lock(_enqueue_mutex);
      _accepting = false;
    }
    _intake->close(error);
    std::unique_ptr<grouped_io_request> group;
    while (_intake->requests.try_dequeue(group)) {
      if (group == nullptr) { continue; }
      _queued_bytes.fetch_sub(group->remaining_bytes(), std::memory_order_relaxed);
      group->cancel_remaining(error);
      group.reset();
    }
    exec_list rest;
    _intake->take_exec(rest, /*close=*/true);
    while (!rest.empty()) {
      auto const entry = std::move(rest.front());
      rest.pop_front();
      reactor_worker::drop_exec(entry, error);
    }
  }
  t_worker_intake = nullptr;
  std::lock_guard lock(_enqueue_mutex);
  _accepting = false;
  _running   = false;
  _stopped   = true;
}

void rest_reactor::interrupt() { _intake->interrupt(); }

void rest_reactor::shutdown() noexcept
{
  {
    std::lock_guard lock(_enqueue_mutex);
    _accepting = false;
    _stopped   = true;
  }
  if (!_worker.joinable()) { return; }
  _stop_source.request_stop();
  interrupt();
  try {
    _worker.join();
  } catch (std::exception const& error) {
    CUCASCADE_LOG_ERROR("rest_reactor: worker join failed: {}", error.what());
  } catch (...) {
    CUCASCADE_LOG_ERROR("rest_reactor: worker join failed");
  }
}

void rest_reactor::enqueue(std::unique_ptr<grouped_io_request> req) noexcept
{
  if (req == nullptr) { return; }
  if (!req->targets_device(_affinity.device)) {
    req->cancel_remaining(std::make_error_code(std::errc::invalid_argument));
    return;
  }
  // A write or flush slice must never be read as a GET: fail the whole request.
  if (std::ranges::any_of(req->slices, [](prepared_io_slice const& slice) {
        return slice.kind != io_op_kind::read;
      })) {
    std::exception_ptr error;
    try {
      throw not_implemented_error("rest: write");
    } catch (...) {
      error = std::current_exception();
    }
    req->cancel_remaining(error);
    return;
  }
  auto const bytes = req->remaining_bytes();
  auto const error = std::make_error_code(std::errc::operation_canceled);
  bool enqueued    = false;
  {
    std::lock_guard lock(_enqueue_mutex);
    if (_accepting) {
      _queued_bytes.fetch_add(bytes, std::memory_order_relaxed);
      auto const priority = req->priority;
      try {
        enqueued = _intake->requests.enqueue(std::move(req), priority);
      } catch (...) {
        enqueued = false;
      }
      if (!enqueued) { _queued_bytes.fetch_sub(bytes, std::memory_order_relaxed); }
    }
  }
  if (!enqueued) {
    if (req != nullptr) { req->cancel_remaining(error); }
    return;
  }
  interrupt();
}

std::size_t rest_reactor::host_read(io_object_type const& file,
                                    std::size_t offset,
                                    std::size_t size,
                                    std::uint8_t* dst,
                                    io_req_hint hint)
{
  if (size == 0) { return 0; }
  size = std::min(size, file.size() > offset ? file.size() - offset : std::size_t{0});
  if (size == 0) { return 0; }
  if (dst == nullptr) { throw std::invalid_argument("rest_reactor::host_read: null destination"); }

  if (auto const& stash = file.stash(); stash) {
    auto const lo = file.stash_window_lo();
    auto const hi = lo + stash->size();
    if (offset >= lo && offset + size <= hi) {
      std::memcpy(dst, stash->data() + (offset - lo), size);
      return size;
    }
  }

  std::shared_ptr<const io_object> owner;
  try {
    owner = file.shared_from_this();
  } catch (std::bad_weak_ptr const&) {
    owner = std::shared_ptr<const io_object>(&file, [](io_object const*) {});
  }
  auto coordinator = std::make_shared<grouped_coordinator>(size, 1);
  auto future      = coordinator->get_future();
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(range{offset, size}, host_buffer{dst});
  slices.back().hint = hint;
  enqueue(grouped_io_request::create(std::move(owner), std::move(slices), coordinator));
  return std::move(future).get();
}

void rest_reactor::warmup(std::string bucket)
{
  {
    std::lock_guard lk{_intake->warm_mtx};
    _intake->warm_bucket = std::move(bucket);
    _intake->warm_all    = true;
  }
  _intake->warm_requested.store(true, std::memory_order_release);
  interrupt();
}

// =================================================================================================
// the I/O execution contract: capabilities, capacity and submission
// =================================================================================================

rx_context& rest_reactor::rx() noexcept { return *_rx; }

io_capabilities rest_reactor::exec_capabilities() const noexcept
{
  io_capabilities caps;
  caps.backend        = execution_backend::rest;
  caps.rx_host        = true;
  caps.leases         = true;
  caps.fixed_driver   = true;
  caps.gather         = true;
  caps.gap_fusion     = _config.exec_max_gap_bytes != 0;
  caps.cache_eligible = true;
  caps.alignment      = 1;
  caps.min_op_bytes   = _config.min_segment_bytes;
  caps.max_op_bytes   = _config.max_segment_bytes;
  caps.target_op_bytes =
    std::clamp(_config.exec_target_bytes, _config.min_segment_bytes, _config.max_segment_bytes);
  caps.max_spans_per_op = 1024;
  caps.max_gap_bytes    = _config.exec_max_gap_bytes;
  return caps;
}

usable_capacity rest_reactor::exec_capacity() const noexcept
{
  auto out = to_capacity(_ledger->counts());
  // Connected right now, as of the worker's last pass; the rest connect with their first GET.
  out.ready_units = std::min<std::size_t>(
    out.units, static_cast<std::size_t>(_stats->established.load(std::memory_order_relaxed)));
  auto const where = affinity();
  out.device       = where.device;
  out.numa_node    = where.numa_node;
  return out;
}

void rest_reactor::warm_exec(std::size_t units, std::shared_ptr<io::detail::lease_state> lease)
{
  {
    std::lock_guard lk{_intake->warm_mtx};
    _intake->warm_units = std::max(_intake->warm_units, units);
    if (lease != nullptr) { _intake->warm_lease = std::move(lease); }
  }
  _intake->warm_requested.store(true, std::memory_order_release);
  interrupt();
}

std::shared_ptr<rx_operation> rest_reactor::submit_exec(lease_ref const* lease,
                                                        rx_request request,
                                                        traffic_class traffic)
{
  auto operation    = std::make_shared<rx_operation>();
  auto const refuse = [&](std::exception_ptr error) {
    staged_result result;
    result.error = std::move(error);
    operation->complete(std::move(result));
    return operation;
  };
  if (lease != nullptr && (!lease->valid() || lease->ledger() != _ledger.get())) {
    return refuse(make_exec_error(io_exec_errc::no_lease,
                                  "rest_reactor: the submission carries no lease of this context"));
  }
  if (auto error = validate(request)) { return refuse(std::move(error)); }
  auto const* file = dynamic_cast<rest_io_object const*>(request.object.get());
  if (file == nullptr) {
    return refuse(make_exec_error(io_exec_errc::invalid_request,
                                  "rest_reactor: the request names no REST object"));
  }

  // Footer-probe opens already fetched this suffix: a read wholly inside the stash is served
  // from it, with no connection and no unit (the managed host_read does the same).
  if (auto const& stash = file->stash(); stash != nullptr) {
    auto const lo = file->stash_window_lo();
    auto const hi = lo + stash->size();
    if (std::ranges::all_of(request.extents, [&](rx_extent const& extent) {
          return extent.file.offset >= lo && extent.file.end() <= hi;
        })) {
      staged_result result;
      result.extents.reserve(request.extents.size());
      for (auto& extent : request.extents) {
        std::memcpy(
          extent.storage.data, stash->data() + (extent.file.offset - lo), extent.file.size);
        staged_extent staged;
        staged.file    = extent.file;
        staged.storage = std::move(extent.storage);
        staged.tag     = extent.tag;
        staged.status  = extent_status::valid;
        result.logical_bytes += staged.file.size;
        result.extents.push_back(std::move(staged));
      }
      operation->complete(std::move(result));
      return operation;
    }
  }

  auto entry          = std::make_shared<exec_read>();
  entry->traffic      = traffic;
  entry->max_parallel = request.max_parallel;
  entry->operation    = operation;
  if (lease != nullptr) { entry->lease = lease->state(); }
  // Sized from what the lease holds free right now; unleased work holds nothing and is planned
  // for one connection.  The backlog plays no part.
  auto const usable = lease != nullptr ? lease->idle_units() : std::size_t{1};
  auto const limits = limits_for(exec_capabilities(), request, usable, file->size());
  auto const object = file->get_object_ref();
  entry->state      = std::make_unique<rx_request_state>(std::move(request), limits);
  if (entry->state->settled()) {  // nothing to read: every range lies past the end
    entry->state->deliver(*operation);
    return operation;
  }
  // Every GET is built here, on the submitter's thread: the worker only moves them.
  auto const& plan = entry->state->plan();
  entry->ops.reserve(plan.ops.size());
  for (std::size_t i = 0; i < plan.ops.size(); ++i) {
    auto const& planned = plan.ops[i];
    auto op             = std::make_unique<io_op_request>();
    op->obj             = entry->state->object();
    op->io_rng          = planned.file;
    op->iovecs.reserve(planned.parts.size());
    for (auto const& part : planned.parts) {
      op->iovecs.push_back(iovec{entry->state->address_of(part), part.size});
    }
    auto get        = std::make_unique<reactor_worker::data_op>();
    get->object     = object;
    get->exec_index = i;
    get->op         = std::move(op);
    entry->ops.push_back(std::move(get));
  }
  // A cancellation wakes the worker, which drops what it has not issued.  Through the intake,
  // not the reactor: the operation can outlive it.
  operation->set_cancel_hook([in = std::weak_ptr<intake>(_intake)] {
    if (auto const target = in.lock()) { target->interrupt(); }
  });
  exec_list node;
  node.push_back(entry);
  bool queued = false;
  {
    std::lock_guard lock(_enqueue_mutex);
    if (_accepting && !_exec_closed) { queued = _intake->post_exec(node); }
  }
  if (!queued) {
    return refuse(
      make_exec_error(io_exec_errc::shutdown, "rest_reactor: the reactor does not accept reads"));
  }
  return operation;
}

void rest_reactor::trim_staging() noexcept
{
  _intake->trim_requested.store(true, std::memory_order_release);
  _intake->interrupt();
}

transport_stats rest_reactor::stats() const noexcept { return _stats->load(); }

bool rest_reactor::post_control(std::shared_ptr<control_job> job)
{
  // Called from a reactor loop (e.g. a completion callback): waiting on a worker could be
  // waiting on itself, or on a worker that waits on this one.  The caller then runs the job on a
  // private helper instead.
  if (t_reactor_thread) { return false; }
  std::lock_guard lock(_enqueue_mutex);
  if (!_accepting) { return false; }
  return _intake->post_control(std::move(job));
}

void rest_reactor::run_controls(std::vector<std::shared_ptr<control_job>> const& jobs)
{
  std::vector<std::shared_ptr<control_job>> rest;
  for (auto const& job : jobs) {
    if (!post_control(job)) { rest.push_back(job); }
  }
  if (!rest.empty()) {
    private_driver helper{*this};
    for (auto const& job : rest) {
      if (!helper.post(job)) {
        job->error = canceled_exception("rest_reactor: helper not running");
        complete_job(job);
      }
    }
    for (auto const& job : rest) {
      job->wait();
    }
  }
  for (auto const& job : jobs) {
    job->wait();
  }
}

namespace {

/// The common failure text of a finished control job, or empty when it has a response to look
/// at.  Rethrows the job's own exception (authorizer, cancellation).
std::string control_failure(rest_reactor::control_job const& job)
{
  if (job.error) { std::rethrow_exception(job.error); }
  if (job.exhausted) { return "exhausted retries (" + job.last_error + ")"; }
  if (job.ec) { return job.ec.message(); }
  return {};
}

/// A verified suffix probe: Content-Range start and total parse, and the body is exactly the
/// window [start, total).
bool verified_probe(net::exchange_result const& r)
{
  auto const& cr = r.meta.range;
  return r.meta.status == 206 && cr && !cr->unsatisfied && cr->complete != http::unknown_length &&
         cr->first <= cr->complete && !r.truncated && r.body_complete &&
         r.body.size() == cr->complete - cr->first;
}

}  // namespace

head_object_result rest_reactor::head_object(std::string_view bucket, std::string_view key)
{
  object_ref const obj{std::string(bucket), std::string(key)};
  auto job    = std::make_shared<control_job>();
  job->k      = control_job::kind::head;
  job->object = obj;
  run_controls({job});
  auto const where = obj.bucket + "/" + obj.key;
  if (auto const failure = control_failure(*job); !failure.empty()) {
    throw std::runtime_error("rest_reactor::head_object: " + failure + " for " + where);
  }
  auto const& r = job->result;
  if (r.meta.status == 200) {
    if (!r.meta.content_length) {
      throw std::runtime_error("rest_reactor::head_object: missing Content-Length for " + where);
    }
    return head_object_result{static_cast<std::size_t>(*r.meta.content_length),
                              std::string(r.meta.etag.view())};
  }
  throw std::runtime_error("rest_reactor::head_object: HTTP " + std::to_string(r.meta.status) +
                           " for " + where);
}

size_t rest_reactor::head_object_size(std::string_view bucket, std::string_view key)
{
  return head_object(bucket, key).object_size;
}

std::string rest_reactor::list_page(std::string_view bucket,
                                    std::string_view prefix,
                                    std::string_view canonical_query)
{
  auto job    = std::make_shared<control_job>();
  job->k      = control_job::kind::list;
  job->bucket = std::string(bucket);
  job->query  = std::string(canonical_query);
  run_controls({job});
  auto const where = std::string(bucket) + "/" + std::string(prefix);
  if (auto const failure = control_failure(*job); !failure.empty()) {
    throw std::runtime_error("rest_reactor::list_page: " + failure + " for " + where);
  }
  auto const& r = job->result;
  if (r.meta.status == 200 && r.body_complete && !r.truncated) {
    return std::string(r.body.begin(), r.body.end());
  }
  if (r.meta.status == 200) {
    throw std::runtime_error("rest_reactor::list_page: incomplete response body for " + where);
  }
  throw std::runtime_error("rest_reactor::list_page: HTTP " + std::to_string(r.meta.status) +
                           " for " + where);
}

footer_probe rest_reactor::fetch_footer_suffix(std::string_view bucket,
                                               std::string_view key,
                                               std::size_t n)
{
  footer_probe probe;
  if (n == 0) { return probe; }
  object_ref const obj{std::string(bucket), std::string(key)};
  auto job         = std::make_shared<control_job>();
  job->k           = control_job::kind::probe;
  job->object      = obj;
  job->probe_bytes = n;
  run_controls({job});
  auto const where = obj.bucket + "/" + obj.key;
  if (auto const failure = control_failure(*job); !failure.empty()) {
    throw std::runtime_error("rest_reactor::fetch_footer_suffix: " + failure + " for " + where);
  }
  auto& r           = job->result;
  auto const status = r.meta.status;
  if (status == 206) {
    // An unverifiable 206 (missing / "*" Content-Range, wrong length) reports an empty probe so
    // the caller HEADs instead.
    if (verified_probe(r)) {
      probe.object_size = static_cast<std::size_t>(r.meta.range->complete);
      probe.window_lo   = static_cast<std::size_t>(r.meta.range->first);
      probe.bytes = make_shared_byte_span(std::vector<std::uint8_t>(r.body.begin(), r.body.end()));
      probe.etag  = std::string(r.meta.etag.view());
    }
    return probe;
  }
  if (status == 200 || status == 416) {
    // Range ignored or unsatisfiable: the object exists, the probe is unusable.
    return probe;
  }
  throw std::runtime_error("rest_reactor::fetch_footer_suffix: HTTP " + std::to_string(status) +
                           " for " + where);
}

// =================================================================================================
// batched footer resolve
// =================================================================================================

namespace {

enum class footer_stage : std::uint8_t { pending, active, done };
enum class footer_kind : std::uint8_t { probe, head };

struct footer_entry {
  std::size_t pos{0};
  footer_stage stage{footer_stage::pending};
  footer_kind kind{footer_kind::probe};
  std::string path;  ///< the result's path, copied up front: delivery (recovery too) moves it
  exec::admission_control::slot lease;  ///< acquired, not yet handed to `owner`
  /// A posted probe's reservation, shared with its job (`control_job::retained`) before the job
  /// is posted: a canceled entry drops its reference without allocating, and the job keeps the
  /// bytes reserved until the exchange retires.
  std::shared_ptr<leased_byte_storage> owner;
  std::shared_ptr<rest_reactor::control_job> job;
};

/// Completions handed from the worker to the coordinating caller thread.  Jobs reach it through
/// a weak reference: the box owns the finished jobs it holds, so a job owning the box back would
/// keep both (and their response bodies) alive once a canceled batch stops reading it.
struct footer_mailbox {
  std::mutex m;
  std::condition_variable_any cv;
  std::deque<std::shared_ptr<rest_reactor::control_job>> done;
  std::exception_ptr failure;  ///< a completion that could not be queued (allocation)
};

}  // namespace

void rest_reactor::resolve_footer_batch(std::span<std::string const> paths,
                                        std::span<object_ref const> objects,
                                        std::span<std::size_t const> indices,
                                        std::size_t max_inflight,
                                        std::shared_ptr<exec::admission_control> budget,
                                        std::function<void(footer_resolve_result)> const& on_result,
                                        std::stop_token stop)
{
  std::size_t const window = _config.footer_probe_bytes;
  // Everything a failed or canceled delivery needs is allocated here, before any work is
  // issued, so recovery (after an allocation failure too) delivers every entry without
  // allocating.
  std::vector<footer_entry> entries(paths.size());
  for (std::size_t i = 0; i < entries.size(); ++i) {
    entries[i].pos  = i;
    entries[i].path = paths[i];
    // Single-probe parity: a zero window skips the suffix GET (no GET, no lease).
    if (window == 0) { entries[i].kind = footer_kind::head; }
  }
  auto const canceled = canceled_exception("rest_reactor::resolve_footer_batch: canceled");
  bool on_worker      = false;

  std::size_t undelivered = entries.size();
  std::size_t active      = 0;
  std::size_t next        = 0;
  std::exception_ptr callback_error;

  auto deliver = [&](footer_entry& e, footer_resolve_result&& r) noexcept {
    e.stage = footer_stage::done;
    e.job.reset();
    e.owner.reset();
    --undelivered;
    try {
      on_result(std::move(r));
    } catch (...) {
      // First exception wins; throws from the cancel sweep's own deliveries are suppressed.
      if (!callback_error) { callback_error = std::current_exception(); }
    }
  };
  auto error_result = [&](footer_entry& e, std::exception_ptr err) noexcept {
    footer_resolve_result r;
    r.index = indices[e.pos];
    r.path  = std::move(e.path);
    r.error = std::move(err);
    return r;
  };
  // A finished job's reservation: its response storage is freed first, then the credit
  // returns.  Only for a job the worker is done with.
  auto release_finished = [](footer_entry& e, rest_reactor::control_job& job) noexcept {
    std::vector<char>{}.swap(job.result.body);
    if (e.owner != nullptr) { e.owner->lease = {}; }
    e.owner.reset();
    e.lease = {};
  };
  auto fail_entry = [&](footer_entry& e, std::string const& what) {
    deliver(e,
            error_result(e,
                         std::make_exception_ptr(std::runtime_error(
                           "rest_reactor::resolve_footer_batch: " + what + " for " +
                           objects[e.pos].bucket + "/" + objects[e.pos].key))));
  };
  // Never allocates: every entry gets its callback even while allocation keeps failing.
  auto cancel_remaining = [&]() noexcept {
    bool in_flight = false;
    for (auto& e : entries) {
      if (e.stage == footer_stage::done) { continue; }
      if (e.job) {
        // A posted probe keeps receiving into its job until the worker retires the exchange:
        // the job holds the reservation (`retained`), so dropping the entry's reference does
        // not hand the budget to another batch while those bytes are still held.
        e.job->canceled.store(true, std::memory_order_release);
        in_flight = true;
      }
      if (e.stage == footer_stage::active) { --active; }
      e.lease = {};
      deliver(e, error_result(e, canceled));
    }
    // The worker aborts the canceled exchanges rather than wait for their timeout, which may be
    // off (request_timeout_s = 0).  A private helper reaps them when it is destroyed.
    if (in_flight && on_worker) { _intake->request_abort(); }
  };

  // Where the exchanges run: this reactor's worker when it runs, else a private helper (never
  // the caller's thread).  A helper that cannot start fails the batch cleanly.
  std::optional<private_driver> helper;
  if (!t_reactor_thread) {
    std::lock_guard lock(_enqueue_mutex);
    on_worker = _accepting;
  }
  if (!on_worker) {
    try {
      helper.emplace(*this);
    } catch (...) {
      auto const error = std::current_exception();
      cancel_remaining();
      std::rethrow_exception(error);
    }
  }

  auto mailbox = std::make_shared<footer_mailbox>();
  auto submit  = [&](footer_entry& e) {
    auto job = std::make_shared<control_job>();
    if (e.lease) {
      // The job owns the reservation from before it is posted (see footer_entry::owner).
      e.owner = std::make_shared<leased_byte_storage>(
        budget, std::move(e.lease), std::vector<std::uint8_t>{});
      job->retained = e.owner;
    }
    job->k      = e.kind == footer_kind::probe ? control_job::kind::probe : control_job::kind::head;
    job->object = objects[e.pos];
    job->probe_bytes = window;
    job->tag         = e.pos;
    job->on_done =
      [box = std::weak_ptr<footer_mailbox>{mailbox}](std::shared_ptr<control_job> const& done) {
        auto const target = box.lock();
        if (target == nullptr) { return; }  // the batch is over: nobody reads this result
        {
          std::lock_guard lock{target->m};
          try {
            target->done.push_back(done);
          } catch (...) {
            // The batch cannot learn which entry finished: fail the whole batch rather than
            // leave it waiting for a completion that was dropped.
            if (!target->failure) { target->failure = std::current_exception(); }
          }
        }
        target->cv.notify_all();
      };
    e.job   = job;
    e.stage = footer_stage::active;
    ++active;
    bool const posted = on_worker ? post_control(job) : helper->post(job);
    if (!posted) {
      job->error = canceled_exception("rest_reactor::resolve_footer_batch: reactor stopped");
      complete_job(job);
    }
  };

  auto finish_probe = [&](footer_entry& e, control_job& job) {
    auto const failure = job.error ? std::string{} : control_failure(job);
    if (job.error) {
      release_finished(e, job);
      deliver(e, error_result(e, job.error));
      return;
    }
    if (!failure.empty()) {
      release_finished(e, job);
      fail_entry(e, failure);
      return;
    }
    auto& r = job.result;
    if (r.meta.status == 206 && verified_probe(r)) {
      footer_resolve_result out;
      out.index     = indices[e.pos];
      out.window_lo = static_cast<std::size_t>(r.meta.range->first);
      out.object =
        std::make_shared<rest_io_object>(paths[e.pos],
                                         objects[e.pos].bucket,
                                         objects[e.pos].key,
                                         static_cast<std::size_t>(r.meta.range->complete),
                                         std::string(r.meta.etag.view()));
      std::vector<std::uint8_t> bytes(r.body.begin(), r.body.end());
      // The copy holds the reservation from here; the job's response is freed before that.
      std::vector<char>{}.swap(r.body);
      exec::admission_control::slot lease;
      if (e.owner != nullptr) { lease = std::move(e.owner->lease); }
      e.owner.reset();
      out.footer = make_leased_byte_span(budget, std::move(lease), std::move(bytes));
      out.path   = std::move(e.path);
      deliver(e, std::move(out));
      return;
    }
    if (r.meta.status == 206 || r.meta.status == 200 || r.meta.status == 416) {
      // Unusable probe: like the blocking path, fall back to a HEAD.  The body and the lease
      // are both returned first: a HEAD delivers no payload.
      release_finished(e, job);
      e.kind = footer_kind::head;
      submit(e);
      return;
    }
    release_finished(e, job);
    fail_entry(e, "HTTP " + std::to_string(r.meta.status));
  };

  auto finish_head = [&](footer_entry& e, control_job& job) {
    if (job.error) {
      deliver(e, error_result(e, job.error));
      return;
    }
    if (auto const failure = control_failure(job); !failure.empty()) {
      fail_entry(e, failure);
      return;
    }
    auto const& r = job.result;
    if (r.meta.status == 200) {
      if (!r.meta.content_length) {
        fail_entry(e, "missing Content-Length");
        return;
      }
      footer_resolve_result out;
      out.index = indices[e.pos];
      out.object =
        std::make_shared<rest_io_object>(paths[e.pos],
                                         objects[e.pos].bucket,
                                         objects[e.pos].key,
                                         static_cast<std::size_t>(*r.meta.content_length),
                                         std::string(r.meta.etag.view()));
      out.path = std::move(e.path);
      deliver(e, std::move(out));
      return;
    }
    fail_entry(e, "HTTP " + std::to_string(r.meta.status));
  };

  // @return false when a blocking budget wait was cut short by @p stop.
  auto start_pending = [&] {
    while (!callback_error && !stop.stop_requested() && active < max_inflight &&
           next < entries.size()) {
      auto& e = entries[next];
      if (e.kind == footer_kind::probe) {
        exec::admission_control::slot lease;
        if (active > 0) {
          // Never block on budget while a transfer could still release bytes.
          lease = budget->try_acquire(window);
          if (!lease) { return true; }
        } else {
          lease = budget->acquire(window, stop);
          if (!lease) { return false; }
        }
        e.lease = std::move(lease);
      }
      ++next;
      submit(e);
    }
    return true;
  };

  try {
    while (undelivered > 0) {
      if (stop.stop_requested() || callback_error) {
        cancel_remaining();
        break;
      }
      if (!start_pending()) {
        cancel_remaining();
        break;
      }
      if (undelivered == 0 || stop.stop_requested() || callback_error) { continue; }
      std::shared_ptr<control_job> job;
      {
        std::unique_lock lock{mailbox->m};
        mailbox->cv.wait(lock, stop, [&] { return !mailbox->done.empty() || mailbox->failure; });
        if (mailbox->failure) { std::rethrow_exception(mailbox->failure); }
        if (mailbox->done.empty()) { continue; }
        job = std::move(mailbox->done.front());
        mailbox->done.pop_front();
      }
      auto& e = entries.at(job->tag);
      if (e.stage != footer_stage::active || e.job != job) { continue; }  // canceled meanwhile
      --active;
      if (e.kind == footer_kind::probe) {
        finish_probe(e, *job);
      } else {
        finish_head(e, *job);
      }
    }
  } catch (...) {
    // Driver failure (an allocation failure): exactly-once delivery holds here too.
    cancel_remaining();
    throw;
  }
  helper.reset();
  if (callback_error) { std::rethrow_exception(callback_error); }
}

// =================================================================================================
// capabilities / factory
// =================================================================================================

bool rest_reactor::supports(std::string_view path)
{
  try {
    auto const parsed = cucascade::io::parse(path);
    return parsed.scheme == "s3";
  } catch (...) {
    return false;
  }
}

std::unique_ptr<rest_reactor::io_object_type> rest_reactor::create_io_object(std::string /*path*/)
{
  // The object size requires a HEAD round-trip and the authorizer, both of which live on the
  // reactor instance — see rest_ioctx::create_io_object.
  throw std::logic_error(
    "rest_reactor::create_io_object: use rest_ioctx::create_io_object (needs HEAD + authorizer)");
}

std::unique_ptr<rest_reactor::io_object_type> rest_reactor::create_io_object_for_write(
  std::string /*path*/, write_open_options /*options*/)
{
  throw not_implemented_error("rest: open_io_object_for_write");
}

std::size_t rest_reactor::host_write(io_object_type const& /*object*/,
                                     std::size_t /*offset*/,
                                     std::size_t /*size*/,
                                     std::uint8_t const* /*src*/)
{
  throw not_implemented_error("rest: host_write");
}

void rest_reactor::flush(io_object_type const& /*object*/)
{
  throw not_implemented_error("rest: flush");
}

std::vector<byte_range> rest_reactor::align_and_coalesce(std::span<const byte_range> ranges,
                                                         std::optional<size_t> alignment) noexcept
{
  // No physical block alignment for REST: honor a caller alignment >= 1 as a
  // lower bound, otherwise treat alignment as 1 (byte) — i.e. pure coalescing.
  // io_utils drops ranges with a negative offset or no bytes (cast to size_t, a
  // negative offset would sort first, end near 2^64 and swallow later ranges) and
  // keeps every end within INT64_MAX.
  try {
    return io_utils::align_and_coalesce(ranges, std::max<size_t>(alignment.value_or(1), 1));
  } catch (...) {
    return {};  // only allocation can fail; plan nothing, as uring_reactor does
  }
}

}  // namespace cucascade::io::rest
