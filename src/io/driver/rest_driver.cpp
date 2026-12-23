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

#include "io/rest/errc.hpp"
#include "io/rest/net/uring_transport.hpp"
#include "io/rest/s3/multipart.hpp"
#include "io/rest/shared_services.hpp"
#include "io/rest/write/upload.hpp"

#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/log/logging.hpp>

#include <poll.h>
#include <sys/eventfd.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io::driver {

namespace {

namespace s3     = rest::s3;
using clock_type = std::chrono::steady_clock;
using rest::errc;

constexpr std::size_t list_limit   = std::size_t{256} << 20;  ///< most bytes of a listing page
constexpr std::size_t xml_limit    = std::size_t{1} << 20;    ///< of an answer to Create, Complete
constexpr std::size_t run_segments = 1024;                    ///< most segments one GET fills

/// What a call asks of the store.
enum class verb : std::uint8_t {
  get,       ///< GET of a range
  head,      ///< HEAD
  tail,      ///< GET of the last bytes
  list,      ///< ListObjectsV2
  warm,      ///< a listing of nothing: what opens a connection
  put,       ///< PUT of an object
  create,    ///< CreateMultipartUpload
  part,      ///< UploadPart
  complete,  ///< CompleteMultipartUpload
  abort,     ///< AbortMultipartUpload
  remove,    ///< DeleteObject
};

[[nodiscard]] constexpr bool has_body(verb v) noexcept
{
  return v == verb::put || v == verb::create || v == verb::part || v == verb::complete;
}

/// Short requests that data does not wait behind: at most half the connections run them then.
[[nodiscard]] constexpr bool metadata(verb v) noexcept
{
  return v == verb::head || v == verb::tail || v == verb::list;
}

/// A validator the store compares byte for byte: a GET can be made conditional on it.
[[nodiscard]] bool strong(std::string_view etag) noexcept
{
  if (etag.size() < 2 || etag.front() != '"' || etag.back() != '"') { return false; }
  return std::all_of(etag.begin() + 1, etag.end() - 1, [](char ch) {
    auto const c = static_cast<unsigned char>(ch);
    return c != '"' && c >= 0x21 && c != 0x7F;
  });
}

/// @p etag without its quotes, in lower case.
[[nodiscard]] std::string bare(std::string_view etag)
{
  if (etag.size() >= 2 && etag.front() == '"' && etag.back() == '"') {
    etag = etag.substr(1, etag.size() - 2);
  }
  std::string out{etag};
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

/// How long a signature holds: an attempt's time, and room for clocks that disagree.
[[nodiscard]] std::chrono::seconds presign_ttl(rest::config const& cfg) noexcept
{
  return std::chrono::seconds{cfg.request_timeout_s > 0 ? cfg.request_timeout_s + 60 : 300};
}

/// The bound on a request that moves no data.
[[nodiscard]] std::chrono::milliseconds control_timeout(rest::config const& cfg) noexcept
{
  return std::chrono::milliseconds{cfg.request_timeout_s > 0 ? cfg.request_timeout_s * 1000 : 0};
}

/// Statuses that may pass: throttling and the store's transient failures.
[[nodiscard]] bool retriable(unsigned status) noexcept
{
  return status == 408 || status == 429 || status == 500 || status == 502 || status == 503 ||
         status == 504;
}

/// Failures of the network that may pass.  A certificate that does not verify, HTTP the driver
/// cannot read and errors of its own making do not.
[[nodiscard]] bool retriable(std::error_code ec) noexcept
{
  if (ec.category() == rest::error_category()) {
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
    return ec.value() != EINVAL && ec.value() != EBADF && ec.value() != ENOMEM &&
           ec.value() != EFAULT;
  }
  return false;
}

/// The pause before attempt @p attempt + 1: what the store asked for (30 s at most), else twice
/// the last one, and a random bit so that requests that failed together do not return together.
[[nodiscard]] std::chrono::milliseconds backoff(std::size_t attempt,
                                                http::response_meta const& meta,
                                                rest::config const& cfg)
{
  if (cfg.honor_retry_after && meta.retry_after_present) {
    return std::chrono::milliseconds{std::min<std::uint32_t>(meta.retry_after_ms, 30'000)};
  }
  auto pause = cfg.retry_backoff_base * (1L << std::min<std::size_t>(attempt, 16));
  if (cfg.retry_jitter.count() > 0) {
    thread_local std::mt19937 random{std::random_device{}()};
    pause += std::chrono::milliseconds{
      std::uniform_int_distribution<long>{0, static_cast<long>(cfg.retry_jitter.count())}(random)};
  }
  return pause;
}

}  // namespace

bool strong_etag(std::string_view etag) noexcept { return strong(etag); }

/// One enqueue(), stat(), tail(), list(), remove() or warm().
struct rest_driver::operation {
  enum class kind : std::uint8_t { read, write, stat, tail, list, remove, warm };
  using promises = std::variant<exec::promise<std::span<segment>>,
                                exec::promise<rest_object>,
                                exec::promise<rest_tail>,
                                exec::promise<std::string>,
                                exec::promise<void>>;

  operation(kind does, promises result) : what(does), done(std::move(result)) {}

  /// An operation that yields a @p value_t, and the future of it.
  template <class value_t>
  [[nodiscard]] static auto make(kind does)
  {
    auto op     = std::make_unique<operation>(does, exec::promise<value_t>{});
    auto result = std::get<exec::promise<value_t>>(op->done).get_semi_future();
    return std::pair{std::move(op), std::move(result)};
  }

  kind what;
  promises done;
  rest_object const* object{nullptr};  ///< read, write: the caller's; else `named`
  rest_object named;                   ///< the object asked about (list: the query is its key)
  rest_object* written{nullptr};       ///< write: the caller's, told of the object written
  std::span<segment> segments;         ///< read, write
  rest_write_source* source{nullptr};  ///< write: where its bytes come from, when not `segments`
  std::shared_ptr<void const> keep;    ///< read: the caller's, until the operation is deleted
  operation* next{nullptr};            ///< the one queued behind this one for connections
  operation* newer{nullptr};           ///< its neighbours among the worker's operations
  operation* older{nullptr};
  std::size_t inflight{0};   ///< calls not over
  std::exception_ptr error;  ///< of the first call that failed for good
  bool told{false};          ///< the future has its error; an abort is still on its way

  // Read, write: where the next GET or part starts, and how much is left to start.
  std::size_t index{0};    ///< the segment,
  std::uint64_t moved{0};  ///< and the bytes of it that some call has
  std::uint64_t left{0};

  // Write.
  bool create_new{false};
  bool unanswered{false};       ///< a commit went out whole and its answer was lost
  std::uint64_t bytes{0};       ///< of the object
  std::uint64_t part_bytes{0};  ///< of every part but the last; a PUT has no parts
  unsigned parts{0};
  unsigned started{0};             ///< parts some call has
  unsigned landed{0};              ///< parts in the store
  std::string upload_id;           ///< once the upload exists
  std::vector<std::string> etags;  ///< of the parts in the store
  std::string xml;                 ///< the commit's body
  std::string expected;            ///< the object's ETag if the commit took effect (see judge)
  std::string etag;                ///< of the object written

  // Tail, list.
  std::size_t wanted{0};    ///< tail: bytes asked for
  std::uint64_t offset{0};  ///< tail: where they start
  std::vector<char> tail;
  std::string text;  ///< list: the page
};

/// The worker: the connections, and what runs on them.
struct rest_driver::worker {
  /// One request to the store, sent until it is answered for good.
  struct call {
    operation* owner{nullptr};  ///< null when not in use
    verb what{verb::get};
    std::uint64_t first{0};       ///< get: where the range starts
    std::uint64_t size{0};        ///< get: bytes of the range; put, part, complete: of the body
    unsigned part{0};             ///< part: its number, from 1
    std::vector<iovec> memory;    ///< get: where the body goes; put, part, complete: where it is
    std::size_t attempt{0};       ///< sent again after a failure that may pass
    std::size_t auth_attempt{0};  ///< sent again with a new signature after a 403
    std::size_t complete_attempt{0};  ///< complete: sent again after 200 with an error inside
    bool stale_retried{false};        ///< had its free go at a new connection
    bool fresh{false};                ///< wants a new connection
    clock_type::time_point began{};   ///< when it was last started on a connection
    bool unanswered{false};           ///< went out whole once and no answer came
    clock_type::time_point due{};     ///< when it is sent again
    call* next{nullptr};              ///< the next one ready, or spare
  };

  enum class verdict : std::uint8_t { done, again, resign, waiting, failed };

  explicit worker(rest_driver& driver)
    : d(driver), cfg(driver._options.config), signer(*driver._options.authorizer), services(cfg)
  {
    auto options = transport_options();
    net::transport_services const wiring{&services.dns(), [this] { return services.tls(); }};
    try {
      transport.emplace(options, wiring);
    } catch (std::system_error const& e) {
      if (e.code() != std::errc::invalid_argument) { throw; }
      options.single_issuer = options.defer_taskrun = false;  // a kernel before 6.1
      transport.emplace(options, wiring);
    }
    running.resize(transport->slots());
    free.resize(running.size());
    std::iota(free.begin(), free.end(), 0U);
    retries.reserve(running.size());
    transport->watch_fd(d._wake_fd);
  }

  void run()
  {
    for (;;) {
      try {
        pause();
        if (!pass()) { return; }
      } catch (...) {
        // The ring is out of service, or the worker out of memory.  What is in flight or waits
        // fails, and so does what arrives from now on.
        broken = std::current_exception();
        shut(broken);
        poked = true;  // the feeder is told: what it had here failed
      }
    }
  }

 private:
  // ---- setup ----------------------------------------------------------------------------------

  /// The ring is the worker's alone and it waits in it: completions are delivered when it looks
  /// for them, and one system call both sends what a pass queued and waits.
  [[nodiscard]] net::transport_options transport_options() const
  {
    net::transport_options o;
    o.max_connections         = cfg.max_connections;
    o.queue_depth             = cfg.queue_depth;
    o.receive_buffer_bytes    = cfg.receive_buffer_bytes;
    o.max_recv_iovecs         = cfg.max_recv_iovecs;
    o.recv_waitall            = cfg.recv_waitall;
    o.sqpoll                  = cfg.sqpoll;
    o.single_issuer           = true;
    o.defer_taskrun           = !cfg.sqpoll;
    o.defer_flush             = true;
    o.register_ring_fd        = cfg.register_ring_fd;
    o.iowq_max_unbound        = cfg.iowq_max_unbound;
    o.iowq_max_bound          = cfg.iowq_max_bound;
    o.iowq_cpus               = d._options.thread.iowq_cpus;
    o.keepalive_idle_s        = cfg.keepalive_idle_s;
    o.keepalive_interval_s    = cfg.keepalive_interval_s;
    o.keepalive_count         = cfg.keepalive_count;
    o.so_rcvbuf               = cfg.so_rcvbuf;
    o.so_sndbuf               = cfg.so_sndbuf;
    o.notsent_lowat           = cfg.notsent_lowat;
    o.send_zerocopy           = cfg.send_zerocopy;
    o.send_zerocopy_min_bytes = cfg.send_zerocopy_min_bytes;
    o.max_send_iovecs         = cfg.max_send_iovecs;
    o.busy_poll_us            = cfg.busy_poll_us;
    o.tcp_user_timeout_ms     = cfg.tcp_user_timeout_ms;
    o.source_ipv4             = d._options.source_ipv4;
    o.source_ipv6             = d._options.source_ipv6;
    o.connect_timeout         = cfg.connect_timeout;
    o.conn_max_age = std::chrono::duration_cast<std::chrono::milliseconds>(cfg.conn_max_age);
    auto const tls = cfg.effective_tls();
    o.max_connection_bytes       = tls.max_connection_bytes;
    o.ktls_recv_async            = net::ktls_recv_async(tls.placement, services.on_ec2());
    o.user_space.waitall         = cfg.recv_waitall;
    o.user_space.rx_record_layer = tls.fallback_rx == tls::user_space_rx::record_layer;
    o.close_with_rst             = cfg.close_with_rst;
    o.min_mtu                    = cfg.min_mtu;
    o.mtu_reject_max_attempts    = cfg.mtu_reject_max_attempts;
    o.mtu_reject_bench           = cfg.mtu_reject_bench;
    return o;
  }

  // ---- the loop -------------------------------------------------------------------------------

  /// Send what the last pass queued, and sleep unless there is something to do.  The worker
  /// sleeps here and nowhere else: until an answer, a deadline, a retry's time or an arrival.
  void pause()
  {
    int timeout = 0;
    if (!again && !poked && !stopping) {
      timeout = broken == nullptr ? transport->timeout_ms() : -1;
      if (!retries.empty()) {
        auto const wait =
          std::chrono::ceil<std::chrono::milliseconds>(retries.front()->due - clock_type::now());
        auto const due = static_cast<int>(std::clamp<std::int64_t>(wait.count(), 0, INT_MAX));
        timeout        = timeout < 0 ? due : std::min(timeout, due);
      }
      // Whoever queues something from now on sees the flag and writes the descriptor; what was
      // queued before is seen here.
      if (timeout != 0) {
        publish(true);  // what stats() says is exact while the worker sleeps
        std::ignore = d._asleep.exchange(true);
        if (d._inbox.size_approx() != 0) { timeout = 0; }
      }
    }
    if (broken == nullptr) {
      transport->wait(timeout);
    } else {
      pollfd descriptor{d._wake_fd, POLLIN, 0};
      std::ignore = ::poll(&descriptor, 1, timeout);
    }
    d._asleep.store(false, std::memory_order_release);
  }

  /// One pass: take the answers that came, start what the freed connections can run, and tell
  /// the feeder how many are left.  False when the driver is being destroyed.
  [[nodiscard]] bool pass()
  {
    std::size_t progress = 0;
    bool arrivals        = broken != nullptr;
    if (broken == nullptr) {
      for (auto& over : transport->poll()) {
        finish(static_cast<std::uint32_t>(over.slot), over.result);
        ++progress;
      }
      arrivals = transport->take_watch_events();
    }
    if (arrivals) {
      for (std::uint64_t count = 0; ::read(d._wake_fd, &count, sizeof(count)) > 0;) {}
    }
    progress += take();
    if (!stopping) {
      ripen();
      start();
      // What the feeder queues from inside the call starts in this pass too.  A poke that comes
      // off the queue behind the call is for the next pass: the feeder may have been past what
      // the poke is about.
      if ((progress != 0 || again || poked) && d._has_hook.load(std::memory_order_acquire)) {
        poked = false;
        again = (*d._hook)(free.size());
        if (take() != 0 && !stopping) { start(); }
      }
      poked = poked && d._has_hook.load(std::memory_order_relaxed);
    }
    publish(false);
    if (!stopping) { return true; }
    publish(true);
    shut(std::make_exception_ptr(std::system_error(
      std::make_error_code(std::errc::operation_canceled), "rest driver: shut down")));
    return false;
  }

  /// Take what was queued.  Returns how many came off the queue.
  std::size_t take()
  {
    std::array<operation*, 64> arrived{};
    std::size_t total = 0;
    for (std::size_t count = 0;
         (count = d._inbox.try_dequeue_bulk(arrived.data(), arrived.size())) != 0;
         total += count) {
      for (std::size_t i = 0; i < count; ++i) {
        if (arrived[i] == nullptr) {
          stopping = true;
        } else if (arrived[i] == reinterpret_cast<operation*>(&d)) {
          poked = true;  // it is here to get the hook called
        } else {
          adopt(*arrived[i]);
          admit(*arrived[i]);
        }
      }
    }
    return total;
  }

  /// @p op is the worker's from here, and fails with the worker if the worker does.
  void adopt(operation& op) noexcept
  {
    op.older = std::exchange(live, &op);
    if (op.older != nullptr) { op.older->newer = &op; }
  }

  /// @p op is over.
  void drop(operation& op) noexcept
  {
    (op.newer == nullptr ? live : op.newer->older) = op.older;
    if (op.older != nullptr) { op.older->newer = op.newer; }
    delete &op;
  }

  /// Queue the first call of @p op, or @p op itself for connections.
  void admit(operation& op)
  {
    using kind = operation::kind;
    if (broken != nullptr) {
      refuse(op, broken);
      return;
    }
    switch (op.what) {
      case kind::read: {
        auto const size = op.object->size;
        for (auto& s : op.segments) {  // nothing is read past the end of the object
          s.size = static_cast<std::size_t>(
            std::min<std::uint64_t>(s.size, size - std::min(s.offset, size)));
          op.left += s.size;
        }
        if (op.left == 0) {
          deliver<std::span<segment>>(op, op.segments);
          return;
        }
        backlog += op.left;
        queue(op);
        return;
      }
      case kind::write: {
        op.left = op.bytes;
        auto const part =
          s3::choose_part_size(cfg.write_split_bytes, op.bytes, cfg.write_split_bytes);
        if (op.bytes <= part) {
          if (op.source != nullptr && op.bytes != 0) {
            queue(op);  // one PUT, once its source has the bytes
            return;
          }
          auto& c = make(op, verb::put);
          c.size  = op.bytes;
          gather(op, c.size, c.memory);
          push_back(c);
          return;
        }
        if ((op.bytes - 1) / part >= s3::max_part_number) {
          refuse(op,
                 std::make_exception_ptr(std::system_error(
                   std::make_error_code(std::errc::file_too_large),
                   "rest_writer: more than the store's most parts of its largest size")));
          return;
        }
        op.part_bytes = part;
        op.parts      = static_cast<unsigned>((op.bytes - 1) / part + 1);
        op.etags.resize(op.parts);
        push_back(make(op, verb::create));
        return;
      }
      case kind::stat: push_back(make(op, verb::head)); return;
      case kind::tail: push_back(make(op, verb::tail)); return;
      case kind::list: push_back(make(op, verb::list)); return;
      case kind::remove: push_back(make(op, verb::remove)); return;
      case kind::warm:
        // One answered request on every connection that is not up, so that TCP, TLS and HTTP
        // are known to work before the data comes.
        ++op.inflight;  // the operation outlives a call that fails to start
        for (auto i = free.size(); i-- != 0;) {
          if (transport->established(free[i])) { continue; }
          auto const slot = free[i];
          free.erase(free.begin() + static_cast<std::ptrdiff_t>(i));
          start(make(op, verb::warm), slot);
        }
        if (--op.inflight == 0) { drop(op); }
        return;
    }
  }

  /// Retries whose time has come go first.
  void ripen()
  {
    if (retries.empty()) { return; }
    auto const now = clock_type::now();
    while (!retries.empty() && retries.front()->due <= now) {
      std::pop_heap(retries.begin(), retries.end(), later);
      push_front(*retries.back());
      retries.pop_back();
    }
  }

  /// Start calls for as long as a connection is free: those ready first, then the next GET or
  /// part of the oldest operation that has some.
  void start()
  {
    auto const metadata_most = std::max<std::size_t>(1, running.size() / 2);
    while (!free.empty()) {
      call* c = nullptr;
      if (ready != nullptr &&
          (bulk == nullptr || !metadata(ready->what) || metadata_running < metadata_most)) {
        c     = ready;
        ready = c->next;
        if (ready == nullptr) { ready_tail = nullptr; }
      } else if (c = next(); c == nullptr) {
        return;
      }
      start(*c, slot_for(c->fresh));
    }
  }

  /// Hand the counters to `stats()`: about every 100 ms, or now when @p now.  Never waits for a
  /// reader of them.
  void publish(bool now)
  {
    auto const at = clock_type::now();
    if (!now && at - published < std::chrono::milliseconds{100}) { return; }
    published = at;
    if (transport) {
      auto const& t              = transport->counters();
      ctr.connects               = t.connects;
      ctr.ktls_sessions          = t.ktls_sessions;
      ctr.userspace_tls_sessions = t.userspace_tls_sessions;
      ctr.mtu_rejects            = t.mtu_rejects;
      ctr.mtu_fallbacks          = t.mtu_fallbacks;
      ctr.mss_min                = t.mss_min;
      ctr.mss_max                = t.mss_max;
      ctr.timeouts               = t.timeouts + t.stalls;
      ctr.zerocopy_sends         = t.zc_sends;
      ctr.zerocopy_copied        = t.zc_copied;
      ctr.zerocopy_refused       = t.zc_refused;
      ctr.errors                 = t.errors;
    }
    std::unique_lock lock(d._stats_lock, std::defer_lock);
    if (now) {
      lock.lock();
    } else if (!lock.try_lock()) {
      return;
    }
    d._stats = ctr;
  }

  // ---- connections ----------------------------------------------------------------------------

  /// The connection used most recently that is still up (its congestion window is open), or for
  /// a call that wants a new connection, a slot without one; else the most recent slot.
  [[nodiscard]] std::uint32_t slot_for(bool fresh)
  {
    auto at = free.size() - 1;
    for (auto i = free.size(); i-- != 0;) {
      if (transport->established(free[i]) != fresh) {
        at = i;
        break;
      }
    }
    auto const slot = free[at];
    free.erase(free.begin() + static_cast<std::ptrdiff_t>(at));  // the rest stay in order of use
    return slot;
  }

  void release(std::uint32_t slot) noexcept
  {
    metadata_running -= metadata(running[slot]->what) ? 1U : 0U;
    running[slot] = nullptr;
    free.push_back(slot);  // reserved for every slot
  }

  void start(call& c, std::uint32_t slot)
  {
    running[slot] = &c;
    metadata_running += metadata(c.what) ? 1U : 0U;
    ++ctr.attempts;
    c.began = clock_type::now();
    try {
      transport->submit(slot, request(c));
    } catch (net::transport_fatal_error const&) {
      throw;
    } catch (...) {  // no signature, or no memory for the request
      release(slot);
      settle(c, std::current_exception());
    }
  }

  /// The request of @p c, signed now: a signature expires while a request waits.
  [[nodiscard]] net::exchange request(call& c)
  {
    auto const& op     = *c.owner;
    auto const& object = *op.object;
    auto const ttl     = presign_ttl(cfg);
    net::exchange x;
    rest::authorized_request signed_request;
    switch (c.what) {
      case verb::get:
        signed_request = signer.authorize(object, rest::request_method::GET, ttl);
        x.range        = std::pair{c.first, c.first + c.size - 1};
        if (strong(object.etag)) { x.if_match = object.etag; }
        x.target         = net::body_target::sink;
        x.sink           = c.memory;
        x.require_length = true;
        slowest(x);
        break;
      case verb::head:
        signed_request  = signer.authorize(object, rest::request_method::HEAD, ttl);
        x.method        = http::method::head;
        x.accept_status = 200;
        x.timeout       = control_timeout(cfg);
        break;
      case verb::tail:
        signed_request   = signer.authorize(object, rest::request_method::GET, ttl);
        x.suffix_bytes   = op.wanted;
        x.target         = net::body_target::buffer;
        x.buffer_limit   = op.wanted;
        x.accept_status  = 206;
        x.require_length = true;
        x.timeout        = control_timeout(cfg);
        break;
      case verb::list:
        signed_request  = signer.authorize_list(object.bucket, object.key, ttl);
        x.target        = net::body_target::buffer;
        x.buffer_limit  = list_limit;
        x.accept_status = 200;
        x.timeout       = control_timeout(cfg);
        break;
      case verb::warm:
        signed_request = signer.authorize_list(object.bucket, "list-type=2&max-keys=0", ttl);
        x.timeout      = control_timeout(cfg);
        break;
      case verb::put:
      case verb::create:
      case verb::part:
      case verb::complete:
      case verb::abort:
      case verb::remove: {
        bool const data   = c.what == verb::put || c.what == verb::part;
        bool const post   = c.what == verb::create || c.what == verb::complete;
        bool const erase  = c.what == verb::abort || c.what == verb::remove;
        auto const method = post    ? rest::request_method::POST
                            : erase ? rest::request_method::DELETE
                                    : rest::request_method::PUT;
        auto const query  = c.what == verb::create ? std::string{s3::uploads_query}
                            : c.what == verb::part ? s3::part_query(c.part, op.upload_id)
                            : c.what == verb::complete || c.what == verb::abort
                              ? s3::upload_id_query(op.upload_id)
                              : std::string{};
        signed_request = signer.authorize_request({object, method, query, has_body(c.what)}, ttl);
        x.method   = post ? http::method::post : erase ? http::method::delete_ : http::method::put;
        x.has_body = has_body(c.what);
        x.body_length      = c.size;
        x.body             = c.memory;  // a copy: the transport moves through its own
        x.expect_continue  = cfg.expect_continue && c.size != 0;
        x.continue_timeout = cfg.continue_timeout;
        if (post) {  // the answer is a document, sent chunked while the store assembles
          x.target       = net::body_target::buffer;
          x.buffer_limit = xml_limit;
        }
        if (data) {
          slowest(x);
        } else if (c.what == verb::complete) {
          x.timeout = std::chrono::seconds{cfg.complete_timeout_s};
        } else {
          x.timeout = control_timeout(cfg);
        }
        break;
      }
    }
    x.url     = std::move(signed_request.url);
    x.headers = std::move(signed_request.headers);
    if (op.create_new && (c.what == verb::put || c.what == verb::complete)) {
      x.headers.emplace_back("If-None-Match", "*");  // not part of the signature
    }
    x.fresh_connection = std::exchange(c.fresh, false);
    return x;
  }

  /// A transfer has no deadline, only a speed it must not stay below.
  void slowest(net::exchange& x) const
  {
    if (cfg.stall_speed_limit_bytes > 0 && cfg.stall_time_s > 0) {
      x.stall_bytes_per_s = static_cast<std::uint64_t>(cfg.stall_speed_limit_bytes);
      x.stall_time        = std::chrono::seconds{cfg.stall_time_s};
    }
  }

  // ---- calls ----------------------------------------------------------------------------------

  [[nodiscard]] static bool later(call const* a, call const* b) noexcept { return a->due > b->due; }

  /// A call of @p op.  Calls are made once and used again, with the memory of their vectors.
  [[nodiscard]] call& make(operation& op, verb what)
  {
    auto* c = spare;
    if (c != nullptr) {
      spare = c->next;
    } else {
      calls.push_back(std::make_unique<call>());
      c = calls.back().get();
    }
    auto memory = std::move(c->memory);
    memory.clear();
    *c        = call{};
    c->owner  = &op;
    c->what   = what;
    c->memory = std::move(memory);
    ++op.inflight;
    return *c;
  }

  void recycle(call& c) noexcept
  {
    c.owner = nullptr;
    c.next  = std::exchange(spare, &c);
  }

  void push_back(call& c) noexcept
  {
    c.next                                        = nullptr;
    (ready == nullptr ? ready : ready_tail->next) = &c;
    ready_tail                                    = &c;
  }

  void push_front(call& c) noexcept
  {
    c.next = std::exchange(ready, &c);
    if (ready_tail == nullptr) { ready_tail = &c; }
  }

  /// @p op waits for connections behind those that already do.
  void queue(operation& op) noexcept
  {
    op.next                                    = nullptr;
    (bulk == nullptr ? bulk : bulk_tail->next) = &op;
    bulk_tail                                  = &op;
  }

  void unlink(operation& op) noexcept
  {
    operation* before = nullptr;
    for (auto* at = bulk; at != nullptr; before = at, at = at->next) {
      if (at != &op) { continue; }
      (before == nullptr ? bulk : before->next) = op.next;
      if (bulk_tail == &op) { bulk_tail = before; }
      if (op.what == operation::kind::read) { backlog -= op.left; }
      return;
    }
  }

  /// The next @p bytes at the cursor of @p op, as the memory they are in.
  static void gather(operation& op, std::uint64_t bytes, std::vector<iovec>& memory)
  {
    op.left -= bytes;
    while (bytes != 0) {
      auto const& s   = op.segments[op.index];
      auto const here = std::min<std::uint64_t>(bytes, s.size - op.moved);
      if (here != 0) {
        memory.push_back(
          iovec{static_cast<std::byte*>(s.buffer) + op.moved, static_cast<std::size_t>(here)});
      }
      bytes -= here;
      op.moved += here;
      if (op.moved == s.size) {
        ++op.index;
        op.moved = 0;
      }
    }
  }

  /// The next call of @p op, which waits for connections: a GET or a part.
  [[nodiscard]] call& cut(operation& op)
  {
    auto& c = make(op, op.what == operation::kind::read ? verb::get : verb::part);
    if (c.what == verb::part) {
      c.part = ++op.started;
      c.size = std::min(op.part_bytes, op.left);
    } else {
      auto const segments = op.segments;
      while (segments[op.index].size == op.moved) {  // nothing (left) to read of it
        ++op.index;
        op.moved = 0;
      }
      // The run at the cursor: bytes that follow each other in the object, wherever they go.
      auto const most   = std::uint64_t{cfg.max_segment_bytes};
      std::uint64_t run = 0;
      for (auto i = op.index; i < segments.size() && i - op.index < run_segments && run < 2 * most;
           ++i) {
        auto const from = i == op.index ? op.moved : 0;
        if (segments[i].size == from) { continue; }
        if (run == 0) {
          c.first = segments[i].offset + from;
        } else if (segments[i].offset != c.first + run) {
          break;
        }
        run += segments[i].size - from;
      }
      // Each free connection takes a share of what is queued, within bounds, and the run goes
      // in equal GETs of about that: connections to spare make more and shorter ones.
      auto const share = std::clamp<std::uint64_t>(
        backlog / free.size(), std::min<std::uint64_t>(cfg.min_segment_bytes, most), most);
      auto const gets = std::max({std::uint64_t{1}, run / share, (run + most - 1) / most});
      c.size          = (run + gets - 1) / gets;
      backlog -= c.size;
    }
    gather(op, c.size, c.memory);
    if (op.left == 0) { unlink(op); }
    return c;
  }

  /// The next GET or part of the oldest operation that has one to start; null when there is
  /// none, or when those that wait all wait for their source.
  [[nodiscard]] call* next()
  {
    for (auto* op = bulk; op != nullptr;) {
      if (op->source == nullptr) { return &cut(*op); }
      auto* const behind = op->next;
      auto const size    = op->parts == 0 ? op->bytes : std::min(op->part_bytes, op->left);
      bool there         = false;
      fed.clear();
      try {
        there = op->source->take(op->started + 1, op->bytes - op->left, size, fed);
      } catch (...) {
        fail(*op, std::current_exception());
        advance(*op, verb::part);  // over, unless calls of it are on their way out
        if (ready != nullptr) {    // the abort of its upload: nothing else brings a pass for it
          auto* const c = std::exchange(ready, ready->next);
          if (ready == nullptr) { ready_tail = nullptr; }
          return c;
        }
      }
      if (there) {
        auto& c = make(*op, op->parts == 0 ? verb::put : verb::part);
        c.part  = ++op->started;
        c.size  = size;
        c.memory.swap(fed);
        op->left -= size;
        if (op->left == 0) { unlink(*op); }
        return &c;
      }
      op = behind;
    }
    return nullptr;
  }

  /// The answer to the call on @p slot, or the reason there is none.
  void finish(std::uint32_t slot, net::exchange_result& r)
  {
    auto& c  = *running[slot];
    auto& op = *c.owner;
    release(slot);
    // One attempt, best effort; or its operation failed meanwhile and it was cut short.
    if (c.what == verb::warm || c.what == verb::abort || op.error != nullptr) {
      settle(c, nullptr);
      return;
    }
    // The whole request went out and no answer came back: the store may have acted on it.
    if (r.ec && r.request_sent && !r.response_started) {
      c.unanswered = true;
      op.unanswered |= c.what == verb::put || c.what == verb::complete;
    }
    // A connection the store closed while it was idle: again on a new one, at no cost.
    if (r.ec == rest::make_error_code(errc::stale_connection) && !c.stale_retried) {
      c.stale_retried = c.fresh = true;
      push_front(c);
      return;
    }
    auto const status = static_cast<unsigned>(r.meta.status);
    auto code         = r.ec ? r.ec : rest::make_http_error(status);
    std::string why;
    if (r.ec || status / 100 != 2) {
      why = r.ec ? r.ec.message() : "HTTP " + std::to_string(status);
      if (!r.ec && !r.meta.amz_error_code.view().empty()) {
        why.append(" ").append(r.meta.amz_error_code.view());
      }
    }
    std::exception_ptr error;
    switch (judge(c, r, code, why, error)) {
      case verdict::done:
        if (c.what == verb::get || c.what == verb::put || c.what == verb::part) {
          auto const took = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - c.began)
              .count());
          if (c.what == verb::get) {
            ++ctr.gets;
            ctr.get_bytes += c.size;
            ctr.get_ns += took;
          } else {
            ++ctr.puts;
            ctr.put_bytes += c.size;
            ctr.put_ns += took;
          }
        }
        if (c.what == verb::part && op.source != nullptr) { op.source->landed(c.part); }
        settle(c, nullptr);
        return;
      case verdict::waiting: return;
      case verdict::again: retry(c, r.meta, false, code, why); return;
      case verdict::resign: retry(c, r.meta, true, code, why); return;
      case verdict::failed: settle(c, error != nullptr ? error : failure(c, code, why)); return;
    }
  }

  /**
   * @brief What the answer @p r means for @p c, and for its operation when it is the one hoped
   *        for.
   *
   * @p code and @p why come in as the transport's error or the status, and go out as what a
   * failure is reported with; @p error is set instead for a failure with a type of its own.
   */
  [[nodiscard]] verdict judge(call& c,
                              net::exchange_result& r,
                              std::error_code& code,
                              std::string& why,
                              std::exception_ptr& error)
  {
    using kind          = operation::kind;
    auto& op            = *c.owner;
    auto const status   = static_cast<unsigned>(r.meta.status);
    bool const answered = !r.ec;
    bool const passing  = answered ? retriable(status) : retriable(r.ec);
    auto const etag     = r.meta.etag.view();
    auto const fails    = [&](std::error_code with, std::string_view because) {
      code = with;
      why  = because;
      return verdict::failed;
    };
    switch (c.what) {
      case verb::get: {
        auto const& object = *op.object;
        bool const whole   = c.first == 0 && c.size == object.size;
        bool const ranged  = answered && (status == 206 || (status == 200 && whole));
        bool const all     = ranged && r.body_complete && r.body_bytes == c.size;
        if (answered && status == 206) {
          // The range is the one asked for, of an object of the size known: bytes of the right
          // count under another range are not the bytes asked for.
          auto const& range = r.meta.range;
          if (!range || range->unsatisfied || range->first != c.first ||
              range->last != c.first + c.size - 1 || range->complete != object.size) {
            return fails(errc::content_range_mismatch, "the answer is not the range asked for");
          }
        }
        if (strong(object.etag) && answered && (status == 412 || (all && etag != object.etag))) {
          error = std::make_exception_ptr(
            object_changed_error(object.bucket + "/" + object.key,
                                 object.etag,
                                 status == 412 ? std::string{} : std::string{etag}));
          return verdict::failed;
        }
        if (all) { return verdict::done; }
        if (answered && status == 200 && !whole) {
          return fails(errc::range_ignored, "the store ignored the range");
        }
        if (ranged) {
          code = errc::http_length_mismatch;
          why  = "short read";
          return verdict::again;
        }
        if (answered && status == 403) { return verdict::resign; }
        return passing ? verdict::again : verdict::failed;
      }
      case verb::head:
        if (passing) { return verdict::again; }
        if (answered && status == 200) {
          if (op.what == kind::write) {  // is the object the upload whose commit lost its answer?
            if (bare(etag) != op.expected) { return fails(code, "the object is not this upload"); }
            op.etag = etag;
            return verdict::done;
          }
          if (!r.meta.content_length) {
            return fails(errc::http_bad_message, "an answer without Content-Length");
          }
          op.named.size = *r.meta.content_length;
          op.named.etag = etag;
          return verdict::done;
        }
        return verdict::failed;
      case verb::tail:
        if (passing) { return verdict::again; }
        if (!answered || (status != 206 && status != 200 && status != 416)) {
          return verdict::failed;
        }
        // A range the store did not state, or stated wrongly, proves nothing: the tail stays
        // empty and the caller asks with stat.  So for a store that ignores the range (200) and
        // an object without bytes (416).
        if (auto const& range = r.meta.range;
            status == 206 && range && !range->unsatisfied &&
            range->complete != http::unknown_length && range->first <= range->complete &&
            !r.truncated && r.body_complete && r.body.size() == range->complete - range->first) {
          op.named.size = range->complete;
          op.named.etag = etag;
          op.offset     = range->first;
          op.tail       = std::move(r.body);
        }
        return verdict::done;
      case verb::list:
        if (passing) { return verdict::again; }
        if (!answered || status != 200) { return verdict::failed; }
        if (!r.body_complete || r.truncated) {
          return fails(errc::http_bad_message, "a listing cut short");
        }
        op.text.assign(r.body.data(), r.body.size());
        return verdict::done;
      case verb::remove: {
        // A 404 whose body was cut before its code could be read may be "no such bucket".
        if (passing || (answered && status == 404 && !r.error_body_complete)) {
          return verdict::again;
        }
        auto const s3_code = r.meta.amz_error_code.view();
        bool const gone    = status == 404 && (s3_code.empty() || s3_code == "NoSuchKey");
        return answered && (status / 100 == 2 || gone) ? verdict::done : verdict::failed;
      }
      case verb::put:
      case verb::create:
      case verb::part:
      case verb::complete: {
        bool const commit = c.what == verb::put || c.what == verb::complete;
        if (answered && status / 100 == 2) {
          std::string_view const body{r.body.data(), r.body.size()};
          if (c.what == verb::create) {
            auto answer = s3::interpret_create_response(body, r.truncated);
            if (!answer.ec) {
              op.upload_id = std::move(answer.value);
              return verdict::done;
            }
            code = answer.ec;
            why  = answer.retriable ? "200 OK with the S3 error " + answer.error_code
                                    : std::string{"an answer without an UploadId"};
            return answer.retriable ? verdict::again : verdict::failed;
          }
          if (c.what == verb::complete) {
            // Never read as success when cut: what came after is unknown.
            if (r.truncated) { return fails(errc::http_bad_message, "an answer over 1 MiB"); }
            auto answer = s3::interpret_complete_response(body, false);
            if (!answer.ec) {
              op.etag = answer.value.empty() ? std::string{etag} : std::move(answer.value);
              return verdict::done;
            }
            if (answer.retriable && c.complete_attempt + 1 < s3::complete_attempts) {
              // The status went out before the store had assembled the object, and the error
              // came in the body: S3 says to send again, a few times.
              ++c.complete_attempt;
              defer(c, backoff(c.complete_attempt, r.meta, cfg));
              return verdict::waiting;
            }
            code = answer.ec;
            why  = "200 OK without the result of the commit";
            return verdict::failed;
          }
          // The ETag is what the commit names the part by, and what tells the object: whole.
          if (etag.empty() || r.meta.truncated_fields) {
            return fails(errc::http_bad_message, "an answer without an ETag");
          }
          (c.what == verb::put ? op.etag : op.etags[c.part - 1]) = etag;
          return verdict::done;
        }
        if (c.what == verb::complete && answered && status == 404 &&
            r.meta.amz_error_code.view() == "NoSuchUpload" && (c.unanswered || op.unanswered)) {
          // The upload is gone after a commit of it lost its answer: that commit may have taken
          // effect.  Never a success on a guess: a HEAD of the object decides (advance), if the
          // parts' ETags are such that the object's can be told from them.
          op.expected = rest::detail::multipart_etag(op.etags);
          if (!op.expected.empty()) { return verdict::done; }
          return fails(errc::io_error,
                       "commit outcome unknown (the upload is gone after its commit lost an "
                       "answer, and the object cannot be checked)");
        }
        // 409: another conditional write of the key is under way, and S3 says to try again.
        if (passing || (answered && status == 409 && commit && op.create_new)) {
          if (c.what != verb::create || !c.unanswered) { return verdict::again; }
          // Not sent again once it went out whole: the lost one may have made an upload that
          // nobody can name, or abort.
          why += " after the request was sent; not sent again";
          return verdict::failed;
        }
        // An expired signature, or clocks that disagree; the body can be sent again.
        if (answered && status == 403 && (c.what == verb::put || c.what == verb::part)) {
          return verdict::resign;
        }
        if (answered && status == 412 && commit && op.create_new) {
          if (c.unanswered || op.unanswered) {
            // An earlier attempt may be the one that made the key.
            return fails(errc::io_error,
                         "commit outcome unknown (an earlier attempt lost its answer, and this "
                         "one found the key taken)");
          }
          return fails(std::make_error_code(std::errc::file_exists), "the key exists");
        }
        return verdict::failed;
      }
      case verb::warm:
      case verb::abort: break;  // not judged (finish)
    }
    return verdict::done;
  }

  /// What an operation fails with when @p c failed for good.
  [[nodiscard]] std::exception_ptr failure(call const& c, std::error_code code, std::string why)
  {
    auto const& op = *c.owner;
    if (c.what == verb::head && op.what == operation::kind::write) {
      code = errc::io_error;
      why =
        "commit outcome unknown (the upload is gone after its commit lost an answer; HEAD: " + why +
        ")";
    }
    return std::make_exception_ptr(
      std::system_error(code,
                        std::string{d._write ? "rest_writer: " : "rest_reader: "} + why + " for " +
                          op.object->bucket + "/" + op.object->key));
  }

  /// Send @p c again after a pause, unless it has had its attempts.  Its connection is free
  /// meanwhile.
  void retry(call& c,
             http::response_meta const& meta,
             bool sign,
             std::error_code code,
             std::string const& why)
  {
    auto& attempt    = sign ? c.auth_attempt : c.attempt;
    auto const limit = sign ? cfg.max_auth_retry_attempts : cfg.max_retry_attempts;
    ++ctr.retries;
    if (meta.status == 503 || meta.status == 429) { ++ctr.throttled; }
    if (attempt + 1 >= limit) {
      settle(c, failure(c, code, "exhausted retries (" + why + ")"));
      return;
    }
    CUCASCADE_LOG_WARN("rest driver: {}/{}: {}; attempt {} of {}",
                       c.owner->object->bucket,
                       c.owner->object->key,
                       why,
                       attempt + 2,
                       limit);
    auto const pause = backoff(c.attempt, meta, cfg);
    ++attempt;
    defer(c, pause);
  }

  void defer(call& c, std::chrono::milliseconds pause)
  {
    c.due = clock_type::now() + pause;
    retries.push_back(&c);
    std::push_heap(retries.begin(), retries.end(), later);
  }

  /// @p c is over, with @p error when it failed for good.
  void settle(call& c, std::exception_ptr error)
  {
    auto& op        = *c.owner;
    auto const what = c.what;
    recycle(c);
    --op.inflight;
    if (error != nullptr && op.error == nullptr) { fail(op, std::move(error)); }
    advance(op, what);
  }

  // ---- operations -----------------------------------------------------------------------------

  /// @p op fails with @p error: nothing more of it starts, and its other calls are cut short.
  void fail(operation& op, std::exception_ptr error)
  {
    op.error = std::move(error);
    unlink(op);
    if (op.inflight == 0) { return; }
    for (std::size_t slot = 0; slot < running.size(); ++slot) {
      if (running[slot] != nullptr && running[slot]->owner == &op) { transport->abort(slot); }
    }
    auto const drop = [&](call* c) {
      if (c->owner != &op) { return false; }
      --op.inflight;
      recycle(*c);
      return true;
    };
    call* waiting = std::exchange(ready, nullptr);
    ready_tail    = nullptr;
    while (waiting != nullptr) {
      auto* const c = std::exchange(waiting, waiting->next);
      if (!drop(c)) { push_back(*c); }
    }
    retries.erase(std::remove_if(retries.begin(), retries.end(), drop), retries.end());
    std::make_heap(retries.begin(), retries.end(), later);
  }

  /// A call of @p op, a @p what, is over: what comes next.
  void advance(operation& op, verb what)
  {
    using kind = operation::kind;
    if (op.error != nullptr) {
      if (op.inflight != 0) { return; }  // its other calls are on their way out
      if (what != verb::abort) {
        std::visit([&](auto& promise) { promise.set_exception(op.error); }, op.done);
        op.told = true;
        // An upload the store holds parts of is given up, in one attempt: the store's lifecycle
        // rules collect one whose abort is lost.
        if (!op.upload_id.empty() && !stopping && broken == nullptr) {
          push_front(make(op, verb::abort));
          return;
        }
      }
      drop(op);
      return;
    }
    switch (what) {
      case verb::get:
        if (op.inflight == 0 && op.left == 0) { deliver<std::span<segment>>(op, op.segments); }
        return;
      case verb::head:
        if (op.what == kind::stat) {
          deliver<rest_object>(op, std::move(op.named));
          return;
        }
        [[fallthrough]];  // the object is the upload's: it was committed
      case verb::put:
        op.written->size = op.bytes;
        op.written->etag = std::move(op.etag);
        deliver<std::span<segment>>(op, op.segments);
        return;
      case verb::tail:
        deliver<rest_tail>(op, rest_tail{std::move(op.named), op.offset, std::move(op.tail)});
        return;
      case verb::list: deliver<std::string>(op, std::move(op.text)); return;
      case verb::remove:
        std::get<exec::promise<void>>(op.done).set_value();
        drop(op);
        return;
      case verb::create: queue(op); return;  // its parts wait for connections
      case verb::part: {
        if (++op.landed != op.parts) { return; }
        std::vector<s3::part_etag> parts(op.parts);
        for (unsigned i = 0; i < op.parts; ++i) {
          parts[i] = s3::part_etag{i + 1, op.etags[i]};
        }
        op.xml  = s3::complete_multipart_xml(parts);
        auto& c = make(op, verb::complete);
        c.size  = op.xml.size();
        c.memory.push_back(iovec{op.xml.data(), op.xml.size()});
        push_front(c);
        return;
      }
      case verb::complete:
        if (op.expected.empty()) {
          op.written->size = op.bytes;
          op.written->etag = std::move(op.etag);
          deliver<std::span<segment>>(op, op.segments);
        } else {
          push_front(make(op, verb::head));
        }
        return;
      case verb::warm:
      case verb::abort:
        if (op.inflight == 0) { drop(op); }
        return;
    }
  }

  template <class value_t>
  void deliver(operation& op, value_t value)
  {
    std::get<exec::promise<value_t>>(op.done).set_value(std::move(value));
    drop(op);
  }

  void refuse(operation& op, std::exception_ptr const& error)
  {
    std::visit([&](auto& promise) { promise.set_exception(error); }, op.done);
    drop(op);
  }

  /// Nothing more is done here: every operation the worker has fails with @p error, wherever
  /// it was.
  void shut(std::exception_ptr const& error) noexcept
  {
    transport->shutdown();  // the kernel may still be writing the callers' memory: reap it first
    std::fill(running.begin(), running.end(), nullptr);
    free.resize(running.size());
    std::iota(free.begin(), free.end(), 0U);
    ready = ready_tail = nullptr;
    bulk = bulk_tail = nullptr;
    retries.clear();
    backlog          = 0;
    metadata_running = 0;
    spare            = nullptr;
    for (auto const& c : calls) {
      recycle(*c);
    }
    try {
      while (live != nullptr) {
        auto& op = *live;
        if (!op.told) {
          std::visit([&](auto& promise) { promise.set_exception(error); }, op.done);
        }
        drop(op);
      }
      if (!stopping) { return; }
      for (operation* op = nullptr; d._inbox.try_dequeue(op);) {
        if (op == nullptr || op == reinterpret_cast<operation*>(&d)) { continue; }
        std::visit([&](auto& promise) { promise.set_exception(error); }, op->done);
        delete op;
      }
    } catch (...) {  // NOLINT(bugprone-empty-catch): out of memory for the error itself
    }
  }

  rest_driver& d;
  rest::config const& cfg;
  rest::request_authorizer& signer;
  rest::detail::shared_services services;         ///< name resolution and the TLS setup
  std::optional<net::uring_transport> transport;  ///< the ring and the connections
  std::vector<call*> running;                     ///< the call on each connection, or null
  std::vector<std::uint32_t> free;                ///< connections without one, the last used last
  std::vector<std::unique_ptr<call>> calls;       ///< every call ever made
  call* spare{nullptr};                           ///< those not in use
  call* ready{nullptr};                           ///< those that wait for a connection, in order,
  call* ready_tail{nullptr};                      ///< and the last of them
  std::vector<call*> retries;                     ///< those that wait for their time: a heap
  std::vector<iovec> fed;                         ///< what a source gave for a part, on its way
  operation* live{nullptr};                       ///< every operation the worker has, newest first
  operation* bulk{nullptr};                       ///< operations with GETs or parts not started,
  operation* bulk_tail{nullptr};                  ///< oldest first, and the newest
  std::uint64_t backlog{0};                       ///< bytes of reads that no GET has yet
  std::size_t metadata_running{0};                ///< connections on short requests
  std::exception_ptr broken;                      ///< what took the worker out of service
  rest_driver_stats ctr;                          ///< counters, published to the driver
  clock_type::time_point published{};             ///< when they last were
  bool again{false};     ///< the feeder asked to be called on the next pass too
  bool poked{false};     ///< a poke has come off the queue since the feeder was last called
  bool stopping{false};  ///< the driver is being destroyed
};

// ---- the driver ---------------------------------------------------------------------------------

rest_driver::rest_driver(bool write, rest_options options)
  : _write(write), _options(std::move(options))
{
  if (_options.authorizer == nullptr) { throw std::invalid_argument("rest driver: no authorizer"); }
  _options.config.validate();
  _wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (_wake_fd < 0) {
    throw std::system_error(errno, std::generic_category(), "rest driver: eventfd");
  }
  try {
    _worker = std::thread([this] { worker_loop(); });
  } catch (...) {
    ::close(_wake_fd);
    throw;
  }
  _start.wait(1);
  if (_start.load() != 0) {
    _worker.join();
    ::close(_wake_fd);
    std::rethrow_exception(_failure);
  }
}

rest_driver::~rest_driver()
{
  while (!_inbox.enqueue(nullptr)) {  // out of memory: the worker frees some as it drains
    std::this_thread::yield();
  }
  wake();
  _worker.join();
  ::close(_wake_fd);
}

void rest_driver::on_reap(reap_hook hook) noexcept
{
  _hook.emplace(hook);
  _has_hook.store(true, std::memory_order_release);
}

void rest_driver::wake() noexcept
{
  // The worker raises the flag before it looks at the queue a last time and sleeps: either it
  // sees what was just queued, or this sees the flag.
  if (_asleep.exchange(false)) {
    std::uint64_t const one = 1;
    std::ignore             = ::write(_wake_fd, &one, sizeof(one));
  }
}

bool rest_driver::poke() noexcept
{
  if (!_inbox.enqueue(reinterpret_cast<operation*>(this))) { return false; }
  wake();
  return true;
}

void rest_driver::post(std::unique_ptr<operation> op)
{
  if (op->object == nullptr) { op->object = &op->named; }
  if (!_inbox.enqueue(op.get())) { throw std::bad_alloc(); }
  std::ignore = op.release();  // the worker's now
  wake();
}

void rest_driver::warm(std::string bucket)
{
  auto op          = std::make_unique<operation>(operation::kind::warm, exec::promise<void>{});
  op->named.bucket = std::move(bucket);
  post(std::move(op));
}

void rest_driver::worker_loop()
{
  _options.thread.apply(_write ? "cucs-rest-wr" : "cucs-rest-rd");
  std::optional<worker> engine;
  try {
    engine.emplace(*this);
  } catch (...) {
    _failure = std::current_exception();
  }
  _start.store(engine ? 0 : -1);
  _start.notify_one();
  if (engine) { engine->run(); }
}

// ---- the reader ---------------------------------------------------------------------------------

rest_driver_stats rest_driver::stats() const
{
  std::lock_guard const lock(_stats_lock);
  return _stats;
}

rest_reader::rest_reader(rest_options options) : rest_driver(false, std::move(options)) {}

exec::semi_future<std::span<segment>> rest_reader::enqueue(rest_read_request request)
{
  if (request.object == nullptr) { throw std::invalid_argument("rest_reader: no object"); }
  auto [op, result] = operation::make<std::span<segment>>(operation::kind::read);
  op->object        = request.object;
  op->segments      = request.segments;
  op->keep          = std::move(request.keep);
  post(std::move(op));
  return std::move(result);
}

exec::semi_future<rest_object> rest_reader::stat(std::string bucket, std::string key)
{
  auto [op, result] = operation::make<rest_object>(operation::kind::stat);
  op->named.bucket  = std::move(bucket);
  op->named.key     = std::move(key);
  post(std::move(op));
  return std::move(result);
}

exec::semi_future<rest_tail> rest_reader::tail(std::string bucket,
                                               std::string key,
                                               std::size_t bytes)
{
  auto [op, result] = operation::make<rest_tail>(operation::kind::tail);
  op->named.bucket  = std::move(bucket);
  op->named.key     = std::move(key);
  op->wanted        = bytes;
  if (bytes == 0) {  // nothing to ask for
    std::get<exec::promise<rest_tail>>(op->done).set_value(rest_tail{std::move(op->named), 0, {}});
  } else {
    post(std::move(op));
  }
  return std::move(result);
}

exec::semi_future<std::string> rest_reader::list(std::string bucket, std::string query)
{
  auto [op, result] = operation::make<std::string>(operation::kind::list);
  op->named.bucket  = std::move(bucket);
  op->named.key     = std::move(query);
  post(std::move(op));
  return std::move(result);
}

// ---- the writer ---------------------------------------------------------------------------------

rest_writer::rest_writer(rest_options options) : rest_driver(true, std::move(options)) {}

exec::semi_future<std::span<segment>> rest_writer::enqueue(rest_write_request request)
{
  if (request.object == nullptr) { throw std::invalid_argument("rest_writer: no object"); }
  auto [op, result] = operation::make<std::span<segment>>(operation::kind::write);
  if (request.source != nullptr && !request.segments.empty()) {
    throw std::invalid_argument("rest_writer: segments and a source");
  }
  op->source = request.source;
  op->bytes  = request.source != nullptr ? request.bytes : 0;
  for (auto const& s : request.segments) {
    if (s.offset != op->bytes) {
      throw std::invalid_argument("rest_writer: the segments are not the object's bytes in order");
    }
    op->bytes += s.size;
  }
  op->object     = request.object;
  op->written    = request.object;
  op->segments   = request.segments;
  op->create_new = request.create_new;
  post(std::move(op));
  return std::move(result);
}

exec::semi_future<void> rest_writer::remove(std::string bucket, std::string key)
{
  auto [op, result] = operation::make<void>(operation::kind::remove);
  op->named.bucket  = std::move(bucket);
  op->named.key     = std::move(key);
  post(std::move(op));
  return std::move(result);
}

}  // namespace cucascade::io::driver
