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
#include <cucascade/io/rest/authorizer.hpp>
#include <cucascade/io/rest/config.hpp>

#include <sys/uio.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

/**
 * @file rest_driver.hpp
 * @brief rest_reader and rest_writer: the connections to an object store (S3 over HTTP/1.1),
 *        one ring and one worker thread each.
 *
 * A driver has `depth()` connections, each running one request at a time, and keeps them busy.
 * Its worker starts a request on every free connection while there is something to send, and
 * sleeps in the ring only when nothing can start: one system call sends what a pass queued and
 * waits for the next answer.  A request goes on the connection used most recently, whose
 * congestion window is still open.  Requests are signed when they start, on the worker, and
 * again for every attempt.
 *
 * A request that fails for a reason that may pass (a refused or lost connection, a timeout,
 * 408, 429, 500, 502, 503, 504) is sent again after a pause that doubles each time, or the pause
 * the store asked for; its connection serves others meanwhile.  A connection that the store
 * closed while it was idle costs no attempt.  A transfer has no deadline, only a lowest speed.
 *
 * A worker whose ring fails, or that runs out of memory, is out of service: what it had fails
 * with that error, and so does what is queued from then on.
 *
 * The connections, TLS, name resolution, timeouts and retries are those of @c rest::config.  Of
 * its settings the drivers do not read those of the reactor pool (`fan_out`, `workers`,
 * `devices`, `metadata_connections`, `max_write_connections`, the thread placement ones: see
 * @ref thread_options), of the cache and footer paths, of staging (the device planner's) and
 * `wait_mode`, `single_issuer` and `defer_taskrun`: the worker is the ring's only user and
 * always waits in it.
 */

namespace cucascade::io::driver {

/// An object of the store: its `bucket` and `key`, and what the store says of it.
struct rest_object : rest::object_ref {
  /// Its size.  A read needs it: bytes from there on are not asked for.
  std::uint64_t size{0};
  /// Its ETag as the store sent it, quotes included.  With a strong one, a read is refused by
  /// the store, and fails with @c object_changed_error, when the object is no longer this one.
  std::string etag;
};

/// The segments to read from one object.
struct rest_read_request {
  /// The caller's, and alive until the future is ready.
  rest_object const* object{nullptr};
  /// The caller's, and alive until the future is ready.
  std::span<segment> segments;
  /// Held until nothing of the request is in flight: what keeps @c object alive, say.
  std::shared_ptr<void const> keep{};
};

/// Whether @p etag is a validator the store compares byte for byte, so that a read can be made
/// conditional on it: quoted, and not a weak one.
[[nodiscard]] bool strong_etag(std::string_view etag) noexcept;

/**
 * @brief Where the bytes of an object come from when they are not all in memory at once: the
 *        writer asks for them a part at a time.  Called on the writer's worker only.
 */
class rest_write_source {
 public:
  /**
   * @brief The memory of part @p part (from 1): bytes [@p offset, @p offset + @p size) of the
   *        object, appended to @p memory in order.
   *
   * False when the bytes are not there yet: the writer asks again whenever its worker passes
   * with a connection to spare (a reap hook that returns true, or a poke, gets a pass).  Memory
   * given stays as it is until `landed(part)`, or until the write's future is ready.  The write
   * fails with what this throws.
   */
  [[nodiscard]] virtual bool take(unsigned part,
                                  std::uint64_t offset,
                                  std::uint64_t size,
                                  std::vector<iovec>& memory) = 0;

  /// The store has part @p part of an upload in parts: its memory is the source's again.  An
  /// object that went in one PUT has none: its future tells.
  virtual void landed(unsigned part) noexcept = 0;

 protected:
  ~rest_write_source() = default;
};

/// The segments one object is made of.
struct rest_write_request {
  /// The object to write (`bucket` and `key`); its `size` and `etag` are set to those of the
  /// object written.  The caller's, and alive until the future is ready.
  rest_object* object{nullptr};
  /// The object's bytes: in order, the first at offset 0, each where the one before ends.  The
  /// caller's, and alive until the future is ready.
  std::span<segment> segments;
  /// Fail with @c std::errc::file_exists when the key is taken, instead of replacing it.
  bool create_new{false};
  /// When set, the object's bytes come from it, `bytes` of them, as the upload goes on, and
  /// `segments` is empty: the future then yields no segments.  The caller's, and alive until
  /// the future is ready.
  rest_write_source* source{nullptr};
  std::uint64_t bytes{0};
};

/// The end of an object, see @c rest_reader::tail.
struct rest_tail {
  rest_object object;       ///< with its size and ETag
  std::uint64_t offset{0};  ///< where `bytes` start in the object
  /// Empty when the store did not answer with the range (an empty object, or a store without
  /// suffix ranges): `object` then has neither size nor ETag, and @c stat tells.
  std::vector<char> bytes;
};

/// Counters of a driver since it was made (see @c rest_driver::stats).
struct rest_driver_stats {
  std::uint64_t gets{0};              ///< GETs of ranges answered in full
  std::uint64_t get_bytes{0};         ///< and their bytes
  std::uint64_t get_ns{0};            ///< and the time each took, from its start on a connection
  std::uint64_t puts{0};              ///< PUTs and multipart parts the store took
  std::uint64_t put_bytes{0};         ///< and their bytes
  std::uint64_t put_ns{0};            ///< and the time each took, from its start on a connection
  std::uint64_t zerocopy_sends{0};    ///< sends without a copy (`config.send_zerocopy`)
  std::uint64_t zerocopy_copied{0};   ///< of which the kernel copied after all
  std::uint64_t zerocopy_refused{0};  ///< refused for RLIMIT_MEMLOCK, and copied instead
  std::uint64_t attempts{0};          ///< requests sent, retries included
  std::uint64_t retries{0};           ///< attempts that failed for a reason that may pass
  std::uint64_t throttled{0};         ///< of which the store asked to slow down (429, 503)
  std::uint64_t connects{0};          ///< TCP connections opened
  std::uint64_t ktls_sessions{0};
  std::uint64_t userspace_tls_sessions{0};
  std::uint64_t mtu_rejects{0};  ///< connections refused for a small MTU (`config.min_mtu`)
  /// connections kept below `config.min_mtu` after `config.mtu_reject_max_attempts` refusals
  std::uint64_t mtu_fallbacks{0};
  std::uint64_t mss_min{0};  ///< smallest and largest MSS seen; 0 = none
  std::uint64_t mss_max{0};
  std::uint64_t timeouts{0};  ///< exchanges that timed out or stalled
  std::uint64_t errors{0};    ///< exchanges that failed in the transport
};

struct rest_options {
  /// Who signs the requests.  Required.
  std::shared_ptr<rest::request_authorizer> authorizer;
  /// The connections (`max_connections` of them), TLS, timeouts and retries.
  rest::config config{};
  /// Local addresses the connections leave from (a NIC of the worker's NUMA node).  Empty
  /// leaves the choice to the system's routing.
  std::string source_ipv4{};
  std::string source_ipv6{};
  /// How the worker thread runs.
  thread_options thread{};
};

class rest_driver {
 public:
  /// Stops the worker.  What is still queued or in flight fails with
  /// @c std::errc::operation_canceled.
  ~rest_driver();

  rest_driver(rest_driver const&)            = delete;
  rest_driver& operator=(rest_driver const&) = delete;

  /// Install the free-slot callback (see @ref reap_hook; a slot is a connection), once.
  /// @p hook must outlive the driver.
  void on_reap(reap_hook hook) noexcept;

  /// Have the worker call the reap hook, waking it if it sleeps.  Any thread.  False when the
  /// queue could not grow to take the wake-up (out of memory): try again.
  [[nodiscard]] bool poke() noexcept;

  /// Connections: requests in flight at once.
  [[nodiscard]] std::size_t depth() const noexcept { return _options.config.max_connections; }

  /// The counters as the worker last published them (about every 100 ms, and when it stops).
  /// Any thread.
  [[nodiscard]] rest_driver_stats stats() const;

  /**
   * @brief Connect the idle connections to the store of @p bucket, so that the requests to come
   *        find them open (TCP, TLS and one answered request each).  Never blocks; any thread.
   *
   * Best effort: a connection that does not open is opened by the request that needs it.
   */
  void warm(std::string bucket);

 protected:
  struct operation;

  /// @throws std::invalid_argument for no authorizer or a config that does not validate,
  ///         std::system_error when the ring or the wake-up descriptor cannot be made
  rest_driver(bool write, rest_options options);

  /// Hand @p op to the worker.  @throws std::bad_alloc
  void post(std::unique_ptr<operation> op);

 private:
  struct worker;

  void worker_loop();
  void wake() noexcept;

  bool const _write;
  rest_options const _options;
  /// Null is the destructor's signal, the driver's own address a poke.
  concurrent_queue<operation*> _inbox;
  int _wake_fd{-1};                  ///< readable when something arrived for a sleeping worker
  std::atomic<bool> _asleep{false};  ///< the worker sleeps, or is about to
  std::optional<reap_hook> _hook;
  std::atomic<bool> _has_hook{false};
  std::atomic<int> _start{1};  ///< 1 while the worker sets up, then 0, or -1 with `_failure`
  std::exception_ptr _failure;
  mutable std::mutex _stats_lock;
  rest_driver_stats _stats;  ///< under `_stats_lock`, written by the worker
  std::thread _worker;
};

/**
 * @brief Reads of objects into memory: ranged GETs.
 *
 * One GET moves bytes that follow each other in the object, into as many segments as they span.
 * A longer run is cut, so that every free connection carries a share of what is queued: into
 * GETs of `config.max_segment_bytes` at most, and of `config.min_segment_bytes` at least while
 * connections are to spare.  Every GET names its range and is checked against it; with a strong
 * ETag it is conditional on the object being the same.
 */
class rest_reader final : public rest_driver {
 public:
  explicit rest_reader(rest_options options);

  /**
   * @brief Queue @p request.  Never blocks; any thread.
   *
   * The future yields @c request.segments with each @c size set to the bytes moved: less than
   * asked only where a segment passes the end of the object.  It fails with the error of the
   * first GET that failed for good, once nothing of the request is in flight; its other GETs
   * are cut short.
   */
  [[nodiscard]] exec::semi_future<std::span<segment>> enqueue(rest_read_request request);

  /// The size and ETag of an object (HEAD).  Never blocks; any thread.
  [[nodiscard]] exec::semi_future<rest_object> stat(std::string bucket, std::string key);

  /// The last @p bytes of an object (all of a shorter one) with its size and ETag, in one
  /// request: what opens a file that ends in a footer.  Never blocks; any thread.
  [[nodiscard]] exec::semi_future<rest_tail> tail(std::string bucket,
                                                  std::string key,
                                                  std::size_t bytes);

  /// One page of ListObjectsV2: the answer's XML.  @p query is the canonical query
  /// (`list-type=2&...`, keys in order, values encoded).  Never blocks; any thread.
  [[nodiscard]] exec::semi_future<std::string> list(std::string bucket, std::string query);
};

/**
 * @brief Writes of objects from memory: PUT, and multipart uploads.
 *
 * An object of `config.write_split_bytes` at most goes in one PUT.  A larger one is a multipart
 * upload whose parts go side by side on the free connections; the upload is committed when the
 * last part is in, and aborted when the write fails.  The bytes are sent from the caller's
 * segments, never copied.
 */
class rest_writer final : public rest_driver {
 public:
  explicit rest_writer(rest_options options);

  /**
   * @brief Queue the write of an object.  Never blocks; any thread.
   *
   * The future is ready once the store has committed the object, and yields
   * @c request.segments.  It fails with the @c std::system_error of the request that failed for
   * good; a commit whose answer was lost and that cannot be told from another writer's fails
   * with "outcome unknown".
   *
   * @throws std::invalid_argument when the segments are not the object's bytes in order, or
   *         come with a source
   */
  [[nodiscard]] exec::semi_future<std::span<segment>> enqueue(rest_write_request request);

  /// Delete an object; one that is already gone counts as deleted.  Never blocks; any thread.
  [[nodiscard]] exec::semi_future<void> remove(std::string bucket, std::string key);
};

}  // namespace cucascade::io::driver
