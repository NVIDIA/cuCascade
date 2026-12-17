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

// rest_reader and rest_writer against an S3 store on the loopback.  The store serves one
// patterned object under any key, keeps what is written to it, and fails where a test tells it.

#include "io/driver/driver_test_utils.hpp"
#include "io/driver/rest_test_utils.hpp"

#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/io_errors.hpp>

#include <arpa/inet.h>
#include <catch2/catch_all.hpp>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::driver;
using namespace cucascade::test::driver;
using namespace std::chrono_literals;
using cucascade::test::key_response_script;
using cucascade::test::range_fault_policy;
using cucascade::test::range_response_control;
using cucascade::test::s3_write_policy;
using cucascade::test::scripted_response;
using cucascade::test::write_fault;
using cucascade::test::write_kind;

constexpr std::size_t kib = 1UL << 10;
constexpr std::size_t mib = 1UL << 20;

/// One read of @p size at @p offset of @p object into memory of its own.
struct host_read {
  host_read(rest_object const& of, std::size_t offset, std::size_t size)
    : object(&of), bytes(size, 0xEE), segments{segment{offset, size, bytes.data()}}
  {
  }

  [[nodiscard]] auto start(rest_reader& reader) { return reader.enqueue({object, segments}); }

  /// True when the memory holds what the store has at the segment's offset.
  [[nodiscard]] bool holds() const
  {
    return holds_file_bytes(bytes.data(), segments[0].offset, segments[0].size);
  }

  rest_object const* object;
  std::vector<std::uint8_t> bytes;
  std::array<segment, 1> segments;
};

/// What the store answers a GET with, when not the bytes asked for.
[[nodiscard]] scripted_response answer_of(int status)
{
  scripted_response answer;
  answer.status = status;
  return answer;
}

/// A fault of the store's write side: @p what, for @p count requests of @p kind from the
/// @p nth on (counted among those for @p part when one is named).
[[nodiscard]] write_fault fault_of(write_kind kind,
                                   write_fault::action what,
                                   std::size_t nth              = 0,
                                   std::size_t count            = 1,
                                   std::optional<unsigned> part = std::nullopt)
{
  write_fault fault;
  fault.kind        = kind;
  fault.what        = what;
  fault.nth         = nth;
  fault.count       = count;
  fault.part_number = part;
  return fault;
}

/// The store answers with @p status and the S3 error @p code.
[[nodiscard]] write_fault refusal_of(write_kind kind,
                                     int status,
                                     std::string code,
                                     std::size_t nth              = 0,
                                     std::size_t count            = 1,
                                     std::optional<unsigned> part = std::nullopt)
{
  auto fault   = fault_of(kind, write_fault::action::status, nth, count, part);
  fault.status = status;
  fault.code   = std::move(code);
  return fault;
}

/// What a failed future says, or nothing when it did not fail with a system_error.
template <class future_t>
[[nodiscard]] std::optional<std::system_error> failure_of(future_t&& future)
{
  try {
    static_cast<void>(std::forward<future_t>(future).get(patience));
  } catch (std::system_error const& e) {
    return e;
  }
  return std::nullopt;
}

[[nodiscard]] bool says(std::system_error const& error, std::string_view words)
{
  return std::string_view{error.what()}.find(words) != std::string_view::npos;
}

/// An object in pieces of memory that follow each other: what a write is made of.
struct host_object {
  host_object(std::size_t bytes, std::size_t pieces) : content(bytes)
  {
    for (std::size_t i = 0; i < bytes; ++i) {
      content[i] = static_cast<std::uint8_t>(~file_byte(i));
    }
    auto const piece = (bytes + pieces - 1) / pieces;
    for (std::size_t at = 0; at < bytes; at += piece) {
      segments.push_back({at, std::min(piece, bytes - at), content.data() + at});
    }
  }

  std::vector<std::uint8_t> content;
  std::vector<segment> segments;
};

/// A raw keep-alive server that answers the first request of a connection with 16 bytes at
/// `bytes 0-15/16`, then reads the second and closes without an answer: what a store does to a
/// connection it gave up on while the client still pools it.
class forgetful_server {
 public:
  forgetful_server()
  {
    _listener = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(_listener >= 0);
    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    REQUIRE(::bind(_listener, reinterpret_cast<sockaddr*>(&address), sizeof address) == 0);
    REQUIRE(::listen(_listener, 16) == 0);
    socklen_t length = sizeof address;
    REQUIRE(::getsockname(_listener, reinterpret_cast<sockaddr*>(&address), &length) == 0);
    _port   = ntohs(address.sin_port);
    _thread = std::thread([this] { accept_loop(); });
  }

  ~forgetful_server()
  {
    ::shutdown(_listener, SHUT_RDWR);
    _thread.join();
    {
      std::scoped_lock lock(_mutex);
      for (int const connection : _open) {
        ::shutdown(connection, SHUT_RDWR);
      }
    }
    for (auto& serving : _serving) {
      serving.join();
    }
    ::close(_listener);
  }

  forgetful_server(forgetful_server const&)            = delete;
  forgetful_server& operator=(forgetful_server const&) = delete;

  [[nodiscard]] std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(_port); }
  [[nodiscard]] std::size_t connections() const noexcept { return _accepted.load(); }
  [[nodiscard]] std::size_t answered() const noexcept { return _answered.load(); }

 private:
  void accept_loop()
  {
    for (;;) {
      int const connection = ::accept4(_listener, nullptr, nullptr, SOCK_CLOEXEC);
      if (connection < 0) {
        if (errno == EINTR) { continue; }
        return;
      }
      ++_accepted;
      std::scoped_lock lock(_mutex);
      _open.push_back(connection);
      _serving.emplace_back([this, connection] { serve(connection); });
    }
  }

  void serve(int connection)
  {
    static constexpr std::string_view answer =
      "HTTP/1.1 206 Partial Content\r\nContent-Length: 16\r\n"
      "Content-Range: bytes 0-15/16\r\n\r\n0123456789abcdef";
    std::string pending;
    std::array<char, 4096> buffer{};
    for (std::size_t served = 0; served < 2; ++served) {
      while (pending.find("\r\n\r\n") == std::string::npos) {
        auto const got = ::recv(connection, buffer.data(), buffer.size(), 0);
        if (got < 0 && errno == EINTR) { continue; }
        if (got <= 0) {
          ::close(connection);
          return;
        }
        pending.append(buffer.data(), static_cast<std::size_t>(got));
      }
      pending.erase(0, pending.find("\r\n\r\n") + 4);
      if (served == 1) { break; }  // the second request gets no answer
      for (std::size_t sent = 0; sent < answer.size();) {
        auto const wrote =
          ::send(connection, answer.data() + sent, answer.size() - sent, MSG_NOSIGNAL);
        if (wrote <= 0) {
          ::close(connection);
          return;
        }
        sent += static_cast<std::size_t>(wrote);
      }
      ++_answered;
    }
    ::close(connection);
  }

  int _listener{-1};
  std::uint16_t _port{0};
  std::thread _thread;
  std::mutex _mutex;
  std::vector<int> _open;
  std::vector<std::thread> _serving;
  std::atomic<std::size_t> _accepted{0};
  std::atomic<std::size_t> _answered{0};
};

}  // namespace

// ---- the reader ---------------------------------------------------------------------------------

TEST_CASE("rest_reader reads every segment where the request says", "[io][driver][rest]")
{
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store));
  auto const object = object_of("data.bin", object_size);

  std::vector<std::pair<std::size_t, std::size_t>> const ranges{
    {0, 4096}, {4097, 1000}, {512 * kib, 200000}, {object_size - 10, 10}, {12345, 0}};
  std::vector<std::vector<std::uint8_t>> buffers;
  std::vector<segment> segments;
  for (auto const& [offset, size] : ranges) {
    buffers.emplace_back(size);
    segments.push_back({offset, size, buffers.back().data()});
  }

  auto const done = reader.enqueue({&object, segments}).get(patience);

  REQUIRE(done.data() == segments.data());
  REQUIRE(done.size() == segments.size());
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    CHECK(segments[i].size == ranges[i].second);
    CHECK(holds_file_bytes(buffers[i].data(), ranges[i].first, ranges[i].second));
  }
  CHECK(reader.depth() == 4);
}

TEST_CASE("a reader counts the GETs it made and the bytes they moved", "[io][driver][rest]")
{
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store));
  auto const object = object_of("counted.bin", object_size);
  CHECK(reader.stats().gets == 0);

  std::vector<std::uint8_t> buffer(300000);
  std::vector<segment> segments{{1000, buffer.size(), buffer.data()}};
  std::ignore = reader.enqueue({&object, segments}).get(patience);

  // The worker publishes its counters as it goes idle.
  auto const deadline = std::chrono::steady_clock::now() + patience;
  auto stats          = reader.stats();
  while (stats.get_bytes < buffer.size() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
    stats = reader.stats();
  }
  CHECK(stats.get_bytes == buffer.size());
  CHECK(stats.gets == static_cast<std::uint64_t>(store.get_count()));
  CHECK(stats.attempts >= stats.gets);
  CHECK(stats.retries == 0);
  CHECK(stats.get_ns > 0);
}

TEST_CASE("a read that passes the end of the object reports the bytes it got", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 10000;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store));
  auto const object = object_of("short.bin", object_size);

  std::vector<std::uint8_t> across(4096, 0xEE);
  std::vector<std::uint8_t> beyond(4096, 0xEE);
  std::array<segment, 2> segments{
    segment{object_size - 100, across.size(), across.data()},
    segment{object_size + 100, beyond.size(), beyond.data()},
  };

  std::ignore = reader.enqueue({&object, segments}).get(patience);

  CHECK(segments[0].size == 100);
  CHECK(holds_file_bytes(across.data(), object_size - 100, 100));
  CHECK(across[100] == 0xEE);
  CHECK(segments[1].size == 0);
  CHECK(beyond[0] == 0xEE);
  // Only what the object has was asked for.
  auto const gets = store.get_requests();
  REQUIRE(gets.size() == 1);
  CHECK(gets[0].ranges == std::vector<std::string>{"bytes=9900-9999"});

  // And nothing at all when no segment has bytes in the object.
  std::array<segment, 1> nothing{segment{object_size, 10, beyond.data()}};
  std::ignore = reader.enqueue({&object, nothing}).get(patience);
  CHECK(nothing[0].size == 0);
  CHECK(store.get_count() == 1);
}

TEST_CASE("segments that follow each other in the object come in one GET", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 300 * kib;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store));
  auto const object = object_of("columns.bin", object_size);

  // Three pieces of memory for bytes 1000..30999, and one for bytes that do not follow them.
  std::array<std::vector<std::uint8_t>, 4> buffers{std::vector<std::uint8_t>(10000),
                                                   std::vector<std::uint8_t>(5000),
                                                   std::vector<std::uint8_t>(15000),
                                                   std::vector<std::uint8_t>(2000)};
  std::array<segment, 4> segments{segment{1000, 10000, buffers[0].data()},
                                  segment{11000, 5000, buffers[1].data()},
                                  segment{16000, 15000, buffers[2].data()},
                                  segment{100000, 2000, buffers[3].data()}};

  std::ignore = reader.enqueue({&object, segments}).get(patience);

  for (std::size_t i = 0; i < segments.size(); ++i) {
    CHECK(holds_file_bytes(buffers[i].data(), segments[i].offset, segments[i].size));
  }
  std::vector<std::string> asked;
  for (auto const& get : store.get_requests()) {
    asked.insert(asked.end(), get.ranges.begin(), get.ranges.end());
  }
  std::sort(asked.begin(), asked.end());
  CHECK(asked == std::vector<std::string>{"bytes=1000-30999", "bytes=100000-101999"});
}

TEST_CASE("a long read is cut across the connections", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 2 * mib;
  // The store answers no GET until four are with it: four connections carry the read at once.
  range_fault_policy fault;
  fault.get_response_barrier = 4;
  object_store store(patterned(object_size), fault);
  rest_reader reader(options_for(store, 4));
  auto const object = object_of("long.bin", object_size);

  host_read read(object, 0, object_size);
  std::ignore = read.start(reader).get(patience);

  CHECK(read.segments[0].size == object_size);
  CHECK(read.holds());
  // The first four are of the largest size a GET may have, 256 KiB.  The rest is cut for the
  // connections that are free when its turn comes: no GET above that size, none below 64 KiB.
  CHECK(store.get_count() >= 8);
  CHECK(store.get_count() <= 20);
  CHECK(store.peak_active_gets() == 4);
  CHECK(store.accepted_connection_count() == 4);
}

TEST_CASE("connections to spare do not make GETs shorter than the least size", "[io][driver][rest]")
{
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store, 8));
  auto const object = object_of("small.bin", object_size);

  // 200 KiB with eight connections to spare, and 64 KiB the least a GET is cut to.
  host_read read(object, 5000, 200 * kib);
  std::ignore = read.start(reader).get(patience);
  CHECK(read.holds());
  CHECK(store.get_count() == 3);

  // What is shorter than that goes in one.
  host_read small(object, 700000, 50 * kib);
  std::ignore = small.start(reader).get(patience);
  CHECK(small.holds());
  CHECK(store.get_count() == 4);
}

TEST_CASE("a read names the object's ETag, and fails when the object is another",
          "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.successful_get_etag = "\"v2\"";
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["refused.bin"].gets.push_back(answer_of(412));
  object_store store(patterned(object_size), fault, {}, scripts);
  rest_reader reader(options_for(store));

  SECTION("the same object")
  {
    auto const object = object_of("same.bin", object_size, "\"v2\"");
    host_read read(object, 100, 5000);
    std::ignore = read.start(reader).get(patience);
    CHECK(read.holds());
    auto const gets = store.get_requests();
    REQUIRE(gets.size() == 1);
    CHECK(gets[0].if_match == std::vector<std::string>{"\"v2\""});
  }
  SECTION("an answer with another ETag")
  {
    auto const object = object_of("other.bin", object_size, "\"v1\"");
    host_read read(object, 100, 5000);
    auto future = read.start(reader);
    try {
      std::ignore = std::move(future).get(patience);
      FAIL("the read of a changed object succeeded");
    } catch (cucascade::io::object_changed_error const& changed) {
      CHECK(changed.object_path() == "bucket/other.bin");
      CHECK(changed.expected_tag() == "\"v1\"");
      CHECK(changed.observed_tag() == "\"v2\"");
    }
    CHECK(store.get_count() == 1);  // not sent again
  }
  SECTION("a store that refuses the condition")
  {
    auto const object = object_of("refused.bin", object_size, "\"v1\"");
    host_read read(object, 100, 5000);
    CHECK_THROWS_AS(read.start(reader).get(patience), cucascade::io::object_changed_error);
    CHECK(store.get_count() == 1);
  }
  SECTION("a weak ETag is no condition")
  {
    auto const object = object_of("weak.bin", object_size, "W/\"v1\"");
    host_read read(object, 100, 5000);
    std::ignore = read.start(reader).get(patience);
    CHECK(read.holds());
    auto const gets = store.get_requests();
    REQUIRE(gets.size() == 1);
    CHECK(gets[0].if_match.empty());
  }
}

TEST_CASE("a GET that fails for a reason that may pass is sent again", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.fail_first_gets = 3;
  fault.fail_status     = 503;
  object_store store(patterned(object_size), fault);
  auto const options = options_for(store, 1);
  rest_reader reader(options);
  auto const object = object_of("busy.bin", object_size);

  host_read read(object, 0, 20000);
  std::ignore = read.start(reader).get(patience);

  CHECK(read.holds());
  CHECK(store.get_count() == 4);
  CHECK(signer_of(options).calls() == 4);  // every attempt is signed anew
  CHECK(store.accepted_connection_count() == 1);
}

TEST_CASE("a read fails once its attempts are used up", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.fail_all_gets = true;
  fault.fail_status   = 503;
  object_store store(patterned(object_size), fault);
  auto options                      = options_for(store, 1);
  options.config.max_retry_attempts = 3;
  rest_reader reader(options);
  auto const object = object_of("down.bin", object_size);

  host_read read(object, 0, 20000);
  auto const error = failure_of(read.start(reader));

  REQUIRE(error);
  CHECK(says(*error, "exhausted retries"));
  CHECK(says(*error, "HTTP 503"));
  CHECK(says(*error, "bucket/down.bin"));
  CHECK(store.get_count() == 3);
}

TEST_CASE("a status that cannot pass fails the read at once", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.fail_all_gets = true;
  fault.fail_status   = 404;
  object_store store(patterned(object_size), fault);
  rest_reader reader(options_for(store, 1));
  auto const object = object_of("gone.bin", object_size);

  host_read read(object, 0, 20000);
  auto const error = failure_of(read.start(reader));

  REQUIRE(error);
  CHECK(says(*error, "HTTP 404"));
  CHECK(store.get_count() == 1);
}

TEST_CASE("a 403 is answered with a new signature, a few times", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.fail_status = 403;
  SECTION("and the read goes through when the store then accepts it")
  {
    fault.fail_first_gets = 2;
    object_store store(patterned(object_size), fault);
    auto const options = options_for(store, 1);
    rest_reader reader(options);
    auto const object = object_of("expired.bin", object_size);
    host_read read(object, 0, 20000);
    std::ignore = read.start(reader).get(patience);
    CHECK(read.holds());
    CHECK(signer_of(options).calls() == 3);
  }
  SECTION("and fails when the store never does")
  {
    fault.fail_all_gets = true;
    object_store store(patterned(object_size), fault);
    rest_reader reader(options_for(store, 1));
    auto const object = object_of("forbidden.bin", object_size);
    host_read read(object, 0, 20000);
    auto const error = failure_of(read.start(reader));
    REQUIRE(error);
    CHECK(says(*error, "HTTP 403"));
    CHECK(store.get_count() == 3);  // max_auth_retry_attempts
  }
}

TEST_CASE("a request that cannot be signed fails, and the driver goes on", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  object_store store(patterned(object_size));
  auto const options = options_for(store, 2);
  rest_reader reader(options);
  auto const object = object_of("unsigned.bin", object_size);

  signer_of(options).refuse();
  host_read refused(object, 0, 20000);
  CHECK_THROWS_AS(refused.start(reader).get(patience), cucascade::io::credential_error);
  CHECK(store.get_count() == 0);

  signer_of(options).refuse(false);
  host_read read(object, 0, 20000);
  std::ignore = read.start(reader).get(patience);
  CHECK(read.holds());
}

TEST_CASE("a store that ignores the range fails the read of a part", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.ignore_range_with_200 = true;
  object_store store(patterned(object_size), fault);
  rest_reader reader(options_for(store, 1));
  auto const object = object_of("whole.bin", object_size);

  host_read part(object, 100, 5000);
  auto const error = failure_of(part.start(reader));
  REQUIRE(error);
  CHECK(says(*error, "ignored the range"));
  CHECK(std::all_of(part.bytes.begin(), part.bytes.end(), [](auto b) { return b == 0xEE; }));

  // All of the object is what such an answer holds.
  host_read all(object, 0, object_size);
  std::ignore = all.start(reader).get(patience);
  CHECK(all.holds());
}

TEST_CASE("an answer that is not the range asked for fails the read", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  range_fault_policy fault;
  fault.content_range = "bytes 0-4999/102400";  // the right count, of other bytes
  object_store store(patterned(object_size), fault);
  rest_reader reader(options_for(store, 1));
  auto const object = object_of("shifted.bin", object_size);

  host_read read(object, 100, 5000);
  auto const error = failure_of(read.start(reader));
  REQUIRE(error);
  CHECK(says(*error, "not the range asked for"));
  CHECK(store.get_count() == 1);
}

TEST_CASE("a GET cut short is sent again", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 200 * kib;
  std::unordered_map<std::string, key_response_script> scripts;
  cucascade::test::response_body_policy cut;
  cut.drop_after_bytes = 10000;
  scripts["cut.bin"].gets.push_back(scripted_response{});
  scripts["cut.bin"].gets.back().body = cut;
  scripts["cut.bin"].gets.push_back(scripted_response{});
  object_store store(patterned(object_size), {}, {}, scripts);
  rest_reader reader(options_for(store, 1));
  auto const object = object_of("cut.bin", object_size);

  host_read read(object, 1000, 60000);
  std::ignore = read.start(reader).get(patience);

  CHECK(read.holds());
  CHECK(store.get_count() == 2);
  CHECK(store.accepted_connection_count() == 2);
}

TEST_CASE("a connection the store closed while it was idle costs no attempt", "[io][driver][rest]")
{
  forgetful_server server;
  rest_options options;
  options.authorizer                = std::make_shared<store_authorizer>(server.endpoint());
  options.config.max_connections    = 1;
  options.config.max_retry_attempts = 1;  // no attempt to spare
  rest_reader reader(options);
  auto const object = object_of("pooled.bin", 16);

  for (int round = 0; round < 3; ++round) {
    std::array<char, 16> bytes{};
    std::array<segment, 1> segments{segment{0, bytes.size(), bytes.data()}};
    std::ignore = reader.enqueue({&object, segments}).get(patience);
    CHECK(std::string_view{bytes.data(), bytes.size()} == "0123456789abcdef");
  }
  // The second and third read each found the pooled connection dead, and took a new one.  The
  // server counts an answer once it is sent, which the reader may be ahead of.
  CHECK(eventually([&] { return server.answered() == 3; }));
  CHECK(server.connections() == 3);
}

TEST_CASE("a read that fails cuts its other GETs short and leaves other reads alone",
          "[io][driver][rest]")
{
  constexpr std::size_t object_size = 2 * mib;
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["bad.bin"].gets.push_back(scripted_response{});
  scripts["bad.bin"].gets.push_back(answer_of(404));
  object_store store(patterned(object_size), {}, {}, scripts);
  rest_reader reader(options_for(store, 4));
  auto const bad  = object_of("bad.bin", object_size);
  auto const good = object_of("good.bin", object_size);

  host_read doomed(bad, 0, object_size);
  host_read fine(good, 1234, 300 * kib);
  auto first  = doomed.start(reader);
  auto second = fine.start(reader);

  auto const error = failure_of(std::move(first));
  REQUIRE(error);
  CHECK(says(*error, "HTTP 404"));
  std::ignore = std::move(second).get(patience);
  CHECK(fine.holds());
  CHECK(store.get_count("bad.bin") < 8);  // the GETs behind the failure were never sent

  host_read after(good, 0, 100 * kib);
  std::ignore = after.start(reader).get(patience);
  CHECK(after.holds());
}

TEST_CASE("stat, tail and list ask the store about objects", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100000;
  range_fault_policy fault;
  fault.successful_get_etag = "\"tail-tag\"";
  s3_write_policy write;
  object_store store(
    patterned(object_size), fault, {{"first.parquet", 10}, {"second.parquet", 20}}, {}, write);
  auto const stored_etag = store.put_stored_object("stored.bin", patterned(4321));
  rest_reader reader(options_for(store, 2));

  SECTION("stat")
  {
    auto const object = reader.stat("bucket", "stored.bin").get(patience);
    CHECK(object.bucket == "bucket");
    CHECK(object.key == "stored.bin");
    CHECK(object.size == 4321);
    CHECK(object.etag == stored_etag);
    CHECK(store.head_count() == 1);
  }
  SECTION("the tail of an object, with its size and ETag")
  {
    auto const tail = reader.tail("bucket", "footer.bin", 1000).get(patience);
    CHECK(tail.object.size == object_size);
    CHECK(tail.object.etag == "\"tail-tag\"");
    CHECK(tail.offset == object_size - 1000);
    REQUIRE(tail.bytes.size() == 1000);
    CHECK(holds_file_bytes(
      reinterpret_cast<std::uint8_t const*>(tail.bytes.data()), object_size - 1000, 1000));
    CHECK(store.get_count() == 1);
    CHECK(store.head_count() == 0);
  }
  SECTION("the tail of an object shorter than asked is all of it")
  {
    auto const tail = reader.tail("bucket", "stored.bin", 100000).get(patience);
    CHECK(tail.object.size == 4321);
    CHECK(tail.offset == 0);
    REQUIRE(tail.bytes.size() == 4321);
    CHECK(holds_file_bytes(reinterpret_cast<std::uint8_t const*>(tail.bytes.data()), 0, 4321));
  }
  SECTION("a tail of nothing asks nothing")
  {
    auto const tail = reader.tail("bucket", "footer.bin", 0).get(patience);
    CHECK(tail.bytes.empty());
    CHECK(tail.object.key == "footer.bin");
    CHECK(store.get_count() == 0);
  }
  SECTION("a page of a listing")
  {
    auto const page = reader.list("bucket", "list-type=2&prefix=").get(patience);
    CHECK(page.find("<Key>first.parquet</Key>") != std::string::npos);
    CHECK(page.find("<Key>second.parquet</Key>") != std::string::npos);
    CHECK(page.find("<Key>stored.bin</Key>") != std::string::npos);
    CHECK(store.list_count() == 1);
  }
}

TEST_CASE("stat of an object that is not there fails", "[io][driver][rest]")
{
  s3_write_policy write;
  write.missing_key_404 = true;
  object_store store(patterned(100), {}, {}, {}, write);
  rest_reader reader(options_for(store, 1));

  auto const error = failure_of(reader.stat("bucket", "nothing.bin"));
  REQUIRE(error);
  CHECK(says(*error, "HTTP 404"));
  CHECK(store.head_count() == 1);

  // A tail tells the same.
  auto const tail_error = failure_of(reader.tail("bucket", "nothing.bin", 100));
  REQUIRE(tail_error);
  CHECK(says(*tail_error, "HTTP 404"));
}

TEST_CASE("warm opens the idle connections, and reads then use them", "[io][driver][rest]")
{
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store, 4));

  reader.warm("bucket");
  REQUIRE(eventually([&] { return store.list_count() == 4; }));
  CHECK(store.accepted_connection_count() == 4);
  reader.warm("bucket");  // all are open: nothing to do
  std::this_thread::sleep_for(50ms);
  CHECK(store.list_count() == 4);

  auto const object = object_of("warm.bin", object_size);
  host_read read(object, 0, object_size);
  std::ignore = read.start(reader).get(patience);
  CHECK(read.holds());
  CHECK(store.accepted_connection_count() == 4);
}

TEST_CASE("the reap hook is told how many connections are free", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  auto const control                = std::make_shared<range_response_control>();
  cucascade::test::response_release_guard const release{control};
  range_fault_policy fault;
  fault.body.hold_after_bytes = 1000;  // every GET stays with the store until released
  fault.body.control          = control;
  object_store store(patterned(object_size), fault);

  std::mutex mutex;
  std::vector<std::size_t> reports;
  auto hook = [&](std::size_t free_slots) {
    std::scoped_lock lock(mutex);
    reports.push_back(free_slots);
    return false;
  };
  auto const reported = [&] {
    std::scoped_lock lock(mutex);
    return reports;
  };
  auto const object = object_of("held.bin", object_size);
  host_read first(object, 0, 5000);
  host_read second(object, 50000, 5000);
  rest_reader reader(options_for(store, 2));
  reader.on_reap(hook);

  auto a = first.start(reader);  // started: one connection left
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1}; }));
  auto b = second.start(reader);  // started: none left
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0}; }));
  REQUIRE(control->wait_for_holds(2, 10s));
  REQUIRE(reader.poke());  // nothing changed, and the hook is called all the same
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0, 0}; }));

  control->release_all();
  std::ignore = std::move(a).get(patience);
  std::ignore = std::move(b).get(patience);
  CHECK(first.holds());
  CHECK(second.holds());
  REQUIRE(eventually([&] { return !reported().empty() && reported().back() == 2; }));
  auto const before = reported().size();
  std::this_thread::sleep_for(50ms);  // and not again: the worker is asleep
  CHECK(reported().size() == before);
}

TEST_CASE("a REST hook that asks for it is called on every pass until it stops asking",
          "[io][driver][rest]")
{
  object_store store(patterned(100));
  std::atomic<std::size_t> calls{0};
  std::atomic<std::size_t> wanted{0};
  auto hook = [&](std::size_t) { return ++calls < wanted.load(); };
  rest_reader reader(options_for(store, 2));
  reader.on_reap(hook);

  wanted = 1000;  // nothing is queued or in flight: only the hook keeps the worker going
  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return calls == 1000; }));
  std::this_thread::sleep_for(50ms);
  CHECK(calls == 1000);

  wanted = 0;
  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return calls == 1001; }));
}

TEST_CASE("a feeder keeps every connection busy from the reap hook", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 2 * mib;
  constexpr std::size_t reads       = 64;
  constexpr std::size_t piece       = 8 * kib;
  object_store store(patterned(object_size));
  auto const object = object_of("fed.bin", object_size);

  std::vector<std::vector<std::uint8_t>> buffers(reads, std::vector<std::uint8_t>(piece));
  std::vector<std::array<segment, 1>> segments(reads);
  for (std::size_t i = 0; i < reads; ++i) {
    segments[i] = {segment{i * 3 * piece, piece, buffers[i].data()}};  // apart: one GET each
  }
  std::vector<cucascade::exec::semi_future<std::span<segment>>> futures;
  futures.reserve(reads);
  std::atomic<std::size_t> started{0};
  std::atomic<std::size_t> most{0};
  std::atomic<rest_reader*> target{nullptr};
  // Called on the worker: one read more for every free connection, and no more.
  auto hook = [&](std::size_t free_slots) {
    most = std::max(most.load(), free_slots);
    for (; free_slots != 0 && started < reads; --free_slots) {
      futures.push_back(target.load()->enqueue({&object, segments[started]}));
      ++started;
    }
    return false;
  };
  rest_reader reader(options_for(store, 4));
  target = &reader;
  reader.on_reap(hook);

  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return started == reads; }));
  // The futures are the worker's until it has started them all; then nothing touches them.
  REQUIRE(eventually([&] { return store.get_count() == reads; }));
  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return most == 4; }));
  for (std::size_t i = 0; i < reads; ++i) {
    std::ignore = std::move(futures[i]).get(patience);
    CHECK(holds_file_bytes(buffers[i].data(), i * 3 * piece, piece));
  }
  CHECK(store.peak_active_gets() <= 4);
  CHECK(store.accepted_connection_count() <= 4);
}

TEST_CASE("destroying a reader fails what is in flight and what waits", "[io][driver][rest]")
{
  constexpr std::size_t object_size = 100 * kib;
  auto const control                = std::make_shared<range_response_control>();
  cucascade::test::response_release_guard const release{control};
  range_fault_policy fault;
  fault.body.hold_after_bytes = 1000;
  fault.body.control          = control;
  object_store store(patterned(object_size), fault);
  auto const object = object_of("held.bin", object_size);
  host_read flying(object, 0, 5000);
  host_read waiting(object, 50000, 5000);

  std::optional<rest_reader> reader(std::in_place, options_for(store, 1));
  auto first  = flying.start(*reader);
  auto second = waiting.start(*reader);
  REQUIRE(control->wait_for_holds(1, 10s));
  auto third = reader->stat("bucket", "held.bin");
  reader.reset();

  for (auto* future : {&first, &second}) {
    auto const error = failure_of(std::move(*future));
    REQUIRE(error);
    CHECK(error->code() == std::errc::operation_canceled);
  }
  auto const error = failure_of(std::move(third));
  REQUIRE(error);
  CHECK(error->code() == std::errc::operation_canceled);
}

TEST_CASE("a worker that fails takes its requests with it, and leaves none waiting",
          "[io][driver][rest]")
{
  constexpr std::size_t object_size = 2UL << 20;
  auto const control                = std::make_shared<range_response_control>();
  cucascade::test::response_release_guard const release{control};
  range_fault_policy fault;
  fault.body.hold_after_bytes = 1000;
  fault.body.control          = control;
  object_store store(patterned(object_size), fault);
  auto const object = object_of("held.bin", object_size);
  host_read flying(object, 0, 5000);
  host_read cut(object, 100000, object_size - 100000);  // GETs in flight, and more to start
  host_read waiting(object, 50000, 5000);
  host_read late(object, 60000, 5000);

  // The worker's pass ends in an exception: here the feeder's, as well as any.
  std::atomic<bool> fails{false};
  auto hook = [&](std::size_t) -> bool {
    if (fails.exchange(false)) { throw std::runtime_error("the feeder failed"); }
    return false;
  };
  rest_reader reader(options_for(store, 2));
  reader.on_reap(hook);
  auto first  = flying.start(reader);
  auto second = cut.start(reader);
  auto third  = waiting.start(reader);
  REQUIRE(control->wait_for_holds(2, 10s));
  auto fourth = reader.stat("bucket", "held.bin");  // both connections are taken: it waits
  fails       = true;
  REQUIRE(reader.poke());

  CHECK_THROWS_WITH(std::move(first).get(patience), "the feeder failed");
  CHECK_THROWS_WITH(std::move(second).get(patience), "the feeder failed");
  CHECK_THROWS_WITH(std::move(third).get(patience), "the feeder failed");
  CHECK_THROWS_WITH(std::move(fourth).get(patience), "the feeder failed");
  // And what comes later is told the same, at once.
  CHECK_THROWS_WITH(late.start(reader).get(patience), "the feeder failed");
  CHECK_THROWS_WITH(reader.list("bucket", "list-type=2").get(patience), "the feeder failed");
}

TEST_CASE("reads from many threads all arrive", "[io][driver][rest]")
{
  constexpr std::size_t object_size = mib;
  constexpr std::size_t threads     = 8;
  constexpr std::size_t each        = 40;
  object_store store(patterned(object_size));
  rest_reader reader(options_for(store, 4));
  auto const object = object_of("shared.bin", object_size);

  std::atomic<std::size_t> good{0};
  std::vector<std::thread> callers;
  for (std::size_t t = 0; t < threads; ++t) {
    callers.emplace_back([&, t] {
      for (std::size_t i = 0; i < each; ++i) {
        host_read read(object, (t * 7919 + i * 104729) % (object_size - 3000), 1 + i * 70);
        try {
          std::ignore = read.start(reader).get(patience);
          good += read.holds() ? 1U : 0U;
        } catch (...) {  // NOLINT(bugprone-empty-catch): counted as not good
        }
      }
    });
  }
  for (auto& caller : callers) {
    caller.join();
  }
  CHECK(good == threads * each);
  CHECK(store.accepted_connection_count() <= 4);
}

TEST_CASE("a REST driver needs someone to sign and a config that holds", "[io][driver][rest]")
{
  object_store store(patterned(100));
  rest_options none;
  CHECK_THROWS_AS(rest_reader(none), std::invalid_argument);
  auto broken                   = options_for(store);
  broken.config.max_connections = 0;
  CHECK_THROWS_AS(rest_writer(broken), std::invalid_argument);

  rest_reader reader(options_for(store));
  std::array<segment, 1> segments{};
  CHECK_THROWS_AS(reader.enqueue({nullptr, segments}), std::invalid_argument);
}

// ---- the writer ---------------------------------------------------------------------------------

TEST_CASE("rest_writer puts a small object in one request", "[io][driver][rest]")
{
  object_store store(patterned(100));
  rest_writer writer(options_for(store));
  host_object source(100 * kib, 3);
  auto object = object_of("small.bin", 0);

  auto const done = writer.enqueue({&object, source.segments}).get(patience);

  CHECK(done.data() == source.segments.data());
  CHECK(store.put_object_count() == 1);
  CHECK(store.create_upload_count() == 0);
  REQUIRE(store.stored_object("small.bin"));
  CHECK(*store.stored_object("small.bin") == source.content);
  CHECK(object.size == source.content.size());
  CHECK(object.etag == store.stored_etag("small.bin"));
  CHECK_FALSE(object.etag.empty());
  auto const requests = store.write_requests();
  REQUIRE(requests.size() == 1);
  CHECK(requests[0].content_length == source.content.size());
  CHECK_FALSE(requests[0].if_none_match);
}

TEST_CASE("rest_writer sends bodies without copying them when asked", "[io][driver][rest]")
{
  object_store store(patterned(100));
  auto options                           = options_for(store, 2);
  options.config.send_zerocopy           = true;
  options.config.send_zerocopy_min_bytes = 4096;
  options.config.notsent_lowat           = 1 << 20;
  rest_writer writer(options);

  // The body is the caller's until the write is done, whenever the kernel lets go of its pages
  // (over the loopback it copies them; under RLIMIT_MEMLOCK a send is copied in the first place).
  for (std::size_t i = 0; i < 3; ++i) {
    host_object source((3 << 20) + 12345 * i, 7);
    auto const key = "zc-" + std::to_string(i) + ".bin";
    auto object    = object_of(key, 0);
    std::ignore    = writer.enqueue({&object, source.segments}).get(patience);
    REQUIRE(store.stored_object(key));
    CHECK(*store.stored_object(key) == source.content);
    CHECK(object.size == source.content.size());
  }

  auto const deadline = std::chrono::steady_clock::now() + patience;
  auto stats          = writer.stats();
  while (stats.puts < 3 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
    stats = writer.stats();
  }
  CHECK(stats.puts == 3);
  CHECK(stats.zerocopy_sends > 0);
}

TEST_CASE("bodies are sent one buffer at a time or gathered, as configured", "[io][driver][rest]")
{
  object_store store(patterned(100));
  for (std::size_t const iovecs : {std::size_t{1}, std::size_t{3}, std::size_t{64}}) {
    for (bool const zerocopy : {false, true}) {
      auto options                           = options_for(store, 1);
      options.config.max_send_iovecs         = iovecs;
      options.config.send_zerocopy           = zerocopy;
      options.config.send_zerocopy_min_bytes = 1;
      rest_writer writer(options);
      host_object source(1 << 20, 9);
      auto const key = "iov-" + std::to_string(iovecs) + (zerocopy ? "-zc" : "") + ".bin";
      auto object    = object_of(key, 0);
      std::ignore    = writer.enqueue({&object, source.segments}).get(patience);
      REQUIRE(store.stored_object(key));
      CHECK(*store.stored_object(key) == source.content);
    }
  }
}

TEST_CASE("an object without bytes is written all the same", "[io][driver][rest]")
{
  object_store store(patterned(100));
  rest_writer writer(options_for(store));
  auto object = object_of("empty.bin", 77);

  std::ignore = writer.enqueue({&object, {}}).get(patience);

  REQUIRE(store.stored_object("empty.bin"));
  CHECK(store.stored_object("empty.bin")->empty());
  CHECK(object.size == 0);
  CHECK(object.etag == store.stored_etag("empty.bin"));
}

TEST_CASE("a large object goes up in parts side by side, then is committed", "[io][driver][rest]")
{
  // Every part stays with the store until the three of them are there.
  auto const control = std::make_shared<range_response_control>();
  cucascade::test::response_release_guard const release{control};
  s3_write_policy write;
  write.faults.push_back(fault_of(write_kind::upload_part, write_fault::action::hold, 0, 3));
  write.faults.back().control = control;
  object_store store(patterned(100), {}, {}, {}, write);
  auto options                     = options_for(store, 4);
  options.config.write_split_bytes = 5 * mib;
  rest_writer writer(options);
  host_object source(12 * mib + 345, 7);  // parts of 5 MiB, 5 MiB and the rest
  auto object = object_of("large.bin", 0);

  auto future = writer.enqueue({&object, source.segments});
  REQUIRE(control->wait_for_holds(3, 20s));
  CHECK(store.active_part_uploads() == 3);
  control->release_all();
  std::ignore = std::move(future).get(patience);

  CHECK(store.create_upload_count() == 1);
  CHECK(store.upload_part_count() == 3);
  CHECK(store.complete_upload_count() == 1);
  CHECK(store.abort_upload_count() == 0);
  CHECK(store.put_object_count() == 0);
  REQUIRE(store.stored_object("large.bin"));
  CHECK(*store.stored_object("large.bin") == source.content);
  CHECK(object.size == source.content.size());
  CHECK(object.etag == store.stored_etag("large.bin"));
  CHECK(object.etag.ends_with("-3\""));
  CHECK(store.active_upload_count() == 0);
}

TEST_CASE("create_new refuses a key that is taken", "[io][driver][rest]")
{
  object_store store(patterned(100));
  std::ignore = store.put_stored_object("taken.bin", patterned(10));
  rest_writer writer(options_for(store));
  host_object source(50 * kib, 2);

  auto taken       = object_of("taken.bin", 0);
  auto const error = failure_of(writer.enqueue({&taken, source.segments, true}));
  REQUIRE(error);
  CHECK(error->code() == std::errc::file_exists);
  CHECK(*store.stored_object("taken.bin") == patterned(10));  // as it was

  auto fresh  = object_of("fresh.bin", 0);
  std::ignore = writer.enqueue({&fresh, source.segments, true}).get(patience);
  CHECK(*store.stored_object("fresh.bin") == source.content);
  auto const requests = store.write_requests();
  REQUIRE(requests.size() == 2);
  CHECK(requests[0].if_none_match);
  CHECK(requests[1].if_none_match);

  // And replaces it when not asked to mind.
  std::ignore = writer.enqueue({&taken, source.segments}).get(patience);
  CHECK(*store.stored_object("taken.bin") == source.content);
}

TEST_CASE("a part that fails for a reason that may pass is sent again", "[io][driver][rest]")
{
  s3_write_policy write;
  write.faults.push_back(refusal_of(write_kind::upload_part, 503, "SlowDown", 0, 2, 2));
  write.faults.push_back(
    fault_of(write_kind::upload_part, write_fault::action::drop_mid_body, 0, 1, 1));
  object_store store(patterned(100), {}, {}, {}, write);
  auto options                     = options_for(store, 3);
  options.config.write_split_bytes = 5 * mib;
  rest_writer writer(options);
  host_object source(11 * mib, 4);
  auto object = object_of("retried.bin", 0);

  std::ignore = writer.enqueue({&object, source.segments}).get(patience);

  CHECK(store.upload_part_count() == 6);  // three parts, and three attempts that failed
  CHECK(store.complete_upload_count() == 1);
  CHECK(*store.stored_object("retried.bin") == source.content);
  CHECK(object.etag == store.stored_etag("retried.bin"));
}

TEST_CASE("a PUT refused for its signature is signed again", "[io][driver][rest]")
{
  s3_write_policy write;
  write.faults.push_back(refusal_of(write_kind::put_object, 403, "RequestTimeTooSkewed"));
  object_store store(patterned(100), {}, {}, {}, write);
  auto const options = options_for(store, 1);
  rest_writer writer(options);
  host_object source(30 * kib, 1);
  auto object = object_of("signed.bin", 0);

  std::ignore = writer.enqueue({&object, source.segments}).get(patience);

  CHECK(store.put_object_count() == 2);
  CHECK(signer_of(options).calls() == 2);
  CHECK(*store.stored_object("signed.bin") == source.content);
}

TEST_CASE("a commit whose answer was lost is checked against the object", "[io][driver][rest]")
{
  // The store commits the upload and closes without a word; the commit sent again finds no
  // upload.  The object's ETag tells that it is this upload's.
  s3_write_policy write;
  write.faults.push_back(
    fault_of(write_kind::complete_upload, write_fault::action::drop_after_body));
  write.faults.back().apply = true;
  object_store store(patterned(100), {}, {}, {}, write);
  auto options                     = options_for(store, 2);
  options.config.write_split_bytes = 5 * mib;
  rest_writer writer(options);
  host_object source(6 * mib, 2);
  auto object = object_of("lost.bin", 0);

  std::ignore = writer.enqueue({&object, source.segments}).get(patience);

  CHECK(store.complete_upload_count() == 2);
  CHECK(store.head_count() == 1);
  CHECK(store.abort_upload_count() == 0);
  CHECK(*store.stored_object("lost.bin") == source.content);
  CHECK(object.size == source.content.size());
  CHECK(object.etag == store.stored_etag("lost.bin"));
}

TEST_CASE("a conditional PUT whose answer was lost does not guess", "[io][driver][rest]")
{
  // The store takes the object and closes without a word; the PUT sent again finds the key
  // taken, and cannot tell by whom.
  s3_write_policy write;
  write.faults.push_back(fault_of(write_kind::put_object, write_fault::action::drop_after_body));
  write.faults.back().apply = true;
  object_store store(patterned(100), {}, {}, {}, write);
  rest_writer writer(options_for(store, 1));
  host_object source(30 * kib, 1);
  auto object = object_of("unknown.bin", 0);

  auto const error = failure_of(writer.enqueue({&object, source.segments, true}));

  REQUIRE(error);
  CHECK(says(*error, "outcome unknown"));
  CHECK(error->code() != std::errc::file_exists);
  CHECK(store.put_object_count() == 2);
}

TEST_CASE("a write that fails gives its upload up", "[io][driver][rest]")
{
  s3_write_policy write;
  write.faults.push_back(refusal_of(write_kind::upload_part, 400, "InvalidRequest", 0, 100, 2));
  object_store store(patterned(100), {}, {}, {}, write);
  auto options                     = options_for(store, 3);
  options.config.write_split_bytes = 5 * mib;
  rest_writer writer(options);
  host_object source(11 * mib, 3);
  auto object = object_of("failed.bin", 0);

  auto const error = failure_of(writer.enqueue({&object, source.segments}));

  REQUIRE(error);
  CHECK(says(*error, "HTTP 400"));
  CHECK(says(*error, "InvalidRequest"));
  REQUIRE(eventually([&] { return store.abort_upload_count() == 1; }));
  REQUIRE(eventually([&] { return store.active_upload_count() == 0; }));
  CHECK(store.complete_upload_count() == 0);
  CHECK_FALSE(store.stored_object("failed.bin"));
  CHECK(object.etag.empty());

  // The writer is as good as before.
  host_object small(10 * kib, 1);
  auto next   = object_of("next.bin", 0);
  std::ignore = writer.enqueue({&next, small.segments}).get(patience);
  CHECK(*store.stored_object("next.bin") == small.content);
}

TEST_CASE("remove deletes an object, and one that is gone", "[io][driver][rest]")
{
  object_store store(patterned(100));
  std::ignore = store.put_stored_object("doomed.bin", patterned(10));
  rest_writer writer(options_for(store, 1));

  writer.remove("bucket", "doomed.bin").get(patience);
  CHECK_FALSE(store.stored_object("doomed.bin"));
  writer.remove("bucket", "doomed.bin").get(patience);
  CHECK(store.delete_object_count() == 2);

  SECTION("a store that says so with 404")
  {
    store.add_write_fault(refusal_of(write_kind::delete_object, 404, "NoSuchKey", 2));
    writer.remove("bucket", "doomed.bin").get(patience);
    CHECK(store.delete_object_count() == 3);
  }
  SECTION("a bucket that is not there is a failure")
  {
    store.add_write_fault(refusal_of(write_kind::delete_object, 404, "NoSuchBucket", 2));
    auto const error = failure_of(writer.remove("bucket", "doomed.bin"));
    REQUIRE(error);
    CHECK(says(*error, "NoSuchBucket"));
  }
}

TEST_CASE("segments that are not an object in order are refused", "[io][driver][rest]")
{
  object_store store(patterned(100));
  rest_writer writer(options_for(store, 1));
  std::vector<std::uint8_t> bytes(3000);
  auto object = object_of("bad.bin", 0);

  std::array<segment, 2> gap{segment{0, 1000, bytes.data()}, segment{2000, 1000, bytes.data()}};
  CHECK_THROWS_AS(writer.enqueue({&object, gap}), std::invalid_argument);
  std::array<segment, 1> late{segment{10, 1000, bytes.data()}};
  CHECK_THROWS_AS(writer.enqueue({&object, late}), std::invalid_argument);
  std::array<segment, 1> fine{segment{0, 1000, bytes.data()}};
  CHECK_THROWS_AS(writer.enqueue({nullptr, fine}), std::invalid_argument);
  CHECK(store.put_object_count() == 0);
}

TEST_CASE("destroying a writer fails the write in flight", "[io][driver][rest]")
{
  auto const control = std::make_shared<range_response_control>();
  cucascade::test::response_release_guard const release{control};
  s3_write_policy write;
  write.faults.push_back(fault_of(write_kind::put_object, write_fault::action::hold));
  write.faults.back().control = control;
  object_store store(patterned(100), {}, {}, {}, write);
  host_object source(30 * kib, 1);
  auto object = object_of("held.bin", 0);

  std::optional<rest_writer> writer(std::in_place, options_for(store, 1));
  auto future = writer->enqueue({&object, source.segments});
  REQUIRE(control->wait_for_holds(1, 10s));
  writer.reset();

  auto const error = failure_of(std::move(future));
  REQUIRE(error);
  CHECK(error->code() == std::errc::operation_canceled);
  CHECK(object.etag.empty());
}
