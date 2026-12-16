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

// io_uring_reader and io_uring_writer on real files.  A pipe stands in for a slow device where a
// test needs a segment to stay on the ring: a read of it completes when the test writes.

#include "io/driver/driver_test_utils.hpp"

#include <cucascade/io/driver/io_uring_driver.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::driver;
using namespace cucascade::test::driver;
using namespace std::chrono_literals;

}  // namespace

TEST_CASE("io_uring_reader reads every segment where the request says", "[io][driver][uring]")
{
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY);
  io_uring_reader reader;

  std::vector<std::pair<std::size_t, std::size_t>> const ranges{
    {0, 4096}, {4097, 1000}, {1U << 19, 200000}, {file_size - 10, 10}, {12345, 0}};
  std::vector<std::vector<std::uint8_t>> buffers;
  std::vector<segment> segments;
  for (auto const& [offset, size] : ranges) {
    buffers.emplace_back(size);
    segments.push_back({offset, size, buffers.back().data()});
  }

  auto const done = reader.enqueue({file.fd, segments}).get(patience);

  REQUIRE(done.data() == segments.data());
  REQUIRE(done.size() == segments.size());
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    CHECK(segments[i].size == ranges[i].second);
    CHECK(holds_file_bytes(buffers[i].data(), ranges[i].first, ranges[i].second));
  }
}

TEST_CASE("a read that meets the end of the file reports the bytes it got", "[io][driver][uring]")
{
  constexpr std::size_t file_size = 10000;
  scratch_file file(file_size, O_RDONLY);
  io_uring_reader reader;

  std::vector<std::uint8_t> across(4096);
  std::vector<std::uint8_t> beyond(4096);
  std::array<segment, 2> segments{
    segment{file_size - 100, across.size(), across.data()},
    segment{file_size + 100, beyond.size(), beyond.data()},
  };

  std::ignore = reader.enqueue({file.fd, segments}).get(patience);

  CHECK(segments[0].size == 100);
  CHECK(holds_file_bytes(across.data(), file_size - 100, 100));
  CHECK(segments[1].size == 0);
}

TEST_CASE("io_uring_writer writes segments a reader reads back", "[io][driver][uring]")
{
  scratch_file file(0, O_RDWR);
  io_uring_writer writer;
  io_uring_reader reader;

  constexpr std::size_t piece = 50000;
  std::vector<std::uint8_t> source(4 * piece);
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = file_byte(i);
  }
  // Written out of order, each piece at its own offset.
  std::vector<segment> writes;
  for (std::size_t i : {std::size_t{2}, std::size_t{0}, std::size_t{3}, std::size_t{1}}) {
    writes.push_back({i * piece, piece, source.data() + i * piece});
  }
  std::ignore = writer.enqueue({file.fd, writes}).get(patience);
  for (auto const& written : writes) {
    CHECK(written.size == piece);
  }

  std::vector<std::uint8_t> back(source.size());
  std::array<segment, 1> reads{segment{0, back.size(), back.data()}};
  std::ignore = reader.enqueue({file.fd, reads}).get(patience);
  CHECK(reads[0].size == source.size());
  CHECK(back == source);
}

TEST_CASE("a failed segment fails its request and no other", "[io][driver][uring]")
{
  scratch_file file(8192, O_RDONLY);
  io_uring_reader reader({.depth = 4});

  std::vector<std::uint8_t> buffer(8192);
  std::array<segment, 3> bad{segment{0, 1024, buffer.data()},
                             segment{1024, 1024, buffer.data() + 1024},
                             segment{2048, 1024, buffer.data() + 2048}};
  std::array<segment, 1> good{segment{4096, 4096, buffer.data() + 4096}};

  auto failing = reader.enqueue({-1, bad});
  auto working = reader.enqueue({file.fd, good});

  try {
    std::ignore = std::move(failing).get(patience);
    FAIL("a read of a closed descriptor succeeded");
  } catch (std::system_error const& error) {
    CHECK(error.code() == std::errc::bad_file_descriptor);
  }
  std::ignore = std::move(working).get(patience);
  CHECK(good[0].size == 4096);
  CHECK(holds_file_bytes(buffer.data() + 4096, 4096, 4096));
}

TEST_CASE("an empty request completes with no segments", "[io][driver][uring]")
{
  io_uring_writer writer;
  auto const done = writer.enqueue({-1, {}}).get(patience);
  CHECK(done.empty());
}

TEST_CASE("a driver refuses a depth of zero", "[io][driver][uring]")
{
  CHECK_THROWS_AS(io_uring_reader({.depth = 0}), std::invalid_argument);
}

TEST_CASE("requests wait for a slot when the ring is full", "[io][driver][uring]")
{
  scratch_file file(4096, O_RDONLY);
  std::array<std::uint8_t, 2> bytes{};
  std::array<segment, 1> slow_a{segment{0, 1, &bytes[0]}};
  std::array<segment, 1> slow_b{segment{0, 1, &bytes[1]}};
  std::vector<std::uint8_t> buffer(4096);
  std::array<segment, 1> fast{segment{0, buffer.size(), buffer.data()}};
  // The pipes go first, which ends any read of them still on the ring; then the reader.
  io_uring_reader reader({.depth = 2});
  slow_device first;
  slow_device second;

  auto a = reader.enqueue({first.in(), slow_a});
  auto b = reader.enqueue({second.in(), slow_b});
  auto c = reader.enqueue({file.fd, fast});  // both slots are taken

  std::this_thread::sleep_for(50ms);
  CHECK_FALSE(c.is_ready());
  first.feed(7);
  std::ignore = std::move(a).get(patience);
  std::ignore = std::move(c).get(patience);  // took the slot `a` gave back
  CHECK(bytes[0] == 7);
  CHECK(holds_file_bytes(buffer.data(), 0, buffer.size()));
  CHECK_FALSE(b.is_ready());

  second.feed(9);
  std::ignore = std::move(b).get(patience);
  CHECK(bytes[1] == 9);
}

TEST_CASE("the reap hook reports the free slots after every pass that did something",
          "[io][driver][uring]")
{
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
  std::array<std::uint8_t, 2> bytes{};
  std::array<segment, 1> slow_a{segment{0, 1, &bytes[0]}};
  std::array<segment, 1> slow_b{segment{0, 1, &bytes[1]}};
  // The pipes go first, which ends any read of them still on the ring; then the reader.
  io_uring_reader reader({.depth = 2});
  slow_device first;
  slow_device second;
  reader.on_reap(hook);

  auto a = reader.enqueue({first.in(), slow_a});  // started: one slot left
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1}; }));
  auto b = reader.enqueue({second.in(), slow_b});  // started: the ring is full
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0}; }));
  first.feed(1);
  std::ignore = std::move(a).get(patience);
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0, 1}; }));
  second.feed(2);
  std::ignore = std::move(b).get(patience);
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0, 1, 2}; }));
  REQUIRE(reader.poke());  // nothing changed, and the hook is called all the same
  REQUIRE(eventually([&] { return reported() == std::vector<std::size_t>{1, 0, 1, 2, 2}; }));
  std::this_thread::sleep_for(50ms);  // and not again: the worker is asleep
  CHECK(reported().size() == 5);
}

TEST_CASE("a hook that asks for it is called on every pass until it stops asking",
          "[io][driver][uring]")
{
  std::atomic<std::size_t> calls{0};
  std::atomic<std::size_t> wanted{0};
  auto hook = [&](std::size_t) { return ++calls < wanted.load(); };
  io_uring_reader reader({.depth = 2});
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

TEST_CASE("a poke made while the hook runs gets the hook called again", "[io][driver][uring]")
{
  // The worker takes such a poke off its queue behind the hook's call.  The feeder may have
  // been past what the poke is about, so it must hear of it before the worker sleeps.
  std::atomic<std::size_t> calls{0};
  std::atomic<io_uring_reader*> target{nullptr};
  std::atomic<bool> poked{false};
  auto hook = [&](std::size_t) {
    if (++calls == 1) { poked = target.load()->poke(); }
    return false;
  };
  io_uring_reader reader({.depth = 2});
  target = &reader;
  reader.on_reap(hook);

  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return calls == 2; }));
  CHECK(poked);
  std::this_thread::sleep_for(50ms);  // and not again: the worker is asleep
  CHECK(calls == 2);
}

TEST_CASE("a feeder can keep the ring full from the reap hook", "[io][driver][uring]")
{
  constexpr std::size_t file_size = 1U << 20;
  constexpr std::size_t piece     = 1024;
  constexpr std::size_t pieces    = file_size / piece;
  constexpr unsigned depth        = 8;
  scratch_file file(file_size, O_RDONLY);

  std::vector<std::uint8_t> buffer(file_size);
  std::vector<segment> segments(pieces);
  for (std::size_t i = 0; i < pieces; ++i) {
    segments[i] = {i * piece, piece, buffer.data() + i * piece};
  }
  std::vector<cucascade::exec::semi_future<std::span<segment>>> futures(pieces);
  std::atomic<std::size_t> fed{0};
  std::atomic<std::size_t> most_reported{0};

  // Declared after what it uses and before the reader, which calls it until it is destroyed.
  io_uring_reader* driver = nullptr;
  auto hook               = [&](std::size_t free_slots) {
    if (free_slots > most_reported) { most_reported = free_slots; }
    for (; free_slots != 0 && fed < pieces; --free_slots) {
      auto const next = fed.load();
      futures[next]   = driver->enqueue({file.fd, std::span{&segments[next], 1}});
      fed.store(next + 1);
    }
    return false;
  };
  io_uring_reader reader({.depth = depth});
  driver = &reader;
  reader.on_reap(hook);

  // The first request comes from outside; the hook feeds the rest as slots free up.
  std::vector<std::uint8_t> kick(1);
  std::array<segment, 1> first{segment{0, 1, kick.data()}};
  std::ignore = reader.enqueue({file.fd, first}).get(patience);

  REQUIRE(eventually([&] { return fed == pieces; }));
  for (auto& future : futures) {
    std::ignore = std::move(future).get(patience);
  }
  CHECK(holds_file_bytes(buffer.data(), 0, file_size));
  CHECK(most_reported <= depth);
}

TEST_CASE("requests from many threads all complete on a small ring", "[io][driver][uring]")
{
  constexpr std::size_t file_size = 1U << 20;
  constexpr std::size_t threads   = 8;
  constexpr std::size_t requests  = 50;
  constexpr std::size_t per_call  = 16;
  constexpr std::size_t piece     = 512;
  scratch_file file(file_size, O_RDONLY);
  io_uring_reader reader({.depth = 4});

  std::atomic<std::size_t> wrong{0};
  std::vector<std::thread> callers;
  for (std::size_t t = 0; t < threads; ++t) {
    callers.emplace_back([&, t] {
      std::vector<std::uint8_t> buffer(per_call * piece);
      std::vector<segment> segments(per_call);
      for (std::size_t r = 0; r < requests; ++r) {
        for (std::size_t s = 0; s < per_call; ++s) {
          auto const offset = ((t * 7919 + r * 104729 + s * 1299709) % (file_size - piece));
          segments[s]       = {offset, piece, buffer.data() + s * piece};
        }
        try {
          std::ignore = reader.enqueue({file.fd, segments}).get(patience);
        } catch (...) {
          ++wrong;
          return;
        }
        for (std::size_t s = 0; s < per_call; ++s) {
          if (segments[s].size != piece ||
              !holds_file_bytes(buffer.data() + s * piece, segments[s].offset, piece)) {
            ++wrong;
          }
        }
      }
    });
  }
  for (auto& caller : callers) {
    caller.join();
  }
  CHECK(wrong == 0);
}

TEST_CASE("destroying a driver finishes what was queued", "[io][driver][uring]")
{
  constexpr std::size_t file_size = 1U << 16;
  constexpr std::size_t count     = 200;
  constexpr std::size_t piece     = 256;
  scratch_file file(file_size, O_RDONLY);

  std::vector<std::uint8_t> buffer(count * piece);
  std::vector<segment> segments(count);
  std::vector<cucascade::exec::semi_future<std::span<segment>>> futures;
  {
    io_uring_reader reader({.depth = 2});
    for (std::size_t i = 0; i < count; ++i) {
      segments[i] = {i * piece, piece, buffer.data() + i * piece};
      futures.push_back(reader.enqueue({file.fd, std::span{&segments[i], 1}}));
    }
  }
  for (auto& future : futures) {
    REQUIRE(future.is_ready());
    std::ignore = std::move(future).get();
  }
  CHECK(holds_file_bytes(buffer.data(), 0, count * piece));
}

TEST_CASE("a worker runs with the thread options it was given", "[io][driver][uring]")
{
  namespace tu       = cucascade::exec::thread_util;
  auto const allowed = tu::get_current_thread_affinity();
  REQUIRE_FALSE(allowed.empty());
  scratch_file file(4096, O_RDONLY);

  std::mutex mutex;
  std::string name;
  std::vector<int> cpus;
  std::optional<int> niceness;
  std::optional<tu::scheduling_info> scheduling;
  std::atomic<bool> seen{false};
  auto hook = [&](std::size_t) {  // runs on the worker
    std::scoped_lock lock(mutex);
    name       = tu::get_current_thread_name();
    cpus       = tu::get_current_thread_affinity();
    niceness   = tu::get_current_thread_niceness();
    scheduling = tu::get_current_thread_scheduling();
    seen       = true;
    return false;
  };
  io_uring_options options;
  options.depth  = 2;
  options.thread = {.name       = "probe-worker",
                    .cpus       = {allowed.back()},
                    .niceness   = 5,
                    .scheduling = tu::scheduling_info{tu::scheduling_policy::batch, 0}};
  io_uring_reader reader(std::move(options));
  reader.on_reap(hook);

  std::vector<std::uint8_t> buffer(4096);
  std::array<segment, 1> one{segment{0, buffer.size(), buffer.data()}};
  std::ignore = reader.enqueue({file.fd, one}).get(patience);
  REQUIRE(eventually([&] { return seen.load(); }));

  std::scoped_lock lock(mutex);
  CHECK(name == "probe-worker");
  CHECK(cpus == std::vector<int>{allowed.back()});
  CHECK(niceness == 5);
  REQUIRE(scheduling.has_value());
  CHECK(scheduling->policy == tu::scheduling_policy::batch);
}

TEST_CASE("an O_DIRECT read keeps what it got at the end of an unaligned file",
          "[io][driver][uring]")
{
  constexpr std::size_t file_size = 10000;  // ends 1808 bytes into its third block
  scratch_file file(file_size, O_RDONLY);
  auto const direct = ::open(file.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (direct < 0) {
    WARN("O_DIRECT is not available for " << file.path << ": not tested");
    return;
  }
  auto const block = aligned(16384);
  {
    io_uring_reader reader;
    std::array<segment, 2> segments{segment{0, 8192, block.get()},
                                    segment{8192, 4096, block.get() + 8192}};
    std::ignore = reader.enqueue({direct, segments}).get(patience);
    CHECK(segments[0].size == 8192);
    CHECK(segments[1].size == file_size - 8192);
    CHECK(holds_file_bytes(as_bytes(block.get()), 0, file_size));
  }
  ::close(direct);
}
