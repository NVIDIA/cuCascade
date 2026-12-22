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

// io_uring_device_planner over io_uring_reader, on real files and a real GPU.  The staging is a
// few 64 KiB blocks, so that a request of a megabyte already needs many chunks.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "io/driver/io_uring_device_planner.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/io/driver/io_uring_driver.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::driver;
using namespace cucascade::test::driver;
using namespace std::chrono_literals;

using planner = io_uring_device_planner<io_uring_reader>;
/// A planner whose reader's worker is the test case.
using scripted_planner = io_uring_device_planner<scripted_reader<io_uring_request>>;

constexpr std::size_t block = 64UL << 10;  // of the staging

/// Pinned host blocks for the staging of one test case.
struct staging_blocks {
  explicit staging_blocks(std::size_t blocks)
    : capacity(blocks * block), mr(0, upstream, capacity, capacity, block, 16, 1)
  {
  }

  [[nodiscard]] std::size_t used() const { return (capacity - mr.get_available_memory()) / block; }

  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  std::size_t capacity;
  cucascade::memory::fixed_size_host_memory_resource mr;
};

/// @p slots chunks reading at once, each of one block at least and @p most_blocks at most.
[[nodiscard]] device_planner_options staging_of(std::size_t slots, std::size_t most_blocks)
{
  device_planner_options options;
  options.staging.slots       = slots;
  options.staging.floor_bytes = block;
  options.staging.soft_bytes  = std::min<std::size_t>(2, most_blocks) * block;
  options.staging.max_bytes   = most_blocks * block;
  return options;
}

#define REQUIRE_GPU()                                                                   \
  do {                                                                                  \
    if (!gpu_visible()) { CUCASCADE_SKIP_MISSING_HARDWARE("the planner needs a GPU"); } \
  } while (false)

}  // namespace

TEST_CASE("the device planner reads segments of any offset and size into device memory",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(16);
  planner reads(staging.mr, staging_of(2, 4));

  // Neighbours that share a file block, a block boundary inside a segment, the last bytes of
  // the file, an empty segment, one byte.
  device_ranges read({{0, 4096},
                      {4097, 1000},
                      {5097, 3000},
                      {9000, 100},
                      {1U << 19, 200000},
                      {file_size - 10, 10},
                      {12345, 0},
                      {3, 1}});
  auto bytes = reads.device_readv_async(file.fd, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(file_size));
}

TEST_CASE("a device read larger than its staging goes on in further chunks",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 3U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  // Two blocks a chunk, and a ring of four: the read is two dozen chunks.
  planner reads(staging.mr, staging_of(2, 2), io_uring_options{.depth = 4});

  device_ranges read({{1234, file_size - 5000}, {100, 300000}, {file_size - 70000, 70000}});
  auto bytes = reads.device_readv_async(file.fd, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(file_size));
}

TEST_CASE("many segments of a few bytes are read in chunks of what one can take",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));

  // More segments than a chunk has room for; every second pair shares a file block.
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 500; ++i) {
    ranges.emplace_back(i * 2000 + 7, 1 + i % 900);
  }
  device_ranges read(ranges);
  auto bytes = reads.device_readv_async(file.fd, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(file_size));
}

TEST_CASE("a device read past the end of the file yields the bytes there are",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 10000;  // ends 1808 bytes into its third block
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));

  device_ranges read({{8000, 6000}, {20000, 100}, {0, 100}, {file_size - 1, 300000}});
  auto bytes = reads.device_readv_async(file.fd, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 2000 + 100 + 1);
  CHECK(read.holds(file_size));
}

TEST_CASE("a host read that fails fails its device read and no other", "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));

  device_ranges bad({{0, 100}, {4096, 600000}});  // several chunks, none of which can read
  device_ranges good({{100, 500000}});
  auto failed = reads.device_readv_async(-1, bad.segments, bad.memory.stream);
  auto bytes  = reads.device_readv_async(file.fd, good.segments, good.memory.stream);

  CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
  CHECK(std::move(bytes).get(patience) == 500000);
  CHECK(good.holds(file_size));
  CHECK(bad.holds(0));  // nothing was copied

  device_ranges after({{7, 70000}});
  CHECK(reads.device_readv_async(file.fd, after.segments, after.memory.stream).get(patience) ==
        70000);
  CHECK(after.holds(file_size));
}

TEST_CASE("device copies run behind the caller's stream and hold up no other stream",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(16);
  // Five chunks wait for the held stream: one more than CUDA's copy engines have queues, which
  // copies queued behind the stream's mark would hold up for every other stream.
  device_ranges held({{10, 300000}});
  device_ranges free({{20, 300000}});
  planner reads(staging.mr, staging_of(6, 1));
  stream_hold hold(held.memory.stream);
  auto waiting = reads.device_readv_async(file.fd, held.segments, held.memory.stream);
  auto bytes   = reads.device_readv_async(file.fd, free.segments, free.memory.stream);

  // The other stream's read is done while the held one's copies wait their turn.
  CHECK(std::move(bytes).get(patience) == 300000);
  CHECK(free.holds(file_size));
  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(waiting.is_ready());
  CHECK(held.holds_now(0));

  hold.release();
  CHECK(std::move(waiting).get(patience) == 300000);
  CHECK(held.holds(file_size));
}

TEST_CASE("a device read is ready once its copies are queued on the caller's stream",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  slow_device slow;
  staging_blocks staging(4);
  device_ranges read({{0, 100}});
  planner reads(staging.mr, staging_of(1, 1));

  // The stream has no work when the request is made, and is held while the read is in flight:
  // the copy is queued behind the hold.
  auto bytes = reads.device_readv_async(slow.in(), read.segments, read.memory.stream);
  stream_hold hold(read.memory.stream);
  for (std::size_t i = 0; i < 100; ++i) {
    slow.feed(file_byte(i));
  }
  slow.finish();

  CHECK(std::move(bytes).get(patience) == 100);  // the caller is told, and no copy has run
  CHECK(read.holds_now(0));
  hold.release();
  CHECK(read.holds(100));  // the stream's next work finds the bytes
}

TEST_CASE("a device read on the default stream is there for the default stream's next work",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));

  device_ranges read({{100, 300000}, {file_size - 5000, 5000}});
  CHECK(reads.device_readv_async(file.fd, read.segments, nullptr).get(patience) == 305000);
  CHECK(read.holds(file_size, nullptr));
}

TEST_CASE("a chunk of a device read is as large as its staging takes, whatever room the ring has",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t most = 4 * block;  // of a chunk
  staging_blocks staging(16);
  device_ranges read({{0, most + 2 * block}});

  // This case is the reader's worker.
  script worker;
  scripted_planner reads(staging.mr, staging_of(2, 4), worker, std::size_t{8});
  at_exit const drained{[&] { std::ignore = worker.drain(1); }};

  // The ring has room for one read, and the chunk is four blocks all the same: it is what one
  // copy moves, and the reader starts its reads as the ring takes them.
  auto bytes = reads.device_readv_async(0, read.segments, read.memory.stream);
  worker.pass(1);
  CHECK(worker.answer() == std::vector<std::size_t>{most});
  worker.pass(1);
  CHECK(worker.answer() == std::vector<std::size_t>{2 * block});
  CHECK(worker.drain(1));
  CHECK(std::move(bytes).get(patience) == most + 2 * block);
  CHECK(read.holds(most + 2 * block));
}

TEST_CASE("the staging of a chunk is free once its copy has run, and the caller is told before",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t most = 4 * block;  // of a chunk
  constexpr std::size_t room = 16;         // of the ring
  staging_blocks staging(16);
  device_ranges two({{0, 2 * most}});
  device_ranges three({{2 * most, 3 * most}});

  // This case is the reader's worker.  The staging is two chunks.
  script worker;
  scripted_planner reads(staging.mr, staging_of(2, 4), worker, room);
  at_exit const drained{[&] { std::ignore = worker.drain(room); }};

  // The streams have no work when the requests are made, and are held while the reads are in
  // flight: the copies are queued behind the hold.
  auto bytes = reads.device_readv_async(0, two.segments, two.memory.stream);
  CHECK_FALSE(worker.pass(room));
  {
    stream_hold hold(two.memory.stream);
    CHECK(worker.answer(1) == std::vector<std::size_t>{most});
    // The first chunk's copy is queued and the second chunk reads: the worker may sleep, the
    // end of that read wakes it.
    CHECK_FALSE(worker.pass(room));
    CHECK_FALSE(bytes.is_ready());
    CHECK(worker.answer() == std::vector<std::size_t>{most});
    // The last copy is queued: the caller is told, before any copy has run.  Copies are all
    // that is in flight, so the worker keeps passing to give their staging back.
    CHECK(worker.pass(room));
    REQUIRE(bytes.is_ready());
    CHECK(two.holds_now(0));
    hold.release();
    CHECK(worker.drain(room));
  }
  CHECK(std::move(bytes).get(patience) == 2 * most);
  CHECK(two.holds(5 * most));

  // Three chunks through staging for two.
  auto rest = reads.device_readv_async(0, three.segments, three.memory.stream);
  CHECK_FALSE(worker.pass(room));
  {
    stream_hold hold(three.memory.stream);
    CHECK(worker.answer(1) == std::vector<std::size_t>{most});
    // A read is in flight, and the third chunk waits for the staging a copy holds: the worker
    // keeps passing for the end of that copy.
    CHECK(worker.pass(room));
    CHECK(worker.answer() == std::vector<std::size_t>{most});
    // All the staging is out with copies behind the hold: the third read cannot start.
    CHECK(worker.pass(room));
    std::this_thread::sleep_for(20ms);
    CHECK(worker.pass(room));
    CHECK(worker.answer().empty());
    CHECK_FALSE(rest.is_ready());
    CHECK(three.holds_now(0));
    hold.release();
    // The copies run, and the third read starts on their staging: the caller does nothing.
    std::vector<std::size_t> asked;
    CHECK(eventually([&] {
      worker.pass(room);
      asked = worker.answer();
      return !asked.empty();
    }));
    CHECK(asked == std::vector<std::size_t>{most});
    CHECK(worker.drain(room));
  }
  CHECK(std::move(rest).get(patience) == 3 * most);
  CHECK(three.holds(5 * most));
}

TEST_CASE("a device read made the moment the last one finishes is not left waiting",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  // Its request arrives while the worker is on its way to sleep.
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  device_ranges read({{8192, 4096}});
  planner reads(staging.mr, staging_of(2, 2));

  for (int i = 0; i < 500; ++i) {
    auto bytes          = reads.device_readv_async(file.fd, read.segments, read.memory.stream);
    auto const deadline = std::chrono::steady_clock::now() + patience;
    while (!bytes.is_ready() && std::chrono::steady_clock::now() < deadline) {}
    REQUIRE(bytes.is_ready());
    REQUIRE(std::move(bytes).get(patience) == 4096);
  }
  CHECK(read.holds(file_size));
}

TEST_CASE("device reads wait for staging and start as it comes back", "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  slow_device slow;
  staging_blocks staging(4);
  planner reads(staging.mr, staging_of(1, 1));  // one chunk reads at a time

  device_ranges first({{0, 100}});
  device_ranges second({{5, 200000}});
  auto a = reads.device_readv_async(slow.in(), first.segments, first.memory.stream);
  auto b = reads.device_readv_async(file.fd, second.segments, second.memory.stream);

  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(a.is_ready());
  CHECK_FALSE(b.is_ready());  // the only lease is out with the slow read

  for (std::size_t i = 0; i < 100; ++i) {
    slow.feed(file_byte(i));
  }
  slow.finish();
  CHECK(std::move(a).get(patience) == 100);
  CHECK(std::move(b).get(patience) == 200000);
  CHECK(first.holds(file_size));
  CHECK(second.holds(file_size));
}

TEST_CASE("the device planner reads for as many requests at once as the ring has slots",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr unsigned depth = 4;
  std::array<slow_device, depth> slow;
  staging_blocks staging(16);
  std::vector<std::unique_ptr<device_ranges>> reads;
  std::vector<cucascade::exec::semi_future<std::size_t>> futures;
  device_planner_options options;  // no slot count: one for every slot of the ring
  options.staging.floor_bytes = block;
  options.staging.soft_bytes  = block;
  options.staging.max_bytes   = 2 * block;
  planner planned(staging.mr, options, io_uring_options{.depth = depth});
  CHECK(staging.used() == depth);  // a block kept for every slot

  for (auto const& device : slow) {
    reads.push_back(std::make_unique<device_ranges>(device_ranges::list{{0, 10}}));
    futures.push_back(
      planned.device_readv_async(device.in(), reads.back()->segments, reads.back()->memory.stream));
  }
  // Every request has its read on the ring: the last one made finishes first when its pipe
  // does, while the others still wait for theirs.
  for (std::size_t i = depth; i-- != 0;) {
    for (std::size_t byte = 0; byte < 10; ++byte) {
      slow[i].feed(file_byte(byte));
    }
    slow[i].finish();
    CHECK(std::move(futures[i]).get(patience) == 10);
    CHECK(reads[i]->holds(10));
    for (std::size_t other = 0; other < i; ++other) {
      CHECK_FALSE(futures[other].is_ready());
    }
  }
}

TEST_CASE("the device planner serves many threads with little staging", "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 2U << 20;
  constexpr int threads           = 4;
  constexpr int rounds            = 24;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));

  std::atomic<int> wrong{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < threads; ++t) {
    callers.emplace_back([&, t] {
      // Each thread reads into device memory of its GPU.
      if (cudaSetDevice(0) != cudaSuccess) {
        wrong += rounds;
        return;
      }
      std::mt19937 random(static_cast<unsigned>(t) + 1);
      for (int round = 0; round < rounds; ++round) {
        device_ranges::list ranges;
        for (int i = 0; i < 3; ++i) {
          auto const offset = random() % (file_size - 1);
          ranges.emplace_back(offset,
                              1 + random() % std::min<std::size_t>(file_size - offset, 300000));
        }
        try {
          device_ranges read(ranges);
          auto const bytes =
            reads.device_readv_async(file.fd, read.segments, read.memory.stream).get(patience);
          if (bytes != device_ranges::total(ranges) || !read.holds(file_size)) { ++wrong; }
        } catch (...) {
          ++wrong;
        }
      }
    });
  }
  for (auto& caller : callers) {
    caller.join();
  }
  CHECK(wrong == 0);
}

TEST_CASE("destroying a device planner finishes what was asked of it", "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  std::vector<std::unique_ptr<device_ranges>> reads;
  std::vector<cucascade::exec::semi_future<std::size_t>> futures;
  {
    planner planned(staging.mr, staging_of(2, 2));
    for (std::size_t i = 0; i < 8; ++i) {
      reads.push_back(std::make_unique<device_ranges>(device_ranges::list{{i * 1000 + 1, 250000}}));
      futures.push_back(
        planned.device_readv_async(file.fd, reads.back()->segments, reads.back()->memory.stream));
    }
  }
  for (std::size_t i = 0; i < futures.size(); ++i) {
    REQUIRE(futures[i].is_ready());
    CHECK(std::move(futures[i]).get(patience) == 250000);
    CHECK(reads[i]->holds(file_size));
  }
  CHECK(staging.used() == 0);  // every block went back to the resource
}

TEST_CASE("a device read of nothing is done at once", "[io][driver][planner]")
{
  REQUIRE_GPU();
  scratch_file file(8192, O_RDONLY);
  staging_blocks staging(4);
  planner reads(staging.mr, staging_of(1, 1));
  device_ranges none({{100, 0}, {5000, 0}});

  auto empty = reads.device_readv_async(file.fd, {}, none.memory.stream);
  auto zero  = reads.device_readv_async(file.fd, none.segments, none.memory.stream);

  REQUIRE(empty.is_ready());
  REQUIRE(zero.is_ready());
  CHECK(std::move(empty).get(patience) == 0);
  CHECK(std::move(zero).get(patience) == 0);
}

TEST_CASE("a device read into no memory is refused", "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(4);
  device_ranges read({{0, 4096}});
  planner reads(staging.mr, staging_of(2, 2));
  std::array<segment, 2> segments{read.segments[0], segment{8192, 100, nullptr}};

  CHECK_THROWS_AS(reads.device_readv_async(file.fd, segments, read.memory.stream),
                  std::invalid_argument);
  // And the planner goes on.
  CHECK(reads.device_readv_async(file.fd, read.segments, read.memory.stream).get(patience) == 4096);
  CHECK(read.holds(file_size));
}

TEST_CASE("an idle device planner gives back the staging a large read grew it by",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 2U << 20;
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(32);
  planner reads(staging.mr, staging_of(2, 8));  // keeps two blocks a slot, grows to eight
  CHECK(staging.used() == 2);                   // the floor of each slot

  device_ranges read({{0, file_size}});
  CHECK(reads.device_readv_async(file.fd, read.segments, read.memory.stream).get(patience) ==
        file_size);
  CHECK(read.holds(file_size));
  CHECK(eventually([&] { return staging.used() <= 4; }));
}

TEST_CASE("the device planner copies bytes that are in host memory already, beside its reads",
          "[io][driver][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  constexpr std::size_t held      = 600000;  // of the file, in host memory
  scratch_file file(file_size, O_RDONLY | O_DIRECT);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2));
  auto const floor = staging.used();

  staging_blocks cache(16);
  auto const memory = cache.mr.allocate_multiple_blocks(held, nullptr);
  auto const blocks = memory->get_blocks();
  for (std::size_t i = 0; i < held; ++i) {
    blocks[i / block][i % block] = static_cast<std::byte>(file_byte(i));
  }

  // More copies than one chunk of the planner carries, a few bytes each, and none of them
  // through the staging.
  device_ranges cached({{100, 5000}, {70000, 300000}, {599000, 1000}});
  std::vector<host_copy> copies;
  for (auto const& seg : cached.segments) {
    for (std::size_t at = 0; at < seg.size;) {
      auto const offset = seg.offset + at;
      auto const size   = std::min({std::size_t{1000}, seg.size - at, block - offset % block});
      copies.push_back(
        {blocks[offset / block] + offset % block, static_cast<std::byte*>(seg.buffer) + at, size});
      at += size;
    }
  }
  copies.push_back({nullptr, nullptr, 0});  // an empty one is skipped
  REQUIRE(copies.size() > 300);
  device_ranges missed({{700000, 100000}});

  auto keep = std::make_shared<int>(0);
  std::weak_ptr<int> const kept{keep};
  auto copied = reads.device_copyv_async(copies, cached.memory.stream, std::move(keep));
  auto read   = reads.device_readv_async(file.fd, missed.segments, missed.memory.stream);
  CHECK(std::move(copied).get(patience) == device_ranges::total(cached.ranges));
  CHECK(std::move(read).get(patience) == 100000);
  CHECK(cached.holds(file_size));
  CHECK(missed.holds(file_size));
  // What kept the host memory goes once the copies have run.
  CHECK(eventually([&] { return kept.expired(); }));
  CHECK(eventually([&] { return staging.used() <= std::max<std::size_t>(floor, 4); }));

  // Nothing to copy is no request; a copy that names no memory is refused, and the planner
  // goes on.
  CHECK(reads.device_copyv_async({}, cached.memory.stream).get(patience) == 0);
  std::array<host_copy, 1> const nowhere{host_copy{blocks[0], nullptr, 10}};
  CHECK_THROWS_AS(reads.device_copyv_async(nowhere, cached.memory.stream), std::invalid_argument);
  CHECK(reads.device_copyv_async(std::span{copies}.first(3), cached.memory.stream).get(patience) ==
        3000);
}
