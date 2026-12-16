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

// cufile_device_planner over cufile_reader.  The first cases run on libcufile itself; the rest
// substitute its table (fake_cufile) to see what the planner has cuFile do.  The slots are 64 KiB,
// so that a request of a megabyte already needs many chunks.

#include "io/driver/cufile_device_planner.hpp"
#include "io/driver/cufile_test_utils.hpp"
#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"

#include <cucascade/io/driver/cufile_driver.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::driver;
using namespace cucascade::test::driver;
using namespace std::chrono_literals;

using planner = cufile_device_planner<>;

constexpr std::size_t megabyte = 1UL << 20;

/// @p lanes transfers at once into @p slots slots of 64 KiB (0: two a lane).
[[nodiscard]] cufile_planner_options small_slots(unsigned lanes = 4, std::size_t slots = 0)
{
  cufile_planner_options options;
  options.slots        = slots;
  options.slot_bytes   = 64 * KiB;
  options.reader.lanes = lanes;
  return options;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// libcufile itself
// ---------------------------------------------------------------------------------------------

TEST_CASE("the cuFile planner reads segments of any offset and size into device memory",
          "[io][driver][cufile][planner]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  planner reads(small_slots());

  device_ranges read({{0, 4096},
                      {4097, 1000},
                      {5097, 3000},
                      {9000, 100},
                      {1U << 19, 200000},
                      {megabyte - 10, 10},
                      {12345, 0},
                      {3, 1}});
  auto bytes = reads.device_readv_async({file.handle, megabyte}, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(megabyte));
}

TEST_CASE("a cuFile device read larger than a slot goes on in further chunks",
          "[io][driver][cufile][planner]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t file_size = 3U << 20;
  registered_file file(file_size);
  planner reads(small_slots(2, 3));

  device_ranges read({{1234, file_size - 5000}, {100, 300000}, {file_size - 70000, 70000}});
  auto bytes =
    reads.device_readv_async({file.handle, file_size}, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(file_size));
}

TEST_CASE("the cuFile planner reads a file that ends inside a block to its end",
          "[io][driver][cufile][planner]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t file_size = 10000;  // ends 1808 bytes into its third block
  registered_file file(file_size);
  planner reads(small_slots());

  device_ranges read({{8000, 2000}, {0, 100}, {file_size - 1, 1}, {8100, 6000}, {20000, 100}});
  auto bytes =
    reads.device_readv_async({file.handle, file_size}, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 2000 + 100 + 1 + 1900);
  CHECK(read.holds(file_size));
}

TEST_CASE("the cuFile planner serves many threads with few slots", "[io][driver][cufile][planner]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t file_size = 2U << 20;
  constexpr int threads           = 4;
  constexpr int rounds            = 24;
  registered_file file(file_size);
  planner reads(small_slots(2, 3));

  std::atomic<int> wrong{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < threads; ++t) {
    callers.emplace_back([&, t] {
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
            reads.device_readv_async({file.handle, file_size}, read.segments, read.memory.stream)
              .get(patience);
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

TEST_CASE("destroying a cuFile planner finishes what was asked of it",
          "[io][driver][cufile][planner]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  std::vector<std::unique_ptr<device_ranges>> reads;
  std::vector<cucascade::exec::semi_future<std::size_t>> futures;
  {
    planner planned(small_slots());
    for (std::size_t i = 0; i < 8; ++i) {
      reads.push_back(std::make_unique<device_ranges>(device_ranges::list{{i * 1000 + 1, 250000}}));
      futures.push_back(planned.device_readv_async(
        {file.handle, megabyte}, reads.back()->segments, reads.back()->memory.stream));
    }
  }
  for (std::size_t i = 0; i < futures.size(); ++i) {
    REQUIRE(futures[i].is_ready());
    CHECK(std::move(futures[i]).get(patience) == 250000);
    CHECK(reads[i]->holds(megabyte));
  }
}

// ---------------------------------------------------------------------------------------------
// What the planner has cuFile do
// ---------------------------------------------------------------------------------------------

TEST_CASE("the cuFile planner reads whole blocks into registered slots and stops at the file's end",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = megabyte + 1000;  // ends 1000 bytes into its last block
  fake_cufile cufile;
  fake_file file(file_size);
  device_ranges read({{4097, 1000},
                      {5097, 3000},
                      {70000, 200000},
                      {megabyte - 5000, 6000},   // its last bytes are the file's
                      {megabyte + 500, 9000}});  // reaches past the end
  std::set<CUstream> aligned;
  {
    planner reads(small_slots(2, 5));
    std::set<void const*> slots;
    {
      std::lock_guard const lock(fake_cufile::mutex);
      REQUIRE(fake_cufile::buffers.size() == 5);  // every slot on its own
      for (auto const& [base, bytes] : fake_cufile::buffers) {
        CHECK(bytes == 64 * KiB);
        CHECK(reinterpret_cast<std::uintptr_t>(base) % 4096 == 0);
        slots.insert(base);
      }
      for (auto const& [stream, flags] : fake_cufile::registered) {
        if (flags == 0xf) { aligned.insert(stream); }
      }
    }
    auto bytes =
      reads.device_readv_async({file.handle(), file_size}, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 1000 + 3000 + 200000 + 6000 + 500);
    CHECK(read.holds(file_size));

    std::size_t tails = 0;
    for (auto const& call : fake_cufile::made()) {
      CHECK(slots.contains(call.base));  // a slot, never a destination,
      CHECK(call.buffer_offset == 0);    // and one transfer a slot
      CHECK(call.file_offset % 4096 == 0);
      CHECK(call.size <= 64 * KiB);
      CHECK(static_cast<std::size_t>(call.file_offset) + call.size <= file_size);
      if (call.size % 4096 == 0) {
        CHECK(aligned.contains(call.stream));
      } else {
        // Only where the file ends: to its last byte, on the lane's other stream.
        CHECK(static_cast<std::size_t>(call.file_offset) + call.size == file_size);
        CHECK_FALSE(aligned.contains(call.stream));
        ++tails;
      }
    }
    CHECK(tails >= 1);
  }
  std::lock_guard const lock(fake_cufile::mutex);
  CHECK(fake_cufile::buffers.empty());  // every slot was deregistered
}

TEST_CASE("the cuFile planner reads through slots cuFile did not register",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_cufile::refuse_buffers = true;
  fake_file file(megabyte);
  device_ranges read({{100, 300000}, {megabyte - 10, 10}});
  planner reads(small_slots());

  auto bytes =
    reads.device_readv_async({file.handle(), megabyte}, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 300010);
  CHECK(read.holds(megabyte));
  std::lock_guard const lock(fake_cufile::mutex);
  for (auto const& call : fake_cufile::calls) {
    CHECK(call.buffer_offset == 0);  // an address cuFile does not know goes as it is,
    for (auto const& [stream, flags] : fake_cufile::registered) {
      CHECK((flags != 0xf || call.stream != stream));  // and not on an aligned stream
    }
  }
}

TEST_CASE("a cuFile read that fails fails its device read and no other",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  planner reads(small_slots(1, 2));

  device_ranges bad({{0, 100}, {4096, 600000}});
  fake_cufile::results_to_fail = 3;  // the reader tries a read three times
  auto failed =
    reads.device_readv_async({file.handle(), megabyte}, bad.segments, bad.memory.stream);
  CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
  CHECK(bad.holds(0));  // nothing was copied

  device_ranges good({{100, 500000}});
  auto bytes =
    reads.device_readv_async({file.handle(), megabyte}, good.segments, good.memory.stream);
  CHECK(std::move(bytes).get(patience) == 500000);
  CHECK(good.holds(megabyte));
}

TEST_CASE("cuFile device copies wait for the work queued on the caller's stream",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  // On the substitute: a held stream keeps the thread CUDA runs host callbacks on, which
  // libcufile's own asynchronous calls need.
  fake_cufile cufile;
  fake_file file(megabyte);
  // Five chunks wait for the held stream: one more than CUDA's copy engines have queues, which
  // copies queued behind the stream's mark would hold up for every other stream.
  device_ranges held({{10, 300000}});
  device_ranges free({{20, 300000}});
  planner reads(small_slots());
  stream_hold hold(held.memory.stream);

  auto waiting =
    reads.device_readv_async({file.handle(), megabyte}, held.segments, held.memory.stream);
  auto bytes =
    reads.device_readv_async({file.handle(), megabyte}, free.segments, free.memory.stream);

  // The other stream's read is done while the held one's copies wait their turn.
  CHECK(std::move(bytes).get(patience) == 300000);
  CHECK(free.holds(megabyte));
  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(waiting.is_ready());
  CHECK(held.holds_now(0));

  hold.release();
  CHECK(std::move(waiting).get(patience) == 300000);
  CHECK(held.holds(megabyte));
}

TEST_CASE("a cuFile device read made the moment the last one finishes is not left waiting",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  // Its request arrives while the worker is on its way to sleep.
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges read({{8192, 4096}});
  planner reads(small_slots());

  for (int i = 0; i < 500; ++i) {
    auto bytes =
      reads.device_readv_async({file.handle(), megabyte}, read.segments, read.memory.stream);
    auto const deadline = std::chrono::steady_clock::now() + patience;
    while (!bytes.is_ready() && std::chrono::steady_clock::now() < deadline) {}
    REQUIRE(bytes.is_ready());
    REQUIRE(std::move(bytes).get(patience) == 4096);
  }
  CHECK(read.holds(megabyte));
}

TEST_CASE("the cuFile planner starts a chunk for every free lane and no more",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges read({{0, megabyte}});  // sixteen slots' worth
  planner reads(small_slots(3, 8));

  fake_cufile::hold_lanes = true;
  auto bytes =
    reads.device_readv_async({file.handle(), megabyte}, read.segments, read.memory.stream);
  REQUIRE(eventually([] { return fake_cufile::count() == 3; }));
  std::this_thread::sleep_for(20ms);
  CHECK(fake_cufile::count() == 3);  // one transfer a lane, each of a whole slot
  for (auto const& call : fake_cufile::made()) {
    CHECK(call.size == 64 * KiB);
  }
  CHECK_FALSE(bytes.is_ready());

  fake_cufile::hold_lanes = false;
  CHECK(std::move(bytes).get(patience) == megabyte);
  CHECK(read.holds(megabyte));
  CHECK(fake_cufile::count() == 16);
}

TEST_CASE("a cuFile planner without slots or with slots of odd size is refused",
          "[io][driver][cufile][planner]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  auto odd       = small_slots();
  odd.slot_bytes = 5000;
  CHECK_THROWS_AS(planner(odd), std::invalid_argument);
  CHECK_THROWS_AS(planner(small_slots(0)), std::invalid_argument);

  fake_file file(megabyte);
  planner reads(small_slots());
  device_ranges none({{100, 0}, {megabyte, 50}});  // nothing, and nothing before the file's end
  auto empty = reads.device_readv_async({file.handle(), megabyte}, {}, none.memory.stream);
  auto zero =
    reads.device_readv_async({file.handle(), megabyte}, none.segments, none.memory.stream);
  REQUIRE(empty.is_ready());
  REQUIRE(zero.is_ready());
  CHECK(std::move(empty).get(patience) == 0);
  CHECK(std::move(zero).get(patience) == 0);
  CHECK(fake_cufile::count() == 0);
}
