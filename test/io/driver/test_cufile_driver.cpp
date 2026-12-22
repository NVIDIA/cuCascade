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

// cufile_reader and cufile_writer.  The first cases run on libcufile itself; the rest substitute
// its table (fake_cufile) to see what the drivers ask of it and to make it fail, hold a lane or
// move less than asked.

#include "io/driver/cufile_test_utils.hpp"
#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"

#include <cucascade/io/driver/cufile_driver.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <set>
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

/// 4 KiB-aligned ranges of a megabyte, as the lanes take them.
[[nodiscard]] device_ranges::list aligned_ranges()
{
  return {{0, 4 * KiB},
          {8 * KiB, 64 * KiB},
          {512 * KiB, 256 * KiB},
          {1020 * KiB, 4 * KiB},
          {100 * KiB, 0},
          {200 * KiB, 12 * KiB}};
}

constexpr std::size_t megabyte = 1UL << 20;

}  // namespace

// ---------------------------------------------------------------------------------------------
// libcufile itself
// ---------------------------------------------------------------------------------------------

TEST_CASE("cufile_reader reads every segment into device memory", "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  device_ranges read(aligned_ranges());
  cufile_reader reader;

  auto const done = reader.enqueue({file.handle, read.memory.stream, read.segments}).get(patience);

  REQUIRE(done.data() == read.segments.data());
  for (std::size_t i = 0; i < read.ranges.size(); ++i) {
    CHECK(read.segments[i].size == read.ranges[i].second);
  }
  CHECK(read.holds(megabyte));
}

TEST_CASE("cufile_writer writes every segment from device memory", "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  device_ranges write(aligned_ranges());
  write.memory.upload(write.payload());
  {
    cufile_writer writer;
    std::ignore = writer.enqueue({file.handle, write.memory.stream, write.segments}).get(patience);
  }
  for (std::size_t i = 0; i < write.ranges.size(); ++i) {
    CHECK(write.segments[i].size == write.ranges[i].second);
  }
  REQUIRE(::fsync(file.file.fd) == 0);
  CHECK(write.wrote(file.file.contents()));
}

TEST_CASE("a registered buffer takes a read from a cufile driver made after another is gone",
          "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  auto const* const api = cufile_api::get();
  registered_file written(megabyte);
  registered_file file(megabyte);
  device_bytes memory(megabyte);
  REQUIRE(api->buf_register(memory.data, megabyte, 0).err == CU_FILE_SUCCESS);
  segment whole{0, megabyte, memory.data};
  auto options = [&] {
    cufile_options made;
    made.lanes = 2;
    made.registered_buffers.emplace_back(memory.data, megabyte);
    return made;
  };
  // libcufile 1.17 moves nothing, and reports success, for the first transfer of a stream
  // registered after another was deregistered: the lanes' streams outlive their driver.
  for (int round = 0; round < 3; ++round) {
    CAPTURE(round);
    if (round == 1) {
      cufile_writer writer{options()};
      std::ignore = writer.enqueue({written.handle, memory.stream, {&whole, 1}}).get(patience);
    }
    REQUIRE(cudaMemset(memory.data, 0xEE, megabyte) == cudaSuccess);
    cufile_reader reader{options()};
    std::ignore    = reader.enqueue({file.handle, memory.stream, {&whole, 1}}).get(patience);
    auto const got = memory.download();
    CHECK(holds_file_bytes(got.data(), 0, megabyte));
  }
  REQUIRE(api->buf_deregister(memory.data).err == CU_FILE_SUCCESS);
}

TEST_CASE("cufile drivers run more segments than they have lanes", "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 64; ++i) {
    ranges.emplace_back((63 - i) * 16 * KiB, 8 * KiB);
  }
  device_ranges read(ranges);
  device_ranges write(ranges);
  write.memory.upload(write.payload());

  cufile_reader reader({.lanes = 2});
  std::ignore = reader.enqueue({file.handle, read.memory.stream, read.segments}).get(patience);
  CHECK(read.holds(megabyte));

  cufile_writer writer({.lanes = 3});
  std::ignore = writer.enqueue({file.handle, write.memory.stream, write.segments}).get(patience);
  REQUIRE(::fsync(file.file.fd) == 0);
  CHECK(write.wrote(file.file.contents()));
}

TEST_CASE("a cufile write takes the bytes the caller's stream was still to put in the buffer",
          "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  registered_file file(megabyte);
  device_ranges write({{64 * KiB, 128 * KiB}});
  auto const payload = write.payload();
  cufile_writer writer;
  {
    // The payload reaches the buffer on the caller's stream, behind a hold.
    stream_hold hold(write.memory.stream);
    REQUIRE(cudaMemcpyAsync(write.memory.data,
                            payload.data(),
                            payload.size(),
                            cudaMemcpyHostToDevice,
                            write.memory.stream) == cudaSuccess);
    auto done = writer.enqueue({file.handle, write.memory.stream, write.segments});
    std::this_thread::sleep_for(20ms);
    CHECK_FALSE(done.is_ready());
    hold.release();
    std::ignore = std::move(done).get(patience);
  }
  REQUIRE(::fsync(file.file.fd) == 0);
  CHECK(write.wrote(file.file.contents()));
}

TEST_CASE("cufile drivers serve many threads", "[io][driver][cufile]")
{
  REQUIRE_CUFILE();
  constexpr int threads = 4;
  constexpr int rounds  = 16;
  registered_file file(megabyte);
  cufile_reader reader({.lanes = 4});

  std::atomic<int> wrong{0};
  std::vector<std::thread> callers;
  for (int t = 0; t < threads; ++t) {
    callers.emplace_back([&, t] {
      if (cudaSetDevice(0) != cudaSuccess) {
        wrong += rounds;
        return;
      }
      for (int round = 0; round < rounds; ++round) {
        try {
          auto const at = static_cast<std::size_t>(t * rounds + round) * 12 * KiB;
          device_ranges read(
            {{at, 8 * KiB}, {at + 8 * KiB, 4 * KiB}, {megabyte - 4 * KiB, 4 * KiB}});
          std::ignore =
            reader.enqueue({file.handle, read.memory.stream, read.segments}).get(patience);
          if (!read.holds(megabyte)) { ++wrong; }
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

// ---------------------------------------------------------------------------------------------
// What the drivers ask of cuFile
// ---------------------------------------------------------------------------------------------

TEST_CASE("every lane has two streams of its own registered with cuFile, one for aligned transfers",
          "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 32; ++i) {
    ranges.emplace_back(i * 8 * KiB, 4 * KiB);
  }
  device_ranges read(ranges);
  std::set<CUstream> lanes;  // the aligned streams
  std::set<CUstream> others;
  {
    cufile_reader reader(
      {.lanes = 4, .registered_buffers = {{read.memory.data, read.memory.size}}});
    CHECK(reader.lanes() == 4);
    {
      std::lock_guard const lock(fake_cufile::mutex);
      REQUIRE(fake_cufile::registered.size() == 8);
      for (auto const& [stream, flags] : fake_cufile::registered) {
        // Offsets and size fixed at submission for both; whole 4 KiB for one.
        CHECK((flags == 0xf || flags == 0x7));
        (flags == 0xf ? lanes : others).insert(stream);
      }
    }
    CHECK(lanes.size() == 4);
    CHECK(others.size() == 4);
    CHECK_FALSE(lanes.contains(read.memory.stream));
    CHECK_FALSE(others.contains(read.memory.stream));

    std::ignore = reader.enqueue({file.handle(), read.memory.stream, read.segments}).get(patience);
    CHECK(read.holds(megabyte));
    auto const made = fake_cufile::made();
    REQUIRE(made.size() == 32);
    for (auto const& call : made) {
      CHECK(lanes.contains(call.stream));  // aligned, into a registered buffer
    }
  }
  // cuFile let go of every stream while it was still there.
  std::lock_guard const lock(fake_cufile::mutex);
  REQUIRE(fake_cufile::deregistered.size() == 8);
  for (auto const& [stream, state] : fake_cufile::deregistered) {
    CHECK((lanes.contains(stream) || others.contains(stream)));
    CHECK(state == cudaSuccess);
  }
}

TEST_CASE("a segment in a registered buffer goes to cuFile as the buffer's base and an offset",
          "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  // The third range ends 96 bytes short of a block, the fourth starts 512 bytes into one.
  device_ranges inside({{0, 8 * KiB}, {64 * KiB, 16 * KiB}, {96 * KiB, 4000}, {512, 4 * KiB}});
  device_ranges outside({{128 * KiB, 4 * KiB}});
  cufile_reader reader(
    {.lanes = 1, .registered_buffers = {{inside.memory.data, inside.memory.size}}});

  std::ignore =
    reader.enqueue({file.handle(), inside.memory.stream, inside.segments}).get(patience);
  std::ignore =
    reader.enqueue({file.handle(), outside.memory.stream, outside.segments}).get(patience);

  CHECK(inside.holds(megabyte));
  CHECK(outside.holds(megabyte));
  auto const made = fake_cufile::made();
  REQUIRE(made.size() == 5);
  CUstream aligned{};
  CUstream other{};
  {
    std::lock_guard const lock(fake_cufile::mutex);
    REQUIRE(fake_cufile::registered.size() == 2);
    for (auto const& [stream, flags] : fake_cufile::registered) {
      (flags == 0xf ? aligned : other) = stream;
    }
  }
  REQUIRE(aligned != nullptr);
  REQUIRE(other != nullptr);
  // Whole blocks into the registered buffer: its base and an offset, on the aligned stream.
  CHECK(made[0].base == inside.memory.data);
  CHECK(made[0].buffer_offset == 0);
  CHECK(made[0].stream == aligned);
  CHECK(made[1].base == inside.memory.data);
  CHECK(made[1].buffer_offset == 8 * KiB);
  CHECK(made[1].stream == aligned);
  // A size or a file offset that is not whole blocks: the same addressing, the other stream.
  CHECK(made[2].base == inside.memory.data);
  CHECK(made[2].buffer_offset == 24 * KiB);
  CHECK(made[2].stream == other);
  CHECK(made[3].base == inside.memory.data);
  CHECK(made[3].stream == other);
  // A buffer cuFile does not know: the address as it is, and never on the aligned stream.
  CHECK(made[4].base == outside.memory.data);
  CHECK(made[4].buffer_offset == 0);
  CHECK(made[4].stream == other);
}

TEST_CASE("the lanes are how many cuFile transfers run at once", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 6; ++i) {
    ranges.emplace_back(i * 4 * KiB, 4 * KiB);
  }
  device_ranges read(ranges);
  std::mutex mutex;
  std::vector<std::size_t> reports;
  struct recorder {
    std::mutex& mutex;
    std::vector<std::size_t>& reports;
    bool operator()(std::size_t free_lanes) const
    {
      std::lock_guard const lock(mutex);
      reports.push_back(free_lanes);
      return false;
    }
  } const hook{mutex, reports};

  cufile_reader reader({.lanes = 2});
  reader.on_reap(hook);
  fake_cufile::hold_lanes = true;
  auto done               = reader.enqueue({file.handle(), read.memory.stream, read.segments});

  REQUIRE(eventually([] { return fake_cufile::count() == 2; }));
  std::this_thread::sleep_for(20ms);
  CHECK(fake_cufile::count() == 2);  // both lanes are busy: the third segment waits
  CHECK_FALSE(done.is_ready());
  {
    std::lock_guard const lock(mutex);
    CHECK(reports == std::vector<std::size_t>{0});
  }

  fake_cufile::hold_lanes = false;
  std::ignore             = std::move(done).get(patience);
  CHECK(fake_cufile::count() == 6);
  CHECK(read.holds(megabyte));
  REQUIRE(eventually([&] {
    std::lock_guard const lock(mutex);
    return reports.back() == 2;  // the last report: both lanes free
  }));
}

TEST_CASE("a poke made while the cufile hook runs gets the hook called again",
          "[io][driver][cufile]")
{
  REQUIRE_GPU();
  // The worker takes such a poke off its queue behind the hook's call.  The feeder may have
  // been past what the poke is about, so it must hear of it before the worker sleeps.
  fake_cufile cufile;
  std::atomic<std::size_t> calls{0};
  std::atomic<cufile_reader*> target{nullptr};
  std::atomic<bool> poked{false};
  struct poking {
    std::atomic<std::size_t>& calls;
    std::atomic<cufile_reader*>& target;
    std::atomic<bool>& poked;
    bool operator()(std::size_t) const
    {
      if (++calls == 1) { poked = target.load()->poke(); }
      return false;
    }
  } const hook{calls, target, poked};
  cufile_reader reader({.lanes = 2});
  target = &reader;
  reader.on_reap(hook);

  REQUIRE(reader.poke());
  REQUIRE(eventually([&] { return calls == 2; }));
  CHECK(poked);
  std::this_thread::sleep_for(50ms);  // and not again: the worker is asleep
  CHECK(calls == 2);
}

TEST_CASE("a feeder keeps the cufile lanes busy from the reap hook", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  constexpr std::size_t requests = 200;
  fake_cufile cufile;
  fake_file file(megabyte);
  device_bytes memory(requests * 4 * KiB);
  std::vector<segment> segments;
  for (std::size_t i = 0; i < requests; ++i) {
    segments.push_back({i * 4 * KiB, 4 * KiB, memory.data + i * 4 * KiB});
  }

  struct feeder {
    cufile_reader& reader;
    void* handle;
    cudaStream_t stream;
    std::vector<segment>& segments;
    std::vector<cucascade::exec::semi_future<std::span<segment>>>& futures;
    std::atomic<std::size_t>& fed;
    bool operator()(std::size_t free_lanes) const
    {
      for (; free_lanes != 0 && fed.load() < segments.size(); --free_lanes) {
        auto const next = fed.fetch_add(1);
        futures[next]   = reader.enqueue({handle, stream, std::span{&segments[next], 1}});
      }
      return false;
    }
  };
  std::vector<cucascade::exec::semi_future<std::span<segment>>> futures(requests);
  std::atomic<std::size_t> fed{1};
  cufile_reader reader({.lanes = 4});
  feeder const hook{reader, file.handle(), memory.stream, segments, futures, fed};
  reader.on_reap(hook);
  futures[0] = reader.enqueue({file.handle(), memory.stream, std::span{&segments[0], 1}});

  REQUIRE(eventually([&] { return fake_cufile::count() == requests; }));
  for (auto& future : futures) {
    std::ignore = std::move(future).get(patience);
  }
  CHECK(holds_file_bytes(memory.download().data(), 0, requests * 4 * KiB));
}

TEST_CASE("a cufile transfer starts once the work queued on its request's stream is done",
          "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges held({{0, 8 * KiB}, {8 * KiB, 8 * KiB}});
  device_ranges free({{64 * KiB, 4 * KiB}});
  device_ranges legacy({{128 * KiB, 4 * KiB}});
  cufile_reader reader({.lanes = 1});

  stream_hold hold(held.memory.stream);
  auto waiting = reader.enqueue({file.handle(), held.memory.stream, held.segments});
  // Requests of other streams go past it, one on the default stream among them.
  std::ignore = reader.enqueue({file.handle(), free.memory.stream, free.segments}).get(patience);
  std::ignore = reader.enqueue({file.handle(), nullptr, legacy.segments}).get(patience);
  CHECK(free.holds(megabyte));
  CHECK(legacy.holds(megabyte));
  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(waiting.is_ready());
  CHECK(fake_cufile::count() == 2);  // nothing of the held request was started

  hold.release();
  std::ignore = std::move(waiting).get(patience);
  CHECK(held.holds(megabyte));
  CHECK(fake_cufile::count() == 4);
}

TEST_CASE("a cufile read that fails is tried three times", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  cufile_reader reader({.lanes = 1});

  SECTION("the third attempt succeeds")
  {
    device_ranges read({{0, 8 * KiB}});
    fake_cufile::results_to_fail = 2;
    std::ignore = reader.enqueue({file.handle(), read.memory.stream, read.segments}).get(patience);
    CHECK(fake_cufile::count() == 3);
    CHECK(read.segments[0].size == 8 * KiB);
    CHECK(read.holds(megabyte));
  }
  SECTION("the third attempt fails too: the request fails, the next one does not")
  {
    device_ranges bad({{0, 8 * KiB}, {8 * KiB, 4 * KiB}});
    device_ranges good({{16 * KiB, 4 * KiB}});
    fake_cufile::results_to_fail = 3;
    fake_cufile::failing_result  = -static_cast<ssize_t>(CU_FILE_IO_NOT_SUPPORTED);
    auto failed                  = reader.enqueue({file.handle(), bad.memory.stream, bad.segments});
    CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
    CHECK(fake_cufile::count() == 3);  // the second segment was not started
    std::ignore = reader.enqueue({file.handle(), good.memory.stream, good.segments}).get(patience);
    CHECK(good.holds(megabyte));
  }
}

TEST_CASE("a transfer cuFile refuses fails its request and frees its lane", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges bad({{0, 4 * KiB}, {4 * KiB, 4 * KiB}});
  device_ranges good({{16 * KiB, 4 * KiB}});
  cufile_reader reader({.lanes = 1});

  fake_cufile::submits_to_refuse = 1;
  auto failed                    = reader.enqueue({file.handle(), bad.memory.stream, bad.segments});
  CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
  std::ignore = reader.enqueue({file.handle(), good.memory.stream, good.segments}).get(patience);
  CHECK(good.holds(megabyte));
  CHECK(fake_cufile::count() == 2);
}

TEST_CASE("a short cufile write goes on from the last whole block it wrote", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges write({{8 * KiB, 32 * KiB}});
  write.memory.upload(write.payload());
  cufile_writer writer({.lanes = 1});

  SECTION("6000 bytes at a time")
  {
    fake_cufile::transfer_cap = 6000;
    std::ignore =
      writer.enqueue({file.handle(), write.memory.stream, write.segments}).get(patience);
    CHECK(write.segments[0].size == 32 * KiB);
    CHECK(write.wrote(file.file.contents()));
    for (auto const& call : fake_cufile::made()) {
      CHECK(call.file_offset % 4096 == 0);
    }
    CHECK(fake_cufile::count() == 8);  // 4 KiB further each time
  }
  SECTION("less than a block: the write fails")
  {
    fake_cufile::transfer_cap = 1000;
    auto failed = writer.enqueue({file.handle(), write.memory.stream, write.segments});
    CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
    CHECK(fake_cufile::count() == 1);
  }
}

TEST_CASE("a short cufile read keeps what it got and is not continued", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(10000);  // ends 1808 bytes into its third block
  device_ranges read({{0, 4 * KiB}, {8 * KiB, 4 * KiB}});
  cufile_reader reader({.lanes = 1});

  std::ignore = reader.enqueue({file.handle(), read.memory.stream, read.segments}).get(patience);

  CHECK(read.segments[0].size == 4 * KiB);
  CHECK(read.segments[1].size == 10000 - 8 * KiB);
  CHECK(read.holds(10000));
  CHECK(fake_cufile::count() == 2);
}

TEST_CASE("a cufile request without bytes is done without cuFile", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges none({{4 * KiB, 0}, {8 * KiB, 0}});
  cufile_reader reader({.lanes = 1});

  CHECK(reader.enqueue({file.handle(), none.memory.stream, {}}).get(patience).empty());
  CHECK(reader.enqueue({file.handle(), none.memory.stream, none.segments}).get(patience).size() ==
        2);
  CHECK(fake_cufile::count() == 0);
}

TEST_CASE("destroying a cufile driver finishes what was queued", "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  fake_file file(megabyte);
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 100; ++i) {
    ranges.emplace_back(i * 8 * KiB, 4 * KiB);
  }
  device_ranges read(ranges);
  std::vector<cucascade::exec::semi_future<std::span<segment>>> futures;
  {
    cufile_reader reader({.lanes = 2});
    for (auto& seg : read.segments) {
      futures.push_back(reader.enqueue({file.handle(), read.memory.stream, std::span{&seg, 1}}));
    }
  }
  for (auto& future : futures) {
    REQUIRE(future.is_ready());
    std::ignore = std::move(future).get(patience);
  }
  CHECK(read.holds(megabyte));
}

TEST_CASE("a cufile driver without lanes is refused, and its worker runs as it was told",
          "[io][driver][cufile]")
{
  REQUIRE_GPU();
  fake_cufile cufile;
  CHECK_THROWS_AS(cufile_reader({.lanes = 0}), std::invalid_argument);

  fake_file file(megabyte);
  device_ranges read({{0, 4 * KiB}});
  std::array<char, 16> name{};
  struct namer {
    std::array<char, 16>& name;
    bool operator()(std::size_t) const
    {
      std::ignore = ::pthread_getname_np(::pthread_self(), name.data(), name.size());
      return false;
    }
  } const hook{name};
  {
    cufile_reader reader({.lanes = 1, .thread = {.name = "probe-cufile"}});
    reader.on_reap(hook);
    std::ignore = reader.enqueue({file.handle(), read.memory.stream, read.segments}).get(patience);
  }
  CHECK(std::string{name.data()} == "probe-cufile");
}
