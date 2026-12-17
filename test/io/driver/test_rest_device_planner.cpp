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

// rest_device_planner over rest_reader, against an S3 store on the loopback and a real GPU.  The
// staging is a few 64 KiB blocks, so that a request of a megabyte already needs many chunks.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "io/driver/rest_device_planner.hpp"
#include "io/driver/rest_test_utils.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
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
using cucascade::test::scripted_response;

using planner = rest_device_planner<rest_reader>;

constexpr std::size_t block = 64UL << 10;  // of the staging
constexpr std::size_t mib   = 1UL << 20;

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

/// @p slots chunks fetching at once, each of one block at least and @p most_blocks at most.
[[nodiscard]] rest_planner_options staging_of(std::size_t slots, std::size_t most_blocks)
{
  rest_planner_options options;
  options.staging.slots       = slots;
  options.staging.floor_bytes = block;
  options.staging.soft_bytes  = std::min<std::size_t>(2, most_blocks) * block;
  options.staging.max_bytes   = most_blocks * block;
  return options;
}

/// Every range the store was asked for, in order of offset.
[[nodiscard]] std::vector<std::string> asked_of(object_store const& store)
{
  std::vector<std::pair<std::size_t, std::string>> ranges;
  for (auto const& get : store.get_requests()) {
    for (auto const& range : get.ranges) {
      ranges.emplace_back(std::stoull(range.substr(range.find('=') + 1)), range);
    }
  }
  std::sort(ranges.begin(), ranges.end());
  std::vector<std::string> asked;
  for (auto& range : ranges) {
    asked.push_back(std::move(range.second));
  }
  return asked;
}

#define REQUIRE_GPU()                                                                   \
  do {                                                                                  \
    if (!gpu_visible()) { CUCASCADE_SKIP_MISSING_HARDWARE("the planner needs a GPU"); } \
  } while (false)

}  // namespace

TEST_CASE("the REST planner reads segments of any offset and size into device memory",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("table.parquet", object_size);
  staging_blocks staging(16);
  planner reads(staging.mr, staging_of(2, 4), options_for(store));

  // Neighbours, ranges that touch, the last bytes of the object, an empty segment, one byte.
  device_ranges read({{0, 4096},
                      {4097, 1000},
                      {5097, 3000},
                      {9000, 100},
                      {512UL << 10, 200000},
                      {object_size - 10, 10},
                      {12345, 0},
                      {3, 1}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(object_size));
}

TEST_CASE("a REST device read larger than its staging goes on in further chunks",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("large.parquet", object_size);
  staging_blocks staging(8);
  // Two blocks a chunk and two chunks at a time: the read is two dozen chunks.
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 4));

  device_ranges read({{1234, object_size - 5000}, {100, 300000}, {object_size - 70000, 70000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(object_size));
  CHECK(store.get_count() >= 24);
  CHECK(store.accepted_connection_count() <= 4);
}

TEST_CASE("many segments of a few bytes come through the staging in chunks",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("columns.parquet", object_size);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 4));

  device_ranges::list ranges;
  for (std::size_t i = 0; i < 500; ++i) {
    ranges.emplace_back(i * 2000 + 7, 1 + i % 900);
  }
  device_ranges read(ranges);
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(object_size));
  // Ranges 1100 bytes apart at most: far fewer requests than ranges.
  CHECK(store.get_count() < 100);
}

TEST_CASE("segments out of file order are read as the runs they make in the file",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("row_group.parquet", object_size);
  staging_blocks staging(16);
  auto options                     = options_for(store, 4);
  options.config.min_segment_bytes = 4 * mib;  // one GET per run
  options.config.max_segment_bytes = 4 * mib;
  planner reads(staging.mr, staging_of(2, 4), options);

  // The column chunks of a row group in the order the columns were selected, as cuDF lists
  // them: one run of the object, 50000 to 200000.
  device_ranges read({{150000, 50000}, {50000, 50000}, {100000, 50000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 150000);
  CHECK(read.holds(object_size));
  CHECK(asked_of(store) == std::vector<std::string>{"bytes=50000-199999"});
}

TEST_CASE("a chunk gives back the staging its ranges do not take", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 32 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("sparse.parquet", object_size);
  // Thirty ranges of a block, a megabyte apart: one connection reads one at a time, and no GET
  // reads through the gaps.  A lease is taken for what the request still needs, four blocks.
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 30; ++i) {
    ranges.emplace_back(i * mib, 10000);
  }
  staging_blocks staging(16);

  auto peak_of = [&](bool trim) {
    auto options         = staging_of(2, 4);
    options.bridge_bytes = 0;
    options.trim_leases  = trim;
    planner reads(staging.mr, options, options_for(store, 1));
    device_ranges read(ranges);
    auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 300000);
    CHECK(read.holds(object_size));
    return reads.take_staging_peak().first;
  };
  CHECK(peak_of(false) >= 4 * block);
  CHECK(peak_of(true) < 4 * block);
}

TEST_CASE("a chunk ends before a run it cannot hold whole", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 4 * mib;
  object_store store(patterned(object_size));
  staging_blocks staging(16);
  auto options                     = options_for(store, 4);
  options.config.min_segment_bytes = 4 * mib;  // one GET per run of a chunk
  options.config.max_segment_bytes = 4 * mib;
  // Two runs of three blocks, far apart; a chunk holds four blocks.
  device_ranges::list const ranges{{0, 3 * block}, {2 * mib, 3 * block}};

  auto gets_of = [&](bool whole) {
    std::string const key = whole ? "whole.parquet" : "split.parquet";
    auto const object     = object_of(key, object_size);
    auto planning         = staging_of(2, 4);
    planning.bridge_bytes = 0;
    planning.whole_runs   = whole;
    planner reads(staging.mr, planning, options);
    device_ranges read(ranges);
    auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 6 * block);
    CHECK(read.holds(object_size));
    return store.get_count(key);
  };
  CHECK(gets_of(false) == 3);  // the second run is cut where the first chunk ends
  CHECK(gets_of(true) == 2);
}

TEST_CASE("a planner that makes no copies recycles its staging as the GETs come in",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("measured.parquet", object_size);
  staging_blocks staging(8);
  auto options           = staging_of(2, 2);  // two chunks of 128 KiB at most at a time
  options.copy_to_device = false;
  planner reads(staging.mr, options, options_for(store, 4));

  device_ranges read({{1234, 600000}, {700000, 100}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 600100);
  CHECK(read.holds(0));           // nothing reached the device
  CHECK(store.get_count() >= 5);  // more chunks than the staging holds at once
  CHECK(staging.used() <= 4);     // what the arena keeps: its slots' floor and growth
}

/// Plans for the tests of how the copies are grouped: many small chunks of 128 KiB.
[[nodiscard]] rest_planner_options grouped(std::size_t batch_bytes,
                                           std::size_t release_bytes,
                                           std::chrono::microseconds wait)
{
  auto options               = staging_of(8, 2);
  options.copy.batch_bytes   = batch_bytes;
  options.copy.release_bytes = release_bytes;
  options.copy.batch_wait    = wait;
  return options;
}

TEST_CASE("by default the copies of the chunks a pass finds read share a call",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("default.parquet", object_size);
  staging_blocks staging(32);
  planner reads(staging.mr, staging_of(8, 2), options_for(store, 4));

  device_ranges read({{1234, object_size - 5000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == object_size - 5000);
  CHECK(read.holds(object_size));
  auto const stats = reads.copy_stats();
  CHECK(stats.chunks >= 20);
  CHECK(stats.calls >= 1);
  CHECK(stats.calls <= stats.chunks);
  CHECK(stats.bytes == object_size - 5000);
}

TEST_CASE("chunks wait for each other so that one call moves a batch of them",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("batched.parquet", object_size);
  staging_blocks staging(32);
  // Chunks of 128 KiB at most, a call of 1 MiB at least, and the staging holds more than that.
  planner reads(staging.mr, grouped(mib, 0, 2s), options_for(store, 4));

  device_ranges read({{1234, object_size - 5000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == object_size - 5000);
  CHECK(read.holds(object_size));
  auto const stats = reads.copy_stats();
  CHECK(stats.chunks >= 20);
  // A call moves several chunks: a batch also goes when no read is in flight, which a few
  // connections often leave between waves of reads, so it is not always the 8 chunks of 1 MiB.
  INFO("calls " << stats.calls << " chunks " << stats.chunks);
  CHECK(stats.calls * 2 <= stats.chunks);
  CHECK(stats.bytes == object_size - 5000);
}

TEST_CASE("a batch goes in pieces, each with an event, so that its staging goes back by piece",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("pieces.parquet", object_size);
  staging_blocks staging(32);
  // A piece closes with the chunk that makes it 1 byte: every chunk is a piece.
  planner reads(staging.mr, grouped(mib, 1, 2s), options_for(store, 4));

  device_ranges read({{1234, object_size - 5000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == object_size - 5000);
  CHECK(read.holds(object_size));
  auto const stats = reads.copy_stats();
  CHECK(stats.chunks >= 20);
  CHECK(stats.calls == stats.chunks);
  CHECK(stats.bytes == object_size - 5000);

  // Pieces of 256 KiB: two chunks of 128 KiB a piece, or so.
  object_store second(patterned(object_size));
  auto const second_object = object_of("pieces2.parquet", object_size);
  staging_blocks second_staging(32);
  planner halves(second_staging.mr, grouped(mib, 256UL << 10, 2s), options_for(second, 4));
  device_ranges again({{1234, object_size - 5000}});
  CHECK(
    halves.device_readv_async(second_object, again.segments, again.memory.stream).get(patience) ==
    object_size - 5000);
  CHECK(again.holds(object_size));
  auto const pieces = halves.copy_stats();
  CHECK(pieces.calls < pieces.chunks);
  CHECK(pieces.calls > pieces.chunks / 4);
}

TEST_CASE("a request smaller than a batch does not wait for the batch to fill",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("tail.parquet", object_size);
  staging_blocks staging(32);
  // A batch of 64 MiB that nothing fills, and a wait much longer than the test takes.
  planner reads(staging.mr, grouped(64 * mib, 0, 15s), options_for(store, 4));

  device_ranges read({{100, 300000}, {500000, 100}});
  auto const started = std::chrono::steady_clock::now();
  auto bytes         = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 300100);
  CHECK(read.holds(object_size));
  CHECK(std::chrono::steady_clock::now() - started < 5s);
}

TEST_CASE("chunks that wait for a batch do not starve the request of the staging they hold",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("starved.parquet", object_size);
  // Room for a few chunks of 64 KiB at once, a request of dozens, and a batch that the staging
  // cannot hold: the chunks go when the staging is theirs, not when the wait is over.
  staging_blocks staging(6);
  auto options             = staging_of(2, 1);
  options.copy.batch_bytes = 64 * mib;
  options.copy.batch_wait  = 15s;
  planner reads(staging.mr, options, options_for(store, 4));

  device_ranges read({{1234, object_size - 5000}});
  auto const started = std::chrono::steady_clock::now();
  auto bytes         = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == object_size - 5000);
  CHECK(read.holds(object_size));
  CHECK(std::chrono::steady_clock::now() - started < 10s);
}

TEST_CASE("chunks that wait for a batch go when the wait is over",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 3 * mib;
  object_store store(patterned(object_size));
  auto const object = object_of("waited.parquet", object_size);
  staging_blocks staging(32);
  // Another request keeps a read in flight, so the first one's chunks are not alone; the batch
  // is far larger than either, so only the wait lets them go before the other is over.
  planner reads(staging.mr, grouped(64 * mib, 0, 20ms), options_for(store, 4));

  device_ranges first({{0, 400000}});
  device_ranges second({{1000000, 1500000}});
  auto a = reads.device_readv_async(object, first.segments, first.memory.stream);
  auto b = reads.device_readv_async(object, second.segments, second.memory.stream);

  CHECK(std::move(a).get(patience) == 400000);
  CHECK(std::move(b).get(patience) == 1500000);
  CHECK(first.holds(object_size));
  CHECK(second.holds(object_size));
}

TEST_CASE("a read that fails while its chunks wait for a batch fails alone and strands nothing",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["bad.parquet"].gets.push_back(scripted_response{});
  scripts["bad.parquet"].gets.back().status = 404;
  object_store store(patterned(object_size), {}, {}, scripts);
  auto const bad_object  = object_of("bad.parquet", object_size);
  auto const good_object = object_of("good.parquet", object_size);
  staging_blocks staging(32);
  planner reads(staging.mr, grouped(mib, 256UL << 10, 2s), options_for(store, 4));

  device_ranges bad({{0, 100}, {4096, 600000}});
  device_ranges good({{100, 500000}});
  auto failed = reads.device_readv_async(bad_object, bad.segments, bad.memory.stream);
  auto bytes  = reads.device_readv_async(good_object, good.segments, good.memory.stream);

  CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
  CHECK(std::move(bytes).get(patience) == 500000);
  CHECK(good.holds(object_size));
  CHECK(bad.holds(0));

  device_ranges after({{7, 70000}});
  CHECK(reads.device_readv_async(good_object, after.segments, after.memory.stream).get(patience) ==
        70000);
  CHECK(after.holds(object_size));
}

TEST_CASE("batched copies behind a held stream wait with their request and strand nothing",
          "[io][driver][planner][rest][copy_groups]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("heldbatch.parquet", object_size);
  staging_blocks staging(32);
  planner reads(staging.mr, grouped(mib, 128UL << 10, 2s), options_for(store, 4));
  device_ranges held({{10, 300000}});
  device_ranges free({{20, 300000}});
  stream_hold hold(held.memory.stream);
  auto waiting = reads.device_readv_async(object, held.segments, held.memory.stream);
  auto bytes   = reads.device_readv_async(object, free.segments, free.memory.stream);

  CHECK(std::move(bytes).get(patience) == 300000);
  CHECK(free.holds(object_size));
  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(waiting.is_ready());

  hold.release();
  CHECK(std::move(waiting).get(patience) == 300000);
  CHECK(held.holds(object_size));
}

TEST_CASE("a REST device read past the end of the object yields the bytes there are",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 10000;
  object_store store(patterned(object_size));
  auto const object = object_of("short.parquet", object_size);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store));

  device_ranges read({{8000, 6000}, {20000, 100}, {0, 100}, {object_size - 1, 300000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK(std::move(bytes).get(patience) == 2000 + 100 + 1);
  CHECK(read.holds(object_size));
}

TEST_CASE("ranges a little apart share a GET when the connections are taken",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("pages.parquet", object_size);
  staging_blocks staging(8);
  // Twenty ranges of 1000 bytes, 2000 bytes between them.
  device_ranges::list ranges;
  for (std::size_t i = 0; i < 20; ++i) {
    ranges.emplace_back(7 + i * 3000, 1000);
  }
  device_ranges read(ranges);

  SECTION("one connection: the bytes between are fetched too")
  {
    planner reads(staging.mr, staging_of(1, 2), options_for(store, 1));
    auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 20000);
    CHECK(read.holds(object_size));
    CHECK(asked_of(store) == std::vector<std::string>{"bytes=7-58006"});
  }
  SECTION("no more than the bridge allows")
  {
    auto options         = staging_of(1, 2);
    options.bridge_bytes = 1999;
    planner reads(staging.mr, options, options_for(store, 1));
    auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 20000);
    CHECK(read.holds(object_size));
    CHECK(store.get_count() == 20);
  }
  SECTION("connections to spare take a range each")
  {
    planner reads(staging.mr, staging_of(1, 2), options_for(store, 32));
    auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == 20000);
    CHECK(read.holds(object_size));
    CHECK(store.get_count() == 20);
  }
}

TEST_CASE("a REST chunk is as large as its staging takes, whatever connections are free",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t connections = 4;
  constexpr std::size_t most        = 4 * block;  // of a chunk
  constexpr std::size_t object_size = 5 * most;
  auto const object                 = object_of("columns.parquet", object_size);
  staging_blocks staging(64);
  device_ranges alone({{0, most}});
  device_ranges longer({{most, 3 * most + 100}});

  // This case is the reader's worker.
  script worker;
  rest_device_planner<scripted_reader<rest_read_request>> reads(
    staging.mr, staging_of(connections, 4), worker, connections);
  at_exit const drained{[&] { std::ignore = worker.drain(connections); }};

  // Connections to spare do not make a chunk smaller: it is what one copy moves, and the reader
  // cuts it into GETs.
  auto bytes = reads.device_readv_async(object, alone.segments, alone.memory.stream);
  worker.pass(connections);
  CHECK(worker.answer() == std::vector<std::size_t>{most});
  CHECK(worker.drain(connections));
  CHECK(std::move(bytes).get(patience) == most);
  CHECK(alone.holds(object_size));

  // A request of more is cut into chunks of that size.
  auto more = reads.device_readv_async(object, longer.segments, longer.memory.stream);
  worker.pass(connections);
  CHECK(worker.answer() == std::vector<std::size_t>{most, most, most, 100});
  CHECK(worker.drain(connections));
  CHECK(std::move(more).get(patience) == 3 * most + 100);
  CHECK(longer.holds(object_size));
}

TEST_CASE("a GET that fails fails its device read and no other", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["bad.parquet"].gets.push_back(scripted_response{});
  scripts["bad.parquet"].gets.back().status = 404;
  object_store store(patterned(object_size), {}, {}, scripts);
  auto const bad_object  = object_of("bad.parquet", object_size);
  auto const good_object = object_of("good.parquet", object_size);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 4));

  device_ranges bad({{0, 100}, {4096, 600000}});  // several chunks, none of which arrives
  device_ranges good({{100, 500000}});
  auto failed = reads.device_readv_async(bad_object, bad.segments, bad.memory.stream);
  auto bytes  = reads.device_readv_async(good_object, good.segments, good.memory.stream);

  CHECK_THROWS_AS(std::move(failed).get(patience), std::system_error);
  CHECK(std::move(bytes).get(patience) == 500000);
  CHECK(good.holds(object_size));
  CHECK(bad.holds(0));  // nothing was copied

  device_ranges after({{7, 70000}});
  CHECK(reads.device_readv_async(good_object, after.segments, after.memory.stream).get(patience) ==
        70000);
  CHECK(after.holds(object_size));
}

TEST_CASE("a device read of an object that changed says so", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  range_fault_policy fault;
  fault.successful_get_etag = "\"now\"";
  object_store store(patterned(object_size), fault);
  auto const object = object_of("changed.parquet", object_size, "\"then\"");
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 2));

  device_ranges read({{100, 200000}});
  auto bytes = reads.device_readv_async(object, read.segments, read.memory.stream);

  CHECK_THROWS_AS(std::move(bytes).get(patience), cucascade::io::object_changed_error);
  CHECK(read.holds(0));
}

TEST_CASE("REST device copies run behind the caller's stream and hold up no other stream",
          "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("held.parquet", object_size);
  staging_blocks staging(16);
  device_ranges held({{10, 300000}});
  device_ranges free({{20, 300000}});
  planner reads(staging.mr, staging_of(6, 1), options_for(store, 4));
  stream_hold hold(held.memory.stream);
  auto waiting = reads.device_readv_async(object, held.segments, held.memory.stream);
  auto bytes   = reads.device_readv_async(object, free.segments, free.memory.stream);

  // The other stream's read is done while the held one's copies wait their turn.
  CHECK(std::move(bytes).get(patience) == 300000);
  CHECK(free.holds(object_size));
  std::this_thread::sleep_for(20ms);
  CHECK_FALSE(waiting.is_ready());
  CHECK(held.holds_now(0));

  hold.release();
  CHECK(std::move(waiting).get(patience) == 300000);
  CHECK(held.holds(object_size));
}

TEST_CASE("the REST planner serves many threads with little staging", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 2 * mib;
  constexpr int threads             = 4;
  constexpr int rounds              = 24;
  object_store store(patterned(object_size));
  auto const object = object_of("shared.parquet", object_size);
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 4));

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
          auto const offset = random() % (object_size - 1);
          ranges.emplace_back(offset,
                              1 + random() % std::min<std::size_t>(object_size - offset, 300000));
        }
        try {
          device_ranges read(ranges);
          auto const bytes =
            reads.device_readv_async(object, read.segments, read.memory.stream).get(patience);
          if (bytes != device_ranges::total(ranges) || !read.holds(object_size)) { ++wrong; }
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
  CHECK(store.accepted_connection_count() <= 4);
}

TEST_CASE("destroying a REST planner finishes what was asked of it", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = mib;
  object_store store(patterned(object_size));
  auto const object = object_of("last.parquet", object_size);
  staging_blocks staging(8);
  std::vector<std::unique_ptr<device_ranges>> reads;
  std::vector<cucascade::exec::semi_future<std::size_t>> futures;
  {
    planner planned(staging.mr, staging_of(2, 2), options_for(store, 4));
    for (std::size_t i = 0; i < 8; ++i) {
      reads.push_back(std::make_unique<device_ranges>(device_ranges::list{{i * 1000 + 1, 250000}}));
      futures.push_back(
        planned.device_readv_async(object, reads.back()->segments, reads.back()->memory.stream));
    }
  }
  for (std::size_t i = 0; i < futures.size(); ++i) {
    REQUIRE(futures[i].is_ready());
    CHECK(std::move(futures[i]).get(patience) == 250000);
    CHECK(reads[i]->holds(object_size));
  }
  CHECK(staging.used() == 0);  // every block went back to the resource
}

TEST_CASE("the planner's reader answers what is not a device read", "[io][driver][planner][rest]")
{
  REQUIRE_GPU();
  constexpr std::size_t object_size = 100000;
  object_store store(patterned(object_size));
  auto const etag = store.put_stored_object("stored.parquet", patterned(54321));
  staging_blocks staging(8);
  planner reads(staging.mr, staging_of(2, 2), options_for(store, 2));

  // What opens a file: its size and ETag, then its bytes.
  auto const object = reads.reader().stat("bucket", "stored.parquet").get(patience);
  CHECK(object.size == 54321);
  CHECK(object.etag == etag);
  device_ranges read({{0, 54321}});
  CHECK(reads.device_readv_async(object, read.segments, read.memory.stream).get(patience) == 54321);
  CHECK(read.holds(54321));
  auto const gets = store.get_requests();
  REQUIRE_FALSE(gets.empty());
  CHECK(gets[0].if_match == std::vector<std::string>{etag});
}
