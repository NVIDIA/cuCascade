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

// io_executor, its tickets and the io_context they buy, on real files; the device reads on a
// real GPU.  The staging is 64 KiB blocks, so that a read of a megabyte needs many chunks.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::file;
using namespace cucascade::test::driver;
using cucascade::io::not_implemented_error;
using cucascade::io::driver::segment;

constexpr std::size_t block = 64UL << 10;  // of the staging

/// Pinned host blocks for the staging of one test case.
struct staging_blocks {
  explicit staging_blocks(std::size_t blocks)
    : capacity(blocks * block), mr(0, upstream, capacity, capacity, block, 16, 1)
  {
  }

  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  std::size_t capacity;
  cucascade::memory::fixed_size_host_memory_resource mr;
};

/// An executor of one NUMA node without a GPU: host reads only.
[[nodiscard]] io_executor_options host_only()
{
  io_executor_options options;
  options.nodes = {{0, nullptr, 0}};
  return options;
}

/// An executor of GPU 0 on node 0, whose jobs may be promised @p ticket_bytes of staging.
[[nodiscard]] io_executor_options one_gpu(staging_blocks& staging, std::size_t ticket_bytes)
{
  io_executor_options options;
  options.nodes         = {{0, &staging.mr, ticket_bytes}};
  options.gpus          = {{0, 0}};
  options.staging_slots = 2;
  options.chunk_bytes   = 4 * block;
  return options;
}

#define REQUIRE_GPU()                                                                   \
  do {                                                                                  \
    if (!gpu_visible()) { CUCASCADE_SKIP_MISSING_HARDWARE("device reads need a GPU"); } \
  } while (false)

}  // namespace

TEST_CASE("a host context reads segments of any offset, size and order", "[io][file][executor]")
{
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY);
  io_executor io{host_only()};

  auto ticket =
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::METADATA, file_size, 4);
  CHECK(ticket.where.gpu == -1);
  CHECK(ticket.where.numa == 0);
  CHECK(ticket.staging.host_bytes() == 0);  // host memory is read where it is wanted
  auto context = io.acquire_io_context(std::move(ticket));
  auto opened  = context->open(file.path);
  CHECK(opened.size() == file_size);
  CHECK(opened.identity().uri == file.path);

  // Out of order, unaligned, across the end of the file, empty.
  std::array<std::size_t, 4> const offsets{500000, 3, file_size - 10, 12345};
  std::array<std::size_t, 4> const sizes{70000, 4097, 100, 0};
  std::vector<std::vector<std::uint8_t>> memory;
  std::vector<segment> segments;
  for (std::size_t i = 0; i < offsets.size(); ++i) {
    memory.emplace_back(sizes[i] + 1);
    segments.push_back({offsets[i], sizes[i], memory.back().data()});
  }
  auto bytes = context->host_readv_async(opened, segments);

  CHECK(std::move(bytes).get(patience) == 70000 + 4097 + 10);
  CHECK(holds_file_bytes(memory[0].data(), offsets[0], 70000));
  CHECK(holds_file_bytes(memory[1].data(), offsets[1], 4097));
  CHECK(holds_file_bytes(memory[2].data(), offsets[2], 10));
  CHECK(segments[2].size == 10);
}

TEST_CASE("a read in flight outlives its context and its file", "[io][file][executor]")
{
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY);
  io_executor io{host_only()};

  std::vector<std::uint8_t> memory(file_size);
  std::array<segment, 1> segments{segment{0, file_size, memory.data()}};
  auto bytes = [&] {
    auto context = io.acquire_io_context(
      io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::TASK, file_size, 1));
    return context->host_readv_async(context->open(file.path), segments);
  }();

  CHECK(std::move(bytes).get(patience) == file_size);
  CHECK(holds_file_bytes(memory.data(), 0, file_size));
}

TEST_CASE("a local file opens again by its identity while it is the same file",
          "[io][file][executor]")
{
  scratch_file file(8192, O_RDONLY);
  io_executor io{host_only()};
  auto context = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::METADATA, 100, 1));

  auto const first = context->open("file://" + file.path, 100);
  CHECK(first.size() == 8192);
  CHECK(first.tail_offset() == 8192 - 100);
  REQUIRE(first.tail().size() == 100);
  CHECK(holds_file_bytes(reinterpret_cast<std::uint8_t const*>(first.tail().data()), 8092, 100));

  auto const again = context->open(first.identity());
  CHECK(again.identity().id == first.identity().id);
  CHECK(again.tail().empty());

  // Longer now: no longer the file that was opened.
  {
    std::ofstream more(file.path, std::ios::binary | std::ios::app);
    more << "more";
  }
  CHECK_THROWS_AS(context->open(first.identity()), cucascade::io::object_changed_error);
}

TEST_CASE("a context refuses what its ticket was not sold for", "[io][file][executor]")
{
  scratch_file file(4096, O_RDONLY);
  io_executor io{host_only()};
  std::array<std::uint8_t, 16> memory{};
  std::array<segment, 1> segments{segment{0, memory.size(), memory.data()}};
  std::array<segment, 1> const device_segments{segments[0]};

  auto context = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::TASK, 16, 1));
  auto opened = context->open(file.path);
  CHECK_THROWS_AS(context->device_readv_async(opened, device_segments, nullptr),
                  not_implemented_error);
  CHECK_THROWS_AS(context->host_readv_async(io_file{}, segments), std::invalid_argument);
  CHECK_THROWS_AS(context->open(file.path + ".missing"), std::system_error);

  // No GPU to read into or write from, no S3 store configured.
  CHECK_THROWS_AS(
    io.acquire_ticket(io_capabilities::DEVICE, io_intent::IN, io_priority::TASK, 16, 1),
    std::invalid_argument);
  CHECK_THROWS_AS(io.acquire_ticket(io_capabilities::ALL,
                                    io_intent::OUT,
                                    io_priority::SPILLING,
                                    16,
                                    1,
                                    placement{.kind = store_kind::s3}),
                  std::invalid_argument);
  CHECK_THROWS_AS(io.acquire_ticket(io_capabilities::HOST,
                                    io_intent::OUT,
                                    io_priority::SPILLING,
                                    16,
                                    1,
                                    placement{.kind = store_kind::s3}),
                  std::invalid_argument);
  // A context for reads does not write, nor one for writes read.
  CHECK_THROWS_AS(context->create(file.path + ".new"), std::logic_error);
  auto writes = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::OUT, io_priority::SPILLING, 16, 1));
  CHECK_THROWS_AS(writes->host_readv_async(opened, segments), std::logic_error);
  CHECK_THROWS_AS(writes->host_writev_async(opened, segments), std::logic_error);
  CHECK_THROWS_AS(writes->commit(opened), std::logic_error);
  CHECK_THROWS_AS(io.acquire_ticket(io_capabilities::HOST,
                                    io_intent::IN,
                                    io_priority::TASK,
                                    16,
                                    1,
                                    placement{.kind = store_kind::s3}),
                  std::invalid_argument);
  CHECK_THROWS_AS(context->open("s3://bucket/key"), std::invalid_argument);
  CHECK_THROWS_AS(
    io.acquire_ticket(
      io_capabilities::HOST, io_intent::IN, io_priority::TASK, 16, 1, placement{.numa = 9}),
    std::invalid_argument);
}

TEST_CASE("a device context reads into device memory within its ticket's staging",
          "[io][file][executor]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 3U << 20;
  scratch_file file(file_size, O_RDONLY);
  staging_blocks staging(16);
  // The node promises two blocks to its jobs: far less than the read.
  io_executor io{one_gpu(staging, 2 * block)};

  device_ranges read({{1234, file_size - 5000}, {100, 300000}, {file_size - 70000, 70000}});
  auto ticket = io.acquire_ticket(io_capabilities::DEVICE,
                                  io_intent::IN,
                                  io_priority::TASK,
                                  device_ranges::total(read.ranges),
                                  read.ranges.size(),
                                  placement{.gpu = 0});
  CHECK(ticket.staging.host_bytes() == 2 * block);
  CHECK(ticket.where.numa == 0);
  CHECK(io.staging().reserved(0) == 2 * block);

  // A second job on the node finds nothing left, and reads all the same.
  auto late = io.acquire_ticket(
    io_capabilities::DEVICE, io_intent::IN, io_priority::TASK, 4096, 1, placement{.gpu = 0});
  CHECK(late.staging.host_bytes() == 0);

  auto context = io.acquire_io_context(std::move(ticket));
  CHECK(context->staging_bytes() == 2 * block);
  auto bytes =
    context->device_readv_async(context->open(file.path), read.segments, read.memory.stream);
  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
  CHECK(read.holds(file_size));

  device_ranges small({{4000, 200}});
  auto slowed = io.acquire_io_context(std::move(late));
  auto few =
    slowed->device_readv_async(slowed->open(file.path), small.segments, small.memory.stream);
  CHECK(std::move(few).get(patience) == 200);
  CHECK(small.holds(file_size));

  // The staging goes back once the context is gone and its reads are over.
  context.reset();
  CHECK(eventually([&] { return io.staging().reserved(0) == 0; }));
}

TEST_CASE("a thread that registered reads on a driver set of its own", "[io][file][executor]")
{
  REQUIRE_GPU();
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY);
  staging_blocks staging(32);
  io_executor io{one_gpu(staging, 8 * block)};

  // Two task threads of GPU 0 and this one, which did not register: three sets, and each
  // read is whole.
  auto const task = [&](int index) {
    if (index >= 0) { io_executor::register_thread(0, index); }
    device_ranges read({{static_cast<std::size_t>(index + 2) * 1000, 200000}, {7, 5000}});
    // The GPU is the thread's own when it registered.
    auto ticket  = io.acquire_ticket(io_capabilities::DEVICE,
                                    io_intent::IN,
                                    io_priority::TASK,
                                    205000,
                                    2,
                                    index >= 0 ? placement{} : placement{.gpu = 0});
    auto context = io.acquire_io_context(std::move(ticket));
    auto bytes =
      context->device_readv_async(context->open(file.path), read.segments, read.memory.stream);
    return std::move(bytes).get(patience) == 205000 && read.holds(file_size);
  };
  auto first  = std::async(std::launch::async, task, 0);
  auto second = std::async(std::launch::async, task, 1);
  CHECK(task(-1));
  REQUIRE(first.wait_for(patience) == std::future_status::ready);
  REQUIRE(second.wait_for(patience) == std::future_status::ready);
  CHECK(first.get());
  CHECK(second.get());
}

TEST_CASE("a prefetching ticket waits for staging and can be stopped", "[io][file][executor]")
{
  REQUIRE_GPU();
  staging_blocks staging(16);
  io_executor io{one_gpu(staging, 4 * block)};
  auto task = io.acquire_ticket(
    io_capabilities::DEVICE, io_intent::IN, io_priority::TASK, 4 * block, 1, placement{.gpu = 0});
  REQUIRE(task.staging.host_bytes() == 4 * block);

  auto const prefetch = [&](std::stop_token stop) {
    return io
      .acquire_ticket(io_capabilities::DEVICE,
                      io_intent::IN,
                      io_priority::PREFETCHING,
                      2 * block,
                      1,
                      placement{.gpu = 0},
                      stop)
      .staging.host_bytes();
  };
  std::stop_source stop;
  auto stopped = std::async(std::launch::async, prefetch, stop.get_token());
  auto waiting = std::async(std::launch::async, prefetch, std::stop_token{});
  std::this_thread::sleep_for(std::chrono::milliseconds{50});
  CHECK(waiting.wait_for(std::chrono::seconds{0}) == std::future_status::timeout);

  stop.request_stop();
  REQUIRE(stopped.wait_for(patience) == std::future_status::ready);
  CHECK_THROWS_AS(stopped.get(), std::system_error);

  task = {};  // the task is over: the prefetch has its staging
  REQUIRE(waiting.wait_for(patience) == std::future_status::ready);
  CHECK(waiting.get() == 2 * block);
}

TEST_CASE("a context for writes creates a local file, writes it and commits it",
          "[io][file][executor][write]")
{
  constexpr std::size_t file_size = (1U << 20) + 77;
  scratch_file beside(16, O_RDONLY);
  auto const path = beside.path + ".written";
  io_executor io{host_only()};

  std::vector<std::uint8_t> content(file_size);
  for (std::size_t i = 0; i < file_size; ++i) {
    content[i] = file_byte(i);
  }
  file_identity identity;
  {
    auto context = io.acquire_io_context(io.acquire_ticket(
      io_capabilities::HOST, io_intent::OUT, io_priority::SPILLING, file_size, 3));
    auto made    = context->create(path, file_size);
    // Two calls, out of order, the second one's segments too.
    std::array<segment, 1> last{segment{700000, file_size - 700000, content.data() + 700000}};
    std::array<segment, 2> first{segment{4096, 700000 - 4096, content.data() + 4096},
                                 segment{0, 4096, content.data()}};
    auto late  = context->host_writev_async(made, last);
    auto early = context->host_writev_async(made, first);
    CHECK(std::move(late).get(patience) == file_size - 700000);
    CHECK(std::move(early).get(patience) == 700000);
    identity = context->commit(made);
    CHECK(identity.uri == path);
    CHECK(identity.id.size == file_size);
  }
  REQUIRE(std::filesystem::exists(path));

  // It reads back by the identity its commit gave.
  auto reads = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::TASK, file_size, 1));
  std::vector<std::uint8_t> memory(file_size);
  std::array<segment, 1> segments{segment{0, file_size, memory.data()}};
  CHECK(reads->host_readv_async(reads->open(identity), segments).get(patience) == file_size);
  CHECK(memory == content);
  std::filesystem::remove(path);
}

TEST_CASE("a device context writes device memory to a local file in whole blocks",
          "[io][file][executor][write]")
{
  REQUIRE_GPU();
  constexpr std::size_t far = (4UL << 20) + 5;  // where the third range starts in the file
  scratch_file beside(16, O_RDONLY);
  auto const path = beside.path + ".device";
  staging_blocks staging(16);
  io_executor io{one_gpu(staging, 2 * block)};

  std::vector<std::uint8_t> content(1500000);
  for (std::size_t i = 0; i < content.size(); ++i) {
    content[i] = static_cast<std::uint8_t>(i * 13 + 1);
  }
  device_bytes source(content.size());
  source.upload(content);
  // Out of order; the second starts 100 bytes after the first ends, inside a block; the
  // third lies megabytes on and ends inside a block.
  std::array<segment, 3> const segments{segment{far, 700000, source.data + 800000},
                                        segment{100, 500000, source.data},
                                        segment{500200, 300000, source.data + 500000}};
  file_identity identity;
  {
    auto ticket = io.acquire_ticket(io_capabilities::DEVICE,
                                    io_intent::OUT,
                                    io_priority::SPILLING,
                                    1500000,
                                    3,
                                    placement{.gpu = 0});
    CHECK(ticket.staging.host_bytes() == 2 * block);
    auto context = io.acquire_io_context(std::move(ticket));
    auto made    = context->create(path, far + 700000);
    CHECK(context->device_writev_async(made, segments, source.stream).get(patience) == 1500000);
    identity = context->commit(made);
  }
  CHECK(identity.id.size == far + 700000);  // not the whole blocks that were written
  CHECK(eventually([&] { return io.staging().reserved(0) == 0; }));

  auto reads = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::TASK, 1, 1));
  std::vector<std::uint8_t> memory(far + 700000, 0xAA);
  std::array<segment, 1> all{segment{0, memory.size(), memory.data()}};
  REQUIRE(reads->host_readv_async(reads->open(identity), all).get(patience) == memory.size());
  auto const same = [&](std::size_t at, std::size_t from, std::size_t bytes) {
    return std::equal(memory.begin() + static_cast<std::ptrdiff_t>(at),
                      memory.begin() + static_cast<std::ptrdiff_t>(at + bytes),
                      content.begin() + static_cast<std::ptrdiff_t>(from));
  };
  auto const zeros = [&](std::size_t at, std::size_t end) {
    return std::all_of(memory.begin() + static_cast<std::ptrdiff_t>(at),
                       memory.begin() + static_cast<std::ptrdiff_t>(end),
                       [](std::uint8_t byte) { return byte == 0; });
  };
  CHECK(zeros(0, 100));
  CHECK(same(100, 0, 500000));
  CHECK(zeros(500100, 500200));
  CHECK(same(500200, 500000, 300000));
  CHECK(zeros(800200, far));
  CHECK(same(far, 800000, 700000));
  std::filesystem::remove(path);
}

TEST_CASE("a created local file that is never committed is removed", "[io][file][executor][write]")
{
  scratch_file beside(16, O_RDONLY);
  auto const path = beside.path + ".dropped";
  io_executor io{host_only()};
  std::vector<std::uint8_t> content(8192, 7);
  std::array<segment, 1> segments{segment{0, content.size(), content.data()}};
  auto written = [&] {
    auto context = io.acquire_io_context(
      io.acquire_ticket(io_capabilities::HOST, io_intent::IN_OUT, io_priority::SINK, 8192, 1));
    auto made = context->create(path);
    CHECK(std::filesystem::exists(path));
    return context->host_writev_async(made, segments);
  }();
  // The write in flight kept the file; nothing does once it is over.
  CHECK(std::move(written).get(patience) == content.size());
  CHECK(eventually([&] { return !std::filesystem::exists(path); }));
}
