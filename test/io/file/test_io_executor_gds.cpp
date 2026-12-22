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

// Tickets of kind gds: device reads through libcufile (in whatever mode it runs here) on a real
// GPU.  Which drivers served a read shows in the host staging: only io_uring device reads take
// blocks of it.

#include "io/driver/cufile_test_utils.hpp"

#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::file;
using namespace cucascade::test::driver;
using cucascade::io::driver::segment;

constexpr std::size_t block = 64UL << 10;  // of the host staging

struct staging_blocks {
  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  cucascade::memory::fixed_size_host_memory_resource mr{
    0, upstream, 16 * block, 16 * block, block, 16, 1};

  [[nodiscard]] bool untouched() const { return mr.get_free_blocks() == mr.get_total_blocks(); }
};

/// An executor of GPU 0 on node 0, with cuFile sets of 4 lanes and 64 KiB slots.
[[nodiscard]] io_executor_options one_gpu(staging_blocks& staging)
{
  io_executor_options options;
  options.nodes             = {{0, &staging.mr, 4 * block}};
  options.gpus              = {{0, 0}};
  options.staging_slots     = 2;
  options.chunk_bytes       = 4 * block;
  options.cufile_lanes      = 4;
  options.cufile_slot_bytes = 64 * KiB;
  return options;
}

}  // namespace

TEST_CASE("a gds ticket reads into device memory through cuFile", "[io][file][executor][gds]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t file_size = (3U << 20) + 123;  // ends inside a block
  scratch_file file(file_size, O_RDONLY);
  staging_blocks staging;
  io_executor io{one_gpu(staging)};

  device_ranges read(
    {{1234, file_size - 5000}, {100, 300000}, {file_size - 70000, 70000}, {file_size - 5, 50}});
  auto ticket = io.acquire_ticket(io_capabilities::ALL,
                                  io_intent::IN,
                                  io_priority::TASK,
                                  device_ranges::total(read.ranges),
                                  read.ranges.size(),
                                  placement{.gpu = 0, .kind = store_kind::gds});
  REQUIRE(ticket.gds != nullptr);
  REQUIRE(ticket.local != nullptr);
  auto context = io.acquire_io_context(std::move(ticket));
  auto opened  = context->open(file.path);
  CHECK(opened.size() == file_size);

  auto bytes = context->device_readv_async(opened, read.segments, read.memory.stream);
  CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges) - 45);
  CHECK(read.holds(file_size));
  CHECK(staging.untouched());  // nothing went through io_uring's staging

  // The file opens again by its identity, registered again; the read outlives file and context.
  device_ranges again({{file_size - 300000, 300000}});
  auto late = [&] {
    auto other =
      io.acquire_io_context(io.acquire_ticket(io_capabilities::DEVICE,
                                              io_intent::IN,
                                              io_priority::TASK,
                                              300000,
                                              1,
                                              placement{.gpu = 0, .kind = store_kind::gds}));
    return other->device_readv_async(
      other->open(opened.identity()), again.segments, again.memory.stream);
  }();
  CHECK(std::move(late).get(patience) == 300000);
  CHECK(again.holds(file_size));
  CHECK(staging.untouched());

  // Host memory of the same file is read by the local drivers of the ticket.
  std::vector<std::uint8_t> memory(5000);
  std::array<segment, 1> segments{segment{777, memory.size(), memory.data()}};
  CHECK(context->host_readv_async(opened, segments).get(patience) == memory.size());
  CHECK(holds_file_bytes(memory.data(), 777, memory.size()));

  // A ticket of kind local on the same executor does stage in host memory.
  device_ranges staged({{4000, 200000}});
  auto local = io.acquire_io_context(io.acquire_ticket(
    io_capabilities::DEVICE, io_intent::IN, io_priority::TASK, 200000, 1, placement{.gpu = 0}));
  auto few =
    local->device_readv_async(local->open(file.path), staged.segments, staged.memory.stream);
  CHECK(std::move(few).get(patience) == 200000);
  CHECK(staged.holds(file_size));
  CHECK_FALSE(staging.untouched());
}

TEST_CASE("a gds ticket writes device memory through cuFile", "[io][file][executor][gds][write]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t far = (1UL << 20) + 5;  // where the third range starts in the file
  scratch_file beside(16, O_RDONLY);
  auto const path = beside.path + ".gds";
  staging_blocks staging;
  io_executor io{one_gpu(staging)};

  std::vector<std::uint8_t> content(1500000);
  for (std::size_t i = 0; i < content.size(); ++i) {
    content[i] = static_cast<std::uint8_t>(i * 13 + 1);
  }
  device_bytes source(content.size());
  source.upload(content);
  // Out of order; the second starts 100 bytes after the first ends, inside a block; the third
  // lies past blocks nothing is written to, and ends inside a block.  More than the slots hold.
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
                                    placement{.gpu = 0, .kind = store_kind::gds});
    REQUIRE(ticket.gds != nullptr);
    auto context = io.acquire_io_context(std::move(ticket));
    auto made    = context->create(path, far + 700000);
    CHECK(context->device_writev_async(made, segments, source.stream).get(patience) == 1500000);
    identity = context->commit(made);
  }
  CHECK(identity.id.size == far + 700000);  // not the whole blocks that were written
  CHECK(staging.untouched());               // nothing went through io_uring's staging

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

TEST_CASE("cuFile sets of one executor after another read the same file",
          "[io][file][executor][gds]")
{
  REQUIRE_CUFILE();
  constexpr std::size_t file_size = (1U << 20) + 123;
  scratch_file file(file_size, O_RDONLY);
  for (int round = 0; round < 3; ++round) {
    CAPTURE(round);
    staging_blocks staging;
    io_executor io{one_gpu(staging)};
    device_ranges read({{1234, file_size - 5000}, {100, 300000}});
    auto context =
      io.acquire_io_context(io.acquire_ticket(io_capabilities::DEVICE,
                                              io_intent::IN,
                                              io_priority::TASK,
                                              device_ranges::total(read.ranges),
                                              read.ranges.size(),
                                              placement{.gpu = 0, .kind = store_kind::gds}));
    auto bytes =
      context->device_readv_async(context->open(file.path), read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
    CHECK(read.holds(file_size));
    CHECK(staging.untouched());

    // And writes, whose staging and writer go with the executor too.
    auto const path = file.path + ".round";
    device_bytes source(300000);
    std::array<segment, 1> const out{segment{0, 300000, source.data}};
    auto writes =
      io.acquire_io_context(io.acquire_ticket(io_capabilities::DEVICE,
                                              io_intent::OUT,
                                              io_priority::SPILLING,
                                              300000,
                                              1,
                                              placement{.gpu = 0, .kind = store_kind::gds}));
    auto made = writes->create(path);
    CHECK(writes->device_writev_async(made, out, source.stream).get(patience) == 300000);
    CHECK(writes->commit(made).id.size == 300000);
    std::filesystem::remove(path);
  }
}

TEST_CASE("a gds ticket for host memory is a local one", "[io][file][executor][gds]")
{
  constexpr std::size_t file_size = 1U << 20;
  scratch_file file(file_size, O_RDONLY);
  io_executor_options options;
  options.nodes = {{0, nullptr, 0}};
  io_executor io{std::move(options)};

  auto ticket = io.acquire_ticket(io_capabilities::HOST,
                                  io_intent::IN,
                                  io_priority::METADATA,
                                  4096,
                                  1,
                                  placement{.kind = store_kind::gds});
  CHECK(ticket.gds == nullptr);
  auto context = io.acquire_io_context(std::move(ticket));
  std::vector<std::uint8_t> memory(4096);
  std::array<segment, 1> segments{segment{file_size - 4096, memory.size(), memory.data()}};
  CHECK(context->host_readv_async(context->open(file.path), segments).get(patience) == 4096);
  CHECK(holds_file_bytes(memory.data(), file_size - 4096, memory.size()));
}
