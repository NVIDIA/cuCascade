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

// io_context reads with a cache handle, on real files and a real fs_cache that does no I/O of
// its own: the read-ahead that fills chunks, and the device read that copies cached bytes,
// fills what its handle claimed and stages the rest.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/range.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::file;
using namespace cucascade::test::driver;
using cucascade::io::range;
using cucascade::io::cache::cache_handle;
using cucascade::io::cache::chunk_view;
using cucascade::io::cache::fs_cache;
using cucascade::io::cache::prepare_result;

constexpr std::size_t chunk     = 64UL << 10;         // of the cache
constexpr std::size_t block     = 64UL << 10;         // of the staging
constexpr std::size_t file_size = 10 * chunk + 1234;  // its last chunk is short

/// A cache over one HOST arena, with no ioctx.  @p pinned: page-aligned chunks, as the reads
/// of an O_DIRECT file need them; else whatever malloc gives.
struct cached {
  explicit cached(bool pinned, std::size_t chunks = 32)
    : memory(std::vector<cucascade::memory::memory_space_config>{space(pinned, chunks)}),
      cache(memory, nullptr, config(), nullptr)
  {
  }

  [[nodiscard]] static cucascade::memory::host_memory_space_config space(bool pinned,
                                                                         std::size_t chunks)
  {
    auto config = cucascade::test::malloc_host_space_config(0, chunks * chunk, chunk, 4);
    if (pinned) { config.mr_factory_fn = nullptr; }
    return config;
  }

  [[nodiscard]] static cucascade::io::cache::config config()
  {
    cucascade::io::cache::config cfg;
    cfg.mode     = cucascade::io::cache::cache_mode::cucs;
    cfg.eviction = cucascade::io::cache::eviction_policy::lru;
    cfg.apply_mode();
    return cfg;
  }

  /// A handle over @p ranges of @p file with memory for its chunks, pinned: the bytes left
  /// to read are in @p need.
  [[nodiscard]] cache_handle advise(file_identity const& file,
                                    std::span<range const> ranges,
                                    std::size_t& need)
  {
    auto handle = cache.fadvise(file, ranges, -1, 4096);
    REQUIRE(handle);
    REQUIRE(cache.prepare(handle, false) == prepare_result::prepared);
    need = cache.pin(handle);
    return handle;
  }

  cucascade::memory::memory_reservation_manager memory;
  fs_cache cache;
};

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

[[nodiscard]] bool hold_file(std::span<chunk_view const> views)
{
  for (auto const& view : views) {
    if (!holds_file_bytes(view.data, view.offset, view.size)) { return false; }
  }
  return true;
}

[[nodiscard]] std::size_t bytes_of(std::span<chunk_view const> views)
{
  std::size_t bytes = 0;
  for (auto const& view : views) {
    bytes += view.size;
  }
  return bytes;
}

}  // namespace

TEST_CASE("a read-ahead fills the chunks its handle claimed and publishes them",
          "[io][file][executor][cache]")
{
  scratch_file file(file_size, O_RDONLY);
  cached c(false);
  io_executor_options options;
  options.nodes = {{0, nullptr, 0}};
  io_executor io{options};
  auto context = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::PREFETCHING, 0, 1));
  auto opened = context->open(file.path);

  // Unaligned, across two chunks; and across the end of the file.
  std::array<range, 2> const ranges{range{2 * chunk + 100, chunk}, range{10 * chunk + 7, 5000}};
  std::size_t need = 0;
  auto handle      = c.advise(opened.identity(), ranges, need);
  REQUIRE(handle.fills().size() == 3);
  CHECK(need == bytes_of(handle.fills()));
  CHECK(need >= chunk + 1234 - 7);

  CHECK(context->fill_async(opened, handle).get(patience) == need);
  CHECK(handle.fills().empty());
  CHECK(bytes_of(handle.hits()) == need);
  CHECK(hold_file(handle.hits()));
  // Nothing left to fill: no read.
  CHECK(context->fill_async(opened, handle).get(patience) == 0);

  // The job after it finds the bytes.
  std::size_t left = 1;
  auto after       = c.advise(opened.identity(), ranges, left);
  CHECK(left == 0);
  CHECK(hold_file(after.hits()));
}

TEST_CASE("a fill of a file that ends early fails and publishes nothing",
          "[io][file][executor][cache]")
{
  scratch_file file(file_size, O_RDONLY);
  cached c(false);
  io_executor_options options;
  options.nodes = {{0, nullptr, 0}};
  io_executor io{options};
  auto context = io.acquire_io_context(
    io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::PREFETCHING, 0, 1));
  auto opened = context->open(file.path);

  std::array<range, 1> const ranges{range{4 * chunk, 2 * chunk}};
  std::size_t need = 0;
  auto handle      = c.advise(opened.identity(), ranges, need);
  CHECK(need == 2 * chunk);
  REQUIRE(::truncate(file.path.c_str(), static_cast<off_t>(5 * chunk)) == 0);

  CHECK_THROWS_AS(context->fill_async(opened, handle).get(patience), std::exception);
  CHECK(handle.fills().empty());
  CHECK(handle.hits().empty());
  // The chunks kept their memory, and hold nothing: the next look claims them again.
  CHECK(c.cache.pin(handle) == 2 * chunk);
  CHECK(handle.fills().size() == 2);
}

TEST_CASE(
  "a device read copies what is cached, fills what its handle claimed and stages "
  "the rest",
  "[io][file][executor][cache]")
{
  if (!gpu_visible()) { CUCASCADE_SKIP_MISSING_HARDWARE("device reads need a GPU"); }
  scratch_file file(file_size, O_RDONLY);
  cached c(true);
  staging_blocks staging(16);
  io_executor_options options;
  options.nodes         = {{0, &staging.mr, 2 * block}};
  options.gpus          = {{0, 0}};
  options.staging_slots = 2;
  options.chunk_bytes   = 4 * block;
  io_executor io{options};

  auto context = io.acquire_io_context(io.acquire_ticket(
    io_capabilities::DEVICE, io_intent::IN, io_priority::TASK, chunk, 4, placement{.gpu = 0}));
  auto opened  = context->open(file.path);

  // Ahead of the job, chunks 0 and 1 were read; and another job is reading chunk 4.
  std::size_t need = 0;
  {
    auto ahead = io.acquire_io_context(
      io.acquire_ticket(io_capabilities::HOST, io_intent::IN, io_priority::PREFETCHING, 0, 1));
    std::array<range, 1> const early{range{0, 2 * chunk}};
    auto handle = c.advise(opened.identity(), early, need);
    CHECK(need == 2 * chunk);
    CHECK(ahead->fill_async(ahead->open(opened.identity()), handle).get(patience) == 2 * chunk);
  }
  std::array<range, 1> const elsewhere{range{4 * chunk, chunk}};
  auto busy = c.advise(opened.identity(), elsewhere, need);
  REQUIRE(busy.fills().size() == 1);

  // The job advised chunks 0 to 4 and the end of the file, and reads more than that.
  std::array<range, 2> const ranges{range{0, 5 * chunk}, range{10 * chunk, 1234}};
  auto handle = c.advise(opened.identity(), ranges, need);
  CHECK(bytes_of(handle.hits()) == 2 * chunk);
  CHECK(bytes_of(handle.fills()) == 2 * chunk + 1234);
  // Whole blocks in memory too: read with O_DIRECT where the file system has it.
  for (auto const& fill : handle.fills()) {
    CHECK(reinterpret_cast<std::uintptr_t>(fill.data) % 4096 == 0);
  }
  CHECK(handle.unbacked_bytes() == chunk);
  CHECK(need == 3 * chunk + 1234);

  // Across cached, claimed, busy and unadvised bytes; unadvised only; across the end of the
  // file; and inside one claim.
  device_ranges read(
    {{100, 5 * chunk}, {7 * chunk + 5, 3000}, {10 * chunk + 200, 5000}, {3 * chunk - 10, 20}});
  auto bytes = context->device_readv_async(opened, read.segments, read.memory.stream, handle);
  CHECK(std::move(bytes).get(patience) == 5 * chunk + 3000 + 1034 + 20);
  CHECK(read.holds(file_size));

  // What it filled is published, and pinned with the rest.
  CHECK(handle.fills().empty());
  CHECK(bytes_of(handle.hits()) == 4 * chunk + 1234);
  CHECK(hold_file(handle.hits()));
  std::array<range, 1> const filled{range{2 * chunk, 2 * chunk}};
  auto later = c.advise(opened.identity(), filled, need);
  CHECK(need == 0);

  // All of it cached now: the same bytes with no read at all, and no staging.
  device_ranges again({{100, 4 * chunk - 100}, {10 * chunk + 200, 1034}});
  auto copied = context->device_readv_async(opened, again.segments, again.memory.stream, handle);
  CHECK(std::move(copied).get(patience) == 4 * chunk - 100 + 1034);
  CHECK(again.holds(file_size));

  // A handle that pinned nothing reads as without one.
  cache_handle none;
  device_ranges plain({{5 * chunk, 100}});
  auto staged = context->device_readv_async(opened, plain.segments, plain.memory.stream, none);
  CHECK(std::move(staged).get(patience) == 100);
  CHECK(plain.holds(file_size));
}
