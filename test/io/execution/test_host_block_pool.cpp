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

#include "io/execution/exec_test_utils.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/slab_test_upstream.hpp"

#include <cucascade/io/execution/host_block_pool.hpp>
#include <cucascade/io/execution/managed_reader.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::gated_copy_engine;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::test::scoped_allocation_counter;
using cucascade::test::slab_test_upstream;

constexpr std::size_t block = MiB;

/// The fixed-size HOST resource over a malloc upstream: real blocks, no GPU.
struct host_arena {
  explicit host_arena(std::size_t blocks)
    : state(std::make_shared<slab_test_upstream::state>(2 * blocks * block)),
      upstream(state),
      capacity(blocks * block),
      mr(0, upstream, capacity, capacity, block, 16, 1)
  {
  }

  /// Take every block the resource has left, as LRU residents or a spill would.
  [[nodiscard]] auto hog() { return mr.allocate_multiple_blocks(mr.get_available_memory()); }

  [[nodiscard]] std::size_t used_blocks() const
  {
    return (capacity - mr.get_available_memory()) / block;
  }

  std::shared_ptr<slab_test_upstream::state> state;
  slab_test_upstream upstream;
  std::size_t capacity;
  fixed_size_host_memory_resource mr;
};

}  // namespace

TEST_CASE("host block pool: blocks are real, placed and go back with their last span",
          "[io_exec][host_pool]")
{
  host_arena arena(16);
  host_block_pool pool(arena.mr, nullptr, 3, true);
  CHECK(pool.block_bytes() == block);
  CHECK(pool.outstanding_blocks() == 0);

  auto blocks = pool.checkout(4);
  REQUIRE(blocks.size() == 4);
  CHECK(pool.outstanding_blocks() == 4);
  CHECK(arena.used_blocks() == 4);
  std::set<std::uint8_t*> distinct;
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    CHECK(blocks[i].size == block);
    CHECK(blocks[i].placement.kind == storage_kind::host_pinned);
    CHECK(blocks[i].placement.numa_node == 3);
    std::memset(blocks[i].data, static_cast<int>(i + 1), block);  // the memory is the caller's
    distinct.insert(blocks[i].data);
  }
  CHECK(distinct.size() == 4);

  // A copy of a span keeps its block; the block goes back with the last copy, and tells waiters.
  auto const generation = pool.storage_returned().generation();
  auto copy             = blocks[0].subspan(0, 4096);
  blocks.erase(blocks.begin());
  CHECK(pool.outstanding_blocks() == 4);
  CHECK(pool.storage_returned().generation() == generation);
  {
    // Returning a block allocates nothing: it is safe on a completion path.
    scoped_allocation_counter counter;
    copy = owned_span{};
    CHECK(counter.count() == 0);
  }
  CHECK(pool.outstanding_blocks() == 3);
  CHECK(arena.used_blocks() == 3);
  CHECK(pool.storage_returned().generation() > generation);

  blocks.clear();
  CHECK(pool.outstanding_blocks() == 0);
  CHECK(arena.used_blocks() == 0);
  CHECK(arena.state->bad_deallocations.load() == 0);
}

TEST_CASE("host block pool: under pressure a checkout is short or empty, never a throw",
          "[io_exec][host_pool]")
{
  host_arena arena(8);
  host_block_pool pool(arena.mr);

  auto held = pool.checkout(5);
  REQUIRE(held.size() == 5);
  // Three blocks are left: a request for eight is cut to what can be backed.
  auto shorter = pool.checkout(8);
  CHECK(shorter.size() <= 3);
  CHECK_FALSE(shorter.empty());
  CHECK(pool.outstanding_blocks() == 5 + shorter.size());
  shorter.clear();

  auto hog = arena.hog();
  REQUIRE(arena.mr.get_available_memory() == 0);
  CHECK(pool.checkout(1).empty());
  CHECK(pool.checkout(0).empty());
  CHECK(pool.outstanding_blocks() == 5);

  // What was checked out before the pressure is untouched and still returns to the arena.
  held.clear();
  CHECK(pool.outstanding_blocks() == 0);
  CHECK(arena.mr.get_available_memory() == 5 * block);
}

TEST_CASE("host block pool: one backed window serves a longer read with the arena exhausted",
          "[io_exec][host_pool]")
{
  host_arena arena(16);
  auto pool    = std::make_shared<host_block_pool>(arena.mr, nullptr, 0, true);
  auto backend = fake_backend::create({.units = 1, .control_units = 0});
  auto copies  = std::make_shared<gated_copy_engine>(false);
  // The floor of one 8 MiB window is taken now, while the arena has room.
  auto reader =
    managed_reader::create(backend->rx_shared(),
                           copies,
                           pool,
                           {.window_bytes = 8 * block, .floor_windows = 1, .max_windows = 2});
  REQUIRE(reader->windows() == 1);
  CHECK(arena.used_blocks() == 8);

  // Everything else is taken: spill, LRU residents, another query.
  auto hog = arena.hog();
  REQUIRE(arena.mr.get_available_memory() == 0);

  // A read of three windows drains and reuses the one window it was promised.
  std::vector<std::uint8_t> device(24 * block, 0);
  managed_read request;
  request.destinations.push_back(logical_destination{range{0, 24 * block}, device.data()});
  request.kind        = copy_kind::host_to_device;
  auto operation      = reader->read(std::move(request));
  auto const deadline = std::chrono::steady_clock::now() + wait_bound;
  while (!operation->ready()) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    if (backend->rx().progress() + copies->poll() == 0) { std::this_thread::yield(); }
    CHECK(pool->outstanding_blocks() == 8);  // never a second window, never a fresh allocation
  }
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 24 * block);
  CHECK(operation->result().windows == 3);
  CHECK(holds_fake_bytes(device.data(), 0, 24 * block));
  CHECK(reader->windows() == 1);

  // The geometry survived the pressure: eight adjacent blocks went out as one 8 MiB read.
  auto const issued = backend->issued();
  REQUIRE(issued.size() == 3);
  for (auto const& op : issued) {
    CHECK(op.file.size == 8 * block);
    CHECK(op.spans == 8);
  }

  // The window is the reader's until it goes; then the arena has it back.
  operation.reset();
  reader.reset();
  CHECK(pool->outstanding_blocks() == 0);
  CHECK(arena.mr.get_available_memory() == 8 * block);
}
