/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "utils/allocation_counter.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/io/cache/types.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace {

using cucascade::io::cache::buffer_pool;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::memory::memory_reservation_manager;
using cucascade::memory::memory_space_config;
using cucascade::memory::Tier;
using cucascade::test::malloc_host_space_config;
using cucascade::test::scoped_allocation_counter;

constexpr std::size_t chunk           = 64UL << 10;
constexpr std::size_t blocks_per_pool = 4;
constexpr std::size_t arena_capacity  = 64 * chunk;
constexpr std::size_t arena_floor     = 2 * chunk;  ///< Each arena's prefetching floor

/// Two HOST arenas, ids 0 and 1, each starting with one pool of @c blocks_per_pool chunks.
std::unique_ptr<memory_reservation_manager> two_arena_memory()
{
  std::vector<memory_space_config> configs;
  for (int const id : {0, 1}) {
    configs.emplace_back(malloc_host_space_config(id, arena_capacity, chunk, blocks_per_pool));
  }
  return std::make_unique<memory_reservation_manager>(std::move(configs));
}

fixed_size_host_memory_resource& arena_mr(memory_reservation_manager& memory, int id)
{
  auto* space = memory.get_memory_space(Tier::HOST, id);
  REQUIRE(space != nullptr);
  auto* mr = space->get_memory_resource_of<Tier::HOST>();
  REQUIRE(mr != nullptr);
  return *mr;
}

}  // namespace

TEST_CASE("deallocate_bulk returns chunks to their own arena without allocating",
          "[cache][buffer_pool]")
{
  auto memory = two_arena_memory();
  buffer_pool pool(*memory, static_cast<double>(arena_floor) / static_cast<double>(arena_capacity));
  auto& a = arena_mr(*memory, 0);
  auto& b = arena_mr(*memory, 1);
  REQUIRE(pool.chunk_size() == chunk);
  REQUIRE(pool.prefetching_floor_bytes() == 2 * arena_floor);
  // The floor is policy, not a reservation: an empty cache charges its HOST spaces nothing.
  REQUIRE(a.get_total_allocated_bytes() == 0);
  REQUIRE(b.get_total_allocated_bytes() == 0);

  // A grows pool by pool while every earlier chunk is still out; B stays under its floor.
  std::vector<std::byte*> a_chunks;
  for (int round = 0; round < 3; ++round) {
    auto taken = pool.allocate_bulk_from(blocks_per_pool, 0);
    REQUIRE(taken.size() == blocks_per_pool);
    a_chunks.insert(a_chunks.end(), taken.begin(), taken.end());
  }
  auto b_chunks = pool.allocate_bulk_from(1, 1);
  REQUIRE(b_chunks.size() == 1);

  auto const n_a    = a_chunks.size();
  auto const b_free = b.get_free_blocks();
  REQUIRE(a.get_total_blocks() == n_a);
  REQUIRE(a.get_free_blocks() == 0);
  REQUIRE(a.get_total_allocated_bytes() == n_a * chunk);
  REQUIRE(b.get_total_allocated_bytes() == chunk);  // charged as held, floor or not
  REQUIRE(pool.releasable_bytes(0) == n_a * chunk - arena_floor);
  REQUIRE(pool.releasable_bytes(1) == 0);
  // Per arena: A's surplus does not license taking B below its floor.
  REQUIRE(pool.chunks_above_floor() == n_a - arena_floor / chunk);
  REQUIRE(pool.total_allocated_chunks() == n_a + 1);

  std::size_t allocations = 0;
  {
    scoped_allocation_counter counter;
    pool.deallocate_bulk(std::span<std::byte* const>(a_chunks), 0);
    allocations = counter.count();
  }
  CHECK(allocations == 0);
  // Every chunk is back on A's free list and A is charged nothing.
  CHECK(a.get_free_blocks() == n_a);
  CHECK(a.get_total_blocks() == n_a);
  CHECK(a.get_total_allocated_bytes() == 0);
  CHECK(pool.releasable_bytes(0) == 0);
  // B is untouched.
  CHECK(b.get_free_blocks() == b_free);
  CHECK(b.get_total_allocated_bytes() == chunk);
  CHECK(pool.total_allocated_chunks() == 1);

  // B's chunk was under B's floor but charged all the same, so handing it back credits B.  The
  // vector overload takes the same path and consumes its list.
  {
    scoped_allocation_counter counter;
    pool.deallocate_bulk(std::move(b_chunks), 1);
    allocations = counter.count();
  }
  CHECK(allocations == 0);
  CHECK(b_chunks.empty());  // NOLINT(bugprone-use-after-move): documented to leave it empty
  CHECK(b.get_free_blocks() == b_free + 1);
  CHECK(b.get_total_allocated_bytes() == 0);
  CHECK(a.get_free_blocks() == n_a);
  CHECK(pool.total_allocated_chunks() == 0);
  CHECK(pool.releasable_bytes() == 0);
}
