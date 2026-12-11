/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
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

#include "io/rest/staging_arena.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/slab_test_upstream.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <rmm/error.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace {

using cucascade::io::rest::detail::staging_arena;
using cucascade::io::rest::detail::staging_arena_options;
using cucascade::io::rest::detail::staging_lease;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::test::scoped_allocation_counter;
using cucascade::test::slab_test_upstream;
using namespace std::chrono_literals;

constexpr std::size_t block = 64UL << 10;

/// A host resource of @p blocks blocks over a malloc upstream (no GPU needed).
struct host_pool {
  explicit host_pool(std::size_t blocks)
    : state(std::make_shared<slab_test_upstream::state>(2 * blocks * block)),
      upstream(state),
      capacity(blocks * block),
      mr(0, upstream, capacity, capacity, block, 16, 1)
  {
  }

  /// Take every block the resource has left, as another consumer under pressure would.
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

/// Four connections; per connection a floor of one block, soft four, max sixteen.
staging_arena_options options(std::size_t slots = 4)
{
  staging_arena_options o;
  o.slots       = slots;
  o.floor_bytes = block;
  o.soft_bytes  = 4 * block;
  o.max_bytes   = 16 * block;
  o.backoff_min = 1ms;
  o.backoff_max = 2ms;
  return o;
}

}  // namespace

TEST_CASE("staging arena reserves a floor per connection that no pressure can take",
          "[rest][staging_arena]")
{
  host_pool pool(64);
  staging_arena arena(pool.mr, options());
  REQUIRE(arena.slots() == 4);
  CHECK(pool.used_blocks() == 4);  // the floor, taken at construction

  auto hog = pool.hog();
  REQUIRE(pool.mr.get_available_memory() == 0);

  // Every connection asks for the largest GET with the resource empty: each still gets its
  // floor, without a throw and without a wait.
  std::vector<staging_lease> leases;
  std::set<std::byte*> seen;
  for (std::size_t i = 0; i < 4; ++i) {
    auto lease = arena.acquire(16 * block);
    REQUIRE(lease);
    CHECK(lease.size_bytes() == block);
    for (auto* b : lease.blocks()) {
      std::memset(b, static_cast<int>(i), block);  // the blocks are real, distinct memory
      CHECK(seen.insert(b).second);
    }
    leases.push_back(std::move(lease));
  }
  // A fifth lease has no connection to belong to.
  CHECK_FALSE(arena.acquire(block));
  auto const stats = arena.stats();
  CHECK(stats.leases == 4);
  CHECK(stats.short_leases == 4);
  CHECK(stats.refill_failures >= 1);
  CHECK(stats.held == 4);
  CHECK(stats.leased == 4);

  // And again, any number of times.
  leases.clear();
  for (int round = 0; round < 100; ++round) {
    auto lease = arena.acquire(16 * block);
    REQUIRE(lease);
    CHECK(lease.size_bytes() >= block);
  }
}

TEST_CASE("staging arena grows on demand, keeps soft and returns the rest when idle",
          "[rest][staging_arena]")
{
  host_pool pool(128);
  {
    staging_arena arena(pool.mr, options());
    // Four full-size GETs: the arena grows to its cap.
    std::vector<staging_lease> leases;
    for (std::size_t i = 0; i < 4; ++i) {
      auto lease = arena.acquire(16 * block);
      REQUIRE(lease);
      CHECK(lease.size_bytes() == 16 * block);
      CHECK(lease.blocks().size() == 16);
      leases.push_back(std::move(lease));
    }
    CHECK(arena.stats().held == 64);
    CHECK(arena.stats().short_leases == 0);
    CHECK(pool.used_blocks() == 64);

    // Released with the resource at ease: kept for the next GETs...
    leases.clear();
    CHECK(arena.stats().held == 64);
    CHECK(arena.above_retained());
    auto again = arena.acquire(16 * block);
    CHECK(again.size_bytes() == 16 * block);
    CHECK(arena.stats().refills >= 1);
    auto const refills = arena.stats().refills;
    again.reset();
    CHECK(arena.stats().refills == refills);  // served from what it held

    // ...until the worker idles: down to soft, which it keeps.
    arena.settle();
    CHECK(arena.stats().held == 16);
    CHECK_FALSE(arena.above_retained());
    CHECK(pool.used_blocks() == 16);
    arena.settle();
    CHECK(arena.stats().held == 16);

    // A lease is never larger than the max, whatever is asked.
    auto huge = arena.acquire(1000 * block);
    CHECK(huge.size_bytes() == arena.max_lease_bytes());
  }
  // Everything goes back with the arena.
  CHECK(pool.used_blocks() == 0);
  CHECK(pool.state->bad_deallocations.load() == 0);
}

TEST_CASE("staging arena shares what it holds evenly while the resource is short",
          "[rest][staging_arena]")
{
  host_pool pool(64);
  staging_arena arena(pool.mr, options());
  // Grow to soft (four blocks per connection), then let another consumer take the rest.
  {
    std::vector<staging_lease> leases;
    for (std::size_t i = 0; i < 4; ++i) {
      leases.push_back(arena.acquire(4 * block));
    }
  }
  REQUIRE(arena.stats().held == 16);
  auto hog = pool.hog();

  // First come, first served would give the first GET 13 blocks and the others one each.
  std::vector<staging_lease> leases;
  for (std::size_t i = 0; i < 4; ++i) {
    auto lease = arena.acquire(16 * block);
    REQUIRE(lease);
    CHECK(lease.size_bytes() == 4 * block);
    leases.push_back(std::move(lease));
  }
  CHECK(arena.stats().held == 16);
}

TEST_CASE("staging arena keeps what it holds when its own growth is refused",
          "[rest][staging_arena]")
{
  // A refusal is this arena wanting more, not anyone wanting what it has: nothing goes back,
  // and its connections settle at an even share of what it holds.
  host_pool pool(64);
  staging_arena arena(pool.mr, options());
  std::vector<staging_lease> leases;
  for (std::size_t i = 0; i < 2; ++i) {
    leases.push_back(arena.acquire(16 * block));
    REQUIRE(leases.back().size_bytes() == 16 * block);
  }
  auto hog           = pool.hog();
  auto const held    = arena.stats().held;
  auto const refused = arena.stats().refill_failures;
  REQUIRE(held >= 34);  // two full leases and the floor of the other two connections
  // The next two find the resource empty and get what is left for them, at least the floor.
  for (std::size_t i = 0; i < 2; ++i) {
    leases.push_back(arena.acquire(16 * block));
    REQUIRE(leases.back());
    CHECK(leases.back().size_bytes() >= block);
  }
  CHECK(arena.stats().refill_failures > refused);
  leases.clear();
  CHECK(arena.stats().held == held);
  CHECK(arena.stats().returned == 0);
  // First in, first out, as a worker's GETs go: each connection's next GET gets an even share
  // (held / 4), whatever its previous one had.
  for (std::size_t i = 0; i < 4; ++i) {
    leases.push_back(arena.acquire(16 * block));
  }
  for (int round = 0; round < 8; ++round) {
    leases.erase(leases.begin());
    leases.push_back(arena.acquire(16 * block));
  }
  for (auto const& lease : leases) {
    CHECK(lease.blocks().size() == held / 4);
  }
  CHECK(arena.stats().held == held);
}

TEST_CASE("staging arena trims to the floor on demand and pauses its growth",
          "[rest][staging_arena]")
{
  host_pool pool(128);
  staging_arena arena(pool.mr, options());
  {
    std::vector<staging_lease> leases;
    for (std::size_t i = 0; i < 4; ++i) {
      leases.push_back(arena.acquire(16 * block));
    }
  }
  REQUIRE(arena.stats().held == 64);

  SECTION("nothing leased: everything above the floor goes back at once")
  {
    arena.trim(/*to_floor=*/true);
    CHECK(arena.stats().held == 4);
    CHECK(pool.used_blocks() == 4);
    // Growth is paused: the next GET lives on the floor rather than take the memory back.
    auto lease = arena.acquire(16 * block);
    CHECK(lease.size_bytes() == block);
    lease.reset();
    // After the pause the arena grows again.
    std::this_thread::sleep_for(20ms);
    auto later = arena.acquire(16 * block);
    CHECK(later.size_bytes() == 16 * block);
  }
  SECTION("leased blocks go back as their leases do")
  {
    auto a = arena.acquire(16 * block);
    auto b = arena.acquire(16 * block);
    arena.trim(/*to_floor=*/true);
    // Two connections without a lease keep their floor; the leased 32 cannot go yet.
    CHECK(arena.stats().held == 34);
    a.reset();
    CHECK(arena.stats().held == 19);  // three connections without a lease, and b's sixteen
    b.reset();
    CHECK(arena.stats().held == 4);
    CHECK(pool.used_blocks() == 4);
  }
  SECTION("to soft")
  {
    arena.trim(/*to_floor=*/false);
    CHECK(arena.stats().held == 16);
  }
}

TEST_CASE("staging arena returns what it holds above soft when a peer is refused",
          "[rest][staging_arena]")
{
  // Two workers over one resource.  Arenas do not hand blocks to each other: the one that is
  // short says so through the shared counter, and the other gives its surplus back.
  host_pool pool(96);
  std::atomic<std::uint64_t> pressure{0};
  auto o     = options();
  o.pressure = &pressure;
  staging_arena large(pool.mr, o);
  staging_arena small(pool.mr, o);
  {
    std::vector<staging_lease> burst;
    for (std::size_t i = 0; i < 4; ++i) {
      burst.push_back(large.acquire(16 * block));
      REQUIRE(burst.back().size_bytes() == 16 * block);
    }
  }
  REQUIRE(large.stats().held == 64);  // kept after the burst: the resource was at ease
  auto hog = pool.hog();

  // `small` now wants more than its floor and the resource has nothing.
  auto starved = small.acquire(16 * block);
  CHECK(starved.size_bytes() == block);
  CHECK(pressure.load() == 1);
  starved.reset();
  CHECK(pressure.load() == 1);  // its own refusal is no news to it

  SECTION("the peer notices at its next lease")
  {
    auto lease = large.acquire(block);
    CHECK(large.stats().held == 16);
  }
  SECTION("or when its worker looks")
  {
    large.heed();
    CHECK(large.stats().held == 16);
  }
  CHECK(large.stats().refill_failures == 0);
  CHECK(pressure.load() == 1);  // heeding is not a refusal: no echo
  CHECK(pool.mr.get_available_memory() == 48 * block);

  // After its pause `small` grows into what `large` gave back.
  std::this_thread::sleep_for(20ms);
  std::vector<staging_lease> leases;
  for (std::size_t i = 0; i < 3; ++i) {
    leases.push_back(small.acquire(16 * block));
    CHECK(leases.back().size_bytes() == 16 * block);
  }
}

TEST_CASE("staging arena lets go of what it has not needed lately", "[rest][staging_arena]")
{
  host_pool pool(128);
  auto o         = options();
  o.decay_window = 100ms;
  staging_arena arena(pool.mr, o);
  auto const start = std::chrono::steady_clock::now();
  {
    std::vector<staging_lease> burst;
    for (std::size_t i = 0; i < 4; ++i) {
      burst.push_back(arena.acquire(16 * block));
    }
  }
  REQUIRE(arena.stats().held == 64);

  // The worker stays busy, with GETs of six blocks on two connections: it needs 14 at once
  // (twelve leased and the floor of the two other connections).
  auto const work = [&] {
    auto a = arena.acquire(6 * block);
    auto b = arena.acquire(6 * block);
    CHECK(a.size_bytes() == 6 * block);
    CHECK(b.size_bytes() == 6 * block);
  };
  work();
  arena.decay(start + 50ms);  // within the window: nothing yet
  CHECK(arena.stats().held == 64);
  arena.decay(start + 100ms);  // the burst was in this window
  CHECK(arena.stats().held == 64);
  work();
  arena.decay(start + 200ms);  // and counts for one more
  CHECK(arena.stats().held == 64);
  work();
  arena.decay(start + 300ms);  // two windows without it: down to soft, not to the 14
  CHECK(arena.stats().held == 16);
  CHECK(pool.used_blocks() == 16);

  SECTION("above soft it keeps what it uses")
  {
    std::vector<staging_lease> steady;
    for (std::size_t i = 0; i < 4; ++i) {
      steady.push_back(arena.acquire(10 * block));  // 40 at once
      REQUIRE(steady.back().size_bytes() == 10 * block);
    }
    steady.clear();
    {
      auto spike = arena.acquire(16 * block);
      auto more  = arena.acquire(16 * block);
      auto most  = arena.acquire(16 * block);  // 48 leased + one floor = 49 at once
    }
    REQUIRE(arena.stats().held > 40);
    for (int i = 4; i <= 6; ++i) {
      std::vector<staging_lease> again;
      for (std::size_t k = 0; k < 4; ++k) {
        again.push_back(arena.acquire(10 * block));
      }
      again.clear();
      arena.decay(start + i * 100ms);
    }
    CHECK(arena.stats().held == 40);
  }
}

TEST_CASE("staging arena acquires and releases without allocating", "[rest][staging_arena]")
{
  host_pool pool(128);
  staging_arena arena(pool.mr, options());
  {
    std::vector<staging_lease> warm;
    for (std::size_t i = 0; i < 4; ++i) {
      warm.push_back(arena.acquire(16 * block));
    }
  }
  std::vector<staging_lease> leases(4);
  scoped_allocation_counter counter;
  for (int round = 0; round < 1000; ++round) {
    for (auto& lease : leases) {
      lease = arena.acquire(16 * block);
    }
    for (auto& lease : leases) {
      lease.reset();
    }
  }
  CHECK(counter.count() == 0);
  CHECK(arena.stats().leases == 4004);
}

TEST_CASE("staging arena lets a lease outlive its connection only when the floor is covered",
          "[rest][staging_arena]")
{
  host_pool pool(16);
  staging_arena arena(pool.mr, options(2));
  auto a = arena.acquire(block);
  auto b = arena.acquire(block);
  REQUIRE(a);
  REQUIRE(b);
  CHECK_FALSE(arena.acquire(block));  // both connections taken

  SECTION("the resource can cover the freed connection's floor")
  {
    REQUIRE(arena.detach(a));
    CHECK_FALSE(arena.detach(a));   // once
    auto c = arena.acquire(block);  // a's connection serves the next GET
    REQUIRE(c);
    CHECK(c.size_bytes() >= block);
    a.reset();
    c.reset();
    b.reset();
    CHECK(arena.stats().leased == 0);
  }
  SECTION("it cannot: the lease stays attached")
  {
    auto hog = pool.hog();
    CHECK_FALSE(arena.detach(a));
    CHECK_FALSE(arena.acquire(block));
    a.reset();
    CHECK(arena.acquire(block));
  }
}

TEST_CASE("staging arena rounds its bounds to whole blocks", "[rest][staging_arena]")
{
  host_pool pool(64);
  auto o        = options(2);
  o.floor_bytes = 3 * block + 1;  // four blocks
  o.soft_bytes  = block;          // below the floor: raised to it
  o.max_bytes   = 6 * block;
  staging_arena arena(pool.mr, o);
  CHECK(arena.stats().held == 8);
  CHECK(arena.max_lease_bytes() == 6 * block);
  // A GET smaller than the floor still holds the whole floor of its connection.
  auto small = arena.acquire(1);
  CHECK(small.size_bytes() == 4 * block);
  auto hog   = pool.hog();
  auto other = arena.acquire(6 * block);
  CHECK(other.size_bytes() == 4 * block);
}

TEST_CASE("staging arena runs on the connections a short resource can cover",
          "[rest][staging_arena]")
{
  SECTION("some")
  {
    host_pool pool(16);
    auto hog   = pool.mr.allocate_multiple_blocks(13 * block);
    auto arena = std::make_unique<staging_arena>(pool.mr, options(8));
    CHECK(arena->slots() == 3);
    std::vector<staging_lease> leases;
    for (std::size_t i = 0; i < 3; ++i) {
      leases.push_back(arena->acquire(16 * block));
      CHECK(leases.back().size_bytes() == block);
    }
    CHECK_FALSE(arena->acquire(block));
    leases.clear();
    arena.reset();
    CHECK(pool.used_blocks() == 13);
  }
  SECTION("none")
  {
    host_pool pool(16);
    auto hog = pool.hog();
    CHECK_THROWS_AS(staging_arena(pool.mr, options(8)), rmm::out_of_memory);
    hog.reset();
    CHECK(pool.used_blocks() == 0);
  }
  SECTION("bad options")
  {
    host_pool pool(16);
    CHECK_THROWS_AS(staging_arena(pool.mr, options(0)), std::invalid_argument);
    auto o        = options();
    o.floor_bytes = 0;
    CHECK_THROWS_AS(staging_arena(pool.mr, o), std::invalid_argument);
  }
}
