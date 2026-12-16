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

// fixed_size_host_memory_resource slabs: concurrency stress, slab release (explicit, automatic,
// deferred), compaction, oversized requests, allocation-free returns, and the
// pinned_host_mempool node view as upstream.
//
// Memory: small geometries (16-64 KiB blocks, 16 per slab), every upstream byte-capped; the
// largest test holds at most a few tens of MiB.

#include "utils/allocation_counter.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/slab_test_upstream.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace cucascade::memory;
using cucascade::test::scoped_allocation_counter;
using cucascade::test::slab_test_upstream;

namespace {

constexpr std::size_t kib = std::size_t{1} << 10;
constexpr std::size_t mib = std::size_t{1} << 20;

/// One HOST space (id 0) over a slab_test_upstream, so tests can make reservations.
struct host_space {
  host_space(std::size_t block_size,
             std::size_t pool_size,
             std::size_t initial_pools,
             std::size_t capacity,
             std::size_t upstream_cap)
    : state(std::make_shared<slab_test_upstream::state>(upstream_cap))
  {
    host_memory_space_config config;
    config.numa_id                    = 0;
    config.memory_capacity            = capacity;
    config.reservation_limit_fraction = 1.0;
    config.block_size                 = block_size;
    config.pool_size                  = pool_size;
    config.initial_number_pools       = initial_pools;
    config.mr_factory_fn              = [s = state](int, std::size_t) {
      return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{slab_test_upstream{s}};
    };
    std::vector<memory_space_config> configs;
    configs.emplace_back(config);
    manager = std::make_unique<memory_reservation_manager>(std::move(configs));
    space   = manager->get_memory_space(Tier::HOST, 0);
    mr      = space->get_memory_resource_of<Tier::HOST>();
  }

  [[nodiscard]] std::unique_ptr<reservation> reserve(std::size_t bytes)
  {
    auto arena = mr->reserve(bytes);
    if (!arena) { return nullptr; }
    return reservation::create(*space, std::move(arena));
  }

  std::shared_ptr<slab_test_upstream::state> state;
  std::unique_ptr<memory_reservation_manager> manager;
  memory_space* space{nullptr};
  fixed_size_host_memory_resource* mr{nullptr};
};

/// Blocks currently handed out, to catch a block handed out twice.  Striped to keep the test's
/// own locking from serializing the threads under test.
class live_set {
 public:
  bool insert(std::byte* p)
  {
    auto& s = stripe(p);
    std::lock_guard lock(s.mutex);
    return s.blocks.insert(p).second;
  }

  bool erase(std::byte* p)
  {
    auto& s = stripe(p);
    std::lock_guard lock(s.mutex);
    return s.blocks.erase(p) == 1;
  }

  [[nodiscard]] std::size_t size()
  {
    std::size_t n = 0;
    for (auto& s : _stripes) {
      std::lock_guard lock(s.mutex);
      n += s.blocks.size();
    }
    return n;
  }

 private:
  struct stripe_t {
    std::mutex mutex;
    std::unordered_set<std::byte*> blocks;
  };

  stripe_t& stripe(std::byte* p)
  {
    return _stripes[(reinterpret_cast<std::uintptr_t>(p) >> 10) % _stripes.size()];
  }

  std::array<stripe_t, 64> _stripes;
};

/// Failures seen on worker threads (Catch2 assertions are not thread-safe).
struct failures {
  std::atomic<std::size_t> count{0};
  std::mutex mutex;
  std::string first;

  void add(std::string const& what)
  {
    if (count.fetch_add(1) == 0) {
      std::lock_guard lock(mutex);
      first = what;
    }
  }
};

void write_tag(std::byte* block, std::uint64_t tag) { std::memcpy(block, &tag, sizeof(tag)); }

[[nodiscard]] std::uint64_t read_tag(std::byte const* block)
{
  std::uint64_t tag = 0;
  std::memcpy(&tag, block, sizeof(tag));
  return tag;
}

/// Sorted copy of an allocation's blocks.
[[nodiscard]] std::vector<std::byte*> sorted_blocks(
  fixed_size_host_memory_resource::multiple_blocks_allocation& a)
{
  std::vector<std::byte*> v(a.get_blocks().begin(), a.get_blocks().end());
  std::sort(v.begin(), v.end());
  return v;
}

[[nodiscard]] bool contiguous(std::vector<std::byte*> const& sorted, std::size_t block_size)
{
  for (std::size_t i = 1; i < sorted.size(); ++i) {
    if (static_cast<std::size_t>(sorted[i] - sorted[i - 1]) != block_size) { return false; }
  }
  return true;
}

enum class stress_mode { plain, reservations, explicit_release, automatic_release };

}  // namespace

TEST_CASE("Concurrent allocation and return never hand out a block twice nor lose one",
          "[fixed_size_host_mr][stress]")
{
  auto const mode = GENERATE(stress_mode::plain,
                             stress_mode::reservations,
                             stress_mode::explicit_release,
                             stress_mode::automatic_release);
  INFO("mode " << static_cast<int>(mode));
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;  // 256 KiB slabs
  constexpr std::size_t capacity   = 96 * mib;
  constexpr std::size_t threads    = 16;
  constexpr std::size_t ops        = 20000;
  host_space h(block_size, pool_size, 1, capacity, 128 * mib);
  auto& mr = *h.mr;
  if (mode == stress_mode::automatic_release) {
    mr.set_slab_release_policy({true, 0, std::size_t{1}});
  }

  live_set live;
  failures fail;
  std::atomic<std::size_t> out_of_memory{0};
  std::atomic<bool> stop_releaser{false};

  struct held_allocation {
    fixed_multiple_blocks_allocation allocation;
    std::uint64_t tag;
    reservation* res;  ///< what it was allocated under (null: none, or released since)
  };
  std::vector<std::vector<held_allocation>> held(threads);
  std::vector<std::unique_ptr<reservation>> reservations(threads);

  auto worker = [&](std::size_t t) {
    std::mt19937_64 rng(0x5EED + t);
    auto& mine                  = held[t];
    auto& res                   = reservations[t];
    bool const use_reservations = mode == stress_mode::reservations && t % 4 != 3;
    if (use_reservations) { res = h.reserve(16 * block_size); }

    auto verify_and_forget = [&](held_allocation& a, std::size_t from) {
      auto blocks = a.allocation->get_blocks();
      for (std::size_t j = from; j < blocks.size(); ++j) {
        if (read_tag(blocks[j]) != (a.tag ^ j)) { fail.add("block pattern overwritten"); }
        if (!live.erase(blocks[j])) { fail.add("live block missing from the live set"); }
      }
      if (!blocks.empty() &&
          !h.state->is_live(blocks[from < blocks.size() ? from : 0], block_size)) {
        fail.add("held block lies outside every live slab");
      }
    };

    for (std::size_t i = 0; i < ops; ++i) {
      if (use_reservations && rng() % 300 == 0) {
        // Release the reservation while allocations made under it live on.
        for (auto& a : mine) {
          if (a.res == res.get()) { a.res = nullptr; }
        }
        res = h.reserve(16 * block_size);
      }
      if (mine.size() < 4 && (mine.empty() || rng() % 2 == 0)) {
        std::size_t const n = 1 + rng() % 64;
        reservation* r      = use_reservations ? res.get() : nullptr;
        fixed_multiple_blocks_allocation a;
        try {
          a = mr.allocate_multiple_blocks(n * block_size, r);
        } catch (rmm::out_of_memory const&) {
          out_of_memory.fetch_add(1);
          continue;
        } catch (std::exception const& e) {
          fail.add(std::string("allocation threw: ") + e.what());
          continue;
        }
        if (a->size() != n) { fail.add("wrong block count"); }
        std::uint64_t const tag = (std::uint64_t{t} << 48) | (std::uint64_t{i} << 8);
        auto blocks             = a->get_blocks();
        for (std::size_t j = 0; j < blocks.size(); ++j) {
          if (!live.insert(blocks[j])) { fail.add("block handed out twice"); }
          write_tag(blocks[j], tag ^ j);
        }
        mine.push_back({std::move(a), tag, r});
      } else {
        std::size_t const k = rng() % mine.size();
        auto& a             = mine[k];
        switch (rng() % 4) {
          case 0: {  // trim to a part, keep the rest for later
            std::size_t const keep = a.allocation->size() / 2;
            verify_and_forget(a, keep);
            a.allocation->trim_to(keep * block_size);
            if (keep > 0) { continue; }
            break;
          }
          case 1: {  // release the blocks and return them by hand
            verify_and_forget(a, 0);
            auto blocks = a.allocation->release_blocks();
            mr.return_blocks(blocks, a.res);
            break;
          }
          default: verify_and_forget(a, 0); break;
        }
        mine.erase(mine.begin() + static_cast<std::ptrdiff_t>(k));
      }
    }
  };

  std::vector<std::thread> pool;
  std::thread releaser;
  if (mode == stress_mode::explicit_release) {
    releaser = std::thread([&] {
      std::mt19937_64 rng(42);
      while (!stop_releaser.load()) {
        mr.release_free_slabs(rng() % 2 == 0 ? 0 : 4 * pool_size * block_size);
        if (rng() % 8 == 0) {
          auto const stats = mr.get_slab_stats();
          if (stats.occupancy_histogram.size() != pool_size + 1) { fail.add("bad histogram"); }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    });
  }
  for (std::size_t t = 0; t < threads; ++t) {
    pool.emplace_back(worker, t);
  }
  for (auto& t : pool) {
    t.join();
  }
  stop_releaser.store(true);
  if (releaser.joinable()) { releaser.join(); }

  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  CHECK(h.state->bad_deallocations.load() == 0);

  // Quiescent: every block is either free or held, none is both.
  std::size_t held_blocks = 0;
  for (auto& mine : held) {
    for (auto& a : mine) {
      held_blocks += a.allocation->size();
    }
  }
  CHECK(live.size() == held_blocks);
  CHECK(mr.get_free_blocks() + held_blocks == mr.get_total_blocks());
  auto const stats = mr.get_slab_stats();
  CHECK(stats.mapped_slabs * pool_size == mr.get_total_blocks());
  CHECK(stats.bytes_held == h.state->current_live_bytes());
  std::size_t histogram_live  = 0;
  std::size_t histogram_slabs = 0;
  for (std::size_t i = 0; i < stats.occupancy_histogram.size(); ++i) {
    histogram_live += i * stats.occupancy_histogram[i];
    histogram_slabs += stats.occupancy_histogram[i];
  }
  CHECK(histogram_live == held_blocks);
  CHECK(histogram_slabs == stats.mapped_slabs);
  // The run exercised what it is meant to: growth, and releases where they are on.
  UNSCOPED_INFO("slabs grown " << stats.slabs_grown << ", released " << stats.slabs_released
                               << ", out of memory " << out_of_memory.load()
                               << ", peak upstream bytes " << h.state->peak_live_bytes);
  CHECK(stats.slabs_grown > 8);
  if (mode == stress_mode::explicit_release || mode == stress_mode::automatic_release) {
    CHECK(stats.slabs_released > 0);
  } else {
    CHECK(stats.slabs_released == 0);
  }

  // Give everything back; the accounting returns to zero.
  for (std::size_t t = 0; t < threads; ++t) {
    for (auto& a : held[t]) {
      auto blocks = a.allocation->get_blocks();
      for (std::size_t j = 0; j < blocks.size(); ++j) {
        CHECK(read_tag(blocks[j]) == (a.tag ^ j));
      }
    }
    held[t].clear();
  }
  reservations.clear();
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_active_reservation_count() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());

  // No block was lost: all free blocks can be taken at once, all distinct, without growing.
  auto const total = mr.get_total_blocks();
  if (total * block_size <= capacity) {
    auto all = mr.allocate_multiple_blocks(total * block_size);
    std::set<std::byte*> distinct(all->get_blocks().begin(), all->get_blocks().end());
    CHECK(distinct.size() == total);
    CHECK(mr.get_total_blocks() == total);
    for (auto* b : distinct) {
      CHECK(h.state->is_live(b, block_size));
    }
  }
  CHECK(mr.release_free_slabs(0) == total * block_size);
  CHECK(mr.get_total_blocks() == 0);
  CHECK(h.state->live_count() == 0);
  CHECK(h.state->bad_deallocations.load() == 0);
}

TEST_CASE("Releasing after everything is freed gives every slab back upstream",
          "[fixed_size_host_mr][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(32 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 16 * mib, 16 * mib, block_size, pool_size, 2);
  CHECK_FALSE(mr.get_slab_release_policy().enabled);  // off by default
  CHECK(mr.get_slab_release_policy().min_slabs == std::size_t{2});

  auto all = mr.allocate_multiple_blocks(6 * slab_bytes);  // two initial slabs, four grown
  REQUIRE(mr.get_total_blocks() == 6 * pool_size);
  REQUIRE(state->live_count() == 6);
  std::set<std::uintptr_t> bases;
  {
    std::lock_guard lock(state->mutex);
    for (auto const& [base, entry] : state->live) {
      bases.insert(base);
    }
  }
  all.reset();
  CHECK(state->live_count() == 6);  // the policy is off: freeing releases nothing
  CHECK(mr.get_free_blocks() == 6 * pool_size);

  CHECK(mr.release_free_slabs(0) == 6 * slab_bytes);
  CHECK(state->live_count() == 0);
  CHECK(state->bad_deallocations.load() == 0);
  std::set<std::uintptr_t> released;
  for (auto const& [base, bytes] : state->deallocations) {
    CHECK(bytes == slab_bytes);
    released.insert(base);
  }
  CHECK(released == bases);
  CHECK(mr.get_total_blocks() == 0);
  CHECK(mr.get_free_blocks() == 0);
  auto const stats = mr.get_slab_stats();
  CHECK(stats.slabs_grown == 6);
  CHECK(stats.slabs_released == 6);
  CHECK(stats.mapped_slabs == 0);
  CHECK(stats.bytes_held == 0);

  // The resource grows again afterwards.
  auto again = mr.allocate_multiple_blocks(3 * block_size);
  CHECK(again->size() == 3);
  CHECK(mr.get_total_blocks() == pool_size);
  CHECK(state->live_count() == 1);
}

TEST_CASE("Only completely free slabs are released, the rightmost first",
          "[fixed_size_host_mr][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(32 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 16 * mib, 16 * mib, block_size, pool_size, 5);

  // One allocation per slab, left to right.
  std::vector<fixed_multiple_blocks_allocation> per_slab;
  for (std::size_t s = 0; s < 5; ++s) {
    per_slab.push_back(mr.allocate_multiple_blocks(slab_bytes));
    auto blocks = sorted_blocks(*per_slab.back());
    REQUIRE(contiguous(blocks, block_size));
  }
  REQUIRE(mr.get_free_blocks() == 0);
  // Slabs 1 and 3 keep one live block each, with a pattern.
  per_slab[1]->trim_to(block_size);
  per_slab[3]->trim_to(block_size);
  write_tag(per_slab[1]->get_blocks()[0], 0x1111);
  write_tag(per_slab[3]->get_blocks()[0], 0x3333);
  per_slab[0].reset();
  per_slab[2].reset();
  per_slab[4].reset();

  auto stats = mr.get_slab_stats();
  CHECK(stats.fully_free_slabs == 3);
  CHECK(stats.occupancy_histogram[0] == 3);
  CHECK(stats.occupancy_histogram[1] == 2);

  // 78 blocks are free.  Keeping 46 of them releases the two rightmost free slabs (4, then 2).
  CHECK(mr.release_free_slabs(pool_size * block_size + 2 * (pool_size - 1) * block_size) ==
        2 * slab_bytes);
  CHECK(mr.get_total_blocks() == 3 * pool_size);
  CHECK(mr.release_free_slabs(0) == slab_bytes);
  CHECK(mr.get_total_blocks() == 2 * pool_size);
  CHECK(state->live_count() == 2);
  CHECK(read_tag(per_slab[1]->get_blocks()[0]) == 0x1111);
  CHECK(read_tag(per_slab[3]->get_blocks()[0]) == 0x3333);
  CHECK(state->is_live(per_slab[1]->get_blocks()[0], block_size));
  CHECK(state->is_live(per_slab[3]->get_blocks()[0], block_size));
  CHECK(mr.get_free_blocks() == 2 * (pool_size - 1));

  // Once their last blocks go, they can go too.
  per_slab.clear();
  CHECK(mr.release_free_slabs(0) == 2 * slab_bytes);
  CHECK(state->live_count() == 0);
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("The automatic release policy releases slabs a return frees",
          "[fixed_size_host_mr][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(32 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 16 * mib, 16 * mib, block_size, pool_size, 1);
  // Keep one slab's worth of free blocks and never fewer than the initial slab.
  mr.set_slab_release_policy({true, slab_bytes, std::nullopt});
  auto const policy = mr.get_slab_release_policy();
  CHECK(policy.enabled);
  CHECK(policy.retain_free_bytes == slab_bytes);
  CHECK(policy.min_slabs == std::size_t{1});

  std::vector<fixed_multiple_blocks_allocation> per_slab;
  for (std::size_t s = 0; s < 6; ++s) {
    per_slab.push_back(mr.allocate_multiple_blocks(slab_bytes));
  }
  REQUIRE(state->live_count() == 6);
  per_slab[5].reset();  // one free slab: kept (retain one slab's worth)
  CHECK(state->live_count() == 6);
  per_slab[4].reset();  // two free: one goes
  CHECK(state->live_count() == 5);
  per_slab[1]->trim_to(block_size);  // not completely free: nothing to release
  CHECK(state->live_count() == 5);
  per_slab.clear();
  // Everything free: down to the initial slab.
  CHECK(state->live_count() == 1);
  CHECK(mr.get_total_blocks() == pool_size);
  CHECK(mr.get_free_blocks() == pool_size);
  CHECK(state->bad_deallocations.load() == 0);

  mr.set_slab_release_policy({});
  auto a = mr.allocate_multiple_blocks(3 * slab_bytes);
  a.reset();
  CHECK(state->live_count() == 3);  // off again
}

TEST_CASE("Allocation packs live blocks to the left so that slabs on the right drain",
          "[fixed_size_host_mr][compaction]")
{
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t n_slabs    = 64;
  constexpr std::size_t n_blocks   = n_slabs * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(32 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, 32 * mib, 32 * mib, block_size, pool_size, n_slabs);

  std::mt19937_64 rng(7);
  std::vector<fixed_multiple_blocks_allocation> live;
  for (std::size_t i = 0; i < n_blocks; ++i) {
    live.push_back(mr.allocate_multiple_blocks(block_size));
  }
  // Free a random 75 %.
  std::shuffle(live.begin(), live.end(), rng);
  live.resize(n_blocks / 4);
  std::size_t const minimal = (live.size() + pool_size - 1) / pool_size;
  auto const after_free     = mr.get_slab_stats();

  // Churn at that level: free a random live block, allocate one.
  for (std::size_t op = 0; op < 20 * n_blocks; ++op) {
    std::size_t const k = rng() % live.size();
    std::swap(live[k], live.back());
    live.pop_back();
    live.push_back(mr.allocate_multiple_blocks(block_size));
  }
  auto const after_churn = mr.get_slab_stats();
  INFO("fully free slabs: " << after_free.fully_free_slabs << " after freeing, "
                            << after_churn.fully_free_slabs << " after churn; minimal slabs "
                            << minimal << " of " << n_slabs);
  CHECK(after_churn.fully_free_slabs > after_free.fully_free_slabs);
  CHECK(after_churn.fully_free_slabs + minimal + 2 >= n_slabs);  // nearly perfect packing

  auto const released = mr.release_free_slabs(0);
  CHECK(released == after_churn.fully_free_slabs * pool_size * block_size);
  CHECK(mr.get_slab_stats().mapped_slabs <= minimal + 2);
  CHECK(mr.get_free_blocks() + live.size() == mr.get_total_blocks());
  live.clear();
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE(
  "The automatic policy by default keeps a slab, so churn at a slab boundary does not "
  "release and regrow",
  "[fixed_size_host_mr][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(16 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 8 * mib, 8 * mib, block_size, pool_size, 1);
  CHECK(mr.get_slab_release_policy().retain_free_bytes == slab_bytes);  // resolved default

  fixed_size_host_memory_resource::slab_release_policy on;
  on.enabled = true;
  mr.set_slab_release_policy(on);
  auto const policy = mr.get_slab_release_policy();
  CHECK(policy.enabled);
  CHECK(policy.retain_free_bytes == slab_bytes);
  CHECK(policy.min_slabs == std::size_t{1});

  auto full = mr.allocate_multiple_blocks(slab_bytes);  // the initial slab, all of it
  for (int i = 0; i < 1000; ++i) {
    auto one = mr.allocate_multiple_blocks(block_size);  // the first block of a second slab
    one.reset();                                         // which is completely free again
  }
  auto stats = mr.get_slab_stats();
  CHECK(stats.slabs_grown == 2);
  CHECK(stats.slabs_released == 0);
  CHECK(state->live_count() == 2);

  // With nothing retained, every cycle releases the slab and the next one grows it again.
  on.retain_free_bytes = 0;
  mr.set_slab_release_policy(on);
  for (int i = 0; i < 10; ++i) {
    auto one = mr.allocate_multiple_blocks(block_size);
    one.reset();
  }
  stats = mr.get_slab_stats();
  CHECK(stats.slabs_released == 10);
  CHECK(stats.slabs_grown == 11);
  CHECK(state->live_count() == 1);
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("A release the returning thread could not run is run by the thread growing",
          "[fixed_size_host_mr][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(16 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 8 * mib, 8 * mib, block_size, pool_size, 3);

  auto x = mr.allocate_multiple_blocks(slab_bytes);  // slab 0
  auto y = mr.allocate_multiple_blocks(slab_bytes);  // slab 1
  auto z = mr.allocate_multiple_blocks(slab_bytes);  // slab 2
  REQUIRE(mr.get_free_blocks() == 0);
  // On only now: turning the policy on runs it once, which would release idle initial slabs.
  mr.set_slab_release_policy({true, std::size_t{0}, std::size_t{1}});
  auto const y_base = reinterpret_cast<std::uintptr_t>(sorted_blocks(*y).front());

  // The grower takes the growth lock and blocks in the upstream call.
  fixed_multiple_blocks_allocation grown;
  std::exception_ptr grower_error;
  std::thread grower;
  struct gate_guard {  // opens the gate and joins on every exit path
    std::shared_ptr<slab_test_upstream::state> state;
    std::thread& thread;
    ~gate_guard()
    {
      state->open_gate();
      if (thread.joinable()) { thread.join(); }
    }
  } guard{state, grower};
  state->close_gate();
  grower = std::thread([&] {
    try {
      grown = mr.allocate_multiple_blocks(block_size);
    } catch (...) {
      grower_error = std::current_exception();
    }
  });
  REQUIRE(state->wait_for_waiters(1, std::chrono::seconds(10)));

  // This return frees slab 1 completely, but the growth lock is taken: it must not wait, and
  // the release must not be lost.
  y.reset();
  CHECK(state->live_count() == 3);
  CHECK(mr.get_slab_stats().fully_free_slabs == 1);

  state->open_gate();
  grower.join();
  REQUIRE(grower_error == nullptr);
  REQUIRE(grown != nullptr);
  CHECK(grown->size() == 1);
  // No other return happened: the grower released slab 1 before it finished.
  auto const stats = mr.get_slab_stats();
  CHECK(stats.slabs_grown == 4);
  CHECK(stats.slabs_released == 1);
  CHECK(stats.mapped_slabs == 3);
  CHECK(state->live_count() == 3);
  bool y_released = false;
  {
    std::lock_guard lock(state->mutex);
    for (auto const& [base, bytes] : state->deallocations) {
      if (base == y_base && bytes == slab_bytes) { y_released = true; }
    }
  }
  CHECK(y_released);
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("A request larger than the capacity and the limit is rmm::out_of_memory",
          "[fixed_size_host_mr]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t capacity   = 8 * mib;
  host_space h(block_size, pool_size, 1, capacity, 16 * mib);
  auto& mr = *h.mr;
  auto res = h.reserve(2 * block_size);
  REQUIRE(res != nullptr);
  auto held = mr.allocate_multiple_blocks(3 * block_size);

  auto const allocated = mr.get_total_allocated_bytes();
  auto const peak      = mr.get_peak_total_allocated_bytes();
  auto const free      = mr.get_free_blocks();
  auto const total     = mr.get_total_blocks();
  // Far too large (reserving room for its blocks would itself fail), too large to be rounded up
  // to whole blocks, and one block too many.
  for (std::size_t const bytes :
       {std::size_t{1} << 62, std::numeric_limits<std::size_t>::max(), capacity + 1}) {
    INFO("bytes " << bytes);
    CHECK_THROWS_AS(mr.allocate_multiple_blocks(bytes), rmm::out_of_memory);
    CHECK_THROWS_AS(mr.allocate_multiple_blocks(bytes, res.get()), rmm::out_of_memory);
    CHECK_FALSE(held->grow_by(bytes));
  }
  CHECK(mr.get_total_allocated_bytes() == allocated);
  CHECK(mr.get_peak_total_allocated_bytes() == peak);
  CHECK(mr.get_free_blocks() == free);
  CHECK(mr.get_total_blocks() == total);
  CHECK(held->size() == 3);
  held.reset();
  // Exactly the capacity still works.
  res.reset();
  auto all = mr.allocate_multiple_blocks(capacity);
  CHECK(all->size() == capacity / block_size);
}

TEST_CASE("Returns make no heap allocation while other threads grow and release",
          "[fixed_size_host_mr][allocation_free]")
{
  bool const automatic             = GENERATE(false, true);
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  host_space h(block_size, pool_size, 1, 32 * mib, 48 * mib);
  auto& mr = *h.mr;
  if (automatic) { mr.set_slab_release_policy({true, 0, std::size_t{1}}); }

  std::atomic<bool> stop{false};
  failures fail;
  std::vector<std::thread> background;
  for (std::size_t t = 0; t < 2; ++t) {
    background.emplace_back([&, t] {  // grows: holds up to ~6 slabs' worth at a time
      std::mt19937_64 rng(t);
      std::vector<fixed_multiple_blocks_allocation> mine;
      while (!stop.load()) {
        try {
          mine.push_back(mr.allocate_multiple_blocks((16 + rng() % 32) * block_size));
        } catch (rmm::out_of_memory const&) {
        } catch (std::exception const& e) {
          fail.add(e.what());
        }
        if (mine.size() > 3) { mine.erase(mine.begin()); }
      }
    });
  }
  background.emplace_back([&] {
    while (!stop.load()) {
      mr.release_free_slabs(0);
      std::this_thread::yield();
    }
  });

  std::size_t allocations = 0;
  auto res                = h.reserve(4 * block_size);
  REQUIRE(res != nullptr);
  for (std::size_t i = 0; i < 400; ++i) {
    reservation* r = i % 2 == 0 ? res.get() : nullptr;
    auto a         = mr.allocate_multiple_blocks(8 * block_size, r);
    switch (i % 3) {
      case 0: {
        scoped_allocation_counter counter;
        a.reset();
        allocations += counter.count();
        break;
      }
      case 1: {
        auto blocks = a->release_blocks();
        {
          scoped_allocation_counter counter;
          mr.return_blocks(blocks, r);
          allocations += counter.count();
        }
        break;
      }
      default: {
        scoped_allocation_counter counter;
        a->trim_to(2 * block_size);
        a.reset();
        allocations += counter.count();
        break;
      }
    }
  }
  stop.store(true);
  for (auto& t : background) {
    t.join();
  }
  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  CHECK(allocations == 0);
  res.reset();
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(h.state->bad_deallocations.load() == 0);
}

TEST_CASE("A zero block or pool size is rejected", "[fixed_size_host_mr]")
{
  auto state = std::make_shared<slab_test_upstream::state>(mib);
  slab_test_upstream upstream(state);
  CHECK_THROWS_AS(fixed_size_host_memory_resource(0, upstream, mib, mib, 0, 16, 1),
                  std::invalid_argument);
  CHECK_THROWS_AS(fixed_size_host_memory_resource(0, upstream, mib, mib, 64 * kib, 0, 1),
                  std::invalid_argument);
  CHECK(state->live_count() == 0);
}

namespace {

#define REQUIRE_HOST_NUMA_POOLS()                                                       \
  do {                                                                                  \
    if (!pinned_host_mempool_resource::is_supported()) {                                \
      CUCASCADE_SKIP_MISSING_HARDWARE("host-NUMA CUDA memory pools are not supported"); \
    }                                                                                   \
  } while (false)

int current_node() { return std::max(refresh_thread_numa_node(), 0); }

std::uint64_t used_bytes_of(pinned_host_mempool_resource const& pools, int node)
{
  for (auto const& s : pools.stats()) {
    if (s.numa_node == node) { return s.used_bytes; }
  }
  return 0;
}

}  // namespace

TEST_CASE("The node view allocates pinned memory from its node's pool",
          "[fixed_size_host_mr][pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int const node = current_node();
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {node};
  cfg.initial_pool_size = 0;
  cfg.max_pool_size     = 64 * mib;
  pinned_host_mempool_resource pools(cfg);
  pinned_host_mempool_node_view view(pools, node);
  CHECK(view.numa_node() == node);
  CHECK(view.pool() == pools.pool_for_numa_node(node));

  ::cuda::stream_ref const stream{cudaStream_t{cudaStreamDefault}};
  void* p = view.allocate(stream, 4 * mib);
  REQUIRE(p != nullptr);
  CHECK(used_bytes_of(pools, node) >= 4 * mib);
  cudaPointerAttributes attr{};
  REQUIRE(cudaPointerGetAttributes(&attr, p) == cudaSuccess);
  CHECK(attr.type != cudaMemoryTypeUnregistered);
  std::memset(p, 0x5A, 4 * mib);  // host-accessible on return: allocate waited for the stream
  view.deallocate(stream, p, 4 * mib);
  REQUIRE(cudaStreamSynchronize(cudaStreamDefault) == cudaSuccess);
  CHECK(used_bytes_of(pools, node) == 0);

  // Exhaustion is rmm::out_of_memory, not pinned_host_pool_exhausted.
  CHECK_THROWS_AS(view.allocate(stream, 128 * mib), rmm::out_of_memory);
  CHECK_THROWS_AS(view.allocate(stream, mib, 3), std::invalid_argument);
  CHECK(view.allocate(stream, 0) == nullptr);
}

TEST_CASE("The node view allocates from the requested node, not the calling thread's",
          "[fixed_size_host_mr][pinned_host_mempool][numa]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int const here = current_node();
  int n_nodes    = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    n_nodes = std::max(n_nodes, numa_node_of_cpu(cpu) + 1);
  }
  if (n_nodes < 2) { SKIP("needs at least two NUMA nodes"); }
  int const other = here == 0 ? 1 : 0;
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {here, other};
  cfg.initial_pool_size = 0;
  cfg.max_pool_size     = 32 * mib;
  pinned_host_mempool_resource pools(cfg);
  pinned_host_mempool_node_view view(pools, other);
  ::cuda::stream_ref const stream{cudaStream_t{cudaStreamDefault}};
  void* p = view.allocate(stream, 2 * mib);
  CHECK(used_bytes_of(pools, other) >= 2 * mib);
  CHECK(used_bytes_of(pools, here) == 0);
  view.deallocate(stream, p, 2 * mib);
  REQUIRE(cudaStreamSynchronize(cudaStreamDefault) == cudaSuccess);
}

TEST_CASE("The node view works as the fixed-size resource's upstream, slab release included",
          "[fixed_size_host_mr][pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int const node = current_node();
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {node};
  cfg.initial_pool_size = 0;
  cfg.max_pool_size     = 16 * mib;
  auto pools            = std::make_shared<pinned_host_mempool_resource>(cfg);

  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;  // 1 MiB slabs
  constexpr std::size_t slab_bytes = block_size * pool_size;
  {
    pinned_host_mempool_node_view view(pools, node);
    // Capacity above the pool's maximum, so that the pool runs out first.
    fixed_size_host_memory_resource mr(0, view, 64 * mib, 64 * mib, block_size, pool_size, 2);
    CHECK(used_bytes_of(*pools, node) >= 2 * slab_bytes);
    auto a = mr.allocate_multiple_blocks(8 * slab_bytes);
    CHECK(used_bytes_of(*pools, node) >= 8 * slab_bytes);
    for (std::byte* b : a->get_blocks()) {
      std::memset(b, 0x11, block_size);
    }
    // The pool's exhaustion reaches the caller as rmm::out_of_memory, with every block and byte
    // given back.  The slabs grown before the pool ran out stay, and the capacity they do not
    // cover is charged as allocated from then on.
    CHECK_THROWS_AS(mr.allocate_multiple_blocks(32 * slab_bytes), rmm::out_of_memory);
    CHECK(mr.get_free_blocks() + 8 * pool_size == mr.get_total_blocks());
    auto const held = mr.get_total_blocks() * block_size;
    CHECK(held > 8 * slab_bytes);
    CHECK(mr.get_unbacked_bytes() == 64 * mib - held);
    CHECK(mr.get_total_allocated_bytes() == 8 * slab_bytes + 64 * mib - held);
    CHECK(mr.get_available_memory() == held - 8 * slab_bytes);

    // The slabs are kept, so the charge stays exact; what they hold is all there is.
    a.reset();
    CHECK(mr.release_free_slabs(0) == 0);
    CHECK(mr.get_total_blocks() * block_size == held);
    CHECK(mr.get_available_memory() == held);
    auto b = mr.allocate_multiple_blocks(held);
    CHECK(b->size() * block_size == held);
    CHECK_THROWS_AS(mr.allocate_multiple_blocks(block_size), rmm::out_of_memory);
  }
  REQUIRE(cudaStreamSynchronize(cudaStreamDefault) == cudaSuccess);
  CHECK(used_bytes_of(*pools, node) == 0);
}

TEST_CASE("Growth and release through the node view do not wait for unrelated GPU work",
          "[fixed_size_host_mr][pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int const node = current_node();
  pinned_host_mempool_config cfg;
  cfg.numa_nodes                   = {node};
  cfg.initial_pool_size            = 0;
  cfg.max_pool_size                = 16 * mib;
  auto pools                       = std::make_shared<pinned_host_mempool_resource>(cfg);
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;  // 1 MiB slabs
  constexpr std::size_t slab_bytes = block_size * pool_size;
  pinned_host_mempool_node_view view(pools, node);
  fixed_size_host_memory_resource mr(0, view, 8 * mib, 8 * mib, block_size, pool_size, 1);

  // A blocking stream (it synchronizes with the legacy default stream) whose head is a host
  // function waiting on a latch: until the latch opens, anything ordered after the legacy
  // default stream waits too.
  struct latch_t {
    std::atomic<bool> started{false};
    std::atomic<bool> open{false};
    std::atomic<bool> finished{false};  ///< the host function's last access (visible to TSan)
  };
  auto latch = std::make_unique<latch_t>();
  cudaStream_t blocking{};
  REQUIRE(cudaStreamCreate(&blocking) == cudaSuccess);
  std::thread worker;
  struct cleanup {  // on every exit path: open the latch, join, drain and destroy the stream
    latch_t& latch;
    cudaStream_t stream;
    std::thread& worker;
    ~cleanup()
    {
      latch.open.store(true);
      if (worker.joinable()) { worker.join(); }
      (void)cudaStreamSynchronize(stream);
      (void)cudaStreamDestroy(stream);
      auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
      while (latch.started.load() && !latch.finished.load() &&
             std::chrono::steady_clock::now() < until) {
        std::this_thread::yield();
      }
    }
  } guard{*latch, blocking, worker};
  auto const wait_on_latch = [](void* p) {
    auto* l = static_cast<latch_t*>(p);
    l->started.store(true);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!l->open.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    l->finished.store(true);
  };
  REQUIRE(cudaLaunchHostFunc(blocking, wait_on_latch, latch.get()) == cudaSuccess);
  auto const started_by = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!latch->started.load() && std::chrono::steady_clock::now() < started_by) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  REQUIRE(latch->started.load());

  std::atomic<int> phase{0};  // 1: grown, 2: released, 3: threw
  std::atomic<std::size_t> released{0};
  std::exception_ptr error;  // read after the join
  worker              = std::thread([&] {
    try {
      auto a = mr.allocate_multiple_blocks(3 * slab_bytes);  // grows two slabs
      phase.store(1);
      a.reset();
      released.store(mr.release_free_slabs(0));
      phase.store(2);
    } catch (...) {
      error = std::current_exception();
      phase.store(3);
    }
  });
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (phase.load() < 2 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  int const reached_while_blocked = phase.load();
  latch->open.store(true);
  worker.join();
  CHECK(reached_while_blocked == 2);
  CHECK(error == nullptr);
  CHECK(released.load() == 3 * slab_bytes);
  CHECK(mr.get_total_blocks() == 0);
}

TEST_CASE("The node view factory serves a HOST space from its node's pool",
          "[fixed_size_host_mr][pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int const node = current_node();
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {node};
  cfg.initial_pool_size = 0;
  cfg.max_pool_size     = 16 * mib;
  auto pools            = std::make_shared<pinned_host_mempool_resource>(cfg);
  CHECK_THROWS_AS(make_pinned_host_mempool_node_view_factory(nullptr), std::invalid_argument);

  host_memory_space_config config;
  config.numa_id                    = node;
  config.memory_capacity            = 8 * mib;
  config.reservation_limit_fraction = 1.0;
  config.block_size                 = 64 * kib;
  config.pool_size                  = 16;
  config.initial_number_pools       = 1;
  config.mr_factory_fn              = make_pinned_host_mempool_node_view_factory(pools);
  std::vector<memory_space_config> configs;
  configs.emplace_back(config);
  {
    memory_reservation_manager manager(std::move(configs));
    auto* space = manager.get_memory_space(Tier::HOST, node);
    REQUIRE(space != nullptr);
    auto* mr = space->get_memory_resource_of<Tier::HOST>();
    REQUIRE(mr != nullptr);
    CHECK(used_bytes_of(*pools, node) >= mib);
    auto res = reservation::create(*space, mr->reserve(2 * mib));
    auto a   = mr->allocate_multiple_blocks(3 * mib, res.get());
    CHECK(a->size() == 48);
    CHECK(used_bytes_of(*pools, node) >= 3 * mib);
  }
  REQUIRE(cudaStreamSynchronize(cudaStreamDefault) == cudaSuccess);
  CHECK(used_bytes_of(*pools, node) == 0);
}
