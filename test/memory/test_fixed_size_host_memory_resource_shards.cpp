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

// fixed_size_host_memory_resource shards: the growth rule under concurrency (a slab is added only
// when no block is free anywhere), byte credits that never cause a spurious rmm::out_of_memory or
// a failed reservation, exact getters and peak, fewer slabs than shards, cross-thread returns and
// allocation-free returns from threads that never allocated.
//
// Memory: small geometries (16-64 KiB blocks, 16 per slab), every upstream byte-capped at the
// capacity under test (at most 48 MiB).

#include "utils/allocation_counter.hpp"
#include "utils/slab_test_upstream.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <rmm/error.hpp>

#include <catch2/catch_all.hpp>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

using cucascade::memory::fixed_multiple_blocks_allocation;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::test::scoped_allocation_counter;
using cucascade::test::slab_test_upstream;

namespace {

constexpr std::size_t kib = std::size_t{1} << 10;
constexpr std::size_t mib = std::size_t{1} << 20;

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

/// Joins its threads on every exit path.
struct joiner {
  std::vector<std::thread> threads;

  void join()
  {
    for (auto& t : threads) {
      if (t.joinable()) { t.join(); }
    }
  }
  ~joiner() { join(); }
};

void write_tag(std::byte* block, std::uint64_t tag) { std::memcpy(block, &tag, sizeof(tag)); }

[[nodiscard]] std::uint64_t read_tag(std::byte const* block)
{
  std::uint64_t tag = 0;
  std::memcpy(&tag, block, sizeof(tag));
  return tag;
}

/// Tag every block of @p a with (tag ^ index).
void tag_all(fixed_size_host_memory_resource::multiple_blocks_allocation& a, std::uint64_t tag)
{
  auto blocks = a.get_blocks();
  for (std::size_t j = 0; j < blocks.size(); ++j) {
    write_tag(blocks[j], tag ^ j);
  }
}

/// Whether every block of @p a still holds its tag.
[[nodiscard]] bool tags_intact(fixed_size_host_memory_resource::multiple_blocks_allocation& a,
                               std::uint64_t tag)
{
  auto blocks = a.get_blocks();
  for (std::size_t j = 0; j < blocks.size(); ++j) {
    if (read_tag(blocks[j]) != (tag ^ j)) { return false; }
  }
  return true;
}

/// Run @p body on a new thread and wait for it, so that the thread's index (and shard) is taken
/// before the next one starts.
template <typename F>
void on_new_thread(F&& body)
{
  std::exception_ptr error;
  std::thread t([&] {
    try {
      body();
    } catch (...) {
      error = std::current_exception();
    }
  });
  t.join();
  if (error) { std::rethrow_exception(error); }
}

}  // namespace

TEST_CASE("No slab is added while a free block exists anywhere, under concurrency",
          "[fixed_size_host_mr][shards][concurrent]")
{
  // Capacity for exactly K slabs and an upstream that refuses a (K+1)-th.  Each of K threads
  // holds at most one slab's worth of blocks and gives them back before it allocates again, so
  // the live bytes always fit and a free block exists for every allocation: a growth past K slabs
  // (a snapshot that missed a free block, or a slab between owners) shows as an exception.  With
  // 1 and 2 shards the capacity leaves room for credits, so the reclaim path runs at the bound
  // too; with 4 and 8 it does not (exact accounting).
  auto const shards                = GENERATE(std::size_t{1}, 2, 4, 8);
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slabs      = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  constexpr std::size_t capacity   = slabs * slab_bytes;
  constexpr std::size_t threads    = slabs;
  constexpr std::size_t ops        = 40000;
  INFO("shards " << shards);
  auto state = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, 0, 1, shards);
  REQUIRE(mr.get_shard_count() == shards);

  failures fail;
  {
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        std::mt19937_64 rng(0xC0FFEE + t);
        for (std::size_t i = 0; i < ops && fail.count.load() == 0; ++i) {
          // Half the threads take a whole slab's worth, so that slabs empty and move.
          std::size_t const n = t % 2 == 0 ? pool_size : 1 + rng() % pool_size;
          try {
            auto a                  = mr.allocate_multiple_blocks(n * block_size);
            std::uint64_t const tag = (std::uint64_t{t} << 40) | i;
            tag_all(*a, tag);
            if (a->size() != n) { fail.add("wrong block count"); }
            if (rng() % 4 == 0) { std::this_thread::yield(); }
            if (!tags_intact(*a, tag)) { fail.add("a block was handed out twice"); }
          } catch (std::exception const& e) {
            fail.add(std::string("allocation threw: ") + e.what());
          }
        }
      });
    }
  }
  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  auto const stats = mr.get_slab_stats();
  CHECK(stats.slabs_grown <= slabs);
  CHECK(state->peak_live_bytes <= capacity);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("Byte credits held by many shards do not make an allocation that fits fail",
          "[fixed_size_host_mr][shards][credit][concurrent]")
{
  // The prototype's failure, scaled down: every shard keeps up to two credit chunks (here
  // 2 MiB each), the live bytes add up to exactly the capacity, and no allocation may fail.
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t shards     = 8;
  constexpr std::size_t threads    = 8;
  constexpr std::size_t per_thread = 96;  // blocks a thread holds at most
  constexpr std::size_t capacity   = threads * per_thread * block_size;  // 48 MiB
  constexpr std::size_t rounds     = 400;
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0,
                                     upstream,
                                     capacity,
                                     capacity,
                                     block_size,
                                     pool_size,
                                     capacity / (block_size * pool_size),
                                     1,
                                     shards);
  failures fail;
  {
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        std::mt19937_64 rng(77 + t);
        for (std::size_t i = 0; i < rounds && fail.count.load() == 0; ++i) {
          // Mostly the full share, sometimes a part, so that credits are left behind.
          std::size_t const n = rng() % 3 == 0 ? 1 + rng() % per_thread : per_thread;
          try {
            auto a = mr.allocate_multiple_blocks(n * block_size);
            if (a->size() != n) { fail.add("wrong block count"); }
          } catch (std::exception const& e) {
            fail.add(std::string("allocation threw: ") + e.what());
          }
        }
      });
    }
  }
  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_available_memory() == capacity);
  CHECK(mr.get_slab_stats().slabs_grown == capacity / (block_size * pool_size));
}

TEST_CASE("A reclaim of credits is not undone by returns during it",
          "[fixed_size_host_mr][shards][credit][concurrent]")
{
  // A holder thread owns every slab and keeps one block in each, so no slab is ever completely
  // free: churner threads take blocks of the holder's slabs and return them, which credits the
  // holder's shard, not theirs.  The main thread asks for everything the others do not hold; it
  // fits only if the reclaim leaves no credit anywhere until its retry (a return during the
  // reclaim must go to the counter, not to a credit).
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t shards     = 4;
  constexpr std::size_t slabs      = 32;
  constexpr std::size_t blocks     = slabs * pool_size;
  constexpr std::size_t capacity   = blocks * block_size;  // 32 MiB: room for credits
  constexpr std::size_t churners   = 3;
  // Count-bounded; the deadline only caps slow runs (TSan, a loaded machine) and fails nothing.
  constexpr std::size_t max_rounds = 300000;
  constexpr auto max_time          = std::chrono::seconds(20);
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, slabs, 1, shards);

  std::vector<std::byte*> kept;  // one block of every slab, held by the holder until the end
  on_new_thread([&] {
    auto all = mr.allocate_multiple_blocks(capacity)->release_blocks();
    std::sort(all.begin(), all.end());
    std::vector<std::byte*> rest;
    for (std::size_t i = 0; i < all.size(); ++i) {
      (i % pool_size == 0 ? kept : rest).push_back(all[i]);
    }
    mr.return_blocks(rest);
  });
  REQUIRE(kept.size() == slabs);
  REQUIRE(mr.get_free_blocks() == blocks - slabs);

  failures fail;
  std::atomic<bool> stop{false};
  std::size_t rounds = 0;
  {
    joiner pool;
    for (std::size_t c = 0; c < churners; ++c) {
      pool.threads.emplace_back([&] {
        while (!stop.load(std::memory_order_relaxed)) {
          try {
            auto a = mr.allocate_multiple_blocks(block_size);
          } catch (std::exception const& e) {
            fail.add(std::string("churner threw: ") + e.what());
            return;
          }
        }
      });
    }
    std::size_t const want = blocks - slabs - churners;
    auto const deadline    = std::chrono::steady_clock::now() + max_time;
    while (rounds < max_rounds && std::chrono::steady_clock::now() < deadline &&
           fail.count.load() == 0) {
      try {
        auto a = mr.allocate_multiple_blocks(want * block_size);
        if (a->size() != want) { fail.add("wrong block count"); }
      } catch (std::exception const& e) {
        fail.add(std::string("the main allocation threw: ") + e.what());
      }
      ++rounds;
    }
    stop.store(true);
  }
  INFO("first failure: " << fail.first << "; rounds " << rounds);
  CHECK(fail.count.load() == 0);
  CHECK(rounds >= 1);
  mr.return_blocks(kept);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == blocks);
  CHECK(mr.get_slab_stats().slabs_grown == slabs);
}

TEST_CASE("Reservations up to the limit succeed while other shards hold credit",
          "[fixed_size_host_mr][shards][credit]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t shards     = 4;
  constexpr std::size_t capacity   = 32 * mib;
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, 0, 1, shards);

  // Three other threads each leave a credit behind (a refill chunk plus the returned block).
  for (int t = 0; t < 3; ++t) {
    on_new_thread([&] { auto a = mr.allocate_multiple_blocks(block_size); });
  }
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_available_memory() == capacity);
  CHECK(mr.get_peak_total_allocated_bytes() >= block_size);

  {
    auto whole = mr.reserve(capacity);
    REQUIRE(whole != nullptr);
    CHECK(whole->size() == static_cast<int64_t>(capacity));
    CHECK(mr.get_total_allocated_bytes() == capacity);
    CHECK(mr.get_available_memory() == 0);
    CHECK(mr.reserve(block_size) == nullptr);  // the limit is reached for real
  }
  CHECK(mr.get_total_allocated_bytes() == 0);

  for (int t = 0; t < 3; ++t) {
    on_new_thread([&] { auto a = mr.allocate_multiple_blocks(3 * block_size); });
  }
  {
    auto upto = mr.reserve_upto(capacity);
    REQUIRE(upto != nullptr);
    CHECK(upto->size() == static_cast<int64_t>(capacity));
    CHECK(mr.get_total_allocated_bytes() == capacity);
  }
  for (int t = 0; t < 3; ++t) {
    on_new_thread([&] { auto a = mr.allocate_multiple_blocks(2 * block_size); });
  }
  {
    auto all = mr.allocate_multiple_blocks(capacity);  // allocations take credits back too
    CHECK(all->size() == capacity / block_size);
    CHECK(mr.get_total_allocated_bytes() == capacity);
  }
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_available_memory() == capacity);
}

TEST_CASE("With one thread the getters and the peak are exact, credits or not",
          "[fixed_size_host_mr][shards][credit]")
{
  // 64 MiB leaves room for 4 shards' credits; 4 MiB does not.
  auto const capacity              = GENERATE(64 * mib, 4 * mib);
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  INFO("capacity " << capacity);
  auto state = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, 1, 1, 4);

  std::size_t live = 0;  // unreserved bytes held plus reservation sizes
  std::size_t peak = 0;
  auto check       = [&] {
    peak = std::max(peak, live);
    REQUIRE(mr.get_total_allocated_bytes() == live);
    REQUIRE(mr.get_available_memory() == capacity - live);
    REQUIRE(mr.get_peak_total_allocated_bytes() == peak);
  };
  std::mt19937_64 rng(5);
  std::vector<fixed_multiple_blocks_allocation> held;
  std::vector<std::unique_ptr<cucascade::memory::reserved_arena>> reservations;
  std::vector<std::size_t> reservation_sizes;
  std::size_t const max_blocks = capacity / block_size;
  for (int op = 0; op < 3000; ++op) {
    switch (rng() % 5) {
      case 0:
      case 1: {
        std::size_t const n = 1 + rng() % 24;
        if (live + n * block_size > capacity) { break; }
        held.push_back(mr.allocate_multiple_blocks(n * block_size));
        live += n * block_size;
        break;
      }
      case 2: {
        if (held.empty()) { break; }
        std::size_t const k = rng() % held.size();
        live -= held[k]->size_bytes();
        held.erase(held.begin() + static_cast<std::ptrdiff_t>(k));
        break;
      }
      case 3: {
        std::size_t const n = 1 + rng() % 8;
        auto r              = mr.reserve(n * block_size);
        if (live + n * block_size > capacity) {
          REQUIRE(r == nullptr);
          break;
        }
        REQUIRE(r != nullptr);
        reservations.push_back(std::move(r));
        reservation_sizes.push_back(n * block_size);
        live += n * block_size;
        break;
      }
      default: {
        if (reservations.empty()) { break; }
        std::size_t const k = rng() % reservations.size();
        live -= reservation_sizes[k];
        reservations.erase(reservations.begin() + static_cast<std::ptrdiff_t>(k));
        reservation_sizes.erase(reservation_sizes.begin() + static_cast<std::ptrdiff_t>(k));
        break;
      }
    }
    check();
  }
  held.clear();
  reservations.clear();
  live = 0;
  check();
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(mr.get_total_blocks() <= max_blocks + pool_size);
}

TEST_CASE("Getters are exact once all threads have stopped", "[fixed_size_host_mr][shards]")
{
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t capacity   = 32 * mib;
  constexpr std::size_t threads    = 8;
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, 2, 1, 4);

  std::vector<std::vector<fixed_multiple_blocks_allocation>> kept(threads);
  failures fail;
  {
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        std::mt19937_64 rng(t);
        std::vector<fixed_multiple_blocks_allocation> mine;
        for (int i = 0; i < 5000; ++i) {
          try {
            if (mine.size() < 8 && rng() % 2 == 0) {
              mine.push_back(mr.allocate_multiple_blocks((1 + rng() % 20) * block_size));
            } else if (!mine.empty()) {
              mine.erase(mine.begin() + static_cast<std::ptrdiff_t>(rng() % mine.size()));
            }
          } catch (std::exception const& e) {
            fail.add(e.what());
          }
        }
        kept[t] = std::move(mine);  // still live after the thread ends
      });
    }
  }
  INFO("first failure: " << fail.first);
  REQUIRE(fail.count.load() == 0);
  std::size_t held_blocks = 0;
  for (auto& mine : kept) {
    for (auto& a : mine) {
      held_blocks += a->size();
    }
  }
  CHECK(mr.get_total_allocated_bytes() == held_blocks * block_size);
  CHECK(mr.get_available_memory() == capacity - held_blocks * block_size);
  CHECK(mr.get_free_blocks() + held_blocks == mr.get_total_blocks());
  auto const stats           = mr.get_slab_stats();
  std::size_t histogram_live = 0;
  for (std::size_t i = 0; i < stats.occupancy_histogram.size(); ++i) {
    histogram_live += i * stats.occupancy_histogram[i];
  }
  CHECK(histogram_live == held_blocks);
  CHECK(stats.free_blocks == mr.get_free_blocks());
  kept.clear();
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(mr.release_free_slabs(0) == stats.mapped_slabs * block_size * pool_size);
  CHECK(state->live_count() == 0);
}

TEST_CASE("Fewer slabs than shards: threads share slabs and nothing grows",
          "[fixed_size_host_mr][shards][concurrent]")
{
  // The upstream refuses any slab beyond the initial ones, and the threads together never hold
  // more than those, so any growth (a snapshot that missed a free block, or a slab between
  // owners) shows as an exception.  Few slabs among many threads makes every path run all the
  // time: steals of blocks, moves of completely free slabs, snapshots.
  auto const [slabs, shards, threads] = GENERATE(table<std::size_t, std::size_t, std::size_t>(
    {{2, 8, 8}, {1, 2, 8}, {2, 2, 8}, {1, 4, 4}, {4, 3, 16}}));
  INFO("slabs " << slabs << ", shards " << shards << ", threads " << threads);
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  std::size_t const capacity       = slabs * pool_size * block_size;
  std::size_t const most           = slabs * pool_size / threads;  // blocks a thread holds
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, slabs, 1, shards);

  failures fail;
  {
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        std::mt19937_64 rng(31 * t);
        for (std::size_t i = 0; i < 150000 && fail.count.load() == 0; ++i) {
          try {
            // Mostly the whole share, so that slabs empty and move between shards.
            std::size_t const n     = rng() % 2 == 0 ? most : 1 + rng() % most;
            auto a                  = mr.allocate_multiple_blocks(n * block_size);
            std::uint64_t const tag = (std::uint64_t{t} << 40) | i;
            tag_all(*a, tag);
            if (!tags_intact(*a, tag)) { fail.add("a block was handed out twice"); }
          } catch (std::exception const& e) {
            fail.add(std::string("allocation threw: ") + e.what());
          }
        }
      });
    }
  }
  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  CHECK(mr.get_slab_stats().slabs_grown == slabs);
  CHECK(mr.get_free_blocks() == slabs * pool_size);
  CHECK(mr.get_total_allocated_bytes() == 0);
}

TEST_CASE("Blocks returned by threads that never allocated: no heap allocation, exact accounting",
          "[fixed_size_host_mr][shards][allocation_free][concurrent]")
{
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t capacity   = 32 * mib;
  constexpr std::size_t producers  = 3;
  constexpr std::size_t consumers  = 3;
  constexpr std::size_t per        = 4000;  // allocations per producer
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, 1, 1, 4);

  struct item {
    fixed_multiple_blocks_allocation allocation;
    std::uint64_t tag;
  };
  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::deque<item> queue;
  std::size_t produced_done = 0;
  failures fail;
  std::atomic<std::size_t> heap_allocations{0};
  std::atomic<std::size_t> consumed{0};
  {
    joiner pool;
    for (std::size_t p = 0; p < producers; ++p) {
      pool.threads.emplace_back([&, p] {
        std::mt19937_64 rng(p);
        for (std::size_t i = 0; i < per; ++i) {
          item it;
          try {
            it.allocation = mr.allocate_multiple_blocks((1 + rng() % 8) * block_size);
          } catch (std::exception const& e) {
            fail.add(e.what());
            continue;
          }
          it.tag = (std::uint64_t{p} << 40) | i;
          tag_all(*it.allocation, it.tag);
          std::unique_lock lock(queue_mutex);
          // Bounded: at most 64 allocations in flight (at most 8 MiB).
          queue_cv.wait_for(lock, std::chrono::seconds(10), [&] { return queue.size() < 64; });
          queue.push_back(std::move(it));
          queue_cv.notify_all();
        }
        std::lock_guard lock(queue_mutex);
        ++produced_done;
        queue_cv.notify_all();
      });
    }
    for (std::size_t c = 0; c < consumers; ++c) {
      pool.threads.emplace_back([&] {
        for (;;) {
          item it;
          {
            std::unique_lock lock(queue_mutex);
            if (!queue_cv.wait_for(lock, std::chrono::seconds(10), [&] {
                  return !queue.empty() || produced_done == producers;
                })) {
              fail.add("consumer timed out");
              return;
            }
            if (queue.empty()) { return; }
            it = std::move(queue.front());
            queue.pop_front();
            queue_cv.notify_all();
          }
          if (!tags_intact(*it.allocation, it.tag)) { fail.add("block pattern overwritten"); }
          // The first call this thread makes to the resource is a return.
          if (consumed.fetch_add(1) % 2 == 0) {
            scoped_allocation_counter counter;
            it.allocation.reset();
            heap_allocations.fetch_add(counter.count());
          } else {
            auto blocks = it.allocation->release_blocks();
            scoped_allocation_counter counter;
            mr.return_blocks(blocks);
            heap_allocations.fetch_add(counter.count());
          }
        }
      });
    }
  }
  INFO("first failure: " << fail.first);
  CHECK(fail.count.load() == 0);
  CHECK(consumed.load() == producers * per);
  CHECK(heap_allocations.load() == 0);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("The shard count is chosen automatically or clamped", "[fixed_size_host_mr][shards]")
{
  auto state = std::make_shared<slab_test_upstream::state>(4 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource automatic(0, upstream, mib, mib, 64 * kib, 4, 0);
  auto const n = automatic.get_shard_count();
  // At most the slabs it can ever map, rounded down to a power of two: 1 MiB in 256 KiB slabs is
  // 4 slabs, plus 1 spare slot (max_slabs 5), so 4.
  CHECK(automatic.get_max_slabs() == 5);
  auto const hw = std::max<std::size_t>(std::thread::hardware_concurrency(), 1);
  CHECK(n == std::min<std::size_t>({std::bit_ceil(hw), 64, 4}));
  // A large resource is capped by the hardware threads and 64 only.
  fixed_size_host_memory_resource large(0, upstream, 1024 * mib, 1024 * mib, 64 * kib, 4, 0);
  CHECK(large.get_shard_count() == std::min<std::size_t>(std::bit_ceil(hw), 64));
  // An explicit count is kept even with fewer slabs.
  fixed_size_host_memory_resource explicit_count(0, upstream, mib, mib, 64 * kib, 4, 0, 1, 16);
  CHECK(explicit_count.get_shard_count() == 16);
  fixed_size_host_memory_resource one(0, upstream, mib, mib, 64 * kib, 4, 0, 1, 1);
  CHECK(one.get_shard_count() == 1);
  fixed_size_host_memory_resource many(0, upstream, mib, mib, 64 * kib, 4, 0, 1, 100000);
  CHECK(many.get_shard_count() == 1024);
  // One shard behaves like a single list: everything goes through it.
  auto a = one.allocate_multiple_blocks(3 * 64 * kib);
  CHECK(a->size() == 3);
  CHECK(one.get_free_blocks() == 1);
  a.reset();
  CHECK(one.get_free_blocks() == 4);
  CHECK(one.get_total_allocated_bytes() == 0);
}

TEST_CASE("Credit never admits an unreserved allocation past the capacity",
          "[fixed_size_host_mr][shards][credit]")
{
  // A limit above the capacity lets reservations lift the charged bytes past the capacity while a
  // shard still holds credit from an earlier return.  Spending that credit must still respect the
  // capacity, as a single counter does: the allocation fails with rmm::out_of_memory.
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t capacity   = 64 * mib;
  constexpr std::size_t limit      = 256 * mib;
  constexpr std::size_t reserved   = 200 * mib;
  constexpr std::size_t bytes      = 2 * mib;  // within one credit chunk (32 blocks)
  auto state                       = std::make_shared<slab_test_upstream::state>(8 * mib);
  slab_test_upstream upstream(state);

  SECTION("one shard, one thread")
  {
    fixed_size_host_memory_resource mr(
      0, upstream, limit, capacity, block_size, pool_size, 2, 1, 1);
    auto held = mr.allocate_multiple_blocks(bytes);  // the refill leaves a chunk of credit
    auto res  = mr.reserve(reserved);                // spends that credit, charges the rest
    REQUIRE(res != nullptr);
    held.reset();  // the shard holds credit again, while the charged bytes exceed the capacity
    INFO("allocated " << mr.get_total_allocated_bytes());
    CHECK(mr.get_total_allocated_bytes() == reserved);
    CHECK_THROWS_AS(mr.allocate_multiple_blocks(bytes), rmm::out_of_memory);
    CHECK(mr.get_total_allocated_bytes() == reserved);
    res.reset();
    CHECK(mr.get_total_allocated_bytes() == 0);
    auto fits = mr.allocate_multiple_blocks(bytes);  // after the reservation goes, it fits
    CHECK(fits->size() == bytes / block_size);
  }

  SECTION("several shards: the credit is held by other threads' shards")
  {
    // Three workers started one after another take consecutive thread indices, so they use
    // three different shards of four: at least two of them are not the main thread's.
    constexpr std::size_t workers = 3;
    fixed_size_host_memory_resource mr(
      0, upstream, limit, capacity, block_size, pool_size, 2, 1, 4);
    std::promise<void> reserved_done;
    std::shared_future<void> reserved_future = reserved_done.get_future().share();
    std::vector<int> outcome(workers, 0);  // 1: rmm::out_of_memory, 2: succeeded, 3: other
    std::vector<std::string> errors(workers);
    // Releases the workers and joins them on every exit path (a failed REQUIRE included).
    struct join_guard {
      std::vector<std::thread> threads;
      std::promise<void>& p;
      bool released{false};
      void release()
      {
        if (!released) {
          released = true;
          p.set_value();
        }
      }
      ~join_guard()
      {
        release();
        for (auto& t : threads) {
          if (t.joinable()) { t.join(); }
        }
      }
    } guard{{}, reserved_done};
    for (std::size_t w = 0; w < workers; ++w) {
      std::promise<void> credit_ready;
      auto credit_future = credit_ready.get_future();
      guard.threads.emplace_back([&, w, ready = std::move(credit_ready)]() mutable {
        try {
          mr.allocate_multiple_blocks(bytes).reset();  // credit in this worker's shard
          ready.set_value();
          if (reserved_future.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
            outcome[w] = 3;
            errors[w]  = "timed out waiting for the reservation";
            return;
          }
          auto a     = mr.allocate_multiple_blocks(bytes);
          outcome[w] = 2;
        } catch (rmm::out_of_memory const&) {
          outcome[w] = 1;
        } catch (std::exception const& e) {
          outcome[w] = 3;
          errors[w]  = e.what();
        }
      });
      REQUIRE(credit_future.wait_for(std::chrono::seconds(30)) == std::future_status::ready);
    }
    auto res = mr.reserve(reserved);
    REQUIRE(res != nullptr);
    guard.release();
    for (auto& t : guard.threads) {
      t.join();
    }
    for (std::size_t w = 0; w < workers; ++w) {
      INFO("worker " << w << ": " << errors[w]);
      CHECK(outcome[w] == 1);
    }
    CHECK(mr.get_total_allocated_bytes() == reserved);
  }
}

TEST_CASE("Turning the automatic policy on releases slabs that are already free",
          "[fixed_size_host_mr][shards][release]")
{
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slab_bytes = block_size * pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(8 * mib);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(0, upstream, 8 * mib, 8 * mib, block_size, pool_size, 1, 1, 1);
  mr.allocate_multiple_blocks(4 * slab_bytes).reset();  // four slabs, all free in the shard
  REQUIRE(state->live_count() == 4);
  // Keep the initial slab; nothing else needs to be returned for the others to go.
  mr.set_slab_release_policy({true, std::size_t{0}, std::size_t{1}});
  CHECK(state->live_count() == 1);
  CHECK(mr.get_total_blocks() == pool_size);
  CHECK(mr.get_free_blocks() == pool_size);
  CHECK(mr.get_slab_stats().slabs_released == 3);
  CHECK(state->bad_deallocations.load() == 0);
}

namespace {

/// CPUs this process may run on (at most @p n of them).
std::vector<int> allowed_cpus(std::size_t n)
{
  std::vector<int> cpus;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) { return cpus; }
  for (int c = 0; c < CPU_SETSIZE && cpus.size() < n; ++c) {
    if (CPU_ISSET(c, &set)) { cpus.push_back(c); }
  }
  return cpus;
}

/// Pin the calling thread to @p cpu; false if that is not possible (the thread then runs
/// unpinned, which only makes the schedule less likely, never wrong).
bool pin_to(int cpu)
{
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}

std::size_t env_or(char const* name, std::size_t fallback)
{
  char const* v = std::getenv(name);
  return v != nullptr && *v != 0 ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10))
                                 : fallback;
}

/// Fails the process (rather than hanging the suite) if @p done is not set within @p limit.
class watchdog {
 public:
  watchdog(std::atomic<bool>& done, std::chrono::seconds limit, char const* what)
    : _thread([&done, limit, what, this] {
        std::unique_lock lock(_mutex);
        if (!_cv.wait_for(lock, limit, [&] { return done.load() || _stopped; })) {
          std::fprintf(stderr,
                       "watchdog: %s did not finish within %lld s\n",
                       what,
                       static_cast<long long>(limit.count()));
          std::abort();
        }
      })
  {
  }
  ~watchdog()
  {
    {
      std::lock_guard lock(_mutex);
      _stopped = true;
    }
    _cv.notify_all();
    _thread.join();
  }

 private:
  std::mutex _mutex;
  std::condition_variable _cv;
  bool _stopped{false};
  std::thread _thread;
};

}  // namespace

TEST_CASE("Concurrent reclaims on one CPU never fail an allocation that fits",
          "[fixed_size_host_mr][shards][credit][concurrent]")
{
  // Exactness at the bound under a hostile schedule: every thread on one CPU, so that an unlock
  // that wakes a sleeper is a likely switch point; several reclaimers whose requests together fit
  // exactly, so that the counter sits at the bound, charges fail and reclaims overlap.  A holder
  // keeps one block in every slab, so returns credit its shard, not the reclaimers'.  Any
  // rmm::out_of_memory is wrong.  It catches a reclaim that does not keep credits off until its
  // retry (mutation A4).  It does not catch a reclaim that subtracts a credit after unlocking its
  // shard (A3): near the bound credits stay off, so the passes find nothing to move; the test "A
  // reclaim of credits is not undone by returns during it" covers that.
  auto const shards                = GENERATE(std::size_t{2}, std::size_t{4});
  constexpr std::size_t block_size = 64 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t slabs      = 64;
  constexpr std::size_t blocks     = slabs * pool_size;
  constexpr std::size_t capacity   = blocks * block_size;  // 64 MiB: room for credits
  constexpr std::size_t reclaimers = 8;
  constexpr std::size_t share      = (blocks - slabs) / reclaimers;  // all shares fit exactly
  constexpr std::size_t rounds     = 1000000;  // per reclaimer; the run is capped by time below
  constexpr auto run_for           = std::chrono::milliseconds(1500);
  INFO("shards " << shards);
  auto state = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, slabs, 1, shards);
  auto const cpus = allowed_cpus(1);

  std::vector<std::byte*> kept;  // one block of every slab
  on_new_thread([&] {
    if (!cpus.empty()) { pin_to(cpus.front()); }
    auto all = mr.allocate_multiple_blocks(capacity)->release_blocks();
    std::sort(all.begin(), all.end());
    std::vector<std::byte*> rest;
    for (std::size_t i = 0; i < all.size(); ++i) {
      (i % pool_size == 0 ? kept : rest).push_back(all[i]);
    }
    mr.return_blocks(rest);
  });
  REQUIRE(kept.size() == slabs);

  failures fail;
  std::atomic<std::size_t> done_reclaimers{0};
  std::atomic<std::size_t> started{0};
  std::atomic<bool> done{false};
  std::atomic<std::size_t> total_rounds{0};
  {
    watchdog guard(done, std::chrono::seconds(120), "the one-CPU reclaim test");
    joiner pool;
    for (std::size_t r = 0; r < reclaimers; ++r) {
      pool.threads.emplace_back([&, holds = r % 2 == 0] {
        if (!cpus.empty()) { pin_to(cpus.front()); }
        // Start together, so that all reclaimers are runnable on the CPU at the same time.
        started.fetch_add(1);
        while (started.load() < reclaimers) {
          std::this_thread::yield();
        }
        auto const deadline = std::chrono::steady_clock::now() + run_for;
        std::size_t mine    = 0;
        for (std::size_t i = 0;
             i < rounds && fail.count.load() == 0 && std::chrono::steady_clock::now() < deadline;
             ++i) {
          try {
            auto a = mr.allocate_multiple_blocks(share * block_size);
            if (a->size() != share) { fail.add("wrong block count"); }
            // Half the reclaimers hold it while the others run, so that the counter swings between
            // the bound (charges fail, reclaims overlap) and well below it (credits come back).
            if (holds) { std::this_thread::yield(); }
          } catch (std::exception const& e) {
            fail.add(std::string("a reclaimer threw: ") + e.what());
          }
          ++mine;
        }
        total_rounds.fetch_add(mine);
        if (done_reclaimers.fetch_add(1) + 1 == reclaimers) { done.store(true); }
      });
    }
    pool.join();
    done.store(true);
  }
  INFO("first failure: " << fail.first << "; rounds " << total_rounds.load());
  CHECK(fail.count.load() == 0);
  CHECK(total_rounds.load() >= 1);
  mr.return_blocks(kept);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == blocks);
  CHECK(mr.get_slab_stats().slabs_grown == slabs);
}

TEST_CASE("Oversubscribed threads on two CPUs: the shard locks neither hang nor lose a block",
          "[fixed_size_host_mr][shards][lock][concurrent]")
{
  // Many more threads than CPUs, two shards: lock holders get preempted, waiters exhaust the spin
  // and sleep, and every unlock from state 2 must wake one.  A lost wake-up hangs the run, which
  // the watchdog turns into a failure.  Overridable for a long run outside the suite:
  // CUCASCADE_TEST_LOCK_STRESS_THREADS, CUCASCADE_TEST_LOCK_STRESS_SECONDS.
  std::size_t const threads =
    std::max<std::size_t>(env_or("CUCASCADE_TEST_LOCK_STRESS_THREADS", 32), 1);
  std::size_t const seconds =
    std::max<std::size_t>(env_or("CUCASCADE_TEST_LOCK_STRESS_SECONDS", 2), 1);
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t most       = 8;  // blocks a thread holds at a time
  std::size_t const capacity       = threads * most * block_size;
  std::size_t const slabs          = (threads * most + pool_size - 1) / pool_size;
  auto state = std::make_shared<slab_test_upstream::state>(slabs * pool_size * block_size);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, slabs, 1, 2);
  auto const cpus = allowed_cpus(2);
  INFO("threads " << threads << ", seconds " << seconds << ", cpus " << cpus.size());

  failures fail;
  std::atomic<bool> stop{false};
  std::atomic<bool> done{false};
  std::atomic<std::size_t> operations{0};
  {
    watchdog guard(done, std::chrono::seconds(seconds + 120), "the oversubscribed lock test");
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        if (!cpus.empty()) { pin_to(cpus[t % cpus.size()]); }
        std::mt19937_64 rng(97 + t);
        std::vector<fixed_multiple_blocks_allocation> mine;
        std::size_t held = 0;
        std::uint64_t i  = 0;
        while (!stop.load(std::memory_order_relaxed) && fail.count.load() == 0) {
          try {
            std::size_t const n = 1 + rng() % 4;
            if (held + n <= most && (mine.empty() || rng() % 2 == 0)) {
              auto a                  = mr.allocate_multiple_blocks(n * block_size);
              std::uint64_t const tag = (std::uint64_t{t} << 40) | i++;
              tag_all(*a, tag);
              if (!tags_intact(*a, tag)) { fail.add("a block was handed out twice"); }
              held += n;
              mine.push_back(std::move(a));
            } else if (!mine.empty()) {
              std::size_t const k = rng() % mine.size();
              held -= mine[k]->size();
              mine.erase(mine.begin() + static_cast<std::ptrdiff_t>(k));
            }
            operations.fetch_add(1, std::memory_order_relaxed);
          } catch (std::exception const& e) {
            fail.add(std::string("threw: ") + e.what());
          }
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    stop.store(true);
    pool.join();
    done.store(true);
  }
  INFO("first failure: " << fail.first << "; operations " << operations.load());
  CHECK(fail.count.load() == 0);
  CHECK(operations.load() > threads);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(mr.get_slab_stats().slabs_grown == slabs);
  CHECK(state->bad_deallocations.load() == 0);
}

TEST_CASE("Contended allocations and returns leave errno unchanged",
          "[fixed_size_host_mr][shards][lock][concurrent]")
{
  // Allocation and return run in destructors and other code that may be about to report errno.
  // Under contention the shard locks sleep and wake (FUTEX_WAIT often fails with EAGAIN when the
  // word changed first); they must not change the caller's errno.
  constexpr std::size_t threads    = 32;
  constexpr int sentinel           = 12345;
  constexpr std::size_t block_size = 16 * kib;
  constexpr std::size_t pool_size  = 16;
  constexpr std::size_t most       = 4;  // blocks a thread holds at a time
  constexpr std::size_t capacity   = threads * most * block_size;
  constexpr std::size_t slabs      = threads * most / pool_size;
  auto state                       = std::make_shared<slab_test_upstream::state>(capacity);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, slabs, 1, 2);
  // The first calls run one-time initializers outside the lock (the NVTX ranges' function-local
  // statistics, whose contended initialization may leave EAGAIN from libstdc++'s guard): run them
  // here, so that the threads below measure the lock.
  mr.allocate_multiple_blocks(block_size).reset();
  auto const cpus = allowed_cpus(2);

  std::atomic<std::size_t> changed{0};
  std::atomic<int> first_value{0};          // errno found after the first change
  std::atomic<std::size_t> first_where{0};  // 1: after allocate, 2: after return
  std::atomic<std::size_t> first_op{0};     // that thread's operation count at the time
  std::atomic<std::size_t> operations{0};
  std::atomic<bool> stop{false};
  std::atomic<bool> done{false};
  failures fail;
  {
    watchdog guard(done, std::chrono::seconds(120), "the errno test");
    joiner pool;
    for (std::size_t t = 0; t < threads; ++t) {
      pool.threads.emplace_back([&, t] {
        if (!cpus.empty()) { pin_to(cpus[t % cpus.size()]); }
        std::mt19937_64 rng(t);
        std::size_t mine = 0;
        auto note        = [&](std::size_t where) {
          int const value = errno;
          if (value == sentinel) { return; }
          if (changed.fetch_add(1) == 0) {
            first_value.store(value);
            first_where.store(where);
            first_op.store(mine);
          }
        };
        while (!stop.load(std::memory_order_relaxed)) {
          try {
            errno  = sentinel;
            auto a = mr.allocate_multiple_blocks((1 + rng() % most) * block_size);
            note(1);
            errno = sentinel;
            a.reset();
            note(2);
            ++mine;
            operations.fetch_add(2, std::memory_order_relaxed);
          } catch (std::exception const& e) {
            fail.add(std::string("threw: ") + e.what());
          }
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
    stop.store(true);
    pool.join();
    done.store(true);
  }
  INFO("first failure: " << fail.first << "; operations " << operations.load() << ", errno changed "
                         << changed.load() << " times; first: errno " << first_value.load()
                         << " after " << (first_where.load() == 1 ? "allocate" : "return")
                         << " at that thread's operation " << first_op.load());
  CHECK(fail.count.load() == 0);
  CHECK(changed.load() == 0);
  CHECK(mr.get_total_allocated_bytes() == 0);
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
}
