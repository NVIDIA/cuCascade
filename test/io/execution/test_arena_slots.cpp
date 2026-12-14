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

// The slots of a shared arena (arena_slots) and the block-aligned window layout.  Host memory
// stands in for the device arena: the accounting is the same.

#include "io/execution/exec_test_utils.hpp"

#include <cucascade/io/execution/arena_slots.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using namespace std::chrono_literals;

/// An arena of host memory with a pool over it.
struct arena {
  arena(std::size_t slots, std::size_t slot_bytes, std::size_t first = 0)
    : memory(first + slots * slot_bytes, std::uint8_t{0}),
      pool(std::make_shared<arena_slots>(
        slots, slot_bytes, first, storage_placement{storage_kind::device, -1, 3}))
  {
    pool->set_base(memory.data());
  }

  std::vector<std::uint8_t> memory;
  std::shared_ptr<arena_slots> pool;
};

/// A lease of @p lanes units of @p ledger that also holds @p slots slots of @p pool.
[[nodiscard]] execution_lease lease_with_slots(std::shared_ptr<execution_ledger> const& ledger,
                                               arena_slots& pool,
                                               std::size_t lanes,
                                               std::size_t slots)
{
  auto lease = ledger->try_acquire({traffic_class::demand, lanes});
  REQUIRE(lease.valid());
  auto reserved = pool.ledger()->try_acquire({traffic_class::demand, slots});
  if (!reserved.valid()) { return {}; }
  REQUIRE(lease.attach_slots(std::move(reserved)));
  return lease;
}

/// Lets a thread waiting in @c arena_slots::take go on every exit path, a failed assertion
/// included.  Declare it after the waiter: it then fires before the waiter is joined.
struct release_waiters {
  ~release_waiters()
  {
    stopping.store(true);
    pool.wake_all();
  }
  std::atomic<bool>& stopping;
  arena_slots& pool;
};

/// Run @p work on a thread and wait for it, bounded.
template <class Work>
[[nodiscard]] auto bounded(Work&& work)
{
  auto task = std::async(std::launch::async, std::forward<Work>(work));
  REQUIRE(task.wait_for(wait_bound) == std::future_status::ready);
  return task.get();
}

}  // namespace

TEST_CASE("arena slots: raw slots are taken, given back and preferred", "[io_exec][slots]")
{
  arena a(4, 64 * KiB, 128 * KiB);
  auto& pool = *a.pool;
  CHECK(pool.slots() == 4);
  CHECK(pool.in_service() == 4);
  CHECK(pool.reservable() == 4);
  CHECK(pool.block_bytes() == 64 * KiB);
  CHECK(pool.outstanding_blocks() == 0);

  // Handed out from the first slot of the pool's part of the arena.
  auto const first = pool.try_take();
  REQUIRE(first);
  CHECK(*first == 128 * KiB);
  CHECK(pool.slot_of(*first + 100) == *first);
  CHECK(pool.contains(a.memory.data() + *first));
  CHECK_FALSE(pool.contains(a.memory.data()));
  CHECK(pool.outstanding_blocks() == 1);
  pool.give(*first);
  CHECK(pool.outstanding_blocks() == 0);

  // Slots the transport registered go first; the others are still handed out, last.
  pool.lay_out([](std::size_t offset) { return offset >= 128 * KiB + 2 * 64 * KiB; });
  std::vector<std::size_t> order;
  while (auto const offset = pool.try_take()) {
    order.push_back(*offset);
  }
  REQUIRE(order.size() == 4);
  CHECK(order[0] == 128 * KiB + 2 * 64 * KiB);
  CHECK(order[1] == 128 * KiB + 3 * 64 * KiB);
  CHECK(order[2] == 128 * KiB);
  CHECK(order[3] == 128 * KiB + 64 * KiB);
  CHECK_FALSE(pool.try_take());
  // A slot keeps its place when it comes back: an unregistered one does not jump the queue.
  pool.give(order[2]);
  pool.give(order[0]);
  CHECK(*pool.try_take() == order[0]);
  CHECK(*pool.try_take() == order[2]);
  for (auto const offset : order) {
    pool.give(offset);
  }
  CHECK(pool.outstanding_blocks() == 0);
}

TEST_CASE("arena slots: a lease's slots are its own, idle or not", "[io_exec][slots]")
{
  arena a(3, 16 * KiB);
  auto& pool = *a.pool;
  auto lanes = execution_ledger::create(4, 0, 0);
  auto lease = lease_with_slots(lanes, pool, 1, 2);
  REQUIRE(lease.valid());
  CHECK(lease.device_slots() == 2);
  CHECK(pool.reservable() == 1);

  // Unleased users see one slot, however long the reserved two sit idle.
  auto const legacy = pool.try_take();
  REQUIRE(legacy);
  CHECK_FALSE(pool.try_take());
  CHECK(pool.checkout(1).empty());
  // A second lease cannot be backed, and holds nothing for having asked.
  CHECK_FALSE(lease_with_slots(lanes, pool, 1, 1).valid());
  CHECK(lanes->counts().reserved_units == 1);

  // The lease finds exactly what it reserved, at once.
  auto spans = pool.checkout(lease, 5);
  REQUIRE(spans.size() == 2);
  for (auto const& span : spans) {
    CHECK(span.size == 16 * KiB);
    CHECK(span.placement.kind == storage_kind::device);
    CHECK(span.placement.device == 3);
    CHECK(pool.contains(span.data));
  }
  CHECK(spans[0].data != spans[1].data);
  CHECK(pool.outstanding_blocks() == 3);
  CHECK(pool.checkout(lease, 1).empty());

  // A slot is storage: it returns when the last copy of its span goes, and then to the lease.
  auto copy = spans[0].subspan(100, 200);
  spans[0].reset();
  CHECK(pool.outstanding_blocks() == 3);
  copy.reset();
  CHECK(pool.outstanding_blocks() == 2);
  CHECK_FALSE(pool.try_take());  // still the lease's
  auto again = pool.checkout(lease, 1);
  REQUIRE(again.size() == 1);

  // The lease goes while two of its slots are still out: they stay accounted until they return,
  // and only then can anyone else have them.
  lease.release();
  CHECK(pool.reservable() == 0);
  CHECK(pool.ledger()->counts().reserved_units == 2);
  again.clear();
  CHECK(pool.reservable() == 1);
  auto const freed = pool.try_take();
  REQUIRE(freed);
  spans.clear();
  CHECK(pool.ledger()->counts().reserved_units == 0);
  pool.give(*freed);
  pool.give(*legacy);
  CHECK(pool.outstanding_blocks() == 0);
  CHECK(pool.reservable() == 3);
}

TEST_CASE("arena slots: a lease of another pool or without slots takes like unleased work",
          "[io_exec][slots]")
{
  arena a(2, 16 * KiB);
  arena other(2, 16 * KiB);
  auto lanes   = execution_ledger::create(4, 0, 0);
  auto plain   = lanes->try_acquire({traffic_class::demand, 1});
  auto foreign = lease_with_slots(lanes, *other.pool, 1, 2);
  REQUIRE(plain.valid());
  REQUIRE(foreign.valid());

  auto first = a.pool->checkout(plain, 1);
  REQUIRE(first.size() == 1);
  CHECK(a.pool->ledger()->counts().unleased_busy_units == 1);
  auto second = a.pool->checkout(foreign, 5);
  REQUIRE(second.size() == 1);
  CHECK(a.pool->ledger()->counts().unleased_busy_units == 2);
  CHECK(other.pool->outstanding_blocks() == 0);  // the foreign reservation was not touched
}

TEST_CASE("arena slots: a waiting unleased user gets a slot when one is freed", "[io_exec][slots]")
{
  arena a(1, 16 * KiB);
  auto& pool = *a.pool;
  std::atomic<bool> stopping{false};

  SECTION("when a raw slot is given back")
  {
    auto const held = pool.try_take();
    REQUIRE(held);
    auto waiter = std::async(std::launch::async, [&] { return pool.take(stopping); });
    release_waiters const on_exit{stopping, pool};
    CHECK(waiter.wait_for(50ms) == std::future_status::timeout);
    pool.give(*held);
    REQUIRE(waiter.wait_for(wait_bound) == std::future_status::ready);
    auto const got = waiter.get();
    REQUIRE(got);
    pool.give(*got);
  }

  SECTION("when a lease releases its reservation")
  {
    auto lanes = execution_ledger::create(1, 0, 0);
    auto lease = lease_with_slots(lanes, pool, 1, 1);
    REQUIRE(lease.valid());
    auto waiter = std::async(std::launch::async, [&] { return pool.take(stopping); });
    release_waiters const on_exit{stopping, pool};
    CHECK(waiter.wait_for(50ms) == std::future_status::timeout);
    lease.release();
    REQUIRE(waiter.wait_for(wait_bound) == std::future_status::ready);
    auto const got = waiter.get();
    REQUIRE(got);
    pool.give(*got);
  }

  SECTION("when the span of the last slot goes")
  {
    auto spans = pool.checkout(1);
    REQUIRE(spans.size() == 1);
    auto waiter = std::async(std::launch::async, [&] { return pool.take(stopping); });
    release_waiters const on_exit{stopping, pool};
    CHECK(waiter.wait_for(50ms) == std::future_status::timeout);
    spans.clear();
    REQUIRE(waiter.wait_for(wait_bound) == std::future_status::ready);
    auto const got = waiter.get();
    REQUIRE(got);
    pool.give(*got);
  }

  SECTION("it gives up when its owner stops")
  {
    auto const held = pool.try_take();
    REQUIRE(held);
    auto waiter = std::async(std::launch::async, [&] { return pool.take(stopping); });
    release_waiters const on_exit{stopping, pool};
    CHECK(waiter.wait_for(50ms) == std::future_status::timeout);
    stopping.store(true);
    pool.wake_all();
    REQUIRE(waiter.wait_for(wait_bound) == std::future_status::ready);
    CHECK_FALSE(waiter.get());
    pool.give(*held);
  }

  SECTION("it gives up when the last slot is retired")
  {
    auto const held = pool.try_take();
    REQUIRE(held);
    auto waiter = std::async(std::launch::async, [&] { return pool.take(stopping); });
    release_waiters const on_exit{stopping, pool};
    CHECK(waiter.wait_for(50ms) == std::future_status::timeout);
    CHECK(pool.retire() == 0);
    REQUIRE(waiter.wait_for(wait_bound) == std::future_status::ready);
    CHECK_FALSE(waiter.get());
    CHECK(pool.in_service() == 0);
    CHECK(pool.slots() == 1);
    CHECK_FALSE(pool.try_take());
    CHECK_FALSE(bounded([&] { return pool.take(stopping); }));
  }
}

TEST_CASE("arena slots: a retired slot leaves the arena smaller for everyone", "[io_exec][slots]")
{
  arena a(3, 16 * KiB);
  auto& pool = *a.pool;
  CHECK(pool.ledger()->set_protected_units(2) == 2);
  auto const taken = pool.try_take();
  REQUIRE(taken);
  CHECK_FALSE(pool.try_take());  // two of the three are for leases only
  CHECK(pool.retire() == 2);
  CHECK(pool.in_service() == 2);
  CHECK(pool.outstanding_blocks() == 0);
  // The protection cannot exceed what is left.
  CHECK(pool.ledger()->counts().protected_units == 2);
  CHECK_FALSE(pool.try_take());
  auto lanes = execution_ledger::create(1, 0, 0);
  CHECK(lease_with_slots(lanes, pool, 1, 2).valid());
}

TEST_CASE("arena slots: a span keeps the arena alive and tells waiters when it returns",
          "[io_exec][slots]")
{
  struct owner {
    explicit owner(std::atomic<bool>& flag) : gone(flag) {}
    ~owner() { gone.store(true); }
    std::atomic<bool>& gone;
    arena memory{2, 16 * KiB};
  };
  std::atomic<bool> gone{false};
  auto keeper = std::make_shared<owner>(gone);
  // The pool is reached through its owner, as a GPU's arena reaches its pools.
  std::shared_ptr<arena_slots> pool = keeper->memory.pool;
  pool->keep_alive(keeper);
  std::atomic<int> returns{0};
  auto subscription = pool->storage_returned().subscribe([&](std::uint64_t) { ++returns; });

  auto spans = pool->checkout(2);
  REQUIRE(spans.size() == 2);
  pool.reset();
  keeper.reset();
  CHECK_FALSE(gone.load());  // the spans hold the arena
  std::fill(spans[0].data, spans[0].data + spans[0].size, std::uint8_t{7});
  spans.pop_back();
  CHECK(returns.load() == 1);
  CHECK_FALSE(gone.load());
  subscription.reset();
  spans.clear();
  CHECK(gone.load());
}

TEST_CASE("backed window: an aligned layout gives every block an aligned file window",
          "[io_exec][layout]")
{
  constexpr std::size_t page = 4096;
  auto const window_of       = [](std::size_t blocks, std::size_t block_bytes) {
    std::vector<owned_span> spans;
    for (std::size_t i = 0; i < blocks; ++i) {
      spans.push_back(make_span(block_bytes));
    }
    return backed_window{std::move(spans)};
  };

  SECTION("one unaligned range across blocks")
  {
    auto window = window_of(2, 64 * KiB);
    std::vector<range> const ranges{range{10'000, 100'000}};
    auto layout = window.lay_out_aligned(ranges, 0, 0, page);
    REQUIRE(layout.extents.size() == 2);
    // The first window starts on the page below the range and fills its block.
    CHECK(layout.extents[0].file.offset == 8192);
    CHECK(layout.extents[0].file.size == 64 * KiB);
    CHECK(layout.extents[0].storage.data == window.spans()[0].data);
    // The second continues where the first ended and ends on the page above the range.
    CHECK(layout.extents[1].file.offset == 8192 + 64 * KiB);
    CHECK(layout.extents[1].file.end() == 110'592);
    CHECK(layout.extents[1].storage.data == window.spans()[1].data);
    CHECK(layout.bytes == 100'000);
    CHECK(layout.next_range == 1);
    CHECK(layout.next_offset == 0);
    for (auto const& extent : layout.extents) {
      CHECK(extent.file.offset % page == 0);
      CHECK(extent.file.size % page == 0);
      CHECK(extent.storage.size == extent.file.size);
    }
  }

  SECTION("a range longer than the window continues in the next one")
  {
    auto window = window_of(1, 64 * KiB);
    std::vector<range> const ranges{range{5000, 200'000}};
    auto first = window.lay_out_aligned(ranges, 0, 0, page);
    REQUIRE(first.extents.size() == 1);
    CHECK(first.extents[0].file.offset == 4096);
    CHECK(first.extents[0].file.size == 64 * KiB);
    CHECK(first.next_range == 0);
    CHECK(first.next_offset == 4096 + 64 * KiB - 5000);
    CHECK(first.bytes == first.next_offset);
    auto second = window.lay_out_aligned(ranges, first.next_range, first.next_offset, page);
    REQUIRE(second.extents.size() == 1);
    // Exactly where the first stopped: no byte is read twice.
    CHECK(second.extents[0].file.offset == first.extents[0].file.end());
  }

  SECTION("small gaps and ranges inside the padding share a window, large gaps do not")
  {
    auto window = window_of(4, 64 * KiB);
    std::vector<range> const ranges{
      range{100, 1000},      // window 0
      range{2000, 500},      // inside the padding of the first: free
      range{6000, 1000},     // a gap of 3500 bytes: read through with max_gap 4096
      range{40'000, 100},    // a gap too large: its own window
      range{1'000'000, 10},  // far away
    };
    auto layout = window.lay_out_aligned(ranges, 0, 0, page, 4096);
    REQUIRE(layout.extents.size() == 3);
    CHECK(layout.extents[0].file.offset == 0);
    CHECK(layout.extents[0].file.size == 8192);
    CHECK(layout.extents[1].file.offset == 36'864);
    CHECK(layout.extents[1].file.size == 4096);
    CHECK(layout.extents[2].file.offset == 999'424);
    CHECK(layout.extents[2].file.size == 4096);
    CHECK(layout.bytes == 1000 + 500 + 1000 + 100 + 10);
    CHECK(layout.next_range == ranges.size());

    // Without a gap allowance only the padding is shared.
    auto strict = window.lay_out_aligned(ranges, 0, 0, page, 0);
    REQUIRE(strict.extents.size() == 4);
    CHECK(strict.extents[0].file.size == 4096);
    CHECK(strict.extents[1].file.offset == 4096);
    CHECK(strict.extents[1].file.size == 4096);
    // Extents never overlap and are sorted: what a context requires of a request.
    for (std::size_t i = 1; i < strict.extents.size(); ++i) {
      CHECK(strict.extents[i].file.offset >= strict.extents[i - 1].file.end());
    }
  }

  SECTION("every wanted byte is covered exactly by the extents")
  {
    auto window = window_of(3, 16 * KiB);
    std::vector<range> const ranges{range{3, 20'000}, range{20'010, 9000}, range{70'000, 5000}};
    std::vector<rx_extent> extents;
    std::size_t next   = 0;
    std::size_t skip   = 0;
    std::size_t placed = 0;
    for (int round = 0; round < 8 && next < ranges.size(); ++round) {
      auto layout = window.lay_out_aligned(ranges, next, skip, page, 64);
      REQUIRE_FALSE(layout.extents.empty());
      placed += layout.bytes;
      next = layout.next_range;
      skip = layout.next_offset;
      for (auto& extent : layout.extents) {
        extents.push_back(std::move(extent));
      }
    }
    CHECK(next == ranges.size());
    CHECK(placed == 20'000 + 9000 + 5000);
    staged_result staged;
    for (auto const& extent : extents) {
      staged_extent done;
      done.file    = extent.file;
      done.storage = extent.storage;
      done.status  = extent_status::valid;
      staged.extents.push_back(std::move(done));
    }
    for (auto const& wanted : ranges) {
      CHECK(staged.covers(wanted));
    }
    for (std::size_t i = 1; i < extents.size(); ++i) {
      CHECK(extents[i].file.offset >= extents[i - 1].file.end());
    }
  }

  SECTION("blocks that are not a multiple of the alignment keep the packed layout")
  {
    auto window = window_of(1, 5000);
    std::vector<range> const ranges{range{100, 1000}};
    auto layout = window.lay_out_aligned(ranges, 0, 0, page);
    REQUIRE(layout.extents.size() == 1);
    CHECK(layout.extents[0].file.offset == 100);
    CHECK(layout.extents[0].file.size == 1000);
  }
}
