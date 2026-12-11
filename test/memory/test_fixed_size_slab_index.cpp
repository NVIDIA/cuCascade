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

// Unit tests of the slab index of fixed_size_host_memory_resource (an internal header): the slot
// set and the shard index single-threaded against a reference model, and the directory's reader
// protocol under concurrency.  The resource as a whole is tested in
// test_fixed_size_host_memory_resource_slabs.cpp and _shards.cpp.

#include "memory/fixed_size_slab_index.hpp"

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using cucascade::memory::detail::bit_range_mask;
using cucascade::memory::detail::shard_index;
using cucascade::memory::detail::slab_directory;
using cucascade::memory::detail::slot_set;

namespace {

using block_id = std::pair<std::size_t, std::size_t>;  // (slot, block)

/// What a shard index should hold: per slot its owner and which of its blocks are free.
struct model {
  model(std::size_t slots, std::size_t bps)
    : owner(slots, shard_index::no_owner), free(slots, std::vector<bool>(bps, false))
  {
  }

  [[nodiscard]] std::size_t slab_free(std::size_t s) const
  {
    return static_cast<std::size_t>(std::count(free[s].begin(), free[s].end(), true));
  }

  [[nodiscard]] bool completely_free(std::size_t s) const { return slab_free(s) == free[s].size(); }

  /// The blocks shard @p sid must hand out for a take of @p n: its slots in ascending order, the
  /// lowest free blocks of each.
  [[nodiscard]] std::vector<block_id> expected_take(std::uint32_t sid, std::size_t n) const
  {
    std::vector<block_id> out;
    for (std::size_t s = 0; s < owner.size() && out.size() < n; ++s) {
      if (owner[s] != sid) { continue; }
      for (std::size_t b = 0; b < free[s].size() && out.size() < n; ++b) {
        if (free[s][b]) { out.emplace_back(s, b); }
      }
    }
    return out;
  }

  std::vector<std::uint32_t> owner;
  std::vector<std::vector<bool>> free;
};

/// Every count and owner of @p index equals the model's.  No lock is taken: single-threaded.
void check_matches(shard_index& index, model const& m)
{
  std::size_t pool = 0;
  std::vector<std::size_t> shard_free(index.shard_count(), 0);
  std::vector<std::size_t> shard_free_slabs(index.shard_count(), 0);
  for (std::size_t s = 0; s < m.owner.size(); ++s) {
    INFO("slot " << s);
    REQUIRE(index.owner(s).load() == m.owner[s]);
    if (m.owner[s] == shard_index::no_owner) { continue; }
    REQUIRE(index.slab_free_blocks(s) == m.slab_free(s));
    for (std::size_t b = 0; b < index.blocks_per_slab(); ++b) {
      REQUIRE(index.block_free(s, b) == m.free[s][b]);
    }
    if (m.owner[s] == shard_index::pool_owner) {
      REQUIRE(m.completely_free(s));
      REQUIRE(index.pool().slabs.contains(s));
      ++pool;
      continue;
    }
    auto const sid = m.owner[s];
    shard_free[sid] += m.slab_free(s);
    if (m.completely_free(s)) { ++shard_free_slabs[sid]; }
    REQUIRE(index.shard_at(sid).with_free.contains(s) == (m.slab_free(s) > 0));
  }
  REQUIRE(index.pool().count.load() == pool);
  std::size_t total = pool * index.blocks_per_slab();
  for (std::size_t i = 0; i < index.shard_count(); ++i) {
    INFO("shard " << i);
    REQUIRE(index.shard_at(i).free_blocks.load() == shard_free[i]);
    REQUIRE(index.shard_at(i).free_slabs.load() == shard_free_slabs[i]);
    total += shard_free[i];
  }
  REQUIRE(index.free_blocks() == total);
}

/// Map @p slot fresh into the pool (index and model).
void map_to_pool(shard_index& index, model& m, std::size_t slot)
{
  index.prepare(slot);
  index.add_to_pool(slot);
  m.owner[slot] = shard_index::pool_owner;
  std::fill(m.free[slot].begin(), m.free[slot].end(), true);
}

/// Map @p slot fresh to shard @p sid (index and model).
void map_to_shard(shard_index& index, model& m, std::size_t slot, std::uint32_t sid)
{
  index.prepare(slot);
  index.add_to_shard(sid, slot);
  m.owner[slot] = sid;
  std::fill(m.free[slot].begin(), m.free[slot].end(), true);
}

/// Take @p n blocks for shard @p sid and check them against the model's leftmost-first order.
std::vector<block_id> take_checked(shard_index& index, model& m, std::uint32_t sid, std::size_t n)
{
  auto const expected = m.expected_take(sid, n);
  std::vector<block_id> got;
  std::size_t const count =
    index.take(sid, n, [&](std::size_t s, std::size_t b) { got.emplace_back(s, b); });
  REQUIRE(count == got.size());
  REQUIRE(got == expected);
  for (auto const& [s, b] : got) {
    m.free[s][b] = false;
  }
  return got;
}

/// Return @p blocks to their owners, as the resource does: per slot, bits then the count.
/// @return Slots that became completely free
std::vector<std::size_t> give_back(shard_index& index,
                                   model& m,
                                   std::vector<block_id> const& blocks)
{
  std::vector<std::size_t> became_free;
  for (std::size_t s = 0; s < m.owner.size(); ++s) {
    std::size_t n = 0;
    for (auto const& [slot, b] : blocks) {
      if (slot != s) { continue; }
      index.mark_free(s, b);
      m.free[s][b] = true;
      ++n;
    }
    if (n > 0 && index.publish_free(m.owner[s], s, n)) { became_free.push_back(s); }
  }
  return became_free;
}

}  // namespace

TEST_CASE("slab index bit helpers do not shift by 64", "[fixed_size_host_mr][slab_index]")
{
  CHECK(bit_range_mask(0, 64) == ~std::uint64_t{0});
  CHECK(bit_range_mask(63, 64) == (std::uint64_t{1} << 63));
  CHECK(bit_range_mask(0, 0) == 0);
  CHECK(bit_range_mask(64, 64) == 0);
  CHECK(bit_range_mask(3, 5) == 0b11000);
}

TEST_CASE("slot set finds its smallest and largest member at every size",
          "[fixed_size_host_mr][slab_index]")
{
  // One, two, three and four levels; sizes at and next to the word boundaries.
  auto const slots = GENERATE(std::size_t{1},
                              std::size_t{63},
                              std::size_t{64},
                              std::size_t{65},
                              std::size_t{4096},
                              std::size_t{4097},
                              std::size_t{300000});
  INFO("slots " << slots);
  slot_set set(slots);
  std::set<std::size_t> ref;
  std::mt19937_64 rng(slots);
  CHECK(set.empty());
  CHECK(set.leftmost() == slot_set::npos);
  CHECK(set.rightmost() == slot_set::npos);
  for (int i = 0; i < 20000; ++i) {
    // Mostly near the ends and at random, so that upper levels empty and fill again.
    std::size_t s = 0;
    switch (rng() % 3) {
      case 0: s = rng() % std::min<std::size_t>(slots, 130); break;
      case 1: s = slots - 1 - rng() % std::min<std::size_t>(slots, 130); break;
      default: s = rng() % slots; break;
    }
    if (rng() % 2 == 0) {
      set.insert(s);
      ref.insert(s);
    } else if (ref.count(s) != 0) {
      set.erase(s);
      ref.erase(s);
    }
    REQUIRE(set.contains(s) == (ref.count(s) != 0));
    REQUIRE(set.empty() == ref.empty());
    REQUIRE(set.leftmost() == (ref.empty() ? slot_set::npos : *ref.begin()));
    REQUIRE(set.rightmost() == (ref.empty() ? slot_set::npos : *ref.rbegin()));
  }
}

TEST_CASE("shard index: a shard takes its leftmost slab first and the lowest blocks first",
          "[fixed_size_host_mr][slab_index]")
{
  constexpr std::size_t bps = 70;  // two bitmap words, the second one partly used
  shard_index index(8, bps, 2);
  model m(8, bps);
  map_to_shard(index, m, 5, 0);
  map_to_shard(index, m, 2, 0);
  map_to_shard(index, m, 7, 1);
  check_matches(index, m);

  auto a = take_checked(index, m, 0, 3);  // (2,0) (2,1) (2,2)
  CHECK(a.front() == block_id{2, 0});
  auto b = take_checked(index, m, 0, bps);  // the rest of slot 2, then the start of slot 5
  CHECK(b.front() == block_id{2, 3});
  CHECK(b.back() == block_id{5, 2});
  check_matches(index, m);
  // A hole in the leftmost slab is filled before the next slab is touched.
  give_back(index, m, {{2, 40}, {2, 7}});
  auto c = take_checked(index, m, 0, 3);
  CHECK(c == std::vector<block_id>{{2, 7}, {2, 40}, {5, 3}});
  // Shard 1 never sees shard 0's slabs.
  auto d = take_checked(index, m, 1, 2 * bps);
  CHECK(d.size() == bps);
  CHECK(d.front().first == 7);
  CHECK(take_checked(index, m, 1, 1).empty());
  check_matches(index, m);
}

TEST_CASE("shard index: the pool hands out its leftmost slab and releases from the right",
          "[fixed_size_host_mr][slab_index]")
{
  constexpr std::size_t bps = 16;
  shard_index index(10, bps, 3);
  model m(10, bps);
  for (std::size_t s : {6, 1, 9, 4}) {
    map_to_pool(index, m, s);
  }
  check_matches(index, m);
  CHECK(index.pool().slabs.leftmost() == 1);
  CHECK(index.pool().slabs.rightmost() == 9);

  REQUIRE(index.adopt(2));
  m.owner[1] = 2;
  REQUIRE(index.adopt(0));
  m.owner[4] = 0;
  check_matches(index, m);
  auto taken = take_checked(index, m, 2, bps + 1);  // all of slot 1; shard 2 has nothing else
  CHECK(taken.size() == bps);

  // The rightmost pool slab goes first.
  CHECK(index.pool().slabs.rightmost() == 9);
  index.unmap_from_pool(9);
  m.owner[9] = shard_index::no_owner;
  CHECK(index.pool().slabs.rightmost() == 6);
  check_matches(index, m);

  // A completely free slab can go back to the pool; a partly used one stays.
  auto got = take_checked(index, m, 0, 1);  // slot 4 partly used
  CHECK(index.all_free_to_pool(0) == 0);
  give_back(index, m, got);
  CHECK(index.all_free_to_pool(0) == 1);
  m.owner[4] = shard_index::pool_owner;
  check_matches(index, m);
  give_back(index, m, taken);
  index.to_pool(2, 1);
  m.owner[1] = shard_index::pool_owner;
  check_matches(index, m);
  CHECK(index.pool().slabs.leftmost() == 1);
  CHECK(index.pool().count.load() == 3);
  while (index.adopt(1)) {}
  CHECK(index.pool().count.load() == 0);
  CHECK(index.shard_at(1).free_slabs.load() == 3);
  CHECK(index.shard_at(1).free_blocks.load() == 3 * bps);
}

TEST_CASE("shard index: only completely free slabs move between shards",
          "[fixed_size_host_mr][slab_index]")
{
  constexpr std::size_t bps = 5;
  shard_index index(6, bps, 2);
  model m(6, bps);
  map_to_shard(index, m, 0, 0);
  map_to_shard(index, m, 3, 0);
  auto held = take_checked(index, m, 0, 1);  // slot 0 partly used
  CHECK(index.shard_at(0).free_slabs.load() == 1);

  REQUIRE(index.move_free_slab(0, 1));  // slot 3, the only completely free one
  m.owner[3] = 1;
  CHECK_FALSE(index.move_free_slab(0, 1));
  check_matches(index, m);
  CHECK(take_checked(index, m, 1, 2) == std::vector<block_id>{{3, 0}, {3, 1}});
  CHECK_FALSE(index.move_free_slab(1, 0));  // slot 3 is partly used now

  // Once its last block is back, slot 0 can move.
  CHECK(give_back(index, m, held) == std::vector<std::size_t>{0});
  REQUIRE(index.move_free_slab(0, 1));
  m.owner[0] = 1;
  check_matches(index, m);
  CHECK(index.shard_at(0).free_blocks.load() == 0);
  CHECK(index.shard_at(1).free_blocks.load() == 2 * bps - 2);
}

TEST_CASE("shard index: random operations keep every count exact, one shard or several",
          "[fixed_size_host_mr][slab_index]")
{
  auto const [slots, bps, shards] = GENERATE(table<std::size_t, std::size_t, std::size_t>(
    {{1, 1, 1}, {7, 3, 1}, {40, 70, 4}, {130, 16, 3}, {20, 128, 8}}));
  INFO("slots " << slots << ", blocks per slab " << bps << ", shards " << shards);
  shard_index index(slots, bps, shards);
  REQUIRE(index.shard_count() == shards);
  model m(slots, bps);
  std::mt19937_64 rng(slots * 131 + bps * 7 + shards);
  std::vector<block_id> held;

  for (int op = 0; op < 4000; ++op) {
    auto const sid = static_cast<std::uint32_t>(rng() % shards);
    switch (rng() % 8) {
      case 0: {  // map a fresh slab, to the pool or a shard
        std::size_t s = 0;
        while (s < slots && m.owner[s] != shard_index::no_owner) {
          ++s;
        }
        if (s == slots) { break; }
        if (rng() % 2 == 0) {
          map_to_pool(index, m, s);
        } else {
          map_to_shard(index, m, s, sid);
        }
        break;
      }
      case 1:
      case 2: {  // take
        auto got = take_checked(index, m, sid, 1 + rng() % (2 * bps));
        held.insert(held.end(), got.begin(), got.end());
        break;
      }
      case 3: {  // return a random part of what is held
        std::shuffle(held.begin(), held.end(), rng);
        std::size_t const n = held.empty() ? 0 : 1 + rng() % held.size();
        std::vector<block_id> back(held.end() - static_cast<std::ptrdiff_t>(n), held.end());
        held.resize(held.size() - n);
        give_back(index, m, back);
        break;
      }
      case 4: {  // adopt the pool's leftmost slab
        std::size_t expected = slots;
        for (std::size_t s = 0; s < slots; ++s) {
          if (m.owner[s] == shard_index::pool_owner) {
            expected = s;
            break;
          }
        }
        REQUIRE(index.adopt(sid) == (expected != slots));
        if (expected != slots) { m.owner[expected] = sid; }
        break;
      }
      case 5: {  // move a completely free slab to another shard
        auto const to = static_cast<std::uint32_t>(rng() % shards);
        if (to == sid) { break; }
        bool const any = [&] {
          for (std::size_t s = 0; s < slots; ++s) {
            if (m.owner[s] == sid && m.completely_free(s)) { return true; }
          }
          return false;
        }();
        REQUIRE(index.move_free_slab(sid, to) == any);
        if (!any) { break; }
        std::size_t moved = 0;
        for (std::size_t s = 0; s < slots; ++s) {
          if (m.owner[s] == sid && index.owner(s).load() == to) {
            REQUIRE(m.completely_free(s));
            m.owner[s] = to;
            ++moved;
          }
        }
        REQUIRE(moved == 1);
        break;
      }
      case 6: {  // every completely free slab of a shard to the pool
        std::size_t expected = 0;
        for (std::size_t s = 0; s < slots; ++s) {
          if (m.owner[s] == sid && m.completely_free(s)) {
            m.owner[s] = shard_index::pool_owner;
            ++expected;
          }
        }
        REQUIRE(index.all_free_to_pool(sid) == expected);
        break;
      }
      default: {  // release the pool's rightmost slab
        std::size_t const s  = index.pool().slabs.rightmost();
        std::size_t expected = slot_set::npos;
        for (std::size_t t = slots; t-- > 0;) {
          if (m.owner[t] == shard_index::pool_owner) {
            expected = t;
            break;
          }
        }
        REQUIRE(s == expected);
        if (s == slot_set::npos) { break; }
        index.unmap_from_pool(s);
        m.owner[s] = shard_index::no_owner;
        break;
      }
    }
    check_matches(index, m);
  }
}

TEST_CASE("shard index: the shard count is clamped to [1, 1024]",
          "[fixed_size_host_mr][slab_index]")
{
  CHECK(shard_index(4, 4, 0).shard_count() == 1);
  CHECK(shard_index(4, 4, 1).shard_count() == 1);
  CHECK(shard_index(4, 4, 5000).shard_count() == shard_index::max_shards);
}

TEST_CASE("slab directory finds the slab of any byte of it, whatever the alignment",
          "[fixed_size_host_mr][slab_index]")
{
  constexpr std::size_t slab_bytes = 1000;  // not a power of two
  slab_directory dir(8, slab_bytes);
  CHECK(dir.stripe_count() == slab_directory::min_stripes);
  CHECK(slab_directory(8, slab_bytes, 20).stripe_count() == 32);  // one per shard, power of two
  CHECK(slab_directory(8, slab_bytes, 3).stripe_count() == 16);
  std::vector<bool> mapped(8, false);
  auto keep = [&](std::size_t s) { return static_cast<bool>(mapped[s]); };
  // Slabs out of address order, 16-byte aligned only, some touching.
  std::vector<std::pair<std::uintptr_t, std::size_t>> slabs{
    {0x10010, 0}, {0x5000, 1}, {0x103F8, 2}, {0x7FF0, 3}};
  for (auto const& [base, slot] : slabs) {
    dir.insert(base, slot, keep);
    mapped[slot] = true;
  }
  {
    slab_directory::reader r(dir);
    for (auto const& [base, slot] : slabs) {
      std::uintptr_t found = 0;
      CHECK(r.find(base, found) == slot);
      CHECK(found == base);
      CHECK(r.find(base + slab_bytes - 1, found) == slot);
    }
    std::uintptr_t found = 0;
    CHECK(r.find(0x5000 + slab_bytes, found) == slab_directory::npos);
    CHECK(r.find(0x4FFF, found) == slab_directory::npos);
  }
  // Slot 1 released, then reused at another address: the stale entry is dropped.
  mapped[1] = false;
  dir.insert(0x20000, 1, keep);
  mapped[1] = true;
  slab_directory::reader r(dir);
  std::uintptr_t found = 0;
  CHECK(r.find(0x5000, found) == slab_directory::npos);
  CHECK(r.find(0x20000 + 10, found) == 1);
  CHECK(r.find(0x7FF0 + 999, found) == 3);
}

namespace {

/// Errors seen on worker threads (Catch2 assertions are not thread-safe): a count and the first
/// message.
struct thread_errors {
  std::atomic<std::size_t> count{0};
  std::mutex mutex;
  std::string first;

  void add(char const* what)
  {
    if (count.fetch_add(1) == 0) {
      std::lock_guard lock(mutex);
      first = what;
    }
  }
};

/// Joins its threads on every exit path, after telling them to stop.
struct joiner {
  std::atomic<bool>& stop;
  std::vector<std::thread> threads;

  ~joiner()
  {
    stop.store(true);
    for (auto& t : threads) {
      if (t.joinable()) { t.join(); }
    }
  }
};

}  // namespace

TEST_CASE("slab directory: concurrent lookups stay exact while the writer rewrites and flips",
          "[fixed_size_host_mr][slab_index][concurrent]")
{
  // One writer re-maps two churn slots over and over (the same slot at different addresses, the
  // same address range for different slots), so that every rewrite moves the entries of the
  // fixed slabs; readers look up random bytes of the fixed slabs, and of churn slabs handed to
  // them by the writer, and check slot and base.  A reader that read a table while it was being
  // rewritten would find a wrong slot or none.
  constexpr std::size_t fixed      = 30;
  constexpr std::size_t slab_bytes = 4096;
  constexpr std::size_t gap        = 2 * slab_bytes;  // room between fixed slabs
  constexpr std::size_t churn_a    = 0;
  constexpr std::size_t churn_b    = fixed + 1;
  constexpr std::size_t slots      = fixed + 2;
  constexpr std::size_t readers    = 3;
  constexpr auto run_for           = std::chrono::milliseconds(1500);

  slab_directory dir(slots, slab_bytes);
  std::vector<std::atomic<bool>> mapped(slots);
  auto keep = [&](std::size_t s) { return mapped[s].load(std::memory_order_relaxed); };
  // Fixed slab k (slot k + 1) at base_of(k); churn ranges below, between and above them.
  std::uintptr_t const first_base = std::uintptr_t{1} << 30;
  auto base_of = [&](std::size_t k) { return first_base + k * (slab_bytes + gap) + 16 * k; };
  std::uintptr_t const churn_ranges[3] = {
    first_base - 3 * slab_bytes,                // below every fixed slab
    base_of(fixed / 2) + slab_bytes + 16,       // in the gap after the middle one
    base_of(fixed - 1) + 5 * slab_bytes + 48};  // above every fixed slab
  for (std::size_t k = 0; k < fixed; ++k) {
    dir.insert(base_of(k), k + 1, keep);
    mapped[k + 1].store(true);
  }

  // A churn slab handed from the writer to readers: readers announce themselves in holders,
  // then check live; the writer clears live and waits for holders before it unmaps the slab.
  struct handover {
    std::atomic<std::size_t> holders{0};
    std::atomic<bool> live{false};
    std::atomic<std::uintptr_t> base{0};
  };
  handover churn[2];
  std::size_t const churn_slot[2] = {churn_a, churn_b};

  std::atomic<bool> stop{false};
  std::atomic<std::size_t> lookups{0};
  std::atomic<std::size_t> flips{0};
  thread_errors errors;
  {
    joiner threads{stop, {}};
    threads.threads.emplace_back([&] {
      std::size_t phase = 0;
      auto unmap        = [&](std::size_t c) {
        churn[c].live.store(false, std::memory_order_seq_cst);
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (churn[c].holders.load(std::memory_order_seq_cst) != 0) {
          if (std::chrono::steady_clock::now() > deadline) {
            errors.add("a reader held a churn slab for 10 s");
            stop.store(true);
            return;
          }
          std::this_thread::yield();
        }
        mapped[churn_slot[c]].store(false, std::memory_order_relaxed);
      };
      auto map = [&](std::size_t c, std::uintptr_t base) {
        dir.insert(base, churn_slot[c], keep);
        mapped[churn_slot[c]].store(true, std::memory_order_relaxed);
        churn[c].base.store(base, std::memory_order_relaxed);
        churn[c].live.store(true, std::memory_order_seq_cst);  // hands it over
        flips.fetch_add(1, std::memory_order_relaxed);
      };
      while (!stop.load(std::memory_order_relaxed)) {
        // (a, b) cycles over the ranges (0, 1) -> (1, 2) -> (2, 0): slot a takes the range slot
        // b had, slot b a new one.  Both are unmapped first, so that no range is mapped twice.
        unmap(0);
        unmap(1);
        map(0, churn_ranges[phase % 3]);
        map(1, churn_ranges[(phase + 1) % 3]);
        ++phase;
      }
    });
    for (std::size_t r = 0; r < readers; ++r) {
      threads.threads.emplace_back([&, r] {
        std::mt19937_64 rng(1234 + r);
        while (!stop.load(std::memory_order_relaxed)) {
          {
            slab_directory::reader const reader(dir);
            for (int i = 0; i < 4; ++i) {
              std::size_t const k       = rng() % fixed;
              std::uintptr_t const p    = base_of(k) + rng() % slab_bytes;
              std::uintptr_t found_base = 0;
              std::size_t const slot    = reader.find(p, found_base);
              if (slot != k + 1) { errors.add("lookup of a fixed slab found the wrong slot"); }
              if (slot != slab_directory::npos && found_base != base_of(k)) {
                errors.add("lookup of a fixed slab found the wrong base");
              }
            }
          }
          auto& h = churn[rng() % 2];
          h.holders.fetch_add(1, std::memory_order_seq_cst);
          if (h.live.load(std::memory_order_seq_cst)) {
            std::uintptr_t const base = h.base.load(std::memory_order_relaxed);
            std::size_t const slot    = static_cast<std::size_t>(&h - churn);
            std::uintptr_t found_base = 0;
            // Look up in a read section opened after the handover, as a returner does.
            slab_directory::reader const fresh(dir);
            if (fresh.find(base + rng() % slab_bytes, found_base) != churn_slot[slot] ||
                found_base != base) {
              errors.add("lookup of a churn slab handed over by the writer failed");
            }
          }
          h.holders.fetch_sub(1, std::memory_order_seq_cst);
          lookups.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    auto const deadline = std::chrono::steady_clock::now() + run_for;
    while (std::chrono::steady_clock::now() < deadline && errors.count.load() == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  INFO("first error: " << errors.first << "; lookups " << lookups.load() << ", inserts "
                       << flips.load());
  CHECK(errors.count.load() == 0);
  CHECK(flips.load() > 1000);
  CHECK(lookups.load() > 1000);
}
