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
#include "utils/detached_task.hpp"

#include <cucascade/memory/detail/fifo_ring_buffer.hpp>
#include <cucascade/memory/stream_pool.hpp>

#include <catch2/catch_all.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

using cucascade::memory::borrowed_stream;
using cucascade::memory::exclusive_stream_pool;
using cucascade::memory::detail::fifo_ring_buffer;
using cucascade::test::becomes_ready;
using cucascade::test::run_detached;
using cucascade::test::scoped_allocation_counter;
using cucascade::test::stays_blocked;

namespace {

// Move-only, non-default-constructible, non-move-assignable handle verifying that
// fifo_ring_buffer imposes only minimal move-constructibility and destructibility requirements.
class move_only_token {
 public:
  explicit move_only_token(int id) noexcept : _id(id) {}

  move_only_token(move_only_token&& other) noexcept : _id(std::exchange(other._id, -1)) {}

  move_only_token& operator=(move_only_token&&)      = delete;
  move_only_token(move_only_token const&)            = delete;
  move_only_token& operator=(move_only_token const&) = delete;
  ~move_only_token() noexcept                        = default;

  [[nodiscard]] int id() const noexcept { return _id; }

 private:
  int _id;
};

}  // namespace

TEST_CASE("fifo_ring_buffer maintains FIFO order across wrap-around without allocating",
          "[fifo_ring_buffer][stream_pool]")
{
  fifo_ring_buffer<move_only_token> ring(4);
  REQUIRE(ring.empty());
  REQUIRE_FALSE(ring.full());
  REQUIRE(ring.size() == 0);
  REQUIRE(ring.capacity() == 4);

  // Catch2 can allocate even when reporting successful assertions with -s.
  bool was_full = false;
  std::array<int, 100> popped_ids{};
  std::size_t allocations = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);

    for (int i = 0; i < 4; ++i) {
      ring.push_back(move_only_token{i});
    }
    was_full = ring.full();

    auto out = popped_ids.begin();
    for (std::size_t next_id = 4; next_id < popped_ids.size(); ++next_id) {
      *out++ = ring.pop_front().id();
      ring.push_back(move_only_token{static_cast<int>(next_id)});
    }

    while (out != popped_ids.end()) {
      *out++ = ring.pop_front().id();
    }

    allocations = counter.count();
  }

  CHECK(allocations == 0);
  REQUIRE(was_full);
  for (std::size_t i = 0; i < popped_ids.size(); ++i) {
    REQUIRE(popped_ids[i] == static_cast<int>(i));
  }
  CHECK(ring.empty());
  CHECK(ring.size() == 0);
  CHECK(ring.capacity() == 4);
}

TEST_CASE("fifo_ring_buffer reserve_capacity preserves FIFO order when wrapped around",
          "[fifo_ring_buffer][stream_pool]")
{
  fifo_ring_buffer<move_only_token> ring(4);
  ring.push_back(move_only_token{10});
  ring.push_back(move_only_token{11});
  ring.push_back(move_only_token{12});
  REQUIRE(ring.pop_front().id() == 10);
  REQUIRE(ring.pop_front().id() == 11);
  // _head is now 2, _size is 1 (slot 2 = 12). Push 3 more to wrap around across index 0.
  ring.push_back(move_only_token{13});
  ring.push_back(move_only_token{14});
  ring.push_back(move_only_token{15});
  REQUIRE(ring.full());

  ring.reserve_capacity(5);
  REQUIRE(ring.capacity() >= 5);
  REQUIRE(ring.size() == 4);

  ring.push_back(move_only_token{16});
  REQUIRE(ring.size() == 5);

  for (int expected = 12; expected <= 16; ++expected) {
    CHECK(ring.pop_front().id() == expected);
  }
  CHECK(ring.empty());
}

TEST_CASE("fifo_ring_buffer reserve_capacity provides strong exception safety on OOM",
          "[fifo_ring_buffer][stream_pool]")
{
  fifo_ring_buffer<move_only_token> ring(3);
  ring.push_back(move_only_token{1});
  ring.push_back(move_only_token{2});
  REQUIRE(ring.pop_front().id() == 1);
  ring.push_back(move_only_token{3});
  ring.push_back(move_only_token{4});
  // Wrapped state: slots hold [4, 2, 3] with _head == 1.
  REQUIRE(ring.full());

  auto grow_under_oom = [&ring] {
    scoped_allocation_counter counter;
    counter.fail_at(1);
    ring.reserve_capacity(4);
  };
  CHECK_THROWS_AS(grow_under_oom(), std::bad_alloc);

  // Buffer state and FIFO ordering are completely preserved after the failed growth.
  CHECK(ring.capacity() == 3);
  CHECK(ring.size() == 3);

  std::array<int, 3> popped_ids{};
  std::size_t allocations = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    for (auto& id : popped_ids) {
      id = ring.pop_front().id();
    }
    allocations = counter.count();
  }
  CHECK(popped_ids == std::array{2, 3, 4});
  CHECK(allocations == 0);
  CHECK(ring.empty());
}

TEST_CASE("fifo_ring_buffer move operations preserve moved-from invariants",
          "[fifo_ring_buffer][stream_pool]")
{
  fifo_ring_buffer<move_only_token> source(4);
  source.push_back(move_only_token{1});
  source.push_back(move_only_token{2});
  REQUIRE(source.pop_front().id() == 1);
  source.push_back(move_only_token{3});

  fifo_ring_buffer<move_only_token> moved_ctor(std::move(source));
  CHECK(source.empty());
  CHECK(source.size() == 0);
  CHECK(source.capacity() == 0);
  CHECK(moved_ctor.size() == 2);
  CHECK(moved_ctor.capacity() == 4);

  fifo_ring_buffer<move_only_token> moved_assign;
  moved_assign = std::move(moved_ctor);
  CHECK(moved_ctor.empty());
  CHECK(moved_ctor.size() == 0);
  CHECK(moved_ctor.capacity() == 0);
  CHECK(moved_assign.pop_front().id() == 2);
  CHECK(moved_assign.pop_front().id() == 3);
  CHECK(moved_assign.empty());
}

TEST_CASE("exclusive_stream_pool rejects zero pool size", "[stream_pool]")
{
  CHECK_THROWS_AS(exclusive_stream_pool(rmm::cuda_device_id{0}, 0), std::logic_error);
}

TEST_CASE("exclusive_stream_pool cycles streams in FIFO round-robin order", "[stream_pool]")
{
  constexpr std::size_t pool_size = 4;
  exclusive_stream_pool pool{rmm::cuda_device_id{0}, pool_size};
  REQUIRE(pool.size() == pool_size);

  std::vector<cudaStream_t> first_pass;
  first_pass.reserve(pool_size);
  for (std::size_t i = 0; i < pool_size; ++i) {
    auto lease = pool.acquire_stream();
    REQUIRE(pool.size() == pool_size - 1);
    REQUIRE(lease->is_valid());
    first_pass.push_back(lease.get().get());
    CHECK(static_cast<::cuda::stream_ref>(lease).get() == first_pass.back());
  }
  REQUIRE(pool.size() == pool_size);

  // Subsequent passes must return the exact same streams in the exact same FIFO order.
  for (int cycle = 0; cycle < 4; ++cycle) {
    for (std::size_t i = 0; i < pool_size; ++i) {
      auto lease = pool.acquire_stream();
      CHECK(lease.get().get() == first_pass[i]);
    }
  }
}

TEST_CASE("exclusive_stream_pool acquire(BLOCK) and release never allocate under host OOM",
          "[stream_pool]")
{
  // Reproduces issue #359: repeated FIFO acquire/release cycles must not allocate inside
  // release_stream() noexcept (nor during BLOCK acquire), even under sustained host OOM.
  constexpr std::size_t pool_size = 16;
  exclusive_stream_pool pool{rmm::cuda_device_id{0}, pool_size};

  std::size_t total_allocations = 0;
  for (int i = 0; i < 256; ++i) {
    bool valid = false;
    {
      scoped_allocation_counter counter;
      counter.fail_from(1);

      auto lease = pool.acquire_stream();
      valid      = lease->is_valid();
      lease.reset();

      total_allocations += counter.count();
    }
    REQUIRE(valid);
  }

  CHECK(total_allocations == 0);
  CHECK(pool.size() == pool_size);
}

TEST_CASE("exclusive_stream_pool GROW reserves return slots before handing out streams",
          "[stream_pool]")
{
  using policy                    = exclusive_stream_pool::stream_acquire_policy;
  constexpr std::size_t init_size = 2;
  constexpr std::size_t extra     = 7;
  exclusive_stream_pool pool{rmm::cuda_device_id{0}, init_size};

  std::vector<borrowed_stream> leases;
  leases.reserve(init_size + extra);
  for (std::size_t i = 0; i < init_size + extra; ++i) {
    leases.push_back(pool.acquire_stream(policy::GROW));
  }
  REQUIRE(pool.size() == 0);

  // Returning all initial and grown streams must not allocate, even under sustained OOM.
  std::size_t allocations = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    for (auto& lease : leases) {
      lease.reset();
    }
    allocations = counter.count();
  }

  CHECK(allocations == 0);
  CHECK(pool.size() == init_size + extra);
}

TEST_CASE("exclusive_stream_pool GROW OOM leaves pool intact and returns existing leases safely",
          "[stream_pool]")
{
  using policy                    = exclusive_stream_pool::stream_acquire_policy;
  constexpr std::size_t init_size = 2;

  // Sweep every allocation point along the GROW path (ring-buffer expansion and internal
  // rmm::cuda_stream allocations) to verify each failure leaves the pool consistent and
  // allows unwinding existing leases under sustained OOM without allocating.
  for (std::size_t fail_n = 1;; ++fail_n) {
    exclusive_stream_pool pool{rmm::cuda_device_id{0}, init_size};
    std::vector<borrowed_stream> leases;
    leases.reserve(init_size);
    leases.push_back(pool.acquire_stream());
    leases.push_back(pool.acquire_stream());
    REQUIRE(pool.size() == 0);

    bool threw              = false;
    std::size_t allocs_made = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_at(fail_n);
      try {
        auto grown = pool.acquire_stream(policy::GROW);
        grown.reset();
      } catch (std::bad_alloc const&) {
        threw = true;
      }
      allocs_made = counter.count();
    }

    // Returning existing leases under sustained host OOM must never allocate or terminate.
    std::size_t release_allocs = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_from(1);
      leases[0].reset();
      leases[1].reset();
      release_allocs = counter.count();
    }

    CHECK(release_allocs == 0);
    if (threw) {
      CHECK(pool.size() == init_size);
    } else {
      CHECK(pool.size() == init_size + 1);
      if (allocs_made < fail_n) { break; }
    }
  }
}

TEST_CASE("exclusive_stream_pool GROW preserves FIFO order across wrap-around and multiple growths",
          "[stream_pool]")
{
  using policy = exclusive_stream_pool::stream_acquire_policy;
  exclusive_stream_pool pool{rmm::cuda_device_id{0}, 2};

  // Force the ring buffer head to wrap before exhausting and growing.
  auto first_turn = pool.acquire_stream();
  first_turn.reset();

  std::vector<borrowed_stream> leases;
  leases.reserve(5);
  std::vector<cudaStream_t> raw_order;
  raw_order.reserve(5);
  for (int i = 0; i < 5; ++i) {
    leases.push_back(pool.acquire_stream(policy::GROW));
    raw_order.push_back(leases.back().get().get());
  }
  REQUIRE(pool.size() == 0);

  std::size_t release_allocs = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    for (auto& lease : leases) {
      lease.reset();
    }
    release_allocs = counter.count();
  }
  CHECK(release_allocs == 0);
  REQUIRE(pool.size() == 5);

  for (std::size_t i = 0; i < raw_order.size(); ++i) {
    auto lease = pool.acquire_stream();
    CHECK(lease.get().get() == raw_order[i]);
  }
}

TEST_CASE("borrowed_stream move semantics and idempotent reset do not allocate", "[stream_pool]")
{
  exclusive_stream_pool pool{rmm::cuda_device_id{0}, 2};
  auto first      = pool.acquire_stream();
  auto second     = pool.acquire_stream();
  auto first_raw  = first.get().get();
  auto second_raw = second.get().get();
  REQUIRE(pool.size() == 0);

  std::size_t after_move         = 0;
  std::size_t after_source_reset = 0;
  std::size_t after_assignment   = 0;
  std::size_t after_double_reset = 0;
  cudaStream_t moved_raw         = nullptr;
  cudaStream_t assigned_raw      = nullptr;
  std::size_t allocations        = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);

    // Move construction transfers ownership without releasing.
    borrowed_stream moved_first(std::move(first));
    after_move = pool.size();
    moved_raw  = moved_first.get().get();

    // Calling reset() on a moved-from lease is a no-op.
    first.reset();
    after_source_reset = pool.size();

    // Move assignment returns the target's previous stream and adopts the source's stream.
    moved_first      = std::move(second);
    after_assignment = pool.size();
    assigned_raw     = moved_first.get().get();

    // Double reset is idempotent.
    moved_first.reset();
    moved_first.reset();
    after_double_reset = pool.size();

    allocations = counter.count();
  }

  CHECK(allocations == 0);
  CHECK(after_move == 0);
  CHECK(moved_raw == first_raw);
  CHECK(after_source_reset == 0);
  CHECK(after_assignment == 1);
  CHECK(assigned_raw == second_raw);
  CHECK(after_double_reset == 2);
}

TEST_CASE("exclusive_stream_pool BLOCK waits until a checked-out stream is returned",
          "[stream_pool][threading]")
{
  auto pool         = std::make_shared<exclusive_stream_pool>(rmm::cuda_device_id{0}, 1);
  auto held         = pool->acquire_stream();
  auto expected_raw = held.get().get();
  REQUIRE(pool->size() == 0);

  auto waiter = run_detached([pool]() {
    auto acquired = pool->acquire_stream();
    return acquired.get().get();
  });

  CHECK(stays_blocked(waiter));

  held.reset();
  REQUIRE(becomes_ready(waiter));
  CHECK(waiter.get() == expected_raw);
  CHECK(pool->size() == 1);
}
