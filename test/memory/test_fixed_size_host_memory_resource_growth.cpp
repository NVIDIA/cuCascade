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

// Growth must not stall other threads.  Uses only the API the resource has always had, so the
// same test can be run against an implementation that grows under a resource-wide lock (where it
// fails: every allocation and return waits for the upstream call).

#include "utils/slab_test_upstream.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

using cucascade::memory::fixed_multiple_blocks_allocation;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::test::slab_test_upstream;

namespace {

constexpr std::size_t block_size    = std::size_t{64} << 10;  // 64 KiB
constexpr std::size_t pool_size     = 16;                     // 1 MiB slabs
constexpr std::size_t initial_slabs = 2;
constexpr std::size_t capacity      = std::size_t{64} << 20;

/// Joins the threads it holds on every exit path, opening the gate first so none stays blocked.
struct thread_guard {
  std::shared_ptr<slab_test_upstream::state> state;
  std::vector<std::thread> threads;

  ~thread_guard()
  {
    state->open_gate();
    for (auto& t : threads) {
      if (t.joinable()) { t.join(); }
    }
  }
};

}  // namespace

TEST_CASE("Growing a slab does not stall allocations and returns on mapped slabs",
          "[fixed_size_host_mr][growth]")
{
  auto state = std::make_shared<slab_test_upstream::state>(std::size_t{32} << 20);
  slab_test_upstream upstream(state);
  fixed_size_host_memory_resource mr(
    0, upstream, capacity, capacity, block_size, pool_size, initial_slabs);
  REQUIRE(mr.get_total_blocks() == initial_slabs * pool_size);

  constexpr std::size_t workers        = 4;
  constexpr std::size_t ops_per_worker = 2000;
  constexpr auto progress_timeout      = std::chrono::seconds(10);
  std::vector<fixed_multiple_blocks_allocation> held(workers);
  for (auto& h : held) {
    h = mr.allocate_multiple_blocks(block_size);
  }

  thread_guard guard{state, {}};
  state->close_gate();

  // The grower takes every free block and then needs a new slab: it blocks in the upstream.
  std::atomic<bool> grower_done{false};
  std::exception_ptr grower_error;
  guard.threads.emplace_back([&] {
    try {
      auto a = mr.allocate_multiple_blocks((initial_slabs * pool_size + 8) * block_size);
      a.reset();
    } catch (...) {
      grower_error = std::current_exception();
    }
    grower_done.store(true);
  });
  REQUIRE(state->wait_for_waiters(1, std::chrono::seconds(10)));

  // While the upstream call is blocked, each worker gives back its block and takes one again,
  // over and over.  Each one returns before it allocates, so a free block always exists for it.
  std::atomic<std::size_t> ops{0};
  std::atomic<bool> stop{false};
  for (std::size_t w = 0; w < workers; ++w) {
    guard.threads.emplace_back([&, w] {
      for (std::size_t i = 0; i < ops_per_worker && !stop.load(); ++i) {
        held[w].reset();
        held[w] = mr.allocate_multiple_blocks(block_size);
        ops.fetch_add(1);
      }
    });
  }

  auto const deadline = std::chrono::steady_clock::now() + progress_timeout;
  while (ops.load() < workers * ops_per_worker && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto const done_while_blocked   = ops.load();
  bool const grower_still_blocked = state->waiting_at_gate.load() == 1 && !grower_done.load();
  stop.store(true);
  state->open_gate();
  for (auto& t : guard.threads) {
    t.join();
  }

  CHECK(grower_still_blocked);
  CHECK(done_while_blocked == workers * ops_per_worker);
  CHECK(grower_error == nullptr);
  held.clear();
  CHECK(mr.get_free_blocks() == mr.get_total_blocks());
  CHECK(mr.get_total_allocated_bytes() == 0);
}
