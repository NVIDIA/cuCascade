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

/**
 * @file benchmark_rest_staging_arena.cpp
 * @brief Staging of a REST reactor's device reads: the per-worker `staging_arena` against
 *        taking the blocks from `fixed_size_host_memory_resource` per GET.
 *
 * Each benchmark thread stands for one reactor worker with 64 connections.  Per iteration it
 * frees the staging of its oldest GET and takes staging for a new one (FIFO over a window of 64
 * live GETs), which is what a worker does at steady state.  `blocks` is the size of a GET in
 * blocks (4 and 16: the 4 MiB and 16 MiB segments over 1 MiB blocks).
 *
 *  - direct: `allocate_multiple_blocks` per GET, as the reactor did.  A failed call leaves the
 *    GET without staging (`failed` is the share of calls that did).
 *  - arena:  `staging_arena::acquire` per GET.  It never fails; `short` is the share of leases
 *    smaller than asked and `granted` the mean blocks per lease.
 *
 * Memory regimes (the resource's capacity against the threads' demand of window * blocks each):
 *
 *  - ease:      twice the demand.
 *  - tight:     half the demand; the threads compete for it.
 *  - exhausted: another consumer holds everything (the arenas keep their floor, taken at
 *    start, as the workers do).
 *
 * The blocks are 4 KiB of untouched malloc memory, not pinned: only the allocators' own work is
 * measured, and it does not depend on the block size.
 *
 *   ./build/release/benchmark/cucascade_staging_arena_benchmarks
 */

#include "io/rest/staging_arena.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <rmm/error.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <latch>
#include <memory>
#include <new>
#include <vector>

namespace {

using cucascade::io::rest::detail::staging_arena;
using cucascade::io::rest::detail::staging_arena_options;
using cucascade::io::rest::detail::staging_lease;
using cucascade::memory::fixed_size_host_memory_resource;

constexpr std::size_t block  = 4096;
constexpr std::size_t window = 64;  ///< connections of a worker: GETs it has in flight

enum regime : int { ease = 0, tight = 1, exhausted = 2 };

/// Slabs straight from malloc: never touched, so they cost address space only.
struct malloc_upstream {
  void* allocate(::cuda::stream_ref, std::size_t bytes, std::size_t = alignof(std::max_align_t))
  {
    void* p = std::malloc(bytes);
    if (p == nullptr) { throw std::bad_alloc{}; }
    return p;
  }
  void deallocate(::cuda::stream_ref,
                  void* p,
                  std::size_t,
                  std::size_t = alignof(std::max_align_t)) noexcept
  {
    std::free(p);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  {
    return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }
  void deallocate_sync(void* p,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, p, bytes, alignment);
  }
  bool operator==(malloc_upstream const&) const noexcept { return true; }
  friend void get_property(malloc_upstream const&, ::cuda::mr::device_accessible) noexcept {}
  friend void get_property(malloc_upstream const&, ::cuda::mr::host_accessible) noexcept {}
};

struct environment {
  environment(std::size_t threads, std::size_t blocks, int memory)
    : arenas_ready(static_cast<std::ptrdiff_t>(threads))
  {
    std::size_t const demand = threads * window * blocks;
    std::size_t const floor  = threads * window;  // one block per connection
    std::size_t const cap    = memory == ease ? 2 * demand : std::max(demand / 2, 2 * floor);
    mr                       = std::make_unique<fixed_size_host_memory_resource>(
      0, upstream, cap * block, cap * block, block);
  }

  /// Another consumer takes whatever the resource has left.
  void hog() { hogged = mr->allocate_multiple_blocks(mr->get_available_memory()); }

  malloc_upstream upstream;
  std::unique_ptr<fixed_size_host_memory_resource> mr;
  cucascade::memory::fixed_multiple_blocks_allocation hogged;
  /// What the reactors of one pool share: a refused growth of one makes the others shed.
  std::atomic<std::uint64_t> pressure{0};
  std::latch arenas_ready;
};

std::unique_ptr<environment> g_env;

void setup(benchmark::State const& state)
{
  g_env = std::make_unique<environment>(static_cast<std::size_t>(state.threads()),
                                        static_cast<std::size_t>(state.range(0)),
                                        static_cast<int>(state.range(1)));
}

void teardown(benchmark::State const&) { g_env.reset(); }

void direct(benchmark::State& state)
{
  auto& env                = *g_env;
  std::size_t const blocks = static_cast<std::size_t>(state.range(0));
  // The reactors took nothing at start: the other consumer leaves them nothing.
  if (state.range(1) == exhausted && state.thread_index() == 0) { env.hog(); }
  std::vector<cucascade::memory::fixed_multiple_blocks_allocation> live(window);
  std::size_t next     = 0;
  std::uint64_t failed = 0;
  for (auto _ : state) {
    auto& slot = live[next];
    next       = (next + 1) % window;
    slot.reset();
    try {
      slot = env.mr->allocate_multiple_blocks(blocks * block);
    } catch (rmm::out_of_memory const&) {
      ++failed;
    }
    benchmark::DoNotOptimize(slot);
  }
  live.clear();
  state.counters["failed"] =
    benchmark::Counter(static_cast<double>(failed) / static_cast<double>(state.iterations()),
                       benchmark::Counter::kAvgThreads);
  state.SetItemsProcessed(state.iterations());
}

void arena(benchmark::State& state)
{
  auto& env                = *g_env;
  std::size_t const blocks = static_cast<std::size_t>(state.range(0));
  staging_arena_options options;
  options.slots       = window;
  options.floor_bytes = block;
  options.soft_bytes  = 4 * block;
  options.max_bytes   = 16 * block;
  options.pressure    = &env.pressure;
  staging_arena a(*env.mr, options);  // the floor, as a worker takes it when it starts
  env.arenas_ready.count_down();
  if (state.range(1) == exhausted && state.thread_index() == 0) {
    env.arenas_ready.wait();
    env.hog();
  }
  std::vector<staging_lease> live(window);
  std::size_t next        = 0;
  std::uint64_t granted   = 0;
  std::uint64_t shortfall = 0;
  for (auto _ : state) {
    auto& slot = live[next];
    next       = (next + 1) % window;
    slot.reset();
    slot = a.acquire(blocks * block);
    granted += slot.blocks().size();
    if (slot.blocks().size() < blocks) { ++shortfall; }
    benchmark::DoNotOptimize(slot);
  }
  live.clear();
  auto const n = static_cast<double>(state.iterations());
  state.counters["short"] =
    benchmark::Counter(static_cast<double>(shortfall) / n, benchmark::Counter::kAvgThreads);
  state.counters["granted"] =
    benchmark::Counter(static_cast<double>(granted) / n, benchmark::Counter::kAvgThreads);
  state.SetItemsProcessed(state.iterations());
}

void matrix(benchmark::internal::Benchmark* b)
{
  b->ArgNames({"blocks", "memory"});
  for (int const memory : {ease, tight, exhausted}) {
    for (int const blocks : {4, 16}) {
      b->Args({blocks, memory});
    }
  }
  b->Setup(setup)->Teardown(teardown)->ThreadRange(1, 16)->UseRealTime();
}

BENCHMARK(direct)->Apply(matrix);
BENCHMARK(arena)->Apply(matrix);

}  // namespace

BENCHMARK_MAIN();
