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

#include "test_gpu_kernels.cuh"
#include "utils/hardware_requirements.hpp"

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/small_pinned_host_memory_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;

namespace {

#define REQUIRE_HOST_NUMA_POOLS()                                                       \
  do {                                                                                  \
    if (!pinned_host_mempool_resource::is_supported()) {                                \
      CUCASCADE_SKIP_MISSING_HARDWARE("host-NUMA CUDA memory pools are not supported"); \
    }                                                                                   \
  } while (false)

constexpr std::size_t mib = std::size_t{1} << 20;

/// The node this process's threads are most likely to run on, for single-pool configs.
int any_node() { return std::max(cucascade::memory::refresh_thread_numa_node(), 0); }

pinned_host_mempool_config single_node_config(std::size_t initial = 4 * mib)
{
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {any_node()};
  cfg.initial_pool_size = initial;
  return cfg;
}

std::uint64_t reserved_bytes(pinned_host_mempool_resource const& mr)
{
  std::uint64_t total = 0;
  for (auto const& s : mr.stats()) {
    total += s.reserved_bytes;
  }
  return total;
}

std::uint64_t used_bytes(pinned_host_mempool_resource const& mr)
{
  std::uint64_t total = 0;
  for (auto const& s : mr.stats()) {
    total += s.used_bytes;
  }
  return total;
}

}  // namespace

TEST_CASE("cached_thread_numa_node matches the kernel's view of a pinned thread",
          "[pinned_host_mempool][thread_numa]")
{
  int const cpu = ::sched_getcpu();
  REQUIRE(cpu >= 0);
  // Pin to the current CPU so the answer cannot change under the test.
  cpu_set_t saved;
  REQUIRE(::sched_getaffinity(0, sizeof(saved), &saved) == 0);
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(cpu, &one);
  REQUIRE(::sched_setaffinity(0, sizeof(one), &one) == 0);

  int const expected = cucascade::memory::numa_node_of_cpu(cpu);
  int const fresh    = cucascade::memory::refresh_thread_numa_node();
  CHECK(fresh == cucascade::memory::cached_thread_numa_node());
  if (expected >= 0) { CHECK(fresh == expected); }
  // Cached answers stay put across a full refresh interval and beyond.
  for (std::uint32_t i = 0; i < 3 * cucascade::memory::default_thread_numa_refresh_interval; ++i) {
    REQUIRE(cucascade::memory::cached_thread_numa_node() == fresh);
  }
  // An interval of 0 re-reads every call instead of never.
  CHECK(cucascade::memory::cached_thread_numa_node(0) == fresh);
  CHECK(cucascade::memory::cached_thread_numa_node(0) == fresh);

  REQUIRE(::sched_setaffinity(0, sizeof(saved), &saved) == 0);
}

TEST_CASE("pinned_host_mempool_resource rejects bad configurations", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  CHECK_THROWS_AS(pinned_host_mempool_resource(pinned_host_mempool_config{}),
                  std::invalid_argument);
  auto cfg               = single_node_config();
  cfg.fallback_numa_node = cfg.numa_nodes.front() + 1;
  CHECK_THROWS_AS(pinned_host_mempool_resource(cfg), std::invalid_argument);
}

TEST_CASE("pool memory is host and device accessible", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource mr(single_node_config());
  auto& ref = mr;

  cudaStream_t stream = nullptr;
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);

  for (std::size_t const bytes : {std::size_t{1}, std::size_t{512}, std::size_t{8193}, mib}) {
    DYNAMIC_SECTION("bytes=" << bytes)
    {
      auto* src = static_cast<unsigned char*>(ref.allocate(stream, bytes, 16));
      auto* dst = static_cast<unsigned char*>(ref.allocate(stream, bytes, 16));
      REQUIRE(src != nullptr);
      REQUIRE(dst != nullptr);
      CHECK(reinterpret_cast<std::uintptr_t>(src) %
              pinned_host_mempool_resource::max_pool_alignment ==
            0);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

      // Host writes, a kernel reads and writes, the host reads back.
      for (std::size_t i = 0; i < bytes; ++i) {
        src[i] = static_cast<unsigned char>(i * 7 + 3);
      }
      std::memset(dst, 0, bytes);
      REQUIRE(copy_peer_bytes(dst, src, bytes, stream) == cudaSuccess);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(std::memcmp(dst, src, bytes) == 0);

      // A DMA copy from it into device memory works too.
      void* device = nullptr;
      REQUIRE(cudaMalloc(&device, bytes) == cudaSuccess);
      REQUIRE(cudaMemcpyAsync(device, src, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
      std::memset(dst, 0, bytes);
      REQUIRE(cudaMemcpyAsync(dst, device, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
      CHECK(std::memcmp(dst, src, bytes) == 0);
      REQUIRE(cudaFree(device) == cudaSuccess);

      ref.deallocate(stream, src, bytes, 16);
      ref.deallocate(stream, dst, bytes, 16);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }
  }
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("steady-state allocation reuses pool memory without growing it", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource mr(single_node_config(16 * mib));
  auto const reserved_at_start = reserved_bytes(mr);
  CHECK(reserved_at_start >= 16 * mib);
  CHECK(used_bytes(mr) == 0);

  cudaStream_t stream = nullptr;
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
  std::vector<std::size_t> const sizes{64, 512, 4096, 8193, 65536, 1 << 20};
  std::vector<void*> live;
  for (int round = 0; round < 200; ++round) {
    for (auto const bytes : sizes) {
      live.push_back(mr.allocate(stream, bytes));
    }
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      mr.deallocate(stream, live[i], sizes[i]);
    }
    live.clear();
    // Synchronizing must not trim the pool (unbounded release threshold).
    if (round % 50 == 0) { REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess); }
  }
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(reserved_bytes(mr) == reserved_at_start);
  CHECK(used_bytes(mr) == 0);
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("allocations above malloc_threshold bypass the pool", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  auto cfg             = single_node_config();
  cfg.malloc_threshold = 4096;
  pinned_host_mempool_resource mr(cfg);
  CHECK_FALSE(mr.uses_malloc(4096));
  CHECK(mr.uses_malloc(4097));

  cudaStream_t stream = cudaStreamPerThread;
  void* pooled        = mr.allocate(stream, 4096);
  void* plain         = mr.allocate(stream, 4097, 64);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  CHECK(reinterpret_cast<std::uintptr_t>(plain) % 64 == 0);
  CHECK(used_bytes(mr) >= 4096);

  cudaPointerAttributes attrs{};
  REQUIRE(cudaPointerGetAttributes(&attrs, plain) == cudaSuccess);
  CHECK(attrs.type == cudaMemoryTypeUnregistered);
  std::memset(plain, 0x5A, 4097);  // plain host memory, usable right away

  mr.deallocate(stream, plain, 4097, 64);
  mr.deallocate(stream, pooled, 4096);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  CHECK(used_bytes(mr) == 0);
}

TEST_CASE("pinned_host_mempool_resource edge cases", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource mr(single_node_config(0));
  CHECK(reserved_bytes(mr) == 0);  // nothing pre-reserved when asked for nothing

  cudaStream_t stream = cudaStreamPerThread;
  CHECK(mr.allocate(stream, 0) == nullptr);
  mr.deallocate(stream, nullptr, 0);  // no-op
  CHECK_THROWS_AS(mr.allocate(stream, 64, 3), std::invalid_argument);
  CHECK_THROWS_AS(mr.allocate(stream, 64, 2 * pinned_host_mempool_resource::max_pool_alignment),
                  std::invalid_argument);

  auto* p = static_cast<unsigned char*>(mr.allocate_sync(100));
  REQUIRE(p != nullptr);
  std::memset(p, 1, 100);
  mr.deallocate_sync(p, 100);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
}

TEST_CASE("max_pool_size bounds a pool", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  auto cfg          = single_node_config(64 * mib);
  cfg.max_pool_size = 32 * mib;  // also clamps the pre-reservation
  pinned_host_mempool_resource mr(cfg);
  cudaStream_t stream = cudaStreamPerThread;
  CHECK_THROWS_AS(mr.allocate(stream, 64 * mib), cucascade::memory::pinned_host_pool_exhausted);
  void* fits = mr.allocate(stream, 8 * mib);
  REQUIRE(fits != nullptr);
  mr.deallocate(stream, fits, 8 * mib);
  REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
}

TEST_CASE("blocks freed on another thread and stream return to their pool", "[pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource mr(single_node_config());
  cudaStream_t a = nullptr;
  cudaStream_t b = nullptr;
  REQUIRE(cudaStreamCreate(&a) == cudaSuccess);
  REQUIRE(cudaStreamCreate(&b) == cudaSuccess);

  std::vector<void*> blocks;
  for (int i = 0; i < 64; ++i) {
    blocks.push_back(mr.allocate(a, 1024));
  }
  REQUIRE(cudaStreamSynchronize(a) == cudaSuccess);
  std::thread freer([&] {
    for (void* p : blocks) {
      mr.deallocate(b, p, 1024);
    }
    REQUIRE(cudaStreamSynchronize(b) == cudaSuccess);
  });
  freer.join();
  CHECK(used_bytes(mr) == 0);
  REQUIRE(cudaStreamDestroy(a) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(b) == cudaSuccess);
}

TEST_CASE("allocations follow the calling thread's NUMA node", "[pinned_host_mempool][numa]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int n_nodes = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    n_nodes = std::max(n_nodes, cucascade::memory::numa_node_of_cpu(cpu) + 1);
  }
  if (n_nodes < 2) { SKIP("needs at least two NUMA nodes"); }

  pinned_host_mempool_config cfg;
  for (int node = 0; node < n_nodes; ++node) {
    cfg.numa_nodes.push_back(node);
  }
  cfg.initial_pool_size = 0;
  pinned_host_mempool_resource mr(cfg);

  for (int node = 0; node < n_nodes; ++node) {
    std::thread worker([&] {
      cpu_set_t mask;
      CPU_ZERO(&mask);
      for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (cucascade::memory::numa_node_of_cpu(cpu) == node) { CPU_SET(cpu, &mask); }
      }
      REQUIRE(::sched_setaffinity(0, sizeof(mask), &mask) == 0);
      CHECK(cucascade::memory::refresh_thread_numa_node() == node);
      CHECK(mr.pool_for_current_thread() == mr.pool_for_numa_node(node));

      void* p = mr.allocate(cudaStreamPerThread, 4096);
      REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
      auto const stats = mr.stats();
      for (auto const& s : stats) {
        if (s.numa_node == node) {
          CHECK(s.used_bytes >= 4096);
        } else {
          CHECK(s.used_bytes == 0);
        }
      }
      mr.deallocate(cudaStreamPerThread, p, 4096);
      REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    });
    worker.join();
  }
}

// ---------------------------------------------------------------------------
// Microbenchmark: run with `cucascade_tests "[.benchmark][pinned_host_mempool]"`.
// Compares the mempool resource with the slab resource it replaces, on cuDF's
// pattern: allocate on a stream, free on the same stream, from many threads.
// ---------------------------------------------------------------------------

namespace {

template <typename Resource>
double ns_per_pair(Resource& mr, std::size_t bytes, int n_threads, int iterations)
{
  std::vector<std::thread> threads;
  auto const start = std::chrono::steady_clock::now();
  for (int t = 0; t < n_threads; ++t) {
    threads.emplace_back([&] {
      cudaStream_t stream = cudaStreamPerThread;
      // A few blocks live at once, like a decode holding several host vectors.
      std::array<void*, 4> live{};
      for (int i = 0; i < iterations; ++i) {
        auto& slot = live[static_cast<std::size_t>(i) % live.size()];
        if (slot != nullptr) { mr.deallocate(stream, slot, bytes); }
        slot = mr.allocate(stream, bytes);
      }
      for (void* p : live) {
        if (p != nullptr) { mr.deallocate(stream, p, bytes); }
      }
      (void)cudaStreamSynchronize(stream);
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  auto const elapsed = std::chrono::steady_clock::now() - start;
  return std::chrono::duration<double, std::nano>(elapsed).count() /
         (static_cast<double>(iterations) * n_threads);
}

}  // namespace

TEST_CASE("pinned host allocator throughput", "[.benchmark][pinned_host_mempool]")
{
  REQUIRE_HOST_NUMA_POOLS();
  constexpr std::size_t block = 1 << 20;
  rmm::mr::pinned_host_memory_resource pinned;
  cucascade::memory::fixed_size_host_memory_resource upstream{
    0, pinned, 2048 * block, 2048 * block, block, 128, 1};
  cucascade::memory::small_pinned_host_memory_resource slab{upstream};
  auto cfg = single_node_config(256 * mib);
  pinned_host_mempool_resource pool(cfg);

  std::printf(
    "%10s %8s %16s %16s %8s\n", "bytes", "threads", "slab ns/pair", "mempool ns/pair", "speedup");
  for (std::size_t const bytes : {std::size_t{512},
                                  std::size_t{8192},
                                  std::size_t{65536},
                                  std::size_t{1} << 20,
                                  std::size_t{8} << 20}) {
    for (int const n_threads : {1, 8}) {
      // Large slab-path allocations are cudaHostAlloc calls: keep them affordable.
      int const iterations =
        bytes > cucascade::memory::small_pinned_host_memory_resource::MAX_SLAB_SIZE ? 200 : 20000;
      (void)ns_per_pair(slab, bytes, n_threads, iterations / 10);  // warm up
      (void)ns_per_pair(pool, bytes, n_threads, iterations / 10);
      auto const old_ns = ns_per_pair(slab, bytes, n_threads, iterations);
      auto const new_ns = ns_per_pair(pool, bytes, n_threads, iterations);
      std::printf(
        "%10zu %8d %16.0f %16.0f %7.1fx\n", bytes, n_threads, old_ns, new_ns, old_ns / new_ns);
    }
  }
  SUCCEED();
}
