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
#include "utils/allocation_counter.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/detail/pinned_host_tcache_size_classes.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;
using cucascade::memory::pinned_host_pool_exhausted;
using cucascade::memory::pinned_host_tcache_config;
using cucascade::memory::pinned_host_tcache_resource;
using cucascade::memory::pinned_host_tcache_stats;
using cucascade::memory::tcache_stream_policy;
namespace tc = cucascade::memory::detail::tcache;

namespace {

#define REQUIRE_HOST_NUMA_POOLS()                                                       \
  do {                                                                                  \
    if (!pinned_host_mempool_resource::is_supported()) {                                \
      CUCASCADE_SKIP_MISSING_HARDWARE("host-NUMA CUDA memory pools are not supported"); \
    }                                                                                   \
  } while (false)

constexpr std::size_t kib = std::size_t{1} << 10;
constexpr std::size_t mib = std::size_t{1} << 20;

int any_node() { return std::max(cucascade::memory::refresh_thread_numa_node(), 0); }

pinned_host_mempool_config upstream_config(std::size_t initial = 16 * mib, std::size_t max = 0)
{
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {any_node()};
  cfg.initial_pool_size = initial;
  cfg.max_pool_size     = max;
  return cfg;
}

pinned_host_tcache_config policy_config(tcache_stream_policy policy)
{
  pinned_host_tcache_config cfg;
  cfg.stream_policy = policy;
  return cfg;
}

/// A non-blocking stream; throws (rather than REQUIRE) so worker threads can use it.
struct owned_stream {
  cudaStream_t s{nullptr};
  owned_stream() { CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~owned_stream()
  {
    if (s != nullptr) {
      (void)cudaStreamSynchronize(s);
      (void)cudaStreamDestroy(s);
    }
  }
  owned_stream(owned_stream const&)            = delete;
  owned_stream& operator=(owned_stream const&) = delete;
  operator cudaStream_t() const noexcept { return s; }  // NOLINT(google-explicit-constructor)
  void sync() const { CUCASCADE_CUDA_TRY(cudaStreamSynchronize(s)); }
};

/// Holds work on a stream with a spinning kernel until released (or 10 s
/// pass, so a regression fails instead of hanging). Releasing and draining
/// happen on every exit path; draining uses the device, not the stream, so
/// the stream may be destroyed while the gate is closed.
class kernel_gate {
 public:
  explicit kernel_gate(cudaStream_t stream, unsigned long long timeout_ns = 10'000'000'000ULL)
  {
    REQUIRE(cudaHostAlloc(reinterpret_cast<void**>(&_flag), sizeof(int), cudaHostAllocMapped) ==
            cudaSuccess);
    *static_cast<int volatile*>(_flag) = 0;
    REQUIRE(spin_until_released(_flag, timeout_ns, stream) == cudaSuccess);
  }
  ~kernel_gate()
  {
    release();
    (void)cudaDeviceSynchronize();
    (void)cudaFreeHost(_flag);
  }
  kernel_gate(kernel_gate const&)            = delete;
  kernel_gate& operator=(kernel_gate const&) = delete;
  void release() noexcept { *static_cast<int volatile*>(_flag) = 1; }

 private:
  int* _flag{nullptr};
};

void fill(void* p, std::size_t n, unsigned char seed)
{
  auto* b = static_cast<unsigned char*>(p);
  for (std::size_t i = 0; i < n; ++i) {
    b[i] = static_cast<unsigned char>(seed + i * 13);
  }
}

bool holds(void const* p, std::size_t n, unsigned char seed)
{
  auto const* b = static_cast<unsigned char const*>(p);
  for (std::size_t i = 0; i < n; ++i) {
    if (b[i] != static_cast<unsigned char>(seed + i * 13)) { return false; }
  }
  return true;
}

std::uint64_t live_blocks(pinned_host_tcache_stats const& s)
{
  std::uint64_t n = 0;
  for (auto const& c : s.classes) {
    n += c.live_blocks;
  }
  return n;
}

/// Runs @p body on @p n threads released together; rethrows the first error.
template <typename Body>
void run_threads(int n, Body body)
{
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n));
  std::atomic<bool> start{false};
  {
    std::vector<std::jthread> threads;
    for (int t = 0; t < n; ++t) {
      threads.emplace_back([&, t] {
        start.wait(false);
        try {
          body(t);
        } catch (...) {
          errors[static_cast<std::size_t>(t)] = std::current_exception();
        }
      });
    }
    start.store(true);
    start.notify_all();
  }
  for (auto const& e : errors) {
    if (e) { std::rethrow_exception(e); }
  }
}

/// A one-shot latch whose wait gives up after a deadline.
class bounded_latch {
 public:
  void open()
  {
    {
      std::lock_guard<std::mutex> lock(_m);
      _open = true;
    }
    _cv.notify_all();
  }
  [[nodiscard]] bool wait(std::chrono::seconds timeout = std::chrono::seconds{10})
  {
    std::unique_lock<std::mutex> lock(_m);
    return _cv.wait_for(lock, timeout, [&] { return _open; });
  }

 private:
  std::mutex _m;
  std::condition_variable _cv;
  bool _open{false};
};

/// Live allocations of a test, to detect a block handed out twice (or two
/// overlapping blocks) deterministically rather than through data patterns.
class live_registry {
 public:
  void add(void* p, std::size_t bytes)
  {
    auto const a = reinterpret_cast<std::uintptr_t>(p);
    std::lock_guard<std::mutex> lock(_m);
    auto next = _live.lower_bound(a);
    if (next != _live.end() && next->first < a + bytes) { _bad = true; }
    if (next != _live.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second > a) { _bad = true; }
    }
    _live.emplace(a, bytes);
  }
  void remove(void* p)
  {
    std::lock_guard<std::mutex> lock(_m);
    if (_live.erase(reinterpret_cast<std::uintptr_t>(p)) != 1) { _bad = true; }
  }
  [[nodiscard]] bool ok() const
  {
    std::lock_guard<std::mutex> lock(_m);
    return !_bad;
  }

 private:
  mutable std::mutex _m;
  std::map<std::uintptr_t, std::size_t> _live;
  bool _bad{false};
};

}  // namespace

// ---------------------------------------------------------------------------
// Size classes
// ---------------------------------------------------------------------------

TEST_CASE("tcache size classes map every size to the smallest fitting class",
          "[pinned_host_tcache]")
{
  for (unsigned c = 1; c < tc::num_classes; ++c) {
    REQUIRE(tc::class_size(c) > tc::class_size(c - 1));
    // Four steps per doubling: at most 25 % internal waste.
    REQUIRE(tc::class_size(c) * 4 <= tc::class_size(c - 1) * 5);
    REQUIRE(tc::blocks_per_span(c) >= 2);
  }
  for (std::size_t bytes = 1; bytes <= tc::max_small_size; ++bytes) {
    unsigned const c = tc::class_of(bytes);
    REQUIRE(c < tc::num_classes);
    REQUIRE(tc::class_size(c) >= bytes);
    REQUIRE((c == 0 || tc::class_size(c - 1) < bytes));
    REQUIRE(tc::class_for(bytes, 16) == c);
    for (std::size_t alignment = 32; alignment <= tc::max_alignment; alignment *= 2) {
      unsigned const a = tc::class_for(bytes, alignment);
      REQUIRE(a >= c);
      REQUIRE(tc::class_size(a) % alignment == 0);
      REQUIRE(tc::class_alignment(a) >= alignment);
      for (unsigned d = c; d < a; ++d) {
        REQUIRE(tc::class_size(d) % alignment != 0);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Basic behaviour
// ---------------------------------------------------------------------------

TEST_CASE("tcache honours alignment and rejects invalid requests", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream stream;

  CHECK(mr.allocate(stream.s, 0) == nullptr);
  CHECK(mr.allocate_sync(0) == nullptr);
  mr.deallocate(stream.s, nullptr, 0);
  mr.deallocate_sync(nullptr, 64);
  for (std::size_t const bytes : {std::size_t{100}, std::size_t{1} << 20}) {
    CHECK_THROWS_AS(mr.allocate(stream.s, bytes, 3), std::invalid_argument);
    CHECK_THROWS_AS(mr.allocate_sync(bytes, 512), std::invalid_argument);
    CHECK_THROWS_AS(mr.allocate_sync(bytes, 0), std::invalid_argument);
  }

  for (unsigned c = 0; c < tc::num_classes; ++c) {
    std::size_t const size = tc::class_size(c);
    for (std::size_t alignment = 1; alignment <= tc::max_alignment; alignment *= 2) {
      for (std::size_t const bytes : {size, size - 7, std::size_t{1}}) {
        void* a = mr.allocate_sync(bytes, alignment);
        void* b = mr.allocate(stream.s, bytes, alignment);
        REQUIRE(reinterpret_cast<std::uintptr_t>(a) % alignment == 0);
        REQUIRE(reinterpret_cast<std::uintptr_t>(b) % alignment == 0);
        // Natural alignment of the class: what a caller may rely on for free.
        REQUIRE(reinterpret_cast<std::uintptr_t>(a) %
                  tc::class_alignment(tc::class_for(bytes, alignment)) ==
                0);
        mr.deallocate_sync(a, bytes, alignment);
        mr.deallocate(stream.s, b, bytes, alignment);
      }
    }
  }
  stream.sync();
  CHECK(live_blocks(mr.stats()) == 0);
}

TEST_CASE("tcache round trip through every size class", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));
  owned_stream stream;
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, tc::max_small_size) == cudaSuccess);

  for (unsigned c = 0; c < tc::num_classes; ++c) {
    std::size_t const bytes = tc::class_size(c);
    INFO("class " << c << " bytes " << bytes);
    auto* src = mr.allocate_sync(bytes);
    auto* dst = mr.allocate(stream.s, bytes);
    stream.sync();
    fill(src, bytes, static_cast<unsigned char>(c));
    std::memset(dst, 0, bytes);
    // DMA from and to the blocks, and a kernel touching them directly.
    REQUIRE(cudaMemcpyAsync(device, src, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    REQUIRE(cudaMemcpyAsync(dst, device, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    stream.sync();
    REQUIRE(holds(dst, bytes, static_cast<unsigned char>(c)));
    std::memset(dst, 0, bytes);
    REQUIRE(copy_peer_bytes(dst, src, bytes, stream) == cudaSuccess);
    stream.sync();
    REQUIRE(holds(dst, bytes, static_cast<unsigned char>(c)));

    auto const s = mr.stats();
    CHECK(s.classes[c].live_blocks == 2);
    mr.deallocate_sync(src, bytes);
    mr.deallocate(stream.s, dst, bytes);
    CHECK(mr.stats().classes[c].live_blocks == 0);
  }
  stream.sync();
  REQUIRE(cudaFree(device) == cudaSuccess);
  // Metadata is out of band (host memory); pinned bytes lost to span alignment <= 3 %.
  auto const s = mr.stats();
  REQUIRE(s.superblocks > 0);
  CHECK(s.spans_total * tc::span_size * 100 >= s.reserved_bytes * 97);
}

TEST_CASE("tcache serves requests above the threshold from the pool", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.small_threshold = 4 * kib;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  owned_stream stream;

  auto used              = [&] { return upstream.stats().front().used_bytes; };
  auto const used_before = used();
  void* large            = mr.allocate(stream.s, 4 * kib + 1);
  void* huge             = mr.allocate_sync(3 * mib, 256);
  void* small            = mr.allocate_sync(4 * kib);
  CHECK(reinterpret_cast<std::uintptr_t>(huge) % 256 == 0);
  std::memset(huge, 0x5A, 3 * mib);  // allocate_sync: usable at once
  auto s = mr.stats();
  CHECK(s.large_live_bytes == 4 * kib + 1 + 3 * mib);
  CHECK(s.classes[tc::class_of(4 * kib)].live_blocks == 1);
  stream.sync();
  CHECK(used() >= used_before + 3 * mib);
  mr.deallocate(stream.s, large, 4 * kib + 1);
  mr.deallocate_sync(huge, 3 * mib, 256);
  mr.deallocate_sync(small, 4 * kib);
  REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
  stream.sync();
  CHECK(mr.stats().large_live_bytes == 0);
}

TEST_CASE("tcache rejects bad configurations", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(0));
  auto bad = [&](auto mutate) {
    pinned_host_tcache_config cfg;
    mutate(cfg);
    CHECK_THROWS_AS(pinned_host_tcache_resource(upstream, any_node(), cfg), std::invalid_argument);
  };
  bad([](auto& c) { c.small_threshold = 64 * kib; });
  bad([](auto& c) { c.superblock_size = 96 * kib; });
  bad([](auto& c) { c.superblock_size = 64 * kib; });
  bad([](auto& c) { c.max_bin_blocks = 1; });
  bad([](auto& c) { c.max_limbo_batches = 0; });
  bad([](auto& c) { c.superblock_size = std::size_t{1} << 20; });  // below the 2 MiB minimum
  bad([](auto& c) { c.thread_span_cache_spans = 1; });
  bad([](auto& c) { c.spare_heaps = 65; });
}

TEST_CASE("tcache sends what the upstream serves from malloc to the upstream",
          "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  auto cfg             = upstream_config();
  cfg.malloc_threshold = 64 * kib;
  pinned_host_mempool_resource upstream(cfg);
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream stream;
  void* plain  = mr.allocate(stream.s, 128 * kib, 64);
  void* plain2 = mr.allocate_sync(128 * kib);
  void* pooled = mr.allocate_sync(48 * kib);  // large path, below the malloc threshold
  cudaPointerAttributes attrs{};
  REQUIRE(cudaPointerGetAttributes(&attrs, plain) == cudaSuccess);
  CHECK(attrs.type == cudaMemoryTypeUnregistered);
  REQUIRE(cudaPointerGetAttributes(&attrs, pooled) == cudaSuccess);
  CHECK(attrs.type != cudaMemoryTypeUnregistered);
  CHECK(reinterpret_cast<std::uintptr_t>(plain) % 64 == 0);
  std::memset(plain2, 1, 128 * kib);
  mr.deallocate(stream.s, plain, 128 * kib, 64);
  mr.deallocate_sync(plain2, 128 * kib);
  mr.deallocate_sync(pooled, 48 * kib);
  stream.sync();
  REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

TEST_CASE("tcache blocks are unique under multi-thread stress", "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));

  constexpr int threads    = 8;
  constexpr int iterations = 6000;
  struct block {
    void* p;
    std::size_t bytes;
    unsigned char seed;
    bool sync;
  };
  // Blocks handed between threads: freed by another thread (I6-like remote frees).
  std::mutex handoff_mutex;
  std::deque<block> handoff;
  std::atomic<bool> corrupt{false};
  live_registry registry;

  auto verify_and_free = [&](block const& b, cudaStream_t stream) {
    registry.remove(b.p);
    std::size_t const checked = std::min<std::size_t>(b.bytes, 256);
    if (!holds(b.p, checked, b.seed) ||
        !holds(static_cast<unsigned char*>(b.p) + (b.bytes - checked),
               checked,
               static_cast<unsigned char>(b.seed + (b.bytes - checked) * 13))) {
      corrupt.store(true);
    }
    if (b.sync) {
      mr.deallocate_sync(b.p, b.bytes);
    } else {
      mr.deallocate(stream, b.p, b.bytes);
    }
  };

  run_threads(threads, [&](int t) {
    owned_stream stream;
    std::mt19937 rng(static_cast<unsigned>(t * 7919 + 1));
    std::vector<block> live;
    for (int i = 0; i < iterations; ++i) {
      auto const roll = rng() % 100;
      if (live.size() < 48 && roll < 55) {
        // Log-uniform sizes over all classes.
        auto const shift      = rng() % 10;  // 64 B .. 32 KiB
        std::size_t const max = std::size_t{64} << shift;
        std::size_t const n   = 1 + rng() % max;
        bool const sync       = (rng() & 1) != 0;
        void* p               = sync ? mr.allocate_sync(n) : mr.allocate(stream.s, n);
        registry.add(p, n);
        if (!sync) { stream.sync(); }
        auto const seed           = static_cast<unsigned char>(rng());
        std::size_t const checked = std::min<std::size_t>(n, 256);
        fill(p, checked, seed);
        fill(static_cast<unsigned char*>(p) + (n - checked),
             checked,
             static_cast<unsigned char>(seed + (n - checked) * 13));
        live.push_back(block{p, n, seed, sync});
      } else if (!live.empty()) {
        std::size_t const k = rng() % live.size();
        block const b       = live[k];
        live[k]             = live.back();
        live.pop_back();
        if (roll % 2 == 0) {
          std::lock_guard<std::mutex> lock(handoff_mutex);
          handoff.push_back(b);
        } else {
          verify_and_free(b, stream.s);
        }
      }
      if (i % 8 == 0) {
        std::optional<block> remote;
        {
          std::lock_guard<std::mutex> lock(handoff_mutex);
          if (!handoff.empty()) {
            remote = handoff.front();
            handoff.pop_front();
          }
        }
        // Another thread's block is freed here; stream-API blocks on our stream.
        if (remote) { verify_and_free(*remote, stream.s); }
      }
    }
    for (auto const& b : live) {
      verify_and_free(b, stream.s);
    }
  });
  owned_stream last;
  for (auto const& b : handoff) {
    verify_and_free(b, last.s);
  }
  CHECK_FALSE(corrupt.load());
  CHECK(registry.ok());
  last.sync();
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  auto const s = mr.stats();
  CHECK(live_blocks(s) == 0);
  CHECK(s.remote_frees > 0);
  CHECK(s.quarantined_blocks == 0);
}

TEST_CASE("tcache cross-thread frees keep reserved memory bounded",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  constexpr std::size_t bytes  = kib;
  constexpr int rounds         = 200;
  constexpr std::size_t blocks = 1000;  // ~1 MiB per round, ~200 MiB in total
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::vector<void*>> queue;
  bool done = false;

  std::jthread consumer([&] {
    for (;;) {
      std::vector<void*> batch;
      {
        std::unique_lock<std::mutex> lock(m);
        if (!cv.wait_for(lock, std::chrono::seconds{30}, [&] { return done || !queue.empty(); })) {
          return;
        }
        if (queue.empty()) { return; }
        batch = std::move(queue.front());
        queue.pop_front();
      }
      cv.notify_all();  // room for the producer
      for (void* p : batch) {
        mr.deallocate_sync(p, bytes);
      }
    }
  });
  for (int r = 0; r < rounds; ++r) {
    std::vector<void*> batch;
    batch.reserve(blocks);
    for (std::size_t i = 0; i < blocks; ++i) {
      batch.push_back(mr.allocate_sync(bytes));
    }
    {
      std::unique_lock<std::mutex> lock(m);
      // Bounded queue: the producer waits for the consumer.
      REQUIRE(cv.wait_for(lock, std::chrono::seconds{30}, [&] { return queue.size() < 2; }));
      queue.push_back(std::move(batch));
    }
    cv.notify_all();
  }
  {
    std::lock_guard<std::mutex> lock(m);
    done = true;
  }
  cv.notify_all();
  consumer.join();
  auto const s = mr.stats();
  INFO("reserved " << s.reserved_bytes);
  CHECK(s.reserved_bytes <= 16 * mib);
  CHECK(s.remote_frees > 0);
  CHECK(live_blocks(s) == 0);
}

TEST_CASE("tcache thread exit orphans the heap without CUDA calls and a new thread adopts it",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream stream;
  bounded_latch worked;
  bounded_latch may_exit;
  std::atomic<bool> timed_out{false};

  std::thread first([&] {
    std::vector<void*> blocks;
    for (int i = 0; i < 100; ++i) {
      blocks.push_back(mr.allocate_sync(512));
    }
    for (void* p : blocks) {
      mr.deallocate(stream.s, p, 512);  // stream bins: orphaned at exit
    }
    void* clean = mr.allocate_sync(128);
    mr.deallocate_sync(clean, 128);  // clean bin: back to its span at exit
    worked.open();
    if (!may_exit.wait()) { timed_out.store(true); }
  });
  REQUIRE(worked.wait());
  auto const before = mr.stats();
  may_exit.open();
  first.join();
  REQUIRE_FALSE(timed_out.load());
  auto const after = mr.stats();
  // I7: the exit path made no CUDA call.
  CHECK(after.driver_calls == before.driver_calls);
  CHECK(after.orphaned_heaps == before.orphaned_heaps + 1);
  CHECK(after.orphaned_sets > before.orphaned_sets);
  std::uint64_t orphaned = 0;
  for (auto const& c : after.classes) {
    orphaned += c.orphaned_blocks;
  }
  CHECK(orphaned > 0);
  CHECK(live_blocks(after) == 0);

  std::thread second([&] {
    void* p = mr.allocate_sync(64);
    mr.deallocate_sync(p, 64);
  });
  second.join();
  auto const adopted = mr.stats();
  CHECK(adopted.heaps == after.heaps);                    // adopted, not created
  CHECK(adopted.orphaned_heaps == after.orphaned_heaps);  // and orphaned again at its exit

  stream.sync();
  mr.trim();  // device synchronize: orphaned blocks become reusable
  for (auto const& c : mr.stats().classes) {
    CHECK(c.orphaned_blocks == 0);
  }
}

TEST_CASE("tcache instance may die before or after the threads that used it",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  owned_stream stream;

  SECTION("instance destroyed while a thread that used it is alive")
  {
    auto mr = std::make_unique<pinned_host_tcache_resource>(upstream, any_node());
    bounded_latch used;
    bounded_latch destroyed;
    std::atomic<bool> ok{true};
    std::thread user([&] {
      void* a = mr->allocate(stream.s, 256);
      void* b = mr->allocate_sync(1024);
      mr->deallocate(stream.s, a, 256);
      mr->deallocate_sync(b, 1024);
      used.open();
      if (!destroyed.wait()) {
        ok.store(false);
        return;
      }
      // A new instance (possibly at the same address) gets a new heap.
      pinned_host_tcache_resource second(upstream, any_node());
      void* c = second.allocate_sync(256);
      if (second.stats().heaps < 3) { ok.store(false); }
      second.deallocate_sync(c, 256);
    });
    REQUIRE(used.wait());
    stream.sync();
    mr.reset();
    destroyed.open();
    user.join();
    CHECK(ok.load());
  }
  SECTION("instance destroyed after the threads exited")
  {
    auto mr = std::make_unique<pinned_host_tcache_resource>(upstream, any_node());
    std::thread user([&] {
      void* a = mr->allocate(stream.s, 256);
      mr->deallocate(stream.s, a, 256);
    });
    user.join();
    CHECK(mr->stats().orphaned_heaps == 1);
    mr.reset();
  }
}

TEST_CASE("tcache cached-heap entry points detect stale and foreign caches",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource a(upstream, any_node());
  pinned_host_tcache_resource b(upstream, any_node());
  owned_stream stream;

  CHECK(a.local_cache() == nullptr);  // nothing until the first allocation
  void* p     = a.allocate_sync(64);
  auto* cache = a.local_cache();
  REQUIRE(cache != nullptr);
  void* q = a.allocate(cache, stream.s, 64);
  a.deallocate(cache, stream.s, q, 64);
  a.deallocate_sync(cache, p, 64);
  // b's cache passed to a: detected as foreign.
  void* r = b.allocate_sync(64);
  void* s = a.allocate_sync(b.local_cache(), 64);
  a.deallocate_sync(b.local_cache(), s, 64);
  b.deallocate_sync(r, 64);

  // A cache from a thread that exited (and whose heap another thread adopted).
  pinned_host_tcache_resource::thread_cache* stale = nullptr;
  std::thread t1([&] {
    void* x = a.allocate_sync(64);
    stale   = a.local_cache();
    a.deallocate_sync(x, 64);
  });
  t1.join();
  std::thread t2([&] {
    void* x = a.allocate_sync(stale, 64);
    a.deallocate_sync(stale, x, 64);
  });
  t2.join();
  void* y = a.allocate_sync(stale, 64);  // this thread is not the owner either
  a.deallocate_sync(stale, y, 64);
  stream.sync();
  CHECK(live_blocks(a.stats()) == 0);
}

TEST_CASE("tcache frees blocks of another instance", "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  // Destroyed together, after all use (the documented cross-instance rule).
  pinned_host_tcache_resource a(upstream, any_node());
  pinned_host_tcache_resource b(upstream, any_node());
  owned_stream stream;
  constexpr std::size_t bytes = 1024;

  std::vector<void*> blocks;
  for (int i = 0; i < 2000; ++i) {
    blocks.push_back(a.allocate_sync(bytes));
  }
  auto const reserved = a.stats().reserved_bytes;
  std::thread other([&] {
    // b frees a's blocks on another thread: into b's bins, then into a's spans.
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (i % 2 == 0) {
        b.deallocate_sync(blocks[i], bytes);
      } else {
        b.deallocate(stream.s, blocks[i], bytes);
      }
    }
    // b may hand a's blocks out again: still valid memory.
    void* reused = b.allocate_sync(bytes);
    std::memset(reused, 0x11, bytes);
    b.deallocate_sync(reused, bytes);
  });
  other.join();
  stream.sync();
  b.trim();
  CHECK(b.stats().remote_frees > 0);
  // a reuses the blocks returned to its spans instead of growing.
  blocks.clear();
  for (int i = 0; i < 1500; ++i) {
    blocks.push_back(a.allocate_sync(bytes));
  }
  CHECK(a.stats().reserved_bytes == reserved);
  for (void* p : blocks) {
    b.deallocate_sync(p, bytes);  // and back again, through this thread's b heap
  }
}

// ---------------------------------------------------------------------------
// Exhaustion
// ---------------------------------------------------------------------------

TEST_CASE("tcache reports pool exhaustion and recovers after frees", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(0, 16 * mib));
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream stream;
  constexpr std::size_t bytes = 32 * kib;

  std::vector<void*> blocks;
  bool exhausted = false;
  for (int i = 0; i < 4096 && !exhausted; ++i) {
    try {
      blocks.push_back(i % 2 == 0 ? mr.allocate_sync(bytes) : mr.allocate(stream.s, bytes));
    } catch (pinned_host_pool_exhausted const&) {
      exhausted = true;
    }
  }
  REQUIRE(exhausted);
  REQUIRE(blocks.size() >= 64);
  CHECK_THROWS_AS(mr.allocate_sync(64 * mib), pinned_host_pool_exhausted);
  stream.sync();
  auto const count = blocks.size();
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    if (i % 2 == 0) {
      mr.deallocate_sync(blocks[i], bytes);
    } else {
      mr.deallocate(stream.s, blocks[i], bytes);
    }
  }
  blocks.clear();
  // Stream-ordered frees are reclaimed (blocking) before exhaustion is reported;
  // blocks still cached for the stream serve that stream.
  for (std::size_t i = 0; i < count; ++i) {
    blocks.push_back(i % 2 == 0 ? mr.allocate_sync(bytes) : mr.allocate(stream.s, bytes));
  }
  stream.sync();
  for (void* p : blocks) {
    mr.deallocate_sync(p, bytes);
  }
  // Other classes can use the freed spans too.
  void* small = mr.allocate_sync(100);
  mr.deallocate_sync(small, 100);
  stream.sync();
}

// ---------------------------------------------------------------------------
// Invariants
// ---------------------------------------------------------------------------

TEST_CASE("tcache I1: freed blocks are never written by the allocator", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));
  owned_stream stream;
  owned_stream other;

  struct freed {
    void* p;
    std::size_t bytes;
    unsigned char seed;
  };
  std::vector<freed> watched;
  // 256 B blocks through the _sync API, 1 KiB blocks through a stream.
  for (int i = 0; i < 400; ++i) {
    watched.push_back(freed{mr.allocate_sync(256), 256, static_cast<unsigned char>(i)});
  }
  for (int i = 0; i < 400; ++i) {
    watched.push_back(freed{mr.allocate(stream.s, 1024), 1024, static_cast<unsigned char>(i * 3)});
  }
  stream.sync();
  for (auto const& w : watched) {
    fill(w.p, w.bytes, w.seed);
  }
  for (auto const& w : watched) {
    if (w.bytes == 256) {
      mr.deallocate_sync(w.p, w.bytes);  // clean-bin overflow -> spans
    } else {
      mr.deallocate(stream.s, w.p, w.bytes);  // stream bins -> seal -> limbo
    }
  }
  // Churn other classes through every path: refills, flushes, rebinds, growth, reclaim.
  for (int round = 0; round < 20; ++round) {
    std::vector<std::pair<void*, std::size_t>> churn;
    for (std::size_t const bytes : {std::size_t{80}, std::size_t{4096}, std::size_t{20000}}) {
      for (int i = 0; i < 100; ++i) {
        churn.emplace_back(round % 2 == 0 ? mr.allocate_sync(bytes) : mr.allocate(other.s, bytes),
                           bytes);
      }
    }
    for (auto const& [p, bytes] : churn) {
      if (round % 3 == 0) {
        mr.deallocate_sync(p, bytes);
      } else {
        mr.deallocate(round % 3 == 1 ? stream.s : other.s, p, bytes);
      }
    }
  }
  stream.sync();
  other.sync();
  mr.trim();
  for (auto const& w : watched) {
    REQUIRE(holds(w.p, w.bytes, w.seed));
  }
}

namespace {

/// I2 scenario: a slow copy reads `p` on `s` after `p` was freed on `s`; no
/// block handed out on another stream or through allocate_sync may be `p`
/// before the copy finished.
void check_freed_block_not_reused_while_read(pinned_host_tcache_resource& mr,
                                             bool destroy_stream,
                                             bool force_seal)
{
  constexpr std::size_t bytes = 2048;
  owned_stream t;
  auto s    = std::make_unique<owned_stream>();
  void* dst = nullptr;
  REQUIRE(cudaHostAlloc(&dst, bytes, cudaHostAllocDefault) == cudaSuccess);
  std::memset(dst, 0, bytes);

  void* p = mr.allocate(s->s, bytes);
  s->sync();
  fill(p, bytes, 0xA7);
  std::vector<void*> held;
  std::vector<void*> to_free_on_s;
  {
    kernel_gate gate(s->s);
    REQUIRE(cudaMemcpyAsync(dst, p, bytes, cudaMemcpyDefault, s->s) == cudaSuccess);
    mr.deallocate(s->s, p, bytes);

    cudaStream_t free_stream = s->s;
    std::optional<owned_stream> recycled;
    if (destroy_stream) {
      // Destroyed with the copy pending; a new stream likely gets the same handle.
      REQUIRE(cudaStreamDestroy(s->s) == cudaSuccess);
      s->s = nullptr;
      recycled.emplace();
      if (recycled->s != free_stream) {
        WARN("the runtime did not reuse the destroyed stream's handle; I3b runs without aliasing");
      }
      free_stream = recycled->s;
    }
    auto take = [&](void* q, cudaStream_t sync_on) {
      REQUIRE(q != p);
      if (sync_on != nullptr) { REQUIRE(cudaStreamSynchronize(sync_on) == cudaSuccess); }
      std::memset(q, 0, bytes);
      held.push_back(q);
    };
    for (int i = 0; i < 150; ++i) {
      take(mr.allocate(t.s, bytes), t.s);
      take(mr.allocate_sync(bytes), nullptr);
      if (destroy_stream) { take(mr.allocate(free_stream, bytes), free_stream); }
    }
    if (force_seal) {
      // Seal p behind an event: free enough blocks on s to fill its bin.
      for (int i = 0; i < 100; ++i) {
        mr.deallocate(free_stream, held.back(), bytes);
        held.pop_back();
      }
      for (int i = 0; i < 300; ++i) {
        take(mr.allocate_sync(bytes), nullptr);
        take(mr.allocate(t.s, bytes), t.s);
      }
    }
    // The copy was still held back while the checks above ran.
    auto const* copied = static_cast<unsigned char const*>(dst);
    REQUIRE(std::all_of(copied, copied + bytes, [](unsigned char x) { return x == 0; }));
    gate.release();
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  }
  CHECK(holds(dst, bytes, 0xA7));

  if (!destroy_stream) {
    // Once its event completed, p comes back.
    bool found = false;
    for (int i = 0; i < 5000 && !found; ++i) {
      void* q = mr.allocate_sync(bytes);
      found   = q == p;
      held.push_back(q);
    }
    CHECK(found);
  }
  for (void* q : held) {
    mr.deallocate_sync(q, bytes);
  }
  REQUIRE(cudaFreeHost(dst) == cudaSuccess);
}

}  // namespace

TEST_CASE("tcache I2: a block freed on a stream is not reused while that stream reads it",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));
  check_freed_block_not_reused_while_read(
    mr, false, policy == tcache_stream_policy::same_stream_reuse);
  auto const s = mr.stats();
  CHECK(s.seals > 0);
  CHECK(s.quarantined_blocks == 0);
}

TEST_CASE("tcache I3b: event_per_free is safe when the freeing stream is destroyed",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(
    upstream, any_node(), policy_config(tcache_stream_policy::event_per_free));
  check_freed_block_not_reused_while_read(mr, true, false);
}

TEST_CASE("tcache I2: concurrent stream-ordered reuse keeps every copy intact",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_config cfg = policy_config(policy);
  cfg.stream_cache_bytes        = 16 * kib;  // seal often
  cfg.max_parked_streams        = 1;         // orphan often
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr std::size_t bytes      = 2048;
  constexpr std::size_t iterations = 300;
  std::atomic<bool> valid{true};

  run_threads(8, [&](int worker) {
    std::array<owned_stream, 3> streams;
    void* device = nullptr;
    CUCASCADE_CUDA_TRY(cudaMalloc(&device, bytes * iterations));
    auto pattern = [worker](std::size_t i) {
      return static_cast<unsigned char>(static_cast<std::size_t>(worker) * 31 + i);
    };
    for (std::size_t i = 0; i < iterations; ++i) {
      cudaStream_t const s = streams[i % 3 == 2 ? (i / 3) % 3 : 0].s;  // mostly one stream
      void* host           = (i % 5 == 4) ? mr.allocate_sync(bytes) : mr.allocate(s, bytes);
      CUCASCADE_CUDA_TRY(cudaStreamSynchronize(s));
      std::memset(host, pattern(i), bytes);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(
        static_cast<std::byte*>(device) + i * bytes, host, bytes, cudaMemcpyHostToDevice, s));
      // Freed with the copy still queued.
      mr.deallocate(s, host, bytes);
    }
    for (auto const& s : streams) {
      CUCASCADE_CUDA_TRY(cudaStreamSynchronize(s.s));
    }
    std::vector<unsigned char> copied(bytes * iterations);
    CUCASCADE_CUDA_TRY(cudaMemcpy(copied.data(), device, copied.size(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < iterations; ++i) {
      auto const begin = copied.begin() + static_cast<std::ptrdiff_t>(i * bytes);
      if (!std::all_of(begin, begin + static_cast<std::ptrdiff_t>(bytes), [&](auto x) {
            return x == pattern(i);
          })) {
        valid.store(false);
      }
    }
    CUCASCADE_CUDA_TRY(cudaFree(device));
  });
  CHECK(valid.load());
  CHECK(mr.stats().quarantined_blocks == 0);
}

TEST_CASE("tcache I3: streams destroyed after use are never touched again",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_parked_streams = 3;  // fewer than the streams below: parking evicts
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr std::size_t bytes = 512;
  // Every stream the allocator sees exists before any is destroyed, so the
  // handles are distinct. A CUDA call on a destroyed handle does not reliably
  // crash (this runtime returns cudaSuccess), so after the destroys the test
  // creates streams that recycle the dead handle values and parks a spinning
  // kernel on each: a synchronize through a stale handle then waits for a
  // gate, which the timing check below catches.
  constexpr int dead_count = 12;
  std::vector<cudaStream_t> doomed(dead_count);
  for (auto& s : doomed) {
    REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
  }
  owned_stream live;
  cudaStream_t worker_stream = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&worker_stream, cudaStreamNonBlocking) == cudaSuccess);
  {
    std::set<cudaStream_t> const distinct(doomed.begin(), doomed.end());
    REQUIRE(distinct.size() == doomed.size());
  }

  auto const before = mr.stats();
  // Round-robin frees: every stream change rebinds, parks and (beyond 3
  // parked streams) evicts the least recently used one to the orphan list.
  for (int round = 0; round < 4; ++round) {
    for (cudaStream_t s : doomed) {
      std::vector<void*> blocks;
      for (int i = 0; i < 4; ++i) {
        blocks.push_back(mr.allocate(s, bytes));
      }
      for (void* p : blocks) {
        mr.deallocate(s, p, bytes);
      }
    }
  }
  auto const used = mr.stats();
  CHECK(used.rebinds - before.rebinds >= 4 * dead_count - 1);
  CHECK(used.evictions - before.evictions > 0);
  CHECK(used.orphaned_sets - before.orphaned_sets > 0);
  for (cudaStream_t s : doomed) {
    REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
    REQUIRE(cudaStreamDestroy(s) == cudaSuccess);
  }
  // The evicted sets (keyed by now-dead handles) come back through a device
  // synchronize, never through their streams; the heap gets its sets back.
  mr.trim();
  CHECK(mr.stats().blocking_reclaims > used.blocking_reclaims);
  // Aliases of the dead handles, each held by a gate (10 s timeout).
  std::vector<cudaStream_t> aliases(dead_count);
  std::vector<std::unique_ptr<kernel_gate>> gates;
  for (auto& s : aliases) {
    REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    gates.push_back(std::make_unique<kernel_gate>(s, 10'000'000'000ULL));
  }
  std::size_t recycled = 0;
  for (cudaStream_t s : aliases) {
    recycled += static_cast<std::size_t>(std::count(doomed.begin(), doomed.end(), s));
  }
  if (recycled == 0) { WARN("no destroyed stream handle was recycled: the alias check is idle"); }

  // More traffic: rebinds park and evict the dead streams' sets (still keyed
  // by dead handles), and a thread exit; nothing may touch the dead handles.
  auto const start = std::chrono::steady_clock::now();
  for (int i = 0; i < 2000; ++i) {
    cudaStream_t const s = (i % 2 == 0) ? live.s : cudaStream_t{cudaStreamPerThread};
    void* p              = mr.allocate(s, bytes);
    mr.deallocate(s, p, bytes);
    void* q = mr.allocate_sync(bytes);
    mr.deallocate_sync(q, bytes);
  }
  std::thread worker([&] {
    for (int i = 0; i < 100; ++i) {
      void* p = mr.allocate(worker_stream, bytes);
      mr.deallocate(worker_stream, p, bytes);
    }
  });
  worker.join();
  auto const elapsed = std::chrono::steady_clock::now() - start;
  auto const traffic = mr.stats();
  CHECK(traffic.evictions > used.evictions);         // dead streams' sets were evicted
  CHECK(elapsed < std::chrono::milliseconds{5000});  // and no call waited on an alias (10 s)
  for (auto& gate : gates) {
    gate->release();
  }
  gates.clear();
  for (cudaStream_t s : aliases) {
    REQUIRE(cudaStreamDestroy(s) == cudaSuccess);
  }
  REQUIRE(cudaStreamSynchronize(worker_stream) == cudaSuccess);
  mr.trim();
  live.sync();
  CHECK(live_blocks(mr.stats()) == 0);
  REQUIRE(cudaStreamDestroy(worker_stream) == cudaSuccess);
}

TEST_CASE("tcache steady state makes no CUDA call", "[pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream a;
  owned_stream b;
  std::array<void*, 4> ring{};
  auto loop = [&](int n, auto&& step) {
    for (int i = 0; i < n; ++i) {
      step(i);
    }
  };

  SECTION("_sync API")
  {
    auto step = [&](int i) {
      auto& slot = ring[static_cast<std::size_t>(i) % ring.size()];
      if (slot != nullptr) { mr.deallocate_sync(slot, 700); }
      slot = mr.allocate_sync(700);
    };
    loop(1000, step);
    auto const before = mr.stats();
    loop(100000, step);
    auto const after = mr.stats();
    CHECK(after.driver_calls == before.driver_calls);
    CHECK(after.refills == before.refills);
    for (void* p : ring) {
      mr.deallocate_sync(p, 700);
    }
  }
  SECTION("one stream")
  {
    auto step = [&](int i) {
      auto& slot = ring[static_cast<std::size_t>(i) % ring.size()];
      if (slot != nullptr) { mr.deallocate(a.s, slot, 700); }
      slot = mr.allocate(a.s, 700);
    };
    loop(1000, step);
    auto const before = mr.stats();
    loop(100000, step);
    auto const after = mr.stats();
    CHECK(after.driver_calls == before.driver_calls);
    CHECK(after.seals == before.seals);
    for (void* p : ring) {
      mr.deallocate(a.s, p, 700);
    }
  }
  SECTION("alternating streams A/B/A/B")
  {
    auto step = [&](int i) {
      cudaStream_t const s = (i % 2 == 0) ? a.s : b.s;
      void* p              = mr.allocate(s, 700);
      mr.deallocate(s, p, 700);
    };
    loop(1000, step);
    auto const before = mr.stats();
    loop(100000, step);
    auto const after = mr.stats();
    CHECK(after.driver_calls == before.driver_calls);
    CHECK(after.rebinds > before.rebinds);  // the slow path ran, without the driver
  }
  a.sync();
  b.sync();
}

TEST_CASE("tcache seals take events from pools and create none in steady state",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  bool const per_free           = policy == tcache_stream_policy::event_per_free;
  pinned_host_tcache_config cfg = policy_config(policy);
  cfg.max_bin_blocks            = 4;  // seal every other free on a stream
  cfg.max_parked_streams        = 8;  // more spare sets: a longer burst before any fallback
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  owned_stream a;
  owned_stream b;
  constexpr std::size_t bytes = 1024;
  auto take                   = [&](std::size_t n) {
    std::vector<void*> blocks;
    for (std::size_t i = 0; i < n; ++i) {
      blocks.push_back(mr.allocate_sync(bytes));
    }
    return blocks;
  };

  auto workload = [&] {
    // One stream.
    for (void* p : take(600)) {
      mr.deallocate(a.s, p, bytes);
    }
    a.sync();
    mr.trim();
    // A/B alternation.
    auto blocks = take(600);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      mr.deallocate((i / 7) % 2 == 0 ? a.s : b.s, blocks[i], bytes);
    }
    a.sync();
    b.sync();
    mr.trim();
    // A burst of frees while GPU work holds every event back: limbo fills and
    // overflows to the orphan list; the trim reclaims it.
    blocks = take(per_free ? 50 : 22);
    {
      kernel_gate gate(a.s);
      for (void* p : blocks) {
        mr.deallocate(a.s, p, bytes);
      }
      gate.release();
    }
    a.sync();
    mr.trim();
  };
  workload();
  workload();
  auto const before = mr.stats();
  for (int i = 0; i < 3; ++i) {
    workload();
  }
  auto const after = mr.stats();
  INFO("seals " << after.seals - before.seals << ", orphaned sets "
                << after.orphaned_sets - before.orphaned_sets << ", created "
                << after.events_created);
  CHECK(after.seals - before.seals >= 1000);
  CHECK(after.orphaned_sets > before.orphaned_sets);
  CHECK(after.events_created == before.events_created);
  CHECK(after.event_pool_misses == 0);
  CHECK(after.events_destroyed == 0);
  CHECK(after.quarantined_blocks == 0);
  CHECK(live_blocks(after) == 0);
}

TEST_CASE("tcache I2: blocks freed behind a gate are not reused by concurrent threads",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  // Deterministic variant of the concurrent test: every copy reading a freed
  // block is held back by a spinning kernel while other streams and the _sync
  // API churn the same class from all threads.
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));
  constexpr std::size_t bytes   = 2048;
  constexpr std::size_t gated_n = 48;  // within the spare sets: no synchronize fallback
  constexpr int workers         = 6;
  std::atomic<bool> valid{true};
  std::atomic<int> pending_seen{0};
  std::vector<std::unique_ptr<kernel_gate>> gates(workers);
  std::vector<owned_stream> gated(workers);
  for (int w = 0; w < workers; ++w) {
    gates[static_cast<std::size_t>(w)] =
      std::make_unique<kernel_gate>(gated[static_cast<std::size_t>(w)].s);
  }
  std::vector<void*> devices(workers);
  for (auto& d : devices) {
    REQUIRE(cudaMalloc(&d, bytes * gated_n) == cudaSuccess);
  }
  bounded_latch churned;
  std::atomic<int> churn_done{0};
  run_threads(workers, [&](int w) {
    auto const wi        = static_cast<std::size_t>(w);
    cudaStream_t const g = gated[wi].s;
    owned_stream other;
    auto pattern = [w](std::size_t i) {
      return static_cast<unsigned char>(static_cast<std::size_t>(w) * 37 + i + 1);
    };
    for (std::size_t i = 0; i < gated_n; ++i) {
      void* p = mr.allocate_sync(bytes);
      std::memset(p, pattern(i), bytes);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(
        static_cast<std::byte*>(devices[wi]) + i * bytes, p, bytes, cudaMemcpyHostToDevice, g));
      mr.deallocate(g, p, bytes);  // its copy waits behind the gate
    }
    // Churn: whatever comes back is overwritten at once.
    std::vector<void*> held;
    for (int i = 0; i < 400; ++i) {
      void* q = (i % 2 == 0) ? mr.allocate_sync(bytes) : mr.allocate(other.s, bytes);
      if (i % 2 != 0) { other.sync(); }
      std::memset(q, 0xEE, bytes);
      held.push_back(q);
      if (held.size() > 64) {
        mr.deallocate(other.s, held.front(), bytes);
        held.erase(held.begin());
      }
    }
    for (void* q : held) {
      mr.deallocate_sync(q, bytes);
    }
    other.sync();
    if (cudaStreamQuery(g) == cudaErrorNotReady) { pending_seen.fetch_add(1); }
  });
  REQUIRE(pending_seen.load() == workers);  // the gates held through the churn
  for (auto& gate : gates) {
    gate->release();  // all first: draining one gate waits for the whole device
  }
  gates.clear();
  for (int w = 0; w < workers; ++w) {
    std::vector<unsigned char> copied(bytes * gated_n);
    REQUIRE(cudaMemcpy(copied.data(),
                       devices[static_cast<std::size_t>(w)],
                       copied.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (std::size_t i = 0; i < gated_n; ++i) {
      auto const expect = static_cast<unsigned char>(static_cast<std::size_t>(w) * 37 + i + 1);
      auto const begin  = copied.begin() + static_cast<std::ptrdiff_t>(i * bytes);
      if (!std::all_of(begin, begin + static_cast<std::ptrdiff_t>(bytes), [&](auto x) {
            return x == expect;
          })) {
        valid.store(false);
      }
    }
    REQUIRE(cudaFree(devices[static_cast<std::size_t>(w)]) == cudaSuccess);
  }
  CHECK(valid.load());
  CHECK(mr.stats().quarantined_blocks == 0);
}

TEST_CASE("tcache I2: parked and thread-exit orphans are not reused while their stream reads them",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_parked_streams = 1;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr std::size_t bytes = 4096;
  owned_stream s;
  std::array<owned_stream, 3> others;
  owned_stream t;
  bool const from_thread_exit = GENERATE(false, true);
  void* dst                   = nullptr;
  REQUIRE(cudaHostAlloc(&dst, bytes, cudaHostAllocDefault) == cudaSuccess);
  std::memset(dst, 0, bytes);
  void* p           = nullptr;
  auto const before = mr.stats();
  {
    kernel_gate gate(s.s);
    auto free_behind_gate = [&] {
      p = mr.allocate_sync(bytes);
      fill(p, bytes, 0x3C);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, p, bytes, cudaMemcpyDefault, s.s));
      mr.deallocate(s.s, p, bytes);
    };
    if (from_thread_exit) {
      std::thread worker(free_behind_gate);  // exits: its stream set is orphaned
      worker.join();
    } else {
      free_behind_gate();
      // Rebind to other streams: s's set is parked, then evicted (no event).
      for (auto const& o : others) {
        void* q = mr.allocate_sync(bytes);
        mr.deallocate(o.s, q, bytes);
      }
      CHECK(mr.stats().evictions > before.evictions);
    }
    CHECK(mr.stats().orphaned_sets > before.orphaned_sets);
    // Refills and growth (non-blocking reclaim only) must not hand p out.
    std::vector<void*> held;
    for (int i = 0; i < 3000; ++i) {
      void* q = (i % 2 == 0) ? mr.allocate_sync(bytes) : mr.allocate(t.s, bytes);
      REQUIRE(q != p);
      held.push_back(q);
    }
    t.sync();
    for (void* q : held) {
      std::memset(q, 0, bytes);
      mr.deallocate_sync(q, bytes);
    }
    auto const* copied = static_cast<unsigned char const*>(dst);
    REQUIRE(std::all_of(copied, copied + bytes, [](unsigned char x) { return x == 0; }));
    gate.release();
  }
  s.sync();
  CHECK(holds(dst, bytes, 0x3C));
  mr.trim();  // device synchronize: the orphaned set is clean now
  bool found = false;
  std::vector<void*> held;
  for (int i = 0; i < 20000 && !found; ++i) {
    void* q = mr.allocate_sync(bytes);
    found   = q == p;
    held.push_back(q);
  }
  CHECK(found);
  for (void* q : held) {
    mr.deallocate_sync(q, bytes);
  }
  REQUIRE(cudaFreeHost(dst) == cudaSuccess);
}

TEST_CASE("tcache limbo overflow with pending work orphans batches that stay unused until done",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_bin_blocks     = 4;   // a seal every other free
  cfg.max_limbo_batches  = 1;   // the second pending batch overflows
  cfg.max_parked_streams = 16;  // spare sets for 10 pending seals
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr std::size_t bytes = 1024;
  owned_stream s;
  std::set<void*> freed;
  auto const before = mr.stats();
  {
    kernel_gate gate(s.s);
    for (int i = 0; i < 20; ++i) {
      void* p = mr.allocate_sync(bytes);
      freed.insert(p);
      mr.deallocate(s.s, p, bytes);
    }
    auto const mid = mr.stats();
    CHECK(mid.seals - before.seals >= 8);
    CHECK(mid.orphaned_sets - before.orphaned_sets >= 6);
    CHECK(mid.event_pool_misses == 0);
    // Polls (refill, growth) see the events pending and keep the blocks.
    std::vector<void*> held;
    for (int i = 0; i < 2000; ++i) {
      void* q = mr.allocate_sync(bytes);
      REQUIRE(freed.count(q) == 0);
      held.push_back(q);
    }
    for (void* q : held) {
      mr.deallocate_sync(q, bytes);
    }
    REQUIRE(cudaStreamQuery(s.s) == cudaErrorNotReady);
    gate.release();
  }
  s.sync();
  mr.trim();
  std::size_t back = 0;
  std::vector<void*> held;
  for (int i = 0; i < 20000 && back < freed.size(); ++i) {
    // The newest frees are still in s's stream bin: only s may reuse those.
    void* q = (i % 2 == 0) ? mr.allocate_sync(bytes) : mr.allocate(s.s, bytes);
    back += freed.count(q);
    held.push_back(q);
  }
  s.sync();
  CHECK(back == freed.size());  // every one came back once its event completed
  for (void* q : held) {
    mr.deallocate_sync(q, bytes);
  }
  CHECK(mr.stats().quarantined_blocks == 0);
}

TEST_CASE("tcache waits for pending work before reporting exhaustion",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(0, 8 * mib));
  pinned_host_tcache_config cfg;
  cfg.stream_cache_bytes = 16 * mib;  // every free stays in the stream bins (no seal)
  cfg.max_bin_blocks     = 1024;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr std::size_t bytes = 32 * kib;
  std::vector<void*> blocks;
  for (int i = 0; i < 4096; ++i) {
    try {
      blocks.push_back(mr.allocate_sync(bytes));
    } catch (pinned_host_pool_exhausted const&) {
      break;
    }
  }
  REQUIRE(blocks.size() >= 64);
  owned_stream s;
  auto const before = mr.stats();
  void* dst         = nullptr;
  REQUIRE(cudaHostAlloc(&dst, bytes, cudaHostAllocDefault) == cudaSuccess);
  std::memset(dst, 0, bytes);
  fill(blocks.front(), bytes, 0x6B);
  // A short gate: the blocking reclaim below waits for it to time out. A copy
  // behind it reads the first freed block.
  kernel_gate gate(s.s, 300'000'000ULL);
  REQUIRE(cudaMemcpyAsync(dst, blocks.front(), bytes, cudaMemcpyDefault, s.s) == cudaSuccess);
  std::thread freer([&] {
    for (void* p : blocks) {
      mr.deallocate(s.s, p, bytes);
    }
  });  // exits: its stream set (all blocks) is orphaned, reclaimable only by a device sync
  freer.join();
  auto const start = std::chrono::steady_clock::now();
  void* again      = nullptr;
  REQUIRE_NOTHROW(again = mr.allocate_sync(bytes));
  auto const waited    = std::chrono::steady_clock::now() - start;
  auto const waited_ms = std::chrono::duration<double, std::milli>(waited).count();
  INFO("waited " << waited_ms << " ms");
  std::memset(again, 0, bytes);  // whatever came back is overwritten at once
  CHECK(waited_ms >= 200);       // it waited for the gated work
  CHECK(mr.stats().blocking_reclaims > before.blocking_reclaims);
  s.sync();
  CHECK(holds(dst, bytes, 0x6B));  // the copy read the original bytes
  mr.deallocate_sync(again, bytes);
  REQUIRE(cudaFreeHost(dst) == cudaSuccess);
}

TEST_CASE("tcache span retirement races with remote frees on 2-block spans",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(32 * mib));
  pinned_host_tcache_resource mr(upstream, any_node());
  constexpr std::size_t bytes = 32 * kib;  // 2 blocks per span: spans retire constantly
  constexpr int freers        = 6;
  live_registry registry;
  std::mutex m;
  std::condition_variable cv;
  std::deque<void*> queue;
  std::atomic<bool> stop{false};
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{2};
  run_threads(freers + 1, [&](int t) {
    if (t == 0) {
      // Owner: allocates (refills drain remote frees and retire spans).
      while (std::chrono::steady_clock::now() < deadline) {
        void* p = mr.allocate_sync(bytes);
        registry.add(p, bytes);
        {
          std::unique_lock<std::mutex> lock(m);
          cv.wait_for(lock, std::chrono::milliseconds{100}, [&] { return queue.size() < 512; });
          queue.push_back(p);
        }
        cv.notify_all();
      }
      stop.store(true);
      cv.notify_all();
      return;
    }
    for (;;) {
      void* p = nullptr;
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait_for(
          lock, std::chrono::milliseconds{100}, [&] { return stop.load() || !queue.empty(); });
        if (queue.empty()) {
          if (stop.load()) { return; }
          continue;
        }
        p = queue.front();
        queue.pop_front();
      }
      cv.notify_all();
      registry.remove(p);
      mr.deallocate_sync(p, bytes);  // remote frees into the owner's spans
    }
  });
  for (void* p : queue) {
    registry.remove(p);
    mr.deallocate_sync(p, bytes);
  }
  CHECK(registry.ok());
  auto const s = mr.stats();
  CHECK(s.remote_frees > 0);
  CHECK(live_blocks(s) == 0);
}

TEST_CASE("tcache instance destruction races with exiting threads",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  constexpr int rounds  = 60;
  constexpr int threads = 8;
  std::atomic<bool> failed{false};
  for (int r = 0; r < rounds; ++r) {
    auto mr = std::make_unique<pinned_host_tcache_resource>(upstream, any_node());
    std::atomic<int> done_using{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back([&, t] {
        try {
          owned_stream s;
          std::vector<void*> blocks;
          for (int i = 0; i < 40; ++i) {
            blocks.push_back(i % 2 == 0 ? mr->allocate_sync(256) : mr->allocate(s.s, 256));
          }
          for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (i % 3 == 0) {
              mr->deallocate_sync(blocks[i], 256);
            } else {
              mr->deallocate(s.s, blocks[i], 256);
            }
          }
          s.sync();
        } catch (...) {
          failed.store(true);
        }
        done_using.fetch_add(1);
        // Exit at a staggered moment: some before, some during, some after
        // the destruction below.
        std::this_thread::sleep_for(std::chrono::microseconds{(t * 37 + r * 11) % 300});
      });
    }
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (done_using.load() != threads && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(done_using.load() == threads);
    mr.reset();  // races with the threads' exits
    for (auto& th : pool) {
      th.join();
    }
  }
  CHECK_FALSE(failed.load());
}

TEST_CASE("tcache free-only threads get their own heaps", "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  pinned_host_tcache_config cfg;
  cfg.spare_heaps = 2;  // fewer than the consumers: some start without a heap
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr int consumers     = 6;
  constexpr std::size_t bytes = 512;
  constexpr std::size_t batch = 200;
  constexpr int rounds        = 40;
  struct slot {
    std::mutex m;
    std::condition_variable cv;
    std::vector<void*> blocks;
    int round{-1};
    bool done{true};
  };
  std::array<slot, consumers> slots;
  std::atomic<int> with_heap{0};
  std::atomic<bool> stream_frees{true};

  std::vector<std::jthread> threads;
  for (int c = 0; c < consumers; ++c) {
    threads.emplace_back([&, c] {
      auto& sl = slots[static_cast<std::size_t>(c)];
      owned_stream s;
      for (int r = 0; r < rounds; ++r) {
        std::vector<void*> blocks;
        {
          std::unique_lock<std::mutex> lock(sl.m);
          if (!sl.cv.wait_for(lock, std::chrono::seconds{30}, [&] { return sl.round == r; })) {
            return;
          }
          blocks.swap(sl.blocks);
        }
        bool const use_stream = stream_frees.load();
        for (std::size_t i = 0; i < blocks.size(); ++i) {
          if (use_stream && i % 2 == 0) {
            mr.deallocate(s.s, blocks[i], bytes);
          } else {
            mr.deallocate_sync(blocks[i], bytes);
          }
        }
        {
          std::lock_guard<std::mutex> lock(sl.m);
          sl.done = true;
        }
        sl.cv.notify_all();
      }
      s.sync();
      if (mr.local_cache() != nullptr) { with_heap.fetch_add(1); }
    });
  }
  auto run_round = [&](int r) {
    for (auto& sl : slots) {
      std::vector<void*> blocks;
      for (std::size_t i = 0; i < batch; ++i) {
        blocks.push_back(mr.allocate_sync(bytes));
      }
      std::lock_guard<std::mutex> lock(sl.m);
      sl.blocks = std::move(blocks);
      sl.round  = r;
      sl.done   = false;
    }
    for (auto& sl : slots) {
      sl.cv.notify_all();
    }
    for (auto& sl : slots) {
      std::unique_lock<std::mutex> lock(sl.m);
      REQUIRE(sl.cv.wait_for(lock, std::chrono::seconds{30}, [&] { return sl.done; }));
    }
  };
  for (int r = 0; r < rounds / 2; ++r) {
    run_round(r);
  }
  auto const warm = mr.stats();
  // Some consumers started heapless (stream frees on the shared heap, _sync
  // frees straight to their spans), then adopted spares topped up by refills.
  CHECK(warm.shared_heap_frees > 0);
  CHECK(warm.direct_remote_frees > 0);
  stream_frees.store(false);
  run_round(rounds / 2);
  mr.trim();  // clear what the warm-up orphaned
  auto const steady_start = mr.stats();
  for (int r = rounds / 2 + 1; r < rounds; ++r) {
    run_round(r);
  }
  auto const steady = mr.stats();
  CHECK(steady.shared_heap_frees == steady_start.shared_heap_frees);
  CHECK(steady.direct_remote_frees == steady_start.direct_remote_frees);
  CHECK(steady.driver_calls == steady_start.driver_calls);
  threads.clear();
  CHECK(with_heap.load() == consumers);
}

TEST_CASE("tcache works at configuration edges", "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const edge = GENERATE(0, 1, 2, 3, 4);
  pinned_host_tcache_config cfg;
  switch (edge) {
    case 0: cfg.max_parked_streams = 0; break;
    case 1: cfg.stream_cache_bytes = 0; break;
    case 2: cfg.stream_cache_bytes = 100; break;  // smaller than most classes
    case 3: cfg.max_limbo_bytes = 0; break;
    default: cfg.superblock_size = std::size_t{2} << 20; break;
  }
  INFO("edge " << edge);
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  live_registry registry;
  run_threads(3, [&](int t) {
    std::array<owned_stream, 3> streams;
    std::vector<std::pair<void*, std::size_t>> live;
    for (int i = 0; i < 3000; ++i) {
      std::size_t const n  = std::size_t{1} + static_cast<std::size_t>((i * 7919 + t) % 20000);
      cudaStream_t const s = streams[static_cast<std::size_t>(i) % 3].s;
      void* p              = (i % 3 == 0) ? mr.allocate_sync(n) : mr.allocate(s, n);
      registry.add(p, n);
      live.emplace_back(p, n);
      if (live.size() > 32) {
        auto const [q, m] = live.front();
        live.erase(live.begin());
        registry.remove(q);
        if (i % 2 == 0) {
          mr.deallocate_sync(q, m);
        } else {
          mr.deallocate(s, q, m);
        }
      }
    }
    for (auto const& [q, m] : live) {
      registry.remove(q);
      mr.deallocate(streams[0].s, q, m);
    }
  });
  CHECK(registry.ok());
  mr.trim();
  auto const s = mr.stats();
  CHECK(live_blocks(s) == 0);
  CHECK(s.quarantined_blocks == 0);
  CHECK(s.spans_total * tc::span_size * 100 >= s.reserved_bytes * 96);
}

TEST_CASE("tcache two-phase teardown of cross-freeing instances survives a thread exit between",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto a = std::make_unique<pinned_host_tcache_resource>(upstream, any_node());
  auto b = std::make_unique<pinned_host_tcache_resource>(upstream, any_node());
  bounded_latch used;
  bounded_latch go;
  std::atomic<bool> ok{true};
  std::thread worker([&] {
    // b's blocks end up in a's clean bins on this thread.
    for (int i = 0; i < 50; ++i) {
      void* p = b->allocate_sync(128);
      a->deallocate_sync(p, 128);
    }
    used.open();
    if (!go.wait()) { ok.store(false); }
    // Exits between the two destructors below.
  });
  REQUIRE(used.wait());
  a->quiesce();
  b->quiesce();
  b.reset();  // a's caches on the worker still hold b's blocks
  auto const before = a->stats();
  go.open();
  worker.join();  // a is quiesced: the exit does not return b's blocks to freed spans
  auto const after = a->stats();
  // The exit handed nothing back (it would orphan the heap and flush the bins).
  CHECK(after.orphaned_heaps == before.orphaned_heaps);
  for (std::size_t c = 0; c < after.classes.size(); ++c) {
    CHECK(after.classes[c].clean_bin_blocks == before.classes[c].clean_bin_blocks);
  }
  a.reset();
  CHECK(ok.load());
}

TEST_CASE("tcache stream-cycling threads neither synchronize nor create events",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_parked_streams = 4;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  std::array<owned_stream, 16> streams;
  constexpr std::size_t bytes = 1024;
  auto cycle                  = [&](int rounds) {
    for (int r = 0; r < rounds; ++r) {
      for (auto const& s : streams) {
        for (int i = 0; i < 32; ++i) {
          void* p = mr.allocate(s.s, bytes);
          mr.deallocate(s.s, p, bytes);
        }
      }
      // Idle streams make every event complete by the next visit.
      for (auto const& s : streams) {
        s.sync();
      }
    }
  };
  cycle(20);  // warm up: pools, spare-set reserve
  auto const before = mr.stats();
  cycle(200);
  auto const after = mr.stats();
  INFO("evictions " << after.evictions - before.evictions << ", sealed by stream "
                    << after.orphans_sealed_by_stream - before.orphans_sealed_by_stream);
  CHECK(after.evictions - before.evictions >= 200 * 16 - 1);
  CHECK(after.orphans_sealed_by_stream > before.orphans_sealed_by_stream);
  CHECK(after.blocking_syncs == before.blocking_syncs);  // no stream-sync fallback
  CHECK(after.blocking_reclaims == before.blocking_reclaims);
  // A just-recorded event may briefly report not ready; allow a tiny refill.
  CHECK(after.events_created - before.events_created <= 2);
  CHECK(after.event_pool_misses == 0);
  CHECK(after.quarantined_blocks == 0);
  CHECK(after.reserved_bytes == before.reserved_bytes);
  for (auto const& s : streams) {
    s.sync();
  }
}

TEST_CASE("tcache a later call on the stream gives a dead thread's orphan an event",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  constexpr std::size_t bytes = 4096;
  owned_stream s;
  void* dst = nullptr;
  REQUIRE(cudaHostAlloc(&dst, bytes, cudaHostAllocDefault) == cudaSuccess);
  std::memset(dst, 0, bytes);
  void* p           = nullptr;
  auto const before = mr.stats();
  std::vector<void*> held;
  {
    kernel_gate gate(s.s);
    std::thread a([&] {
      p = mr.allocate_sync(bytes);
      fill(p, bytes, 0x5D);
      CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, p, bytes, cudaMemcpyDefault, s.s));
      mr.deallocate(s.s, p, bytes);
    });  // exits: its set for s is orphaned without an event, tagged s
    a.join();
    // This thread binds to s: the orphan gets an event recorded on s (pending).
    void* q = mr.allocate_sync(bytes);
    mr.deallocate(s.s, q, bytes);
    CHECK(mr.stats().orphans_sealed_by_stream == before.orphans_sealed_by_stream + 1);
    for (int i = 0; i < 4000; ++i) {
      void* r = mr.allocate_sync(bytes);  // refills poll the orphan: still pending
      REQUIRE(r != p);
      held.push_back(r);
    }
    auto const* copied = static_cast<unsigned char const*>(dst);
    REQUIRE(std::all_of(copied, copied + bytes, [](unsigned char x) { return x == 0; }));
    gate.release();
  }
  CHECK(holds(dst, bytes, 0x5D));
  // Non-blocking reclaim (refill polls) brings p back once its event completed.
  bool found = false;
  for (int i = 0; i < 20000 && !found; ++i) {
    void* r = mr.allocate_sync(bytes);
    found   = r == p;
    held.push_back(r);
  }
  CHECK(found);
  CHECK(mr.stats().blocking_syncs == before.blocking_syncs);
  for (void* r : held) {
    mr.deallocate_sync(r, bytes);
  }
  s.sync();
  REQUIRE(cudaFreeHost(dst) == cudaSuccess);
}

TEST_CASE("tcache never matches cudaStreamPerThread orphans across threads",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  constexpr std::size_t bytes = 2048;
  std::thread a([&] {
    void* p = mr.allocate_sync(bytes);
    mr.deallocate(cudaStreamPerThread, p, bytes);  // a's per-thread stream
    (void)cudaStreamSynchronize(cudaStreamPerThread);
  });  // exits: the set is orphaned without an event and untagged
  a.join();
  auto const before = mr.stats();
  for (int i = 0; i < 100; ++i) {
    void* q = mr.allocate_sync(bytes);
    mr.deallocate(cudaStreamPerThread, q, bytes);  // this thread's per-thread stream
    void* r = mr.allocate(cudaStreamPerThread, bytes);
    mr.deallocate(cudaStreamPerThread, r, bytes);
  }
  auto const after = mr.stats();
  CHECK(after.orphans_sealed_by_stream == before.orphans_sealed_by_stream);
  std::uint64_t orphaned = 0;
  for (auto const& c : after.classes) {
    orphaned += c.orphaned_blocks;
  }
  CHECK(orphaned > 0);  // still waiting for a device synchronize
  REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
  mr.trim();
}

TEST_CASE("tcache thread-per-task on cudaStreamPerThread keeps orphans and host memory bounded",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  // PTDS callers: every task thread frees on its own per-thread stream and
  // exits, orphaning an untagged, event-less set each time.
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.orphan_sync_threshold_sets = 128;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  constexpr int tasks       = 4000;
  std::uint64_t max_orphans = 0;
  std::uint64_t max_sets    = 0;
  for (int t = 0; t < tasks; ++t) {
    std::thread task([&] {
      std::array<void*, 3> blocks{};
      for (auto& p : blocks) {
        p = mr.allocate(cudaStreamPerThread, 64);
      }
      for (void* p : blocks) {
        mr.deallocate(cudaStreamPerThread, p, 64);
      }
      (void)cudaStreamSynchronize(cudaStreamPerThread);
    });
    task.join();
    if (t % 100 == 99) {
      auto const s = mr.stats();
      max_orphans  = std::max(max_orphans, s.sync_orphan_sets);
      max_sets     = std::max(max_sets, s.block_sets);
    }
  }
  auto const s = mr.stats();
  INFO("max sync orphans " << max_orphans << ", max block sets " << max_sets << ", reclaims "
                           << s.blocking_reclaims);
  CHECK(s.blocking_reclaims > 0);
  CHECK(max_orphans <= 128 + 64);  // the trigger fires at the next allocation slow path
  CHECK(max_sets <= 1024);         // not one set per task
  mr.trim();
  CHECK(mr.stats().sync_orphan_sets == 0);
  CHECK(live_blocks(mr.stats()) == 0);
}

TEST_CASE("tcache allocating on another stream pays the switch slow path once",
          "[pinned_host_tcache][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  owned_stream s;
  owned_stream t;
  void* x = mr.allocate_sync(1024);
  mr.deallocate(s.s, x, 1024);     // bound to s
  for (int i = 0; i < 100; ++i) {  // warm up
    void* p = mr.allocate(t.s, 1024);
    mr.deallocate_sync(p, 1024);
  }
  auto const before = mr.stats();
  for (int i = 0; i < 20000; ++i) {
    void* p = mr.allocate(t.s, 1024);  // free on S (bound), allocate on T, free _sync
    mr.deallocate_sync(p, 1024);
  }
  auto const after = mr.stats();
  CHECK(after.allocate_slow_paths - before.allocate_slow_paths <=
        after.refills - before.refills + 1);
  CHECK(after.driver_calls == before.driver_calls);
  s.sync();
  t.sync();
}

TEST_CASE("tcache a thread adopts its own evicted cudaStreamPerThread set, nobody else",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_parked_streams = 1;
  pinned_host_tcache_resource mr(upstream, any_node(), cfg);
  std::array<owned_stream, 3> others;
  std::atomic<int> step{0};
  std::atomic<bool> ok{true};
  auto wait_for = [&](int v) {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (step.load() < v && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    return step.load() >= v;
  };
  std::thread a([&] {
    // Free on the per-thread stream, then cycle: the per-thread set is evicted.
    void* p = mr.allocate_sync(512);
    mr.deallocate(cudaStreamPerThread, p, 512);
    for (auto const& o : others) {
      void* q = mr.allocate_sync(512);
      mr.deallocate(o.s, q, 512);
    }
    step.store(1);
    if (!wait_for(2)) {
      ok.store(false);
      return;
    }
    // Its own per-thread stream again: adopts (an event on its own stream).
    auto const before = mr.stats().orphans_sealed_by_stream;
    void* r           = mr.allocate_sync(512);
    mr.deallocate(cudaStreamPerThread, r, 512);
    if (mr.stats().orphans_sealed_by_stream <= before) { ok.store(false); }
    (void)cudaStreamSynchronize(cudaStreamPerThread);
  });
  REQUIRE(wait_for(1));
  // Another thread on its own per-thread stream must not adopt a's set.
  auto const before = mr.stats().orphans_sealed_by_stream;
  std::thread b([&] {
    for (int i = 0; i < 10; ++i) {
      void* q = mr.allocate_sync(512);
      mr.deallocate(cudaStreamPerThread, q, 512);
    }
    (void)cudaStreamSynchronize(cudaStreamPerThread);
  });
  b.join();
  CHECK(mr.stats().orphans_sealed_by_stream == before);
  step.store(2);
  a.join();
  CHECK(ok.load());
  for (auto const& o : others) {
    o.sync();
  }
}

TEST_CASE("tcache trim leaves the calling thread's heaps as they were",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_resource mr(upstream, any_node());
  auto const heaps_before = mr.stats();
  std::thread fresh([&] {
    mr.trim();
    if (mr.local_cache() != nullptr) { throw std::runtime_error("trim attached a heap"); }
  });
  fresh.join();
  // No heap was created, adopted or orphaned for it.
  CHECK(mr.stats().heaps == heaps_before.heaps);
  CHECK(mr.stats().orphaned_heaps == heaps_before.orphaned_heaps);
  void* p    = mr.allocate_sync(64);
  auto* mine = mr.local_cache();
  REQUIRE(mine != nullptr);
  mr.trim();
  CHECK(mr.local_cache() == mine);  // a heap it had stays
  mr.deallocate_sync(p, 64);
}

TEST_CASE("tcache trim returns every span once all blocks are freed and the threads exited",
          "[pinned_host_tcache][threading][stream_ordering]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  auto const policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  pinned_host_tcache_resource mr(upstream, any_node(), policy_config(policy));
  std::mutex handoff_mutex;
  std::deque<std::pair<void*, std::size_t>> handoff;
  // A stream-API mix with cross-thread frees: blocks come back late (limbo,
  // orphaned sets) into spans of heaps whose threads already exited.
  run_threads(8, [&](int t) {
    owned_stream s;
    std::mt19937 rng(static_cast<unsigned>(t * 7 + 1));
    std::vector<std::pair<void*, std::size_t>> live;
    for (int i = 0; i < 3000; ++i) {
      if (live.size() < 64 && rng() % 2 == 0) {
        std::size_t const n = std::size_t{64} << (rng() % 10);
        live.emplace_back((rng() % 4 == 0) ? mr.allocate_sync(n) : mr.allocate(s.s, n), n);
      } else if (!live.empty()) {
        std::size_t const k = rng() % live.size();
        auto const b        = live[k];
        live[k]             = live.back();
        live.pop_back();
        if (rng() % 3 == 0) {
          std::lock_guard<std::mutex> lock(handoff_mutex);
          handoff.push_back(b);
        } else {
          mr.deallocate(s.s, b.first, b.second);
        }
      }
      if (i % 16 == 0) {
        std::optional<std::pair<void*, std::size_t>> b;
        {
          std::lock_guard<std::mutex> lock(handoff_mutex);
          if (!handoff.empty()) {
            b = handoff.front();
            handoff.pop_front();
          }
        }
        if (b) { mr.deallocate(s.s, b->first, b->second); }
      }
    }
    for (auto const& b : live) {
      mr.deallocate(s.s, b.first, b.second);
    }
  });
  std::thread last([&] {
    owned_stream s;
    for (auto const& b : handoff) {
      mr.deallocate(s.s, b.first, b.second);
    }
  });
  last.join();
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  // This thread never used the instance: trim() runs without attaching a heap.
  mr.trim();
  CHECK(mr.local_cache() == nullptr);
  auto const s = mr.stats();
  INFO("spans " << s.spans_total << " instance-cached " << s.spans_instance_cached
                << " heap-cached " << s.spans_heap_cached << " in use " << s.spans_in_use
                << " orphan-heap spans " << s.orphan_heap_spans << " span-free bytes "
                << s.span_free_bytes << " tail " << s.span_tail_bytes << " uncarved "
                << s.uncarved_bytes);
  CHECK(live_blocks(s) == 0);
  CHECK(s.spans_in_use == 0);
  CHECK(s.spans_heap_cached == 0);
  CHECK(s.spans_instance_cached == s.spans_total);
  CHECK(s.orphan_heap_spans == 0);
  CHECK(s.span_free_bytes == 0);
}

TEST_CASE("tcache I8: frees, thread exit and destruction do not allocate",
          "[pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  pinned_host_tcache_config cfg;
  cfg.max_parked_streams = 2;
  cfg.max_bin_blocks     = 8;        // frequent seals
  cfg.max_limbo_batches  = 12;       // sets for the pending seals...
  cfg.max_limbo_bytes    = 8 * kib;  // ...but overflow after two batches
  auto mr                = std::make_unique<pinned_host_tcache_resource>(upstream, any_node(), cfg);
  std::array<owned_stream, 6> streams;
  owned_stream gated;
  constexpr std::size_t bytes = 1024;

  auto prepare = [&](std::size_t n) {
    std::vector<void*> blocks;
    blocks.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      blocks.push_back(mr->allocate_sync(bytes));
    }
    return blocks;
  };
  auto free_all = [&](std::vector<void*> const& sync_blocks,
                      std::vector<void*> const& stream_blocks,
                      std::vector<void*> const& gated_blocks) {
    for (void* p : gated_blocks) {
      // Seals whose events stay pending: limbo overflow to the orphan list.
      // First, while the heap has spare sets (a seal without one would
      // synchronize the gated stream).
      mr->deallocate(gated.s, p, bytes);
    }
    for (void* p : sync_blocks) {
      mr->deallocate_sync(p, bytes);  // clean overflow -> spans -> instance cache
    }
    for (std::size_t i = 0; i < stream_blocks.size(); ++i) {
      // Rebinds, parked overflow (evictions), seals, orphaning.
      mr->deallocate(streams[(i / 7) % streams.size()].s, stream_blocks[i], bytes);
    }
  };
  auto round_trip = [&](auto&& measure) {
    auto a = prepare(600);
    auto b = prepare(600);
    auto g = prepare(40);
    kernel_gate gate(gated.s);
    measure([&] { free_all(a, b, g); });
    REQUIRE(cudaStreamQuery(gated.s) == cudaErrorNotReady);  // the work was pending
    gate.release();
  };
  // Warm up the same paths (spare sets and events move to the instance pools).
  for (int round = 0; round < 3; ++round) {
    round_trip([](auto&& run) { run(); });
    gated.sync();
    for (auto const& s : streams) {
      s.sync();
    }
    mr->trim();
  }
  std::size_t made  = 0;
  auto const before = mr->stats();
  round_trip([&](auto&& run) {
    cucascade::test::scoped_allocation_counter counter;
    run();
    made = counter.count();
  });
  auto const after = mr->stats();
  CHECK(after.orphaned_sets > before.orphaned_sets);
  CHECK(after.seals > before.seals);
  CHECK(after.event_pool_misses == 0);
  CHECK(made == 0);

  // A thread whose first call is a free, and its exit path.
  std::atomic<std::size_t> at_exit{~std::size_t{0}};
  std::atomic<std::size_t> during{~std::size_t{0}};
  void* handed = mr->allocate_sync(bytes);
  std::thread worker([&] {
    struct probe {
      cucascade::test::scoped_allocation_counter counter;
      std::atomic<std::size_t>* out{nullptr};
      std::size_t base{0};
      ~probe() { out->store(counter.count() - base); }
    };
    thread_local probe p;  // constructed before the heap is attached, destroyed after
    p.out = &at_exit;
    mr->deallocate(streams[0].s, handed, bytes);
    during.store(p.counter.count());
    p.base = p.counter.count();
  });
  worker.join();
  CHECK(during.load() == 0);
  CHECK(at_exit.load() == 0);

  for (auto const& s : streams) {
    s.sync();
  }
  std::size_t destroyed = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    mr.reset();
    destroyed = counter.count();
  }
  CHECK(destroyed == 0);
}

// ---------------------------------------------------------------------------
// Microbenchmark: run with `cucascade_tests "[.benchmark][pinned_host_tcache]"`.
//
// ns per allocate+free pair and allocator driver calls per pair, on per-thread
// streams:
//   P1 pair:   allocate(S), deallocate(S)
//   P2 cuDF:   allocate(S), cudaStreamSynchronize(S), deallocate(S)  (rmm_host_allocator)
//   P3 burst:  256 x allocate(S), then 256 x deallocate(S)
//   P4 cycle:  16 streams per thread, 32 pairs of 1 KiB per stream visit
//   P5 switch: bound to S by one free on it, then allocate(T), deallocate_sync
// Each cell: a calibrated warm-up (>= 50 ms), then 5 repetitions of >= 100 ms
// that start together on all threads; per thread the median repetition, over
// threads the median thread. Threads are pinned fastest core first.
// TCACHE_BENCH_SELECT (comma list of p1-3, p4, p5, p3-32k; default all but
// p3-32k) picks the tables.
// ---------------------------------------------------------------------------

namespace {

enum class bench_pattern { pair, cudf, burst, cycling, switch_sync };
constexpr std::size_t bench_burst = 256;
constexpr int bench_reps          = 5;

/// CPUs this process may run on with their max frequency (kHz), fastest first.
std::vector<std::pair<std::size_t, long>> cpus_by_speed()
{
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return {}; }
  std::vector<std::pair<std::size_t, long>> cpus;
  for (std::size_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed)) { continue; }
    long khz = 0;
    auto const path =
      "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
    if (std::FILE* f = std::fopen(path.c_str(), "r"); f != nullptr) {
      if (std::fscanf(f, "%ld", &khz) != 1) { khz = 0; }
      std::fclose(f);
    }
    cpus.emplace_back(cpu, khz);
  }
  std::stable_sort(
    cpus.begin(), cpus.end(), [](auto const& x, auto const& y) { return x.second > y.second; });
  return cpus;
}

void pin_to(std::size_t cpu)
{
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(cpu, &one);
  (void)::sched_setaffinity(0, sizeof(one), &one);
}

struct bench_result {
  double ns_per_pair;
  double driver_calls_per_pair;  ///< Negative: not measurable (see the legend)
};

template <typename T>
T median(std::vector<T> v)
{
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

/// Adapter: alloc / free on a stream, free_sync, and the driver-call count.
template <typename Adapter>
bench_result run_pattern(Adapter& a, std::size_t bytes, int n_threads, bench_pattern pattern)
{
  using clock            = std::chrono::steady_clock;
  static auto const cpus = cpus_by_speed();
  std::size_t const quantum =
    pattern == bench_pattern::burst ? bench_burst : (pattern == bench_pattern::cycling ? 512 : 256);
  std::barrier<> phase(n_threads + 1);
  std::vector<std::vector<double>> per_rep(static_cast<std::size_t>(n_threads));
  std::vector<std::size_t> per_n(static_cast<std::size_t>(n_threads));
  double calls_before = 0;
  double calls_after  = 0;
  {
    std::vector<std::jthread> threads;
    for (int t = 0; t < n_threads; ++t) {
      threads.emplace_back([&, t] {
        if (!cpus.empty()) { pin_to(cpus[static_cast<std::size_t>(t) % cpus.size()].first); }
        cudaStream_t stream = nullptr;
        cudaStream_t other  = nullptr;
        (void)cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        (void)cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking);
        std::array<cudaStream_t, 16> ring{};
        if (pattern == bench_pattern::cycling) {
          for (auto& r : ring) {
            (void)cudaStreamCreateWithFlags(&r, cudaStreamNonBlocking);
          }
        }
        std::vector<void*> held(bench_burst);
        std::size_t visit = 0;
        auto body         = [&](std::size_t n) {
          switch (pattern) {
            case bench_pattern::burst:
              for (std::size_t r = 0; r < n / bench_burst; ++r) {
                for (auto& p : held) {
                  p = a.alloc(stream, bytes);
                }
                for (void* p : held) {
                  a.free(stream, p, bytes);
                }
              }
              break;
            case bench_pattern::cycling:
              for (std::size_t i = 0; i < n; ++i, ++visit) {
                cudaStream_t const s = ring[(visit / 32) % ring.size()];
                void* p              = a.alloc(s, bytes);
                a.free(s, p, bytes);
              }
              break;
            case bench_pattern::switch_sync:
              for (std::size_t i = 0; i < n; ++i) {
                void* p = a.alloc(other, bytes);
                a.free_sync(p, bytes);
              }
              break;
            default:
              for (std::size_t i = 0; i < n; ++i) {
                void* p = a.alloc(stream, bytes);
                if (pattern == bench_pattern::cudf) { (void)cudaStreamSynchronize(stream); }
                a.free(stream, p, bytes);
              }
          }
        };
        if (pattern == bench_pattern::switch_sync) {
          void* x = a.alloc(stream, bytes);
          a.free(stream, x, bytes);  // bound to `stream` from now on
        }
        // Warm up for >= 50 ms and calibrate a repetition to >= 100 ms.
        std::size_t done = 0;
        auto const start = clock::now();
        auto elapsed     = clock::duration{};
        while ((elapsed = clock::now() - start) < std::chrono::milliseconds{50}) {
          body(quantum);
          done += quantum;
        }
        double const ns_each =
          std::chrono::duration<double, std::nano>(elapsed).count() / static_cast<double>(done);
        auto const want     = static_cast<std::size_t>(1e8 / ns_each) + 1;
        std::size_t const n = std::max(quantum, (want + quantum - 1) / quantum * quantum);
        per_n[static_cast<std::size_t>(t)] = n;
        phase.arrive_and_wait();  // all warm
        for (int rep = 0; rep < bench_reps; ++rep) {
          phase.arrive_and_wait();  // start together
          auto const t0 = clock::now();
          body(n);
          per_rep[static_cast<std::size_t>(t)].push_back(
            std::chrono::duration<double, std::nano>(clock::now() - t0).count() /
            static_cast<double>(n));
        }
        phase.arrive_and_wait();  // all done
        for (cudaStream_t s : {stream, other}) {
          (void)cudaStreamSynchronize(s);
          (void)cudaStreamDestroy(s);
        }
        for (auto r : ring) {
          if (r != nullptr) {
            (void)cudaStreamSynchronize(r);
            (void)cudaStreamDestroy(r);
          }
        }
      });
    }
    phase.arrive_and_wait();
    calls_before = a.driver_calls();
    for (int rep = 0; rep < bench_reps; ++rep) {
      phase.arrive_and_wait();
    }
    phase.arrive_and_wait();
    calls_after = a.driver_calls();
  }
  std::vector<double> per_thread;
  double pairs = 0;
  for (std::size_t t = 0; t < per_rep.size(); ++t) {
    per_thread.push_back(median(per_rep[t]));
    pairs += static_cast<double>(per_n[t]) * bench_reps;
  }
  double const calls = calls_before < 0 ? calls_before : (calls_after - calls_before) / pairs;
  return {median(per_thread), calls};
}

struct tcache_sync_adapter {
  pinned_host_tcache_resource& mr;
  void* alloc(cudaStream_t, std::size_t bytes) { return mr.allocate_sync(bytes); }
  void free(cudaStream_t, void* p, std::size_t bytes) { mr.deallocate_sync(p, bytes); }
  void free_sync(void* p, std::size_t bytes) { mr.deallocate_sync(p, bytes); }
  [[nodiscard]] double driver_calls() const { return static_cast<double>(mr.stats().driver_calls); }
};

struct tcache_stream_adapter {
  pinned_host_tcache_resource& mr;
  void* alloc(cudaStream_t s, std::size_t bytes) { return mr.allocate(s, bytes); }
  void free(cudaStream_t s, void* p, std::size_t bytes) { mr.deallocate(s, p, bytes); }
  void free_sync(void* p, std::size_t bytes) { mr.deallocate_sync(p, bytes); }
  [[nodiscard]] double driver_calls() const { return static_cast<double>(mr.stats().driver_calls); }
};

struct mempool_stream_adapter {
  pinned_host_mempool_resource& mr;
  void* alloc(cudaStream_t s, std::size_t bytes) { return mr.allocate(s, bytes); }
  void free(cudaStream_t s, void* p, std::size_t bytes) { mr.deallocate(s, p, bytes); }
  void free_sync(void* p, std::size_t bytes) { mr.deallocate_sync(p, bytes); }
  [[nodiscard]] double driver_calls() const { return -1; }  // 2 per pair by construction
};

struct malloc_adapter {
  void* alloc(cudaStream_t, std::size_t bytes)
  {
    void* p = std::malloc(bytes);
    asm volatile("" : : "g"(p) : "memory");  // keep the compiler from eliding the pair
    return p;
  }
  void free(cudaStream_t, void* p, std::size_t) { std::free(p); }
  void free_sync(void* p, std::size_t) { std::free(p); }
  [[nodiscard]] double driver_calls() const { return 0; }
};

[[nodiscard]] bool bench_selected(char const* table, bool by_default)
{
  char const* select = std::getenv("TCACHE_BENCH_SELECT");
  if (select == nullptr) { return by_default; }
  std::string const list = std::string(",") + select + ",";
  return list.find(std::string(",") + table + ",") != std::string::npos;
}

}  // namespace

TEST_CASE("pinned host tcache throughput", "[.benchmark][pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(512 * mib));
  pinned_host_tcache_config cfg;
  cfg.initial_superblocks = 16;
  pinned_host_tcache_resource reuse(upstream, any_node(), cfg);
  cfg.stream_policy = tcache_stream_policy::event_per_free;
  pinned_host_tcache_resource per_free(upstream, any_node(), cfg);
  tcache_sync_adapter t_sync{reuse};
  tcache_stream_adapter t_reuse{reuse};
  tcache_stream_adapter t_event{per_free};
  mempool_stream_adapter pool{upstream};
  malloc_adapter plain;

  auto const cpus = cpus_by_speed();
  std::printf("CPUs, fastest first (threads pinned in this order):");
  for (auto const& [cpu, khz] : cpus) {
    std::printf(" %zu@%.1fGHz", cpu, static_cast<double>(khz) / 1e6);
  }
  std::printf(
    "\nns = ns per allocate+free pair (median thread of the median of 5 >= 100 ms repetitions);"
    " dc = allocator driver calls per pair (stats delta; mempool: 2 by construction; P2's own"
    " sync not counted)\n");
  auto header = [] {
    std::printf("%6s %3s %6s | %8s %5s | %8s %5s | %8s %5s | %9s %3s | %8s\n",
                "bytes",
                "thr",
                "pat",
                "sync ns",
                "dc",
                "reuse ns",
                "dc",
                "evpf ns",
                "dc",
                "mempool",
                "dc",
                "malloc");
  };
  auto row =
    [&](std::size_t bytes, int threads, char const* name, bench_pattern pattern, bool with_sync) {
      bench_result const none{-1, -1};
      auto const s = with_sync ? run_pattern(t_sync, bytes, threads, pattern) : none;
      auto const r = run_pattern(t_reuse, bytes, threads, pattern);
      auto const e = run_pattern(t_event, bytes, threads, pattern);
      auto const m = run_pattern(pool, bytes, threads, pattern);
      auto const p = run_pattern(plain, bytes, threads, pattern);
      std::printf("%6zu %3d %6s | %8.1f %5.2f | %8.1f %5.2f | %8.1f %5.2f | %9.0f %3s | %8.1f\n",
                  bytes,
                  threads,
                  name,
                  s.ns_per_pair,
                  s.driver_calls_per_pair,
                  r.ns_per_pair,
                  r.driver_calls_per_pair,
                  e.ns_per_pair,
                  e.driver_calls_per_pair,
                  m.ns_per_pair,
                  "2",
                  p.ns_per_pair);
      std::fflush(stdout);
    };
  if (bench_selected("p1-3", true)) {
    header();
    char const* names[] = {"P1", "P2", "P3"};
    for (std::size_t const bytes : {std::size_t{64}, std::size_t{1024}, std::size_t{32768}}) {
      for (int const threads : {1, 8, 20}) {
        for (auto const pattern :
             {bench_pattern::pair, bench_pattern::cudf, bench_pattern::burst}) {
          row(bytes, threads, names[static_cast<int>(pattern)], pattern, true);
        }
      }
    }
  }
  if (bench_selected("p4", true)) {
    std::printf("P4 = stream cycling (sync column not applicable)\n");
    header();
    for (int const threads : {1, 8, 20}) {
      row(1024, threads, "P4", bench_pattern::cycling, false);
    }
  }
  if (bench_selected("p5", true)) {
    std::printf("P5 = bound to S, allocate(T) + deallocate_sync (sync column not applicable)\n");
    header();
    for (int const threads : {1, 8, 20}) {
      row(1024, threads, "P5", bench_pattern::switch_sync, false);
    }
  }
  if (bench_selected("p3-32k", false)) {
    // The thread span cache: 32 (default) vs 64 spans, 32 KiB bursts.
    pinned_host_tcache_config big = cfg;
    big.stream_policy             = tcache_stream_policy::same_stream_reuse;
    big.thread_span_cache_spans   = 64;
    pinned_host_tcache_resource reuse64(upstream, any_node(), big);
    tcache_sync_adapter s64{reuse64};
    tcache_stream_adapter r64{reuse64};
    std::printf("P3 32 KiB: thread_span_cache_spans 32 vs 64\n");
    std::printf("%6s %3s | %9s %9s | %9s %9s\n",
                "bytes",
                "thr",
                "sync@32",
                "sync@64",
                "reuse@32",
                "reuse@64");
    for (int const threads : {1, 8, 20}) {
      auto const a = run_pattern(t_sync, 32768, threads, bench_pattern::burst);
      auto const b = run_pattern(s64, 32768, threads, bench_pattern::burst);
      auto const c = run_pattern(t_reuse, 32768, threads, bench_pattern::burst);
      auto const d = run_pattern(r64, 32768, threads, bench_pattern::burst);
      std::printf("%6d %3d | %9.1f %9.1f | %9.1f %9.1f\n",
                  32768,
                  threads,
                  a.ns_per_pair,
                  b.ns_per_pair,
                  c.ns_per_pair,
                  d.ns_per_pair);
      std::fflush(stdout);
    }
  }
  SUCCEED();
}
