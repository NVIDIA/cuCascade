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
#include "utils/hardware_requirements.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/numa_pinned_host_tcache_resource.hpp>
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
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using cucascade::memory::numa_pinned_host_tcache_config;
using cucascade::memory::numa_pinned_host_tcache_resource;
using cucascade::memory::numa_thread_policy;
using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;
using cucascade::memory::pinned_host_tcache_config;
using cucascade::memory::pinned_host_tcache_resource;
using cucascade::memory::pinned_host_tcache_stats;
using cucascade::memory::tcache_stream_policy;

namespace {

#define REQUIRE_HOST_NUMA_POOLS()                                                       \
  do {                                                                                  \
    if (!pinned_host_mempool_resource::is_supported()) {                                \
      CUCASCADE_SKIP_MISSING_HARDWARE("host-NUMA CUDA memory pools are not supported"); \
    }                                                                                   \
  } while (false)

constexpr std::size_t mib = std::size_t{1} << 20;

int real_node() { return std::max(cucascade::memory::refresh_thread_numa_node(), 0); }

pinned_host_mempool_config upstream_config(std::size_t initial = 16 * mib)
{
  pinned_host_mempool_config cfg;
  cfg.numa_nodes        = {real_node()};
  cfg.initial_pool_size = initial;
  return cfg;
}

// Test seam: the node each thread "runs on", and how often the resolver ran.
thread_local int t_fake_node = 0;
std::atomic<int> g_resolver_calls{0};
int fake_resolver() noexcept
{
  g_resolver_calls.fetch_add(1, std::memory_order_relaxed);
  return t_fake_node;
}

/// Virtual nodes: the real node plus nodes the upstream has no pool for, which
/// the upstream serves from its fallback (the real node's) pool.
std::vector<int> virtual_nodes(int count)
{
  std::vector<int> nodes;
  for (int i = 0; i < count; ++i) {
    nodes.push_back(real_node() + i);
  }
  return nodes;
}

numa_pinned_host_tcache_config wrapper_config(numa_thread_policy policy,
                                              int nodes,
                                              bool with_resolver = true)
{
  numa_pinned_host_tcache_config cfg;
  cfg.numa_nodes = virtual_nodes(nodes);
  cfg.policy     = policy;
  if (with_resolver) { cfg.node_resolver = &fake_resolver; }
  return cfg;
}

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
  void sync() const { CUCASCADE_CUDA_TRY(cudaStreamSynchronize(s)); }
};

std::uint64_t live_blocks(pinned_host_tcache_stats const& s)
{
  std::uint64_t n = 0;
  for (auto const& c : s.classes) {
    n += c.live_blocks;
  }
  return n;
}

std::uint64_t live_of_node(numa_pinned_host_tcache_resource const& mr, int node)
{
  for (auto const& n : mr.stats().nodes) {
    if (n.numa_node == node) { return live_blocks(n.stats); }
  }
  return 0;
}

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

TEST_CASE("numa tcache rejects bad configurations", "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(0));
  numa_pinned_host_tcache_config cfg;
  cfg.fallback_numa_node = real_node() + 7;  // not listed
  CHECK_THROWS_AS(numa_pinned_host_tcache_resource(upstream, cfg), std::invalid_argument);
  numa_pinned_host_tcache_config bad_tcache;
  bad_tcache.tcache.small_threshold = std::size_t{1} << 20;
  CHECK_THROWS_AS(numa_pinned_host_tcache_resource(upstream, bad_tcache), std::invalid_argument);
  // Defaults: the upstream's nodes and fallback.
  numa_pinned_host_tcache_resource mr(upstream);
  CHECK(mr.numa_nodes() == upstream.config().numa_nodes);
  CHECK(mr.config().fallback_numa_node == upstream.config().fallback_numa_node);
}

TEST_CASE("numa tcache pinned_threads resolves once per thread and re-resolves on refresh",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource mr(upstream,
                                      wrapper_config(numa_thread_policy::pinned_threads, 3));
  int const base = real_node();
  std::thread worker([&] {
    t_fake_node      = base + 2;
    int const before = g_resolver_calls.load();
    std::vector<void*> blocks;
    for (int i = 0; i < 1000; ++i) {
      blocks.push_back(mr.allocate_sync(256));
    }
    int const calls = g_resolver_calls.load() - before;
    if (calls != 1) {
      throw std::runtime_error("resolver called " + std::to_string(calls) + " times");
    }
    if (mr.current_node() != base + 2) { throw std::runtime_error("wrong node"); }
    if (live_of_node(mr, base + 2) != 1000) { throw std::runtime_error("blocks not on node 2"); }
    // The thread "migrates": the cached node stays until refreshed.
    t_fake_node = base + 1;
    void* p     = mr.allocate_sync(256);
    blocks.push_back(p);
    if (live_of_node(mr, base + 1) != 0) {
      throw std::runtime_error("re-resolved without refresh");
    }
    if (mr.refresh_thread_node() != base + 1) { throw std::runtime_error("refresh did not move"); }
    blocks.push_back(mr.allocate_sync(256));
    if (live_of_node(mr, base + 1) != 1) { throw std::runtime_error("refresh not applied"); }
    // Unknown and -1 nodes go to the fallback (the upstream's: the real node).
    for (int const unknown : {base + 40, -1}) {
      t_fake_node = unknown;
      (void)mr.refresh_thread_node();
      if (mr.current_node() != base) { throw std::runtime_error("no fallback"); }
    }
    for (void* q : blocks) {
      mr.deallocate_sync(q, 256);
    }
  });
  worker.join();
  CHECK(live_blocks(mr.stats().total) == 0);
}

TEST_CASE("numa tcache migrating_threads follows the node on every call",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource mr(upstream,
                                      wrapper_config(numa_thread_policy::migrating_threads, 4));
  int const base = real_node();
  owned_stream stream;
  std::vector<std::pair<void*, int>> blocks;
  for (int i = 0; i < 400; ++i) {
    t_fake_node = base + i % 4;
    blocks.emplace_back(mr.allocate(stream.s, 512), t_fake_node);
  }
  for (int node = 0; node < 4; ++node) {
    CHECK(live_of_node(mr, base + node) == 100);
  }
  t_fake_node = base + 77;
  CHECK(mr.current_node() == base);  // unknown -> fallback
  for (auto const& [p, node] : blocks) {
    t_fake_node = node;
    mr.deallocate(stream.s, p, 512);
  }
  stream.sync();
  CHECK(live_blocks(mr.stats().total) == 0);
  t_fake_node = 0;
}

namespace {
// Test seam for the cpu->node table: CPU g_cpu_b is a second (virtual) node.
std::atomic<int> g_cpu_b{-1};
std::atomic<int> g_cpu_node_base{0};
int fake_cpu_node(int cpu) noexcept
{
  return g_cpu_node_base.load() + (cpu == g_cpu_b.load() ? 1 : 0);
}
}  // namespace

TEST_CASE("numa tcache migrating_threads routes through rseq and the cpu table to 2 nodes",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  if (cucascade::memory::rseq_current_cpu() < 0) { SKIP("rseq is not registered"); }
  cpu_set_t saved;
  REQUIRE(::sched_getaffinity(0, sizeof(saved), &saved) == 0);
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE && cpus.size() < 2; ++cpu) {
    if (CPU_ISSET(static_cast<std::size_t>(cpu), &saved)) { cpus.push_back(cpu); }
  }
  if (cpus.size() < 2) { SKIP("needs two usable CPUs"); }
  int const base = real_node();
  g_cpu_node_base.store(base);
  g_cpu_b.store(cpus[1]);
  pinned_host_mempool_resource upstream(upstream_config());
  auto cfg              = wrapper_config(numa_thread_policy::migrating_threads, 2, false);
  cfg.cpu_node_override = &fake_cpu_node;  // no resolver: the real rseq read and table lookup
  numa_pinned_host_tcache_resource mr(upstream, cfg);
  std::vector<void*> held;
  std::array<std::uint64_t, 2> expect{};
  for (int const cpu : {cpus[0], cpus[1], cpus[0], cpus[1]}) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(static_cast<std::size_t>(cpu), &one);
    REQUIRE(::sched_setaffinity(0, sizeof(one), &one) == 0);
    int const node = cpu == cpus[1] ? base + 1 : base;
    CHECK(mr.current_node() == node);
    for (int i = 0; i < 10; ++i) {
      held.push_back(mr.allocate_sync(256));
    }
    expect[static_cast<std::size_t>(node - base)] += 10;
    CHECK(live_of_node(mr, base) == expect[0]);
    CHECK(live_of_node(mr, base + 1) == expect[1]);
  }
  REQUIRE(::sched_setaffinity(0, sizeof(saved), &saved) == 0);
  for (void* p : held) {
    mr.deallocate_sync(p, 256);
  }
  CHECK(live_blocks(mr.stats().total) == 0);
  g_cpu_b.store(-1);
}

TEST_CASE("numa tcache two wrappers alternating on one thread stay routed in place",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource a(upstream,
                                     wrapper_config(numa_thread_policy::pinned_threads, 2));
  numa_pinned_host_tcache_resource b(upstream,
                                     wrapper_config(numa_thread_policy::pinned_threads, 2));
  numa_pinned_host_tcache_resource c(upstream,
                                     wrapper_config(numa_thread_policy::pinned_threads, 2));
  t_fake_node = real_node() + 1;
  auto step   = [](numa_pinned_host_tcache_resource& w) {
    void* p = w.allocate_sync(128);
    w.deallocate_sync(p, 128);
  };
  for (int i = 0; i < 100; ++i) {  // warm up
    step(a);
    step(b);
  }
  auto const a0    = a.stats().routing_slow_paths;
  auto const b0    = b.stats().routing_slow_paths;
  int const calls0 = g_resolver_calls.load();
  for (int i = 0; i < 10000; ++i) {
    step(a);
    step(b);
  }
  CHECK(a.stats().routing_slow_paths == a0);  // no reinstall, no cache refresh
  CHECK(b.stats().routing_slow_paths == b0);
  CHECK(g_resolver_calls.load() == calls0);
  // Three round-robin: correct, but they keep evicting each other (documented).
  for (int i = 0; i < 100; ++i) {
    step(a);
    step(b);
    step(c);
  }
  CHECK(c.stats().routing_slow_paths > 0);
  CHECK(live_blocks(a.stats().total) + live_blocks(b.stats().total) +
          live_blocks(c.stats().total) ==
        0);
  t_fake_node = 0;
}

TEST_CASE("numa tcache validates node ids and cleans up when an instance fails",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  {
    pinned_host_mempool_resource upstream(upstream_config(0));
    for (std::vector<int> const& nodes : {std::vector<int>{-5}, std::vector<int>{5000}}) {
      numa_pinned_host_tcache_config cfg;
      cfg.numa_nodes = nodes;
      CHECK_THROWS_AS(numa_pinned_host_tcache_resource(upstream, cfg), std::invalid_argument);
    }
  }
  // Three nodes, 3 superblocks of 4 MiB each up front (36 MiB), a 16 MiB
  // pool: a later instance cannot pin its superblocks.
  pinned_host_mempool_config ucfg = upstream_config(0);
  ucfg.max_pool_size              = 16 * mib;
  pinned_host_mempool_resource upstream(ucfg);
  auto used = [&] {
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    return upstream.stats().front().used_bytes;
  };
  auto const baseline            = used();
  auto cfg                       = wrapper_config(numa_thread_policy::pinned_threads, 3);
  cfg.tcache.initial_superblocks = 3;
  CHECK_THROWS_AS(numa_pinned_host_tcache_resource(upstream, cfg),
                  cucascade::memory::pinned_host_pool_exhausted);
  CHECK(used() == baseline);  // the instances built before it were torn down
  cfg.tcache.initial_superblocks = 1;
  numa_pinned_host_tcache_resource fresh(upstream, cfg);
  void* p = fresh.allocate_sync(1024);
  fresh.deallocate_sync(p, 1024);
}

TEST_CASE("numa tcache wrapper destruction races with exiting threads",
          "[numa_pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  int const base = real_node();
  std::atomic<bool> failed{false};
  for (int round = 0; round < 60; ++round) {
    auto mr = std::make_unique<numa_pinned_host_tcache_resource>(
      upstream, wrapper_config(numa_thread_policy::migrating_threads, 3));
    std::atomic<int> done_using{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < 8; ++t) {
      pool.emplace_back([&, t] {
        try {
          owned_stream s;
          std::vector<void*> blocks;
          t_fake_node = base + t % 3;  // allocate on node t, free on node t + 1
          for (int i = 0; i < 40; ++i) {
            blocks.push_back(i % 2 == 0 ? mr->allocate_sync(256) : mr->allocate(s.s, 256));
          }
          t_fake_node = base + (t + 1) % 3;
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
        std::this_thread::sleep_for(std::chrono::microseconds{(t * 37 + round * 11) % 300});
      });
    }
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (done_using.load() != 8 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(done_using.load() == 8);
    mr.reset();  // quiesce all, destroy all: races with the threads' exits
    for (auto& th : pool) {
      th.join();
    }
  }
  CHECK_FALSE(failed.load());
}

TEST_CASE("numa tcache migrating_threads reads the CPU from rseq", "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  if (cucascade::memory::rseq_current_cpu() < 0) {
    SKIP("rseq is not registered for this thread (glibc < 2.35 or disabled)");
  }
  cpu_set_t saved;
  REQUIRE(::sched_getaffinity(0, sizeof(saved), &saved) == 0);
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE && cpus.size() < 2; ++cpu) {
    if (CPU_ISSET(static_cast<std::size_t>(cpu), &saved)) { cpus.push_back(cpu); }
  }
  if (cpus.size() < 2) { SKIP("needs two usable CPUs"); }
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource mr(
    upstream, wrapper_config(numa_thread_policy::migrating_threads, 1, false));
  for (int const cpu : {cpus[0], cpus[1], cpus[0]}) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(static_cast<std::size_t>(cpu), &one);
    REQUIRE(::sched_setaffinity(0, sizeof(one), &one) == 0);
    CHECK(cucascade::memory::rseq_current_cpu() == cpu);
    CHECK(::sched_getcpu() == cpu);
    int const expect = cucascade::memory::numa_node_of_cpu(cpu);
    CHECK(mr.current_node() == (expect < 0 ? real_node() : expect));
    void* p = mr.allocate_sync(128);
    mr.deallocate_sync(p, 128);
  }
  REQUIRE(::sched_setaffinity(0, sizeof(saved), &saved) == 0);
}

TEST_CASE("numa tcache routes by the real node of pinned threads",
          "[numa_pinned_host_tcache][numa]")
{
  REQUIRE_HOST_NUMA_POOLS();
  int n_nodes = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    n_nodes = std::max(n_nodes, cucascade::memory::numa_node_of_cpu(cpu) + 1);
  }
  if (n_nodes < 2) { CUCASCADE_SKIP_MISSING_HARDWARE("needs at least two NUMA nodes"); }
  pinned_host_mempool_config ucfg;
  for (int node = 0; node < n_nodes; ++node) {
    ucfg.numa_nodes.push_back(node);
  }
  ucfg.initial_pool_size = 0;
  pinned_host_mempool_resource upstream(ucfg);
  for (auto const policy :
       {numa_thread_policy::pinned_threads, numa_thread_policy::migrating_threads}) {
    numa_pinned_host_tcache_config cfg;
    cfg.policy = policy;
    numa_pinned_host_tcache_resource mr(upstream, cfg);
    for (int node = 0; node < n_nodes; ++node) {
      std::thread worker([&] {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
          if (cucascade::memory::numa_node_of_cpu(cpu) == node) {
            CPU_SET(static_cast<std::size_t>(cpu), &mask);
          }
        }
        if (::sched_setaffinity(0, sizeof(mask), &mask) != 0) { return; }
        (void)mr.refresh_thread_node();
        if (mr.current_node() != node) { throw std::runtime_error("wrong node"); }
        void* p = mr.allocate_sync(4096);
        if (live_of_node(mr, node) != 1) { throw std::runtime_error("not on its node"); }
        mr.deallocate_sync(p, 4096);
      });
      worker.join();
    }
  }
}

TEST_CASE("numa tcache frees on another node return blocks to their node",
          "[numa_pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource mr(upstream,
                                      wrapper_config(numa_thread_policy::pinned_threads, 2));
  int const base              = real_node();
  constexpr std::size_t bytes = 1024;
  std::vector<void*> blocks;
  std::thread producer([&] {
    t_fake_node = base;
    for (int i = 0; i < 3000; ++i) {
      blocks.push_back(mr.allocate_sync(bytes));
    }
  });
  producer.join();
  auto const reserved0 = mr.stats().nodes[0].stats.reserved_bytes;
  CHECK(live_of_node(mr, base) == 3000);
  std::thread consumer([&] {
    t_fake_node = base + 1;  // frees through node 1's instance
    owned_stream s;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (i % 2 == 0) {
        mr.deallocate_sync(blocks[i], bytes);
      } else {
        mr.deallocate(s.s, blocks[i], bytes);
      }
    }
    s.sync();
  });
  consumer.join();
  mr.trim();  // leaves this thread without heaps: the producer's stay adoptable
  auto const s = mr.stats();
  CHECK(live_blocks(s.total) == 0);          // exact across nodes
  CHECK(s.nodes[1].stats.remote_frees > 0);  // flushed into node 0's spans
  // Node 0 reuses them instead of growing.
  blocks.clear();
  std::thread again([&] {
    t_fake_node = base;
    for (int i = 0; i < 2500; ++i) {
      blocks.push_back(mr.allocate_sync(bytes));
    }
    for (void* p : blocks) {
      mr.deallocate_sync(p, bytes);
    }
  });
  again.join();
  CHECK(mr.stats().nodes[0].stats.reserved_bytes == reserved0);
  CHECK(live_blocks(mr.stats().total) == 0);
}

TEST_CASE("numa tcache blocks are unique under multi-thread stress over virtual nodes",
          "[numa_pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(64 * mib));
  auto const stream_policy =
    GENERATE(tcache_stream_policy::same_stream_reuse, tcache_stream_policy::event_per_free);
  auto const policy =
    GENERATE(numa_thread_policy::pinned_threads, numa_thread_policy::migrating_threads);
  auto cfg                 = wrapper_config(policy, 4);
  cfg.tcache.stream_policy = stream_policy;
  numa_pinned_host_tcache_resource mr(upstream, cfg);
  int const base = real_node();
  struct block {
    void* p;
    std::size_t bytes;
    unsigned char seed;
    bool sync;
  };
  std::mutex handoff_mutex;
  std::deque<block> handoff;
  std::atomic<bool> corrupt{false};
  live_registry registry;
  auto free_block = [&](block const& b, cudaStream_t s) {
    registry.remove(b.p);
    std::size_t const n = std::min<std::size_t>(b.bytes, 128);
    if (!holds(b.p, n, b.seed)) { corrupt.store(true); }
    if (b.sync) {
      mr.deallocate_sync(b.p, b.bytes);
    } else {
      mr.deallocate(s, b.p, b.bytes);
    }
  };
  run_threads(8, [&](int t) {
    t_fake_node = base + t % 4;
    owned_stream stream;
    std::mt19937 rng(static_cast<unsigned>(t * 104729 + 7));
    std::vector<block> live;
    for (int i = 0; i < 4000; ++i) {
      if (i % 500 == 499) {
        // Migrate: pinned threads re-resolve explicitly, migrating ones follow.
        t_fake_node = base + static_cast<int>(rng() % 5);  // 4 = unknown -> fallback
        if (policy == numa_thread_policy::pinned_threads) { (void)mr.refresh_thread_node(); }
      }
      if (live.size() < 32 && rng() % 2 == 0) {
        std::size_t const n = 1 + rng() % 8192;
        bool const sync     = (rng() & 1) != 0;
        void* p             = sync ? mr.allocate_sync(n) : mr.allocate(stream.s, n);
        registry.add(p, n);
        if (!sync) { stream.sync(); }
        auto const seed = static_cast<unsigned char>(rng());
        fill(p, std::min<std::size_t>(n, 128), seed);
        live.push_back({p, n, seed, sync});
      } else if (!live.empty()) {
        std::size_t const k = rng() % live.size();
        block const b       = live[k];
        live[k]             = live.back();
        live.pop_back();
        if (rng() % 3 == 0) {
          std::lock_guard<std::mutex> lock(handoff_mutex);
          handoff.push_back(b);
        } else {
          free_block(b, stream.s);
        }
      }
      std::optional<block> remote;
      {
        std::lock_guard<std::mutex> lock(handoff_mutex);
        if (!handoff.empty() && i % 4 == 0) {
          remote = handoff.front();
          handoff.pop_front();
        }
      }
      if (remote) { free_block(*remote, stream.s); }
    }
    for (auto const& b : live) {
      free_block(b, stream.s);
    }
  });
  owned_stream last;
  for (auto const& b : handoff) {
    free_block(b, last.s);
  }
  last.sync();
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK_FALSE(corrupt.load());
  CHECK(registry.ok());
  auto const s = mr.stats();
  CHECK(live_blocks(s.total) == 0);
  CHECK(s.total.quarantined_blocks == 0);
}

TEST_CASE("numa tcache wrapper lifetime vs threads, and two wrappers at once",
          "[numa_pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  int const base = real_node();

  SECTION("destroyed while a thread that used it lives; the thread exits after")
  {
    auto mr = std::make_unique<numa_pinned_host_tcache_resource>(
      upstream, wrapper_config(numa_thread_policy::pinned_threads, 2));
    std::atomic<int> phase{0};
    std::atomic<bool> ok{true};
    std::thread user([&] {
      t_fake_node = base + 1;
      owned_stream s;
      void* a = mr->allocate(s.s, 256);
      void* b = mr->allocate_sync(4096);
      mr->deallocate(s.s, a, 256);
      mr->deallocate_sync(b, 4096);
      s.sync();
      phase.store(1);
      phase.notify_all();
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
      while (phase.load() != 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      // A new wrapper (maybe at the same address) is routed afresh.
      numa_pinned_host_tcache_resource second(
        upstream, wrapper_config(numa_thread_policy::pinned_threads, 2));
      void* c = second.allocate_sync(256);
      if (live_of_node(second, base + 1) != 1) { ok.store(false); }
      second.deallocate_sync(c, 256);
    });
    while (phase.load() != 1) {
      phase.wait(0);
    }
    mr.reset();
    phase.store(2);
    user.join();
    CHECK(ok.load());
  }
  SECTION("two wrappers used alternately by one thread, and a third")
  {
    numa_pinned_host_tcache_resource a(upstream,
                                       wrapper_config(numa_thread_policy::pinned_threads, 2));
    numa_pinned_host_tcache_resource b(upstream,
                                       wrapper_config(numa_thread_policy::pinned_threads, 2));
    numa_pinned_host_tcache_resource c(upstream,
                                       wrapper_config(numa_thread_policy::pinned_threads, 2));
    t_fake_node     = base + 1;
    int const calls = g_resolver_calls.load();
    for (int i = 0; i < 1000; ++i) {
      void* p = a.allocate_sync(128);
      void* q = b.allocate_sync(128);
      a.deallocate_sync(p, 128);
      b.deallocate_sync(q, 128);
    }
    CHECK(g_resolver_calls.load() - calls == 2);  // both stay routed
    void* r = c.allocate_sync(128);               // evicts the least recent
    c.deallocate_sync(r, 128);
    void* p = a.allocate_sync(128);
    a.deallocate_sync(p, 128);
    CHECK(live_of_node(a, base + 1) == 0);
    CHECK(live_blocks(a.stats().total) == 0);
    CHECK(live_blocks(b.stats().total) == 0);
    t_fake_node = 0;
  }
}

TEST_CASE("numa tcache steady state makes no CUDA call and takes no slow path",
          "[numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  auto const policy =
    GENERATE(numa_thread_policy::pinned_threads, numa_thread_policy::migrating_threads);
  numa_pinned_host_tcache_resource mr(upstream, wrapper_config(policy, 2, false));
  owned_stream s;
  std::array<void*, 4> ring{};
  auto loop = [&](int n) {
    for (int i = 0; i < n; ++i) {
      auto& slot = ring[static_cast<std::size_t>(i) % ring.size()];
      if (slot != nullptr) {
        if (i % 2 == 0) {
          mr.deallocate_sync(slot, 700);
        } else {
          mr.deallocate(s.s, slot, 700);
        }
      }
      slot = (i % 2 == 0) ? mr.allocate_sync(700) : mr.allocate(s.s, 700);
    }
  };
  loop(2000);
  auto const before_all = mr.stats();
  auto const before     = before_all.total;
  loop(100000);
  auto const after_all = mr.stats();
  auto const after     = after_all.total;
  // The wrapper stays on its own fast path (thread-local cache used, never refreshed).
  CHECK(after_all.routing_slow_paths == before_all.routing_slow_paths);
  CHECK(after.allocate_slow_paths == before.allocate_slow_paths);
  CHECK(after.driver_calls == before.driver_calls);
  CHECK(after.refills == before.refills);
  CHECK(after.flushes == before.flushes);
  CHECK(after.rebinds == before.rebinds);
  CHECK(after.shared_heap_frees == before.shared_heap_frees);
  for (std::size_t i = 0; i < ring.size(); ++i) {
    if (ring[i] != nullptr) { mr.deallocate(s.s, ring[i], 700); }
  }
  s.sync();
}

TEST_CASE("numa tcache frees do not allocate", "[numa_pinned_host_tcache][threading]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config());
  numa_pinned_host_tcache_resource mr(upstream,
                                      wrapper_config(numa_thread_policy::migrating_threads, 3));
  int const base = real_node();
  owned_stream s;
  auto take = [&](std::size_t n) {
    std::vector<void*> blocks;
    for (std::size_t i = 0; i < n; ++i) {
      t_fake_node = base + static_cast<int>(i % 3);
      blocks.push_back(mr.allocate_sync(1024));
    }
    return blocks;
  };
  auto free_all = [&](std::vector<void*> const& blocks) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      t_fake_node = base + static_cast<int>((i + 1) % 3);  // cross-node frees
      if (i % 2 == 0) {
        mr.deallocate_sync(blocks[i], 1024);
      } else {
        mr.deallocate(s.s, blocks[i], 1024);
      }
    }
  };
  for (int round = 0; round < 3; ++round) {  // warm up every node's heap and pools
    free_all(take(600));
    s.sync();
    mr.trim();
  }
  auto blocks      = take(600);
  std::size_t made = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    free_all(blocks);
    made = counter.count();
  }
  CHECK(made == 0);
  // A thread whose first calls are frees, on every node.
  auto handed = take(30);
  std::atomic<std::size_t> worker_made{~std::size_t{0}};
  std::thread worker([&] {
    cucascade::test::scoped_allocation_counter counter;
    for (std::size_t i = 0; i < handed.size(); ++i) {
      t_fake_node = base + static_cast<int>(i % 3);
      mr.deallocate_sync(handed[i], 1024);
    }
    worker_made.store(counter.count());
  });
  worker.join();
  CHECK(worker_made.load() == 0);
  s.sync();
  t_fake_node = 0;
}

// ---------------------------------------------------------------------------
// Microbenchmark: `cucascade_tests "[.benchmark][numa_pinned_host_tcache]"`.
// ---------------------------------------------------------------------------

namespace {

std::vector<std::size_t> cpus_fastest_first()
{
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return {}; }
  std::vector<std::pair<long, std::size_t>> by_speed;
  for (std::size_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed)) { continue; }
    long khz = 0;
    auto const path =
      "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
    if (std::FILE* f = std::fopen(path.c_str(), "r"); f != nullptr) {
      if (std::fscanf(f, "%ld", &khz) != 1) { khz = 0; }
      std::fclose(f);
    }
    by_speed.emplace_back(-khz, cpu);
  }
  std::stable_sort(by_speed.begin(), by_speed.end(), [](auto const& x, auto const& y) {
    return x.first < y.first;
  });
  std::vector<std::size_t> out;
  for (auto const& e : by_speed) {
    out.push_back(e.second);
  }
  return out;
}

template <typename Resource>
double numa_bench(Resource& mr, std::size_t bytes, int n_threads, bool sync)
{
  // A calibrated warm-up (>= 50 ms), then 5 repetitions of >= 100 ms started
  // together; per thread the median repetition, then the median thread.
  using clock            = std::chrono::steady_clock;
  static auto const cpus = cpus_fastest_first();
  constexpr int reps     = 5;
  std::barrier<> phase(n_threads + 1);
  std::vector<std::vector<double>> per(static_cast<std::size_t>(n_threads));
  {
    std::vector<std::jthread> threads;
    for (int t = 0; t < n_threads; ++t) {
      threads.emplace_back([&, t] {
        if (!cpus.empty()) {
          cpu_set_t one;
          CPU_ZERO(&one);
          CPU_SET(cpus[static_cast<std::size_t>(t) % cpus.size()], &one);
          (void)::sched_setaffinity(0, sizeof(one), &one);
        }
        cudaStream_t s = nullptr;
        (void)cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        auto body = [&](std::size_t n) {
          for (std::size_t i = 0; i < n; ++i) {
            if (sync) {
              void* p = mr.allocate_sync(bytes);
              mr.deallocate_sync(p, bytes);
            } else {
              void* p = mr.allocate(::cuda::stream_ref{s}, bytes);
              mr.deallocate(::cuda::stream_ref{s}, p, bytes);
            }
          }
        };
        std::size_t done = 0;
        auto const start = clock::now();
        auto elapsed     = clock::duration{};
        while ((elapsed = clock::now() - start) < std::chrono::milliseconds{50}) {
          body(256);
          done += 256;
        }
        double const ns_each =
          std::chrono::duration<double, std::nano>(elapsed).count() / static_cast<double>(done);
        std::size_t const n = std::max<std::size_t>(256, static_cast<std::size_t>(1e8 / ns_each));
        phase.arrive_and_wait();
        for (int rep = 0; rep < reps; ++rep) {
          phase.arrive_and_wait();
          auto const t0 = clock::now();
          body(n);
          per[static_cast<std::size_t>(t)].push_back(
            std::chrono::duration<double, std::nano>(clock::now() - t0).count() /
            static_cast<double>(n));
        }
        phase.arrive_and_wait();
        (void)cudaStreamSynchronize(s);
        (void)cudaStreamDestroy(s);
      });
    }
    phase.arrive_and_wait();
    for (int rep = 0; rep < reps; ++rep) {
      phase.arrive_and_wait();
    }
    phase.arrive_and_wait();
  }
  std::vector<double> medians;
  for (auto& v : per) {
    std::sort(v.begin(), v.end());
    medians.push_back(v[v.size() / 2]);
  }
  std::sort(medians.begin(), medians.end());
  return medians[medians.size() / 2];
}

}  // namespace

TEST_CASE("numa pinned host tcache dispatch overhead", "[.benchmark][numa_pinned_host_tcache]")
{
  REQUIRE_HOST_NUMA_POOLS();
  pinned_host_mempool_resource upstream(upstream_config(256 * mib));
  pinned_host_tcache_config tcfg;
  tcfg.initial_superblocks = 4;
  pinned_host_tcache_resource direct(upstream, real_node(), tcfg);
  auto make = [&](numa_thread_policy policy, bool rseq) {
    numa_pinned_host_tcache_config cfg;
    cfg.policy   = policy;
    cfg.use_rseq = rseq;
    cfg.tcache   = tcfg;
    return std::make_unique<numa_pinned_host_tcache_resource>(upstream, cfg);
  };
  auto pinned   = make(numa_thread_policy::pinned_threads, true);
  auto rseq     = make(numa_thread_policy::migrating_threads, true);
  auto fallback = make(numa_thread_policy::migrating_threads, false);
  std::printf("rseq usable: %s\n", cucascade::memory::rseq_current_cpu() >= 0 ? "yes" : "no");
  std::printf("%6s %3s %6s | %8s | %8s %6s | %8s %6s | %8s %6s | %8s\n",
              "bytes",
              "thr",
              "api",
              "direct",
              "pinned",
              "+ns",
              "rseq",
              "+ns",
              "cached",
              "+ns",
              "mempool");
  for (std::size_t const bytes : {std::size_t{64}, std::size_t{1024}}) {
    for (int const threads : {1, 8, 20}) {
      for (bool const sync : {true, false}) {
        double const d = numa_bench(direct, bytes, threads, sync);
        double const p = numa_bench(*pinned, bytes, threads, sync);
        double const r = numa_bench(*rseq, bytes, threads, sync);
        double const f = numa_bench(*fallback, bytes, threads, sync);
        double const m = numa_bench(upstream, bytes, threads, sync);
        std::printf("%6zu %3d %6s | %8.2f | %8.2f %+6.2f | %8.2f %+6.2f | %8.2f %+6.2f | %8.0f\n",
                    bytes,
                    threads,
                    sync ? "sync" : "stream",
                    d,
                    p,
                    p - d,
                    r,
                    r - d,
                    f,
                    f - d,
                    m);
        std::fflush(stdout);
      }
    }
  }
  SUCCEED();
}
