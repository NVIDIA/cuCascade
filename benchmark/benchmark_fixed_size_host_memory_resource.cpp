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

/**
 * @file
 * Benchmarks of cucascade::memory::fixed_size_host_memory_resource through its
 * public API only, so the same source measures the class before and after its
 * internals change. Additive API (release_free_slabs, a stats struct) is
 * feature-detected and reported as "n/a" where it does not exist.
 *
 * Sections (--section=<comma list of throughput, growth, sparsity, captest>|all|context):
 * - throughput: allocate/return pairs, a random live set, producer/consumer
 *   returns of raw blocks, and the same under reservations, over thread counts
 *   and blocks per call (Google Benchmark, one benchmark per cell);
 * - growth: threads allocating while the resource grows; every call is timed
 *   and matched against the upstream allocations of other threads;
 * - sparsity: seeded fill / free / churn traces with slab occupancy at
 *   checkpoints;
 * - captest: which exception type reaches the caller when the adaptor's byte
 *   cap or the upstream pool's own limit binds.
 *
 * Memory safety: every upstream is wrapped in a byte-capped recording adaptor
 * (budget plus one slab), the budget defaults to 2 GiB, is refused above 8 GiB
 * or above a quarter of MemAvailable, and only one resource exists at a time.
 * The runner is scripts/run_fixed_size_benchmarks.py.
 */

#include "allocator_benchmark_harness.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>
#include <cxxabi.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::benchmark_harness;
using cucascade::memory::fixed_multiple_blocks_allocation;
using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::memory::host_memory_space_config;
using cucascade::memory::memory_space;
using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;
using cucascade::memory::reservation;

constexpr std::size_t KiB          = std::size_t{1} << 10;
constexpr std::size_t MiB          = std::size_t{1} << 20;
constexpr std::size_t GiB          = std::size_t{1} << 30;
constexpr std::size_t max_reps     = 32;
constexpr std::size_t max_alloc    = 64;  ///< Largest allocation of the random workloads, in blocks
constexpr double nan_v             = std::numeric_limits<double>::quiet_NaN();
constexpr double hard_max_budget   = 8.0;       ///< GiB; refused above, whatever the flag says
constexpr std::size_t pool_chunk   = 32 * MiB;  ///< Growth step of a CUDA memory pool (observed)
constexpr std::uint64_t slow_us    = 20;  ///< Growth section: calls at least this long are kept
constexpr std::uint64_t long_event = 50;  ///< Growth section: upstream allocations >= this (us)

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct geometry {
  char const* name;
  std::size_t block_bytes;
  std::size_t blocks_per_slab;
  [[nodiscard]] std::size_t slab_bytes() const { return block_bytes * blocks_per_slab; }
};

/// "small": many slabs for little memory. "prod": the production defaults.
constexpr geometry geom_small{"small", 64 * KiB, 16};
constexpr geometry geom_prod{"prod", MiB, 128};

struct options {
  std::string section{"all"};
  bool quick{false};
  bool full_matrix{false};
  std::vector<unsigned> threads{1, 2, 4, 8, 16, 20};
  std::vector<unsigned> sparsity_threads{1, 8};
  std::vector<std::string> upstreams{"U1", "U2"};
  std::vector<std::string> geometries{"small", "prod"};
  double budget_gib{2.0};
  double window_ms{200};
  double warmup_ms{50};
  double latency_ms{100};
  double latency_cap_ms{1000};
  std::uint64_t min_samples{10000};
  std::uint64_t min_steps{32};
  unsigned reps{5};
  std::uint64_t seed{0x5EED2026ULL};
  std::size_t validate_allocs{8};
  std::size_t mix_slots{16};
  std::size_t ring_capacity{1024};  ///< Producer/consumer ring, in blocks (upper bound)
  std::size_t contig_steps{2000};
  unsigned growth_ramps{3};
  double fill_fraction{0.75};
  std::size_t churn_factor{20};
  std::string json_out;
};

options g_opt;
std::size_t g_budget_bytes = 0;
double g_mem_available     = nan_v;  ///< MemAvailable at start, bytes

/// Largest bytes any recording adaptor held at once, and what a CUDA pool
/// upstream reserved at most, over the whole process.
std::atomic<std::size_t> g_peak_held{0};
std::atomic<std::size_t> g_peak_pool_reserved{0};
std::atomic<std::uint64_t> g_total_upstream_bytes{0};
std::atomic<std::uint64_t> g_cap_hits{0};

void raise_max(std::atomic<std::size_t>& a, std::size_t v) noexcept
{
  std::size_t cur = a.load(std::memory_order_relaxed);
  while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

bool starts_with(std::string const& s, char const* prefix) { return s.rfind(prefix, 0) == 0; }

std::vector<std::string> split_list(std::string const& s)
{
  std::vector<std::string> out;
  std::size_t pos = 0;
  while (pos <= s.size()) {
    std::size_t const comma = s.find(',', pos);
    std::string const item =
      s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!item.empty()) { out.push_back(item); }
    if (comma == std::string::npos) { break; }
    pos = comma + 1;
  }
  return out;
}

std::vector<unsigned> parse_unsigned_list(std::string const& s)
{
  std::vector<unsigned> out;
  for (auto const& item : split_list(s)) {
    out.push_back(static_cast<unsigned>(std::stoul(item)));
  }
  return out;
}

/// Removes this program's options from argv (the rest goes to Google Benchmark).
void parse_options(int& argc, char** argv)
{
  for (int i = 1; i < argc; ++i) {
    if (std::string{argv[i]} == "--quick") {
      g_opt.quick          = true;
      g_opt.threads        = {1, 8, 20};
      g_opt.window_ms      = 50;
      g_opt.warmup_ms      = 20;
      g_opt.latency_ms     = 20;
      g_opt.latency_cap_ms = 60;
      g_opt.min_samples    = 2000;
      g_opt.min_steps      = 8;
      g_opt.reps           = 3;
      g_opt.growth_ramps   = 1;
      g_opt.churn_factor   = 5;
      g_opt.contig_steps   = 500;
    }
  }
  int out = 1;
  for (int i = 1; i < argc; ++i) {
    std::string const a = argv[i];
    auto value          = [&](char const* p) { return a.substr(std::strlen(p)); };
    bool mine           = true;
    if (a == "--quick") {
    } else if (starts_with(a, "--section=")) {
      g_opt.section = value("--section=");
    } else if (starts_with(a, "--matrix=")) {
      g_opt.full_matrix = value("--matrix=") == "full";
    } else if (starts_with(a, "--threads=")) {
      g_opt.threads = parse_unsigned_list(value("--threads="));
    } else if (starts_with(a, "--sparsity-threads=")) {
      g_opt.sparsity_threads = parse_unsigned_list(value("--sparsity-threads="));
    } else if (starts_with(a, "--upstreams=")) {
      g_opt.upstreams = split_list(value("--upstreams="));
    } else if (starts_with(a, "--geometries=")) {
      g_opt.geometries = split_list(value("--geometries="));
    } else if (starts_with(a, "--budget-gib=")) {
      g_opt.budget_gib = std::stod(value("--budget-gib="));
    } else if (starts_with(a, "--window-ms=")) {
      g_opt.window_ms = std::stod(value("--window-ms="));
    } else if (starts_with(a, "--warmup-ms=")) {
      g_opt.warmup_ms = std::stod(value("--warmup-ms="));
    } else if (starts_with(a, "--latency-ms=")) {
      g_opt.latency_ms = std::stod(value("--latency-ms="));
    } else if (starts_with(a, "--latency-cap-ms=")) {
      g_opt.latency_cap_ms = std::stod(value("--latency-cap-ms="));
    } else if (starts_with(a, "--min-samples=")) {
      g_opt.min_samples = std::stoull(value("--min-samples="));
    } else if (starts_with(a, "--min-steps=")) {
      g_opt.min_steps = std::stoull(value("--min-steps="));
    } else if (starts_with(a, "--reps=")) {
      g_opt.reps = static_cast<unsigned>(std::stoul(value("--reps=")));
    } else if (starts_with(a, "--seed=")) {
      g_opt.seed = std::stoull(value("--seed="), nullptr, 0);
    } else if (starts_with(a, "--contig-steps=")) {
      g_opt.contig_steps = static_cast<std::size_t>(std::stoull(value("--contig-steps=")));
    } else if (starts_with(a, "--growth-ramps=")) {
      g_opt.growth_ramps = static_cast<unsigned>(std::stoul(value("--growth-ramps=")));
    } else if (starts_with(a, "--churn-factor=")) {
      g_opt.churn_factor = static_cast<std::size_t>(std::stoull(value("--churn-factor=")));
    } else if (starts_with(a, "--json-out=")) {
      g_opt.json_out = value("--json-out=");
    } else {
      mine = false;
    }
    if (!mine) { argv[out++] = argv[i]; }
  }
  argc = out;
  if (g_opt.reps == 0 || g_opt.reps > max_reps) {
    throw std::invalid_argument("--reps must be in [1, 32]");
  }
  if (g_opt.growth_ramps == 0) { throw std::invalid_argument("--growth-ramps must be >= 1"); }
}

geometry find_geometry(std::string const& name)
{
  if (name == "small") { return geom_small; }
  if (name == "prod") { return geom_prod; }
  throw std::invalid_argument("unknown geometry " + name + " (small, prod)");
}

// ---------------------------------------------------------------------------
// Machine safety
// ---------------------------------------------------------------------------

/// A "<key>   <n> kB" line of /proc/meminfo, in bytes (NaN if absent).
double meminfo_bytes(char const* key)
{
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (f == nullptr) { return nan_v; }
  char line[256];
  double v = nan_v;
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::strncmp(line, key, std::strlen(key)) == 0) {
      unsigned long long kb = 0;
      if (std::sscanf(line + std::strlen(key), "%llu", &kb) == 1) {
        v = static_cast<double>(kb) * 1024.0;
      }
      break;
    }
  }
  std::fclose(f);
  return v;
}

/// Applies the budget rules; returns an error message, or empty when the run
/// may start.
std::string check_budget()
{
  g_mem_available = meminfo_bytes("MemAvailable:");
  char buf[256];
  if (!(g_opt.budget_gib > 0.0)) { return "--budget-gib must be positive"; }
  if (g_opt.budget_gib > hard_max_budget) {
    std::snprintf(buf,
                  sizeof(buf),
                  "--budget-gib=%.2f exceeds the hard maximum of %.0f GiB",
                  g_opt.budget_gib,
                  hard_max_budget);
    return buf;
  }
  double const budget = g_opt.budget_gib * static_cast<double>(GiB);
  if (std::isnan(g_mem_available)) { return "cannot read MemAvailable from /proc/meminfo"; }
  if (budget > g_mem_available / 4.0) {
    std::snprintf(buf,
                  sizeof(buf),
                  "budget %.2f GiB exceeds a quarter of MemAvailable (%.2f GiB available)",
                  g_opt.budget_gib,
                  g_mem_available / static_cast<double>(GiB));
    return buf;
  }
  g_budget_bytes = static_cast<std::size_t>(budget);
  return {};
}

/// Whole slabs that fit the budget, and the blocks in them.
std::size_t budget_slabs(geometry const& g) { return g_budget_bytes / g.slab_bytes(); }
std::size_t budget_blocks(geometry const& g) { return budget_slabs(g) * g.blocks_per_slab; }

std::string demangle(char const* name)
{
  int status       = 0;
  char* const text = abi::__cxa_demangle(name, nullptr, nullptr, &status);
  std::string out  = status == 0 && text != nullptr ? text : name;
  std::free(text);
  return out;
}

/// "<dynamic exception type>: <what()>", so that the report says which type
/// surfaced (the adaptor's own cap, the upstream's exhaustion, the resource's).
std::string describe_failure(std::exception const& e)
{
  return demangle(typeid(e).name()) + ": " + e.what();
}

// ---------------------------------------------------------------------------
// Byte-capped recording upstream adaptor
// ---------------------------------------------------------------------------

/// Thrown by the recording adaptor itself when an upstream allocation would
/// exceed the benchmark's byte cap. Exceptions of the wrapped upstream pass
/// through unchanged.
class budget_cap_exceeded : public std::bad_alloc {
 public:
  explicit budget_cap_exceeded(std::string message) : _message(std::move(message)) {}
  [[nodiscard]] char const* what() const noexcept override { return _message.c_str(); }

 private:
  std::string _message;
};

struct upstream_event {
  std::uint64_t t0;
  std::uint64_t t1;
  std::uintptr_t base;
  std::size_t bytes;
  int worker;  ///< Worker thread that made the call (-1: not a worker)
  bool is_alloc;
};

struct slab_range {
  std::uintptr_t base;
  std::size_t bytes;
};

struct recorder_state {
  std::function<void*(::cuda::stream_ref, std::size_t, std::size_t)> up_alloc;
  std::function<void(::cuda::stream_ref, void*, std::size_t, std::size_t)> up_free;
  std::size_t cap{0};
  std::atomic<std::size_t> held{0};
  std::atomic<std::size_t> peak{0};
  std::atomic<int> in_progress{0};  ///< Upstream allocations running now
  std::atomic<std::uint64_t> allocs{0};
  std::atomic<std::uint64_t> frees{0};
  std::atomic<std::uint64_t> alloc_bytes{0};
  std::atomic<std::uint64_t> free_bytes{0};
  mutable std::mutex mutex;
  std::vector<upstream_event> events;  ///< Guarded by mutex
  std::vector<slab_range> slabs;       ///< Held now, sorted by base; guarded by mutex

  [[nodiscard]] std::vector<slab_range> snapshot_slabs() const
  {
    std::lock_guard<std::mutex> lock(mutex);
    return slabs;
  }
  [[nodiscard]] std::vector<upstream_event> snapshot_events() const
  {
    std::lock_guard<std::mutex> lock(mutex);
    return events;
  }
};

/// Records base, size, time and calling worker of every upstream allocation
/// and deallocation, and refuses to hold more than `cap` bytes. Copyable (a
/// handle to shared state), as cuda::mr::any_resource requires.
class recording_resource {
 public:
  explicit recording_resource(std::shared_ptr<recorder_state> state) : _s(std::move(state)) {}

  void* allocate(::cuda::stream_ref stream,
                 std::size_t bytes,
                 std::size_t alignment = alignof(std::max_align_t))
  {
    std::size_t const before = _s->held.fetch_add(bytes, std::memory_order_relaxed);
    if (before + bytes > _s->cap) {
      _s->held.fetch_sub(bytes, std::memory_order_relaxed);
      g_cap_hits.fetch_add(1, std::memory_order_relaxed);
      throw budget_cap_exceeded("benchmark upstream byte cap exceeded: holding " +
                                std::to_string(before) + " + " + std::to_string(bytes) + " > cap " +
                                std::to_string(_s->cap));
    }
    _s->in_progress.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t const t0 = tick();
    void* p                = nullptr;
    try {
      p = _s->up_alloc(stream, bytes, alignment);
    } catch (...) {  // the upstream's own exception type goes on unchanged
      _s->in_progress.fetch_sub(1, std::memory_order_relaxed);
      _s->held.fetch_sub(bytes, std::memory_order_relaxed);
      throw;
    }
    std::uint64_t const t1 = tick();
    _s->in_progress.fetch_sub(1, std::memory_order_relaxed);
    raise_max(_s->peak, before + bytes);
    raise_max(g_peak_held, before + bytes);
    _s->allocs.fetch_add(1, std::memory_order_relaxed);
    _s->alloc_bytes.fetch_add(bytes, std::memory_order_relaxed);
    g_total_upstream_bytes.fetch_add(bytes, std::memory_order_relaxed);
    auto const base = reinterpret_cast<std::uintptr_t>(p);
    try {
      std::lock_guard<std::mutex> lock(_s->mutex);
      _s->events.push_back({t0, t1, base, bytes, t_worker_index, true});
      auto const pos = std::lower_bound(
        _s->slabs.begin(), _s->slabs.end(), base, [](slab_range const& r, std::uintptr_t b) {
          return r.base < b;
        });
      _s->slabs.insert(pos, {base, bytes});
    } catch (...) {
      _s->up_free(stream, p, bytes, alignment);
      _s->held.fetch_sub(bytes, std::memory_order_relaxed);
      throw;
    }
    return p;
  }

  void deallocate(::cuda::stream_ref stream,
                  void* p,
                  std::size_t bytes,
                  std::size_t alignment = alignof(std::max_align_t)) noexcept
  {
    if (p == nullptr) { return; }
    std::uint64_t const t0 = tick();
    _s->up_free(stream, p, bytes, alignment);
    std::uint64_t const t1 = tick();
    _s->held.fetch_sub(bytes, std::memory_order_relaxed);
    _s->frees.fetch_add(1, std::memory_order_relaxed);
    _s->free_bytes.fetch_add(bytes, std::memory_order_relaxed);
    auto const base = reinterpret_cast<std::uintptr_t>(p);
    std::lock_guard<std::mutex> lock(_s->mutex);
    auto const pos = std::lower_bound(
      _s->slabs.begin(), _s->slabs.end(), base, [](slab_range const& r, std::uintptr_t b) {
        return r.base < b;
      });
    if (pos != _s->slabs.end() && pos->base == base) { _s->slabs.erase(pos); }
    // Room was reserved at construction; if it ran out the event is dropped.
    if (_s->events.size() < _s->events.capacity()) {
      _s->events.push_back({t0, t1, base, bytes, t_worker_index, false});
    }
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

  [[nodiscard]] bool operator==(recording_resource const& other) const noexcept
  {
    return _s == other._s;
  }
  friend void get_property(recording_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  std::shared_ptr<recorder_state> _s;
};

static_assert(::cuda::mr::resource_with<recording_resource, ::cuda::mr::device_accessible>);

int any_node() { return std::max(cucascade::memory::refresh_thread_numa_node(), 0); }

// ---------------------------------------------------------------------------
// The resource under test, built the way production builds it
// ---------------------------------------------------------------------------

/// One fixed_size_host_memory_resource inside a HOST memory_space, exactly as
/// memory_space's constructor builds it, over a capped recording upstream:
/// U1 = make_default_host_memory_resource (numa_region_pinned_host_memory_resource),
/// U2 = a pinned_host_mempool_resource (CUDA memory pool).
struct fs_env {
  geometry g{};
  std::string upstream;
  std::shared_ptr<recorder_state> rec;
  std::shared_ptr<pinned_host_mempool_resource> pool;  // U2 only
  std::unique_ptr<memory_space> space;
  fixed_size_host_memory_resource* mr{nullptr};
  std::size_t leaked_bytes{0};  ///< Still held from upstream after destruction (expected 0)

  fs_env()                         = default;
  fs_env(fs_env const&)            = delete;
  fs_env& operator=(fs_env const&) = delete;

  /// Destroys the resource (which returns its slabs upstream) and the upstream.
  void close() noexcept
  {
    mr = nullptr;
    space.reset();
    if (rec) { leaked_bytes = rec->held.load(); }
    if (pool) {
      try {
        for (auto const& s : pool->stats()) {
          raise_max(g_peak_pool_reserved, static_cast<std::size_t>(s.reserved_bytes_high));
        }
      } catch (...) {
      }
      pool.reset();
    }
  }
  ~fs_env() { close(); }
};

std::size_t upstream_cap(geometry const& g) { return g_budget_bytes + g.slab_bytes(); }

/// The cap given to a CUDA pool upstream: the adaptor's cap rounded up to the
/// pool's growth step, so the adaptor's cap is the one that binds.
std::size_t pool_cap(geometry const& g)
{
  return (upstream_cap(g) + pool_chunk - 1) / pool_chunk * pool_chunk;
}

/// @p adaptor_cap and @p pool_max lower the caps (never raise them); the cap
/// test uses them to make each limit bind on purpose.
std::unique_ptr<fs_env> make_env(std::string const& upstream,
                                 geometry const& g,
                                 std::size_t initial_slabs,
                                 std::size_t adaptor_cap = 0,
                                 std::size_t pool_max    = 0)
{
  auto env      = std::make_unique<fs_env>();
  env->g        = g;
  env->upstream = upstream;
  env->rec      = std::make_shared<recorder_state>();
  env->rec->cap = adaptor_cap != 0 ? std::min(adaptor_cap, upstream_cap(g)) : upstream_cap(g);
  // Room for every event up front, so that recording a deallocation (noexcept)
  // does not allocate.
  env->rec->events.reserve(4 * (budget_slabs(g) + 2) + 4096);
  env->rec->slabs.reserve(budget_slabs(g) + 2);
  int const node = any_node();
  if (upstream == "U1") {
    using host_resource =
      ::cuda::mr::any_resource<::cuda::mr::device_accessible, ::cuda::mr::host_accessible>;
    auto up = std::make_shared<host_resource>(
      cucascade::memory::make_default_host_memory_resource(node, g_budget_bytes, false));
    env->rec->up_alloc = [up](::cuda::stream_ref s, std::size_t bytes, std::size_t alignment) {
      return up->allocate(s, bytes, alignment);
    };
    env->rec->up_free = [up](::cuda::stream_ref s, void* p, std::size_t bytes, std::size_t al) {
      up->deallocate(s, p, bytes, al);
    };
  } else if (upstream == "U2") {
    pinned_host_mempool_config pc;
    pc.numa_nodes        = {node};
    pc.initial_pool_size = 0;
    pc.max_pool_size     = pool_max != 0 ? std::min(pool_max, pool_cap(g)) : pool_cap(g);
    env->pool            = std::make_shared<pinned_host_mempool_resource>(pc);
    auto pool            = env->pool;
    env->rec->up_alloc   = [pool](::cuda::stream_ref s, std::size_t bytes, std::size_t alignment) {
      return pool->allocate(s, bytes, alignment);
    };
    env->rec->up_free = [pool](::cuda::stream_ref s, void* p, std::size_t bytes, std::size_t al) {
      pool->deallocate(s, p, bytes, al);
    };
  } else {
    throw std::invalid_argument("unknown upstream " + upstream + " (U1, U2)");
  }

  host_memory_space_config cfg;
  cfg.numa_id                    = node;
  cfg.reservation_limit_fraction = 1.0;
  cfg.memory_capacity            = budget_blocks(g) * g.block_bytes;
  cfg.block_size                 = g.block_bytes;
  cfg.pool_size                  = g.blocks_per_slab;
  cfg.initial_number_pools       = std::min(initial_slabs, budget_slabs(g));
  cfg.initial_pool_threads       = 1;
  auto rec                       = env->rec;
  cfg.mr_factory_fn              = [rec](int, std::size_t) {
    return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{recording_resource{rec}};
  };
  env->space = std::make_unique<memory_space>(cfg);
  env->mr    = env->space->get_memory_resource_as<fixed_size_host_memory_resource>();
  if (env->mr == nullptr) {
    throw std::logic_error("HOST memory_space has no fixed-size resource");
  }
  if (env->mr->get_block_size() != g.block_bytes) {
    throw std::logic_error("unexpected block size " + std::to_string(env->mr->get_block_size()));
  }
  return env;
}

// ---------------------------------------------------------------------------
// Additive API, feature-detected (absent at the baseline: reported as n/a)
// ---------------------------------------------------------------------------

template <class R>
concept has_release_free_slabs = requires(R& r, std::size_t keep) {
  { r.release_free_slabs(keep) } -> std::convertible_to<std::size_t>;
};

/// Bytes an explicit release call returned upstream, or NaN where the
/// resource has no such call.
template <class R>
double explicit_release(R& r, std::size_t keep_free_bytes)
{
  if constexpr (has_release_free_slabs<R>) {
    return static_cast<double>(r.release_free_slabs(keep_free_bytes));
  } else {
    (void)r;
    (void)keep_free_bytes;
    return nan_v;
  }
}

struct no_stats {};

/// The resource's own slab statistics, whatever the member is called.
template <class R>
auto resource_stats(R const& r)
{
  if constexpr (requires { r.slab_stats(); }) {
    return r.slab_stats();
  } else if constexpr (requires { r.get_slab_stats(); }) {
    return r.get_slab_stats();
  } else if constexpr (requires { r.stats(); }) {
    return r.stats();
  } else {
    (void)r;
    return no_stats{};
  }
}

/// A scalar field of the stats struct as a double, NaN when there is no such field.
#define FS_STAT(obj, field)                                     \
  ([](auto const& x) -> double {                                \
    if constexpr (requires { static_cast<double>(x.field); }) { \
      return static_cast<double>(x.field);                      \
    } else {                                                    \
      (void)x;                                                  \
      return nan_v;                                             \
    }                                                           \
  }(obj))

double first_of(std::initializer_list<double> values)
{
  for (double const v : values) {
    if (!std::isnan(v)) { return v; }
  }
  return nan_v;
}

struct api_stats {
  double mapped_slabs{nan_v};
  double free_slabs{nan_v};
  double slabs_grown{nan_v};
  double slabs_released{nan_v};
  double bytes_held{nan_v};
};

template <class R>
api_stats read_api_stats(R const& r)
{
  auto const s = resource_stats(r);
  api_stats out;
  out.mapped_slabs   = first_of({FS_STAT(s, mapped_slabs), FS_STAT(s, slabs_mapped)});
  out.free_slabs     = first_of({FS_STAT(s, fully_free_slabs), FS_STAT(s, free_slabs)});
  out.slabs_grown    = first_of({FS_STAT(s, slabs_grown), FS_STAT(s, grown_slabs)});
  out.slabs_released = first_of({FS_STAT(s, slabs_released), FS_STAT(s, released_slabs)});
  out.bytes_held =
    first_of({FS_STAT(s, bytes_held), FS_STAT(s, upstream_bytes), FS_STAT(s, held_bytes)});
  return out;
}

constexpr bool api_has_release = has_release_free_slabs<fixed_size_host_memory_resource>;
constexpr bool api_has_stats =
  !std::is_same_v<decltype(resource_stats(std::declval<fixed_size_host_memory_resource const&>())),
                  no_stats>;

// ---------------------------------------------------------------------------
// Operations under test, and the harness floor
// ---------------------------------------------------------------------------

/// The public API of the resource: one call per method.
struct real_ops {
  static constexpr bool real = true;
  using handle               = fixed_multiple_blocks_allocation;
  fixed_size_host_memory_resource* mr;
  std::size_t block_bytes;

  handle alloc(std::size_t nblocks, reservation* res = nullptr)
  {
    return mr->allocate_multiple_blocks(nblocks * block_bytes, res);
  }
  void free(handle& h) noexcept { h.reset(); }
  /// Allocates and hands the raw blocks to the caller (release_blocks).
  void produce(std::size_t nblocks, std::byte** out)
  {
    auto h            = mr->allocate_multiple_blocks(nblocks * block_bytes);
    auto const blocks = h->release_blocks();
    std::copy(blocks.begin(), blocks.end(), out);
  }
  /// Returns raw blocks (return_blocks).
  void consume(std::span<std::byte* const> blocks) noexcept { mr->return_blocks(blocks); }
  [[nodiscard]] static std::span<std::byte* const> blocks(handle const& h)
  {
    return h->get_blocks();
  }
};

alignas(64) std::byte g_null_block[64];

/// Harness floor: out-of-line calls that do nothing, so a cell on it shows
/// what the workload loop itself costs. Not an allocator; never validated.
struct null_ops {
  static constexpr bool real = false;
  struct handle {
    std::size_t n{0};
  };
  [[gnu::noinline]] handle alloc(std::size_t nblocks, reservation* = nullptr) noexcept
  {
    escape(g_null_block);
    return {nblocks};
  }
  [[gnu::noinline]] void free(handle& h) noexcept { escape(&h); }
  [[gnu::noinline]] void produce(std::size_t nblocks, std::byte** out) noexcept
  {
    for (std::size_t i = 0; i < nblocks; ++i) {
      out[i] = g_null_block;
    }
    escape(out);
  }
  [[gnu::noinline]] void consume(std::span<std::byte* const> blocks) noexcept
  {
    escape(const_cast<std::byte**>(blocks.data()));
  }
  [[nodiscard]] static std::span<std::byte* const> blocks(handle const&) { return {}; }
};

std::unique_ptr<reservation> make_reservation(fs_env& env, std::size_t bytes)
{
  auto arena = env.mr->reserve(bytes);
  if (arena == nullptr) {
    throw std::runtime_error("reserve(" + std::to_string(bytes) + ") was refused");
  }
  return reservation::create(*env.space, std::move(arena));
}

// ---------------------------------------------------------------------------
// Contiguity of an allocation's blocks
// ---------------------------------------------------------------------------

/// Per-thread record of the multi-block allocations inspected: how many had
/// all blocks address-adjacent (stride == block size once sorted), and the
/// lowest and highest block of each, to decide later whether it lies in one slab.
struct contig_rec {
  std::size_t block_bytes{0};
  std::uint64_t multi{0};
  std::uint64_t contiguous{0};
  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> extents;
  std::vector<std::uintptr_t> scratch;

  void prepare(std::size_t block, std::size_t max_allocations)
  {
    block_bytes = block;
    extents.reserve(max_allocations);
    scratch.reserve(4 * max_alloc);
  }
  void inspect(std::span<std::byte* const> blocks)
  {
    if (blocks.size() < 2) { return; }
    scratch.clear();
    for (std::byte const* b : blocks) {
      scratch.push_back(reinterpret_cast<std::uintptr_t>(b));
    }
    std::sort(scratch.begin(), scratch.end());
    bool adjacent = true;
    for (std::size_t i = 1; i < scratch.size(); ++i) {
      adjacent = adjacent && scratch[i] - scratch[i - 1] == block_bytes;
    }
    ++multi;
    contiguous += adjacent ? 1 : 0;
    extents.emplace_back(scratch.front(), scratch.back());
  }
  void clear()
  {
    multi      = 0;
    contiguous = 0;
    extents.clear();
  }
};

/// The slab of @p slabs (sorted by base) that contains @p address, or null.
slab_range const* slab_of(std::vector<slab_range> const& slabs, std::uintptr_t address)
{
  auto pos = std::upper_bound(
    slabs.begin(), slabs.end(), address, [](std::uintptr_t a, slab_range const& r) {
      return a < r.base;
    });
  if (pos == slabs.begin()) { return nullptr; }
  --pos;
  return address < pos->base + pos->bytes ? &*pos : nullptr;
}

/// Allocations of @p rec whose lowest and highest block lie in the same slab.
std::uint64_t count_single_slab(contig_rec const& rec, std::vector<slab_range> const& slabs)
{
  std::uint64_t n = 0;
  for (auto const& [lo, hi] : rec.extents) {
    slab_range const* const s = slab_of(slabs, lo);
    n += s != nullptr && hi < s->base + s->bytes ? 1 : 0;
  }
  return n;
}

// ---------------------------------------------------------------------------
// Section 1: throughput / latency
// ---------------------------------------------------------------------------

enum class workload : std::uint8_t { pair, mix, prodcons, pair_res, reserve_cycle };

char const* workload_name(workload w)
{
  switch (w) {
    case workload::pair: return "pair";
    case workload::mix: return "mix";
    case workload::prodcons: return "prodcons";
    case workload::pair_res: return "pair_res";
    case workload::reserve_cycle: return "reserve_cycle";
  }
  return "?";
}

struct tp_params {
  workload wl{workload::pair};
  bool floor{false};  ///< Harness floor (null_ops) instead of the resource
  std::string upstream;
  geometry g{};
  std::size_t blocks{1};  ///< Blocks per call (mix: 1..max_alloc, drawn per call)
  unsigned threads{1};
};

/// What a cell needs within the budget; `ok == false` cells are skipped.
struct cell_plan {
  bool ok{true};
  std::string why;
  std::size_t planned_blocks{0};   ///< Most blocks live at once
  std::size_t initial_slabs{1};    ///< Pre-sized so that no timed call grows the resource
  std::size_t slots{0};            ///< mix: live slots per thread
  std::size_t ring_blocks{0};      ///< prodcons: ring capacity in blocks
  std::size_t validate_allocs{1};  ///< Allocations per thread held during validation
};

cell_plan plan_cell(tp_params const& p)
{
  cell_plan c;
  std::size_t const total = budget_blocks(p.g);
  auto const limit        = static_cast<std::size_t>(0.9 * static_cast<double>(total));
  std::size_t run_blocks  = 0;
  std::size_t val_each    = p.blocks;  // blocks per validation allocation
  switch (p.wl) {
    case workload::pair:
    case workload::pair_res:
    case workload::reserve_cycle: run_blocks = p.threads * p.blocks; break;
    case workload::mix: {
      c.slots = std::min(
        g_opt.mix_slots,
        static_cast<std::size_t>(0.8 * static_cast<double>(total)) / (p.threads * max_alloc));
      run_blocks = p.threads * c.slots * max_alloc;
      val_each   = max_alloc;
      if (c.slots < 4) {
        c.ok  = false;
        c.why = "a live set of at least 4 slots of up to " + std::to_string(max_alloc) +
                " blocks per thread does not fit the budget";
      }
      break;
    }
    case workload::prodcons: {
      std::size_t const pairs = p.threads / 2;
      std::size_t const share = static_cast<std::size_t>(0.8 * static_cast<double>(total)) / pairs;
      std::size_t const room  = share > p.blocks ? share - p.blocks : 0;
      c.ring_blocks           = std::bit_floor(std::min(g_opt.ring_capacity, room));
      run_blocks              = pairs * (c.ring_blocks + p.blocks);
      if (c.ring_blocks < 2 * p.blocks) {
        c.ok  = false;
        c.why = "a ring of at least two allocations per thread pair does not fit the budget";
      }
      break;
    }
  }
  if (c.ok && run_blocks > limit) {
    c.ok  = false;
    c.why = "needs " + std::to_string(run_blocks) + " live blocks, the budget allows " +
            std::to_string(limit);
  }
  if (!c.ok) { return c; }
  c.validate_allocs =
    std::clamp<std::size_t>(limit / (p.threads * val_each), 1, g_opt.validate_allocs);
  std::size_t const val_blocks = p.threads * c.validate_allocs * val_each;
  c.planned_blocks             = std::max(run_blocks, std::min(val_blocks, limit));
  c.initial_slabs              = std::min(
    budget_slabs(p.g), (c.planned_blocks + p.g.blocks_per_slab - 1) / p.g.blocks_per_slab + 1);
  return c;
}

struct spsc_ring {
  explicit spsc_ring(std::size_t cap) : slots(cap, nullptr) {}
  alignas(128) std::atomic<std::uint64_t> head{0};  ///< Written by the consumer
  alignas(128) std::atomic<std::uint64_t> tail{0};  ///< Written by the producer
  alignas(128) std::atomic<bool> done{false};       ///< Producer finished this round
  alignas(128) std::vector<std::byte*> slots;
};

struct tp_thread_out;

struct tp_shared {
  tp_shared(unsigned n, fs_env* e, tp_params const& params, cell_plan const& pl)
    : bar(n, abort), env(e), p(params), plan(pl)
  {
  }
  std::atomic<bool> abort{false};
  spin_barrier bar;
  fs_env* env;  ///< Null for the harness floor
  tp_params p;
  cell_plan plan;
  std::vector<std::unique_ptr<spsc_ring>> rings;
  std::vector<tp_thread_out*> outs;
  std::array<cpu_times, 2> cpu{};
  std::uint64_t upstream_allocs_before{0};
  std::uint64_t upstream_allocs_after{0};
  std::vector<slab_range> slabs_at_contig;
  std::uint64_t warm_ticks{0};
  std::uint64_t window_ticks{0};
  std::uint64_t latency_ticks{0};
  std::uint64_t sample_mean{sample_one};
  unsigned latency_chunks{0};
  bool latency_more{false};
  void reset_rings() noexcept
  {
    for (auto& r : rings) {
      r->done.store(false, std::memory_order_relaxed);
    }
  }
  /// All threads meet; thread 0 runs @p f; all meet again.
  template <class F>
  [[nodiscard]] bool sync_point(unsigned t, F&& f)
  {
    if (!bar.wait()) { return false; }
    if (t == 0) { f(); }
    return bar.wait();
  }
};

struct alignas(128) tp_thread_out {
  latency_hist ha;  ///< allocate
  latency_hist hf;  ///< return
  std::array<std::uint64_t, max_reps> ops{};
  std::array<std::uint64_t, max_reps> ticks{};
  std::array<std::uint64_t, max_reps> steps{};
  std::uint64_t sampled_ops{0};
  std::uint64_t sampled_ticks{0};
  double warm_ns_per_op{0};
  contig_rec contig;
};

/// Step loop. Sampled (@p sp non-null): every allocate and return goes through
/// the sampler, whose latest timed call is the deadline check. Unsampled: no
/// call is timed; the clock is read every @p check_every steps. Either way at
/// least @p min_steps steps run.
template <class W>
std::uint64_t run_steps(W& w,
                        std::uint64_t deadline,
                        sampler* sp,
                        std::uint64_t check_every,
                        std::uint64_t min_steps,
                        std::uint64_t& steps_out,
                        std::uint64_t& end)
{
  std::uint64_t steps = 0;
  if (sp != nullptr) {
    sp->last = tick();
    for (;;) {
      w.template step<true>(sp);
      ++steps;
      if (sp->last >= deadline && steps >= min_steps) { break; }
    }
    end = tick();
  } else {
    for (;;) {
      for (std::uint64_t i = 0; i < check_every; ++i) {
        w.template step<false>(nullptr);
      }
      steps += check_every;
      std::uint64_t const now = tick();
      if (now >= deadline && steps >= min_steps) {
        end = now;
        break;
      }
    }
  }
  steps_out = steps;
  return steps * W::ops_per_step;
}

std::uint64_t block_word(unsigned t, std::size_t allocation, std::size_t block) noexcept
{
  return pattern_key(t, allocation * 1024 + block);
}

/// Validation, outside every timed region: each thread holds allocations of
/// the given block counts, checks that every block lies on a block boundary
/// inside a slab the upstream recorded, writes one pattern word at the start
/// of each block, and verifies the words once all threads wrote theirs (a block
/// handed out twice, to the same or another thread, fails).
template <class Ops>
bool validate_blocks(Ops& ops, unsigned t, std::vector<std::size_t> const& counts, tp_shared& sh)
{
  if constexpr (!Ops::real) {
    (void)ops;
    (void)t;
    (void)counts;
    return sh.bar.wait() && sh.bar.wait();
  } else {
    std::size_t const block = sh.p.g.block_bytes;
    std::vector<typename Ops::handle> held;
    held.reserve(counts.size());
    for (std::size_t const n : counts) {
      held.push_back(ops.alloc(n));
      if (held.back() == nullptr || held.back()->size() != n ||
          held.back()->block_size() != block) {
        throw std::runtime_error("validation: allocation has the wrong shape");
      }
    }
    auto const slabs = sh.env->rec->snapshot_slabs();
    for (std::size_t i = 0; i < held.size(); ++i) {
      auto const blocks = Ops::blocks(held[i]);
      for (std::size_t j = 0; j < blocks.size(); ++j) {
        auto const address        = reinterpret_cast<std::uintptr_t>(blocks[j]);
        slab_range const* const s = slab_of(slabs, address);
        if (s == nullptr || (address - s->base) % block != 0) {
          throw std::runtime_error("validation: a block is not on a block boundary of a slab");
        }
        std::uint64_t const word = block_word(t, i, j);
        std::memcpy(blocks[j], &word, sizeof(word));
      }
    }
    bool const all_wrote = sh.bar.wait();
    bool ok              = true;
    for (std::size_t i = 0; i < held.size() && all_wrote; ++i) {
      auto const blocks = Ops::blocks(held[i]);
      for (std::size_t j = 0; j < blocks.size(); ++j) {
        std::uint64_t word = 0;
        std::memcpy(&word, blocks[j], sizeof(word));
        ok = ok && word == block_word(t, i, j);
      }
    }
    bool const all_checked = all_wrote && sh.bar.wait();
    held.clear();
    if (!ok) {
      throw std::runtime_error(
        "validation failed: a block's pattern word changed while held (block handed out twice)");
    }
    return all_checked;
  }
}

/// allocate n blocks, return them. With a reservation: every allocation is
/// made under the thread's own long-lived reservation of n blocks.
template <class Ops>
class pair_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2;
  static constexpr bool has_contig            = true;

  pair_wl(Ops ops, unsigned, tp_shared& sh) : _ops(ops), _n(sh.p.blocks)
  {
    if (sh.p.wl == workload::pair_res) {
      _res_owner = make_reservation(*sh.env, _n * sh.p.g.block_bytes);
      _res       = _res_owner.get();
    }
  }
  [[nodiscard]] std::vector<std::size_t> validation_counts(tp_shared const& sh) const
  {
    return std::vector<std::size_t>(sh.plan.validate_allocs, _n);
  }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    auto h = sampled_call<S>(sp, 0, [&] { return _ops.alloc(_n, _res); });
    escape(&h);
    sampled_call<S>(sp, 1, [&] { _ops.free(h); });
  }
  void contig_step(contig_rec& rec)
  {
    auto h = _ops.alloc(_n, _res);
    rec.inspect(Ops::blocks(h));
    _ops.free(h);
  }
  std::uint64_t run(tp_shared&,
                    std::uint64_t deadline,
                    sampler* sp,
                    std::uint64_t check_every,
                    std::uint64_t min_steps,
                    std::uint64_t& steps,
                    std::uint64_t& end)
  {
    return run_steps(*this, deadline, sp, check_every, min_steps, steps, end);
  }
  void teardown() { _res_owner.reset(); }

 private:
  Ops _ops;
  std::size_t _n;
  std::unique_ptr<reservation> _res_owner;
  reservation* _res{nullptr};
};

/// reserve n blocks, allocate them under the reservation, return them, release
/// the reservation: four calls that all take the resource's lock today. The
/// reservation object itself (one small heap allocation) is created between
/// the first two calls, as a user of the API has to.
template <class Ops>
class reserve_cycle_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 4;
  static constexpr bool has_contig            = false;

  reserve_cycle_wl(Ops ops, unsigned, tp_shared& sh)
    : _ops(ops), _env(sh.env), _n(sh.p.blocks), _bytes(_n * sh.p.g.block_bytes)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_counts(tp_shared const& sh) const
  {
    return std::vector<std::size_t>(sh.plan.validate_allocs, _n);
  }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    auto res = make_reservation(*_env, _bytes);
    auto h   = sampled_call<S>(sp, 0, [&] { return _ops.alloc(_n, res.get()); });
    escape(&h);
    sampled_call<S>(sp, 1, [&] { _ops.free(h); });
    res.reset();
  }
  void contig_step(contig_rec&) {}
  std::uint64_t run(tp_shared&,
                    std::uint64_t deadline,
                    sampler* sp,
                    std::uint64_t check_every,
                    std::uint64_t min_steps,
                    std::uint64_t& steps,
                    std::uint64_t& end)
  {
    return run_steps(*this, deadline, sp, check_every, min_steps, steps, end);
  }
  void teardown() {}

 private:
  Ops _ops;
  fs_env* _env;
  std::size_t _n;
  std::size_t _bytes;
};

struct trace_step {
  std::uint32_t slot;
  std::uint32_t blocks;
};

/// A live set of S allocations per thread; each step returns a random slot's
/// allocation and allocates a new one of 1..64 blocks into it. The (slot,
/// blocks) trace is precomputed per thread from the seed and replayed
/// cyclically: the same trace for every implementation.
template <class Ops>
class mix_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2;
  static constexpr bool has_contig            = true;
  static constexpr std::size_t trace_len      = 8192;

  mix_wl(Ops ops, unsigned t, tp_shared& sh) : _ops(ops), _slots(sh.plan.slots), _trace(trace_len)
  {
    rng64 r{mix_seed(g_opt.seed, 1, t, sh.plan.slots, max_alloc)};
    std::vector<std::size_t> fill(_slots.size());
    for (auto& f : fill) {
      f = 1 + static_cast<std::size_t>(r.below(max_alloc));
    }
    for (auto& s : _trace) {
      s.slot   = static_cast<std::uint32_t>(r.below(_slots.size()));
      s.blocks = static_cast<std::uint32_t>(1 + r.below(max_alloc));
    }
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      _slots[i] = _ops.alloc(fill[i]);
    }
  }
  [[nodiscard]] std::vector<std::size_t> validation_counts(tp_shared const& sh) const
  {
    // The slots are held meanwhile: stay within what the plan left over.
    std::size_t const n = std::min<std::size_t>(sh.plan.validate_allocs, 2);
    std::vector<std::size_t> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      out[i] = 1 + _trace[i].blocks % 8;
    }
    return out;
  }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    trace_step const op = _trace[_i++ % trace_len];
    auto& slot          = _slots[op.slot];
    sampled_call<S>(sp, 1, [&] { _ops.free(slot); });
    slot = sampled_call<S>(sp, 0, [&] { return _ops.alloc(op.blocks); });
  }
  void contig_step(contig_rec& rec)
  {
    trace_step const op = _trace[_i++ % trace_len];
    auto& slot          = _slots[op.slot];
    _ops.free(slot);
    slot = _ops.alloc(op.blocks);
    rec.inspect(Ops::blocks(slot));
  }
  std::uint64_t run(tp_shared&,
                    std::uint64_t deadline,
                    sampler* sp,
                    std::uint64_t check_every,
                    std::uint64_t min_steps,
                    std::uint64_t& steps,
                    std::uint64_t& end)
  {
    return run_steps(*this, deadline, sp, check_every, min_steps, steps, end);
  }
  void teardown() { _slots.clear(); }

 private:
  Ops _ops;
  std::vector<typename Ops::handle> _slots;
  std::vector<trace_step> _trace;
  std::size_t _i{0};
};

/// Thread i < n/2 allocates n blocks, takes the raw blocks out of the
/// allocation (release_blocks) and hands them to thread n/2 + i through a
/// bounded ring; that thread gives them back with return_blocks. The producer
/// waits while the ring is full.
template <class Ops>
class prodcons_wl {
 public:
  static constexpr bool has_contig = false;

  prodcons_wl(Ops ops, unsigned t, tp_shared& sh)
    : _ops(ops),
      _n(sh.p.blocks),
      _producer(t < sh.p.threads / 2),
      _ring(sh.rings[_producer ? t : t - sh.p.threads / 2].get()),
      _mask(_ring->slots.size() - 1),
      _buf(_n, nullptr)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_counts(tp_shared const& sh) const
  {
    return std::vector<std::size_t>(sh.plan.validate_allocs, _n);
  }
  [[nodiscard]] static double ops_per_check_unit() { return 1.0; }
  void contig_step(contig_rec&) {}
  std::uint64_t run(tp_shared& sh,
                    std::uint64_t deadline,
                    sampler* sp,
                    std::uint64_t check_every,
                    std::uint64_t,
                    std::uint64_t& steps,
                    std::uint64_t& end)
  {
    std::uint64_t const calls = sp != nullptr ? run_impl<true>(sh, deadline, sp, check_every, end)
                                              : run_impl<false>(sh, deadline, sp, check_every, end);
    steps                     = calls;
    return calls;
  }
  void teardown() {}

 private:
  template <bool S>
  std::uint64_t run_impl(tp_shared& sh,
                         std::uint64_t deadline,
                         sampler* sp,
                         std::uint64_t check_every,
                         std::uint64_t& end)
  {
    std::uint64_t calls     = 0;
    std::uint64_t iteration = 0;
    std::uint64_t now       = tick();
    if constexpr (S) { sp->last = now; }
    if (_producer) {
      std::uint64_t tail      = _ring->tail.load(std::memory_order_relaxed);
      std::uint64_t head      = _ring->head.load(std::memory_order_acquire);
      std::uint64_t const cap = _mask + 1;
      for (;;) {
        if (tail - head + _n > cap) { head = _ring->head.load(std::memory_order_acquire); }
        if (tail - head + _n <= cap) {
          sampled_call<S>(sp, 0, [&] { _ops.produce(_n, _buf.data()); });
          for (std::size_t j = 0; j < _n; ++j) {
            _ring->slots[(tail + j) & _mask] = _buf[j];
          }
          tail += _n;
          ++calls;
          _ring->tail.store(tail, std::memory_order_release);
          if constexpr (S) {
            now = sp->last;
          } else if (++iteration % check_every == 0) {
            now = tick();
          }
        } else {  // back-pressure: the consumer is behind
          cpu_relax();
          now = tick();
        }
        if (now >= deadline) { break; }
      }
      end = S ? tick() : now;
      _ring->done.store(true, std::memory_order_release);
      return calls;
    }
    std::uint64_t head = _ring->head.load(std::memory_order_relaxed);
    std::uint64_t tail = _ring->tail.load(std::memory_order_acquire);
    for (;;) {
      if (tail - head < _n) { tail = _ring->tail.load(std::memory_order_acquire); }
      if (tail - head >= _n) {
        take(head);
        sampled_call<S>(sp, 1, [&] { _ops.consume({_buf.data(), _n}); });
        head += _n;
        ++calls;
        _ring->head.store(head, std::memory_order_release);
        if constexpr (S) {
          now = sp->last;
        } else if (++iteration % check_every == 0) {
          now = tick();
        }
      } else {  // the producer is behind
        cpu_relax();
        now = tick();
      }
      if (now >= deadline) { break; }
    }
    end = S ? tick() : now;
    // Untimed drain: give back what the producer still hands over.
    for (;;) {
      std::uint64_t const t = _ring->tail.load(std::memory_order_acquire);
      while (t - head >= _n) {
        take(head);
        _ops.consume({_buf.data(), _n});
        head += _n;
      }
      _ring->head.store(head, std::memory_order_release);
      if (_ring->done.load(std::memory_order_acquire) &&
          _ring->tail.load(std::memory_order_acquire) == head) {
        break;
      }
      if (sh.abort.load(std::memory_order_relaxed)) { break; }
      cpu_relax();
    }
    return calls;
  }
  void take(std::uint64_t head) noexcept
  {
    for (std::size_t j = 0; j < _n; ++j) {
      _buf[j] = _ring->slots[(head + j) & _mask];
    }
  }

  Ops _ops;
  std::size_t _n;
  bool _producer;
  spsc_ring* _ring;
  std::uint64_t _mask;
  std::vector<std::byte*> _buf;
};

template <class Ops, template <class> class W>
void tp_worker(unsigned t, Ops ops, tp_shared& sh, tp_thread_out& out)
{
  W<Ops> w(ops, t, sh);
  auto const counts = w.validation_counts(sh);
  if (!sh.bar.wait()) { return; }
  if (!validate_blocks(ops, t, counts, sh)) { return; }
  if (!sh.sync_point(t, [&] {
        sh.reset_rings();
        if (sh.env != nullptr) { sh.upstream_allocs_before = sh.env->rec->allocs.load(); }
      })) {
    return;
  }
  // Warm-up (unsampled). Its speed sets how often the timed windows read the
  // clock (about every 10 us) and the latency sampling rate.
  std::uint64_t check_every = 1;
  {
    std::uint64_t end            = 0;
    std::uint64_t steps          = 0;
    std::uint64_t const t0       = tick();
    std::uint64_t const ops_done = w.run(sh, t0 + sh.warm_ticks, nullptr, 16, 1, steps, end);
    double const ns_per_op       = static_cast<double>(end - t0) * bench_clock().ns_per_tick /
                             static_cast<double>(std::max<std::uint64_t>(ops_done, 1));
    out.warm_ns_per_op = ns_per_op;
    double const units = 10000.0 / (ns_per_op * w.ops_per_check_unit());
    check_every = std::bit_floor(static_cast<std::uint64_t>(std::clamp(units, 1.0, 65536.0)));
  }
  for (unsigned r = 0; r < g_opt.reps; ++r) {
    if (!sh.sync_point(t, [&] {
          sh.reset_rings();
          if (r == 0) { sh.cpu[0] = read_cpu_times(); }
        })) {
      return;
    }
    std::uint64_t end      = 0;
    std::uint64_t const t0 = tick();
    out.ops[r] =
      w.run(sh, t0 + sh.window_ticks, nullptr, check_every, g_opt.min_steps, out.steps[r], end);
    out.ticks[r] = end - t0;
  }
  if (!sh.sync_point(t, [&] {
        sh.cpu[1] = read_cpu_times();
        std::vector<double> warm;
        for (auto const* o : sh.outs) {
          warm.push_back(o->warm_ns_per_op);
        }
        sh.sample_mean = sample_mean_for(median_of(warm));
      })) {
    return;
  }
  // Latency windows: calls timed through the sampler, repeated until each
  // kind has --min-samples samples (all threads together) or --latency-cap-ms.
  sampler sp;
  sp.ha     = &out.ha;
  sp.hf     = &out.hf;
  sp.rng    = rng64{mix_seed(g_opt.seed, 7, t, sh.p.blocks, sh.p.threads)};
  sp.mean   = sh.sample_mean;
  sp.next_a = sp.gap();
  sp.next_f = sp.gap();
  for (;;) {
    if (!sh.sync_point(t, [&] { sh.reset_rings(); })) { return; }
    std::uint64_t end      = 0;
    std::uint64_t steps    = 0;
    std::uint64_t const t0 = tick();
    out.sampled_ops += w.run(sh, t0 + sh.latency_ticks, &sp, check_every, 1, steps, end);
    out.sampled_ticks += end - t0;
    if (!sh.sync_point(t, [&] {
          ++sh.latency_chunks;
          std::uint64_t na = 0;
          std::uint64_t nf = 0;
          for (auto const* o : sh.outs) {
            na += o->ha.count();
            nf += o->hf.count();
          }
          sh.latency_more =
            std::min(na, nf) < g_opt.min_samples &&
            static_cast<double>(sh.latency_chunks) * g_opt.latency_ms < g_opt.latency_cap_ms;
        })) {
      return;
    }
    if (!sh.latency_more) { break; }
  }
  if (!sh.sync_point(t, [&] {
        if (sh.env != nullptr) { sh.upstream_allocs_after = sh.env->rec->allocs.load(); }
      })) {
    return;
  }
  // Contiguity pass (untimed): the same steps, with every multi-block
  // allocation's block addresses inspected.
  if (W<Ops>::has_contig && Ops::real) {
    out.contig.prepare(sh.p.g.block_bytes, g_opt.contig_steps);
    for (std::size_t i = 0; i < g_opt.contig_steps; ++i) {
      w.contig_step(out.contig);
    }
  }
  if (!sh.sync_point(t, [&] {
        if (sh.env != nullptr) { sh.slabs_at_contig = sh.env->rec->snapshot_slabs(); }
      })) {
    return;
  }
  w.teardown();
  (void)sh.bar.wait();
}

struct tp_result {
  double ns_per_op{};  ///< True median over threads, median repetition
  double ns_fast{};    ///< Median over the threads on the fastest CPUs
  double fast_threads{};
  double median_on_fast{};  ///< Share of the median thread(s) on the fastest CPUs
  double thread_min{};
  double thread_max{};
  double rep_min{};
  double rep_max{};
  double mops{};
  double steps{};
  double ns_sampled{};
  double sample_mean{};
  double latency_ms{};
  double busy_cpus{};
  double steal_pct{};
  double upstream_growths{nan_v};     ///< Upstream allocations during the timed windows
  double contig_n{nan_v};             ///< Multi-block allocations inspected
  double contig_share{nan_v};         ///< ... whose blocks form one contiguous run
  double single_slab_share{nan_v};    ///< ... whose blocks all lie in one slab
  std::array<double, 4> lat_alloc{};  ///< p50, p99, p99.9, max (ns)
  std::array<double, 4> lat_free{};
  std::uint64_t samples_alloc{};
  std::uint64_t samples_free{};
};

template <class Ops, template <class> class W>
tp_result run_tp_cell(Ops ops, tp_params const& p, cell_plan const& plan, fs_env* env)
{
  unsigned const n = p.threads;
  auto const& ck   = bench_clock();
  tp_shared sh(n, env, p, plan);
  sh.warm_ticks    = static_cast<std::uint64_t>(g_opt.warmup_ms * 1e6 / ck.ns_per_tick);
  sh.window_ticks  = static_cast<std::uint64_t>(g_opt.window_ms * 1e6 / ck.ns_per_tick);
  sh.latency_ticks = static_cast<std::uint64_t>(g_opt.latency_ms * 1e6 / ck.ns_per_tick);
  if (p.wl == workload::prodcons) {
    for (unsigned i = 0; i < n / 2; ++i) {
      sh.rings.push_back(std::make_unique<spsc_ring>(plan.ring_blocks));
    }
  }
  std::vector<std::unique_ptr<tp_thread_out>> outs(n);
  for (auto& o : outs) {
    o = std::make_unique<tp_thread_out>();
    sh.outs.push_back(o.get());
  }
  run_threads_on_cores(
    n, sh.abort, /*init_cuda=*/true, [&](unsigned t) { tp_worker<Ops, W>(t, ops, sh, *outs[t]); });
  if (sh.abort.load()) { throw std::runtime_error("measurement aborted"); }

  unsigned const reps = g_opt.reps;
  auto per_call       = [&](unsigned r, unsigned t) {
    return static_cast<double>(outs[t]->ticks[r]) * ck.ns_per_tick /
           static_cast<double>(std::max<std::uint64_t>(outs[t]->ops[r], 1));
  };
  std::vector<double> rep_median(reps);
  std::vector<double> rep_rate(reps);
  for (unsigned r = 0; r < reps; ++r) {
    std::vector<double> per_thread(n);
    double rate = 0;
    for (unsigned t = 0; t < n; ++t) {
      per_thread[t] = per_call(r, t);
      rate += static_cast<double>(outs[t]->ops[r]) /
              (static_cast<double>(outs[t]->ticks[r]) * ck.ns_per_tick * 1e-9);
    }
    rep_median[r] = median_of(per_thread);
    rep_rate[r]   = rate;
  }
  std::vector<unsigned> order(reps);
  for (unsigned r = 0; r < reps; ++r) {
    order[r] = r;
  }
  std::sort(order.begin(), order.end(), [&](unsigned x, unsigned y) {
    return rep_median[x] < rep_median[y];
  });
  unsigned const mid = order[reps / 2];

  tp_result res;
  res.ns_per_op  = rep_median[mid];
  res.rep_min    = rep_median[order.front()];
  res.rep_max    = rep_median[order.back()];
  res.mops       = rep_rate[mid] / 1e6;
  res.thread_min = std::numeric_limits<double>::infinity();
  res.thread_max = 0;
  std::vector<double> fast;
  std::vector<std::pair<double, bool>> by_speed;
  std::vector<double> steps;
  for (unsigned t = 0; t < n; ++t) {
    double const v = per_call(mid, t);
    res.thread_min = std::min(res.thread_min, v);
    res.thread_max = std::max(res.thread_max, v);
    if (on_fast_core(t)) { fast.push_back(v); }
    by_speed.emplace_back(v, on_fast_core(t));
    steps.push_back(static_cast<double>(outs[t]->steps[mid]));
  }
  res.ns_fast      = median_of(fast);
  res.fast_threads = static_cast<double>(fast.size());
  std::sort(by_speed.begin(), by_speed.end());
  res.median_on_fast =
    n % 2 == 1
      ? (by_speed[n / 2].second ? 1.0 : 0.0)
      : 0.5 * ((by_speed[n / 2 - 1].second ? 1.0 : 0.0) + (by_speed[n / 2].second ? 1.0 : 0.0));
  res.steps = median_of(steps);
  {
    double const dt   = sh.cpu[1].total - sh.cpu[0].total;
    double const ncpu = static_cast<double>(std::max<long>(::sysconf(_SC_NPROCESSORS_ONLN), 1));
    res.busy_cpus     = dt > 0 ? (sh.cpu[1].busy - sh.cpu[0].busy) / dt * ncpu : nan_v;
    res.steal_pct     = dt > 0 ? 100.0 * (sh.cpu[1].steal - sh.cpu[0].steal) / dt : nan_v;
  }
  {
    std::vector<double> sampled(n);
    for (unsigned t = 0; t < n; ++t) {
      sampled[t] = static_cast<double>(outs[t]->sampled_ticks) * ck.ns_per_tick /
                   static_cast<double>(std::max<std::uint64_t>(outs[t]->sampled_ops, 1));
    }
    res.ns_sampled = median_of(sampled);
  }
  res.sample_mean = static_cast<double>(sh.sample_mean);
  res.latency_ms  = static_cast<double>(sh.latency_chunks) * g_opt.latency_ms;
  if (env != nullptr) {
    res.upstream_growths =
      static_cast<double>(sh.upstream_allocs_after - sh.upstream_allocs_before);
  }
  std::uint64_t multi      = 0;
  std::uint64_t contiguous = 0;
  std::uint64_t single     = 0;
  for (auto const& o : outs) {
    multi += o->contig.multi;
    contiguous += o->contig.contiguous;
    single += count_single_slab(o->contig, sh.slabs_at_contig);
  }
  if (multi != 0) {
    res.contig_n          = static_cast<double>(multi);
    res.contig_share      = static_cast<double>(contiguous) / static_cast<double>(multi);
    res.single_slab_share = static_cast<double>(single) / static_cast<double>(multi);
  }
  latency_hist ha;
  latency_hist hf;
  for (auto const& o : outs) {
    ha.merge(o->ha);
    hf.merge(o->hf);
  }
  std::array<double, 3> const qs{0.5, 0.99, 0.999};
  for (std::size_t i = 0; i < qs.size(); ++i) {
    res.lat_alloc[i] = ha.quantile(qs[i]) * ck.ns_per_tick;
    res.lat_free[i]  = hf.quantile(qs[i]) * ck.ns_per_tick;
  }
  res.lat_alloc[3]  = static_cast<double>(ha.max()) * ck.ns_per_tick;
  res.lat_free[3]   = static_cast<double>(hf.max()) * ck.ns_per_tick;
  res.samples_alloc = ha.count();
  res.samples_free  = hf.count();
  return res;
}

template <class Ops>
tp_result dispatch_tp(Ops ops, tp_params const& p, cell_plan const& plan, fs_env* env)
{
  switch (p.wl) {
    case workload::pair:
    case workload::pair_res: return run_tp_cell<Ops, pair_wl>(ops, p, plan, env);
    case workload::mix: return run_tp_cell<Ops, mix_wl>(ops, p, plan, env);
    case workload::prodcons: return run_tp_cell<Ops, prodcons_wl>(ops, p, plan, env);
    case workload::reserve_cycle: return run_tp_cell<Ops, reserve_cycle_wl>(ops, p, plan, env);
  }
  throw std::logic_error("unknown workload");
}

void bm_throughput(benchmark::State& st, tp_params p)
{
  for (auto _ : st) {
    try {
      cell_plan const plan = plan_cell(p);
      if (!plan.ok) {
        st.SkipWithError("skipped (budget): " + plan.why);
        break;
      }
      tp_result r;
      double pinned_peak = nan_v;
      double leaked      = nan_v;
      if (p.floor) {
        r = dispatch_tp(null_ops{}, p, plan, nullptr);
      } else {
        auto env    = make_env(p.upstream, p.g, plan.initial_slabs);
        r           = dispatch_tp(real_ops{env->mr, p.g.block_bytes}, p, plan, env.get());
        pinned_peak = static_cast<double>(env->rec->peak.load());
        env->close();
        leaked = static_cast<double>(env->leaked_bytes);
      }
      st.SetIterationTime(r.ns_per_op * 1e-9);
      auto& c                = st.counters;
      c["threads"]           = static_cast<double>(p.threads);
      c["blocks"]            = static_cast<double>(p.blocks);
      c["ns_per_op"]         = r.ns_per_op;
      c["ns_fast_median"]    = r.ns_fast;
      c["fast_threads"]      = r.fast_threads;
      c["median_on_fast"]    = r.median_on_fast;
      c["ns_thread_min"]     = r.thread_min;
      c["ns_thread_max"]     = r.thread_max;
      c["ns_rep_min"]        = r.rep_min;
      c["ns_rep_max"]        = r.rep_max;
      c["Mops_total"]        = r.mops;
      c["steps_per_rep"]     = r.steps;
      c["ns_per_op_sampled"] = r.ns_sampled;
      c["sample_mean_gap"]   = r.sample_mean;
      c["latency_ms_run"]    = r.latency_ms;
      c["alloc_p50"]         = r.lat_alloc[0];
      c["alloc_p99"]         = r.lat_alloc[1];
      c["alloc_p999"]        = r.lat_alloc[2];
      c["alloc_max"]         = r.lat_alloc[3];
      c["free_p50"]          = r.lat_free[0];
      c["free_p99"]          = r.lat_free[1];
      c["free_p999"]         = r.lat_free[2];
      c["free_max"]          = r.lat_free[3];
      c["samples_alloc"]     = static_cast<double>(r.samples_alloc);
      c["samples_free"]      = static_cast<double>(r.samples_free);
      c["busy_cpus"]         = r.busy_cpus;
      c["steal_pct"]         = r.steal_pct;
      c["reps"]              = static_cast<double>(g_opt.reps);
      c["window_ms"]         = g_opt.window_ms;
      if (!p.floor) {
        c["upstream_growths"]  = r.upstream_growths;
        c["initial_slabs"]     = static_cast<double>(plan.initial_slabs);
        c["planned_blocks"]    = static_cast<double>(plan.planned_blocks);
        c["pinned_peak_MiB"]   = pinned_peak / static_cast<double>(MiB);
        c["leaked_bytes"]      = leaked;
        c["contig_n"]          = r.contig_n;
        c["contig_share"]      = r.contig_share;
        c["single_slab_share"] = r.single_slab_share;
      }
      if (p.wl == workload::mix) { c["slots"] = static_cast<double>(plan.slots); }
      if (p.wl == workload::prodcons) { c["ring_blocks"] = static_cast<double>(plan.ring_blocks); }
    } catch (std::exception const& e) {
      st.SkipWithError(describe_failure(e));
      break;
    }
  }
}

void register_cell(std::string const& name, tp_params const& p)
{
  benchmark::RegisterBenchmark(name, [p](benchmark::State& st) { bm_throughput(st, p); })
    ->Iterations(1)
    ->UseManualTime()
    ->Unit(benchmark::kNanosecond);
}

std::vector<unsigned> usable_threads(std::vector<unsigned> const& wanted)
{
  // Never more threads than CPUs this process may run on.
  auto const cpus = static_cast<unsigned>(std::max<std::size_t>(cpus_by_speed().size(), 1));
  std::vector<unsigned> out;
  for (unsigned const n : wanted) {
    if (n >= 1 && n <= cpus) { out.push_back(n); }
  }
  return out;
}

/// Default matrix: every blocks-per-call value on the first upstream and
/// geometry (neither is on the allocate/return path once the resource is
/// pre-sized), and 8 blocks per call on the other combinations to show that.
/// --matrix=full runs every value everywhere.
void register_throughput()
{
  auto const threads = usable_threads(g_opt.threads);
  std::vector<workload> const workloads{
    workload::pair, workload::mix, workload::prodcons, workload::pair_res, workload::reserve_cycle};
  bool first = true;
  for (auto const& gname : g_opt.geometries) {
    geometry const g = find_geometry(gname);
    for (auto const& up : g_opt.upstreams) {
      std::vector<std::size_t> const blocks = (first || g_opt.full_matrix)
                                                ? std::vector<std::size_t>{1, 8, 64}
                                                : std::vector<std::size_t>{8};
      first                                 = false;
      for (workload const wl : workloads) {
        std::vector<std::size_t> const sizes =
          wl == workload::mix ? std::vector<std::size_t>{max_alloc} : blocks;
        for (std::size_t const b : sizes) {
          for (unsigned const n : threads) {
            if (wl == workload::prodcons && (n < 2 || n % 2 != 0)) { continue; }
            tp_params p;
            p.wl       = wl;
            p.upstream = up;
            p.g        = g;
            p.blocks   = b;
            p.threads  = n;
            std::string const bname =
              wl == workload::mix ? "1-" + std::to_string(max_alloc) : std::to_string(b);
            register_cell(std::string("tp/") + workload_name(wl) + "/" + up + "/" + g.name +
                            "/b:" + bname + "/t:" + std::to_string(n),
                          p);
          }
        }
      }
    }
  }
  // Harness floor (no resource): the loop and an out-of-line call.
  for (workload const wl : {workload::pair, workload::mix, workload::prodcons}) {
    for (unsigned const n : threads) {
      if (wl == workload::prodcons && (n < 2 || n % 2 != 0)) { continue; }
      tp_params p;
      p.wl                    = wl;
      p.floor                 = true;
      p.upstream              = "floor";
      p.g                     = geom_small;
      p.blocks                = wl == workload::mix ? max_alloc : 8;
      p.threads               = n;
      std::string const bname = wl == workload::mix ? "1-" + std::to_string(max_alloc) : "8";
      register_cell(std::string("tp/") + workload_name(wl) + "/floor/none/b:" + bname +
                      "/t:" + std::to_string(n),
                    p);
    }
  }
}

// ---------------------------------------------------------------------------
// Section 1d: growth under load
// ---------------------------------------------------------------------------

struct call_rec {
  std::uint64_t t0;
  std::uint64_t t1;
};

struct alignas(128) growth_thread_out {
  std::array<latency_hist, 2> hist;  ///< allocate, return: every call
  std::vector<call_rec> slow;        ///< Calls of at least `slow_us`, in time order
  std::uint64_t slow_dropped{0};
  std::uint64_t ops_in_growth{0};  ///< Bystander calls that ended while an upstream allocation ran
  std::uint64_t ops_outside{0};
  std::uint64_t ops_before{0};  ///< Bystander calls before the rampers started
  std::uint64_t t_begin{0};
  std::uint64_t t_end{0};
  bool ramper{false};

  void note(int kind, std::uint64_t t0, std::uint64_t t1, std::uint64_t slow_ticks) noexcept
  {
    hist[static_cast<std::size_t>(kind)].add(t1 - t0);
    if (t1 - t0 >= slow_ticks) {
      if (slow.size() < slow.capacity()) {
        slow.push_back({t0, t1});
      } else {
        ++slow_dropped;
      }
    }
  }
};

double percentile(std::vector<double> v, double q)
{
  if (v.empty()) { return nan_v; }
  std::sort(v.begin(), v.end());
  auto const rank = static_cast<std::size_t>(std::ceil(q * static_cast<double>(v.size())));
  return v[std::min(v.size() - 1, rank == 0 ? 0 : rank - 1)];
}

struct growth_accum {
  std::vector<double> event_ms;        ///< Every upstream allocation during the ramps
  std::vector<double> long_event_ms;   ///< Those of at least `long_event` us
  std::vector<double> stall_ms;        ///< Calls of threads that were not growing, which
                                       ///< overlapped a long upstream allocation of another thread
  std::vector<double> stall_events;    ///< How many such upstream allocations each spanned
  std::vector<double> grower_call_ms;  ///< Calls that contained an upstream allocation of their own
  double blocked_ticks{0};             ///< Time other threads spent inside slow calls during events
  double exposed_ticks{0};             ///< Event duration x active other threads
  double growth_ticks{0};              ///< Sum of all upstream allocation durations
  double ramp_ticks{0};                ///< Sum over ramps of the ramp's duration
  double bystander_ticks{0};           ///< Sum over bystanders of their running time
  std::uint64_t ops_in_growth{0};
  std::uint64_t ops_outside{0};
  std::uint64_t ops_before{0};
  double before_ticks{0};  ///< Sum over bystanders of the time before the rampers started
  std::uint64_t slow_dropped{0};
  std::uint64_t events_by_non_worker{0};
  std::array<std::array<latency_hist, 2>, 2> hist;  ///< [ramper, bystander][allocate, return]
  std::size_t slabs_at_peak{0};
  std::size_t pinned_peak{0};
  std::size_t leaked{0};
};

/// The calls of @p o overlapping [e0, e1): the longest one's duration and the
/// summed overlap, in ticks.
std::pair<std::uint64_t, std::uint64_t> overlap_with(growth_thread_out const& o,
                                                     std::uint64_t e0,
                                                     std::uint64_t e1)
{
  auto it = std::partition_point(
    o.slow.begin(), o.slow.end(), [&](call_rec const& c) { return c.t1 <= e0; });
  std::uint64_t longest = 0;
  std::uint64_t overlap = 0;
  for (; it != o.slow.end() && it->t0 < e1; ++it) {
    longest = std::max(longest, it->t1 - it->t0);
    overlap += std::min(it->t1, e1) - std::max(it->t0, e0);
  }
  return {longest, overlap};
}

void analyse_ramp(std::vector<std::unique_ptr<growth_thread_out>> const& outs,
                  std::vector<upstream_event> const& events,
                  growth_accum& acc)
{
  auto const& ck = bench_clock();
  std::uint64_t const long_tick =
    static_cast<std::uint64_t>(static_cast<double>(long_event) * 1000.0 / ck.ns_per_tick);
  std::uint64_t begin = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t end   = 0;
  for (auto const& o : outs) {
    begin = std::min(begin, o->t_begin);
    end   = std::max(end, o->t_end);
    acc.slow_dropped += o->slow_dropped;
    std::size_t const role = o->ramper ? 0 : 1;
    acc.hist[role][0].merge(o->hist[0]);
    acc.hist[role][1].merge(o->hist[1]);
    if (!o->ramper) {
      acc.ops_in_growth += o->ops_in_growth;
      acc.ops_outside += o->ops_outside;
      acc.ops_before += o->ops_before;
      acc.bystander_ticks += static_cast<double>(o->t_end - o->t_begin);
    }
  }
  acc.ramp_ticks += static_cast<double>(end - begin);
  // Long upstream allocations inside the ramp, in time order.
  std::vector<upstream_event> long_events;
  for (auto const& e : events) {
    if (!e.is_alloc || e.t0 < begin || e.t1 > end) { continue; }  // initial slabs, teardown
    std::uint64_t const dur = e.t1 - e.t0;
    acc.event_ms.push_back(static_cast<double>(dur) * ck.ns_per_tick * 1e-6);
    acc.growth_ticks += static_cast<double>(dur);
    if (dur < long_tick) { continue; }
    acc.long_event_ms.push_back(static_cast<double>(dur) * ck.ns_per_tick * 1e-6);
    if (e.worker < 0 || static_cast<std::size_t>(e.worker) >= outs.size()) {
      ++acc.events_by_non_worker;
      continue;
    }
    long_events.push_back(e);
    // How much of this allocation the other running threads spent inside slow calls.
    for (std::size_t t = 0; t < outs.size(); ++t) {
      auto const& o = *outs[t];
      if (static_cast<int>(t) == e.worker || o.t_begin > e.t0 || o.t_end < e.t1) { continue; }
      acc.blocked_ticks += static_cast<double>(overlap_with(o, e.t0, e.t1).second);
      acc.exposed_ticks += static_cast<double>(dur);
    }
  }
  std::sort(long_events.begin(), long_events.end(), [](auto const& x, auto const& y) {
    return x.t0 < y.t0;
  });
  // Every slow call: did it contain an upstream allocation of its own thread
  // (a growing call), or only overlap those of other threads (a stall)?
  for (std::size_t t = 0; t < outs.size(); ++t) {
    for (call_rec const& c : outs[t]->slow) {
      auto it = std::partition_point(
        long_events.begin(), long_events.end(), [&](auto const& e) { return e.t1 <= c.t0; });
      std::size_t own    = 0;
      std::size_t others = 0;
      for (; it != long_events.end() && it->t0 < c.t1; ++it) {
        (it->worker == static_cast<int>(t) ? own : others)++;
      }
      double const ms = static_cast<double>(c.t1 - c.t0) * ck.ns_per_tick * 1e-6;
      if (own != 0) {
        acc.grower_call_ms.push_back(ms);
      } else if (others != 0) {
        acc.stall_ms.push_back(ms);
        acc.stall_events.push_back(static_cast<double>(others));
      }
    }
  }
}

struct growth_params {
  std::string upstream;
  geometry g{};
  unsigned threads{1};
  std::size_t blocks{8};
};

/// One ramp: the resource starts with one slab. "Rampers" (half the threads)
/// each grow a live set: two allocations and one return of a random earlier
/// allocation per step, so the resource has to grow again and again.
/// "Bystanders" (the other half) allocate and return k blocks in a loop, which
/// needs no new memory. Every call is timed; calls of at least 20 us are kept
/// with their start and end, to be matched against the upstream allocations
/// the adaptor recorded (with the thread that made them).
void run_ramp(growth_params const& p,
              unsigned ramp,
              std::size_t per_ramper_blocks,
              unsigned rampers,
              growth_accum& acc)
{
  auto env = make_env(p.upstream, p.g, 1);
  real_ops ops{env->mr, p.g.block_bytes};
  auto const& ck = bench_clock();
  std::uint64_t const slow_ticks =
    static_cast<std::uint64_t>(static_cast<double>(slow_us) * 1000.0 / ck.ns_per_tick);
  unsigned const n    = p.threads;
  std::size_t const k = p.blocks;
  std::atomic<bool> abort{false};
  spin_barrier bar(n, abort);
  std::atomic<unsigned> done{0};
  std::atomic<std::uint64_t> ramp_at{0};  ///< Tick at which the rampers start
  std::uint64_t const lead_ticks =
    static_cast<std::uint64_t>((g_opt.quick ? 10.0 : 20.0) * 1e6 / ck.ns_per_tick);
  std::vector<std::unique_ptr<growth_thread_out>> outs(n);
  for (unsigned t = 0; t < n; ++t) {
    outs[t]         = std::make_unique<growth_thread_out>();
    outs[t]->ramper = t < rampers;
    outs[t]->slow.reserve(std::size_t{1} << 18);
  }
  recorder_state const& rec = *env->rec;
  std::atomic<std::uint64_t> before_ticks{0};
  run_threads_on_cores(n, abort, /*init_cuda=*/true, [&](unsigned t) {
    growth_thread_out& o = *outs[t];
    if (o.ramper) {
      std::vector<real_ops::handle> held;
      held.reserve(per_ramper_blocks / k + 2);
      rng64 r{mix_seed(g_opt.seed, 9, t, ramp, k)};
      if (!bar.wait()) { return; }
      if (t == 0) { ramp_at.store(tick() + (n > rampers ? lead_ticks : 0)); }
      if (!bar.wait()) { return; }
      // The bystanders run alone first, for a rate without any growth.
      std::uint64_t const start = ramp_at.load();
      while (tick() < start) {
        cpu_relax();
      }
      o.t_begin = tick();
      while ((held.size() + 2) * k <= per_ramper_blocks) {
        for (int i = 0; i < 2; ++i) {
          std::uint64_t const t0 = tick();
          held.push_back(ops.alloc(k));
          std::uint64_t const t1 = tick();
          o.note(0, t0, t1, slow_ticks);
        }
        auto const victim = static_cast<std::size_t>(r.below(held.size()));
        std::swap(held[victim], held.back());
        std::uint64_t const t0 = tick();
        held.pop_back();
        std::uint64_t const t1 = tick();
        o.note(1, t0, t1, slow_ticks);
        if (abort.load(std::memory_order_relaxed)) { break; }
      }
      o.t_end = tick();
      done.fetch_add(1, std::memory_order_release);
      if (!bar.wait()) { return; }
      held.clear();
      (void)bar.wait();
    } else {
      if (!bar.wait()) { return; }
      if (!bar.wait()) { return; }
      std::uint64_t const start = ramp_at.load();
      std::uint64_t const first = tick();
      o.t_begin                 = start;
      while (done.load(std::memory_order_acquire) < rampers &&
             !abort.load(std::memory_order_relaxed)) {
        std::uint64_t const t0 = tick();
        auto h                 = ops.alloc(k);
        std::uint64_t const t1 = tick();
        h.reset();
        std::uint64_t const t2 = tick();
        if (t0 < start) {  // lead-in: the rampers have not started
          o.ops_before += 2;
          continue;
        }
        o.note(0, t0, t1, slow_ticks);
        o.note(1, t1, t2, slow_ticks);
        (rec.in_progress.load(std::memory_order_relaxed) != 0 ? o.ops_in_growth : o.ops_outside) +=
          2;
      }
      o.t_end = tick();
      before_ticks.fetch_add(start > first ? start - first : 0);
      if (!bar.wait()) { return; }
      (void)bar.wait();
    }
  });
  if (abort.load()) { throw std::runtime_error("measurement aborted"); }
  acc.before_ticks += static_cast<double>(before_ticks.load());
  analyse_ramp(outs, env->rec->snapshot_events(), acc);
  acc.slabs_at_peak = std::max(acc.slabs_at_peak, env->rec->snapshot_slabs().size());
  acc.pinned_peak   = std::max(acc.pinned_peak, env->rec->peak.load());
  env->close();
  acc.leaked += env->leaked_bytes;
}

std::string hist_json(latency_hist const& h)
{
  auto const& ck = bench_clock();
  json_obj o;
  o.num("p50", h.quantile(0.5) * ck.ns_per_tick)
    .num("p99", h.quantile(0.99) * ck.ns_per_tick)
    .num("p999", h.quantile(0.999) * ck.ns_per_tick)
    .num("max", h.count() == 0 ? nan_v : static_cast<double>(h.max()) * ck.ns_per_tick)
    .u64("n", h.count());
  return o.done();
}

std::string growth_header(growth_params const& p)
{
  json_obj o;
  o.str("family", "growth")
    .str("upstream", p.upstream)
    .str("geometry", p.g.name)
    .u64("threads", p.threads)
    .u64("blocks", p.blocks)
    .u64("seed", g_opt.seed);
  std::string s = o.done();
  s.pop_back();
  return s;
}

std::string run_growth(growth_params const& p)
{
  std::string const head = growth_header(p);
  try {
    unsigned const rampers    = p.threads == 1 ? 1 : p.threads / 2;
    unsigned const bystanders = p.threads - rampers;
    std::size_t const total   = budget_blocks(p.g);
    auto const fill = static_cast<std::size_t>(g_opt.fill_fraction * static_cast<double>(total));
    if (fill < (bystanders + 4 * rampers) * p.blocks + p.g.blocks_per_slab) {
      throw std::runtime_error("skipped (budget): the ramp does not fit the budget");
    }
    std::size_t const per_ramper = (fill - bystanders * p.blocks) / rampers;
    growth_accum acc;
    for (unsigned ramp = 0; ramp < g_opt.growth_ramps; ++ramp) {
      run_ramp(p, ramp, per_ramper, rampers, acc);
    }
    auto const& ck      = bench_clock();
    double const tick_s = ck.ns_per_tick * 1e-9;
    double const grow_s = acc.growth_ticks * tick_s;
    double const by_s   = acc.bystander_ticks * tick_s;
    // Bystander rates per thread: before the rampers started; during the ramp
    // while an upstream allocation was in progress (per second of such time);
    // and during the ramp otherwise.
    double const nb          = static_cast<double>(bystanders);
    double const before_s    = acc.before_ticks * tick_s;
    double const otherwise_s = by_s - grow_s * nb;
    double const rate_before =
      bystanders == 0 || before_s <= 0 ? nan_v : static_cast<double>(acc.ops_before) / before_s;
    double const rate_growing = bystanders == 0 || grow_s <= 0
                                  ? nan_v
                                  : static_cast<double>(acc.ops_in_growth) / (grow_s * nb);
    double const rate_idle    = bystanders == 0 || otherwise_s < 1e-3 * nb
                                  ? nan_v
                                  : static_cast<double>(acc.ops_outside) / otherwise_s;
    json_obj o;
    o.u64("rampers", rampers)
      .u64("bystanders", bystanders)
      .u64("ramps", g_opt.growth_ramps)
      .u64("per_ramper_blocks", per_ramper)
      .u64("events", acc.event_ms.size())
      .u64("long_events", acc.long_event_ms.size())
      .u64("events_by_non_worker", acc.events_by_non_worker)
      .num("event_ms_p50", percentile(acc.event_ms, 0.5))
      .num("event_ms_max", percentile(acc.event_ms, 1.0))
      .num("long_event_ms_p50", percentile(acc.long_event_ms, 0.5))
      .num("growth_s", grow_s)
      .num("ramp_s", acc.ramp_ticks * tick_s)
      .u64("stalls", acc.stall_ms.size())
      .num("stall_ms_p50", percentile(acc.stall_ms, 0.5))
      .num("stall_ms_p90", percentile(acc.stall_ms, 0.9))
      .num("stall_ms_max", percentile(acc.stall_ms, 1.0))
      .num("stall_events_p50", percentile(acc.stall_events, 0.5))
      .num("stall_events_max", percentile(acc.stall_events, 1.0))
      .num("blocked_fraction",
           acc.exposed_ticks > 0 ? acc.blocked_ticks / acc.exposed_ticks : nan_v)
      .num("grower_call_ms_p50", percentile(acc.grower_call_ms, 0.5))
      .num("grower_call_ms_max", percentile(acc.grower_call_ms, 1.0))
      .num("bystander_calls_per_s_before", rate_before)
      .num("bystander_calls_per_s_growing", rate_growing)
      .num("bystander_calls_per_s_otherwise", rate_idle)
      .u64("bystander_calls_growing", acc.ops_in_growth)
      .u64("bystander_calls_otherwise", acc.ops_outside)
      .u64("slow_calls_dropped", acc.slow_dropped)
      .u64("slabs_at_peak", acc.slabs_at_peak)
      .num("pinned_peak", static_cast<double>(acc.pinned_peak))
      .num("leaked_bytes", static_cast<double>(acc.leaked))
      .raw("ramper_alloc", hist_json(acc.hist[0][0]))
      .raw("ramper_return", hist_json(acc.hist[0][1]))
      .raw("bystander_alloc", hist_json(acc.hist[1][0]))
      .raw("bystander_return", hist_json(acc.hist[1][1]));
    return head + "," + o.done().substr(1);
  } catch (std::exception const& e) {
    json_obj o;
    o.str("error", describe_failure(e));
    return head + "," + o.done().substr(1);
  }
}

// ---------------------------------------------------------------------------
// Section 2: sparsity and releasability
// ---------------------------------------------------------------------------

enum class sp_kind : std::uint8_t { alloc, free_at, checkpoint };

struct sp_step {
  sp_kind kind;
  std::uint32_t arg;  ///< alloc: blocks; free_at: index into the live list; checkpoint: id
};

constexpr std::array<char const*, 7> sp_labels{
  "filled", "freed", "churn 25 %", "churn 50 %", "churn 75 %", "churn 100 %", "all freed"};

struct sp_trace {
  std::vector<sp_step> steps;
  std::size_t allocations{0};
  std::size_t churn_ops{0};
};

/// The trace of one thread, a function of (seed, thread, threads, geometry,
/// free fraction) only: fill to the thread's share of F x budget with
/// allocations of 1..64 blocks; free a random `free_fraction` of them; then
/// churn for N operations at that level (above the level: return a random
/// allocation, else allocate one of a random size), with checkpoints at each
/// quarter; finally return everything. Returns remove by swap with the last
/// entry of the live list, so indices are reproducible.
sp_trace build_sparsity_trace(unsigned t, unsigned threads, geometry const& g, double free_fraction)
{
  sp_trace tr;
  rng64 r{mix_seed(g_opt.seed,
                   11,
                   t,
                   threads * 1000 + static_cast<std::uint64_t>(free_fraction * 100),
                   g.block_bytes)};
  std::vector<std::uint32_t> live;
  std::size_t live_blocks = 0;
  auto alloc              = [&] {
    auto const n = static_cast<std::uint32_t>(1 + r.below(max_alloc));
    tr.steps.push_back({sp_kind::alloc, n});
    live.push_back(n);
    live_blocks += n;
    ++tr.allocations;
  };
  auto free_random = [&] {
    auto const i = static_cast<std::uint32_t>(r.below(live.size()));
    tr.steps.push_back({sp_kind::free_at, i});
    live_blocks -= live[i];
    live[i] = live.back();
    live.pop_back();
  };
  auto checkpoint = [&](std::uint32_t id) { tr.steps.push_back({sp_kind::checkpoint, id}); };

  auto const target =
    static_cast<std::size_t>(g_opt.fill_fraction * static_cast<double>(budget_blocks(g))) / threads;
  while (live_blocks + max_alloc <= target) {
    alloc();
  }
  std::size_t const filled = live.size();
  checkpoint(0);
  auto const to_free =
    static_cast<std::size_t>(std::llround(free_fraction * static_cast<double>(filled)));
  for (std::size_t i = 0; i < to_free && !live.empty(); ++i) {
    free_random();
  }
  checkpoint(1);
  std::size_t const level = live_blocks;
  // A multiple of 4, so that the last checkpoint is the end of the churn.
  tr.churn_ops = (std::max<std::size_t>(g_opt.churn_factor * filled, 64) + 3) / 4 * 4;
  for (std::size_t i = 0; i < tr.churn_ops; ++i) {
    if (live_blocks > level && !live.empty()) {
      free_random();
    } else {
      alloc();
    }
    if ((i + 1) % (tr.churn_ops / 4) == 0) {
      checkpoint(static_cast<std::uint32_t>(1 + (i + 1) / (tr.churn_ops / 4)));
    }
  }
  while (!live.empty()) {
    tr.steps.push_back({sp_kind::free_at, static_cast<std::uint32_t>(live.size() - 1)});
    live.pop_back();
  }
  checkpoint(6);
  return tr;
}

struct sp_thread {
  std::vector<real_ops::handle> live;
  std::vector<std::uint64_t> keys;  ///< Pattern key of each live allocation
  std::uint64_t serial{0};
  contig_rec contig;  ///< Multi-block allocations made since the previous checkpoint
};

struct sp_checkpoint {
  std::string label;
  double live_blocks{0};
  double live_allocations{0};
  double slabs_held{0};
  double releasable_slabs{0};          ///< Slabs with no live block
  double minimal_slabs{0};             ///< ceil(live blocks / blocks per slab)
  std::array<double, 11> occupancy{};  ///< [0]: empty; [k]: live share in ((k-1)/10, k/10]
  double bytes_held{0};
  double upstream_allocs{0};
  double upstream_frees{0};
  double upstream_free_bytes{0};         ///< Cumulative bytes the resource returned upstream
  double total_blocks{nan_v};            ///< get_total_blocks()
  double free_blocks{nan_v};             ///< get_free_blocks()
  double explicit_release_bytes{nan_v};  ///< Return value of the explicit release before this row
  double multi_allocs{0};
  double contiguous_allocs{0};
  double single_slab_allocs{0};
  api_stats api{};

  [[nodiscard]] std::string json() const
  {
    std::string occ = "[";
    for (std::size_t i = 0; i < occupancy.size(); ++i) {
      occ += (i == 0 ? "" : ",") + std::to_string(static_cast<long long>(occupancy[i]));
    }
    occ += "]";
    json_obj o;
    o.str("label", label)
      .num("live_blocks", live_blocks)
      .num("live_allocations", live_allocations)
      .num("slabs_held", slabs_held)
      .num("releasable_slabs", releasable_slabs)
      .num("minimal_slabs", minimal_slabs)
      .raw("occupancy", occ)
      .num("bytes_held", bytes_held)
      .num("upstream_allocs", upstream_allocs)
      .num("upstream_frees", upstream_frees)
      .num("upstream_free_bytes", upstream_free_bytes)
      .num("total_blocks", total_blocks)
      .num("free_blocks", free_blocks)
      .num("explicit_release_bytes", explicit_release_bytes)
      .num("multi_allocs", multi_allocs)
      .num("contiguous_allocs", contiguous_allocs)
      .num("single_slab_allocs", single_slab_allocs)
      .num("api_mapped_slabs", api.mapped_slabs)
      .num("api_free_slabs", api.free_slabs)
      .num("api_slabs_grown", api.slabs_grown)
      .num("api_slabs_released", api.slabs_released)
      .num("api_bytes_held", api.bytes_held);
    return o.done();
  }
};

/// Taken by thread 0 while every thread is parked on the barrier.
sp_checkpoint probe_sparsity(fs_env& env,
                             std::vector<std::unique_ptr<sp_thread>>& threads,
                             std::string label,
                             bool take_contig)
{
  sp_checkpoint cp;
  cp.label         = std::move(label);
  auto const slabs = env.rec->snapshot_slabs();
  std::vector<std::size_t> live_in(slabs.size(), 0);
  for (auto const& th : threads) {
    cp.live_allocations += static_cast<double>(th->live.size());
    for (auto const& h : th->live) {
      for (std::byte const* b : real_ops::blocks(h)) {
        slab_range const* const s = slab_of(slabs, reinterpret_cast<std::uintptr_t>(b));
        if (s == nullptr) { throw std::runtime_error("a live block lies in no recorded slab"); }
        ++live_in[static_cast<std::size_t>(s - slabs.data())];
        cp.live_blocks += 1;
      }
    }
    if (take_contig) {
      cp.multi_allocs += static_cast<double>(th->contig.multi);
      cp.contiguous_allocs += static_cast<double>(th->contig.contiguous);
      cp.single_slab_allocs += static_cast<double>(count_single_slab(th->contig, slabs));
      th->contig.clear();
    }
  }
  std::size_t const per_slab = env.g.blocks_per_slab;
  for (std::size_t const n : live_in) {
    if (n == 0) {
      cp.releasable_slabs += 1;
      cp.occupancy[0] += 1;
    } else {
      std::size_t const decile = std::min<std::size_t>(10, (n * 10 + per_slab - 1) / per_slab);
      cp.occupancy[decile] += 1;
    }
  }
  cp.slabs_held          = static_cast<double>(slabs.size());
  cp.minimal_slabs       = std::ceil(cp.live_blocks / static_cast<double>(per_slab));
  cp.bytes_held          = static_cast<double>(env.rec->held.load());
  cp.upstream_allocs     = static_cast<double>(env.rec->allocs.load());
  cp.upstream_frees      = static_cast<double>(env.rec->frees.load());
  cp.upstream_free_bytes = static_cast<double>(env.rec->free_bytes.load());
  cp.total_blocks        = static_cast<double>(env.mr->get_total_blocks());
  cp.free_blocks         = static_cast<double>(env.mr->get_free_blocks());
  cp.api                 = read_api_stats(*env.mr);
  return cp;
}

struct sparsity_params {
  std::string upstream;
  geometry g{};
  unsigned threads{1};
  double free_fraction{0.5};
};

std::string run_sparsity(sparsity_params const& p)
{
  json_obj ho;
  ho.str("family", "sparsity")
    .str("upstream", p.upstream)
    .str("geometry", p.g.name)
    .u64("threads", p.threads)
    .num("free_fraction", p.free_fraction)
    .num("fill_fraction", g_opt.fill_fraction)
    .u64("blocks_per_slab", p.g.blocks_per_slab)
    .u64("block_bytes", p.g.block_bytes)
    .u64("seed", g_opt.seed);
  std::string head = ho.done();
  head.pop_back();
  try {
    unsigned const n = p.threads;
    std::vector<sp_trace> traces;
    std::size_t churn_ops = 0;
    for (unsigned t = 0; t < n; ++t) {
      traces.push_back(build_sparsity_trace(t, n, p.g, p.free_fraction));
      churn_ops += traces.back().churn_ops;
    }
    auto env = make_env(p.upstream, p.g, 1);
    real_ops ops{env->mr, p.g.block_bytes};
    std::vector<std::unique_ptr<sp_thread>> threads(n);
    for (unsigned t = 0; t < n; ++t) {
      threads[t] = std::make_unique<sp_thread>();
      threads[t]->live.reserve(traces[t].allocations);
      threads[t]->keys.reserve(traces[t].allocations);
      threads[t]->contig.prepare(p.g.block_bytes, traces[t].allocations);
    }
    std::vector<sp_checkpoint> cps;
    std::atomic<bool> abort{false};
    spin_barrier bar(n, abort);
    run_threads_on_cores(n, abort, /*init_cuda=*/true, [&](unsigned t) {
      sp_thread& me = *threads[t];
      for (sp_step const& s : traces[t].steps) {
        switch (s.kind) {
          case sp_kind::alloc: {
            me.live.push_back(ops.alloc(s.arg));
            auto const blocks = real_ops::blocks(me.live.back());
            if (blocks.size() != s.arg) {
              throw std::runtime_error("allocation has the wrong size");
            }
            me.contig.inspect(blocks);
            // One pattern word per block, checked when the allocation is returned.
            std::uint64_t const key = pattern_key(t, me.serial++);
            me.keys.push_back(key);
            for (std::size_t j = 0; j < blocks.size(); ++j) {
              std::uint64_t const word = key + j;
              std::memcpy(blocks[j], &word, sizeof(word));
            }
            break;
          }
          case sp_kind::free_at: {
            auto const blocks = real_ops::blocks(me.live[s.arg]);
            for (std::size_t j = 0; j < blocks.size(); ++j) {
              std::uint64_t word = 0;
              std::memcpy(&word, blocks[j], sizeof(word));
              if (word != me.keys[s.arg] + j) {
                throw std::runtime_error("a live block's pattern word changed (handed out twice)");
              }
            }
            std::swap(me.live[s.arg], me.live.back());
            std::swap(me.keys[s.arg], me.keys.back());
            me.live.pop_back();
            me.keys.pop_back();
            break;
          }
          case sp_kind::checkpoint: {
            if (!bar.wait()) { return; }
            if (t == 0) {
              cps.push_back(probe_sparsity(*env, threads, sp_labels[s.arg], true));
              // After the churn and after everything was returned: an explicit
              // release, where the resource has one.
              if (api_has_release && (s.arg == 5 || s.arg == 6)) {
                double const released = explicit_release(*env->mr, 0);
                cps.push_back(probe_sparsity(
                  *env, threads, std::string(sp_labels[s.arg]) + " + release", false));
                cps.back().explicit_release_bytes = released;
              }
            }
            if (!bar.wait()) { return; }
            break;
          }
        }
      }
    });
    if (abort.load()) { throw std::runtime_error("measurement aborted"); }
    double const freed_before_close = static_cast<double>(env->rec->free_bytes.load());
    double const held_before_close  = static_cast<double>(env->rec->held.load());
    double const pinned_peak        = static_cast<double>(env->rec->peak.load());
    env->close();
    std::vector<std::string> rows;
    for (auto const& cp : cps) {
      rows.push_back(cp.json());
    }
    json_obj o;
    o.u64("churn_ops", churn_ops)
      .num("returned_before_destruction_bytes", freed_before_close)
      .num("held_at_destruction_bytes", held_before_close)
      .num("leaked_bytes", static_cast<double>(env->leaked_bytes))
      .num("pinned_peak", pinned_peak)
      .raw("checkpoints", json_array(rows));
    return head + "," + o.done().substr(1);
  } catch (std::exception const& e) {
    json_obj o;
    o.str("error", describe_failure(e));
    return head + "," + o.done().substr(1);
  }
}

// ---------------------------------------------------------------------------
// Cap test: which exception surfaces when a limit binds
// ---------------------------------------------------------------------------

/// Allocates through the resource until a deliberately low limit binds, and
/// records the dynamic type of the exception that reaches the caller: the
/// adaptor's own cap (budget_cap_exceeded) must not hide the upstream's
/// exhaustion type (U2: pinned_host_pool_exhausted), nor the other way round.
/// Small geometry; at most 64 MiB + one pool step are pinned.
std::string run_cap_test(std::string const& upstream, bool pool_limit)
{
  geometry const g = geom_small;
  json_obj ho;
  ho.str("family", "captest")
    .str("upstream", upstream)
    .str("limit", pool_limit ? "upstream pool max_pool_size" : "recording adaptor byte cap");
  std::string head = ho.done();
  head.pop_back();
  try {
    std::size_t const adaptor_cap = pool_limit ? 0 : 16 * MiB;
    std::size_t const pool_max    = pool_limit ? 2 * pool_chunk : 0;
    std::size_t const stop_after  = pool_limit ? 4 * pool_chunk : 64 * MiB;  // never reached
    auto env                      = make_env(upstream, g, 1, adaptor_cap, pool_max);
    real_ops ops{env->mr, g.block_bytes};
    std::vector<real_ops::handle> held;
    held.reserve(stop_after / (8 * g.block_bytes) + 1);
    std::string type = "none";
    std::string what;
    try {
      while (held.size() * 8 * g.block_bytes < stop_after) {
        held.push_back(ops.alloc(8));
      }
    } catch (std::exception const& e) {
      type = demangle(typeid(e).name());
      what = e.what();
    }
    double const held_at_failure = static_cast<double>(env->rec->held.load());
    std::size_t const live       = held.size();
    held.clear();
    bool usable = false;
    try {
      auto h = ops.alloc(8);
      usable = h != nullptr && h->size() == 8;
    } catch (std::exception const&) {
    }
    env->close();
    json_obj o;
    o.str("exception_type", type)
      .str("what", what)
      .u64("allocations_before_failure", live)
      .num("upstream_bytes_held_at_failure", held_at_failure)
      .num("adaptor_cap_bytes", static_cast<double>(adaptor_cap))
      .num("pool_max_bytes", static_cast<double>(pool_max))
      .str("resource_usable_afterwards", usable ? "yes" : "no")
      .num("leaked_bytes", static_cast<double>(env->leaked_bytes));
    return head + "," + o.done().substr(1);
  } catch (std::exception const& e) {
    json_obj o;
    o.str("error", describe_failure(e));
    return head + "," + o.done().substr(1);
  }
}

std::vector<std::string> run_cap_section()
{
  std::vector<std::string> records;
  for (auto const& up : g_opt.upstreams) {
    records.push_back(run_cap_test(up, false));
    if (up == "U2") { records.push_back(run_cap_test(up, true)); }
  }
  std::printf("[captest] %zu case(s)\n", records.size());
  return records;
}

// ---------------------------------------------------------------------------
// Context, sections, main
// ---------------------------------------------------------------------------

std::string geometry_json(geometry const& g)
{
  json_obj o;
  o.str("name", g.name)
    .u64("block_bytes", g.block_bytes)
    .u64("blocks_per_slab", g.blocks_per_slab)
    .u64("slab_bytes", g.slab_bytes())
    .u64("budget_slabs", budget_slabs(g))
    .u64("budget_blocks", budget_blocks(g))
    .u64("upstream_cap_bytes", upstream_cap(g))
    .u64("pool_cap_bytes", pool_cap(g));
  return o.done();
}

std::string summary_json()
{
  json_obj o;
  o.u64("peak_held_bytes", g_peak_held.load())
    .u64("peak_pool_reserved_bytes", g_peak_pool_reserved.load())
    .u64("total_upstream_bytes", g_total_upstream_bytes.load())
    .u64("cap_hits", g_cap_hits.load());
  return o.done();
}

std::string context_json()
{
  auto const& ck   = bench_clock();
  std::string cpus = "[";
  for (auto const& c : cpus_by_speed()) {
    if (cpus.size() > 1) { cpus += ","; }
    cpus += "{\"cpu\":" + std::to_string(c.cpu) + ",\"khz\":" + std::to_string(c.khz) + "}";
  }
  cpus += "]";
  struct rlimit rl{};
  (void)::getrlimit(RLIMIT_MEMLOCK, &rl);
  int runtime = 0, driver = 0, devices = 0;
  (void)cudaRuntimeGetVersion(&runtime);
  (void)cudaDriverGetVersion(&driver);
  (void)cudaGetDeviceCount(&devices);
  std::string gpu;
  if (devices > 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) { gpu = prop.name; }
  }
  (void)cudaGetLastError();
  host_memory_space_config const defaults{};
  std::vector<std::string> geoms;
  if (g_budget_bytes != 0) {
    for (auto const& name : g_opt.geometries) {
      geoms.push_back(geometry_json(find_geometry(name)));
    }
  }
  auto join = [](std::vector<std::string> const& v) {
    std::string s;
    for (auto const& x : v) {
      s += (s.empty() ? "" : ",") + x;
    }
    return s;
  };
  json_obj o;
  o.raw("cpus", cpus)
    .str("cpu_map", cpu_map_string())
    .str("clock", clock_name)
    .num("clock_hz", ck.hz)
    .num("clock_overhead_ns", ck.overhead_ns)
    .num("clock_overhead_slow_ns", ck.overhead_slow_ns)
    .num("clock_resolution_ns", ck.resolution_ns)
    .str("rlimit_memlock", rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string(rl.rlim_cur))
    .u64("cuda_runtime", static_cast<std::uint64_t>(runtime))
    .u64("cuda_driver", static_cast<std::uint64_t>(driver))
    .u64("gpus", static_cast<std::uint64_t>(devices))
    .str("gpu0", gpu)
    .u64("numa_node", static_cast<std::uint64_t>(any_node()))
    .num("mem_available_bytes", meminfo_bytes("MemAvailable:"))
    .num("mem_total_bytes", meminfo_bytes("MemTotal:"))
    .num("budget_gib", g_opt.budget_gib)
    .u64("budget_bytes", g_budget_bytes)
    .num("hard_max_budget_gib", hard_max_budget)
    .raw("geometries", "[" + join(geoms) + "]")
    .str("upstreams", join(g_opt.upstreams))
    .str("u1",
         "make_default_host_memory_resource(numa node, capacity, make_portable = false): "
         "numa_region_pinned_host_memory_resource")
    .str("u2", "pinned_host_mempool_resource, initial_pool_size 0, max_pool_size = pool cap")
    .u64("seed", g_opt.seed)
    .num("window_ms", g_opt.window_ms)
    .num("warmup_ms", g_opt.warmup_ms)
    .num("latency_ms", g_opt.latency_ms)
    .num("latency_cap_ms", g_opt.latency_cap_ms)
    .u64("min_samples", g_opt.min_samples)
    .u64("min_steps", g_opt.min_steps)
    .u64("reps", g_opt.reps)
    .u64("mix_slots", g_opt.mix_slots)
    .u64("max_alloc_blocks", max_alloc)
    .u64("ring_capacity_blocks", g_opt.ring_capacity)
    .u64("contig_steps", g_opt.contig_steps)
    .u64("growth_ramps", g_opt.growth_ramps)
    .num("fill_fraction", g_opt.fill_fraction)
    .u64("churn_factor", g_opt.churn_factor)
    .u64("slow_call_us", slow_us)
    .u64("long_event_us", long_event)
    .u64("sample_one_in", sample_one)
    .str("quick", g_opt.quick ? "yes" : "no")
    .str("matrix", g_opt.full_matrix ? "full" : "default")
    .str("api_release_free_slabs", api_has_release ? "yes" : "no")
    .str("api_stats", api_has_stats ? "yes" : "no")
    .u64("default_block_size", defaults.block_size)
    .u64("default_pool_size", defaults.pool_size)
    .u64("default_initial_number_pools", defaults.initial_number_pools);
  return o.done();
}

void progress(char const* section,
              std::size_t i,
              std::size_t n,
              std::string const& what,
              double s,
              std::string const& record)
{
  bool const skipped = record.find("skipped (budget)") != std::string::npos;
  bool const failed  = !skipped && record.find("\"error\"") != std::string::npos;
  std::printf("[%s %zu/%zu] %-44s %6.2f s%s\n",
              section,
              i,
              n,
              what.c_str(),
              s,
              skipped ? "  skipped (budget)" : (failed ? "  ERROR" : ""));
  std::fflush(stdout);
}

std::vector<std::string> run_growth_section()
{
  std::vector<growth_params> cells;
  for (auto const& gname : g_opt.geometries) {
    for (auto const& up : g_opt.upstreams) {
      for (unsigned const n : usable_threads(g_opt.threads)) {
        cells.push_back({up, find_geometry(gname), n, 8});
      }
    }
  }
  std::vector<std::string> records;
  for (std::size_t i = 0; i < cells.size(); ++i) {
    auto const& c  = cells[i];
    auto const t0  = std::chrono::steady_clock::now();
    std::string r  = run_growth(c);
    double const s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    progress("growth",
             i + 1,
             cells.size(),
             c.upstream + " " + c.g.name + " t:" + std::to_string(c.threads),
             s,
             r);
    records.push_back(std::move(r));
  }
  return records;
}

std::vector<std::string> run_sparsity_section()
{
  std::vector<sparsity_params> cells;
  for (auto const& gname : g_opt.geometries) {
    for (auto const& up : g_opt.upstreams) {
      for (unsigned const n : usable_threads(g_opt.sparsity_threads)) {
        for (double const f : {0.5, 0.75, 0.9}) {
          cells.push_back({up, find_geometry(gname), n, f});
        }
      }
    }
  }
  std::vector<std::string> records;
  for (std::size_t i = 0; i < cells.size(); ++i) {
    auto const& c  = cells[i];
    auto const t0  = std::chrono::steady_clock::now();
    std::string r  = run_sparsity(c);
    double const s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char what[96];
    std::snprintf(what,
                  sizeof(what),
                  "%s %s t:%u free %.0f %%",
                  c.upstream.c_str(),
                  c.g.name,
                  c.threads,
                  100 * c.free_fraction);
    progress("sparsity", i + 1, cells.size(), what, s, r);
    records.push_back(std::move(r));
  }
  return records;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    parse_options(argc, argv);
    for (auto const& name : g_opt.geometries) {
      (void)find_geometry(name);
    }
  } catch (std::exception const& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  bool tp       = false;
  bool growth   = false;
  bool sparsity = false;
  bool captest  = false;
  bool context  = false;
  for (auto const& name : split_list(g_opt.section)) {
    bool const all = name == "all";
    if (!all && name != "throughput" && name != "growth" && name != "sparsity" &&
        name != "captest" && name != "context") {
      std::fprintf(stderr,
                   "error: --section takes a comma list of throughput, growth, sparsity, captest,"
                   " or all, or context\n");
      return 2;
    }
    tp       = tp || all || name == "throughput";
    growth   = growth || all || name == "growth";
    sparsity = sparsity || all || name == "sparsity";
    captest  = captest || all || name == "captest";
    context  = context || name == "context";
  }
  // Machine safety first: nothing is pinned before the budget is accepted.
  std::string const refusal = check_budget();
  if (context) {
    std::printf("%s\n", context_json().c_str());
    return 0;
  }
  std::printf(
    "MemAvailable %.2f GiB; budget for live + reserved pinned bytes %.2f GiB (limit: a"
    " quarter of MemAvailable = %.2f GiB, hard maximum %.0f GiB)\n",
    g_mem_available / static_cast<double>(GiB),
    g_opt.budget_gib,
    g_mem_available / 4.0 / static_cast<double>(GiB),
    hard_max_budget);
  if (!refusal.empty()) {
    std::fprintf(stderr, "error: refusing to run: %s\n", refusal.c_str());
    return 3;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
      !pinned_host_mempool_resource::is_supported()) {
    std::fprintf(stderr, "error: needs a GPU with host-NUMA memory pool support\n");
    return 2;
  }
  auto const& ck = bench_clock();
  for (auto const& name : g_opt.geometries) {
    geometry const g = find_geometry(name);
    std::printf(
      "geometry %-5s: %zu KiB blocks x %zu per slab (%zu MiB slabs); budget %zu slabs ="
      " %zu blocks; upstream cap %zu MiB\n",
      g.name,
      g.block_bytes / KiB,
      g.blocks_per_slab,
      g.slab_bytes() / MiB,
      budget_slabs(g),
      budget_blocks(g),
      upstream_cap(g) / MiB);
  }
  std::printf("CPUs, fastest first (threads pinned in this order): %s\n", cpu_map_string().c_str());
  std::printf("clock %s: read cost %.1f ns fastest CPU / %.1f ns slowest CPU, resolution %.1f ns\n",
              clock_name,
              ck.overhead_ns,
              ck.overhead_slow_ns,
              ck.resolution_ns);
  std::printf("seed 0x%llx; additive API: release_free_slabs %s, stats %s\n",
              static_cast<unsigned long long>(g_opt.seed),
              api_has_release ? "yes" : "n/a",
              api_has_stats ? "yes" : "n/a");
  std::fflush(stdout);

  int rc = 0;
  try {
    if (tp) {
      benchmark::Initialize(&argc, argv);
      if (benchmark::ReportUnrecognizedArguments(argc, argv)) { return 2; }
      benchmark::AddCustomContext("fs_context", context_json());
      register_throughput();
      benchmark::RunSpecifiedBenchmarks();
      benchmark::Shutdown();
    }
    std::vector<std::string> records;
    if (growth) {
      for (auto& r : run_growth_section()) {
        records.push_back(std::move(r));
      }
    }
    if (sparsity) {
      for (auto& r : run_sparsity_section()) {
        records.push_back(std::move(r));
      }
    }
    if (captest) {
      for (auto& r : run_cap_section()) {
        records.push_back(std::move(r));
      }
    }
    if (growth || sparsity || captest) {
      std::string const doc = "{\"context\":" + context_json() +
                              ",\n\"summary\":" + summary_json() +
                              ",\n\"records\":" + json_array(records) + "}\n";
      if (g_opt.json_out.empty()) {
        std::fputs(doc.c_str(), stdout);
      } else {
        std::FILE* f = std::fopen(g_opt.json_out.c_str(), "w");
        if (f == nullptr) {
          std::fprintf(stderr, "cannot write %s\n", g_opt.json_out.c_str());
          rc = 1;
        } else {
          std::fputs(doc.c_str(), f);
          std::fclose(f);
        }
      }
    }
  } catch (std::exception const& e) {
    std::fprintf(stderr, "error: %s\n", describe_failure(e).c_str());
    rc = 1;
  }
  std::printf("FS_SUMMARY:%s\n", summary_json().c_str());
  std::printf(
    "peak pinned bytes held from upstreams at once: %.1f MiB (budget %.1f MiB); CUDA"
    " pool reserved at most %.1f MiB; upstream cap hits: %llu\n",
    static_cast<double>(g_peak_held.load()) / static_cast<double>(MiB),
    static_cast<double>(g_budget_bytes) / static_cast<double>(MiB),
    static_cast<double>(g_peak_pool_reserved.load()) / static_cast<double>(MiB),
    static_cast<unsigned long long>(g_cap_hits.load()));
  return rc;
}
