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
 * Pinned host allocator benchmarks: throughput / latency (Google Benchmark),
 * peak memory and fragmentation (deterministic trace drivers, JSON output).
 *
 * Allocators: A = pinned_host_tcache_resource (same_stream_reuse), A2 = the
 * same with event_per_free, B / B2 = numa_pinned_host_tcache_resource with
 * pinned_threads / migrating_threads, C = small_pinned_host_memory_resource
 * (pools only <= 8 KiB, so it runs only workloads within that range), D =
 * pinned_host_mempool_resource (cudaMemPool), E = malloc/free (not pinned).
 *
 * Sections (--section=throughput|memory|context|all) and the measurement
 * methods are described in benchmark/README.md; the runner is
 * scripts/run_pinned_allocator_benchmarks.py.
 */

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/detail/pinned_host_tcache_size_classes.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_pinned_host_tcache_resource.hpp>
#include <cucascade/memory/pinned_host_mempool_resource.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>
#include <cucascade/memory/small_pinned_host_memory_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>
#include <dlfcn.h>
#include <malloc.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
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
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using cucascade::memory::fixed_size_host_memory_resource;
using cucascade::memory::numa_pinned_host_tcache_config;
using cucascade::memory::numa_pinned_host_tcache_resource;
using cucascade::memory::numa_thread_policy;
using cucascade::memory::pinned_host_mempool_config;
using cucascade::memory::pinned_host_mempool_resource;
using cucascade::memory::pinned_host_pool_exhausted;
using cucascade::memory::pinned_host_tcache_config;
using cucascade::memory::pinned_host_tcache_resource;
using cucascade::memory::pinned_host_tcache_stats;
using cucascade::memory::small_pinned_host_memory_resource;
using cucascade::memory::tcache_stream_policy;
namespace tc = cucascade::memory::detail::tcache;

constexpr std::size_t KiB          = std::size_t{1} << 10;
constexpr std::size_t MiB          = std::size_t{1} << 20;
constexpr std::size_t GiB          = std::size_t{1} << 30;
constexpr std::size_t burst_k      = 256;  ///< Burst workload: K allocations, then K frees
constexpr std::size_t cycle_ring   = 16;   ///< Stream cycling: streams per thread
constexpr std::size_t cycle_pairs  = 32;   ///< Stream cycling: pairs per stream visit
constexpr std::uint64_t sample_one = 64;   ///< One call of each kind in this many is timed
constexpr std::size_t max_reps     = 32;
constexpr double nan_v             = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t small_limit  = small_pinned_host_memory_resource::MAX_SLAB_SIZE;

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct options {
  std::string section{"all"};
  bool quick{false};
  std::vector<unsigned> threads{1, 2, 4, 8, 16, 20};
  std::vector<unsigned> mem_threads{1, 8, 20};
  double window_ms{200};
  double warmup_ms{50};
  double latency_ms{100};
  unsigned reps{5};
  std::uint64_t seed{0x5EED2026ULL};
  std::size_t max_pinned{2 * GiB};
  std::size_t mix_slots{1024};
  std::size_t cross_batch{32};
  std::size_t ring_capacity{1024};
  std::size_t validate_blocks{256};
  std::uint64_t min_steps{32};       ///< Steps per window at least (slow allocators)
  std::uint64_t min_samples{10000};  ///< Latency samples per kind wanted
  double latency_cap_ms{1000};       ///< Longest total latency window
  std::string json_out;
  std::string only;  ///< Memory section: comma list of family names to run (empty: all)
  int child_exp{-1};
  std::vector<std::string> forwarded;  ///< Own options, passed on to child processes
};

options g_opt;

bool starts_with(std::string const& s, char const* prefix) { return s.rfind(prefix, 0) == 0; }

std::vector<unsigned> parse_unsigned_list(std::string const& s)
{
  std::vector<unsigned> out;
  std::size_t pos = 0;
  while (pos < s.size()) {
    std::size_t const comma = s.find(',', pos);
    std::string const item =
      s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!item.empty()) { out.push_back(static_cast<unsigned>(std::stoul(item))); }
    if (comma == std::string::npos) { break; }
    pos = comma + 1;
  }
  return out;
}

std::size_t parse_bytes(std::string const& s)
{
  std::size_t idx  = 0;
  double const v   = std::stod(s, &idx);
  double mult      = 1;
  std::string unit = s.substr(idx);
  if (unit == "K" || unit == "KiB") { mult = static_cast<double>(KiB); }
  if (unit == "M" || unit == "MiB") { mult = static_cast<double>(MiB); }
  if (unit == "G" || unit == "GiB") { mult = static_cast<double>(GiB); }
  return static_cast<std::size_t>(v * mult);
}

/// Removes this program's options from argv (the rest goes to Google Benchmark).
void parse_options(int& argc, char** argv)
{
  for (int i = 1; i < argc; ++i) {
    if (std::string{argv[i]} == "--quick") {
      g_opt.quick          = true;
      g_opt.threads        = {1, 8, 20};
      g_opt.mem_threads    = {1, 8};
      g_opt.window_ms      = 50;
      g_opt.warmup_ms      = 20;
      g_opt.latency_ms     = 20;
      g_opt.latency_cap_ms = 60;
      g_opt.min_samples    = 2000;
      g_opt.min_steps      = 8;
      g_opt.reps           = 3;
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
    } else if (starts_with(a, "--threads=")) {
      g_opt.threads = parse_unsigned_list(value("--threads="));
    } else if (starts_with(a, "--mem-threads=")) {
      g_opt.mem_threads = parse_unsigned_list(value("--mem-threads="));
    } else if (starts_with(a, "--window-ms=")) {
      g_opt.window_ms = std::stod(value("--window-ms="));
    } else if (starts_with(a, "--min-steps=")) {
      g_opt.min_steps = std::stoull(value("--min-steps="));
    } else if (starts_with(a, "--min-samples=")) {
      g_opt.min_samples = std::stoull(value("--min-samples="));
    } else if (starts_with(a, "--latency-cap-ms=")) {
      g_opt.latency_cap_ms = std::stod(value("--latency-cap-ms="));
    } else if (starts_with(a, "--latency-ms=")) {
      g_opt.latency_ms = std::stod(value("--latency-ms="));
    } else if (starts_with(a, "--warmup-ms=")) {
      g_opt.warmup_ms = std::stod(value("--warmup-ms="));
    } else if (starts_with(a, "--reps=")) {
      g_opt.reps = static_cast<unsigned>(std::stoul(value("--reps=")));
    } else if (starts_with(a, "--seed=")) {
      g_opt.seed = std::stoull(value("--seed="), nullptr, 0);
    } else if (starts_with(a, "--max-pinned-bytes=")) {
      g_opt.max_pinned = parse_bytes(value("--max-pinned-bytes="));
    } else if (starts_with(a, "--mix-slots=")) {
      g_opt.mix_slots = static_cast<std::size_t>(std::stoull(value("--mix-slots=")));
    } else if (starts_with(a, "--cross-batch=")) {
      g_opt.cross_batch = static_cast<std::size_t>(std::stoull(value("--cross-batch=")));
    } else if (starts_with(a, "--ring-capacity=")) {
      g_opt.ring_capacity = static_cast<std::size_t>(std::stoull(value("--ring-capacity=")));
    } else if (starts_with(a, "--json-out=")) {
      g_opt.json_out = value("--json-out=");
    } else if (starts_with(a, "--only=")) {
      g_opt.only = value("--only=");
    } else if (starts_with(a, "--child-exp=")) {
      g_opt.child_exp = std::stoi(value("--child-exp="));
    } else {
      mine = false;
    }
    if (mine) {
      if (!starts_with(a, "--child-exp=") && !starts_with(a, "--json-out=")) {
        g_opt.forwarded.push_back(a);
      }
    } else {
      argv[out++] = argv[i];
    }
  }
  argc = out;
  if (g_opt.reps == 0 || g_opt.reps > max_reps) {
    throw std::invalid_argument("--reps must be in [1, 32]");
  }
  if (g_opt.ring_capacity < 2 || !std::has_single_bit(g_opt.ring_capacity) ||
      g_opt.cross_batch == 0 || g_opt.cross_batch > g_opt.ring_capacity) {
    throw std::invalid_argument(
      "--ring-capacity must be a power of two >= 2 and --cross-batch in [1, capacity]");
  }
}

// ---------------------------------------------------------------------------
// Clock, latency histogram
// ---------------------------------------------------------------------------

#if defined(__aarch64__)
inline std::uint64_t tick() noexcept
{
  std::uint64_t v;
  asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) : : "memory");
  return v;
}
inline void cpu_relax() noexcept { asm volatile("yield" : : : "memory"); }
double counter_hz()
{
  std::uint64_t f;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return static_cast<double>(f);
}
constexpr char const* clock_name = "cntvct_el0 (isb; mrs)";
#elif defined(__x86_64__)
inline std::uint64_t tick() noexcept
{
  unsigned aux;
  std::uint64_t const v = __rdtscp(&aux);
  _mm_lfence();
  return v;
}
inline void cpu_relax() noexcept { _mm_pause(); }
double counter_hz()
{
  auto const c0 = tick();
  auto const s0 = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds{50});
  auto const c1 = tick();
  auto const s1 = std::chrono::steady_clock::now();
  return static_cast<double>(c1 - c0) / std::chrono::duration<double>(s1 - s0).count();
}
constexpr char const* clock_name = "rdtscp + lfence (calibrated against steady_clock)";
#else
inline std::uint64_t tick() noexcept
{
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
}
inline void cpu_relax() noexcept { std::this_thread::yield(); }
double counter_hz() { return 1e9; }
constexpr char const* clock_name = "std::chrono::steady_clock";
#endif

struct clock_info {
  double hz{};
  double ns_per_tick{};
  double overhead_ns{};       ///< Median back-to-back read cost on the fastest CPU
  double overhead_slow_ns{};  ///< The same on the slowest CPU
  double period_ns{};         ///< One counter period (nominal frequency)
  double resolution_ns{};     ///< Smallest non-zero back-to-back difference (the counter's step)
};

void pin_to(std::size_t cpu);
struct cpu_entry;
std::vector<cpu_entry> const& cpus_by_speed();
std::size_t cpu_of(cpu_entry const& c);

/// Median and smallest non-zero back-to-back difference of two clock reads,
/// in ticks, on @p cpu (or unpinned if negative).
struct read_cost {
  double median;
  double min_step;
};

read_cost clock_read_cost(long cpu)
{
  read_cost out{};
  std::thread th([&] {
    if (cpu >= 0) { pin_to(static_cast<std::size_t>(cpu)); }
    std::vector<std::uint64_t> d(200000);
    for (auto& x : d) {
      std::uint64_t const a = tick();
      std::uint64_t const b = tick();
      x                     = b - a;
    }
    std::sort(d.begin(), d.end());
    auto const nz = std::upper_bound(d.begin(), d.end(), std::uint64_t{0});
    out           = {static_cast<double>(d[d.size() / 2]),
           nz == d.end() ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(*nz)};
  });
  th.join();
  return out;
}

clock_info const& bench_clock()
{
  static clock_info const info = [] {
    clock_info c;
    c.hz               = counter_hz();
    c.ns_per_tick      = 1e9 / c.hz;
    c.period_ns        = c.ns_per_tick;
    auto const& cpus   = cpus_by_speed();
    long const fast    = cpus.empty() ? -1 : static_cast<long>(cpu_of(cpus.front()));
    long const slow    = cpus.empty() ? -1 : static_cast<long>(cpu_of(cpus.back()));
    auto const f       = clock_read_cost(fast);
    auto const sl      = clock_read_cost(slow);
    c.overhead_ns      = f.median * c.ns_per_tick;
    c.resolution_ns    = f.min_step * c.ns_per_tick;
    c.overhead_slow_ns = sl.median * c.ns_per_tick;
    return c;
  }();
  return info;
}

/// Log-linear histogram of tick counts: exact below 32, else 32 buckets per
/// power of two (<= 3.1 % bucket width), exact maximum.
class latency_hist {
 public:
  static constexpr unsigned sub_bits = 5;
  static constexpr unsigned sub      = 1U << sub_bits;
  static constexpr unsigned buckets  = (64 - sub_bits + 1) * sub;

  void add(std::uint64_t v) noexcept
  {
    ++_counts[index(v)];
    _max = v > _max ? v : _max;
    ++_n;
  }
  void merge(latency_hist const& o) noexcept
  {
    for (unsigned i = 0; i < buckets; ++i) {
      _counts[i] += o._counts[i];
    }
    _max = o._max > _max ? o._max : _max;
    _n += o._n;
  }
  void reset() noexcept
  {
    _counts.fill(0);
    _max = 0;
    _n   = 0;
  }
  [[nodiscard]] std::uint64_t count() const noexcept { return _n; }
  [[nodiscard]] std::uint64_t max() const noexcept { return _max; }
  /// Bucket midpoint of the @p q quantile, in ticks.
  [[nodiscard]] double quantile(double q) const noexcept
  {
    if (_n == 0) { return std::numeric_limits<double>::quiet_NaN(); }
    auto const rank    = static_cast<std::uint64_t>(std::ceil(q * static_cast<double>(_n)));
    std::uint64_t seen = 0;
    for (unsigned i = 0; i < buckets; ++i) {
      seen += _counts[i];
      if (seen >= rank && _counts[i] != 0) {
        return std::min(midpoint(i), static_cast<double>(_max));
      }
    }
    return static_cast<double>(_max);
  }

 private:
  static unsigned index(std::uint64_t v) noexcept
  {
    if (v < sub) { return static_cast<unsigned>(v); }
    auto const e = static_cast<unsigned>(std::bit_width(v)) - 1;
    auto const m = static_cast<unsigned>(v >> (e - sub_bits)) & (sub - 1);
    return (e - sub_bits + 1) * sub + m;
  }
  static double midpoint(unsigned idx) noexcept
  {
    if (idx < sub) { return static_cast<double>(idx); }
    unsigned const e = idx / sub + sub_bits - 1;
    unsigned const m = idx % sub;
    double const lo  = std::ldexp(static_cast<double>(sub + m), static_cast<int>(e - sub_bits));
    if (e == sub_bits) { return lo; }  // 1-tick buckets: the value itself
    return lo + std::ldexp(0.5, static_cast<int>(e - sub_bits));
  }

  std::array<std::uint64_t, buckets> _counts{};
  std::uint64_t _max{0};
  std::uint64_t _n{0};
};

/// Keeps the compiler from eliding an allocate/free pair (malloc).
inline void escape(void* p) noexcept { asm volatile("" : : "r"(p) : "memory"); }

// ---------------------------------------------------------------------------
// CPUs, threads, barrier
// ---------------------------------------------------------------------------

struct cpu_entry {
  std::size_t cpu;
  long khz;
};

/// CPUs this process may run on, fastest (max frequency) first.
std::vector<cpu_entry> const& cpus_by_speed()
{
  static std::vector<cpu_entry> const cpus = [] {
    std::vector<cpu_entry> out;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (::sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return out; }
    for (std::size_t cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &allowed)) { continue; }
      long khz = 0;
      auto const path =
        "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/cpuinfo_max_freq";
      if (std::FILE* f = std::fopen(path.c_str(), "r"); f != nullptr) {
        if (std::fscanf(f, "%ld", &khz) != 1) { khz = 0; }
        std::fclose(f);
      }
      out.push_back({cpu, khz});
    }
    std::stable_sort(
      out.begin(), out.end(), [](cpu_entry const& x, cpu_entry const& y) { return x.khz > y.khz; });
    return out;
  }();
  return cpus;
}

std::string cpu_map_string()
{
  std::string s;
  char buf[64];
  for (auto const& c : cpus_by_speed()) {
    std::snprintf(buf,
                  sizeof(buf),
                  "%s%zu@%.1fGHz",
                  s.empty() ? "" : " ",
                  c.cpu,
                  static_cast<double>(c.khz) / 1e6);
    s += buf;
  }
  return s;
}

std::size_t cpu_of(cpu_entry const& c) { return c.cpu; }

void pin_to(std::size_t cpu)
{
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(cpu, &one);
  (void)::sched_setaffinity(0, sizeof(one), &one);
}

/// Spin barrier among the worker threads (which are pinned one per CPU).
/// Returns false when the measurement was aborted by another thread.
class spin_barrier {
 public:
  spin_barrier(unsigned n, std::atomic<bool>& abort) : _n(n), _abort(&abort) {}
  [[nodiscard]] bool wait() noexcept
  {
    std::uint32_t const gen = _gen.load(std::memory_order_acquire);
    if (_count.fetch_add(1, std::memory_order_acq_rel) + 1 == _n) {
      _count.store(0, std::memory_order_relaxed);
      _gen.store(gen + 1, std::memory_order_release);
      return true;
    }
    unsigned spins = 0;
    while (_gen.load(std::memory_order_acquire) == gen) {
      if (_abort->load(std::memory_order_relaxed)) { return false; }
      if (++spins > 4096) {
        std::this_thread::yield();
      } else {
        cpu_relax();
      }
    }
    return !_abort->load(std::memory_order_relaxed);
  }

 private:
  alignas(128) std::atomic<std::uint32_t> _count{0};
  alignas(128) std::atomic<std::uint32_t> _gen{0};
  unsigned _n;
  std::atomic<bool>* _abort;
};

void cuda_check(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

/// Runs body(t) on n threads pinned fastest core first; rethrows the first
/// exception after all joined (setting @p abort so the others leave their
/// barriers).
template <class F>
void run_threads(unsigned n, std::atomic<bool>& abort, F&& body)
{
  auto const& cpus = cpus_by_speed();
  std::exception_ptr error;
  std::mutex error_mutex;
  std::vector<std::thread> threads;
  threads.reserve(n);
  for (unsigned t = 0; t < n; ++t) {
    threads.emplace_back([&, t] {
      if (!cpus.empty()) { pin_to(cpus[t % cpus.size()].cpu); }
      try {
        // Make the device's context current, as in any thread that already
        // used CUDA (C's allocate_sync needs one). Not in the malloc-only
        // child processes, which must not initialize CUDA.
        if (g_opt.child_exp < 0) { cuda_check(cudaSetDevice(0), "cudaSetDevice"); }
        body(t);
      } catch (...) {
        {
          std::lock_guard<std::mutex> lock(error_mutex);
          if (!error) { error = std::current_exception(); }
        }
        abort.store(true);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  if (error) { std::rethrow_exception(error); }
}

/// Non-blocking streams owned by one worker thread.
class stream_set {
 public:
  explicit stream_set(std::size_t n) : _s(n, nullptr)
  {
    for (auto& s : _s) {
      cudaError_t const status = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
      if (status != cudaSuccess) {
        release();
        cuda_check(status, "cudaStreamCreateWithFlags");
      }
    }
  }
  stream_set(stream_set const&)            = delete;
  stream_set& operator=(stream_set const&) = delete;
  ~stream_set() { release(); }
  [[nodiscard]] cudaStream_t operator[](std::size_t i) const noexcept
  {
    return i < _s.size() ? _s[i] : nullptr;
  }
  [[nodiscard]] std::size_t size() const noexcept { return _s.size(); }

 private:
  void release() noexcept
  {
    for (auto& s : _s) {
      if (s != nullptr) {
        (void)cudaStreamSynchronize(s);
        (void)cudaStreamDestroy(s);
        s = nullptr;
      }
    }
  }
  std::vector<cudaStream_t> _s;
};

// ---------------------------------------------------------------------------
// Deterministic random numbers, size distributions, block patterns
// ---------------------------------------------------------------------------

struct rng64 {
  std::uint64_t state;
  std::uint64_t next() noexcept
  {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  std::uint64_t below(std::uint64_t n) noexcept { return next() % n; }
};

/// Log-uniform request sizes in [lo, hi].
struct dist {
  std::size_t lo{64};
  std::size_t hi{8 * KiB};
};

std::size_t draw(rng64& r, dist d) noexcept
{
  double const l0 = std::log(static_cast<double>(d.lo));
  double const l1 = std::log(static_cast<double>(d.hi) + 1.0);
  auto const v    = static_cast<std::size_t>(std::exp(l0 + r.uniform() * (l1 - l0)));
  return std::clamp(v, d.lo, d.hi);
}

std::string dist_name(dist d) { return std::to_string(d.lo) + "-" + std::to_string(d.hi); }

enum seed_purpose : std::uint64_t {
  seed_mix_throughput = 1,
  seed_mix_memory     = 2,
  seed_ramp           = 3,
  seed_frag           = 4,
  seed_reuse          = 5,
  seed_internal       = 6,
  seed_sampler        = 7,
};

std::uint64_t seed_for(std::uint64_t purpose,
                       std::uint64_t thread,
                       std::uint64_t a,
                       std::uint64_t b)
{
  rng64 r{g_opt.seed ^ (purpose * 0xD1B54A32D192ED03ULL) ^ (thread * 0xABC98388FB8FAC03ULL) ^
          (a * 0x8CB92BA72F3D8DD7ULL) ^ (b * 0x9E3779B97F4A7C55ULL)};
  return r.next();
}

std::uint64_t pattern_key(std::uint64_t t, std::uint64_t i) noexcept
{
  return (t << 40) ^ (i * 0x9E3779B97F4A7C15ULL) ^ 0x5A5AULL;
}

/// Writes key + word index over the whole block.
void fill_full(void* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto* b             = static_cast<unsigned char*>(p);
  std::size_t const n = bytes / 8;
  for (std::size_t k = 0; k < n; ++k) {
    std::uint64_t const v = key + k;
    std::memcpy(b + 8 * k, &v, 8);
  }
  for (std::size_t j = 8 * n; j < bytes; ++j) {
    b[j] = static_cast<unsigned char>(key >> (8 * (j % 8)));
  }
}

bool check_full(void const* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto const* b       = static_cast<unsigned char const*>(p);
  std::size_t const n = bytes / 8;
  for (std::size_t k = 0; k < n; ++k) {
    std::uint64_t v;
    std::memcpy(&v, b + 8 * k, 8);
    if (v != key + k) { return false; }
  }
  for (std::size_t j = 8 * n; j < bytes; ++j) {
    if (b[j] != static_cast<unsigned char>(key >> (8 * (j % 8)))) { return false; }
  }
  return true;
}

/// Head and tail word only (bytes >= 16), for the cheaper trace checks.
void mark(void* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto* b                  = static_cast<unsigned char*>(p);
  std::uint64_t const tail = ~key;
  std::memcpy(b, &key, 8);
  std::memcpy(b + bytes - 8, &tail, 8);
}

bool check_mark(void const* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto const* b = static_cast<unsigned char const*>(p);
  std::uint64_t head;
  std::uint64_t tail;
  std::memcpy(&head, b, 8);
  std::memcpy(&tail, b + bytes - 8, 8);
  return head == key && tail == ~key;
}

// ---------------------------------------------------------------------------
// Allocators under test
// ---------------------------------------------------------------------------

enum class api_kind : std::uint8_t { sync, stream, none };
enum class alloc_id : std::uint8_t { A, A2, B, B2, C, D, E, N };

struct variant {
  alloc_id id;
  api_kind api;
  char const* name;
};

constexpr std::array<variant, 13> all_variants{{
  {alloc_id::A, api_kind::sync, "A-sync"},
  {alloc_id::A, api_kind::stream, "A-stream"},
  {alloc_id::A2, api_kind::stream, "A2-stream"},
  {alloc_id::B, api_kind::sync, "B-sync"},
  {alloc_id::B, api_kind::stream, "B-stream"},
  {alloc_id::B2, api_kind::sync, "B2-sync"},
  {alloc_id::B2, api_kind::stream, "B2-stream"},
  {alloc_id::C, api_kind::sync, "C-sync"},
  {alloc_id::C, api_kind::stream, "C-stream"},
  {alloc_id::D, api_kind::sync, "D-sync"},
  {alloc_id::D, api_kind::stream, "D-stream"},
  {alloc_id::E, api_kind::none, "E"},
  {alloc_id::N, api_kind::none, "N"},
}};

variant find_variant(char const* name)
{
  for (auto const& v : all_variants) {
    if (std::strcmp(v.name, name) == 0) { return v; }
  }
  throw std::invalid_argument(std::string("unknown variant ") + name);
}

bool is_tcache(alloc_id id) noexcept
{
  return id == alloc_id::A || id == alloc_id::A2 || id == alloc_id::B || id == alloc_id::B2;
}

/// Uniform adapter over a cuda::mr-style resource, with the `_sync` or the
/// stream API.
template <class R, api_kind Api>
struct mr_adapter {
  static constexpr bool uses_stream = Api == api_kind::stream;
  static constexpr bool distinct    = true;  ///< Returns distinct, writable blocks
  R* mr;
  void* alloc(cudaStream_t s, std::size_t bytes)
  {
    if constexpr (uses_stream) {
      return mr->allocate(::cuda::stream_ref{s}, bytes);
    } else {
      (void)s;
      return mr->allocate_sync(bytes);
    }
  }
  void free(cudaStream_t s, void* p, std::size_t bytes) noexcept
  {
    if constexpr (uses_stream) {
      mr->deallocate(::cuda::stream_ref{s}, p, bytes);
    } else {
      (void)s;
      mr->deallocate_sync(p, bytes);
    }
  }
};

struct malloc_adapter {
  static constexpr bool uses_stream = false;
  static constexpr bool distinct    = true;
  void* alloc(cudaStream_t, std::size_t bytes)
  {
    void* p = std::malloc(bytes);
    if (p == nullptr) { throw std::bad_alloc(); }
    return p;
  }
  void free(cudaStream_t, void* p, std::size_t) noexcept { std::free(p); }
};

alignas(256) thread_local unsigned char t_null_block[32 * KiB];

/// Harness floor (N): hands out one per-thread buffer and frees nothing,
/// through out-of-line calls like the real allocators. Not an allocator (the
/// blocks are not distinct, so it is never validated); it shows what the
/// workload loop and a call cost.
struct null_adapter {
  static constexpr bool uses_stream = false;
  static constexpr bool distinct    = false;
  [[gnu::noinline]] void* alloc(cudaStream_t, std::size_t) noexcept
  {
    void* p = static_cast<void*>(t_null_block);
    escape(p);  // a side effect, so the call cannot be treated as pure and hoisted
    return p;
  }
  [[gnu::noinline]] void free(cudaStream_t, void* p, std::size_t) noexcept { escape(p); }
};

int any_node() { return std::max(cucascade::memory::refresh_thread_numa_node(), 0); }

/// Upstreams shared by all throughput cells (memory numbers are not taken
/// there, so they need not be fresh): pre-grown pools, C's block pool.
struct shared_upstreams {
  std::unique_ptr<pinned_host_mempool_resource> tcache_pool;
  std::unique_ptr<pinned_host_mempool_resource> d_pool;
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> rmm_pinned;
  std::unique_ptr<fixed_size_host_memory_resource> fixed;
};
std::unique_ptr<shared_upstreams> g_shared;

constexpr std::size_t c_block_size = MiB;  ///< fixed_size block (the production default)

pinned_host_mempool_config pool_config(std::size_t initial)
{
  pinned_host_mempool_config c;
  c.numa_nodes        = {any_node()};
  c.initial_pool_size = initial;
  c.max_pool_size     = g_opt.max_pinned;
  return c;
}

shared_upstreams& shared()
{
  if (!g_shared) {
    auto s         = std::make_unique<shared_upstreams>();
    s->tcache_pool = std::make_unique<pinned_host_mempool_resource>(pool_config(256 * MiB));
    s->d_pool      = std::make_unique<pinned_host_mempool_resource>(pool_config(256 * MiB));
    s->rmm_pinned  = std::make_unique<rmm::mr::pinned_host_memory_resource>();
    s->fixed       = std::make_unique<fixed_size_host_memory_resource>(
      0, *s->rmm_pinned, g_opt.max_pinned, g_opt.max_pinned, c_block_size, 16, 1);
    g_shared = std::move(s);
  }
  return *g_shared;
}

/// Everything one measurement uses. Members are destroyed in reverse order, so
/// the allocators go before their upstreams.
struct alloc_env {
  variant v{};
  std::unique_ptr<pinned_host_mempool_resource> own_pool;
  std::unique_ptr<rmm::mr::pinned_host_memory_resource> own_rmm;
  std::unique_ptr<fixed_size_host_memory_resource> own_fixed;
  pinned_host_mempool_resource* upstream{nullptr};  ///< A/B upstream, or D itself
  fixed_size_host_memory_resource* fixed{nullptr};  ///< C's upstream
  std::unique_ptr<pinned_host_tcache_resource> tcache;
  std::unique_ptr<numa_pinned_host_tcache_resource> numa;
  std::unique_ptr<small_pinned_host_memory_resource> small;
};

/// @p fresh: own upstreams with nothing pre-reserved (memory measurements).
std::unique_ptr<alloc_env> make_env(variant v, bool fresh, std::size_t span_cache = 0)
{
  auto env = std::make_unique<alloc_env>();
  env->v   = v;
  switch (v.id) {
    case alloc_id::A:
    case alloc_id::A2:
    case alloc_id::B:
    case alloc_id::B2: {
      if (fresh) {
        env->own_pool = std::make_unique<pinned_host_mempool_resource>(pool_config(0));
        env->upstream = env->own_pool.get();
      } else {
        env->upstream = shared().tcache_pool.get();
      }
      pinned_host_tcache_config cfg;
      if (span_cache != 0) { cfg.thread_span_cache_spans = span_cache; }
      if (v.id == alloc_id::A2) { cfg.stream_policy = tcache_stream_policy::event_per_free; }
      if (v.id == alloc_id::A || v.id == alloc_id::A2) {
        env->tcache =
          std::make_unique<pinned_host_tcache_resource>(*env->upstream, any_node(), cfg);
      } else {
        numa_pinned_host_tcache_config nc;
        nc.policy = v.id == alloc_id::B ? numa_thread_policy::pinned_threads
                                        : numa_thread_policy::migrating_threads;
        nc.tcache = cfg;
        env->numa = std::make_unique<numa_pinned_host_tcache_resource>(*env->upstream, nc);
      }
      break;
    }
    case alloc_id::C:
      if (fresh) {
        env->own_rmm   = std::make_unique<rmm::mr::pinned_host_memory_resource>();
        env->own_fixed = std::make_unique<fixed_size_host_memory_resource>(
          0, *env->own_rmm, g_opt.max_pinned, g_opt.max_pinned, c_block_size, 8, 0);
        env->fixed = env->own_fixed.get();
      } else {
        env->fixed = shared().fixed.get();
      }
      env->small = std::make_unique<small_pinned_host_memory_resource>(*env->fixed);
      break;
    case alloc_id::D:
      if (fresh) {
        env->own_pool = std::make_unique<pinned_host_mempool_resource>(pool_config(0));
        env->upstream = env->own_pool.get();
      } else {
        env->upstream = shared().d_pool.get();
      }
      break;
    case alloc_id::E:
    case alloc_id::N: break;
  }
  return env;
}

pinned_host_tcache_stats tcache_stats(alloc_env const& env)
{
  if (env.tcache) { return env.tcache->stats(); }
  return env.numa->stats().total;
}

/// tcache slow-path counters (cumulative); all NaN for other allocators.
struct tc_counters {
  double driver_calls{std::numeric_limits<double>::quiet_NaN()};
  double remote_frees{std::numeric_limits<double>::quiet_NaN()};
  double direct_remote_frees{std::numeric_limits<double>::quiet_NaN()};
  double flushes{std::numeric_limits<double>::quiet_NaN()};
  double refills{std::numeric_limits<double>::quiet_NaN()};
  double seals{std::numeric_limits<double>::quiet_NaN()};
  double allocate_slow_paths{std::numeric_limits<double>::quiet_NaN()};
  double rebinds{std::numeric_limits<double>::quiet_NaN()};
  double routing_slow_paths{std::numeric_limits<double>::quiet_NaN()};
};

tc_counters read_counters(alloc_env const& env)
{
  tc_counters c;
  if (!is_tcache(env.v.id)) { return c; }
  pinned_host_tcache_stats s;
  if (env.tcache) {
    s = env.tcache->stats();
  } else {
    auto const ns        = env.numa->stats();
    s                    = ns.total;
    c.routing_slow_paths = static_cast<double>(ns.routing_slow_paths);
  }
  c.driver_calls        = static_cast<double>(s.driver_calls);
  c.remote_frees        = static_cast<double>(s.remote_frees);
  c.direct_remote_frees = static_cast<double>(s.direct_remote_frees);
  c.flushes             = static_cast<double>(s.flushes);
  c.refills             = static_cast<double>(s.refills);
  c.seals               = static_cast<double>(s.seals);
  c.allocate_slow_paths = static_cast<double>(s.allocate_slow_paths);
  c.rebinds             = static_cast<double>(s.rebinds);
  return c;
}

/// Driver calls per allocator call where they follow from the implementation:
/// D stream = cudaMallocFromPoolAsync or cudaFreeAsync (1); D sync = allocate
/// adds a cudaStreamSynchronize (1.5 per call on average); E, N = 0.
double driver_calls_by_construction(variant v)
{
  if (v.id == alloc_id::D) { return v.api == api_kind::stream ? 1.0 : 1.5; }
  if (v.id == alloc_id::E || v.id == alloc_id::N) { return 0.0; }
  return std::numeric_limits<double>::quiet_NaN();
}

std::string describe_failure(std::exception const& e)
{
  struct rlimit rl{};
  (void)::getrlimit(RLIMIT_MEMLOCK, &rl);
  std::string limit = rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string(rl.rlim_cur);
  std::string msg   = e.what();
  if (dynamic_cast<std::bad_alloc const*>(&e) != nullptr) {
    msg = "allocation failed (" + msg +
          "): pinned limit --max-pinned-bytes=" + std::to_string(g_opt.max_pinned) +
          ", RLIMIT_MEMLOCK (ulimit -l)=" + limit + "; raise the limit or lower the workload";
  }
  return msg;
}

/// CPU time counters of the whole machine (/proc/stat, first line), in jiffies.
struct cpu_times {
  double busy{0};
  double total{0};
  double steal{0};
};

cpu_times read_cpu_times()
{
  cpu_times t;
  std::FILE* f = std::fopen("/proc/stat", "r");
  if (f == nullptr) { return t; }
  unsigned long long v[10] = {};
  int const got            = std::fscanf(f,
                              "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
                              &v[0],
                              &v[1],
                              &v[2],
                              &v[3],
                              &v[4],
                              &v[5],
                              &v[6],
                              &v[7],
                              &v[8],
                              &v[9]);
  std::fclose(f);
  if (got < 8) { return t; }
  // user nice system idle iowait irq softirq steal (guest time is inside user)
  double const idle = static_cast<double>(v[3] + v[4]);
  double total      = 0;
  for (int i = 0; i < 8; ++i) {
    total += static_cast<double>(v[i]);
  }
  t.total = total;
  t.busy  = total - idle;
  t.steal = static_cast<double>(v[7]);
  return t;
}

// ---------------------------------------------------------------------------
// Section 1: throughput / latency
// ---------------------------------------------------------------------------

enum class workload : std::uint8_t { pair, mix, cross, handoff, burst, cycle };

char const* workload_name(workload w)
{
  switch (w) {
    case workload::pair: return "pair";
    case workload::mix: return "mix";
    case workload::cross: return "cross";
    case workload::handoff: return "handoff";
    case workload::burst: return "burst";
    case workload::cycle: return "cycle";
  }
  return "?";
}

struct tp_params {
  workload wl{workload::pair};
  variant v{};
  std::size_t bytes{0};  ///< Fixed request size (all but mix)
  dist d{};              ///< mix
  unsigned threads{1};
  std::size_t span_cache{0};  ///< thread_span_cache_spans override (sweep), 0 = default
};

struct spsc_ring {
  explicit spsc_ring(std::size_t cap) : slots(cap, nullptr) {}
  alignas(128) std::atomic<std::uint64_t> head{0};  ///< Written by the consumer
  alignas(128) std::atomic<std::uint64_t> tail{0};  ///< Written by the producer
  alignas(128) std::atomic<bool> done{false};       ///< Producer finished this round
  alignas(128) std::vector<void*> slots;
};

struct retention {
  double reserved{std::numeric_limits<double>::quiet_NaN()};
  double heap_cached{std::numeric_limits<double>::quiet_NaN()};
  double instance_cached{std::numeric_limits<double>::quiet_NaN()};
  double bins{std::numeric_limits<double>::quiet_NaN()};
};

retention retention_probe(alloc_env const& env)
{
  retention r;
  if (!is_tcache(env.v.id)) { return r; }
  auto const s      = tcache_stats(env);
  r.reserved        = static_cast<double>(s.reserved_bytes);
  r.heap_cached     = static_cast<double>(s.spans_heap_cached * tc::span_size);
  r.instance_cached = static_cast<double>(s.spans_instance_cached * tc::span_size);
  double bins       = 0;
  for (auto const& c : s.classes) {
    bins += static_cast<double>((c.clean_bin_blocks + c.stream_bin_blocks + c.parked_blocks +
                                 c.limbo_blocks + c.orphaned_blocks) *
                                c.block_size);
  }
  r.bins = bins;
  return r;
}

/// Chooses which calls the latency window times: each kind (allocate, free)
/// independently, after a uniformly random gap in [1, 2 * mean - 1] calls
/// (mean `mean`), drawn from a per-thread RNG after the timed call returned.
/// The gaps do not follow any workload period, so slow paths that recur at
/// fixed positions (refills, flushes, stream switches) are sampled at their
/// true frequency.
struct sampler {
  latency_hist* ha{nullptr};
  latency_hist* hf{nullptr};
  rng64 rng{0};
  std::uint64_t mean{64};
  std::uint64_t next_a{1};
  std::uint64_t next_f{1};
  std::uint64_t last{0};  ///< Tick at the end of the latest timed call (deadline check)
  std::uint64_t gap() noexcept { return mean <= 1 ? 1 : 1 + rng.below(2 * mean - 1); }
};

template <bool S, class A>
inline void* do_alloc(A& a, cudaStream_t s, std::size_t bytes, sampler* sp)
{
  if constexpr (S) {
    if (--sp->next_a == 0) {
      std::uint64_t const t0 = tick();
      void* p                = a.alloc(s, bytes);
      std::uint64_t const t1 = tick();
      sp->ha->add(t1 - t0);
      sp->last   = t1;
      sp->next_a = sp->gap();
      return p;
    }
  } else {
    (void)sp;
  }
  return a.alloc(s, bytes);
}

template <bool S, class A>
inline void do_free(A& a, cudaStream_t s, void* p, std::size_t bytes, sampler* sp) noexcept
{
  if constexpr (S) {
    if (--sp->next_f == 0) {
      std::uint64_t const t0 = tick();
      a.free(s, p, bytes);
      std::uint64_t const t1 = tick();
      sp->hf->add(t1 - t0);
      sp->last   = t1;
      sp->next_f = sp->gap();
      return;
    }
  } else {
    (void)sp;
  }
  a.free(s, p, bytes);
}

/// Mean sampling gap for a call that takes @p ns: 1 in 64 for fast calls,
/// every call from about 1 us (the clock read then costs < 3 %).
std::uint64_t sample_mean_for(double ns)
{
  if (!(ns > 100.0)) { return sample_one; }
  if (ns >= 1000.0) { return 1; }
  return std::clamp<std::uint64_t>(
    static_cast<std::uint64_t>(std::lround(6400.0 / ns)), 1, sample_one);
}

struct tp_thread_out;

struct tp_shared {
  tp_shared(unsigned n, alloc_env const& e) : bar(n, abort), env(&e) {}
  std::atomic<bool> abort{false};
  spin_barrier bar;
  alloc_env const* env;
  std::vector<std::unique_ptr<spsc_ring>> rings;
  std::vector<tp_thread_out*> outs;
  std::array<tc_counters, max_reps + 1> cnt{};
  std::array<cpu_times, 2> cpu{};
  retention after_free{};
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
  latency_hist hf;  ///< deallocate
  std::array<std::uint64_t, max_reps> ops{};
  std::array<std::uint64_t, max_reps> ticks{};
  std::array<std::uint64_t, max_reps> steps{};
  std::uint64_t sampled_ops{0};
  std::uint64_t sampled_ticks{0};
  double warm_ns_per_op{0};
};

/// Generic step loop. Sampled (@p sp non-null): every call goes through the
/// sampler, and the latest timed call's clock read is the deadline check.
/// Unsampled: no timing of calls; the clock is read once every
/// @p check_every steps for the deadline only. Either way at least
/// @p min_steps steps run (slow allocators in long steps).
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

/// All threads allocate their blocks, write a pattern over each, and verify
/// them only after every thread wrote: overlapping blocks (same or other
/// thread) or unwritable memory fail.
template <class A>
bool validate_blocks(
  A& a, cudaStream_t s, unsigned t, std::vector<std::size_t> const& sizes, spin_barrier& bar)
{
  if constexpr (!A::distinct) {
    (void)a;
    (void)s;
    (void)t;
    (void)sizes;
    return bar.wait() && bar.wait();
  } else {
    std::vector<void*> ptrs(sizes.size(), nullptr);
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      ptrs[i] = a.alloc(s, sizes[i]);
      if (ptrs[i] == nullptr) {
        throw std::runtime_error("validation: allocator returned nullptr");
      }
    }
    if constexpr (A::uses_stream) { cuda_check(cudaStreamSynchronize(s), "cudaStreamSynchronize"); }
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      fill_full(ptrs[i], sizes[i], pattern_key(t, i));
    }
    bool const all_wrote = bar.wait();
    bool ok              = true;
    for (std::size_t i = 0; i < sizes.size() && all_wrote; ++i) {
      ok = ok && check_full(ptrs[i], sizes[i], pattern_key(t, i));
    }
    bool const all_checked = all_wrote && bar.wait();
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      a.free(s, ptrs[i], sizes[i]);
    }
    if (!ok) {
      throw std::runtime_error(
        "validation failed: a block's pattern changed while held (overlapping blocks)");
    }
    return all_checked;
  }
}

template <class A>
class pair_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2;

  pair_wl(A a, stream_set const& st, tp_params const& p, unsigned, tp_shared&)
    : _a(a), _s(st[0]), _bytes(p.bytes)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    return std::vector<std::size_t>(g_opt.validate_blocks, _bytes);
  }
  bool validate_extra(tp_shared&) { return true; }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    void* p = do_alloc<S>(_a, _s, _bytes, sp);
    escape(p);
    do_free<S>(_a, _s, p, _bytes, sp);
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
  void teardown() {}

 private:
  A _a;
  cudaStream_t _s;
  std::size_t _bytes;
};

struct trace_step {
  std::uint32_t slot;
  std::uint32_t size;
};

struct live_block {
  void* p{nullptr};
  std::size_t size{0};
};

/// rpmalloc-benchmark style: a live set of N slots per thread; each step frees
/// a random slot and allocates a new random size into it. The (slot, size)
/// trace is precomputed per thread from a fixed seed and replayed cyclically,
/// identical for every allocator.
template <class A>
class mix_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2;
  static constexpr std::size_t trace_len      = 16384;

  mix_wl(A a, stream_set const& st, tp_params const& p, unsigned t, tp_shared&)
    : _a(a), _s(st[0]), _t(t), _slots(g_opt.mix_slots), _trace(trace_len)
  {
    rng64 r{seed_for(seed_mix_throughput, t, p.d.lo, p.d.hi)};
    std::vector<std::size_t> fill(_slots.size());
    for (auto& f : fill) {
      f = draw(r, p.d);
    }
    for (auto& s : _trace) {
      s.slot = static_cast<std::uint32_t>(r.below(_slots.size()));
      s.size = static_cast<std::uint32_t>(draw(r, p.d));
    }
    for (std::size_t i = 0; i < _slots.size(); ++i) {
      _slots[i] = {_a.alloc(_s, fill[i]), fill[i]};
    }
    if constexpr (A::uses_stream) {
      cuda_check(cudaStreamSynchronize(_s), "cudaStreamSynchronize");
    }
    if constexpr (A::distinct) {
      for (std::size_t i = 0; i < _slots.size(); ++i) {
        mark(_slots[i].p, _slots[i].size, key(i));
      }
    }
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    std::vector<std::size_t> out(g_opt.validate_blocks);
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] = _trace[i % trace_len].size;
    }
    return out;
  }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  /// Two live-set turnovers with marks checked at free.
  bool validate_extra(tp_shared&)
  {
    if constexpr (A::distinct) {
      for (std::size_t k = 0; k < 2 * _slots.size(); ++k) {
        trace_step const op = _trace[_i++ % trace_len];
        live_block& b       = _slots[op.slot];
        if (!check_mark(b.p, b.size, key(op.slot))) {
          throw std::runtime_error("mix validation: a live block was overwritten");
        }
        _a.free(_s, b.p, b.size);
        b = {_a.alloc(_s, op.size), op.size};
        if constexpr (A::uses_stream) {
          cuda_check(cudaStreamSynchronize(_s), "cudaStreamSynchronize");
        }
        mark(b.p, b.size, key(op.slot));
      }
    }
    return true;
  }
  template <bool S>
  void step(sampler* sp)
  {
    trace_step const op = _trace[_i++ % trace_len];
    live_block& b       = _slots[op.slot];
    do_free<S>(_a, _s, b.p, b.size, sp);
    b.p    = do_alloc<S>(_a, _s, op.size, sp);
    b.size = op.size;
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
  void teardown()
  {
    for (auto& b : _slots) {
      _a.free(_s, b.p, b.size);
      b = {};
    }
  }

 private:
  [[nodiscard]] std::uint64_t key(std::size_t slot) const noexcept { return pattern_key(_t, slot); }
  A _a;
  cudaStream_t _s;
  unsigned _t;
  std::vector<live_block> _slots;
  std::vector<trace_step> _trace;
  std::size_t _i{0};
};

/// K allocations, then K frees, of one size.
template <class A>
class burst_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2 * burst_k;

  burst_wl(A a, stream_set const& st, tp_params const& p, unsigned, tp_shared&)
    : _a(a), _s(st[0]), _bytes(p.bytes), _held(burst_k, nullptr)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    return std::vector<std::size_t>(burst_k, _bytes);
  }
  bool validate_extra(tp_shared&) { return true; }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    for (std::size_t j = 0; j < burst_k; ++j) {
      _held[j] = do_alloc<S>(_a, _s, _bytes, sp);
    }
    for (std::size_t j = 0; j < burst_k; ++j) {
      do_free<S>(_a, _s, _held[j], _bytes, sp);
    }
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
  void teardown() {}

 private:
  A _a;
  cudaStream_t _s;
  std::size_t _bytes;
  std::vector<void*> _held;
};

/// Each thread rotates over 16 streams of its own, 32 allocate+free pairs per
/// stream visit (a worker taking a stream per task). Stream API only.
template <class A>
class cycle_wl {
 public:
  static constexpr std::uint64_t ops_per_step = 2 * cycle_pairs;

  cycle_wl(A a, stream_set const& st, tp_params const& p, unsigned, tp_shared&)
    : _a(a), _bytes(p.bytes)
  {
    for (std::size_t i = 0; i < cycle_ring; ++i) {
      _ring[i] = st[i];
    }
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    return std::vector<std::size_t>(g_opt.validate_blocks, _bytes);
  }
  bool validate_extra(tp_shared&) { return true; }
  [[nodiscard]] static double ops_per_check_unit() { return static_cast<double>(ops_per_step); }
  template <bool S>
  void step(sampler* sp)
  {
    cudaStream_t const s = _ring[_v++ % cycle_ring];
    for (std::size_t k = 0; k < cycle_pairs; ++k) {
      void* p = do_alloc<S>(_a, s, _bytes, sp);
      escape(p);
      do_free<S>(_a, s, p, _bytes, sp);
    }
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
  void teardown() {}

 private:
  A _a;
  std::size_t _bytes;
  std::array<cudaStream_t, cycle_ring> _ring{};
  std::size_t _v{0};
};

/// Cross-thread frees: threads 0..n/2-1 only allocate and hand each block to
/// their partner n/2 + i through a bounded SPSC ring (batches of
/// --cross-batch, the producer waits while the ring is full); the partner only
/// frees. A consumer's frees therefore have to go back to the producer's
/// spans (tcache: bin overflow, remote free), and the producer keeps refilling.
template <class A>
class cross_wl {
 public:
  cross_wl(A a, stream_set const& st, tp_params const& p, unsigned t, tp_shared& sh)
    : _a(a),
      _s(st[0]),
      _bytes(p.bytes),
      _producer(t < p.threads / 2),
      _pair(_producer ? t : t - p.threads / 2),
      _ring(sh.rings[_pair].get()),
      _mask(_ring->slots.size() - 1),
      _batch(g_opt.cross_batch)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    return std::vector<std::size_t>(g_opt.validate_blocks, _bytes);
  }
  [[nodiscard]] double ops_per_check_unit() const { return static_cast<double>(_batch); }
  /// The producer marks each block with (pair, sequence); the consumer checks it.
  bool validate_extra(tp_shared& sh)
  {
    if constexpr (!A::distinct) {
      (void)sh;
      return true;
    } else {
      std::uint64_t const count = 4096;
      bool ok                   = true;
      if (_producer) {
        std::uint64_t tail = _ring->tail.load(std::memory_order_relaxed);
        for (std::uint64_t i = 0; i < count; ++i) {
          while (tail - _ring->head.load(std::memory_order_acquire) > _mask) {
            if (sh.abort.load(std::memory_order_relaxed)) { return false; }
            cpu_relax();
          }
          void* p = _a.alloc(_s, _bytes);
          if constexpr (A::uses_stream) {
            cuda_check(cudaStreamSynchronize(_s), "cudaStreamSynchronize");
          }
          mark(p, _bytes, pattern_key(_pair, i));
          _ring->slots[tail & _mask] = p;
          _ring->tail.store(++tail, std::memory_order_release);
        }
        _ring->done.store(true, std::memory_order_release);
      } else {
        std::uint64_t head     = _ring->head.load(std::memory_order_relaxed);
        std::uint64_t consumed = 0;
        for (;;) {
          if (sh.abort.load(std::memory_order_relaxed)) { return false; }
          if (head != _ring->tail.load(std::memory_order_acquire)) {
            void* p = _ring->slots[head & _mask];
            ok      = ok && check_mark(p, _bytes, pattern_key(_pair, consumed++));
            _a.free(_s, p, _bytes);
            _ring->head.store(++head, std::memory_order_release);
          } else if (_ring->done.load(std::memory_order_acquire) &&
                     _ring->tail.load(std::memory_order_acquire) == head) {
            break;
          } else {
            cpu_relax();
          }
        }
      }
      if (!ok) { throw std::runtime_error("cross validation: a handed-off block was overwritten"); }
      return true;
    }
  }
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
        if (tail - head + _batch > cap) { head = _ring->head.load(std::memory_order_acquire); }
        std::uint64_t const room = cap - (tail - head);
        std::uint64_t const k    = room < _batch ? room : _batch;
        for (std::uint64_t j = 0; j < k; ++j) {
          _ring->slots[(tail + j) & _mask] = do_alloc<S>(_a, _s, _bytes, sp);
        }
        if (k != 0) {
          tail += k;
          calls += k;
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
      if (tail - head < _batch) { tail = _ring->tail.load(std::memory_order_acquire); }
      std::uint64_t const avail = std::min<std::uint64_t>(tail - head, _batch);
      for (std::uint64_t j = 0; j < avail; ++j) {
        do_free<S>(_a, _s, _ring->slots[(head + j) & _mask], _bytes, sp);
      }
      if (avail != 0) {
        head += avail;
        calls += avail;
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
    // Untimed drain: free what the producer still hands over.
    for (;;) {
      std::uint64_t const t = _ring->tail.load(std::memory_order_acquire);
      while (head != t) {
        _a.free(_s, _ring->slots[head & _mask], _bytes);
        ++head;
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

  A _a;
  cudaStream_t _s;
  std::size_t _bytes;
  bool _producer;
  unsigned _pair;
  spsc_ring* _ring;
  std::uint64_t _mask;
  std::uint64_t _batch;
};

/// Balanced handoff ring: every thread allocates into a ring read by thread
/// (i + 1) % n and frees what thread i - 1 handed over, at the same rate. For
/// the tcache the blocks circulate through the threads' own bins (no bin
/// overflow, so no remote free); for glibc most frees go to another arena.
template <class A>
class handoff_wl {
 public:
  handoff_wl(A a, stream_set const& st, tp_params const& p, unsigned t, tp_shared& sh)
    : _a(a),
      _s(st[0]),
      _bytes(p.bytes),
      _t(t),
      _prev((t + p.threads - 1) % p.threads),
      _out(sh.rings[t].get()),
      _in(sh.rings[_prev].get()),
      _mask(_out->slots.size() - 1),
      _batch(g_opt.cross_batch)
  {
  }
  [[nodiscard]] std::vector<std::size_t> validation_sizes() const
  {
    return std::vector<std::size_t>(g_opt.validate_blocks, _bytes);
  }
  [[nodiscard]] double ops_per_check_unit() const { return 2.0 * static_cast<double>(_batch); }
  /// Producer marks each block with (thread, sequence); the consumer checks it.
  bool validate_extra(tp_shared& sh)
  {
    if constexpr (!A::distinct) {
      (void)sh;
      return true;
    } else {
      std::uint64_t const count = 4096;
      std::uint64_t produced    = 0;
      std::uint64_t consumed    = 0;
      std::uint64_t ptail       = _out->tail.load(std::memory_order_relaxed);
      std::uint64_t chead       = _in->head.load(std::memory_order_relaxed);
      bool ok                   = true;
      for (;;) {
        if (sh.abort.load(std::memory_order_relaxed)) { return false; }
        bool progress = false;
        if (produced < count && ptail - _out->head.load(std::memory_order_acquire) <= _mask) {
          void* p = _a.alloc(_s, _bytes);
          if constexpr (A::uses_stream) {
            cuda_check(cudaStreamSynchronize(_s), "cudaStreamSynchronize");
          }
          mark(p, _bytes, pattern_key(_t, produced));
          _out->slots[ptail & _mask] = p;
          _out->tail.store(++ptail, std::memory_order_release);
          if (++produced == count) { _out->done.store(true, std::memory_order_release); }
          progress = true;
        }
        if (chead != _in->tail.load(std::memory_order_acquire)) {
          void* p = _in->slots[chead & _mask];
          ok      = ok && check_mark(p, _bytes, pattern_key(_prev, consumed));
          _a.free(_s, p, _bytes);
          _in->head.store(++chead, std::memory_order_release);
          ++consumed;
          progress = true;
        }
        if (produced == count && _in->done.load(std::memory_order_acquire) &&
            _in->tail.load(std::memory_order_acquire) == chead) {
          break;
        }
        if (!progress) { cpu_relax(); }
      }
      if (!ok) {
        throw std::runtime_error("handoff validation: a handed-off block was overwritten");
      }
      return true;
    }
  }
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
    std::uint64_t allocs    = 0;
    std::uint64_t frees     = 0;
    std::uint64_t iteration = 0;
    std::uint64_t now       = tick();
    if constexpr (S) { sp->last = now; }
    std::uint64_t ptail     = _out->tail.load(std::memory_order_relaxed);
    std::uint64_t phead     = _out->head.load(std::memory_order_acquire);
    std::uint64_t chead     = _in->head.load(std::memory_order_relaxed);
    std::uint64_t ctail     = _in->tail.load(std::memory_order_acquire);
    std::uint64_t const cap = _mask + 1;
    for (;;) {
      if (ptail - phead + _batch > cap) { phead = _out->head.load(std::memory_order_acquire); }
      std::uint64_t const room = cap - (ptail - phead);
      std::uint64_t const k    = room < _batch ? room : _batch;
      for (std::uint64_t j = 0; j < k; ++j) {
        _out->slots[(ptail + j) & _mask] = do_alloc<S>(_a, _s, _bytes, sp);
      }
      if (k != 0) {
        allocs += k;
        ptail += k;
        _out->tail.store(ptail, std::memory_order_release);
      }
      if (ctail - chead < _batch) { ctail = _in->tail.load(std::memory_order_acquire); }
      std::uint64_t const avail = std::min<std::uint64_t>(ctail - chead, _batch);
      for (std::uint64_t j = 0; j < avail; ++j) {
        do_free<S>(_a, _s, _in->slots[(chead + j) & _mask], _bytes, sp);
      }
      if (avail != 0) {
        frees += avail;
        chead += avail;
        _in->head.store(chead, std::memory_order_release);
      }
      if (k == 0 && avail == 0) {  // stalled on both rings: read the clock for the deadline
        cpu_relax();
        now = tick();
      } else if constexpr (S) {
        now = sp->last;
      } else if (++iteration % check_every == 0) {
        now = tick();
      }
      if (now >= deadline) { break; }
    }
    end = S ? tick() : now;
    _out->done.store(true, std::memory_order_release);
    // Untimed drain: free what the predecessor still hands over.
    for (;;) {
      std::uint64_t const tail = _in->tail.load(std::memory_order_acquire);
      while (chead != tail) {
        _a.free(_s, _in->slots[chead & _mask], _bytes);
        ++chead;
      }
      _in->head.store(chead, std::memory_order_release);
      if (_in->done.load(std::memory_order_acquire) &&
          _in->tail.load(std::memory_order_acquire) == chead) {
        break;
      }
      if (sh.abort.load(std::memory_order_relaxed)) { break; }
      cpu_relax();
    }
    return allocs + frees;
  }

  A _a;
  cudaStream_t _s;
  std::size_t _bytes;
  unsigned _t;
  unsigned _prev;
  spsc_ring* _out;
  spsc_ring* _in;
  std::uint64_t _mask;
  std::uint64_t _batch;
};

double median_of(std::vector<double> v)
{
  if (v.empty()) { return std::numeric_limits<double>::quiet_NaN(); }
  std::sort(v.begin(), v.end());
  std::size_t const n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// Whether worker @p t runs on one of the fastest CPUs.
bool on_fast_core(unsigned t)
{
  auto const& cpus = cpus_by_speed();
  if (cpus.empty()) { return true; }
  return cpus[t % cpus.size()].khz == cpus.front().khz;
}

template <class A, template <class> class W>
void tp_worker(unsigned t, A a, tp_params const& p, tp_shared& sh, tp_thread_out& out)
{
  constexpr bool cycling = std::is_same_v<W<A>, cycle_wl<A>>;
  stream_set const streams(A::uses_stream ? (cycling ? cycle_ring : 1) : 0);
  W<A> w(a, streams, p, t, sh);
  auto const sizes = w.validation_sizes();
  if (!sh.bar.wait()) { return; }
  if (!validate_blocks(a, streams[0], t, sizes, sh.bar)) { return; }
  if (!w.validate_extra(sh)) { return; }
  if (!sh.sync_point(t, [&] { sh.reset_rings(); })) { return; }
  std::uint64_t const min_steps = g_opt.min_steps;
  // Warm-up (unsampled). Its speed sets how often the timed windows read the
  // clock (about every 10 us, < 0.2 % of the time) and the latency sampling rate.
  std::uint64_t check_every = 1;
  {
    std::uint64_t end       = 0;
    std::uint64_t steps     = 0;
    std::uint64_t const t0  = tick();
    std::uint64_t const ops = w.run(sh, t0 + sh.warm_ticks, nullptr, 16, 1, steps, end);
    double const ns_per_op  = static_cast<double>(end - t0) * bench_clock().ns_per_tick /
                             static_cast<double>(std::max<std::uint64_t>(ops, 1));
    out.warm_ns_per_op = ns_per_op;
    double const units = 10000.0 / (ns_per_op * w.ops_per_check_unit());
    check_every = std::bit_floor(static_cast<std::uint64_t>(std::clamp(units, 1.0, 65536.0)));
  }
  // Throughput windows: no per-call timing.
  for (unsigned r = 0; r < g_opt.reps; ++r) {
    if (!sh.sync_point(t, [&] {
          sh.reset_rings();
          sh.cnt[r] = read_counters(*sh.env);
          if (r == 0) { sh.cpu[0] = read_cpu_times(); }
        })) {
      return;
    }
    std::uint64_t end      = 0;
    std::uint64_t const t0 = tick();
    out.ops[r] =
      w.run(sh, t0 + sh.window_ticks, nullptr, check_every, min_steps, out.steps[r], end);
    out.ticks[r] = end - t0;
  }
  if (!sh.sync_point(t, [&] {
        sh.cpu[1]          = read_cpu_times();
        sh.cnt[g_opt.reps] = read_counters(*sh.env);
        std::vector<double> warm;
        for (auto const* o : sh.outs) {
          warm.push_back(o->warm_ns_per_op);
        }
        sh.sample_mean = sample_mean_for(median_of(warm));
      })) {
    return;
  }
  // Latency window(s): calls timed through the sampler, repeated until each
  // kind has --min-samples samples (all threads together) or --latency-cap-ms.
  sampler sp;
  sp.ha     = &out.ha;
  sp.hf     = &out.hf;
  sp.rng    = rng64{seed_for(seed_sampler, t, p.bytes, p.threads)};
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
  w.teardown();
  if (!sh.sync_point(t, [&] { sh.after_free = retention_probe(*sh.env); })) { return; }
}

struct tp_result {
  double ns_per_op{};       ///< True median over threads, median repetition
  double ns_fast{};         ///< Median over the threads on the fastest CPUs
  double fast_threads{};    ///< How many threads ran on the fastest CPUs
  double median_on_fast{};  ///< Share of the median thread(s) on the fastest CPUs
  double thread_min{};
  double thread_max{};
  double rep_min{};
  double rep_max{};
  double mops{};
  double steps{};  ///< Steps per repetition (median thread; cross: calls)
  double dc_per_op{};
  double ns_sampled{};  ///< ns per call (median thread) in the latency windows
  double sample_mean{};
  double latency_ms{};
  double busy_cpus{};  ///< Machine-wide busy CPUs during the repetitions (/proc/stat)
  double steal_pct{};
  tc_counters per_call{};             ///< tcache counter deltas per call
  std::array<double, 4> lat_alloc{};  ///< p50, p99, p99.9, max (ns)
  std::array<double, 4> lat_free{};
  std::uint64_t samples_alloc{};
  std::uint64_t samples_free{};
  retention after_free{};
};

template <class A, template <class> class W>
tp_result run_tp_cell(A a, tp_params const& p, alloc_env const& env)
{
  unsigned const n = p.threads;
  auto const& ck   = bench_clock();
  tp_shared sh(n, env);
  sh.warm_ticks        = static_cast<std::uint64_t>(g_opt.warmup_ms * 1e6 / ck.ns_per_tick);
  sh.window_ticks      = static_cast<std::uint64_t>(g_opt.window_ms * 1e6 / ck.ns_per_tick);
  sh.latency_ticks     = static_cast<std::uint64_t>(g_opt.latency_ms * 1e6 / ck.ns_per_tick);
  unsigned const rings = p.wl == workload::cross ? n / 2 : (p.wl == workload::handoff ? n : 0);
  for (unsigned i = 0; i < rings; ++i) {
    sh.rings.push_back(std::make_unique<spsc_ring>(g_opt.ring_capacity));
  }
  std::vector<std::unique_ptr<tp_thread_out>> outs(n);
  for (auto& o : outs) {
    o = std::make_unique<tp_thread_out>();
    sh.outs.push_back(o.get());
  }
  run_threads(n, sh.abort, [&](unsigned t) { tp_worker<A, W>(t, a, p, sh, *outs[t]); });
  if (sh.abort.load()) { throw std::runtime_error("measurement aborted"); }

  unsigned const reps = g_opt.reps;
  auto per_call       = [&](unsigned r, unsigned t) {
    return static_cast<double>(outs[t]->ticks[r]) * ck.ns_per_tick /
           static_cast<double>(std::max<std::uint64_t>(outs[t]->ops[r], 1));
  };
  std::vector<double> rep_median(reps);
  std::vector<double> rep_rate(reps);
  std::uint64_t total_ops = 0;
  for (unsigned r = 0; r < reps; ++r) {
    std::vector<double> per_thread(n);
    double rate = 0;
    for (unsigned t = 0; t < n; ++t) {
      per_thread[t] = per_call(r, t);
      rate += static_cast<double>(outs[t]->ops[r]) /
              (static_cast<double>(outs[t]->ticks[r]) * ck.ns_per_tick * 1e-9);
      total_ops += outs[t]->ops[r];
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

  auto const& c0 = sh.cnt[0];
  auto const& c1 = sh.cnt[reps];
  auto const tot = static_cast<double>(total_ops);
  if (is_tcache(p.v.id)) {
    res.dc_per_op                    = (c1.driver_calls - c0.driver_calls) / tot;
    res.per_call.driver_calls        = res.dc_per_op;
    res.per_call.remote_frees        = (c1.remote_frees - c0.remote_frees) / tot;
    res.per_call.direct_remote_frees = (c1.direct_remote_frees - c0.direct_remote_frees) / tot;
    res.per_call.flushes             = (c1.flushes - c0.flushes) / tot;
    res.per_call.refills             = (c1.refills - c0.refills) / tot;
    res.per_call.seals               = (c1.seals - c0.seals) / tot;
    res.per_call.allocate_slow_paths = (c1.allocate_slow_paths - c0.allocate_slow_paths) / tot;
    res.per_call.rebinds             = (c1.rebinds - c0.rebinds) / tot;
    res.per_call.routing_slow_paths  = (c1.routing_slow_paths - c0.routing_slow_paths) / tot;
  } else {
    res.dc_per_op = driver_calls_by_construction(p.v);
  }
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
  res.after_free    = sh.after_free;
  return res;
}

template <template <class> class W>
tp_result dispatch_tp(tp_params const& p, alloc_env& env)
{
  bool const stream = p.v.api == api_kind::stream;
  switch (p.v.id) {
    case alloc_id::A:
    case alloc_id::A2:
      if (stream) {
        return run_tp_cell<mr_adapter<pinned_host_tcache_resource, api_kind::stream>, W>(
          {env.tcache.get()}, p, env);
      }
      return run_tp_cell<mr_adapter<pinned_host_tcache_resource, api_kind::sync>, W>(
        {env.tcache.get()}, p, env);
    case alloc_id::B:
    case alloc_id::B2:
      if (stream) {
        return run_tp_cell<mr_adapter<numa_pinned_host_tcache_resource, api_kind::stream>, W>(
          {env.numa.get()}, p, env);
      }
      return run_tp_cell<mr_adapter<numa_pinned_host_tcache_resource, api_kind::sync>, W>(
        {env.numa.get()}, p, env);
    case alloc_id::C:
      if (stream) {
        return run_tp_cell<mr_adapter<small_pinned_host_memory_resource, api_kind::stream>, W>(
          {env.small.get()}, p, env);
      }
      return run_tp_cell<mr_adapter<small_pinned_host_memory_resource, api_kind::sync>, W>(
        {env.small.get()}, p, env);
    case alloc_id::D:
      if (stream) {
        return run_tp_cell<mr_adapter<pinned_host_mempool_resource, api_kind::stream>, W>(
          {env.upstream}, p, env);
      }
      return run_tp_cell<mr_adapter<pinned_host_mempool_resource, api_kind::sync>, W>(
        {env.upstream}, p, env);
    case alloc_id::E: return run_tp_cell<malloc_adapter, W>({}, p, env);
    case alloc_id::N: return run_tp_cell<null_adapter, W>({}, p, env);
  }
  throw std::logic_error("unknown allocator");
}

/// Upper bound of the requested bytes live at once in a cell.
std::size_t planned_live_bytes(tp_params const& p)
{
  std::size_t per_thread = 0;
  switch (p.wl) {
    case workload::pair:
    case workload::cycle: per_thread = p.bytes; break;
    case workload::mix: per_thread = g_opt.mix_slots * p.d.hi; break;
    case workload::cross:
    case workload::handoff: per_thread = 2 * g_opt.ring_capacity * p.bytes; break;
    case workload::burst: per_thread = burst_k * p.bytes; break;
  }
  per_thread = std::max(per_thread, g_opt.validate_blocks * std::max(p.bytes, p.d.hi));
  return per_thread * p.threads;
}

void bm_throughput(benchmark::State& st, tp_params p)
{
  for (auto _ : st) {
    try {
      std::size_t const planned = planned_live_bytes(p);
      if (planned > g_opt.max_pinned / 4 * 3) {
        st.SkipWithError("planned live bytes " + std::to_string(planned) +
                         " exceed 3/4 of --max-pinned-bytes=" + std::to_string(g_opt.max_pinned));
        break;
      }
      auto env = make_env(p.v, /*fresh=*/false, p.span_cache);
      tp_result r;
      switch (p.wl) {
        case workload::pair: r = dispatch_tp<pair_wl>(p, *env); break;
        case workload::mix: r = dispatch_tp<mix_wl>(p, *env); break;
        case workload::cross: r = dispatch_tp<cross_wl>(p, *env); break;
        case workload::handoff: r = dispatch_tp<handoff_wl>(p, *env); break;
        case workload::burst: r = dispatch_tp<burst_wl>(p, *env); break;
        case workload::cycle: r = dispatch_tp<cycle_wl>(p, *env); break;
      }
      env.reset();
      st.SetIterationTime(r.ns_per_op * 1e-9);
      auto& c                = st.counters;
      c["threads"]           = static_cast<double>(p.threads);
      c["bytes"]             = static_cast<double>(p.wl == workload::mix ? p.d.hi : p.bytes);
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
      c["dc_per_op"]         = r.dc_per_op;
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
      if (p.span_cache != 0) { c["span_cache"] = static_cast<double>(p.span_cache); }
      if (is_tcache(p.v.id)) {
        c["remote_frees_pc"]        = r.per_call.remote_frees;
        c["direct_remote_frees_pc"] = r.per_call.direct_remote_frees;
        c["flushes_pc"]             = r.per_call.flushes;
        c["refills_pc"]             = r.per_call.refills;
        c["seals_pc"]               = r.per_call.seals;
        c["slow_allocs_pc"]         = r.per_call.allocate_slow_paths;
        c["rebinds_pc"]             = r.per_call.rebinds;
        if (p.v.id == alloc_id::B || p.v.id == alloc_id::B2) {
          c["routing_slow_pc"] = r.per_call.routing_slow_paths;
        }
        c["idle_reserved_MiB"]    = r.after_free.reserved / static_cast<double>(MiB);
        c["idle_heap_cached_MiB"] = r.after_free.heap_cached / static_cast<double>(MiB);
        c["idle_inst_cached_MiB"] = r.after_free.instance_cached / static_cast<double>(MiB);
        c["idle_bins_MiB"]        = r.after_free.bins / static_cast<double>(MiB);
      }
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

void register_throughput()
{
  struct wl_sizes {
    workload wl;
    std::vector<std::size_t> sizes;  // mix: upper bound of the distribution
  };
  std::vector<wl_sizes> const plan{{workload::pair, {64, KiB, 8 * KiB, 32 * KiB}},
                                   {workload::mix, {8 * KiB, 32 * KiB}},
                                   {workload::cross, {KiB}},
                                   {workload::handoff, {KiB}},
                                   {workload::burst, {KiB, 32 * KiB}},
                                   {workload::cycle, {KiB}}};
  for (auto const& [wl, sizes] : plan) {
    for (std::size_t const size : sizes) {
      for (auto const& v : all_variants) {
        if (v.id == alloc_id::C && size > small_limit) { continue; }  // C pools only <= 8 KiB
        if (wl == workload::cycle && v.api == api_kind::sync) { continue; }
        for (unsigned const n : g_opt.threads) {
          if ((wl == workload::cross || wl == workload::handoff) && n < 2) { continue; }
          if (wl == workload::cross && n % 2 != 0) { continue; }
          tp_params p;
          p.wl      = wl;
          p.v       = v;
          p.threads = n;
          std::string size_name;
          if (wl == workload::mix) {
            p.d       = dist{64, size};
            size_name = dist_name(p.d);
          } else {
            p.bytes   = size;
            size_name = std::to_string(size);
          }
          register_cell(std::string("tp/") + workload_name(wl) + "/" + v.name + "/" + size_name +
                          "/t:" + std::to_string(n),
                        p);
        }
      }
    }
  }
  // Retention knob sweep: thread_span_cache_spans on the 32 KiB burst.
  std::vector<unsigned> sweep_threads;
  for (unsigned const n : g_opt.threads) {
    if (n == 1 || n == 8 || n == 20) { sweep_threads.push_back(n); }
  }
  for (std::size_t const sc : {std::size_t{8}, std::size_t{16}, std::size_t{32}, std::size_t{64}}) {
    for (char const* name : {"A-sync", "A-stream"}) {
      for (unsigned const n : sweep_threads) {
        tp_params p;
        p.wl         = workload::burst;
        p.v          = find_variant(name);
        p.bytes      = 32 * KiB;
        p.threads    = n;
        p.span_cache = sc;
        register_cell(std::string("sweep/burst/") + name +
                        "/32768/span_cache:" + std::to_string(sc) + "/t:" + std::to_string(n),
                      p);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// JSON output helpers
// ---------------------------------------------------------------------------

class json_obj {
 public:
  json_obj& num(char const* k, double v)
  {
    key(k);
    if (std::isfinite(v)) {
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%.17g", v);
      _s += buf;
    } else {
      _s += "null";
    }
    return *this;
  }
  json_obj& u64(char const* k, std::uint64_t v)
  {
    key(k);
    _s += std::to_string(v);
    return *this;
  }
  json_obj& str(char const* k, std::string const& v)
  {
    key(k);
    _s += '"';
    for (char const c : v) {
      if (c == '"' || c == '\\') { _s += '\\'; }
      _s += c;
    }
    _s += '"';
    return *this;
  }
  json_obj& raw(char const* k, std::string const& v)
  {
    key(k);
    _s += v;
    return *this;
  }
  [[nodiscard]] std::string done() const { return "{" + _s + "}"; }

 private:
  void key(char const* k)
  {
    if (!_s.empty()) { _s += ','; }
    _s += '"';
    _s += k;
    _s += "\":";
  }
  std::string _s;
};

std::string json_array(std::vector<std::string> const& items)
{
  std::string s = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) { s += ",\n"; }
    s += items[i];
  }
  return s + "]";
}

// ---------------------------------------------------------------------------
// Sections 2 and 3: memory probes
// ---------------------------------------------------------------------------

struct mallinfo2_values {
  std::size_t arena, ordblks, smblks, hblks, hblkhd, usmblks, fsmblks, uordblks, fordblks, keepcost;
};
using mallinfo2_fn = mallinfo2_values (*)();

/// glibc >= 2.33's mallinfo2, looked up at run time (the build sysroot may be older).
mallinfo2_fn get_mallinfo2()
{
  static mallinfo2_fn const fn = [] {
    void* sym = ::dlsym(RTLD_DEFAULT, "mallinfo2");
    mallinfo2_fn f{nullptr};
    static_assert(sizeof(f) == sizeof(sym));
    std::memcpy(&f, &sym, sizeof(f));
    return f;
  }();
  return fn;
}

/// A "Vm...:  <n> kB" line of /proc/self/status, in bytes.
double status_bytes(char const* key)
{
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (f == nullptr) { return std::numeric_limits<double>::quiet_NaN(); }
  char line[256];
  double v = std::numeric_limits<double>::quiet_NaN();
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::strncmp(line, key, std::strlen(key)) == 0) {
      unsigned long kb = 0;
      if (std::sscanf(line + std::strlen(key), "%lu", &kb) == 1) {
        v = static_cast<double>(kb) * 1024.0;
      }
      break;
    }
  }
  std::fclose(f);
  return v;
}

/// Resets the process's peak RSS (VmHWM) to the current RSS.
void reset_peak_rss()
{
  if (std::FILE* f = std::fopen("/proc/self/clear_refs", "w"); f != nullptr) {
    std::fputs("5", f);
    std::fclose(f);
  }
}

double rss_bytes()
{
  std::FILE* f = std::fopen("/proc/self/statm", "r");
  if (f == nullptr) { return std::numeric_limits<double>::quiet_NaN(); }
  unsigned long size = 0;
  unsigned long res  = 0;
  int const got      = std::fscanf(f, "%lu %lu", &size, &res);
  std::fclose(f);
  if (got != 2) { return std::numeric_limits<double>::quiet_NaN(); }
  return static_cast<double>(res) * static_cast<double>(::sysconf(_SC_PAGESIZE));
}

/// One measurement point. reserved = the allocator's pinned (E: heap) bytes:
/// A/B tcache superblocks; C upstream blocks held; D pool reserved; E
/// mallinfo2 arena + mmap.
struct probe_values {
  std::string label;
  double live{nan_v};  ///< Requested bytes live (sum over threads; from the trace)
  double reserved{nan_v};
  double used{nan_v};
  double pool_reserved{nan_v};
  double pool_used{nan_v};
  double pool_reserved_high{nan_v};
  double pool_used_high{nan_v};
  double c_peak_held{nan_v};
  double c_upstream_pinned{nan_v};
  double rss{nan_v};
  double heap_free{nan_v};        ///< E: mallinfo2 fordblks
  double vm_hwm{nan_v};           ///< Peak RSS (VmHWM; reset at the start checkpoint in E's child)
  double pending_streams{nan_v};  ///< Threads whose stream still had work at this checkpoint
  // tcache breakdown (bytes)
  double tc_span_free{nan_v}, tc_span_tail{nan_v}, tc_uncarved{nan_v}, tc_orphan_heap_spans{nan_v},
    tc_orphan_heap_free{nan_v}, tc_sync_orphan_sets{nan_v}, tc_routing_slow{nan_v};
  double tc_live{nan_v}, tc_clean{nan_v}, tc_stream{nan_v}, tc_parked{nan_v}, tc_limbo{nan_v},
    tc_orphaned{nan_v}, tc_spans_total{nan_v}, tc_spans_in_use{nan_v}, tc_heap_cached{nan_v},
    tc_inst_cached{nan_v}, tc_heaps{nan_v}, tc_orphaned_heaps{nan_v}, tc_driver_calls{nan_v},
    tc_blocking_syncs{nan_v};

  [[nodiscard]] std::string json() const
  {
    json_obj o;
    o.str("label", label)
      .num("live", live)
      .num("reserved", reserved)
      .num("used", used)
      .num("pool_reserved", pool_reserved)
      .num("pool_used", pool_used)
      .num("pool_reserved_high", pool_reserved_high)
      .num("pool_used_high", pool_used_high)
      .num("c_peak_held", c_peak_held)
      .num("c_upstream_pinned", c_upstream_pinned)
      .num("rss", rss)
      .num("heap_free", heap_free)
      .num("vm_hwm", vm_hwm)
      .num("pending_streams", pending_streams)
      .num("tc_span_free", tc_span_free)
      .num("tc_span_tail", tc_span_tail)
      .num("tc_uncarved", tc_uncarved)
      .num("tc_orphan_heap_spans", tc_orphan_heap_spans)
      .num("tc_orphan_heap_free", tc_orphan_heap_free)
      .num("tc_sync_orphan_sets", tc_sync_orphan_sets)
      .num("tc_routing_slow", tc_routing_slow)
      .num("tc_live", tc_live)
      .num("tc_clean", tc_clean)
      .num("tc_stream", tc_stream)
      .num("tc_parked", tc_parked)
      .num("tc_limbo", tc_limbo)
      .num("tc_orphaned", tc_orphaned)
      .num("tc_spans_total", tc_spans_total)
      .num("tc_spans_in_use", tc_spans_in_use)
      .num("tc_heap_cached", tc_heap_cached)
      .num("tc_inst_cached", tc_inst_cached)
      .num("tc_heaps", tc_heaps)
      .num("tc_orphaned_heaps", tc_orphaned_heaps)
      .num("tc_driver_calls", tc_driver_calls)
      .num("tc_blocking_syncs", tc_blocking_syncs);
    return o.done();
  }
};

void probe_pool(pinned_host_mempool_resource const& pool, probe_values& pv)
{
  auto const st         = pool.stats();
  pv.pool_reserved      = 0;
  pv.pool_used          = 0;
  pv.pool_reserved_high = 0;
  pv.pool_used_high     = 0;
  for (auto const& s : st) {
    pv.pool_reserved += static_cast<double>(s.reserved_bytes);
    pv.pool_used += static_cast<double>(s.used_bytes);
    pv.pool_reserved_high += static_cast<double>(s.reserved_bytes_high);
    pv.pool_used_high += static_cast<double>(s.used_bytes_high);
  }
}

probe_values probe(alloc_env const& env, std::string label)
{
  probe_values pv;
  pv.label = std::move(label);
  pv.rss   = rss_bytes();
  switch (env.v.id) {
    case alloc_id::A:
    case alloc_id::A2:
    case alloc_id::B:
    case alloc_id::B2: {
      pinned_host_tcache_stats s;
      if (env.tcache) {
        s = env.tcache->stats();
      } else {
        auto const ns      = env.numa->stats();
        s                  = ns.total;
        pv.tc_routing_slow = static_cast<double>(ns.routing_slow_paths);
      }
      double clean = 0, stream = 0, parked = 0, limbo = 0, orphaned = 0;
      for (auto const& c : s.classes) {
        auto const b = static_cast<double>(c.block_size);
        clean += static_cast<double>(c.clean_bin_blocks) * b;
        stream += static_cast<double>(c.stream_bin_blocks) * b;
        parked += static_cast<double>(c.parked_blocks) * b;
        limbo += static_cast<double>(c.limbo_blocks) * b;
        orphaned += static_cast<double>(c.orphaned_blocks) * b;
      }
      auto const span         = static_cast<double>(tc::span_size);
      pv.reserved             = static_cast<double>(s.reserved_bytes);
      pv.used                 = static_cast<double>(s.live_bytes + s.large_live_bytes);
      pv.tc_live              = static_cast<double>(s.live_bytes);
      pv.tc_clean             = clean;
      pv.tc_stream            = stream;
      pv.tc_parked            = parked;
      pv.tc_limbo             = limbo;
      pv.tc_orphaned          = orphaned;
      pv.tc_spans_total       = static_cast<double>(s.spans_total) * span;
      pv.tc_spans_in_use      = static_cast<double>(s.spans_in_use) * span;
      pv.tc_heap_cached       = static_cast<double>(s.spans_heap_cached) * span;
      pv.tc_inst_cached       = static_cast<double>(s.spans_instance_cached) * span;
      pv.tc_heaps             = static_cast<double>(s.heaps);
      pv.tc_orphaned_heaps    = static_cast<double>(s.orphaned_heaps);
      pv.tc_driver_calls      = static_cast<double>(s.driver_calls);
      pv.tc_blocking_syncs    = static_cast<double>(s.blocking_syncs);
      pv.tc_span_free         = static_cast<double>(s.span_free_bytes);
      pv.tc_span_tail         = static_cast<double>(s.span_tail_bytes);
      pv.tc_uncarved          = static_cast<double>(s.uncarved_bytes);
      pv.tc_orphan_heap_spans = static_cast<double>(s.orphan_heap_spans) * span;
      pv.tc_orphan_heap_free  = static_cast<double>(s.orphan_heap_free_bytes);
      pv.tc_sync_orphan_sets  = static_cast<double>(s.sync_orphan_sets);
      probe_pool(*env.upstream, pv);
      break;
    }
    case alloc_id::C:
      pv.reserved    = static_cast<double>(env.fixed->get_total_allocated_bytes());
      pv.c_peak_held = static_cast<double>(env.fixed->get_peak_total_allocated_bytes());
      pv.c_upstream_pinned =
        static_cast<double>(env.fixed->get_total_blocks() * env.fixed->get_block_size());
      break;
    case alloc_id::D:
      probe_pool(*env.upstream, pv);
      pv.reserved = pv.pool_reserved;
      pv.used     = pv.pool_used;
      break;
    case alloc_id::E:
      if (auto const fn = get_mallinfo2(); fn != nullptr) {
        auto const mi = fn();
        pv.reserved   = static_cast<double>(mi.arena + mi.hblkhd);
        pv.used       = static_cast<double>(mi.uordblks + mi.hblkhd);
        pv.heap_free  = static_cast<double>(mi.fordblks);
      }
      pv.vm_hwm = status_bytes("VmHWM:");
      break;
    case alloc_id::N: break;
  }
  return pv;
}

/// What "trim" means per allocator after everything was freed.
void trim(alloc_env& env)
{
  if (env.tcache) { env.tcache->trim(); }
  if (env.numa) { env.numa->trim(); }
  if (env.v.id == alloc_id::E) { (void)::malloc_trim(0); }
}

// ---------------------------------------------------------------------------
// Sections 2 and 3: traces
// ---------------------------------------------------------------------------

constexpr std::uint32_t checkpoint_slot = std::numeric_limits<std::uint32_t>::max();

struct thread_trace {
  std::vector<trace_step> ops;  ///< size 0: free(slot); slot == checkpoint_slot: checkpoint
  std::size_t nslots{0};
  std::uint64_t peak_live{0};
  std::vector<std::uint64_t> cp_live;  ///< Requested live bytes at each checkpoint
};

/// Builds a per-thread trace while simulating its live requested bytes.
class trace_builder {
 public:
  thread_trace tr;

  std::uint32_t alloc(std::size_t size)
  {
    std::uint32_t slot;
    if (_free_slots.empty()) {
      slot = static_cast<std::uint32_t>(_sizes.size());
      _sizes.push_back(0);
      _pos.push_back(0);
    } else {
      slot = _free_slots.back();
      _free_slots.pop_back();
    }
    tr.ops.push_back({slot, static_cast<std::uint32_t>(size)});
    _sizes[slot] = static_cast<std::uint32_t>(size);
    _pos[slot]   = static_cast<std::uint32_t>(_live_list.size());
    _live_list.push_back(slot);
    _live += size;
    tr.peak_live = std::max(tr.peak_live, _live);
    return slot;
  }
  void free_slot(std::uint32_t slot)
  {
    tr.ops.push_back({slot, 0});
    _live -= _sizes[slot];
    _sizes[slot]          = 0;
    std::uint32_t const p = _pos[slot];
    std::uint32_t const b = _live_list.back();
    _live_list[p]         = b;
    _pos[b]               = p;
    _live_list.pop_back();
    _free_slots.push_back(slot);
  }
  void free_random(rng64& r)
  {
    free_slot(_live_list[static_cast<std::size_t>(r.below(_live_list.size()))]);
  }
  void free_all()
  {
    while (!_live_list.empty()) {
      free_slot(_live_list.back());
    }
  }
  void checkpoint()
  {
    tr.ops.push_back({checkpoint_slot, static_cast<std::uint32_t>(tr.cp_live.size())});
    tr.cp_live.push_back(_live);
  }
  [[nodiscard]] std::uint64_t live() const noexcept { return _live; }
  [[nodiscard]] std::size_t live_blocks() const noexcept { return _live_list.size(); }
  thread_trace finish()
  {
    tr.nslots = _sizes.size();
    return std::move(tr);
  }

 private:
  std::vector<std::uint32_t> _sizes;
  std::vector<std::uint32_t> _pos;
  std::vector<std::uint32_t> _live_list;
  std::vector<std::uint32_t> _free_slots;
  std::uint64_t _live{0};
};

enum class mem_family : std::uint8_t { peak_mix, pending, ramp, frag, reuse };

char const* family_name(mem_family f)
{
  switch (f) {
    case mem_family::peak_mix: return "peak_mix";
    case mem_family::pending: return "pending";
    case mem_family::ramp: return "ramp";
    case mem_family::frag: return "frag";
    case mem_family::reuse: return "reuse";
  }
  return "?";
}

struct trace_spec {
  mem_family family{mem_family::peak_mix};
  std::string name;
  std::size_t slots{0};        ///< peak_mix: live slots per thread
  std::size_t steps{0};        ///< peak_mix: replacement steps per thread
  dist d1{};                   ///< peak_mix dist; ramp phase 1; frag X; reuse small (lo == hi)
  dist d2{};                   ///< ramp phase 2; frag Y; reuse large (lo == hi)
  std::size_t total_bytes{0};  ///< ramp / frag / reuse target live bytes (all threads)
  unsigned cycles{3};          ///< frag
  double reuse_frac{0.5};      ///< reuse: share of the small blocks freed
  [[nodiscard]] std::size_t max_size() const { return std::max(d1.hi, d2.hi); }
};

std::vector<std::string> checkpoint_labels(trace_spec const& s)
{
  switch (s.family) {
    case mem_family::peak_mix:
    case mem_family::pending: return {"start", "filled", "end", "freed"};
    case mem_family::ramp: return {"start", "peak1", "shrunk", "peak2", "freed"};
    case mem_family::frag: {
      std::vector<std::string> l{"start", "fill"};
      for (unsigned c = 1; c <= s.cycles; ++c) {
        std::string const p = "c" + std::to_string(c) + "-";
        l.push_back(p + "free50");
        l.push_back(p + "free90");
        l.push_back(p + "refill");
      }
      l.emplace_back("freed");
      return l;
    }
    case mem_family::reuse: return {};
  }
  return {};
}

thread_trace build_trace(trace_spec const& s, unsigned t, unsigned threads)
{
  trace_builder b;
  b.checkpoint();  // start
  switch (s.family) {
    case mem_family::peak_mix:
    case mem_family::pending: {
      rng64 r{seed_for(seed_mix_memory, t, s.d1.hi, s.slots)};
      for (std::size_t i = 0; i < s.slots; ++i) {
        (void)b.alloc(draw(r, s.d1));
      }
      b.checkpoint();  // filled
      for (std::size_t i = 0; i < s.steps; ++i) {
        b.free_slot(static_cast<std::uint32_t>(r.below(s.slots)));
        (void)b.alloc(draw(r, s.d1));
      }
      b.checkpoint();  // end
      break;
    }
    case mem_family::ramp: {
      rng64 r{seed_for(seed_ramp, t, s.d1.hi, s.d2.hi)};
      std::uint64_t const target = s.total_bytes / threads;
      while (b.live() < target) {
        (void)b.alloc(draw(r, s.d1));
      }
      b.checkpoint();  // peak1
      while (b.live() > target / 10) {
        b.free_random(r);
      }
      b.checkpoint();  // shrunk
      while (b.live() < target) {
        (void)b.alloc(draw(r, s.d2));
      }
      b.checkpoint();  // peak2
      break;
    }
    case mem_family::frag: {
      rng64 r{seed_for(seed_frag, t, s.d1.hi, s.d2.hi)};
      std::uint64_t const target = s.total_bytes / threads;
      while (b.live() < target) {
        (void)b.alloc(draw(r, s.d1));
      }
      b.checkpoint();  // fill
      for (unsigned c = 1; c <= s.cycles; ++c) {
        std::size_t const half = b.live_blocks() / 2;
        for (std::size_t i = 0; i < half; ++i) {
          b.free_random(r);
        }
        b.checkpoint();  // free50
        while (b.live() > target / 10) {
          b.free_random(r);
        }
        b.checkpoint();  // free90
        dist const d = c % 2 == 1 ? s.d2 : s.d1;
        while (b.live() < target) {
          (void)b.alloc(draw(r, d));
        }
        b.checkpoint();  // refill
      }
      break;
    }
    case mem_family::reuse: break;
  }
  b.free_all();
  b.checkpoint();  // freed
  return b.finish();
}

struct mem_shared {
  mem_shared(unsigned n, alloc_env const& e) : bar(n, abort), env(&e) {}
  std::atomic<bool> abort{false};
  spin_barrier bar;
  alloc_env const* env;
  bool pending{false};  ///< Keep GPU work in flight on the blocks being freed
  std::atomic<unsigned> pending_streams{0};
  std::vector<probe_values> snaps;
};

/// Stream work that takes a while: 1 ms on the host-function thread.
void host_sleep_1ms(void*) { std::this_thread::sleep_for(std::chrono::milliseconds{1}); }

/// Owns a small device buffer (the destination of the pending-work copies).
struct device_buffer {
  void* p{nullptr};
  explicit device_buffer(std::size_t bytes)
  {
    if (bytes != 0) { cuda_check(cudaMalloc(&p, bytes), "cudaMalloc"); }
  }
  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;
  ~device_buffer()
  {
    if (p != nullptr) { (void)cudaFree(p); }
  }
};

constexpr std::size_t pending_copy_bytes = 4 * KiB;

template <class A>
void replay_worker(unsigned t, A a, thread_trace const& tr, mem_shared& sh)
{
  stream_set const streams(A::uses_stream ? 1 : 0);
  cudaStream_t const s = streams[0];
  bool const pending   = sh.pending && A::uses_stream;
  device_buffer const dev(pending ? pending_copy_bytes : 0);
  std::vector<live_block> slots(tr.nslots);
  std::uint64_t frees = 0;
  for (trace_step const& op : tr.ops) {
    if (op.slot == checkpoint_slot) {
      if (pending && cudaStreamQuery(s) == cudaErrorNotReady) { sh.pending_streams.fetch_add(1); }
      if (!sh.bar.wait()) { return; }
      if (t == 0) {
        // malloc (child process): the peak RSS counts from here.
        if (op.size == 0 && sh.env->v.id == alloc_id::E) { reset_peak_rss(); }
        sh.snaps.push_back(probe(*sh.env, std::to_string(op.size)));
        if (pending) {
          sh.snaps.back().pending_streams = static_cast<double>(sh.pending_streams.exchange(0));
        }
      }
      if (!sh.bar.wait()) { return; }
    } else if (op.size == 0) {
      live_block& b = slots[op.slot];
      if (pending) {
        // A copy reads every 8th block right before its free, and the stream
        // is slowed by a 1 ms host function every 64 frees, so frees happen
        // with GPU work on the block still pending. No marks are checked
        // here: the host must not touch blocks such work may read.
        if (frees % 8 == 0) {
          cuda_check(cudaMemcpyAsync(
                       dev.p, b.p, std::min(b.size, pending_copy_bytes), cudaMemcpyHostToDevice, s),
                     "cudaMemcpyAsync");
        }
        if (frees % 64 == 0) {
          cuda_check(cudaLaunchHostFunc(s, host_sleep_1ms, nullptr), "cudaLaunchHostFunc");
        }
      } else if (!check_mark(b.p, b.size, pattern_key(t, op.slot))) {
        throw std::runtime_error("trace validation: a live block was overwritten");
      }
      ++frees;
      a.free(s, b.p, b.size);
      b = {};
    } else {
      void* p = a.alloc(s, op.size);
      if (p == nullptr) { throw std::runtime_error("allocator returned nullptr"); }
      if (!pending) { mark(p, op.size, pattern_key(t, op.slot)); }
      if constexpr (std::is_same_v<A, malloc_adapter>) {
        // Touch every page so that the peak RSS covers the whole block.
        auto* bytes = static_cast<volatile unsigned char*>(p);
        for (std::size_t off = 4096; off + 8 < op.size; off += 4096) {
          bytes[off] = 1;
        }
      }
      slots[op.slot] = {p, op.size};
    }
  }
}

template <class A>
std::vector<probe_values> replay(A a,
                                 alloc_env& env,
                                 std::vector<thread_trace> const& traces,
                                 bool pending)
{
  auto const n = static_cast<unsigned>(traces.size());
  mem_shared sh(n, env);
  sh.pending = pending;
  run_threads(n, sh.abort, [&](unsigned t) { replay_worker(t, a, traces[t], sh); });
  if (sh.abort.load()) { throw std::runtime_error("measurement aborted"); }
  return std::move(sh.snaps);
}

template <class F>
auto with_adapter(alloc_env& env, F&& f)
{
  bool const stream = env.v.api == api_kind::stream;
  switch (env.v.id) {
    case alloc_id::A:
    case alloc_id::A2:
      if (stream) {
        return f(mr_adapter<pinned_host_tcache_resource, api_kind::stream>{env.tcache.get()});
      }
      return f(mr_adapter<pinned_host_tcache_resource, api_kind::sync>{env.tcache.get()});
    case alloc_id::B:
    case alloc_id::B2:
      if (stream) {
        return f(mr_adapter<numa_pinned_host_tcache_resource, api_kind::stream>{env.numa.get()});
      }
      return f(mr_adapter<numa_pinned_host_tcache_resource, api_kind::sync>{env.numa.get()});
    case alloc_id::C:
      if (stream) {
        return f(mr_adapter<small_pinned_host_memory_resource, api_kind::stream>{env.small.get()});
      }
      return f(mr_adapter<small_pinned_host_memory_resource, api_kind::sync>{env.small.get()});
    case alloc_id::D:
      if (stream) {
        return f(mr_adapter<pinned_host_mempool_resource, api_kind::stream>{env.upstream});
      }
      return f(mr_adapter<pinned_host_mempool_resource, api_kind::sync>{env.upstream});
    case alloc_id::E:
    case alloc_id::N: break;
  }
  return f(malloc_adapter{});
}

struct mem_experiment {
  trace_spec spec;
  unsigned threads{1};
  variant v{};
};

constexpr std::array<char const*, 8> memory_variants{
  "A-sync", "A-stream", "A2-stream", "B-sync", "B2-sync", "C-stream", "D-stream", "E"};

bool family_selected(mem_family f)
{
  if (g_opt.only.empty()) { return true; }
  return ("," + g_opt.only + ",").find(std::string(",") + family_name(f) + ",") !=
         std::string::npos;
}

std::vector<mem_experiment> memory_experiments()
{
  bool const q = g_opt.quick;
  std::vector<trace_spec> specs;
  for (std::size_t const hi : {8 * KiB, 32 * KiB}) {
    for (std::size_t const slots :
         q ? std::vector<std::size_t>{256, 1024} : std::vector<std::size_t>{256, 1024, 4096}) {
      trace_spec s;
      s.family = mem_family::peak_mix;
      s.slots  = slots;
      s.steps  = 2 * slots;
      s.d1     = {64, hi};
      s.name   = "mix " + dist_name(s.d1) + " slots:" + std::to_string(slots);
      specs.push_back(s);
    }
  }
  {
    trace_spec s;
    s.family = mem_family::pending;
    s.slots  = 1024;
    s.steps  = 2 * s.slots;
    s.d1     = {64, 32 * KiB};
    s.name   = "pending mix " + dist_name(s.d1) + " slots:" + std::to_string(s.slots);
    specs.push_back(s);
  }
  for (std::size_t const hi : {8 * KiB, 32 * KiB}) {
    trace_spec s;
    s.family      = mem_family::ramp;
    s.d1          = hi == 8 * KiB ? dist{64, KiB} : dist{64, 2 * KiB};
    s.d2          = hi == 8 * KiB ? dist{KiB, 8 * KiB} : dist{2 * KiB, 32 * KiB};
    s.total_bytes = q ? 32 * MiB : 128 * MiB;
    s.name        = "ramp " + dist_name(s.d1) + " -> " + dist_name(s.d2);
    specs.push_back(s);
  }
  for (std::size_t const hi : {8 * KiB, 32 * KiB}) {
    trace_spec s;
    s.family      = mem_family::frag;
    s.d1          = {64, KiB};
    s.d2          = {KiB, hi};
    s.total_bytes = q ? 16 * MiB : 64 * MiB;
    s.name        = "frag " + dist_name(s.d1) + " / " + dist_name(s.d2);
    specs.push_back(s);
  }
  for (auto const& [small, large] : {std::pair<std::size_t, std::size_t>{KiB, 8 * KiB},
                                     std::pair<std::size_t, std::size_t>{256, 32 * KiB}}) {
    for (double const frac : {0.5, 0.9}) {
      for (std::size_t const target : {small, large}) {
        trace_spec s;
        s.family      = mem_family::reuse;
        s.d1          = {small, small};
        s.d2          = {target, target};
        s.reuse_frac  = frac;
        s.total_bytes = q ? 16 * MiB : 64 * MiB;
        s.name        = "reuse " + std::to_string(small) + " free" +
                 std::to_string(static_cast<int>(frac * 100)) + "% -> " + std::to_string(target);
        specs.push_back(s);
      }
    }
  }

  std::vector<mem_experiment> out;
  for (auto const& s : specs) {
    if (!family_selected(s.family)) { continue; }
    std::vector<unsigned> threads;
    if (s.family == mem_family::reuse) {
      threads = {1};
    } else if (s.family == mem_family::frag || s.family == mem_family::pending) {
      for (unsigned const n : g_opt.mem_threads) {
        if (n <= 8) { threads.push_back(n); }
      }
    } else {
      threads = g_opt.mem_threads;
    }
    for (unsigned const n : threads) {
      for (char const* name : memory_variants) {
        variant const v = find_variant(name);
        if (s.family == mem_family::pending && v.id != alloc_id::D &&
            std::strcmp(name, "A-stream") != 0 && v.id != alloc_id::A2) {
          continue;  // pending GPU work: A, A2 and D on the stream API
        }
        if (v.id == alloc_id::C && s.max_size() > small_limit) { continue; }
        out.push_back({s, n, v});
      }
    }
  }
  return out;
}

/// Bytes a reuse experiment counts as "reserved" for growth detection.
/// (malloc: mallinfo2 only; the full probe opens /proc files, which allocates.)
double reserved_now(alloc_env const& env)
{
  if (env.v.id == alloc_id::E) {
    auto const fn = get_mallinfo2();
    if (fn == nullptr) { return nan_v; }
    auto const mi = fn();
    return static_cast<double>(mi.arena + mi.hblkhd);
  }
  return probe(env, "").reserved;
}

template <class A>
std::string reuse_run(A a, alloc_env& env, mem_experiment const& e)
{
  std::atomic<bool> abort{false};
  std::string result;
  run_threads(1, abort, [&](unsigned) {
    stream_set const streams(A::uses_stream ? 1 : 0);
    cudaStream_t const s     = streams[0];
    std::size_t const small  = e.spec.d1.lo;
    std::size_t const large  = e.spec.d2.lo;  // the target size (same or larger)
    std::size_t const nsmall = e.spec.total_bytes / small;
    std::vector<void*> held(nsmall);
    double const base = reserved_now(env);
    for (auto& p : held) {
      p = a.alloc(s, small);
    }
    rng64 r{seed_for(seed_reuse, 0, small, static_cast<std::uint64_t>(100 * e.spec.reuse_frac))};
    for (std::size_t i = held.size(); i > 1; --i) {  // Fisher-Yates
      std::swap(held[i - 1], held[static_cast<std::size_t>(r.below(i))]);
    }
    auto const nfree = static_cast<std::size_t>(static_cast<double>(nsmall) * e.spec.reuse_frac);
    for (std::size_t i = 0; i < nfree; ++i) {
      a.free(s, held[i], small);
    }
    double const freed = static_cast<double>(nfree * small);
    // The harness's own bookkeeping must not grow during the measured phase.
    std::vector<void*> large_held;
    large_held.reserve((nfree * small + 64 * MiB) / large + 2);
    double const r0         = reserved_now(env);
    double const live_small = static_cast<double>((nsmall - nfree) * small);
    std::size_t const limit = static_cast<std::size_t>(freed) + 64 * MiB;
    std::size_t reused      = 0;
    std::string stop        = "limit";
    while (reused + large <= limit) {
      large_held.push_back(a.alloc(s, large));
      if (reserved_now(env) > r0) {
        stop = "reserved grew";
        break;
      }
      reused += large;
    }
    probe_values pv = probe(env, "after");
    for (void* p : large_held) {
      a.free(s, p, large);
    }
    for (std::size_t i = nfree; i < nsmall; ++i) {
      a.free(s, held[i], small);
    }
    json_obj o;
    o.num("baseline_reserved", base)
      .num("small_bytes", static_cast<double>(nsmall * small))
      .num("freed_bytes", freed)
      .num("live_small_bytes", live_small)
      .num("reserved_before", r0)
      .num("reused_bytes", static_cast<double>(reused))
      .str("stop", stop)
      .raw("after", pv.json());
    result = o.done();
  });
  return result;
}

std::string experiment_header(mem_experiment const& e, std::size_t index)
{
  json_obj o;
  o.u64("index", index)
    .str("family", family_name(e.spec.family))
    .str("name", e.spec.name)
    .str("variant", e.v.name)
    .u64("threads", e.threads)
    .str("d1", dist_name(e.spec.d1))
    .str("d2", e.spec.family == mem_family::peak_mix ? "" : dist_name(e.spec.d2))
    .u64("slots", e.spec.slots)
    .u64("steps", e.spec.steps)
    .u64("total_bytes", e.spec.total_bytes)
    .num("reuse_frac", e.spec.family == mem_family::reuse ? e.spec.reuse_frac : nan_v)
    .u64("seed", g_opt.seed);
  std::string s = o.done();
  s.pop_back();  // reopen
  return s;
}

std::string run_experiment(mem_experiment const& e, std::size_t index)
{
  std::string const head = experiment_header(e, index);
  try {
    auto env = make_env(e.v, /*fresh=*/true);
    if (e.spec.family == mem_family::reuse) {
      std::string const body = with_adapter(*env, [&](auto a) { return reuse_run(a, *env, e); });
      return head + ",\"reuse\":" + body + "}";
    }
    std::vector<thread_trace> traces;
    std::uint64_t ideal = 0;
    for (unsigned t = 0; t < e.threads; ++t) {
      traces.push_back(build_trace(e.spec, t, e.threads));
      ideal += traces.back().peak_live;
    }
    if (static_cast<double>(ideal) > static_cast<double>(g_opt.max_pinned) * 0.75) {
      throw std::runtime_error("trace peak " + std::to_string(ideal) +
                               " exceeds 3/4 of --max-pinned-bytes");
    }
    bool const pending = e.spec.family == mem_family::pending;
    auto snaps = with_adapter(*env, [&](auto a) { return replay(a, *env, traces, pending); });
    auto const labels = checkpoint_labels(e.spec);
    for (std::size_t i = 0; i < snaps.size(); ++i) {
      double live = 0;
      for (auto const& tr : traces) {
        live += static_cast<double>(tr.cp_live[i]);
      }
      snaps[i].live  = live;
      snaps[i].label = i < labels.size() ? labels[i] : snaps[i].label;
    }
    // Threads have exited: their caches went back to the instance.
    snaps.push_back(probe(*env, "exited"));
    snaps.back().live = 0;
    trim(*env);
    snaps.push_back(probe(*env, "trimmed"));
    snaps.back().live = 0;
    std::vector<std::string> cps;
    for (auto const& sp : snaps) {
      cps.push_back(sp.json());
    }
    return head + ",\"ideal_peak\":" + std::to_string(ideal) +
           ",\"checkpoints\":" + json_array(cps) + "}";
  } catch (std::exception const& ex) {
    json_obj o;
    o.str("error", describe_failure(ex));
    std::string err = o.done();
    return head + "," + err.substr(1);
  }
}

std::string self_exe()
{
  char buf[4096];
  ssize_t const n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) { throw std::runtime_error("readlink /proc/self/exe failed"); }
  buf[n] = '\0';
  return buf;
}

std::string shell_quote(std::string const& s)
{
  std::string out = "'";
  for (char const c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  return out + "'";
}

/// malloc measurements run in a fresh process each, so that glibc arenas left
/// over from earlier measurements neither inflate nor absorb the numbers.
std::string run_in_child(std::size_t index)
{
  std::string cmd = shell_quote(self_exe());
  for (auto const& f : g_opt.forwarded) {
    cmd += " " + shell_quote(f);
  }
  cmd += " --child-exp=" + std::to_string(index);
  std::FILE* p = ::popen(cmd.c_str(), "r");
  if (p == nullptr) { throw std::runtime_error("popen failed"); }
  std::string out;
  char buf[4096];
  while (std::fgets(buf, sizeof(buf), p) != nullptr) {
    out += buf;
  }
  int const status      = ::pclose(p);
  std::size_t const pos = out.find("PAB_JSON:");
  if (status != 0 || pos == std::string::npos) {
    json_obj o;
    o.u64("index", index)
      .str("error", "child process failed (status " + std::to_string(status) + ")");
    return o.done();
  }
  std::string line = out.substr(pos + 9);
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
    line.pop_back();
  }
  return line;
}

/// Section 3: internal fragmentation of the size-class tables (A/B, C), of
/// malloc (malloc_usable_size) and of the cudaMemPool (used_bytes vs requested).
std::vector<std::string> internal_fragmentation()
{
  std::vector<std::string> out;
  std::size_t const n = 200000;
  for (std::size_t const hi : {8 * KiB, 32 * KiB}) {
    dist const d{64, hi};
    rng64 r{seed_for(seed_internal, 0, d.lo, d.hi)};
    std::vector<std::size_t> sizes(n);
    for (auto& s : sizes) {
      s = draw(r, d);
    }
    double req = 0, tcache = 0, span_tail = 0, slab = 0, usable = 0;
    for (std::size_t const s : sizes) {
      req += static_cast<double>(s);
      auto const c  = tc::class_of(s);
      auto const cb = static_cast<double>(tc::class_size(c));
      tcache += cb;
      // Bytes of span left over after the last whole block, charged per block.
      double const tail = static_cast<double>(tc::span_size % tc::class_size(c));
      span_tail += tail / static_cast<double>(tc::blocks_per_span(c));
      if (s <= small_limit) {
        slab += static_cast<double>(small_pinned_host_memory_resource::SLAB_SIZES
                                      [small_pinned_host_memory_resource::slab_index_for(s)]);
      }
    }
    for (std::size_t i = 0; i < 20000; ++i) {
      void* p = std::malloc(sizes[i]);
      usable += static_cast<double>(::malloc_usable_size(p));
      std::free(p);
    }
    double req20k = 0;
    for (std::size_t i = 0; i < 20000; ++i) {
      req20k += static_cast<double>(sizes[i]);
    }
    // cudaMemPool: its used_bytes counts requested bytes, so its rounding is
    // measured from the address gaps between neighbouring live blocks (gap >=
    // size, < 1 MiB: same chunk) and as reserved / requested once the pool
    // holds about 128 MiB (32 MiB with --quick) of the distribution.
    double pool_used = nan_v, pool_gap = nan_v, pool_footprint = nan_v, pool_requested = 0;
    try {
      pinned_host_mempool_resource pool(pool_config(0));
      double const target = static_cast<double>(g_opt.quick ? 32 * MiB : 128 * MiB);
      std::vector<std::pair<std::uintptr_t, std::size_t>> blocks;
      for (std::size_t i = 0; i < sizes.size() && pool_requested < target; ++i) {
        void* p = pool.allocate_sync(sizes[i]);
        blocks.emplace_back(reinterpret_cast<std::uintptr_t>(p), sizes[i]);
        pool_requested += static_cast<double>(sizes[i]);
      }
      auto const st  = pool.stats().at(0);
      pool_used      = static_cast<double>(st.used_bytes);
      pool_footprint = static_cast<double>(st.reserved_bytes) / pool_requested - 1.0;
      std::vector<std::pair<std::uintptr_t, std::size_t>> sorted = blocks;
      std::sort(sorted.begin(), sorted.end());
      double gap_sum = 0, size_sum = 0;
      for (std::size_t i = 0; i + 1 < sorted.size(); ++i) {
        std::uintptr_t const gap = sorted[i + 1].first - sorted[i].first;
        if (gap >= sorted[i].second && gap < MiB) {
          gap_sum += static_cast<double>(gap);
          size_sum += static_cast<double>(sorted[i].second);
        }
      }
      pool_gap = size_sum > 0 ? gap_sum / size_sum - 1.0 : nan_v;
      for (auto const& [addr, bytes] : blocks) {
        pool.deallocate_sync(reinterpret_cast<void*>(addr), bytes);
      }
      cuda_check(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize");
    } catch (std::exception const& e) {
      std::fprintf(stderr, "internal fragmentation (D): %s\n", e.what());
    }
    json_obj o;
    o.str("family", "internal")
      .str("dist", dist_name(d))
      .u64("samples", n)
      .num("requested", req)
      .num("tcache_class_bytes", tcache)
      .num("tcache_internal", (tcache - req) / req)
      .num("tcache_span_tail", span_tail / req)
      .num("small_slab_internal", hi <= small_limit ? (slab - req) / req : nan_v)
      .num("malloc_usable_internal", (usable - req20k) / req20k)
      .num("malloc_chunk_internal", (usable + 8.0 * 20000 - req20k) / req20k)
      .num("mempool_used_minus_requested", (pool_used - pool_requested) / pool_requested)
      .num("mempool_gap_internal", pool_gap)
      .num("mempool_reserved_over_requested", pool_footprint)
      .num("mempool_requested", pool_requested)
      .num("requested_20k", req20k);
    out.push_back(o.done());
  }
  return out;
}

/// The allocator configuration defaults compiled into this binary.
std::string defaults_json()
{
  pinned_host_tcache_config const c{};
  numa_pinned_host_tcache_config const nc{};
  pinned_host_mempool_config const mc{};
  json_obj o;
  o.u64("small_threshold", c.small_threshold)
    .u64("superblock_size", c.superblock_size)
    .u64("initial_superblocks", c.initial_superblocks)
    .u64("bin_bytes", c.bin_bytes)
    .u64("max_bin_blocks", c.max_bin_blocks)
    .u64("stream_cache_bytes", c.stream_cache_bytes)
    .u64("max_parked_streams", c.max_parked_streams)
    .u64("max_parked_bytes", c.max_parked_bytes)
    .u64("max_limbo_batches", c.max_limbo_batches)
    .u64("max_limbo_bytes", c.max_limbo_bytes)
    .u64("thread_span_cache_spans", c.thread_span_cache_spans)
    .u64("orphan_sync_threshold_bytes", c.orphan_sync_threshold_bytes)
    .u64("orphan_sync_threshold_sets", c.orphan_sync_threshold_sets)
    .u64("spare_heaps", c.spare_heaps)
    .str("stream_policy",
         c.stream_policy == tcache_stream_policy::same_stream_reuse ? "same_stream_reuse"
                                                                    : "event_per_free")
    .u64("numa_refresh_interval", nc.numa_refresh_interval)
    .str("numa_use_rseq", nc.use_rseq ? "yes" : "no")
    .u64("mempool_default_initial_pool_size", mc.initial_pool_size)
    .u64("small_pinned_block_size_used", c_block_size);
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
  json_obj o;
  o.raw("cpus", cpus)
    .str("cpu_map", cpu_map_string())
    .str("clock", clock_name)
    .num("clock_hz", ck.hz)
    .num("clock_overhead_ns", ck.overhead_ns)
    .num("clock_overhead_slow_ns", ck.overhead_slow_ns)
    .num("clock_period_ns", ck.period_ns)
    .num("clock_resolution_ns", ck.resolution_ns)
    .str("rlimit_memlock", rl.rlim_cur == RLIM_INFINITY ? "unlimited" : std::to_string(rl.rlim_cur))
    .u64("page_size", static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE)))
    .u64("cuda_runtime", static_cast<std::uint64_t>(runtime))
    .u64("cuda_driver", static_cast<std::uint64_t>(driver))
    .u64("gpus", static_cast<std::uint64_t>(devices))
    .str("gpu0", gpu)
    .u64("numa_node", static_cast<std::uint64_t>(any_node()))
    .u64("seed", g_opt.seed)
    .u64("max_pinned_bytes", g_opt.max_pinned)
    .num("window_ms", g_opt.window_ms)
    .num("warmup_ms", g_opt.warmup_ms)
    .num("latency_ms", g_opt.latency_ms)
    .u64("reps", g_opt.reps)
    .u64("mix_slots", g_opt.mix_slots)
    .u64("cross_batch", g_opt.cross_batch)
    .u64("ring_capacity", g_opt.ring_capacity)
    .u64("sample_one_in", sample_one)
    .u64("min_samples", g_opt.min_samples)
    .num("latency_cap_ms", g_opt.latency_cap_ms)
    .u64("min_steps", g_opt.min_steps)
    .raw("tcache_defaults", defaults_json())
    .str("quick", g_opt.quick ? "yes" : "no")
    .str("mallinfo2", get_mallinfo2() != nullptr ? "yes" : "no");
  return o.done();
}

int run_memory_section()
{
  auto const exps = memory_experiments();
  std::vector<std::string> records;
  if (family_selected(mem_family::frag)) {
    for (auto& r : internal_fragmentation()) {
      records.push_back(std::move(r));
    }
  }
  auto const start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < exps.size(); ++i) {
    auto const& e   = exps[i];
    auto const t0   = std::chrono::steady_clock::now();
    std::string rec = e.v.id == alloc_id::E ? run_in_child(i) : run_experiment(e, i);
    double const s  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[memory %zu/%zu] %-34s t:%-2u %-9s %6.2f s%s\n",
                i + 1,
                exps.size(),
                e.spec.name.c_str(),
                e.threads,
                e.v.name,
                s,
                rec.find("\"error\"") != std::string::npos ? "  ERROR" : "");
    std::fflush(stdout);
    records.push_back(std::move(rec));
  }
  std::printf("memory section: %.1f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  std::string const doc =
    "{\"context\":" + context_json() + ",\n\"records\":" + json_array(records) + "}\n";
  if (g_opt.json_out.empty()) {
    std::fputs(doc.c_str(), stdout);
  } else {
    std::FILE* f = std::fopen(g_opt.json_out.c_str(), "w");
    if (f == nullptr) {
      std::fprintf(stderr, "cannot write %s\n", g_opt.json_out.c_str());
      return 1;
    }
    std::fputs(doc.c_str(), f);
    std::fclose(f);
  }
  return 0;
}

int run_child()
{
  auto const exps = memory_experiments();
  auto const i    = static_cast<std::size_t>(g_opt.child_exp);
  if (i >= exps.size()) {
    std::fprintf(stderr, "child: no experiment %zu\n", i);
    return 1;
  }
  std::string const rec = run_experiment(exps[i], i);
  std::printf("PAB_JSON:%s\n", rec.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    parse_options(argc, argv);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  // A child measures malloc only and must not initialize CUDA.
  if (g_opt.child_exp >= 0) { return run_child(); }

  bool const tp      = g_opt.section == "throughput" || g_opt.section == "all";
  bool const mem     = g_opt.section == "memory" || g_opt.section == "all";
  bool const context = g_opt.section == "context";
  if (!tp && !mem && !context) {
    std::fprintf(stderr, "error: --section must be throughput, memory, context or all\n");
    return 2;
  }
  if (context) {
    std::printf("%s\n", context_json().c_str());
    return 0;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
      !pinned_host_mempool_resource::is_supported()) {
    std::fprintf(stderr, "error: needs a GPU with host-NUMA memory pool support\n");
    return 2;
  }
  auto const& ck = bench_clock();
  std::printf("CPUs, fastest first (threads pinned in this order): %s\n", cpu_map_string().c_str());
  std::printf(
    "clock %s: %.3f MHz, read cost %.1f ns fastest CPU / %.1f ns slowest CPU (median"
    " back-to-back), resolution %.2f ns\n",
    clock_name,
    ck.hz / 1e6,
    ck.overhead_ns,
    ck.overhead_slow_ns,
    ck.resolution_ns);
  std::printf(
    "seed 0x%llx; ns per call = one allocate or one deallocate; latency sampled 1 call in %llu\n",
    static_cast<unsigned long long>(g_opt.seed),
    static_cast<unsigned long long>(sample_one));
  std::fflush(stdout);

  int rc = 0;
  try {
    if (tp) {
      benchmark::Initialize(&argc, argv);
      if (benchmark::ReportUnrecognizedArguments(argc, argv)) { return 2; }
      benchmark::AddCustomContext("pab_context", context_json());
      register_throughput();
      benchmark::RunSpecifiedBenchmarks();
      benchmark::Shutdown();
    }
    g_shared.reset();
    if (mem) { rc = run_memory_section(); }
  } catch (std::exception const& e) {
    std::fprintf(stderr, "error: %s\n", describe_failure(e).c_str());
    rc = 1;
  }
  g_shared.reset();
  return rc;
}
