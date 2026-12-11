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
 * Pieces shared by the allocator benchmarks (benchmark_pinned_host_allocators.cpp,
 * benchmark_fixed_size_host_memory_resource.cpp): a cheap monotonic clock and
 * its measured cost, a log-linear latency histogram, worker threads pinned
 * fastest core first with a spin barrier, seeded random numbers, block
 * patterns for validation, machine load from /proc/stat, the random-gap
 * latency sampler, and a minimal JSON writer.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <sched.h>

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
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace cucascade {
namespace benchmark_harness {

/// One call of each kind in this many is timed in a latency window (fast calls).
inline constexpr std::uint64_t sample_one = 64;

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
inline double counter_hz()
{
  std::uint64_t f;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return static_cast<double>(f);
}
inline constexpr char const* clock_name = "cntvct_el0 (isb; mrs)";
#elif defined(__x86_64__)
inline std::uint64_t tick() noexcept
{
  unsigned aux;
  std::uint64_t const v = __rdtscp(&aux);
  _mm_lfence();
  return v;
}
inline void cpu_relax() noexcept { _mm_pause(); }
inline double counter_hz()
{
  auto const c0 = tick();
  auto const s0 = std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::milliseconds{50});
  auto const c1 = tick();
  auto const s1 = std::chrono::steady_clock::now();
  return static_cast<double>(c1 - c0) / std::chrono::duration<double>(s1 - s0).count();
}
inline constexpr char const* clock_name = "rdtscp + lfence (calibrated against steady_clock)";
#else
inline std::uint64_t tick() noexcept
{
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch())
                                      .count());
}
inline void cpu_relax() noexcept { std::this_thread::yield(); }
inline double counter_hz() { return 1e9; }
inline constexpr char const* clock_name = "std::chrono::steady_clock";
#endif

struct clock_info {
  double hz{};
  double ns_per_tick{};
  double overhead_ns{};       ///< Median back-to-back read cost on the fastest CPU
  double overhead_slow_ns{};  ///< The same on the slowest CPU
  double period_ns{};         ///< One counter period (nominal frequency)
  double resolution_ns{};     ///< Smallest non-zero back-to-back difference (the counter's step)
};

inline void pin_to(std::size_t cpu);
struct cpu_entry;
inline std::vector<cpu_entry> const& cpus_by_speed();
inline std::size_t cpu_of(cpu_entry const& c);

/// Median and smallest non-zero back-to-back difference of two clock reads,
/// in ticks, on @p cpu (or unpinned if negative).
struct read_cost {
  double median;
  double min_step;
};

inline read_cost clock_read_cost(long cpu)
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

inline clock_info const& bench_clock()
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
inline std::vector<cpu_entry> const& cpus_by_speed()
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

inline std::string cpu_map_string()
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

inline std::size_t cpu_of(cpu_entry const& c) { return c.cpu; }

inline void pin_to(std::size_t cpu)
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

inline void cuda_check(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

/// The index of the calling worker thread inside run_threads_on_cores (-1 on
/// any other thread).
inline thread_local int t_worker_index = -1;

/// Runs body(t) on n threads pinned fastest core first; rethrows the first
/// exception after all joined (setting @p abort so the others leave their
/// barriers). With @p init_cuda each thread makes device 0's context current
/// first, as in any thread that already used CUDA.
template <class F>
void run_threads_on_cores(unsigned n, std::atomic<bool>& abort, bool init_cuda, F&& body)
{
  auto const& cpus = cpus_by_speed();
  std::exception_ptr error;
  std::mutex error_mutex;
  std::vector<std::thread> threads;
  threads.reserve(n);
  for (unsigned t = 0; t < n; ++t) {
    threads.emplace_back([&, t] {
      if (!cpus.empty()) { pin_to(cpus[t % cpus.size()].cpu); }
      t_worker_index = static_cast<int>(t);
      try {
        if (init_cuda) { cuda_check(cudaSetDevice(0), "cudaSetDevice"); }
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

// ---------------------------------------------------------------------------
// Deterministic random numbers, block patterns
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

/// A seed derived from the run's seed and what it is for (purpose, thread and
/// two free parameters), so every trace is a function of those only.
inline std::uint64_t mix_seed(
  std::uint64_t seed, std::uint64_t purpose, std::uint64_t thread, std::uint64_t a, std::uint64_t b)
{
  rng64 r{seed ^ (purpose * 0xD1B54A32D192ED03ULL) ^ (thread * 0xABC98388FB8FAC03ULL) ^
          (a * 0x8CB92BA72F3D8DD7ULL) ^ (b * 0x9E3779B97F4A7C55ULL)};
  return r.next();
}

inline std::uint64_t pattern_key(std::uint64_t t, std::uint64_t i) noexcept
{
  return (t << 40) ^ (i * 0x9E3779B97F4A7C15ULL) ^ 0x5A5AULL;
}

/// Writes key + word index over the whole block.
inline void fill_full(void* p, std::size_t bytes, std::uint64_t key) noexcept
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

inline bool check_full(void const* p, std::size_t bytes, std::uint64_t key) noexcept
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
inline void mark(void* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto* b                  = static_cast<unsigned char*>(p);
  std::uint64_t const tail = ~key;
  std::memcpy(b, &key, 8);
  std::memcpy(b + bytes - 8, &tail, 8);
}

inline bool check_mark(void const* p, std::size_t bytes, std::uint64_t key) noexcept
{
  auto const* b = static_cast<unsigned char const*>(p);
  std::uint64_t head;
  std::uint64_t tail;
  std::memcpy(&head, b, 8);
  std::memcpy(&tail, b + bytes - 8, 8);
  return head == key && tail == ~key;
}

// ---------------------------------------------------------------------------
// Machine load, latency sampling, medians
// ---------------------------------------------------------------------------

/// CPU time counters of the whole machine (/proc/stat, first line), in jiffies.
struct cpu_times {
  double busy{0};
  double total{0};
  double steal{0};
};

inline cpu_times read_cpu_times()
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

/// Runs @p f through the sampler when @p S: kind 0 counts against the
/// allocate histogram, kind 1 against the free histogram. Without @p S it is
/// a plain call.
template <bool S, class F>
inline decltype(auto) sampled_call(sampler* sp, int kind, F&& f)
{
  if constexpr (S) {
    std::uint64_t& next = kind == 0 ? sp->next_a : sp->next_f;
    if (--next == 0) {
      latency_hist* const h  = kind == 0 ? sp->ha : sp->hf;
      std::uint64_t const t0 = tick();
      if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
        f();
        std::uint64_t const t1 = tick();
        h->add(t1 - t0);
        sp->last = t1;
        next     = sp->gap();
        return;
      } else {
        decltype(auto) r       = f();
        std::uint64_t const t1 = tick();
        h->add(t1 - t0);
        sp->last = t1;
        next     = sp->gap();
        return r;
      }
    }
  } else {
    (void)sp;
    (void)kind;
  }
  return f();
}

/// Mean sampling gap for a call that takes @p ns: 1 in 64 for fast calls,
/// every call from about 1 us (the clock read then costs < 3 %).
inline std::uint64_t sample_mean_for(double ns)
{
  if (!(ns > 100.0)) { return sample_one; }
  if (ns >= 1000.0) { return 1; }
  return std::clamp<std::uint64_t>(
    static_cast<std::uint64_t>(std::lround(6400.0 / ns)), 1, sample_one);
}

inline double median_of(std::vector<double> v)
{
  if (v.empty()) { return std::numeric_limits<double>::quiet_NaN(); }
  std::sort(v.begin(), v.end());
  std::size_t const n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// Whether worker @p t runs on one of the fastest CPUs.
inline bool on_fast_core(unsigned t)
{
  auto const& cpus = cpus_by_speed();
  if (cpus.empty()) { return true; }
  return cpus[t % cpus.size()].khz == cpus.front().khz;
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

inline std::string json_array(std::vector<std::string> const& items)
{
  std::string s = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) { s += ",\n"; }
    s += items[i];
  }
  return s + "]";
}

}  // namespace benchmark_harness
}  // namespace cucascade
