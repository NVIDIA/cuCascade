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

// pinned_host_pool_memory_resource benchmarks. The "Benchmark" part of the "Pinned Host Pool"
// section of `docs/memory-management.md` describes each case and lists the raw cudaMemPool_t
// baselines to compare the results with by hand. Every pool requests NUMA node 0 and all work runs
// on device 0.

#include <cucascade/cuda/stream.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using cucascade::memory::pinned_host_pool_memory_resource;

constexpr std::size_t kKiB = std::size_t{1} << 10;
constexpr std::size_t kMiB = std::size_t{1} << 20;

constexpr int kNumaNode                  = 0;
constexpr int kDeviceId                  = 0;
constexpr std::size_t kAlignment         = pinned_host_pool_memory_resource::pool_alignment;
constexpr std::size_t kMinPoolBytes      = 64 * kMiB;
constexpr std::size_t kLargestBytes      = 256 * kMiB;
constexpr std::size_t kThreadedBytes     = 4 * kKiB;
constexpr std::size_t kWarmUpCycles      = 16;
constexpr std::size_t kCyclesPerBatch    = 256;
constexpr std::size_t kColdGrowthThreads = 8;

using clock_type = std::chrono::steady_clock;

[[nodiscard]] double seconds_since(clock_type::time_point start)
{
  return std::chrono::duration<double>(clock_type::now() - start).count();
}

[[nodiscard]] std::size_t size_arg(benchmark::State const& state)
{
  return static_cast<std::size_t>(state.range(0));
}

[[nodiscard]] rmm::cuda_stream make_stream()
{
  return rmm::cuda_stream{rmm::cuda_stream::flags::non_blocking};
}

/**
 * @brief Returns the message of the exception held by `error`.
 */
[[nodiscard]] std::string describe(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown exception";
  }
}

/**
 * @brief Returns the `max_pool_bytes` for a pool that must hold `bytes` at once.
 *
 * The driver reserves HostNuma pool memory in multi-megabyte growth steps (for example 32 MiB),
 * which can exceed small requests, so the limit is floored at `kMinPoolBytes` and doubled.
 */
[[nodiscard]] constexpr std::size_t pool_limit(std::size_t bytes)
{
  return std::max(kMinPoolBytes, 2 * bytes);
}

/**
 * @brief Allocates `bytes` on `stream`, waits for the allocation and writes its first byte from the
 *        host.
 */
[[nodiscard]] void* allocate_and_touch(pinned_host_pool_memory_resource& pool,
                                       rmm::cuda_stream const& stream,
                                       std::size_t bytes)
{
  auto const stream_ref = ::cuda::stream_ref{stream.value()};
  void* const ptr       = pool.allocate(stream_ref, bytes, kAlignment);
  try {
    stream.synchronize();
  } catch (...) {
    pool.deallocate(stream_ref, ptr, bytes, kAlignment);
    throw;
  }
  *static_cast<char volatile*>(ptr) = 1;
  return ptr;
}

/**
 * @brief Runs one cycle: `allocate_and_touch`, then stream-ordered free on `stream`.
 */
void run_cycle(pinned_host_pool_memory_resource& pool,
               rmm::cuda_stream const& stream,
               std::size_t bytes)
{
  pool.deallocate(
    ::cuda::stream_ref{stream.value()}, allocate_and_touch(pool, stream, bytes), bytes, kAlignment);
}

/**
 * @brief Coordinates a fixed team of persistent worker threads across barrier-synchronized steps.
 *
 * Each worker runs `init(index)` once before construction returns, then waits at `_start` for each
 * `run_step()` call. If thread creation or `init` fails, already-started workers are released and
 * joined before the exception propagates.
 */
template <typename InitFn, typename StepFn>
class worker_team {
 public:
  worker_team(std::size_t count, InitFn init, StepFn step)
    : _count{count},
      _step{std::move(step)},
      _ready{static_cast<std::ptrdiff_t>(count + 1)},
      _start{static_cast<std::ptrdiff_t>(count + 1)},
      _done{static_cast<std::ptrdiff_t>(count + 1)},
      _errors(count)
  {
    _workers.reserve(count);
    try {
      for (std::size_t i = 0; i < count; ++i) {
        _workers.emplace_back([this, &init, i] {
          try {
            init(i);
          } catch (...) {
            _errors[i] = std::current_exception();
          }
          _ready.arrive_and_wait();
          for (;;) {
            _start.arrive_and_wait();
            if (_stop_workers) { return; }
            try {
              _step(i);
            } catch (...) {
              _errors[i] = std::current_exception();
            }
            _done.arrive_and_wait();
          }
        });
      }
    } catch (...) {
      for (std::size_t i = _workers.size(); i < _count; ++i) {
        _ready.arrive_and_drop();
        _start.arrive_and_drop();
      }
      _ready.arrive_and_wait();
      shutdown();
      throw;
    }

    _ready.arrive_and_wait();
    if (auto const error = first_error()) {
      shutdown();
      std::rethrow_exception(error);
    }
  }

  ~worker_team() { shutdown(); }

  worker_team(worker_team const&)            = delete;
  worker_team& operator=(worker_team const&) = delete;
  worker_team(worker_team&&)                 = delete;
  worker_team& operator=(worker_team&&)      = delete;

  void run_step()
  {
    _start.arrive_and_wait();
    _done.arrive_and_wait();
  }

  [[nodiscard]] std::exception_ptr first_error() const noexcept
  {
    auto const it = std::find_if(
      _errors.begin(), _errors.end(), [](std::exception_ptr const& e) { return e != nullptr; });
    return it != _errors.end() ? *it : nullptr;
  }

 private:
  void shutdown() noexcept
  {
    if (_shut_down) { return; }
    _shut_down    = true;
    _stop_workers = true;
    _start.arrive_and_wait();
    _workers.clear();
  }

  std::size_t _count{};
  StepFn _step;
  std::barrier<> _ready;
  std::barrier<> _start;
  std::barrier<> _done;
  bool _stop_workers{false};
  bool _shut_down{false};
  std::vector<std::exception_ptr> _errors;
  std::vector<std::jthread> _workers;
};

void BM_PoolWarmCycle(benchmark::State& state)
{
  auto const bytes  = size_arg(state);
  auto const stream = make_stream();
  pinned_host_pool_memory_resource pool{kNumaNode, pool_limit(bytes)};
  for (std::size_t i = 0; i < kWarmUpCycles; ++i) {
    run_cycle(pool, stream, bytes);
  }
  stream.synchronize();

  for (auto _ : state) {
    run_cycle(pool, stream, bytes);
  }
  stream.synchronize();
}

/**
 * @brief Times warm `kThreadedBytes` cycles across 1, 2, 8 and 32 concurrent worker threads.
 *
 * Each step runs until every worker has completed at least `kCyclesPerBatch` cycles while faster
 * threads keep cycling and counting, so contention stays constant and every completed cycle in the
 * window is included in the rate.
 */
void BM_PoolWarmCycleThreads(benchmark::State& state)
{
  auto const thread_count = size_arg(state);
  pinned_host_pool_memory_resource pool{kNumaNode, pool_limit(thread_count * kThreadedBytes)};

  // Pre-hold one buffer per thread simultaneously so the pool never grows during timed batches.
  {
    auto const setup_stream = make_stream();
    auto const stream_ref   = ::cuda::stream_ref{setup_stream.value()};
    std::vector<void*> held;
    held.reserve(thread_count);
    {
      auto const free_held = cucascade::utils::on_scope_exit{[&]() noexcept {
        for (void* const ptr : held) {
          pool.deallocate(stream_ref, ptr, kThreadedBytes, kAlignment);
        }
      }};
      for (std::size_t i = 0; i < thread_count; ++i) {
        held.push_back(pool.allocate(stream_ref, kThreadedBytes, kAlignment));
      }
      setup_stream.synchronize();
    }
    setup_stream.synchronize();
  }

  std::vector<std::optional<rmm::cuda_stream>> streams(thread_count);
  std::vector<double> worker_seconds(thread_count, 0.0);
  std::vector<std::size_t> worker_cycles(thread_count, 0);
  std::atomic<std::size_t> remaining{0};
  std::atomic<bool> abort_batch{false};

  worker_team team{thread_count,
                   [&](std::size_t i) {
                     CUCASCADE_CUDA_TRY(cudaSetDevice(kDeviceId));
                     streams[i].emplace(make_stream());
                     for (std::size_t c = 0; c < kWarmUpCycles; ++c) {
                       run_cycle(pool, *streams[i], kThreadedBytes);
                     }
                     streams[i]->synchronize();
                   },
                   [&](std::size_t i) {
                     bool counted = false;
                     try {
                       std::size_t cycles = 0;
                       auto const start   = clock_type::now();
                       for (; cycles < kCyclesPerBatch; ++cycles) {
                         if (abort_batch.load(std::memory_order_relaxed)) { break; }
                         run_cycle(pool, *streams[i], kThreadedBytes);
                       }
                       counted = true;
                       if (remaining.fetch_sub(1, std::memory_order_acq_rel) > 1) {
                         while (remaining.load(std::memory_order_acquire) != 0 &&
                                !abort_batch.load(std::memory_order_relaxed)) {
                           run_cycle(pool, *streams[i], kThreadedBytes);
                           ++cycles;
                         }
                       }
                       worker_seconds[i] = seconds_since(start);
                       worker_cycles[i]  = cycles;
                       streams[i]->synchronize();
                     } catch (...) {
                       abort_batch.store(true, std::memory_order_relaxed);
                       if (!counted) { remaining.fetch_sub(1, std::memory_order_acq_rel); }
                       throw;
                     }
                   }};

  double total_thread_seconds = 0.0;
  std::size_t total_cycles    = 0;
  while (state.KeepRunningBatch(static_cast<benchmark::IterationCount>(kCyclesPerBatch))) {
    remaining.store(thread_count, std::memory_order_relaxed);
    abort_batch.store(false, std::memory_order_relaxed);
    team.run_step();
    if (auto const error = team.first_error()) {
      state.SkipWithError(describe(error));
      break;
    }

    double step_thread_seconds = 0.0;
    std::size_t step_cycles    = 0;
    for (std::size_t i = 0; i < thread_count; ++i) {
      step_thread_seconds += worker_seconds[i];
      step_cycles += worker_cycles[i];
    }
    double const seconds_per_cycle = step_thread_seconds / static_cast<double>(step_cycles);
    state.SetIterationTime(static_cast<double>(kCyclesPerBatch) * seconds_per_cycle);
    total_thread_seconds += step_thread_seconds;
    total_cycles += step_cycles;
  }

  if (total_thread_seconds > 0.0) {
    state.counters["cycles_per_s"] =
      static_cast<double>(thread_count) * static_cast<double>(total_cycles) / total_thread_seconds;
  }
}

void BM_PoolFirstAllocation(benchmark::State& state)
{
  auto const bytes  = size_arg(state);
  auto const stream = make_stream();
  for (auto _ : state) {
    pinned_host_pool_memory_resource pool{kNumaNode, pool_limit(bytes)};
    auto const start = clock_type::now();
    void* const ptr  = allocate_and_touch(pool, stream, bytes);
    state.SetIterationTime(seconds_since(start));
    pool.deallocate(::cuda::stream_ref{stream.value()}, ptr, bytes, kAlignment);
    stream.synchronize();
  }
}

/**
 * @brief Times `kColdGrowthThreads` ready worker threads that each allocate and touch one buffer at
 *        once on a new, empty pool; pool creation and frees run untimed.
 */
void BM_PoolColdGrowth(benchmark::State& state)
{
  auto const total_bytes      = size_arg(state);
  auto const bytes_per_thread = total_bytes / kColdGrowthThreads;

  std::vector<std::optional<rmm::cuda_stream>> streams(kColdGrowthThreads);
  std::vector<void*> ptrs(kColdGrowthThreads, nullptr);
  std::optional<pinned_host_pool_memory_resource> pool;

  worker_team team{
    kColdGrowthThreads,
    [&](std::size_t i) {
      CUCASCADE_CUDA_TRY(cudaSetDevice(kDeviceId));
      streams[i].emplace(make_stream());
      streams[i]->synchronize();
    },
    [&](std::size_t i) { ptrs[i] = allocate_and_touch(*pool, *streams[i], bytes_per_thread); }};

  for (auto _ : state) {
    pool.emplace(kNumaNode, pool_limit(total_bytes));
    auto const start = clock_type::now();
    team.run_step();
    state.SetIterationTime(seconds_since(start));

    for (std::size_t i = 0; i < kColdGrowthThreads; ++i) {
      if (ptrs[i] != nullptr) {
        pool->deallocate(
          ::cuda::stream_ref{streams[i]->value()}, ptrs[i], bytes_per_thread, kAlignment);
        ptrs[i] = nullptr;
      }
    }
    for (auto const& stream : streams) {
      stream->synchronize();
    }
    pool.reset();

    if (auto const error = team.first_error()) {
      state.SkipWithError(describe(error));
      break;
    }
  }
}

enum class copy_direction { HOST_TO_DEVICE, DEVICE_TO_HOST };

void BM_PoolCopy(benchmark::State& state, copy_direction direction)
{
  auto const stream = make_stream();
  pinned_host_pool_memory_resource pool{kNumaNode, pool_limit(kLargestBytes)};
  auto free_host = [&pool](void* ptr) { pool.deallocate_sync(ptr, kLargestBytes, kAlignment); };
  std::unique_ptr<void, decltype(free_host)> const host_buffer{
    pool.allocate_sync(kLargestBytes, kAlignment), free_host};
  void* const host = host_buffer.get();
  std::memset(host, 1, kLargestBytes);
  rmm::device_buffer device{kLargestBytes, stream};
  CUCASCADE_CUDA_TRY(cudaMemsetAsync(device.data(), 1, kLargestBytes, stream.value()));

  bool const to_device  = direction == copy_direction::HOST_TO_DEVICE;
  void* const dst       = to_device ? device.data() : host;
  void const* const src = to_device ? host : device.data();

  CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, src, kLargestBytes, cudaMemcpyDefault, stream.value()));
  stream.synchronize();

  double total_seconds = 0.0;
  for (auto _ : state) {
    auto const start = clock_type::now();
    CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, src, kLargestBytes, cudaMemcpyDefault, stream.value()));
    stream.synchronize();
    auto const elapsed = seconds_since(start);
    state.SetIterationTime(elapsed);
    total_seconds += elapsed;
  }

  // Not SetBytesProcessed: it reports binary units (2^30 bytes), while the baseline is in 10^9
  // bytes per second.
  state.counters["GB_per_s"] = static_cast<double>(kLargestBytes) *
                               static_cast<double>(state.iterations()) / total_seconds / 1e9;
}

}  // namespace

BENCHMARK(BM_PoolWarmCycle)
  ->RangeMultiplier(4)
  ->Range(64, static_cast<std::int64_t>(kLargestBytes))
  ->ArgName("bytes")
  ->UseRealTime()
  ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_PoolWarmCycleThreads)
  ->Arg(1)
  ->Arg(2)
  ->Arg(8)
  ->Arg(32)
  ->ArgName("threads")
  ->UseManualTime()
  ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_PoolFirstAllocation)
  ->Arg(static_cast<std::int64_t>(16 * kMiB))
  ->Arg(static_cast<std::int64_t>(kLargestBytes))
  ->ArgName("bytes")
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);

BENCHMARK(BM_PoolColdGrowth)
  ->Arg(static_cast<std::int64_t>(16 * kMiB))
  ->Arg(static_cast<std::int64_t>(kLargestBytes))
  ->ArgName("total_bytes")
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);

BENCHMARK_CAPTURE(BM_PoolCopy, h2d, copy_direction::HOST_TO_DEVICE)
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);

BENCHMARK_CAPTURE(BM_PoolCopy, d2h, copy_direction::DEVICE_TO_HOST)
  ->UseManualTime()
  ->Unit(benchmark::kMillisecond);
