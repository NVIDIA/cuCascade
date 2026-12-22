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

// Cost of serving a parquet-style scatter of column-chunk ranges to the device from a fully
// resident cache, by a pool of worker threads, one split (file) and one CUDA stream per worker.
//
// The data are real files.  Each split reads 100-300 ranges (drawn per split) of 750 KiB-2.5 MiB.
// A split's ranges are scattered and never overlap: one per equal stripe of the file, at a random
// place inside it.  Every case first prefetches its ranges so the cache holds them, checks the
// bytes that arrive on the device against the files, then times the loop.  One iteration is every
// worker serving its own split, so time is the slowest worker's, stream synchronization included.
//
//   vectored   each worker makes one fs_cache::device_read_ranges_async call for its split.
//   per_range  each worker makes one fs_cache::device_read_async call per range, then waits for
//              them all.
//   direct     (reference) each worker pins its advised chunks, enqueues one device_copy_batch
//              for its split and waits: no lookup, no future.
//
//   CUCASCADE_BENCH_FILES  glob of the files to read, default ~/Documents/tpch/sf200/lineitem/*
//                          (the files must be on a disk-backed filesystem: the cache's uring reads
//                          may use O_DIRECT, which tmpfs refuses).  The argument is the number of
//                          workers, and of splits: one file each.

#include "utils/test_memory_resources.hpp"

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <benchmark/benchmark.h>
#include <fcntl.h>
#include <glob.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace cucascade::io::cache {

/// Reaches the cache's private chunk lookup, as @c datasource::fadvise does through its friend
/// access, so the benchmark can hold the chunks a scan has advised.
struct fs_cache_test_access {
  static std::vector<cached_chunk*> materialised_chunks(fs_cache& cache,
                                                        io_object const& obj,
                                                        std::size_t offset,
                                                        std::size_t size)
  {
    auto const generation = cache.generation_for(obj, nullptr);
    return cache.ranges_in_cache(generation.get(), offset, size, coverage_policy::partial, nullptr);
  }
};

}  // namespace cucascade::io::cache

namespace {

constexpr std::size_t KiB        = 1UL << 10;
constexpr std::size_t MiB        = 1UL << 20;
constexpr std::size_t host_bytes = 6144 * MiB;
constexpr std::size_t dst_align  = 256;
constexpr std::uint32_t rng_seed = 20260617;

void check(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string{what} + ": " + cudaGetErrorString(status));
  }
}

/// One io_uring context with an armed prefetching cache, and the files the cases read.
struct environment {
  environment()
  {
    namespace memory = cucascade::memory;
    memory::reservation_manager_configurator builder;
    builder.set_number_of_gpus(1)
      .set_gpu_usage_limit(2ULL << 30)
      .set_reservation_fraction_per_gpu(0.75)
      .set_gpu_memory_resource_factory(cucascade::test::make_shared_current_device_resource)
      .set_per_numa_region_capacity(host_bytes)
      .use_gpu_id_as_host_id()
      .set_reservation_fraction_per_numa_region(1.0);
    manager = std::make_unique<memory::memory_reservation_manager>(builder.build());

    cucascade::io::io_config config;
    config.uring_n_reactors                      = 2;
    config.cache.mode                            = cucascade::io::cache::cache_mode::cucs;
    config.cache.eviction                        = cucascade::io::cache::eviction_policy::lru;
    config.cache.min_prefetching_budget_fraction = 0.5;
    config.cache.eviction_threshold_fraction     = 1.0;
    config.apply_cache_mode();
    cache_config = config.cache;
    registry = std::make_unique<cucascade::io::io_context_registry>(std::move(config), *manager);
    context  = registry->make_ioctx(cucascade::io::io_context_type::uring);
    if (!context) { throw std::runtime_error("uring ioctx construction failed"); }
    context->start();
    context->initialize_cache(*manager, cache_config, nullptr);
    if (context->cache() == nullptr || !context->cache()->is_armed()) {
      throw std::runtime_error("fs_cache is not armed on this backend");
    }

    std::string pattern;
    if (auto const* given = std::getenv("CUCASCADE_BENCH_FILES"); given != nullptr) {
      pattern = given;
    } else {
      pattern = std::string{std::getenv("HOME") != nullptr ? std::getenv("HOME") : ""} +
                "/Documents/tpch/sf200/lineitem/*";
    }
    glob_t found{};
    if (::glob(pattern.c_str(), 0, nullptr, &found) == 0) {
      for (std::size_t i = 0; i < found.gl_pathc; ++i) {
        files.emplace_back(found.gl_pathv[i]);
      }
    }
    ::globfree(&found);
    if (files.empty()) { throw std::runtime_error("no files match " + pattern); }
  }

  ~environment()
  {
    if (context) {
      context->shutdown_cache();
      context.reset();
    }
  }

  std::unique_ptr<cucascade::memory::memory_reservation_manager> manager;
  std::unique_ptr<cucascade::io::io_context_registry> registry;
  std::shared_ptr<cucascade::io::ioctx> context;
  cucascade::io::cache::config cache_config;
  std::vector<std::string> files;
};

environment& env()
{
  static environment instance;
  return instance;
}

struct file_range {
  std::size_t offset;
  std::size_t size;
};

/// A file's bytes at @p offset, for checking what reached the device.
std::vector<std::uint8_t> read_file_bytes(std::string const& path,
                                          std::size_t offset,
                                          std::size_t size)
{
  int const fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) { throw std::runtime_error("cannot open " + path); }
  std::vector<std::uint8_t> bytes(size);
  std::size_t done = 0;
  while (done < size) {
    auto const n = ::pread(fd, bytes.data() + done, size - done, static_cast<off_t>(offset + done));
    if (n <= 0) { break; }
    done += static_cast<std::size_t>(n);
  }
  ::close(fd);
  if (done != size) { throw std::runtime_error("short read of " + path); }
  return bytes;
}

/// One split's ranges: 100-300 of them, 750 KiB-2.5 MiB each, one per equal stripe of the file at
/// a random place inside it, so they are scattered and never overlap.
std::vector<file_range> scatter(std::size_t file_size, std::mt19937& gen)
{
  constexpr std::size_t min_bytes = 750 * KiB;
  constexpr std::size_t max_bytes = 2560 * KiB;
  auto const count                = std::uniform_int_distribution<std::size_t>{100, 300}(gen);
  auto const stripe               = file_size / count;
  std::vector<file_range> ranges;
  for (std::size_t i = 0; i < count; ++i) {
    auto const size =
      std::min(std::uniform_int_distribution<std::size_t>{min_bytes, max_bytes}(gen), stripe);
    auto const at = std::uniform_int_distribution<std::size_t>{0, stripe - size}(gen);
    ranges.push_back({i * stripe + at, size});
  }
  return ranges;
}

/// Workers that run one job per call, all at once, and return when every one has finished.
class worker_pool {
 public:
  explicit worker_pool(std::size_t n)
  {
    for (std::size_t w = 0; w < n; ++w) {
      _threads.emplace_back([this, w] { loop(w); });
    }
  }
  ~worker_pool()
  {
    {
      std::lock_guard lock{_mutex};
      _stop = true;
    }
    _wake.notify_all();
    for (auto& t : _threads) {
      t.join();
    }
  }
  worker_pool(worker_pool const&)            = delete;
  worker_pool& operator=(worker_pool const&) = delete;

  /// Run @p job(worker) on every worker; rethrows the first exception.
  void run(std::function<void(std::size_t)> job)
  {
    std::unique_lock lock{_mutex};
    _job       = std::move(job);
    _remaining = _threads.size();
    _error     = nullptr;
    ++_round;
    _wake.notify_all();
    _done.wait(lock, [this] { return _remaining == 0; });
    if (_error) { std::rethrow_exception(_error); }
  }

 private:
  void loop(std::size_t worker)
  {
    std::size_t seen = 0;
    for (;;) {
      std::function<void(std::size_t)> job;
      {
        std::unique_lock lock{_mutex};
        _wake.wait(lock, [&] { return _stop || _round != seen; });
        if (_stop) { return; }
        seen = _round;
        job  = _job;
      }
      std::exception_ptr error;
      try {
        job(worker);
      } catch (...) {
        error = std::current_exception();
      }
      std::lock_guard lock{_mutex};
      if (error && !_error) { _error = error; }
      if (--_remaining == 0) { _done.notify_one(); }
    }
  }

  std::mutex _mutex;
  std::condition_variable _wake;
  std::condition_variable _done;
  std::function<void(std::size_t)> _job;
  std::exception_ptr _error;
  std::size_t _remaining{0};
  std::size_t _round{0};
  bool _stop{false};
  std::vector<std::thread> _threads;  // last: started once the rest exists
};

/// One worker's share: a file, its ranges, a stream and a device destination.
struct split {
  std::string path;
  std::unique_ptr<cucascade::io::datasource> source;
  std::vector<file_range> ranges;
  std::vector<std::size_t> dst_offsets;
  std::vector<cucascade::io::slice> slices;
  std::vector<cucascade::io::cache::cached_chunk*> table;  ///< by chunk position in the file
  std::unique_ptr<rmm::cuda_stream> stream;
  std::unique_ptr<rmm::device_buffer> destination;
  std::size_t bytes{0};
  std::size_t chunks{0};

  [[nodiscard]] ::cuda::stream_ref ref() const { return ::cuda::stream_ref{stream->value()}; }
  [[nodiscard]] std::uint8_t* dst(std::size_t i) const
  {
    return static_cast<std::uint8_t*>(destination->data()) + dst_offsets[i];
  }

  /// The copies for every range from the resident chunks, pinning each; false if one is not
  /// pinnable.  @p pinned receives the pins to release.
  bool build_batch(std::size_t chunk_bytes,
                   cucascade::cuda::device_copy_batch& batch,
                   std::vector<cucascade::io::cache::cached_chunk*>& pinned) const
  {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      auto const begin = ranges[i].offset;
      auto const end   = begin + ranges[i].size;
      for (auto pos = begin / chunk_bytes; pos <= (end - 1) / chunk_bytes; ++pos) {
        auto* chunk    = table[pos];
        auto const off = pos * chunk_bytes;
        auto const lo  = std::max(begin, off);
        auto const hi  = std::min(end, off + chunk_bytes);
        if (chunk == nullptr || !chunk->state.try_pin_covering(off, chunk_bytes, lo, hi)) {
          return false;
        }
        pinned.push_back(chunk);
        batch.add(dst(i) + (lo - begin), chunk->data + (lo - off), hi - lo);
      }
    }
    return true;
  }
};

/// The splits, advised to the cache and loaded, and the pool that serves them.
struct scenario {
  explicit scenario(benchmark::State& state)
  {
    auto& e            = env();
    auto const workers = static_cast<std::size_t>(state.range(0));
    if (workers > e.files.size()) { throw std::runtime_error("fewer files than workers"); }
    cache                  = e.context->cache();
    auto const chunk_bytes = cache->chunk_size();

    for (std::size_t w = 0; w < workers; ++w) {
      auto& sp  = splits.emplace_back();
      sp.path   = e.files[w];
      sp.source = cucascade::io::open_datasource(e.context, sp.path);
      std::mt19937 gen{rng_seed + static_cast<std::uint32_t>(w)};
      sp.ranges = scatter(sp.source->size(), gen);
      sp.stream = std::make_unique<rmm::cuda_stream>(rmm::cuda_stream::flags::non_blocking);

      std::size_t at = 0;
      for (auto const& r : sp.ranges) {
        sp.dst_offsets.push_back(at);
        at += (r.size + dst_align - 1) / dst_align * dst_align;
        sp.bytes += r.size;
      }
      sp.destination =
        std::make_unique<rmm::device_buffer>(at, ::cuda::stream_ref{sp.stream->value()});
      std::vector<cucascade::io::byte_range> advised;
      for (std::size_t i = 0; i < sp.ranges.size(); ++i) {
        sp.slices.emplace_back(sp.ranges[i].offset, sp.ranges[i].size, sp.dst(i));
        advised.emplace_back(static_cast<std::int64_t>(sp.ranges[i].offset),
                             static_cast<std::int64_t>(sp.ranges[i].size));
      }

      sp.source->fadvise(advised, 0);
      if (sp.source->prepare_prefetch(true) != cucascade::io::prepare_result::prepared) {
        throw std::runtime_error("the cache could not prepare staging for the advised ranges");
      }
      std::promise<cucascade::io::cache::prefetch_result> loaded;
      auto done   = loaded.get_future();
      std::ignore = sp.source->prefetch_async(
        [&loaded](cucascade::io::cache::prefetch_result r) noexcept { loaded.set_value(r); });
      // A refusal still settles the callback: with ok when there was nothing left to claim.
      if (!done.get().ok) { throw std::runtime_error("the prefetch failed"); }
      sp.chunks = sp.source->cache_chunk_count();

      // The chunk at each position, as an advising caller holds them.
      sp.table.assign((sp.source->size() + chunk_bytes - 1) / chunk_bytes, nullptr);
      for (auto* chunk : cucascade::io::cache::fs_cache_test_access::materialised_chunks(
             *cache, sp.source->get_io_object(), 0, sp.source->size())) {
        sp.table[chunk->offset / chunk_bytes] = chunk;
      }
      bytes += sp.bytes;
      n_ranges += sp.ranges.size();
      n_chunks += sp.chunks;
    }
    pool = std::make_unique<worker_pool>(workers);
  }

  /// Zero every destination, so a path that reads nothing cannot pass the check.
  void clear_destinations() const
  {
    for (auto const& sp : splits) {
      check(cudaMemsetAsync(sp.destination->data(), 0, sp.destination->size(), sp.stream->value()),
            "memset");
      check(cudaStreamSynchronize(sp.stream->value()), "sync");
    }
  }

  /// Every range of every split holds its file's bytes.
  [[nodiscard]] bool verify() const
  {
    for (auto const& sp : splits) {
      std::vector<std::uint8_t> host(sp.destination->size());
      check(cudaMemcpy(host.data(), sp.destination->data(), host.size(), cudaMemcpyDeviceToHost),
            "verify copy");
      for (std::size_t i = 0; i < sp.ranges.size(); ++i) {
        auto const expected = read_file_bytes(sp.path, sp.ranges[i].offset, sp.ranges[i].size);
        if (!std::equal(expected.begin(),
                        expected.end(),
                        host.begin() + static_cast<std::ptrdiff_t>(sp.dst_offsets[i]))) {
          return false;
        }
      }
    }
    return true;
  }

  std::vector<split> splits;
  cucascade::io::cache::fs_cache* cache{nullptr};
  std::unique_ptr<worker_pool> pool;  // after splits: joined before they go
  std::size_t bytes{0};
  std::size_t n_ranges{0};
  std::size_t n_chunks{0};
};

template <typename Serve>
void run_case(benchmark::State& state, Serve&& serve)
{
  try {
    scenario s{state};
    s.clear_destinations();
    auto const once = [&] { s.pool->run([&](std::size_t w) { serve(s, s.splits[w]); }); };
    once();
    if (!s.verify()) {
      state.SkipWithError("destination bytes differ from the files");
      return;
    }
    for (auto _ : state) {
      once();
    }
    auto const iterations = static_cast<std::int64_t>(state.iterations());
    state.SetBytesProcessed(iterations * static_cast<std::int64_t>(s.bytes));
    state.SetItemsProcessed(iterations * static_cast<std::int64_t>(s.n_ranges));
    state.counters["ranges"] = static_cast<double>(s.n_ranges);
    state.counters["chunks"] = static_cast<double>(s.n_chunks);
  } catch (std::exception const& e) {
    state.SkipWithError(e.what());
  }
}

void vectored(benchmark::State& state)
{
  run_case(state, [](scenario& s, split& sp) {
    auto const bytes =
      s.cache->device_read_ranges_async(sp.source->get_io_object(), sp.slices, sp.ref(), nullptr)
        .get();
    if (bytes != sp.bytes) { throw std::runtime_error("short vectored read"); }
  });
}

void per_range(benchmark::State& state)
{
  run_case(state, [](scenario& s, split& sp) {
    std::vector<cucascade::exec::semi_future<std::size_t>> reads;
    reads.reserve(sp.ranges.size());
    for (std::size_t i = 0; i < sp.ranges.size(); ++i) {
      reads.push_back(s.cache->device_read_async(sp.source->get_io_object(),
                                                 sp.ranges[i].offset,
                                                 sp.ranges[i].size,
                                                 sp.dst(i),
                                                 sp.ref(),
                                                 nullptr));
    }
    std::size_t total = 0;
    for (auto& read : reads) {
      total += std::move(read).get();
    }
    if (total != sp.bytes) { throw std::runtime_error("short per-range read"); }
  });
}

void direct(benchmark::State& state)
{
  run_case(state, [](scenario& s, split& sp) {
    cucascade::cuda::device_copy_batch batch;
    std::vector<cucascade::io::cache::cached_chunk*> pinned;
    pinned.reserve(sp.chunks + sp.ranges.size());
    bool const planned = sp.build_batch(s.cache->chunk_size(), batch, pinned);
    if (planned) {
      check(batch.enqueue(sp.ref()), "enqueue");
      check(cudaStreamSynchronize(sp.stream->value()), "sync");
    }
    for (auto* chunk : pinned) {
      chunk->state.release_read();
    }
    if (!planned) { throw std::runtime_error("an advised chunk was not resident"); }
  });
}

}  // namespace

#define FS_CACHE_BENCH(fn) \
  BENCHMARK(fn)->Arg(4)->ArgName("workers")->UseRealTime()->Unit(benchmark::kMillisecond)

FS_CACHE_BENCH(vectored);
FS_CACHE_BENCH(per_range);
FS_CACHE_BENCH(direct);
