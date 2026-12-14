/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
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

#include "cache_test_fixture.hpp"
#include "launched_read.hpp"
#include "utils/child_test_runner.hpp"

#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/column_admission.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;
using namespace cucascade::test;
using cucascade::io::prefetch_refusal;
using cucascade::io::prepare_result;
using cucascade::io::cache::prefetch_result;
constexpr std::size_t read_size = 4096;

struct read_cleanup {
  controlled_ioctx& context;
  std::array<held_request*, 2> held;
  ~read_cleanup()
  {
    for (auto* request : held) {
      if (request) { request->cancel(); }
    }
    context.shutdown();
  }
};

struct stream_cleanup {
  rmm::cuda_stream& stream;
  ~stream_cleanup() { stream.synchronize_no_throw(); }
};

/// Clears the cache's before-claim hook on scope exit, so a failed assertion
/// cannot leave it holding references to the test's locals.
struct claim_hook_reset {
  cucascade::io::cache::fs_cache& cache;
  ~claim_hook_reset() { cache.set_before_prefetch_claim_for_testing({}); }
};

struct arbitration_fixture : cache_test_fixture {
  arbitration_fixture() : cache_test_fixture(allocation_cache_config())
  {
    REQUIRE(context->cache() != nullptr);
    REQUIRE(context->cache()->chunk_size() == controlled_chunk_bytes);
  }
  std::unique_ptr<cucascade::io::datasource> datasource =
    open("controlled://arbitration", 4 * controlled_chunk_bytes);
  void advise(std::size_t offset)
  {
    advise_range(*datasource, offset, read_size);
    REQUIRE(datasource->prepare_prefetch(false) == prepare_result::prepared);
  }
  /// A datasource over a new open of @p path at @p version (see controlled_object).
  std::unique_ptr<cucascade::io::datasource> open_version(std::string path, std::string version)
  {
    return std::make_unique<cucascade::io::datasource>(
      context,
      std::make_shared<controlled_object>(
        std::move(path), 4 * controlled_chunk_bytes, std::move(version)));
  }
  /// Issue a prefetch of the advised range and take its fill off the backend.
  void prefetch(held_request& fill)
  {
    REQUIRE(datasource->prefetch_async([](prefetch_result) noexcept {}) ==
            prefetch_refusal::issued);
    fill.request = context->backend().wait_take(2s);
    REQUIRE(fill.request != nullptr);
  }
};

template <typename Predicate>
bool eventually(Predicate predicate)
{
  auto const deadline = std::chrono::steady_clock::now() + 3s;
  while (!predicate() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(10ms);
  }
  return predicate();
}
}  // namespace

TEST_CASE("device dispatch canonicalizes default stream handles before enqueue",
          "[io][templated_ioctx][cache][gpu]")
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    SKIP("requires a CUDA device");
  }
  auto const caller_stream = GENERATE(cudaStream_t{nullptr}, cudaStreamPerThread);
  controlled_ioctx context;
  context.start();
  auto object = std::make_shared<controlled_object>("controlled://default-stream", read_size);
  rmm::cuda_stream allocation_stream;
  rmm::device_buffer destination{read_size, allocation_stream};
  allocation_stream.synchronize();
  std::array<cucascade::io::slice, 1> slices{
    cucascade::io::slice{0, read_size, static_cast<std::uint8_t*>(destination.data())}};
  auto future = context.device_readv_async_io(*object, slices, ::cuda::stream_ref{caller_stream});
  held_request held;
  held.request = context.backend().wait_take(2s);
  REQUIRE(held.request != nullptr);
  REQUIRE_FALSE(held.request->slices.empty());
  for (auto const& slice : held.request->slices) {
    REQUIRE(slice.has_device_request());
    CHECK(slice.d_buffer.stream.get() != nullptr);
    CHECK(slice.d_buffer.stream.get() != cudaStreamPerThread);
    if (caller_stream == nullptr) { CHECK(slice.d_buffer.stream.get() == cudaStreamLegacy); }
  }
  held.complete(0x5a);
  CHECK(std::move(future).get() == read_size);
  context.shutdown();
}

TEST_CASE("an overlapping cache read waits for prefetch and reuses its chunk",
          "[cache][cache_handle][read-arbitration]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  CHECK(fixture.datasource->cache_chunk_count() == 0);
  fixture.advise(0);
  // One read_size range at offset 0 lies inside the first chunk.
  static_assert(read_size <= controlled_chunk_bytes);
  CHECK(fixture.datasource->cache_chunk_count() == 1);
  CHECK(fixture.datasource->demand_wait_ns() == 0);
  std::atomic<bool> prefetched{false};
  std::atomic<int> callbacks{0};
  std::array<std::uint8_t, read_size> destination{};
  held_request prefetch;
  std::future<std::future<std::size_t>> read_call;
  read_cleanup cleanup{*fixture.context, {&prefetch, nullptr}};
  REQUIRE(fixture.datasource->prefetch_async([&](prefetch_result result) noexcept {
    prefetched.store(result.ok, std::memory_order_release);
    callbacks.fetch_add(1);
  }) == prefetch_refusal::issued);
  prefetch.request = fixture.context->backend().wait_take(2s);
  REQUIRE(prefetch.request != nullptr);
  read_call = std::async(std::launch::async, [&] {
    return launched(fixture.datasource->host_read_async(0, destination.size(), destination.data()));
  });
  CHECK(read_call.wait_for(50ms) == std::future_status::timeout);
  CHECK(fixture.context->backend().pending_count() == 0);
  prefetch.complete(0x5a);
  REQUIRE(read_call.wait_for(2s) == std::future_status::ready);
  auto read = read_call.get();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(std::ranges::all_of(destination, [](auto byte) { return byte == 0x5a; }));
  CHECK(prefetched.load(std::memory_order_acquire));
  CHECK(callbacks.load() == 1);
  CHECK(fixture.context->backend().pending_count() == 0);
  // The read parked on the in-flight prefetch (it was still blocked after
  // 50ms above), and that wait is charged to the datasource's handle.
  CHECK(fixture.datasource->demand_wait_ns() > 0);
  CHECK(fixture.datasource->cache_chunk_count() == 1);
}

TEST_CASE("a cached device read retires its pin through the stream completion poll",
          "[cache][cache_handle][completion-poll][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  fixture.advise(0);
  std::atomic<bool> prefetched{false};
  held_request prefetch;
  read_cleanup cleanup{*fixture.context, {&prefetch, nullptr}};
  REQUIRE(fixture.datasource->prefetch_async([&](prefetch_result result) noexcept {
    prefetched.store(result.ok, std::memory_order_release);
  }) == prefetch_refusal::issued);
  prefetch.request = fixture.context->backend().wait_take(2s);
  REQUIRE(prefetch.request != nullptr);
  prefetch.complete(0x6c);
  REQUIRE(prefetched.load(std::memory_order_acquire));
  std::array<std::uint8_t, read_size> host{};
  rmm::cuda_stream stream;
  rmm::device_buffer destination(read_size, stream);
  stream_cleanup drain{stream};
  auto read = launched(fixture.datasource->device_read_async(
    0, read_size, static_cast<std::uint8_t*>(destination.data()), stream));
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == read_size);
  CHECK(fixture.context->backend().pending_count() == 0);
  REQUIRE(cudaMemcpyAsync(
            host.data(), destination.data(), host.size(), cudaMemcpyDeviceToHost, stream.value()) ==
          cudaSuccess);
  stream.synchronize();
  CHECK(std::ranges::all_of(host, [](auto byte) { return byte == 0x6c; }));
  // A pin the copy failed to retire would keep chunk 0 from being reclaimed.
  fixture.datasource.reset();
  auto& cache = *fixture.context->cache();
  CHECK(wait_for_cache(
    [&] {
      cache.evict_sync(controlled_chunk_bytes);
      return cache.claimed_bytes() == 0;
    },
    2s));
}

TEST_CASE("cached device reads on two threads' per-thread default streams retire separately",
          "[cache][cache_handle][completion-poll][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  // cudaStreamPerThread has one handle but names a different stream on every
  // thread.  A cache-hit read on a held per-thread stream must not be retired
  // (its pins released, its future resolved) by another thread's read on its
  // own per-thread stream, and must not hold that read back either.
  arbitration_fixture fixture;
  fixture.advise(0);
  std::atomic<bool> prefetched{false};
  held_request prefetch;
  read_cleanup cleanup{*fixture.context, {&prefetch, nullptr}};
  REQUIRE(fixture.datasource->prefetch_async([&](prefetch_result result) noexcept {
    prefetched.store(result.ok, std::memory_order_release);
  }) == prefetch_refusal::issued);
  prefetch.request = fixture.context->backend().wait_take(2s);
  REQUIRE(prefetch.request != nullptr);
  prefetch.complete(0x6c);
  REQUIRE(prefetched.load(std::memory_order_acquire));

  rmm::cuda_stream allocation_stream;
  rmm::device_buffer slow_destination(read_size, allocation_stream);
  rmm::device_buffer fast_destination(read_size, allocation_stream);
  allocation_stream.synchronize();
  auto const per_thread = ::cuda::stream_ref{cudaStreamPerThread};
  REQUIRE(cudaMemset(slow_destination.data(), 0, read_size) == cudaSuccess);
  REQUIRE(cudaMemset(fast_destination.data(), 0, read_size) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

  struct gate {
    std::atomic<bool> released{false};
  } blocked;
  std::promise<std::future<std::size_t>> slow_submitted;
  std::thread slow_thread{[&] {
    // Hold THIS thread's per-thread stream, then read behind it.
    REQUIRE(cudaLaunchHostFunc(
              cudaStreamPerThread,
              [](void* ptr) {
                auto& ready = static_cast<gate*>(ptr)->released;
                while (!ready.load()) {
                  std::this_thread::sleep_for(1ms);
                }
              },
              &blocked) == cudaSuccess);
    slow_submitted.set_value(fixture.datasource->device_read_async(
      0, read_size, static_cast<std::uint8_t*>(slow_destination.data()), per_thread));
    std::ignore = cudaStreamSynchronize(cudaStreamPerThread);
  }};
  struct release_on_exit {
    gate& g;
    std::thread& t;
    ~release_on_exit()
    {
      g.released.store(true);
      if (t.joinable()) t.join();
    }
  } release{blocked, slow_thread};

  auto slow = launched(slow_submitted.get_future().get());
  // The main thread's per-thread stream is idle: its read completes at once.
  auto fast = launched(fixture.datasource->device_read_async(
    0, read_size, static_cast<std::uint8_t*>(fast_destination.data()), per_thread));
  REQUIRE(fast.wait_for(2s) == std::future_status::ready);
  CHECK(fast.get() == read_size);
  // ... and its completion does not retire the read still held on the other thread.
  std::this_thread::sleep_for(250ms);
  CHECK(slow.wait_for(0ms) != std::future_status::ready);

  blocked.released.store(true);
  REQUIRE(slow.wait_for(2s) == std::future_status::ready);
  CHECK(slow.get() == read_size);
  for (auto const* destination : {&slow_destination, &fast_destination}) {
    std::array<std::uint8_t, read_size> host{};
    REQUIRE(cudaMemcpy(host.data(), destination->data(), host.size(), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    CHECK(std::ranges::all_of(host, [](auto byte) { return byte == 0x6c; }));
  }
}

TEST_CASE("cached reads held on two per-thread streams do not keep a ready one waiting",
          "[cache][cache_handle][completion-poll][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  // The cache has two completion waiters.  Two cache-hit reads behind held
  // per-thread streams occupy both; a third read whose copies are done must
  // still settle (its pins released, its future resolved) while they wait.
  arbitration_fixture fixture;
  fixture.advise(0);
  std::atomic<bool> prefetched{false};
  held_request prefetch;
  read_cleanup cleanup{*fixture.context, {&prefetch, nullptr}};
  REQUIRE(fixture.datasource->prefetch_async([&](prefetch_result result) noexcept {
    prefetched.store(result.ok, std::memory_order_release);
  }) == prefetch_refusal::issued);
  prefetch.request = fixture.context->backend().wait_take(2s);
  REQUIRE(prefetch.request != nullptr);
  prefetch.complete(0x6c);
  REQUIRE(prefetched.load(std::memory_order_acquire));

  rmm::cuda_stream allocation_stream;
  std::array<rmm::device_buffer, 3> destinations{rmm::device_buffer(read_size, allocation_stream),
                                                 rmm::device_buffer(read_size, allocation_stream),
                                                 rmm::device_buffer(read_size, allocation_stream)};
  allocation_stream.synchronize();
  auto const per_thread = ::cuda::stream_ref{cudaStreamPerThread};

  struct gate {
    std::atomic<bool> released{false};
  } blocked;
  std::array<std::promise<std::future<std::size_t>>, 2> submitted;
  std::array<std::thread, 2> held_threads;
  for (std::size_t i = 0; i < held_threads.size(); ++i) {
    held_threads[i] = std::thread{[&, i] {
      // Hold THIS thread's per-thread stream, then read behind it.
      REQUIRE(cudaLaunchHostFunc(
                cudaStreamPerThread,
                [](void* ptr) {
                  auto& ready = static_cast<gate*>(ptr)->released;
                  while (!ready.load()) {
                    std::this_thread::sleep_for(1ms);
                  }
                },
                &blocked) == cudaSuccess);
      submitted[i].set_value(fixture.datasource->device_read_async(
        0, read_size, static_cast<std::uint8_t*>(destinations[i].data()), per_thread));
      std::ignore = cudaStreamSynchronize(cudaStreamPerThread);
    }};
  }
  struct release_on_exit {
    gate& g;
    std::array<std::thread, 2>& threads;
    ~release_on_exit()
    {
      g.released.store(true);
      for (auto& t : threads) {
        if (t.joinable()) t.join();
      }
    }
  } release{blocked, held_threads};

  auto held_a = launched(submitted[0].get_future().get());
  auto held_b = launched(submitted[1].get_future().get());
  std::this_thread::sleep_for(100ms);  // both waiters are now on the held reads
  auto ready = launched(fixture.datasource->device_read_async(
    0, read_size, static_cast<std::uint8_t*>(destinations[2].data()), per_thread));
  REQUIRE(ready.wait_for(2s) == std::future_status::ready);
  CHECK(ready.get() == read_size);
  CHECK(held_a.wait_for(0ms) != std::future_status::ready);
  CHECK(held_b.wait_for(0ms) != std::future_status::ready);

  blocked.released.store(true);
  REQUIRE(held_a.wait_for(2s) == std::future_status::ready);
  REQUIRE(held_b.wait_for(2s) == std::future_status::ready);
  CHECK(held_a.get() == read_size);
  CHECK(held_b.get() == read_size);
}

TEST_CASE("a cache read does not wait for unrelated chunks in the same handle",
          "[cache][cache_handle][read-arbitration]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  fixture.advise(0);
  std::array<std::uint8_t, read_size> destination{};
  held_request prefetch;
  held_request demand;
  std::future<std::future<std::size_t>> read_call;
  read_cleanup cleanup{*fixture.context, {&prefetch, &demand}};
  REQUIRE(fixture.datasource->prefetch_async([](prefetch_result) noexcept {}) ==
          prefetch_refusal::issued);
  prefetch.request = fixture.context->backend().wait_take(2s);
  REQUIRE(prefetch.request != nullptr);
  CHECK(prefetch.request->priority == cucascade::io::io_priority::low);
  read_call           = std::async(std::launch::async, [&] {
    return launched(fixture.datasource->host_read_async(
      2 * controlled_chunk_bytes, destination.size(), destination.data()));
  });
  auto const returned = read_call.wait_for(100ms) == std::future_status::ready;
  CHECK(returned);
  if (!returned) { prefetch.complete(0x5a); }
  REQUIRE(read_call.wait_for(2s) == std::future_status::ready);
  auto read      = read_call.get();
  demand.request = fixture.context->backend().wait_take(2s);
  REQUIRE(demand.request != nullptr);
  CHECK(demand.request->priority == cucascade::io::io_priority::high);
  CHECK(demand.request->front().h_buffer.is_contiguous());
  demand.complete(0x2b);
  if (prefetch.request) { prefetch.complete(0x5a); }
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(std::ranges::all_of(destination, [](auto byte) { return byte == 0x2b; }));
}

TEST_CASE("a cached multi-range host read sends its backend work on the high tier",
          "[cache][cache_handle][read-arbitration][priority]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  // A native decoder's vectored host read is demand work: left at automatic,
  // the part the cache cannot serve must not land on the low (prefetch) tier.
  arbitration_fixture fixture;
  fixture.advise(0);
  std::array<std::uint8_t, 2 * read_size> destination{};
  std::array<cucascade::io::slice, 2> const ranges{
    cucascade::io::slice{2 * controlled_chunk_bytes, read_size, destination.data()},
    cucascade::io::slice{3 * controlled_chunk_bytes, read_size, destination.data() + read_size}};
  held_request first;
  held_request second;
  read_cleanup cleanup{*fixture.context, {&first, &second}};
  auto read     = launched(fixture.datasource->host_read_ranges_async(ranges));
  first.request = fixture.context->backend().wait_take(2s);
  REQUIRE(first.request != nullptr);
  CHECK(first.request->priority == cucascade::io::io_priority::high);
  // The two ranges may share one request or be split across two.
  second.request = fixture.context->backend().wait_take(100ms);
  if (second.request) { CHECK(second.request->priority == cucascade::io::io_priority::high); }
  first.complete(0x3c);
  if (second.request) { second.complete(0x3c); }
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(std::ranges::all_of(destination, [](auto byte) { return byte == 0x3c; }));
}

TEST_CASE("a demand-owned loading chunk uses reactor bounce staging",
          "[cache][cache_handle][read-arbitration]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  fixture.advise(controlled_chunk_bytes);
  rmm::cuda_stream stream;
  rmm::device_buffer first_destination(read_size, stream);
  rmm::device_buffer second_destination(read_size, stream);
  stream_cleanup drain{stream};
  held_request cache_load;
  held_request bounced;
  std::future<std::future<std::size_t>> second_call;
  read_cleanup cleanup{*fixture.context, {&cache_load, &bounced}};
  auto first = launched(
    fixture.datasource->device_read_async(controlled_chunk_bytes,
                                          read_size,
                                          static_cast<std::uint8_t*>(first_destination.data()),
                                          stream));
  cache_load.request = fixture.context->backend().wait_take(2s);
  REQUIRE(cache_load.request != nullptr);
  CHECK(cache_load.request->front().h_buffer.is_fragmented());
  second_call         = std::async(std::launch::async, [&] {
    return launched(
      fixture.datasource->device_read_async(controlled_chunk_bytes,
                                            read_size,
                                            static_cast<std::uint8_t*>(second_destination.data()),
                                            stream));
  });
  auto const returned = second_call.wait_for(100ms) == std::future_status::ready;
  CHECK(returned);
  if (!returned) { cache_load.complete(0x5a); }
  REQUIRE(second_call.wait_for(2s) == std::future_status::ready);
  auto second     = second_call.get();
  bounced.request = fixture.context->backend().wait_take(2s);
  REQUIRE(bounced.request != nullptr);
  CHECK(bounced.request->front().needs_staging());
  CHECK_FALSE(bounced.request->front().is_fragmented());
  CHECK(bounced.request->front().has_device_request());
  // Distinct fills: the first read must carry the chunk's bytes, the second
  // the bounced bytes.
  bounced.complete(0x7e);
  if (cache_load.request) { cache_load.complete(0x5a); }
  REQUIRE(first.wait_for(2s) == std::future_status::ready);
  REQUIRE(second.wait_for(2s) == std::future_status::ready);
  CHECK(first.get() == read_size);
  CHECK(second.get() == read_size);
  std::array<std::uint8_t, read_size> host{};
  REQUIRE(
    cudaMemcpyAsync(
      host.data(), first_destination.data(), host.size(), cudaMemcpyDeviceToHost, stream.value()) ==
    cudaSuccess);
  stream.synchronize();
  CHECK(std::ranges::all_of(host, [](auto byte) { return byte == 0x5a; }));
  REQUIRE(cudaMemcpyAsync(host.data(),
                          second_destination.data(),
                          host.size(),
                          cudaMemcpyDeviceToHost,
                          stream.value()) == cudaSuccess);
  stream.synchronize();
  CHECK(std::ranges::all_of(host, [](auto byte) { return byte == 0x7e; }));
}

TEST_CASE("a cache whose chunk size differs from the reactor staging block is refused", "[cache]")
{
  auto memory       = identity_memory();
  auto const config = allocation_cache_config();
  auto probe = std::make_shared<controlled_ioctx>(controlled_reactor_config{.staging_bytes = 0});
  probe->initialize_cache(*memory, config, nullptr);
  REQUIRE(probe->cache() != nullptr);
  auto const actual_chunk = probe->cache()->chunk_size();
  REQUIRE(actual_chunk > 1);
  probe->shutdown_cache();
  auto mismatched = std::make_shared<controlled_ioctx>(
    controlled_reactor_config{.staging_bytes = actual_chunk / 2});
  mismatched->initialize_cache(*memory, config, nullptr);
  CHECK(mismatched->cache() == nullptr);
  auto matched =
    std::make_shared<controlled_ioctx>(controlled_reactor_config{.staging_bytes = actual_chunk});
  matched->initialize_cache(*memory, config, nullptr);
  CHECK(matched->cache() != nullptr);
  matched->shutdown_cache();
}

TEST_CASE("raw cache validates identities across opens", "[cache][object_identity]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  int const mode            = GENERATE(0, 1, 2);  // same version, changed version, no validator
  std::string const version = mode == 2 ? "" : "v1";
  held_request fill;
  held_request miss;
  read_cleanup cleanup{*fixture.context, {&fill, &miss}};
  fixture.datasource = fixture.open_version("controlled://versioned", version);
  fixture.advise(0);
  fixture.prefetch(fill);
  fill.complete(0x5a);
  auto reopened = fixture.open_version("controlled://versioned", mode == 1 ? "v2" : version);
  std::array<std::uint8_t, read_size> bytes{};
  auto read = launched(reopened->host_read_async(0, bytes.size(), bytes.data()));
  if (mode != 0) {
    miss.request = fixture.context->backend().wait_take(2s);
    REQUIRE(miss.request != nullptr);
    miss.complete(0x7b);
  }
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == bytes.size());
  CHECK(std::ranges::all_of(bytes, [&](auto b) { return b == (mode == 0 ? 0x5a : 0x7b); }));
  CHECK(fixture.context->backend().pending_count() == 0);
}

TEST_CASE("a late old raw-cache fill cannot overwrite the new version", "[cache][object_identity]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  held_request old_fill;
  held_request new_fill;
  read_cleanup cleanup{*fixture.context, {&old_fill, &new_fill}};
  fixture.datasource = fixture.open_version("controlled://versioned", "v1");
  fixture.advise(0);
  fixture.prefetch(old_fill);
  auto old_source    = std::move(fixture.datasource);
  fixture.datasource = fixture.open_version("controlled://versioned", "v2");
  fixture.advise(0);
  fixture.prefetch(new_fill);
  new_fill.complete(0x7b);
  old_fill.complete(0x5a);
  auto reopened = fixture.open_version("controlled://versioned", "v2");
  std::array<std::uint8_t, read_size> bytes{};
  auto read = launched(reopened->host_read_async(0, bytes.size(), bytes.data()));
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == bytes.size());
  CHECK(std::ranges::all_of(bytes, [](auto b) { return b == 0x7b; }));
  read = launched(old_source->host_read_async(0, bytes.size(), bytes.data()));
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == bytes.size());
  CHECK(std::ranges::all_of(bytes, [](auto b) { return b == 0x5a; }));
  CHECK(fixture.context->backend().pending_count() == 0);
}

TEST_CASE("superseded raw cache entries release their arenas and handles without pressure",
          "[cache][object_identity][raw_retirement]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  bool const validated = GENERATE(true, false);
  std::vector<std::weak_ptr<controlled_object>> versions;
  for (int i = 0; i < 24; ++i) {
    auto object = std::make_shared<controlled_object>(
      "controlled://retirement", 4 * controlled_chunk_bytes, validated ? std::to_string(i) : "");
    versions.emplace_back(object);
    fixture.datasource = std::make_unique<cucascade::io::datasource>(fixture.context, object);
    fixture.advise(0);
    held_request fill;
    fixture.prefetch(fill);
    fill.complete(0x11);
    CHECK(fixture.context->cache()->file_entry_count_for_testing() == 1);
  }
  fixture.datasource.reset();
  // No query, allocation pressure or explicit evict call is needed to retire old versions.
  CHECK(eventually([&] {
    return std::all_of(
      versions.begin(), versions.end() - 1, [](auto const& v) { return v.expired(); });
  }));
  CHECK_FALSE(versions.back().expired());
  CHECK(fixture.context->cache()->claimed_bytes() == controlled_chunk_bytes);
  fixture.context->shutdown_cache();
  CHECK(versions.back().expired());
}

TEST_CASE("retired raw arena survives an abandoned in-flight fill until physical completion",
          "[cache][object_identity][raw_retirement]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto object = std::make_shared<controlled_object>(
    "controlled://retirement", 4 * controlled_chunk_bytes, "v1");
  std::weak_ptr<controlled_object> old = object;
  fixture.datasource = std::make_unique<cucascade::io::datasource>(fixture.context, object);
  object.reset();
  fixture.advise(0);
  fixture.prefetch(fill);
  fixture.datasource = fixture.open_version("controlled://retirement", "v2");
  fixture.advise(0);
  std::this_thread::sleep_for(250ms);  // let the evictor release the disposed v1 request
  CHECK_FALSE(old.expired());
  CHECK(fixture.context->cache()->claimed_bytes() == 2 * controlled_chunk_bytes);
  fill.complete(0x11);
  CHECK(eventually([&] { return old.expired(); }));
  CHECK(fixture.context->cache()->claimed_bytes() == controlled_chunk_bytes);
}

TEST_CASE("retired raw arena survives a cache-hit CUDA copy without a prefetch handle",
          "[cache][object_identity][raw_retirement][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto object = std::make_shared<controlled_object>(
    "controlled://retirement", 4 * controlled_chunk_bytes, "v1");
  std::weak_ptr<controlled_object> old = object;
  fixture.datasource = std::make_unique<cucascade::io::datasource>(fixture.context, object);
  object.reset();
  fixture.advise(0);
  fixture.prefetch(fill);
  fill.complete(0x6c);
  // A separate open of the same version reads the resident chunk without a handle.
  auto reader = fixture.open_version("controlled://retirement", "v1");
  rmm::cuda_stream stream;
  rmm::device_buffer destination{read_size, stream};
  struct gate {
    cudaStream_t stream;
    std::atomic<bool> released{false};
    ~gate()
    {
      released.store(true);
      std::ignore = cudaStreamSynchronize(stream);
    }
  } blocked{stream.value()};
  REQUIRE(cudaLaunchHostFunc(
            stream.value(),
            [](void* ptr) {
              auto& ready = static_cast<gate*>(ptr)->released;
              while (!ready.load()) {
                std::this_thread::sleep_for(1ms);
              }
            },
            &blocked) == cudaSuccess);
  auto read = launched(reader->device_read_async(
    0, read_size, static_cast<std::uint8_t*>(destination.data()), stream));
  reader.reset();
  fixture.datasource = fixture.open_version("controlled://retirement", "v2");
  fixture.advise(0);
  std::this_thread::sleep_for(250ms);
  CHECK(read.wait_for(0ms) != std::future_status::ready);
  CHECK_FALSE(old.expired());
  blocked.released.store(true);
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == read_size);
  std::array<std::uint8_t, read_size> host{};
  REQUIRE(cudaMemcpyAsync(
            host.data(), destination.data(), host.size(), cudaMemcpyDeviceToHost, stream.value()) ==
          cudaSuccess);
  stream.synchronize();
  CHECK(std::ranges::all_of(host, [](auto byte) { return byte == 0x6c; }));
  CHECK(eventually([&] { return old.expired(); }));
}

// ===========================================================================
// Prefetch coverage
// ===========================================================================

TEST_CASE("prefetch coverage distinguishes resident extents from successful submitted IO",
          "[cache][read-arbitration][prefetch-coverage]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  // Independent opens share cached bytes only with a stable object identity.
  fixture.datasource = fixture.open_version("controlled://resident-coverage", "v1");
  fixture.advise(0);
  {
    held_request warm;
    fixture.prefetch(warm);
    warm.complete(0x5a);
  }

  bool include_b = true;
  bool wider_a   = false;
  bool fail_b    = false;
  SECTION("resident A and successful B") {}
  SECTION("resident A is narrower than requested") { wider_a = true; }
  SECTION("all requested bytes already resident") { include_b = false; }
  SECTION("resident A and failed B") { fail_b = true; }
  auto ds = fixture.open_version("controlled://resident-coverage", "v1");
  std::vector<cudf::io::text::byte_range_info> ranges{
    {0, static_cast<std::int64_t>(wider_a ? 2 * read_size : read_size)}};
  if (include_b) { ranges.emplace_back(controlled_chunk_bytes, read_size); }
  ds->fadvise(ranges, 0);
  REQUIRE(ds->prepare_prefetch(false) == prepare_result::prepared);
  std::promise<prefetch_result> done;
  auto result = done.get_future();
  std::atomic<int> calls{0};
  auto const issued = ds->prefetch_async([&](prefetch_result out) noexcept {
    if (calls.fetch_add(1) == 0) { done.set_value(out); }
  });
  // Issue is synchronous even though completion is controlled by the test.
  // Own unexpected IO too, so a failed no-IO assertion cannot hang teardown.
  held_request io;
  io.request = fixture.context->backend().take();
  if (include_b) {
    CHECK(issued == prefetch_refusal::issued);
    REQUIRE(io.request != nullptr);
    if (fail_b) {
      io.cancel();
    } else {
      io.complete(0x7b);
    }
  } else {
    CHECK(issued != prefetch_refusal::issued);
    CHECK(io.request == nullptr);
  }
  REQUIRE(result.wait_for(2s) == std::future_status::ready);
  auto const out = result.get();
  CHECK(out.ok == !fail_b);
  CHECK(out.covered == (!wider_a && !fail_b));
  CHECK(calls == 1);
}

TEST_CASE("a prefetch beaten to a chunk by a demand read completes uncovered",
          "[cache][read-arbitration][prefetch-coverage]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  bool const device_read = GENERATE(false, true);
  std::array<cudf::io::text::byte_range_info, 2> const ranges{
    cudf::io::text::byte_range_info{0, read_size},
    cudf::io::text::byte_range_info{static_cast<std::int64_t>(controlled_chunk_bytes), read_size}};
  fixture.datasource->fadvise(ranges, 0);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);

  std::array<std::uint8_t, read_size> destination{};
  rmm::cuda_stream stream;
  rmm::device_buffer device_destination(read_size, stream);
  stream_cleanup drain{stream};
  std::future<std::size_t> read;
  held_request demand;
  held_request prefetch;
  read_cleanup cleanup{*fixture.context, {&demand, &prefetch}};
  // Demand runs at the claim boundary: the producer is already loading but no
  // chunk is, so the read does not wait for the prefetch and claims chunk A.
  bool first = true;
  claim_hook_reset const hook_reset{*fixture.context->cache()};
  fixture.context->cache()->set_before_prefetch_claim_for_testing([&] {
    if (!std::exchange(first, false)) { return; }
    read = launched(
      device_read ? fixture.datasource->device_read_async(
                      0, read_size, static_cast<std::uint8_t*>(device_destination.data()), stream)
                  : fixture.datasource->host_read_async(0, read_size, destination.data()));
  });
  std::promise<prefetch_result> done;
  auto result = done.get_future();
  std::atomic<int> calls{0};
  REQUIRE(fixture.datasource->prefetch_async([&](prefetch_result out) noexcept {
    if (calls.fetch_add(1) == 0) { done.set_value(out); }
  }) == prefetch_refusal::issued);
  fixture.context->cache()->set_before_prefetch_claim_for_testing({});

  // Two backend requests: the demand read of A, then the prefetch of B alone.
  demand.request = fixture.context->backend().take();
  REQUIRE(demand.request != nullptr);
  CHECK(demand.request->priority == cucascade::io::io_priority::high);
  CHECK(demand.request->front().offset() < controlled_chunk_bytes);
  prefetch.request = fixture.context->backend().take();
  REQUIRE(prefetch.request != nullptr);
  CHECK(prefetch.request->priority == cucascade::io::io_priority::low);
  CHECK(prefetch.request->front().offset() >= controlled_chunk_bytes);
  CHECK(fixture.context->backend().pending_count() == 0);

  // The prefetch's own IO succeeds, but A is still loading for demand.
  prefetch.complete(0x5a);
  REQUIRE(result.wait_for(2s) == std::future_status::ready);
  auto const out = result.get();
  CHECK(out.ok);
  CHECK_FALSE(out.covered);
  CHECK(calls == 1);
  CHECK(read.wait_for(0ms) == std::future_status::timeout);

  demand.complete(0x2b);
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == read_size);
  // The held backend does not copy to the device: check the bytes of a host read.
  if (!device_read) {
    CHECK(std::ranges::all_of(destination, [](auto byte) { return byte == 0x2b; }));
  }
}

TEST_CASE("every prefetch refusal reports neither success nor coverage exactly once",
          "[cache][read-arbitration][prefetch-coverage]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  auto& ds = *fixture.datasource;
  // Every section sets the refusal it expects.
  auto expected = prefetch_refusal::issued;
  SECTION("no cache request") { expected = prefetch_refusal::no_cache; }
  SECTION("request not prepared")
  {
    advise_range(ds, 0, read_size);
    expected = prefetch_refusal::other;
  }
  SECTION("consumer already reading")
  {
    fixture.advise(0);
    for (auto const stage : {cucascade::io::cache::scan_stage::queued,
                             cucascade::io::cache::scan_stage::preparing,
                             cucascade::io::cache::scan_stage::reading}) {
      ds.update(stage);
    }
    expected = prefetch_refusal::consumer_ahead;
  }
  std::array<prefetch_result, 2> seen{prefetch_result{true, true}, prefetch_result{true, true}};
  std::atomic<int> calls{0};
  CHECK(ds.prefetch_async([&](prefetch_result out) noexcept {
    auto const index = calls.fetch_add(1);
    if (index < 2) { seen[static_cast<std::size_t>(index)] = out; }
  }) == expected);
  CHECK(calls == 1);
  CHECK_FALSE(seen[0].ok);
  CHECK_FALSE(seen[0].covered);
  CHECK(fixture.context->backend().pending_count() == 0);
}

namespace {
/// A read spanning four chunks, starting and ending inside one.
constexpr std::size_t span_offset = controlled_chunk_bytes / 2;
constexpr std::size_t span_size   = 3 * controlled_chunk_bytes;

std::uint8_t pattern(std::size_t offset) { return static_cast<std::uint8_t>((offset * 131U + 7U)); }

/// Complete every slice of @p fill with bytes that depend on their object offset, so a byte that
/// lands in the wrong place shows.
void complete_with_pattern(held_request& fill)
{
  REQUIRE(fill.request != nullptr);
  while (!fill.request->empty()) {
    auto slice = fill.request->take_front();
    REQUIRE(slice.is_fragmented());
    for (auto* chunk : slice.h_buffer.fragments()) {
      auto const piece =
        cucascade::io::intersect(cucascade::io::range{slice.offset(), slice.size()},
                                 cucascade::io::range{chunk->offset, controlled_chunk_bytes});
      for (auto offset = piece.offset; offset < piece.end(); ++offset) {
        chunk->data[offset - chunk->offset] = pattern(offset);
      }
    }
    if (slice.has_device_request()) {
      std::vector<std::uint8_t> bytes(slice.size());
      for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = pattern(slice.offset() + i);
      }
      auto const stream = slice.d_buffer.stream.get();
      REQUIRE(cudaMemcpyAsync(
                slice.d_buffer.data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream) ==
              cudaSuccess);
      REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    if (slice.on_complete) { (*slice.on_complete)(slice.h_buffer.fragments(), true); }
    fill.request->coordinator->on_complete();
  }
  fill.request.reset();
}

bool holds_pattern(std::span<std::uint8_t const> bytes, std::size_t offset)
{
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] != pattern(offset + i)) { return false; }
  }
  return true;
}

/// The one slice of @p fill must cover the whole span with all four chunks.
void check_one_slice(held_request& fill, std::size_t offset, std::size_t size)
{
  REQUIRE(fill.request != nullptr);
  REQUIRE(fill.request->remaining_slices() == 1);
  auto const& slice = fill.request->front();
  CHECK(slice.is_fragmented());
  CHECK(slice.offset() == offset);
  CHECK(slice.size() == size);
  CHECK(slice.h_buffer.fragments().size() == 4);
}
}  // namespace

TEST_CASE("a host read of several cold chunks fills them with one backend slice",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, span_offset, span_size);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  std::vector<std::uint8_t> destination(span_size);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto read = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  check_one_slice(fill, span_offset, span_size);
  complete_with_pattern(fill);
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(holds_pattern(destination, span_offset));

  // The chunks are cached: a second read needs no backend work.
  std::vector<std::uint8_t> again(span_size);
  auto cached =
    launched(fixture.datasource->host_read_async(span_offset, again.size(), again.data()));
  REQUIRE(cached.wait_for(2s) == std::future_status::ready);
  CHECK(cached.get() == again.size());
  CHECK(fixture.context->backend().pending_count() == 0);
  CHECK(holds_pattern(again, span_offset));
}

TEST_CASE("a merged host fill completed one backend read at a time copies only finished chunks",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, span_offset, span_size);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  std::vector<std::uint8_t> destination(span_size, 0);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto read = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  check_one_slice(fill, span_offset, span_size);

  // Complete the slice as a reactor that split it into two reads does: each completion names only
  // the chunks its read filled. The last two chunks hold bytes no read has written yet.
  auto slice        = fill.request->take_front();
  auto const chunks = slice.h_buffer.fragments();
  REQUIRE(chunks.size() == 4);
  auto const fill_chunks = [&](std::size_t begin, std::size_t end) {
    for (auto i = begin; i < end; ++i) {
      auto* chunk = chunks[i];
      auto const piece =
        cucascade::io::intersect(cucascade::io::range{slice.offset(), slice.size()},
                                 cucascade::io::range{chunk->offset, controlled_chunk_bytes});
      for (auto offset = piece.offset; offset < piece.end(); ++offset) {
        chunk->data[offset - chunk->offset] = pattern(offset);
      }
    }
  };
  for (auto i = 2; i < 4; ++i) {
    std::fill_n(chunks[i]->data, controlled_chunk_bytes, std::uint8_t{0xee});
  }
  fill.request->coordinator->add_tasks(1);
  fill_chunks(0, 2);
  (*slice.on_complete)(chunks.subspan(0, 2), true);
  fill.request->coordinator->on_complete();

  // Only the finished chunks are copied and cached; the read is still waiting.
  CHECK(read.wait_for(50ms) == std::future_status::timeout);
  auto const split = chunks[2]->offset - span_offset;
  CHECK(holds_pattern(std::span{destination}.first(split), span_offset));
  CHECK(std::ranges::all_of(std::span{destination}.subspan(split),
                            [](auto byte) { return byte == 0; }));
  for (auto i = 0; i < 4; ++i) {
    CHECK((chunks[i]->state.load().state() == cucascade::io::cache::chunk_state::cached) ==
          (i < 2));
  }

  fill_chunks(2, 4);
  (*slice.on_complete)(chunks.subspan(2, 2), true);
  fill.request->coordinator->on_complete();
  fill.request.reset();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(holds_pattern(destination, span_offset));
}

TEST_CASE("a multi-range host read does not merge fills across its ranges",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  // Each range completes into its own part of the caller's buffer, so two ranges that meet in the
  // object keep their own slices. Here they land in the buffer in the opposite order.
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, 0, 2 * controlled_chunk_bytes);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  std::vector<std::uint8_t> destination(2 * controlled_chunk_bytes);
  std::array<cucascade::io::slice, 2> const ranges{
    cucascade::io::slice{0, controlled_chunk_bytes, destination.data() + controlled_chunk_bytes},
    cucascade::io::slice{controlled_chunk_bytes, controlled_chunk_bytes, destination.data()}};
  held_request first;
  held_request second;
  read_cleanup cleanup{*fixture.context, {&first, &second}};
  auto read     = launched(fixture.datasource->host_read_ranges_async(ranges));
  first.request = fixture.context->backend().wait_take(2s);
  REQUIRE(first.request != nullptr);
  second.request = fixture.context->backend().wait_take(100ms);
  auto const slices =
    first.request->remaining_slices() + (second.request ? second.request->remaining_slices() : 0);
  CHECK(slices == 2);
  complete_with_pattern(first);
  if (second.request) { complete_with_pattern(second); }
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  auto const bytes = std::span<std::uint8_t const>{destination};
  CHECK(holds_pattern(bytes.first(controlled_chunk_bytes), controlled_chunk_bytes));
  CHECK(holds_pattern(bytes.last(controlled_chunk_bytes), 0));
}

TEST_CASE("a device read of several cold chunks fills them with one backend slice",
          "[cache][read-arbitration][fill-merge][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, span_offset, span_size);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  rmm::cuda_stream stream;
  rmm::device_buffer destination(span_size, stream);
  stream_cleanup drain{stream};
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto read    = launched(fixture.datasource->device_read_async(
    span_offset, span_size, static_cast<std::uint8_t*>(destination.data()), stream));
  fill.request = fixture.context->backend().wait_take(2s);
  check_one_slice(fill, span_offset, span_size);
  CHECK(fill.request->front().has_device_request());
  complete_with_pattern(fill);
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == span_size);
  std::vector<std::uint8_t> host(span_size);
  REQUIRE(cudaMemcpyAsync(
            host.data(), destination.data(), host.size(), cudaMemcpyDeviceToHost, stream.value()) ==
          cudaSuccess);
  stream.synchronize();
  CHECK(holds_pattern(host, span_offset));
}

TEST_CASE("a prefetch of several chunks fills them with one backend slice",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, span_offset, span_size);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  fixture.prefetch(fill);
  REQUIRE(fill.request->remaining_slices() == 1);
  CHECK(fill.request->front().h_buffer.fragments().size() == 4);
  complete_with_pattern(fill);

  std::vector<std::uint8_t> destination(span_size);
  auto read = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(fixture.context->backend().pending_count() == 0);
  CHECK(holds_pattern(destination, span_offset));
}

TEST_CASE("a host read of several uncached chunks it does not fill is one backend slice",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  std::vector<std::uint8_t> destination(span_size);
  held_request miss;
  read_cleanup cleanup{*fixture.context, {&miss, nullptr}};
  auto read = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  miss.request = fixture.context->backend().wait_take(2s);
  REQUIRE(miss.request != nullptr);
  REQUIRE(miss.request->remaining_slices() == 1);
  auto slice = miss.request->take_front();
  REQUIRE(slice.is_contiguous());
  CHECK(slice.offset() == span_offset);
  CHECK(slice.size() == span_size);
  auto* const dst = std::get<std::uint8_t*>(slice.h_buffer.buffer);
  CHECK(dst == destination.data());
  for (std::size_t i = 0; i < slice.size(); ++i) {
    dst[i] = pattern(slice.offset() + i);
  }
  miss.request->coordinator->on_complete();
  miss.request.reset();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(holds_pattern(destination, span_offset));
}

TEST_CASE("a device read of several uncached chunks it does not fill is one backend slice",
          "[cache][read-arbitration][fill-merge][gpu_execution]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  rmm::cuda_stream stream;
  rmm::device_buffer destination(span_size, stream);
  stream_cleanup drain{stream};
  held_request miss;
  read_cleanup cleanup{*fixture.context, {&miss, nullptr}};
  auto read    = launched(fixture.datasource->device_read_async(
    span_offset, span_size, static_cast<std::uint8_t*>(destination.data()), stream));
  miss.request = fixture.context->backend().wait_take(2s);
  REQUIRE(miss.request != nullptr);
  REQUIRE(miss.request->remaining_slices() == 1);
  auto slice = miss.request->take_front();
  CHECK(slice.needs_staging());
  CHECK(slice.offset() == span_offset);
  CHECK(slice.size() == span_size);
  REQUIRE(slice.d_buffer.data == static_cast<std::uint8_t*>(destination.data()));
  // A miss fills no chunk: the backend writes the bytes to the device and completes.
  std::vector<std::uint8_t> bytes(slice.size());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = pattern(slice.offset() + i);
  }
  REQUIRE(cudaMemcpyAsync(slice.d_buffer.data,
                          bytes.data(),
                          bytes.size(),
                          cudaMemcpyHostToDevice,
                          slice.d_buffer.stream.get()) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(slice.d_buffer.stream.get()) == cudaSuccess);
  miss.request->coordinator->on_complete();
  miss.request.reset();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == span_size);
  std::vector<std::uint8_t> host(span_size);
  REQUIRE(cudaMemcpyAsync(
            host.data(), destination.data(), host.size(), cudaMemcpyDeviceToHost, stream.value()) ==
          cudaSuccess);
  stream.synchronize();
  CHECK(holds_pattern(host, span_offset));
}

TEST_CASE("the fill slices of one read share one completion",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  // Twenty cold chunks: more than one merged fill slice (16 MiB) holds, so the read is two slices.
  constexpr std::size_t whole = 20 * controlled_chunk_bytes;
  auto scan                   = fixture.open("controlled://long", whole);
  advise_range(*scan, 0, whole);
  REQUIRE(scan->prepare_prefetch(false) == prepare_result::prepared);
  std::vector<std::uint8_t> destination(whole);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto read    = launched(scan->host_read_async(0, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  REQUIRE(fill.request != nullptr);
  auto const& slices = fill.request->slices;
  REQUIRE(slices.size() == 2);
  REQUIRE(slices[0].is_fragmented());
  REQUIRE(slices[0].on_complete != nullptr);
  CHECK(slices[1].on_complete == slices[0].on_complete);
  complete_with_pattern(fill);
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(holds_pattern(destination, 0));
}

TEST_CASE("a failed merged fill fails the read and leaves every chunk to load again",
          "[cache][read-arbitration][fill-merge]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  advise_range(*fixture.datasource, span_offset, span_size);
  REQUIRE(fixture.datasource->prepare_prefetch(false) == prepare_result::prepared);
  std::vector<std::uint8_t> destination(span_size);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto failed = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  check_one_slice(fill, span_offset, span_size);
  fill.cancel();
  REQUIRE(failed.wait_for(2s) == std::future_status::ready);
  CHECK_THROWS_WITH(failed.get(), "test cleanup");

  auto retried = launched(
    fixture.datasource->host_read_async(span_offset, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  check_one_slice(fill, span_offset, span_size);
  complete_with_pattern(fill);
  REQUIRE(retried.wait_for(2s) == std::future_status::ready);
  CHECK(retried.get() == destination.size());
  CHECK(holds_pattern(destination, span_offset));
}

namespace {

/// Columns "a", "b" and "c", one cache chunk each, in a three-chunk object.
std::shared_ptr<cucascade::io::column_admission> three_column_policy(std::string const& path)
{
  auto policy = std::make_shared<cucascade::io::column_admission>(
    cucascade::io::column_admission_config{.budget_bytes    = 2 * controlled_chunk_bytes,
                                           .chunk_bytes     = controlled_chunk_bytes,
                                           .min_chunk_bytes = 1});
  std::vector<std::string> const columns{"a", "b", "c"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, controlled_chunk_bytes, 2 * controlled_chunk_bytes};
  std::array<std::uint64_t, 3> const sizes{
    controlled_chunk_bytes, controlled_chunk_bytes, controlled_chunk_bytes};
  policy->register_layout(path, "t", columns, column_of_chunk, offsets, sizes);
  return policy;
}

}  // namespace

TEST_CASE("an advising reader rejects each null handle on its own",
          "[cache][read-arbitration][advising_reader]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  cucascade::test::cache_test_fixture fixture(allocation_cache_config(),
                                              cucascade::test::controlled_reactor_config{});
  std::string const path = "controlled://columns";
  auto object = cucascade::test::held_object(path, "\"one\"", 3 * controlled_chunk_bytes);
  auto policy = three_column_policy(path);
  using cucascade::io::advising_reader;
  CHECK_THROWS_AS(advising_reader(nullptr, object, policy), std::invalid_argument);
  CHECK_THROWS_AS(advising_reader(fixture.context, nullptr, policy), std::invalid_argument);
  CHECK_THROWS_AS(advising_reader(fixture.context, object, nullptr), std::invalid_argument);
  CHECK_NOTHROW(advising_reader(fixture.context, object, policy));
}

TEST_CASE("an advised read fills only the admitted ranges and not the gap between them",
          "[cache][read-arbitration][advising_reader]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  // A backend that would bridge a gap of a whole chunk for an ordinary prefetch.
  cucascade::test::controlled_reactor_config backend;
  backend.merge_gap = 2 * controlled_chunk_bytes;
  cucascade::test::cache_test_fixture fixture(allocation_cache_config(), backend);
  std::string const path = "controlled://columns";
  auto object = cucascade::test::held_object(path, "\"one\"", 3 * controlled_chunk_bytes);
  auto policy = three_column_policy(path);
  // Admit a and c on their own, so that b, read next to them, ranks too low to fit the budget.
  for (std::uint64_t column : {0UL, 2UL}) {
    REQUIRE_FALSE(
      policy
        ->advise(
          path, column * controlled_chunk_bytes, controlled_chunk_bytes, 3 * controlled_chunk_bytes)
        .ranges.empty());
  }

  // Read all three columns: a and c are advised, b is refused. With the gap bridged, b would be
  // filled into a cache chunk too; without, it is read straight into the caller's buffer.
  cucascade::io::advising_reader reader(fixture.context, object, policy);
  std::vector<std::uint8_t> destination(3 * controlled_chunk_bytes);
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  auto read    = launched(reader.host_read_async(0, destination.size(), destination.data()));
  fill.request = fixture.context->backend().wait_take(2s);
  REQUIRE(fill.request != nullptr);
  auto const& slices = fill.request->slices;
  REQUIRE(slices.size() == 3);
  CHECK(slices[0].is_fragmented());
  CHECK(slices[1].is_contiguous());
  CHECK(slices[2].is_fragmented());
  for (auto& slice : fill.request->slices) {
    if (slice.is_contiguous()) {
      auto* const dst = std::get<std::uint8_t*>(slice.h_buffer.buffer);
      for (std::size_t i = 0; i < slice.size(); ++i) {
        dst[i] = pattern(slice.offset() + i);
      }
      slice.on_complete.reset();
    }
  }
  for (auto& slice : fill.request->slices) {
    if (slice.is_fragmented()) {
      for (auto* chunk : slice.h_buffer.fragments()) {
        for (std::size_t i = 0; i < controlled_chunk_bytes; ++i) {
          chunk->data[i] = pattern(chunk->offset + i);
        }
      }
      (*slice.on_complete)(slice.h_buffer.fragments(), true);
    }
    fill.request->coordinator->on_complete();
  }
  fill.request.reset();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == destination.size());
  CHECK(holds_pattern(destination, 0));
}

TEST_CASE("a read of cached chunks through an advising reader adds no request",
          "[cache][read-arbitration][advising_reader]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  std::string const path = "controlled://columns";
  auto object = cucascade::test::held_object(path, "\"one\"", 3 * controlled_chunk_bytes);
  auto policy = three_column_policy(path);
  std::vector<std::uint8_t> bytes(controlled_chunk_bytes);
  // Kept for the whole test: the backend shuts down with it, and a read sent to a shut-down
  // backend fails at once instead of waiting, so the checks below could not see it.
  held_request fill;
  read_cleanup cleanup{*fixture.context, {&fill, nullptr}};
  {
    cucascade::io::advising_reader reader(fixture.context, object, policy);
    auto read    = launched(reader.host_read_async(0, bytes.size(), bytes.data()));
    fill.request = fixture.context->backend().wait_take(2s);
    complete_with_pattern(fill);
    REQUIRE(read.wait_for(2s) == std::future_status::ready);
    CHECK(read.get() == bytes.size());
  }
  auto& cache = *fixture.context->cache();
  REQUIRE(eventually([&] { return cache.eviction_batch_size_for_testing() == 1; }));
  for (int i = 0; i < 4; ++i) {
    cucascade::io::advising_reader reader(fixture.context, object, policy);
    auto read = launched(reader.host_read_async(0, bytes.size(), bytes.data()));
    REQUIRE(read.wait_for(2s) == std::future_status::ready);
    CHECK(read.get() == bytes.size());
    CHECK(fixture.context->backend().pending_count() == 0);
  }
  CHECK(holds_pattern(bytes, 0));
  // Nudge the evictor so it takes in anything queued, then check nothing was.
  cache.evict(0);
  CHECK_FALSE(eventually([&] { return cache.eviction_batch_size_for_testing() > 1; }));
}

namespace {

/// Complete every slice of @p held with the pattern: a miss into the caller's buffer, or a fill of
/// cache chunks.
void complete_slices(held_request& held)
{
  REQUIRE(held.request != nullptr);
  for (auto& slice : held.request->slices) {
    if (slice.is_contiguous()) {
      auto* const dst = std::get<std::uint8_t*>(slice.h_buffer.buffer);
      for (std::size_t i = 0; i < slice.size(); ++i) {
        dst[i] = pattern(slice.offset() + i);
      }
    } else if (slice.is_fragmented()) {
      for (auto* chunk : slice.h_buffer.fragments()) {
        for (std::size_t i = 0; i < controlled_chunk_bytes; ++i) {
          chunk->data[i] = pattern(chunk->offset + i);
        }
      }
      (*slice.on_complete)(slice.h_buffer.fragments(), true);
    }
    held.request->coordinator->on_complete();
  }
  held.request.reset();
}

/// Read one cache chunk of column @p column through @p reader, completing whatever it sends.
void read_column(cucascade::test::cache_test_fixture& fixture,
                 cucascade::io::advising_reader& reader,
                 held_request& held,
                 std::uint64_t column)
{
  std::vector<std::uint8_t> bytes(controlled_chunk_bytes);
  auto read =
    launched(reader.host_read_async(column * controlled_chunk_bytes, bytes.size(), bytes.data()));
  held.request = fixture.context->backend().wait_take(2s);
  if (held.request) { complete_slices(held); }
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  CHECK(read.get() == bytes.size());
  CHECK(holds_pattern(bytes, column * controlled_chunk_bytes));
}

std::uint8_t priority_of(cucascade::io::cache::fs_cache& cache,
                         cucascade::io::io_object const& object,
                         std::uint64_t column)
{
  auto const chunks = cucascade::io::cache::fs_cache_test_access::materialised_chunks(
    cache, object, column * controlled_chunk_bytes, controlled_chunk_bytes);
  REQUIRE(chunks.size() == 1);
  return chunks[0]->eviction_priority.load();
}

}  // namespace

TEST_CASE(
  "refresh_if_cached raises a priority only when every chunk is cached, and lowering clears it",
  "[cache][read-arbitration][advising_reader]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  using cucascade::io::cache::fs_cache_test_access;
  arbitration_fixture fixture;
  std::string const path = "controlled://columns";
  auto object = cucascade::test::held_object(path, "\"one\"", 3 * controlled_chunk_bytes);
  auto policy = three_column_policy(path);
  held_request held;
  read_cleanup cleanup{*fixture.context, {&held, nullptr}};
  cucascade::io::advising_reader reader(fixture.context, object, policy);
  read_column(fixture, reader, held, 0);  // a is admitted and cached at its priority
  auto& cache = *fixture.context->cache();
  REQUIRE(priority_of(cache, *object, 0) > 0);

  std::array<cucascade::io::byte_range, 1> const a{
    cucascade::io::byte_range(0, controlled_chunk_bytes)};
  cache.lower_eviction_priority(object->identity_cache_key(), a);
  CHECK(priority_of(cache, *object, 0) == 0);
  CHECK(fs_cache_test_access::refresh_if_cached(cache, *object, a, 7));
  CHECK(priority_of(cache, *object, 0) == 7);
  // b has never been read, so a range over a and b is not all cached and raises nothing.
  std::array<cucascade::io::byte_range, 1> const a_and_b{
    cucascade::io::byte_range(0, 2 * controlled_chunk_bytes)};
  CHECK_FALSE(fs_cache_test_access::refresh_if_cached(cache, *object, a_and_b, 9));
  CHECK(priority_of(cache, *object, 0) == 7);
}

TEST_CASE("a column's replacement lowers the priority of the chunks it released",
          "[cache][read-arbitration][advising_reader]")
{
  if (run_in_child("CUCASCADE_CACHE_ARBITRATION_CHILD", 30s)) { return; }
  arbitration_fixture fixture;
  std::string const path = "controlled://columns";
  auto object = cucascade::test::held_object(path, "\"one\"", 3 * controlled_chunk_bytes);
  auto policy = three_column_policy(path);  // a budget of two of the three columns
  auto& cache = *fixture.context->cache();
  std::vector<std::string> released_paths;
  cucascade::io::advising_reader reader(
    fixture.context,
    object,
    policy,
    cucascade::io::reader_hooks{
      .on_object_changed = {},
      .on_released       = [&](std::string const& released,
                         std::string const& /*version*/,
                         std::span<cucascade::io::byte_range const> ranges) {
        released_paths.push_back(released);
        cache.lower_eviction_priority(object->identity_cache_key(), ranges);
      }});
  held_request held;
  read_cleanup cleanup{*fixture.context, {&held, nullptr}};
  read_column(fixture, reader, held, 0);  // a admitted
  read_column(fixture, reader, held, 2);  // c admitted: the budget is full
  REQUIRE(priority_of(cache, *object, 0) > 0);
  read_column(fixture, reader, held, 1);  // b, rank 1: refused
  CHECK(released_paths.empty());
  read_column(fixture, reader, held, 1);  // b, rank 2: replaces a, ranked lowest with c
  REQUIRE(released_paths == std::vector<std::string>{path});
  CHECK(priority_of(cache, *object, 0) == 0);
  CHECK(priority_of(cache, *object, 1) > 0);
}
