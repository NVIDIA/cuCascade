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

#include "log/log_test_utils.hpp"
#include "test_gpu_kernels.cuh"
#include "utils/allocation_counter.hpp"
#include "utils/child_test_runner.hpp"
#include "utils/cuda_device_utils.hpp"
#include "utils/hardware_requirements.hpp"
#include "utils/numa_test_utils.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <cudaTypedefs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using cucascade::memory::pinned_host_pool_memory_resource;
using cucascade::memory::pinned_host_pool_options;

namespace {
constexpr int test_numa_node         = 0;
constexpr std::size_t pool_limit     = 64ULL << 20;
constexpr std::size_t mib            = 1ULL << 20;
constexpr std::size_t pool_alignment = pinned_host_pool_memory_resource::pool_alignment;

// The helpers below report failures by throwing instead of through Catch2 assertions, which are not
// thread-safe, so the multi-threaded tests can call them from worker threads. CTest bounds the
// entire concurrency run, including waits inside CUDA calls.

/** @brief How long any single wait made by these helpers may take before the test fails. */
constexpr auto wait_timeout = std::chrono::seconds{30};

/** @brief Thrown when a bounded wait in a test helper exceeds @c wait_timeout. */
struct wait_timeout_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Polls @p done until it returns true, yielding for the first @p yielding_polls iterations
 *        and then sleeping briefly so a long wait does not occupy a core.
 * @throws wait_timeout_error if @p done does not return true before @p wait_timeout.
 */
template <typename Predicate>
void wait_until(Predicate&& done, char const* what, int yielding_polls = 64)
{
  auto const deadline = std::chrono::steady_clock::now() + wait_timeout;
  for (int poll = 0; !done();) {
    if (std::chrono::steady_clock::now() > deadline) {
      throw wait_timeout_error{std::string{what} + " timed out"};
    }
    if (poll < yielding_polls) {
      ++poll;
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds{50});
    }
  }
}

/** @brief Scoped non-blocking CUDA stream on the current device. */
class test_stream {
 public:
  test_stream() { CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&_stream, cudaStreamNonBlocking)); }
  ~test_stream()
  {
    if (_stream != nullptr) { (void)cudaStreamDestroy(_stream); }
  }
  test_stream(test_stream const&)            = delete;
  test_stream& operator=(test_stream const&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return _stream; }
  [[nodiscard]] cuda::stream_ref ref() const noexcept { return cuda::stream_ref{_stream}; }
  void sync() const { CUCASCADE_CUDA_TRY(cudaStreamSynchronize(_stream)); }

  /// Drops ownership without destroying the stream, deferring reclamation to process exit.
  void abandon() noexcept { _stream = nullptr; }

 private:
  cudaStream_t _stream{};
};

/** @brief Scoped CUDA event without timing */
class test_event {
 public:
  test_event() { CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&_event, cudaEventDisableTiming)); }
  ~test_event() { (void)cudaEventDestroy(_event); }
  test_event(test_event const&)            = delete;
  test_event& operator=(test_event const&) = delete;

  [[nodiscard]] cudaEvent_t get() const noexcept { return _event; }

 private:
  cudaEvent_t _event{};
};

/** @brief Scoped device buffer from @c cudaMalloc. */
class device_buffer {
 public:
  explicit device_buffer(std::size_t bytes) { CUCASCADE_CUDA_TRY(cudaMalloc(&_ptr, bytes)); }
  ~device_buffer()
  {
    if (_ptr != nullptr) { (void)cudaFree(_ptr); }
  }
  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;

  [[nodiscard]] void* get() const noexcept { return _ptr; }

  /**
   * @brief Drops ownership without calling synchronous @c cudaFree, deferring reclamation to
   *        process exit.
   */
  void abandon() noexcept { _ptr = nullptr; }

 private:
  void* _ptr{};
};

/**
 * @brief Records @p event on @p stream and waits up to @c wait_timeout for it to complete.
 * @throws wait_timeout_error if @p event does not complete before @c wait_timeout.
 */
void wait_for_event(cudaEvent_t event, cudaStream_t stream)
{
  CUCASCADE_CUDA_TRY(cudaEventRecord(event, stream));
  wait_until(
    [event] {
      auto const status = cudaEventQuery(event);
      if (status == cudaErrorNotReady) { return false; }
      CUCASCADE_CUDA_TRY(status);
      return true;
    },
    "waiting for a stream");
}

/**
 * @brief Waits for the work queued so far on @p stream.
 *
 * Polling an event bounds the wait even if the stream stalls. Work queued after the event
 * does not extend the wait.
 */
void wait_for_stream(cudaStream_t stream)
{
  test_event const event;
  wait_for_event(event.get(), stream);
}

/** @brief Returns byte @p i of the test pattern derived from @p seed. */
[[nodiscard]] constexpr std::uint8_t pattern_byte(std::size_t i, std::uint8_t seed) noexcept
{
  auto const mixed = i ^ (i >> 8) ^ (i >> 16);
  return static_cast<std::uint8_t>((mixed * std::size_t{131} + std::size_t{seed}) &
                                   std::size_t{0xFF});
}

/**
 * @brief Throws @c std::runtime_error unless @p pinned holds the pattern for @p seed.
 */
void require_pattern(void const* pinned, std::size_t bytes, std::uint8_t seed)
{
  auto const* const host = static_cast<std::uint8_t const*>(pinned);
  for (std::size_t i = 0; i < bytes; ++i) {
    if (host[i] != pattern_byte(i, seed)) {
      throw std::runtime_error{"pool memory changed at byte " + std::to_string(i) + " of " +
                               std::to_string(bytes)};
    }
  }
}

/**
 * @brief Checks that @p pinned holds data through a host -> device -> host trip on @p stream.
 *
 * The host writes the pattern for @p seed, the pattern is copied to @p device, the host clears @p
 * pinned, the device copy is copied back and the bytes are compared. The caller must have made @p
 * pinned usable by the host and by @p stream, and @p device must hold @p bytes.
 * @throws std::runtime_error if a CUDA call fails, a wait times out or the bytes differ.
 */
void round_trip(
  void* pinned, std::size_t bytes, void* device, cudaStream_t stream, std::uint8_t seed)
{
  test_event const event;
  auto const run_copy = [&](void* dst, void const* src, cudaMemcpyKind kind) {
    CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, kind, stream));
    wait_for_event(event.get(), stream);
  };

  auto* const host = static_cast<std::uint8_t*>(pinned);
  for (std::size_t i = 0; i < bytes; ++i) {
    host[i] = pattern_byte(i, seed);
  }
  run_copy(device, host, cudaMemcpyHostToDevice);
  std::memset(host, 0, bytes);
  run_copy(host, device, cudaMemcpyDeviceToHost);
  require_pattern(pinned, bytes, seed);
}

/**
 * @brief Runs @c round_trip for @p pinned through a new device buffer of @p bytes.
 * @throws std::runtime_error if a CUDA call fails, a wait times out or the bytes differ.
 */
void require_round_trip(void* pinned, std::size_t bytes, cudaStream_t stream, std::uint8_t seed = 0)
{
  REQUIRE(pinned != nullptr);
  device_buffer device{bytes};
  try {
    round_trip(pinned, bytes, device.get(), stream, seed);
  } catch (wait_timeout_error const&) {
    device.abandon();
    throw;
  }
}

/**
 * @brief Returns the CUDA driver function @p name as a @p Function.
 *
 * The runtime provides the driver entry point, so this test does not link against @c libcuda.
 * @throws std::runtime_error if @p name is not available.
 */
template <typename Function>
[[nodiscard]] Function driver_function(char const* name)
{
  void* function{};
  cudaDriverEntryPointQueryResult result{};
  if (cudaGetDriverEntryPointByVersion(name, &function, 12000, cudaEnableDefault, &result) !=
        cudaSuccess ||
      result != cudaDriverEntryPointSuccess || function == nullptr) {
    throw std::runtime_error{std::string{name} + " is not available"};
  }
  return reinterpret_cast<Function>(function);
}

/**
 * @brief Returns the calling thread's current CUDA context, or @c nullptr if it has none.
 * @throws std::runtime_error if @c cuCtxGetCurrent fails.
 */
[[nodiscard]] CUcontext current_context()
{
  static auto const get_current = driver_function<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent");
  CUcontext context{};
  if (get_current(&context) != CUDA_SUCCESS) { throw std::runtime_error{"cuCtxGetCurrent failed"}; }
  return context;
}

}  // namespace

TEST_CASE("HostNuma pool can be created", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;
  void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
  stream.sync();
  require_round_trip(ptr, mib, stream.get());
  pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
  stream.sync();
}

TEST_CASE("GPU work can write pool memory directly", "[pinned_host_pool]")
{
  // A copy to or from pool memory works even if the GPU was never granted access to the pool;
  // `cudaMemsetAsync` makes the GPU write the pool pages itself, so it fails without that access.
  // On GB10 with driver 580, Compute Sanitizer reports `CUDA API Error: HOST/HOST_NUMA pools are
  // always read-write accessible on the HOST` once per pool from the constructor's
  // `cudaMemPoolSetAccess` calls. The calls return success and grant the access this test needs.
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;
  void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
  REQUIRE(cudaMemsetAsync(ptr, 0x5A, mib, stream.get()) == cudaSuccess);
  stream.sync();
  auto const* const bytes = static_cast<std::uint8_t const*>(ptr);
  REQUIRE(std::all_of(bytes, bytes + mib, [](std::uint8_t b) { return b == 0x5A; }));
  pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
  stream.sync();
}

TEST_CASE("Invalid arguments are rejected before any CUDA call", "[pinned_host_pool]")
{
  // Every CUDA call fails in a process that sees no GPU, so only a check made first can throw
  // logic_error.
  using namespace std::chrono_literals;
  if (cucascade::test::run_in_child("CUCASCADE_PINNED_HOST_POOL_INVALID_ARGUMENTS_CHILD",
                                    60s,
                                    {{"CUDA_VISIBLE_DEVICES", "-1"}})) {
    return;
  }

  // -1 means "any node" elsewhere in cuCascade, so it must be rejected rather than misread here.
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(-1, pool_limit), cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(std::numeric_limits<int>::min(), pool_limit),
                  cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(test_numa_node, 0), cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(
                    test_numa_node, pool_limit, {.initial_pool_bytes = pool_limit + 1}),
                  cucascade::logic_error);
  CHECK_THROWS_AS(
    pinned_host_pool_memory_resource(
      test_numa_node, pool_limit, {.release_threshold = mib, .initial_pool_bytes = mib + 1}),
    cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(
                    test_numa_node, pool_limit, {.release_threshold = 0, .initial_pool_bytes = 1}),
                  cucascade::logic_error);
}

TEST_CASE("Boundary options are accepted", "[pinned_host_pool]")
{
  CHECK_NOTHROW(pinned_host_pool_memory_resource(
    test_numa_node, pool_limit, {.release_threshold = 0, .initial_pool_bytes = 0}));
  std::optional<pinned_host_pool_memory_resource> pool;
  CHECK_NOTHROW(
    pool.emplace(test_numa_node,
                 pool_limit,
                 pinned_host_pool_options{.release_threshold = mib, .initial_pool_bytes = mib}));
  if (pool) { CHECK(pool->reserved_bytes() >= mib); }
  CHECK_NOTHROW(pinned_host_pool_memory_resource(
    test_numa_node, pool_limit, {.initial_pool_bytes = pool_limit}));
}

TEST_CASE("Nonexistent NUMA node throws cuda_error", "[pinned_host_pool]")
{
  constexpr int numa_node = 1 << 20;
  try {
    pinned_host_pool_memory_resource pool{numa_node, pool_limit};
    FAIL("pool creation on NUMA node " << numa_node << " did not throw");
  } catch (cucascade::cuda_error const& e) {
    std::string const what{e.what()};
    CHECK_THAT(what, Catch::Matchers::ContainsSubstring("1048576"));
    CHECK_THAT(what, Catch::Matchers::ContainsSubstring("cudaError"));
  }
}

TEST_CASE("CUDA initialization failure throws cuda_error", "[pinned_host_pool]")
{
  // Needs a process that sees no GPU.
  using namespace std::chrono_literals;
  if (cucascade::test::run_in_child(
        "CUCASCADE_PINNED_HOST_POOL_NO_DEVICE_CHILD", 60s, {{"CUDA_VISIBLE_DEVICES", "-1"}})) {
    return;
  }

  CHECK_THROWS_AS(
    pinned_host_pool_memory_resource(
      test_numa_node, pool_limit, pinned_host_pool_options{.accessing_devices = {-1}}),
    cucascade::logic_error);

  try {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    FAIL("pool creation without a visible GPU did not throw");
  } catch (cucascade::cuda_error const& e) {
    std::string const what{e.what()};
    CHECK_THAT(what, Catch::Matchers::ContainsSubstring("cudaErrorNoDevice"));
    CHECK_THAT(what, Catch::Matchers::ContainsSubstring("NUMA node 0"));
  }
}

TEST_CASE("Copies share one pool; distinct pools are unequal", "[pinned_host_pool]")
{
  test_stream stream;
  std::optional<pinned_host_pool_memory_resource> original{
    std::in_place, test_numa_node, pool_limit};
  pinned_host_pool_memory_resource copy{*original};
  CHECK(copy == *original);

  pinned_host_pool_memory_resource const other{test_numa_node, pool_limit};
  CHECK(other != *original);
  CHECK(other != copy);

  pinned_host_pool_memory_resource assigned{test_numa_node, pool_limit};
  CHECK(assigned != copy);
  assigned = copy;
  CHECK(assigned == copy);

  void* const ptr = original->allocate(stream.ref(), mib, pool_alignment);
  stream.sync();
  CHECK(copy.used_bytes() >= mib);
  original.reset();

  require_round_trip(ptr, mib, stream.get());
  copy.deallocate(stream.ref(), ptr, mib, pool_alignment);
  stream.sync();
  CHECK(assigned.used_bytes() == 0);
}

TEST_CASE("Satisfies resource_with and round-trips through any_resource", "[pinned_host_pool]")
{
  static_assert(cuda::mr::resource_with<pinned_host_pool_memory_resource,
                                        cuda::mr::device_accessible,
                                        cuda::mr::host_accessible>);
  static_assert(std::is_copy_constructible_v<pinned_host_pool_memory_resource>);
  static_assert(std::is_copy_assignable_v<pinned_host_pool_memory_resource>);
  static_assert(std::is_constructible_v<rmm::host_device_async_resource_ref,
                                        pinned_host_pool_memory_resource&>);

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  cuda::mr::any_resource<cuda::mr::device_accessible, cuda::mr::host_accessible> erased{pool};
  test_stream stream;

  void* const ptr = erased.allocate(stream.ref(), mib, pool_alignment);
  stream.sync();
  CHECK(pool.used_bytes() >= mib);
  require_round_trip(ptr, mib, stream.get());
  erased.deallocate(stream.ref(), ptr, mib, pool_alignment);
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Alignment is validated and pointers are pool-aligned", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  for (std::size_t const alignment :
       {std::size_t{0}, std::size_t{3}, pool_alignment + pool_alignment / 2, 2 * pool_alignment}) {
    INFO("alignment " << alignment);
    CHECK_THROWS_AS(pool.allocate(stream.ref(), 64, alignment), cucascade::logic_error);
    CHECK_THROWS_AS(pool.allocate_sync(64, alignment), cucascade::logic_error);
  }

  for (std::size_t alignment = 1; alignment <= pool_alignment; alignment *= 2) {
    for (std::size_t const bytes :
         {std::size_t{1}, std::size_t{100}, std::size_t{4096}, std::size_t{70000}, mib}) {
      INFO("alignment " << alignment << ", bytes " << bytes);
      void* const ptr = pool.allocate(stream.ref(), bytes, alignment);
      stream.sync();
      CHECK(reinterpret_cast<std::uintptr_t>(ptr) % pool_alignment == 0);
      require_round_trip(ptr, bytes, stream.get());
      pool.deallocate(stream.ref(), ptr, bytes, alignment);

      void* const sync_ptr = pool.allocate_sync(bytes, alignment);
      CHECK(reinterpret_cast<std::uintptr_t>(sync_ptr) % pool_alignment == 0);
      pool.deallocate_sync(sync_ptr, bytes, alignment);
    }
  }
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Zero bytes and null deallocate", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  static_assert(noexcept(pool.deallocate(stream.ref(), nullptr, 0, pool_alignment)));
  static_assert(noexcept(pool.deallocate_sync(nullptr, 0)));

  CHECK(pool.allocate(stream.ref(), 0, pool_alignment) == nullptr);
  CHECK(pool.allocate_sync(0) == nullptr);
  pool.deallocate(stream.ref(), nullptr, 0, pool_alignment);
  pool.deallocate(stream.ref(), nullptr, 64, pool_alignment);
  pool.deallocate_sync(nullptr, 0);
  pool.deallocate_sync(nullptr, 64);
  stream.sync();
  CHECK(pool.used_bytes() == 0);
  CHECK(pool.reserved_bytes() == 0);
}

TEST_CASE("Zero bytes on a default stream return nullptr", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  for (cudaStream_t const handle : {cudaStream_t{}, cudaStreamPerThread}) {
    INFO("stream handle " << static_cast<void const*>(handle));
    void* zero_byte_ptr  = &pool;
    bool zero_byte_threw = false;
    std::thread{[&] {
      try {
        zero_byte_ptr = pool.allocate(cuda::stream_ref{handle}, 0, pool_alignment);
      } catch (...) {
        zero_byte_threw = true;
      }
    }}.join();

    CHECK_FALSE(zero_byte_threw);
    CHECK(zero_byte_ptr == nullptr);
  }
  CHECK(pool.used_bytes() == 0);
}

namespace {

/// Owns `bytes` from `allocate_sync`, so the memory is freed on every exit path.
class sync_allocation {
 public:
  sync_allocation(pinned_host_pool_memory_resource& pool, std::size_t bytes)
    : _pool{pool}, _bytes{static_cast<std::uint8_t*>(pool.allocate_sync(bytes)), bytes}
  {
  }
  ~sync_allocation() { _pool.deallocate_sync(_bytes.data(), _bytes.size()); }
  sync_allocation(sync_allocation const&)            = delete;
  sync_allocation& operator=(sync_allocation const&) = delete;

  [[nodiscard]] std::span<std::uint8_t> bytes() const noexcept { return _bytes; }

 private:
  pinned_host_pool_memory_resource& _pool;
  std::span<std::uint8_t> _bytes;
};

/**
 * @brief What one fresh thread observed in "Default streams work on a thread without a CUDA
 *        context".
 */
struct fresh_thread_result {
  std::exception_ptr failure;
  CUcontext before{};
  CUcontext after_allocate{};
  CUcontext after{};
  int device{-1};
  bool intact{false};
};

/**
 * @brief Fills @p bytes of host-visible @p ptr with 0x5A from the host and checks it reads back.
 * @returns @c true if the bytes read back as 0x5A, @c false otherwise.
 */
[[nodiscard]] bool host_fill_and_check(void* ptr, std::size_t bytes)
{
  auto* const data = static_cast<std::uint8_t*>(ptr);
  std::memset(data, 0x5A, bytes);
  return std::all_of(data, data + bytes, [](std::uint8_t b) { return b == 0x5A; });
}

/**
 * @brief Throws @c std::runtime_error naming @p what if @p status is not @c cudaSuccess.
 */
void require_success(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    throw std::runtime_error{std::string{what} + " failed: " + cudaGetErrorName(status)};
  }
}

/// Checks that synchronous calls on a fresh thread leave it without a CUDA context.
void check_sync_calls_on_fresh_thread(pinned_host_pool_memory_resource& pool)
{
  fresh_thread_result result;
  std::thread{[&] {
    try {
      result.before = current_context();
      {
        sync_allocation const allocation{pool, mib};
        result.after_allocate = current_context();
        auto const bytes      = allocation.bytes();
        result.intact         = host_fill_and_check(bytes.data(), bytes.size());
      }
      result.after = current_context();
    } catch (...) {
      result.failure = std::current_exception();
    }
  }}.join();
  if (result.failure) { std::rethrow_exception(result.failure); }
  CHECK(result.before == nullptr);
  CHECK(result.after_allocate == nullptr);
  CHECK(result.after == nullptr);
  CHECK(result.intact);
}

}  // namespace

TEST_CASE("Default streams work on a thread without a CUDA context", "[pinned_host_pool]")
{
  using namespace std::chrono_literals;
  if (cucascade::test::run_in_child("CUCASCADE_PINNED_HOST_POOL_FRESH_THREAD_CHILD", 60s)) {
    return;
  }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  REQUIRE(cudaFree(nullptr) == cudaSuccess);
  CUcontext const expected = current_context();
  REQUIRE(expected != nullptr);

  auto const check = [&](fresh_thread_result const& result) {
    if (result.failure) { std::rethrow_exception(result.failure); }
    CHECK(result.before == nullptr);
    CHECK(result.after == expected);
    CHECK(result.device == 0);
    CHECK(result.intact);
  };

  for (cudaStream_t const handle : {cudaStream_t{}, cudaStreamPerThread}) {
    INFO("stream handle " << static_cast<void const*>(handle));
    fresh_thread_result result;
    std::thread{[&] {
      try {
        result.before   = current_context();
        void* const ptr = pool.allocate(cuda::stream_ref{handle}, mib, pool_alignment);
        require_success(cudaMemsetAsync(ptr, 0x5A, mib, handle), "cudaMemsetAsync");
        require_success(cudaStreamSynchronize(handle), "cudaStreamSynchronize");
        auto const* const data = static_cast<std::uint8_t const*>(ptr);
        result.intact = std::all_of(data, data + mib, [](std::uint8_t b) { return b == 0x5A; });
        pool.deallocate(cuda::stream_ref{handle}, ptr, mib, pool_alignment);
        require_success(cudaStreamSynchronize(handle), "cudaStreamSynchronize");
        result.after = current_context();
        require_success(cudaGetDevice(&result.device), "cudaGetDevice");
      } catch (...) {
        result.failure = std::current_exception();
      }
    }}.join();
    check(result);
  }

  {
    INFO("synchronous calls leave a fresh thread without a context");
    check_sync_calls_on_fresh_thread(pool);
  }
  CHECK(pool.used_bytes() == 0);

  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);

  {
    INFO("listing every visible GPU behaves identically to an empty accessing_devices list");
    std::vector<int> all_devices(static_cast<std::size_t>(device_count));
    std::iota(all_devices.begin(), all_devices.end(), 0);
    pinned_host_pool_memory_resource all_listed{
      test_numa_node, pool_limit, pinned_host_pool_options{.accessing_devices = all_devices}};
    check_sync_calls_on_fresh_thread(all_listed);
    CHECK(all_listed.used_bytes() == 0);
  }
}

TEST_CASE("Freed memory stays reserved", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  SECTION("stream-ordered")
  {
    test_stream stream;
    void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
    pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
    stream.sync();
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  }
  SECTION("synchronous")
  {
    void* const ptr = pool.allocate_sync(mib);
    pool.deallocate_sync(ptr, mib);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  }
  CHECK(pool.used_bytes() == 0);
  CHECK(pool.reserved_bytes() > 0);
}

TEST_CASE("initial_pool_bytes pre-grows the pool", "[pinned_host_pool]")
{
  constexpr std::size_t initial = 16 * mib;
  pinned_host_pool_memory_resource pool{
    test_numa_node, pool_limit, {.initial_pool_bytes = initial}};

  CHECK(pool.reserved_bytes() >= initial);
  CHECK(pool.used_bytes() == 0);
  CHECK(pool.allocated_bytes() == 0);

  // The pre-grown memory serves allocations without counting against the limit.
  void* const ptr = pool.allocate_sync(pool_limit);
  CHECK(pool.allocated_bytes() == pool_limit);
  test_stream stream;
  require_round_trip(ptr, mib, stream.get());
  pool.deallocate_sync(ptr, pool_limit);
}

TEST_CASE("Construction logs one debug record only after setup succeeds", "[pinned_host_pool]")
{
  auto sink = std::make_shared<cucascade::test::recording_sink>();
  cucascade::test::scoped_sink const installed{sink, cucascade::log::level::debug};

  CHECK_THROWS_AS(pinned_host_pool_memory_resource(-1, pool_limit), cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(1 << 20, pool_limit), cucascade::cuda_error);
  CHECK(sink->count() == 0);

  pinned_host_pool_memory_resource pool{
    test_numa_node, pool_limit, {.release_threshold = 32 * mib, .initial_pool_bytes = 16 * mib}};
#if CUCASCADE_MIN_LOG_LEVEL <= 1
  auto const entries = sink->entries();
  REQUIRE(entries.size() == 1);
  CHECK(entries.front().lvl == cucascade::log::level::debug);
  CHECK_THAT(entries.front().message, Catch::Matchers::ContainsSubstring("NUMA node 0"));
  CHECK_THAT(entries.front().message,
             Catch::Matchers::ContainsSubstring("initial_pool_bytes=" + std::to_string(16 * mib)));
#endif

  void* const ptr = pool.allocate_sync(mib);
  test_stream stream;
  require_round_trip(ptr, mib, stream.get());
  pool.deallocate_sync(ptr, mib);
  pool.trim_to(0);
#if CUCASCADE_MIN_LOG_LEVEL <= 1
  CHECK(sink->count() == 1);
#endif
}

TEST_CASE("A release threshold of 0 returns all idle memory at synchronization",
          "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit, {.release_threshold = 0}};
  constexpr std::size_t bytes = 16 * mib;

  SECTION("stream-ordered")
  {
    test_stream stream;
    void* const ptr = pool.allocate(stream.ref(), bytes, pool_alignment);
    stream.sync();
    CHECK(pool.reserved_bytes() >= bytes);
    require_round_trip(ptr, mib, stream.get());
    pool.deallocate(stream.ref(), ptr, bytes, pool_alignment);
    stream.sync();
  }
  SECTION("synchronous")
  {
    void* const ptr = pool.allocate_sync(bytes);
    CHECK(pool.reserved_bytes() >= bytes);
    test_stream stream;
    require_round_trip(ptr, mib, stream.get());
    pool.deallocate_sync(ptr, bytes);
  }
  CHECK(pool.used_bytes() == 0);
  // CUDA documents reclamation as best effort, but once every allocation is freed and its stream is
  // synchronized no backing step holds live memory; pin that the driver releases down to 0 here.
  CHECK(pool.reserved_bytes() == 0);
}

TEST_CASE("A finite non-zero release threshold matches a native CUDA pool", "[pinned_host_pool]")
{
  constexpr std::size_t threshold = 32 * mib;
  test_stream stream;

  auto const reserved_after_free = [&](auto allocate, auto deallocate, auto reserved_bytes) {
    constexpr std::size_t first_bytes  = 16 * mib;
    constexpr std::size_t second_bytes = 32 * mib;
    std::size_t peak{};
    {
      void* const first = allocate(first_bytes);
      cucascade::utils::on_scope_exit const free_first{
        [&]() noexcept { deallocate(first, first_bytes); }};
      stream.sync();
      {
        void* const second = allocate(second_bytes);
        cucascade::utils::on_scope_exit const free_second{
          [&]() noexcept { deallocate(second, second_bytes); }};
        stream.sync();
        peak = reserved_bytes();
        REQUIRE(peak >= first_bytes + second_bytes);

        require_round_trip(first, mib, stream.get(), 1);
        require_round_trip(second, mib, stream.get(), 2);
      }
      stream.sync();
    }
    stream.sync();
    auto const reserved = reserved_bytes();
    CHECK(reserved <= peak);
    return reserved;
  };

  auto const wrapped_reserved = [&] {
    pinned_host_pool_memory_resource pool{
      test_numa_node, pool_limit, {.release_threshold = threshold}};
    auto const reserved = reserved_after_free(
      [&](std::size_t bytes) { return pool.allocate(stream.ref(), bytes, pool_alignment); },
      [&](void* ptr, std::size_t bytes) noexcept {
        pool.deallocate(stream.ref(), ptr, bytes, pool_alignment);
      },
      [&] { return pool.reserved_bytes(); });
    CHECK(pool.used_bytes() == 0);
    return reserved;
  }();

  cudaMemPoolProps props{};
  props.allocType     = cudaMemAllocationTypePinned;
  props.handleTypes   = cudaMemHandleTypeNone;
  props.location.type = cudaMemLocationTypeHostNuma;
  props.location.id   = test_numa_node;
  props.maxSize       = pool_limit;
  cudaMemPool_t native_pool{};
  REQUIRE(cudaMemPoolCreate(&native_pool, &props) == cudaSuccess);
  cucascade::utils::on_scope_exit const destroy_pool{
    [&]() noexcept { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaMemPoolDestroy(native_pool)); }};

  std::uint64_t native_threshold = threshold;
  REQUIRE(cudaMemPoolSetAttribute(
            native_pool, cudaMemPoolAttrReleaseThreshold, &native_threshold) == cudaSuccess);
  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  for (int device = 0; device < device_count; ++device) {
    cudaMemAccessDesc access{};
    access.location.type = cudaMemLocationTypeDevice;
    access.location.id   = device;
    access.flags         = cudaMemAccessFlagsProtReadWrite;
    REQUIRE(cudaMemPoolSetAccess(native_pool, &access, 1) == cudaSuccess);
  }

  auto const native_attribute = [&](cudaMemPoolAttr attribute) {
    std::uint64_t value{};
    REQUIRE(cudaMemPoolGetAttribute(native_pool, attribute, &value) == cudaSuccess);
    return static_cast<std::size_t>(value);
  };
  auto const native_reserved = reserved_after_free(
    [&](std::size_t bytes) {
      void* ptr{};
      REQUIRE(cudaMallocFromPoolAsync(&ptr, bytes, native_pool, stream.get()) == cudaSuccess);
      return ptr;
    },
    [&](void* ptr, std::size_t) noexcept {
      CUCASCADE_ASSERT_CUDA_SUCCESS(cudaFreeAsync(ptr, stream.get()));
    },
    [&] { return native_attribute(cudaMemPoolAttrReservedMemCurrent); });
  CHECK(native_attribute(cudaMemPoolAttrUsedMemCurrent) == 0);
  CHECK(wrapped_reserved == native_reserved);
}

namespace {

/**
 * @brief Returns the bytes a fresh pool reserves for a 1 MiB allocation (one minimal backing step).
 */
[[nodiscard]] std::size_t probe_backing_step()
{
  pinned_host_pool_memory_resource probe{test_numa_node, pool_limit};
  void* const ptr = probe.allocate_sync(mib);
  cucascade::utils::on_scope_exit const free_ptr{
    [&]() noexcept { probe.deallocate_sync(ptr, mib); }};
  auto const step = probe.reserved_bytes();
  REQUIRE(step >= mib);
  return step;
}

}  // namespace

TEST_CASE("A finite release threshold takes effect after initial_pool_bytes pre-grows the pool",
          "[pinned_host_pool]")
{
  auto const first_step = probe_backing_step();
  auto const limit      = std::max(pool_limit, 2 * first_step);

  SECTION("threshold covering the rounded pre-grow keeps it and reclaims a second idle step")
  {
    pinned_host_pool_memory_resource pool{
      test_numa_node, limit, {.release_threshold = first_step, .initial_pool_bytes = mib}};
    test_stream stream;

    auto const pre_grown = pool.reserved_bytes();
    REQUIRE(pre_grown >= first_step);
    CHECK(pool.used_bytes() == 0);
    CHECK(pool.allocated_bytes() == 0);

    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(pool.reserved_bytes() == pre_grown);

    std::size_t peak_reserved{};
    {
      void* const first = pool.allocate_sync(first_step);
      cucascade::utils::on_scope_exit const free_first{
        [&]() noexcept { pool.deallocate_sync(first, first_step); }};
      void* const second = pool.allocate_sync(first_step);
      cucascade::utils::on_scope_exit const free_second{
        [&]() noexcept { pool.deallocate_sync(second, first_step); }};
      peak_reserved = pool.reserved_bytes();
      REQUIRE(peak_reserved >= 2 * first_step);

      require_round_trip(first, mib, stream.get(), 1);
      require_round_trip(second, mib, stream.get(), 2);
    }

    // Pin reclamation of the idle second step on current drivers so omitting the post-pre_grow
    // set_release_threshold call (which leaves the threshold at SIZE_MAX) fails here.
    auto const reserved = pool.reserved_bytes();
    CHECK(pool.used_bytes() == 0);
    CHECK(reserved >= first_step);
    CHECK(reserved < peak_reserved);
  }

  SECTION("rounded pre-grow above release_threshold survives construction then releases on sync")
  {
    if (first_step <= mib) {
      SKIP("backing step equals 1 MiB; pre-grow of 1 MiB does not round above release_threshold");
    }
    pinned_host_pool_memory_resource pool{
      test_numa_node, pool_limit, {.release_threshold = mib, .initial_pool_bytes = mib}};
    CHECK(pool.reserved_bytes() == first_step);

    // Pin reclamation on current drivers once a synchronized free runs under the lowered threshold.
    void* const ptr = pool.allocate_sync(mib);
    pool.deallocate_sync(ptr, mib);
    CHECK(pool.used_bytes() == 0);
    CHECK(pool.reserved_bytes() == 0);
  }
}

TEST_CASE("trim_to releases idle memory", "[pinned_host_pool]")
{
  auto const first_step = probe_backing_step();
  auto const limit      = std::max(pool_limit, 2 * first_step);

  SECTION("an idle pool respects a non-zero target and can trim to zero")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, limit};
    test_stream stream;

    std::size_t peak_reserved{};
    {
      void* const first = pool.allocate_sync(first_step);
      cucascade::utils::on_scope_exit const free_first{
        [&]() noexcept { pool.deallocate_sync(first, first_step); }};
      void* const second = pool.allocate_sync(first_step);
      cucascade::utils::on_scope_exit const free_second{
        [&]() noexcept { pool.deallocate_sync(second, first_step); }};
      peak_reserved = pool.reserved_bytes();
      REQUIRE(peak_reserved >= 2 * first_step);

      require_round_trip(first, mib, stream.get(), 1);
      require_round_trip(second, mib, stream.get(), 2);
    }
    REQUIRE(pool.reserved_bytes() == peak_reserved);

    // Keeping at least what is reserved releases nothing.
    pool.trim_to(peak_reserved);
    CHECK(pool.reserved_bytes() == peak_reserved);

    // Pin reclamation of the idle second step on current drivers so non-zero trim_to is verified
    // to release memory rather than passing as a no-op.
    pool.trim_to(first_step);
    auto const reserved = pool.reserved_bytes();
    CHECK(reserved >= first_step);
    CHECK(reserved < peak_reserved);

    // Pin full release when no live allocations remain and freeing streams are synchronized.
    pool.trim_to(0);
    CHECK(pool.reserved_bytes() == 0);
    CHECK(pool.used_bytes() == 0);

    void* const reused = pool.allocate_sync(mib);
    cucascade::utils::on_scope_exit const free_reused{
      [&]() noexcept { pool.deallocate_sync(reused, mib); }};
    require_round_trip(reused, mib, stream.get());
  }
  SECTION("live memory is never released")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, limit};
    void* const live = pool.allocate_sync(mib);
    void* const idle = pool.allocate_sync(first_step);
    pool.deallocate_sync(idle, first_step);
    auto const reserved = pool.reserved_bytes();
    REQUIRE(live != nullptr);
    constexpr std::uint8_t pattern = 0xA5;
    std::memset(live, pattern, mib);

    // How much goes depends on how the driver placed the two allocations; the live one must
    // survive either way.
    pool.trim_to(0);
    CHECK(pool.reserved_bytes() <= reserved);
    CHECK(pool.reserved_bytes() >= pool.used_bytes());
    CHECK(pool.used_bytes() >= mib);
    auto const* const live_data = static_cast<std::uint8_t const*>(live);
    CHECK(
      std::all_of(live_data, live_data + mib, [](std::uint8_t byte) { return byte == pattern; }));
    test_stream stream;
    require_round_trip(live, mib, stream.get());
    pool.deallocate_sync(live, mib);

    // Pin full release once the last live allocation has been freed and synchronized.
    pool.trim_to(0);
    CHECK(pool.reserved_bytes() == 0);
  }
}

namespace {

/**
 * @brief Shared state between "Destroying the last handle with a free still queued" and its host
 *        task.
 */
struct stream_gate {
  std::atomic<bool> release{false};
  std::atomic<bool> timed_out{false};
};

/// A host task that holds its stream until `stream_gate::release` is set or 10 s pass.
void CUDART_CB hold_stream(void* user_data)
{
  auto& gate          = *static_cast<stream_gate*>(user_data);
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (!gate.release.load(std::memory_order_acquire)) {
    if (std::chrono::steady_clock::now() > deadline) {
      gate.timed_out.store(true, std::memory_order_release);
      return;
    }
    std::this_thread::yield();
  }
}

}  // namespace

TEST_CASE("Destroying the last handle with a free still queued", "[pinned_host_pool]")
{
  test_stream stream;
  stream_gate gate;
  std::optional<pinned_host_pool_memory_resource> pool{std::in_place, test_numa_node, pool_limit};

  void* const ptr = pool->allocate(stream.ref(), mib, pool_alignment);
  REQUIRE(cudaLaunchHostFunc(stream.get(), hold_stream, &gate) == cudaSuccess);
  pool->deallocate(stream.ref(), ptr, mib, pool_alignment);
  pool.reset();
  gate.release.store(true, std::memory_order_release);

  CHECK(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  CHECK_FALSE(gate.timed_out.load(std::memory_order_acquire));
}

namespace {

[[nodiscard]] int visible_device_count()
{
  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  return device_count;
}

[[nodiscard]] int require_multi_device()
{
  auto const device_count = cucascade::test::cuda_device_count();
  if (device_count < 2) {
    CUCASCADE_SKIP_MISSING_HARDWARE("needs at least two GPUs, found " << device_count);
  }
  return device_count;
}

}  // namespace

TEST_CASE("Every visible device can use the pool; sync calls from another device",
          "[pinned_host_pool][.multi-device]")
{
  auto const device_count = require_multi_device();

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  for (int device = 0; device < device_count; ++device) {
    INFO("device " << device);
    REQUIRE(cudaSetDevice(device) == cudaSuccess);
    test_stream stream;
    void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
    auto const fill = static_cast<std::uint8_t>(device + 1);
    REQUIRE(cudaMemsetAsync(ptr, fill, mib, stream.get()) == cudaSuccess);
    stream.sync();
    auto const* const data = static_cast<std::uint8_t const*>(ptr);
    CHECK(std::all_of(data, data + mib, [fill](std::uint8_t b) { return b == fill; }));
    pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
    stream.sync();
  }
  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  CUcontext const device_0_context = current_context();
  REQUIRE(device_0_context != nullptr);

  struct sync_call_state {
    std::exception_ptr failure;
    CUcontext before{};
    CUcontext after_allocate{};
    CUcontext after_deallocate{};
    int device_after_allocate{-1};
    int device_after_deallocate{-1};
    bool intact{false};
  } state;
  std::thread{[&] {
    try {
      require_success(cudaSetDevice(1), "cudaSetDevice");
      require_success(cudaFree(nullptr), "cudaFree");
      state.before         = current_context();
      void* const ptr      = pool.allocate_sync(mib);
      state.after_allocate = current_context();
      require_success(cudaGetDevice(&state.device_after_allocate), "cudaGetDevice");
      state.intact = host_fill_and_check(ptr, mib);
      pool.deallocate_sync(ptr, mib);
      state.after_deallocate = current_context();
      require_success(cudaGetDevice(&state.device_after_deallocate), "cudaGetDevice");
    } catch (...) {
      state.failure = std::current_exception();
    }
  }}.join();
  if (state.failure) { std::rethrow_exception(state.failure); }
  REQUIRE(state.before != nullptr);
  REQUIRE(state.before != device_0_context);
  CHECK(state.after_allocate == state.before);
  CHECK(state.device_after_allocate == 1);
  CHECK(state.after_deallocate == state.before);
  CHECK(state.device_after_deallocate == 1);
  CHECK(state.intact);
  CHECK(pool.used_bytes() == 0);
}

namespace {

/**
 * @brief Returns whether the primary context of visible device @p device is active in this process.
 */
[[nodiscard]] bool primary_context_active(int device)
{
  static auto const get_device = driver_function<PFN_cuDeviceGet_v2000>("cuDeviceGet");
  static auto const get_state =
    driver_function<PFN_cuDevicePrimaryCtxGetState_v7000>("cuDevicePrimaryCtxGetState");
  CUdevice handle{};
  if (get_device(&handle, device) != CUDA_SUCCESS) {
    throw std::runtime_error{"cuDeviceGet failed"};
  }
  unsigned int flags{};
  int active{};
  if (get_state(handle, &flags, &active) != CUDA_SUCCESS) {
    throw std::runtime_error{"cuDevicePrimaryCtxGetState failed"};
  }
  return active != 0;
}

}  // namespace

// Guards against the constructor's per-device access grants (`cudaMemPoolSetAccess`) creating a
// primary context, which costs device memory, on every visible GPU. The test runs in a child
// process so earlier test cases cannot have used the other devices.
TEST_CASE("The pool does not create primary contexts on unused devices",
          "[pinned_host_pool][.multi-device]")
{
  using namespace std::chrono_literals;
  auto const device_count = require_multi_device();
  if (cucascade::test::run_in_child("CUCASCADE_PINNED_HOST_POOL_PRIMARY_CONTEXT_CHILD", 60s)) {
    return;
  }

  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    test_stream stream;
    void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
    REQUIRE(cudaMemsetAsync(ptr, 0x5A, mib, stream.get()) == cudaSuccess);
    pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
    stream.sync();
    void* const sync_ptr = pool.allocate_sync(mib);
    pool.deallocate_sync(sync_ptr, mib);
  }

  CHECK(primary_context_active(0));
  for (int device = 1; device < device_count; ++device) {
    INFO("device " << device);
    CHECK_FALSE(primary_context_active(device));
  }
}

TEST_CASE("Live allocations have distinct pointers", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  struct allocation {
    std::uint8_t* ptr;
    std::size_t bytes;
  };
  std::vector<allocation> live;
  for (std::size_t i = 0; i < 16; ++i) {
    std::size_t const bytes = (i % 4 == 0) ? (i + 1) * 64 * 1024 : 1 + i * 777;
    live.push_back(
      {static_cast<std::uint8_t*>(pool.allocate(stream.ref(), bytes, pool_alignment)), bytes});
  }
  stream.sync();

  for (std::size_t i = 0; i < live.size(); ++i) {
    for (std::size_t j = i + 1; j < live.size(); ++j) {
      INFO("allocations " << i << " and " << j);
      bool const disjoint =
        live[i].ptr + live[i].bytes <= live[j].ptr || live[j].ptr + live[j].bytes <= live[i].ptr;
      CHECK(disjoint);
    }
  }
  for (std::size_t i = 0; i < live.size(); ++i) {
    require_round_trip(live[i].ptr, live[i].bytes, stream.get(), static_cast<std::uint8_t>(i));
  }
  for (auto const& a : live) {
    pool.deallocate(stream.ref(), a.ptr, a.bytes, pool_alignment);
  }
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

namespace {

constexpr std::size_t oom_step = 8 * mib;

/**
 * @brief Allocates @c oom_step bytes at a time on @p stream until the pool throws.
 *
 * Requires the throw to be @c rmm::out_of_memory and to come within @c pool_limit / @c oom_step + 1
 * tries. Returns the allocations that succeeded. The caller frees them.
 */
[[nodiscard]] std::vector<void*> fill_until_out_of_memory(pinned_host_pool_memory_resource& pool,
                                                          cuda::stream_ref stream)
{
  std::vector<void*> live;
  constexpr std::size_t max_tries = pool_limit / oom_step + 1;
  bool threw                      = false;
  for (std::size_t i = 0; i < max_tries && !threw; ++i) {
    try {
      live.push_back(pool.allocate(stream, oom_step, pool_alignment));
    } catch (rmm::out_of_memory const&) {
      threw = true;
    }
  }
  CHECK(threw);
  // The limit counts every live allocation, so exactly the steps that fit succeed.
  CHECK(live.size() == pool_limit / oom_step);
  return live;
}

/**
 * @brief Round-trips data through each allocation from @c fill_until_out_of_memory, then frees it.
 */
void round_trip_and_free(pinned_host_pool_memory_resource& pool,
                         std::vector<void*> const& live,
                         test_stream const& stream)
{
  stream.sync();
  for (std::size_t i = 0; i < live.size(); ++i) {
    require_round_trip(live[i], oom_step, stream.get(), static_cast<std::uint8_t>(i));
    pool.deallocate(stream.ref(), live[i], oom_step, pool_alignment);
  }
}

}  // namespace

TEST_CASE("Exceeding the limit throws rmm::out_of_memory", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  SECTION("many requests that together exceed the limit")
  {
    round_trip_and_free(pool, fill_until_out_of_memory(pool, stream.ref()), stream);
  }
  SECTION("one stream-ordered request above the limit")
  {
    CHECK_THROWS_AS(pool.allocate(stream.ref(), pool_limit + 1, pool_alignment),
                    rmm::out_of_memory);
  }
  SECTION("one synchronous request above the limit")
  {
    CHECK_THROWS_AS(pool.allocate_sync(pool_limit + 1), rmm::out_of_memory);
  }
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("One request above a limit that is not a growth-step multiple throws",
          "[pinned_host_pool]")
{
  // The driver grows the pool in steps (32 MiB has been seen), so a limit between two steps cannot
  // be enforced by the driver alone.
  constexpr std::size_t limit = 40 * mib;
  pinned_host_pool_memory_resource pool{test_numa_node, limit};
  test_stream stream;

  CHECK_THROWS_AS(pool.allocate(stream.ref(), limit + 1, pool_alignment), rmm::out_of_memory);
  CHECK_THROWS_AS(pool.allocate_sync(limit + 1), rmm::out_of_memory);
  stream.sync();
  CHECK(pool.used_bytes() == 0);
  CHECK(pool.reserved_bytes() == 0);
}

TEST_CASE("Live allocations together never exceed the limit", "[pinned_host_pool]")
{
  // With a 40 MiB limit the driver alone has been seen to allow two live 24 MiB allocations.
  constexpr std::size_t limit = 40 * mib;
  pinned_host_pool_memory_resource pool{test_numa_node, limit};
  test_stream stream;
  static_assert(noexcept(pool.allocated_bytes()));

  void* const first = pool.allocate(stream.ref(), 24 * mib, pool_alignment);
  CHECK(pool.allocated_bytes() == 24 * mib);
  CHECK_THROWS_AS(pool.allocate(stream.ref(), 24 * mib, pool_alignment), rmm::out_of_memory);
  CHECK_THROWS_AS(pool.allocate_sync(24 * mib), rmm::out_of_memory);
  CHECK(pool.allocated_bytes() == 24 * mib);

  void* const second = pool.allocate(stream.ref(), 8 * mib, pool_alignment);
  void* const third  = pool.allocate_sync(8 * mib);
  CHECK(pool.allocated_bytes() == limit);
  CHECK_THROWS_AS(pool.allocate(stream.ref(), 1, pool_alignment), rmm::out_of_memory);

  // A submitted free drops allocated_bytes() at once and is reused in stream order on `stream`.
  pool.deallocate(stream.ref(), second, 8 * mib, pool_alignment);
  CHECK(pool.allocated_bytes() == 32 * mib);
  void* const fourth = pool.allocate(stream.ref(), 8 * mib, pool_alignment);
  CHECK(pool.allocated_bytes() == limit);
  stream.sync();
  require_round_trip(fourth, 8 * mib, stream.get());

  pool.deallocate(stream.ref(), fourth, 8 * mib, pool_alignment);
  pool.deallocate(stream.ref(), first, 24 * mib, pool_alignment);
  stream.sync();
  pool.deallocate_sync(third, 8 * mib);
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

#ifdef NDEBUG
namespace {

/**
 * @brief Installs a temporary log sink for the lifetime of a test and restores the previous sink on
 *        exit.
 */
class scoped_log_capture {
 public:
  scoped_log_capture()
    : _previous_sink{cucascade::log::get_current_sink()},
      _previous_level{cucascade::log::get_min_level()}
  {
    cucascade::log::set_sink(cucascade::log::make_sink([this](cucascade::log::record const& rec) {
                               std::scoped_lock const lock{_mutex};
                               _records.emplace_back(rec.lvl, std::string{rec.message});
                             }),
                             cucascade::log::level::error);
  }

  ~scoped_log_capture()
  {
    try {
      cucascade::log::set_sink(_previous_sink, _previous_level);
    } catch (...) {
      (void)cucascade::log::clear_sink();
    }
  }

  scoped_log_capture(scoped_log_capture const&)            = delete;
  scoped_log_capture& operator=(scoped_log_capture const&) = delete;

  [[nodiscard]] std::vector<std::pair<cucascade::log::level, std::string>> records() const
  {
    std::scoped_lock const lock{_mutex};
    return _records;
  }

 private:
  mutable std::mutex _mutex;
  std::vector<std::pair<cucascade::log::level, std::string>> _records;
  std::shared_ptr<cucascade::log::sink> _previous_sink;
  cucascade::log::level _previous_level;
};

}  // namespace

// Debug builds assert inside `CUCASCADE_ASSERT_CUDA_SUCCESS` on a failed free; release builds log
// an error and keep the still-live bytes counted so later allocations cannot exceed the limit.
TEST_CASE("Failed free keeps bytes counted and logs an error", "[pinned_host_pool]")
{
  constexpr std::size_t limit = 40 * mib;
  constexpr std::size_t block = 24 * mib;
  pinned_host_pool_memory_resource pool{test_numa_node, limit};
  scoped_log_capture capture;

  void* const ptr = pool.allocate_sync(block);
  REQUIRE(pool.allocated_bytes() == block);

  // Put `bad_stream` into an invalidated capture state so `cudaFreeAsync` fails without freeing.
  test_stream bad_stream;
  REQUIRE(cudaStreamBeginCapture(bad_stream.get(), cudaStreamCaptureModeRelaxed) == cudaSuccess);
  REQUIRE(cudaStreamSynchronize(bad_stream.get()) == cudaErrorStreamCaptureUnsupported);
  (void)cudaGetLastError();

  pool.deallocate(bad_stream.ref(), ptr, block, pool_alignment);

  CHECK(cudaGetLastError() == cudaSuccess);
  CHECK(pool.allocated_bytes() == block);
  CHECK(pool.used_bytes() >= block);
  // With 24 MiB still live under a 40 MiB limit, another 24 MiB request must still be rejected.
  CHECK_THROWS_AS(pool.allocate_sync(block), rmm::out_of_memory);

  auto const logged = capture.records();
  REQUIRE(logged.size() == 1);
  CHECK(logged.front().first == cucascade::log::level::error);
  CHECK_THAT(logged.front().second,
             Catch::Matchers::ContainsSubstring("cudaErrorStreamCaptureInvalidated"));

  cudaGraph_t abandoned{};
  (void)cudaStreamEndCapture(bad_stream.get(), &abandoned);
  (void)cudaGetLastError();

  pool.deallocate_sync(ptr, block);
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}
#endif

TEST_CASE("OOM is not sticky", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  auto const live = fill_until_out_of_memory(pool, stream.ref());
  REQUIRE(!live.empty());
  round_trip_and_free(pool, live, stream);
  stream.sync();

  constexpr std::size_t bytes = 32 * mib;
  void* const ptr             = pool.allocate(stream.ref(), bytes, pool_alignment);
  stream.sync();
  require_round_trip(ptr, bytes, stream.get());
  pool.deallocate(stream.ref(), ptr, bytes, pool_alignment);
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Counters move as documented", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;

  static_assert(noexcept(pool.max_pool_bytes()));
  CHECK(pool.max_pool_bytes() == pool_limit);
  CHECK(pool.used_bytes() == 0);

  constexpr std::size_t bytes = 16 * mib;
  void* const ptr             = pool.allocate(stream.ref(), bytes, pool_alignment);
  stream.sync();
  CHECK(pool.used_bytes() >= bytes);
  CHECK(pool.used_bytes() <= pool.reserved_bytes());
  require_round_trip(ptr, bytes, stream.get());

  pool.deallocate(stream.ref(), ptr, bytes, pool_alignment);
  stream.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Free on one stream, reallocate on another", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream first;
  test_stream second;
  constexpr std::size_t bytes = 4 * mib;

  void* const a = pool.allocate(first.ref(), bytes, pool_alignment);
  first.sync();
  require_round_trip(a, bytes, first.get(), 1);
  pool.deallocate(first.ref(), a, bytes, pool_alignment);

  void* const b = pool.allocate(second.ref(), bytes, pool_alignment);
  second.sync();
  require_round_trip(b, bytes, second.get(), 2);
  pool.deallocate(second.ref(), b, bytes, pool_alignment);
  first.sync();
  second.sync();
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Ordered cross-stream allocate, use and free", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream allocating;
  test_stream using_stream;
  test_stream freeing;
  test_event allocated;
  test_event used;
  constexpr std::size_t bytes = 2 * mib;

  device_buffer device{bytes};

  // Only the events order the three streams; the host waits once, at the end.
  void* const ptr = pool.allocate(allocating.ref(), bytes, pool_alignment);
  REQUIRE(cudaEventRecord(allocated.get(), allocating.get()) == cudaSuccess);
  REQUIRE(cudaStreamWaitEvent(using_stream.get(), allocated.get(), 0) == cudaSuccess);
  REQUIRE(cudaMemsetAsync(ptr, 0x3C, bytes, using_stream.get()) == cudaSuccess);
  REQUIRE(cudaMemcpyAsync(device.get(), ptr, bytes, cudaMemcpyDefault, using_stream.get()) ==
          cudaSuccess);
  REQUIRE(cudaEventRecord(used.get(), using_stream.get()) == cudaSuccess);
  REQUIRE(cudaStreamWaitEvent(freeing.get(), used.get(), 0) == cudaSuccess);
  pool.deallocate(freeing.ref(), ptr, bytes, pool_alignment);
  freeing.sync();

  std::vector<std::uint8_t> copied(bytes);
  REQUIRE(cudaMemcpy(copied.data(), device.get(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::all_of(copied.begin(), copied.end(), [](std::uint8_t b) { return b == 0x3C; }));
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("allocate_sync memory is host-usable immediately", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  constexpr std::size_t bytes = 3 * mib;

  auto* const ptr = static_cast<std::uint8_t*>(pool.allocate_sync(bytes));
  REQUIRE(ptr != nullptr);
  CHECK(reinterpret_cast<std::uintptr_t>(ptr) % pool_alignment == 0);
  std::memset(ptr, 0xA5, bytes);
  CHECK(std::all_of(ptr, ptr + bytes, [](std::uint8_t v) { return v == 0xA5; }));

  test_stream stream;
  require_round_trip(ptr, bytes, stream.get());
  pool.deallocate_sync(ptr, bytes);
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Mixed sync and stream-ordered pairs", "[pinned_host_pool]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;
  constexpr std::size_t bytes = mib;

  SECTION("allocate on a stream, then deallocate_sync")
  {
    void* const ptr = pool.allocate(stream.ref(), bytes, pool_alignment);
    stream.sync();
    require_round_trip(ptr, bytes, stream.get());
    pool.deallocate_sync(ptr, bytes);
  }
  SECTION("allocate_sync, then deallocate on a stream")
  {
    void* const ptr = pool.allocate_sync(bytes);
    require_round_trip(ptr, bytes, stream.get());
    pool.deallocate(stream.ref(), ptr, bytes, pool_alignment);
    stream.sync();
  }
  CHECK(pool.used_bytes() == 0);
}

namespace {

/**
 * @brief Checks that all allocations registered before use have disjoint address ranges.
 */
class live_range_tracker {
 public:
  explicit live_range_tracker(std::size_t max_live) { _ranges.reserve(max_live); }

  void insert(void const* ptr, std::size_t bytes)
  {
    auto const begin = reinterpret_cast<std::uintptr_t>(ptr);
    auto const end   = begin + bytes;
    std::scoped_lock const lock{_mutex};
    if (std::any_of(_ranges.begin(), _ranges.end(), [begin, end](auto const& range) {
          return begin < range.end && range.begin < end;
        })) {
      // The rejected pointer could alias a live allocation. Defer reclamation to process exit.
      throw std::runtime_error{"live pool allocations overlap"};
    }
    _ranges.push_back({begin, end});
  }

  /**
   * @brief Erase after the last use and before queuing the free. CUDA can return the address to
   *        another caller before deallocate returns.
   */
  void erase(void const* ptr) noexcept
  {
    auto const begin = reinterpret_cast<std::uintptr_t>(ptr);
    std::scoped_lock const lock{_mutex};
    std::erase_if(_ranges, [begin](auto const& range) { return range.begin == begin; });
  }

 private:
  struct address_range {
    std::uintptr_t begin;
    std::uintptr_t end;
  };
  std::mutex _mutex;
  std::vector<address_range> _ranges;
};

/**
 * @brief Owns one allocation from a pool that holds the test pattern for a seed.
 *
 * The allocation is made and freed on the same stream.
 */
class patterned_allocation {
 public:
  patterned_allocation(pinned_host_pool_memory_resource& pool,
                       live_range_tracker& ranges,
                       cudaStream_t stream,
                       std::size_t bytes,
                       std::uint8_t seed)
    : _pool{&pool},
      _ranges{&ranges},
      _stream{stream},
      _bytes{bytes},
      _seed{seed},
      _ptr{pool.allocate(cuda::stream_ref{stream}, bytes, pool_alignment)}
  {
    _ranges->insert(_ptr, _bytes);
  }
  ~patterned_allocation()
  {
    if (_ptr != nullptr) {
      _ranges->erase(_ptr);
      _pool->deallocate(cuda::stream_ref{_stream}, _ptr, _bytes, pool_alignment);
    }
  }
  patterned_allocation(patterned_allocation const&)            = delete;
  patterned_allocation& operator=(patterned_allocation const&) = delete;

  /**
   * @brief Writes the pattern and checks it through a trip to @p device_scratch and back.
   *
   * Waits for the allocation to become usable on its stream first. @p device_scratch must hold the
   * allocation's size.
   */
  void round_trip_pattern(void* device_scratch)
  {
    try {
      wait_for_stream(_stream);
      round_trip(_ptr, _bytes, device_scratch, _stream, _seed);
    } catch (wait_timeout_error const&) {
      // Work on `_stream` may still be reading or writing `_ptr`; keep its range registered and
      // defer reclamation to process exit.
      abandon();
      throw;
    }
  }

  /**
   * @brief Throws @c std::runtime_error unless the allocation still holds the pattern.
   */
  void require_intact() const { require_pattern(_ptr, _bytes, _seed); }

  [[nodiscard]] std::size_t bytes() const noexcept { return _bytes; }

  /**
   * @brief Drops ownership without erasing from @p ranges or freeing, deferring reclamation to
   *        process exit.
   */
  void abandon() noexcept { _ptr = nullptr; }

 private:
  pinned_host_pool_memory_resource* _pool;
  live_range_tracker* _ranges;
  cudaStream_t _stream;
  std::size_t _bytes;
  std::uint8_t _seed;
  void* _ptr;
};

/**
 * @brief Checks that @p slot, if engaged, still holds its pattern and frees it.
 */
void verify_and_free(std::optional<patterned_allocation>& slot)
{
  if (slot) {
    slot->require_intact();
    slot.reset();
  }
}

/**
 * @brief Coordinates a fixed-size team of worker threads with a start gate and single-use
 *        rendezvous phases.
 *
 * The start gate and each rendezvous are bounded by @c wait_timeout and release
 * waiting threads if thread creation fails or a worker reports an exception.
 */
class worker_team {
 public:
  /** @brief Single-use counter for one `rendezvous` barrier across the team */
  struct phase {
    std::atomic<std::size_t> arrived{0};
  };

  explicit worker_team(std::size_t thread_count, bool log_first_failure = true)
    : _thread_count{thread_count}, _log_first_failure{log_first_failure}
  {
  }

  void abort() noexcept { _aborted.store(true, std::memory_order_release); }

  [[nodiscard]] bool aborted() const noexcept { return _aborted.load(std::memory_order_acquire); }

  [[nodiscard]] bool timed_out() const noexcept
  {
    return _timed_out.load(std::memory_order_acquire);
  }

  /**
   * @brief Runs @p work, signaling team abort before caller-owned CUDA objects unwind and calling
   *        @p abandon_resources whenever any worker in the team timed out.
   */
  template <typename AbandonFn, typename WorkFn>
    requires std::is_nothrow_invocable_v<AbandonFn&>
  void guard(AbandonFn abandon_resources, WorkFn&& work)
  {
    try {
      work();
    } catch (wait_timeout_error const&) {
      report_failure(true);
      abandon_resources();
      throw;
    } catch (...) {
      report_failure(false);
      if (timed_out()) { abandon_resources(); }
      throw;
    }
    if (timed_out()) { abandon_resources(); }
  }

  template <typename Body>
  void run(Body const& body)
  {
    {
      std::vector<std::jthread> workers;
      workers.reserve(_thread_count);
      // Destroyed before `workers`, so every waiting thread is released before join.
      auto const release_all = cucascade::utils::on_scope_exit([this, &workers]() noexcept {
        if (workers.size() < _thread_count) { abort(); }
        _gate_open.store(true, std::memory_order_release);
      });
      for (std::size_t worker = 0; worker < _thread_count; ++worker) {
        workers.emplace_back([this, &body, worker] {
          try {
            wait_until(
              [this] {
                return _gate_open.load(std::memory_order_acquire) ||
                       _aborted.load(std::memory_order_acquire);
              },
              "waiting at the start gate",
              barrier_yielding_polls);
            if (_aborted.load(std::memory_order_acquire)) { return; }
            body(worker);
          } catch (wait_timeout_error const&) {
            report_failure(true);
          } catch (...) {
            report_failure(false);
          }
        });
      }
    }
    if (_first_failure) { std::rethrow_exception(_first_failure); }
  }

  /** Waits for every worker at @p stage. Returns false on team abort. */
  [[nodiscard]] bool rendezvous(phase& stage, char const* what) const
  {
    if (stage.arrived.fetch_add(1, std::memory_order_acq_rel) >= _thread_count) {
      throw std::logic_error{"worker_team::phase reused"};
    }
    wait_until(
      [this, &stage] {
        return stage.arrived.load(std::memory_order_acquire) == _thread_count ||
               _aborted.load(std::memory_order_acquire);
      },
      what,
      barrier_yielding_polls);
    return !_aborted.load(std::memory_order_acquire);
  }

 private:
  // CUDA stream and device-buffer setup before a rendezvous can stagger arrivals across >100 us;
  // stay in `yield()` longer so workers release together instead of across 50 us timer sleeps.
  static constexpr int barrier_yielding_polls = 65'536;

  // Called from catch handlers before releasing CUDA resources.
  void report_failure(bool timeout) noexcept
  {
    if (timeout) { _timed_out.store(true, std::memory_order_release); }
    record_failure(std::current_exception());
    abort();
  }

  void record_failure(std::exception_ptr failure) noexcept
  {
    // Only the first failing thread records its exception; joining publishes it. Print it to
    // stderr immediately as well in case another worker blocks in CUDA cleanup until CTest's
    // watchdog kills the process.
    if (!_failed.exchange(true, std::memory_order_relaxed)) {
      if (_log_first_failure) {
        try {
          std::rethrow_exception(failure);
        } catch (std::exception const& e) {
          (void)std::fprintf(stderr, "worker_team first failure: %s\n", e.what());
        } catch (...) {
          (void)std::fprintf(stderr, "worker_team first failure: unknown exception\n");
        }
        (void)std::fflush(stderr);
      }
      _first_failure = std::move(failure);
    }
  }

  std::size_t _thread_count;
  bool _log_first_failure;
  std::atomic<bool> _gate_open{false};
  std::atomic<bool> _aborted{false};
  std::atomic<bool> _timed_out{false};
  std::atomic<bool> _failed{false};
  std::exception_ptr _first_failure;
};

}  // namespace

TEST_CASE("Worker team opens rendezvous before unwinding and abandons on timeout",
          "[pinned_host_pool]")
{
  constexpr std::size_t thread_count = 4;

  SECTION("timeout signals abort and abandons resources on every worker before destructors run")
  {
    worker_team team{thread_count, false};
    worker_team::phase entered;
    worker_team::phase peer_barrier;
    std::array<bool, thread_count> abandoned{};
    std::atomic<bool> aborted_before_raii_dtor{false};

    auto const start = std::chrono::steady_clock::now();
    CHECK_THROWS_AS(team.run([&](std::size_t worker) {
      auto const raii_dtor = cucascade::utils::on_scope_exit([&]() noexcept {
        if (worker == 0) {
          aborted_before_raii_dtor.store(team.aborted() && abandoned[0], std::memory_order_relaxed);
        }
      });
      team.guard([&]() noexcept { abandoned[worker] = true; },
                 [&] {
                   if (!team.rendezvous(entered, "entering timeout test")) { return; }
                   if (worker == 0) { throw wait_timeout_error{"simulated stream timeout"}; }
                   (void)team.rendezvous(peer_barrier, "waiting at peer barrier");
                 });
    }),
                    wait_timeout_error);

    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{5});
    CHECK(aborted_before_raii_dtor.load(std::memory_order_relaxed));
    CHECK(std::all_of(abandoned.begin(), abandoned.end(), [](bool v) { return v; }));
  }

  SECTION("non-timeout exception signals abort before destructors run without abandoning")
  {
    worker_team team{thread_count, false};
    worker_team::phase entered;
    worker_team::phase peer_barrier;
    std::array<bool, thread_count> abandoned{};
    std::atomic<bool> aborted_before_raii_dtor{false};

    CHECK_THROWS_AS(team.run([&](std::size_t worker) {
      auto const raii_dtor = cucascade::utils::on_scope_exit([&]() noexcept {
        if (worker == 0) {
          aborted_before_raii_dtor.store(team.aborted() && !team.timed_out(),
                                         std::memory_order_relaxed);
        }
      });
      team.guard([&]() noexcept { abandoned[worker] = true; },
                 [&] {
                   if (!team.rendezvous(entered, "entering failure test")) { return; }
                   if (worker == 0) { throw std::runtime_error{"simulated failure"}; }
                   (void)team.rendezvous(peer_barrier, "waiting at peer barrier");
                 });
    }),
                    std::runtime_error);

    CHECK(aborted_before_raii_dtor.load(std::memory_order_relaxed));
    CHECK(std::none_of(abandoned.begin(), abandoned.end(), [](bool v) { return v; }));
  }
}

TEST_CASE("Concurrent mixed-size allocations on per-thread and shared streams",
          "[pinned_host_pool][pinned_host_pool_concurrency]")
{
  constexpr std::size_t thread_count = 8;
  constexpr std::size_t iterations   = 200;
  constexpr std::size_t slot_count   = 4;
  constexpr std::size_t max_bytes    = 512 * 1024;
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream shared;
  live_range_tracker ranges{thread_count * (slot_count + 1)};
  worker_team team{thread_count};
  auto const abandon_shared_on_timeout = cucascade::utils::on_scope_exit([&]() noexcept {
    if (team.timed_out()) { shared.abandon(); }
  });

  team.run([&](std::size_t worker) {
    auto handle = pool;
    test_stream own;
    device_buffer device{max_bytes};
    // Keep allocations live across iterations to exercise overlap checks during allocation churn.
    // Declared after `own` so they are freed before it is destroyed.
    std::array<std::optional<patterned_allocation>, slot_count> live;
    std::size_t worker_live_bytes = 0;

    auto const check_allocated_bounds = [&] {
      std::size_t const allocated = handle.allocated_bytes();
      if (allocated < worker_live_bytes || allocated > handle.max_pool_bytes()) {
        throw std::runtime_error{"allocated_bytes() (" + std::to_string(allocated) + ") outside [" +
                                 std::to_string(worker_live_bytes) + ", " +
                                 std::to_string(handle.max_pool_bytes()) + "]"};
      }
    };

    team.guard(
      [&]() noexcept {
        for (auto& slot : live) {
          if (slot) { slot->abandon(); }
        }
        device.abandon();
        own.abandon();
      },
      [&] {
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
          if (team.aborted()) { return; }
          std::size_t const bytes = 1 + (iteration * 7919 + worker * 997) % max_bytes;
          auto const seed =
            static_cast<std::uint8_t>((worker * std::size_t{31} + iteration) & std::size_t{0xFF});
          if (iteration % 4 == 3) {
            // The sync calls share the pool's private stream with every other thread.
            void* ptr = handle.allocate_sync(bytes);
            ranges.insert(ptr, bytes);
            worker_live_bytes += bytes;
            bool round_trip_complete = false;
            auto const freed         = cucascade::utils::on_scope_exit([&]() noexcept {
              worker_live_bytes -= bytes;
              if (ptr == nullptr) { return; }
              ranges.erase(ptr);
              if (round_trip_complete && !team.timed_out()) {
                handle.deallocate_sync(ptr, bytes);
              } else if (!team.timed_out()) {
                // A failed event record can leave a copy pending on `own`.
                handle.deallocate(own.ref(), ptr, bytes, pool_alignment);
              }
            });
            check_allocated_bounds();
            try {
              round_trip(ptr, bytes, device.get(), own.get(), seed);
              round_trip_complete = true;
            } catch (wait_timeout_error const&) {
              // Copy is still pending on `own`; keep the range registered and defer reclamation.
              ptr = nullptr;
              throw;
            }
            check_allocated_bounds();
            continue;
          }
          auto& slot = live[iteration % slot_count];
          if (slot) {
            worker_live_bytes -= slot->bytes();
            verify_and_free(slot);
          }
          cudaStream_t const stream = (iteration + worker) % 2 == 0 ? own.get() : shared.get();
          slot.emplace(handle, ranges, stream, bytes, seed);
          worker_live_bytes += bytes;
          check_allocated_bounds();
          slot->round_trip_pattern(device.get());
          // Exercise `trim_to` and the counters while other threads queue allocations and frees.
          if ((iteration + worker) % 16 == 0) {
            handle.trim_to((iteration % 32 == 0) ? 0 : 16 * mib);
          }
          (void)handle.used_bytes();
          (void)handle.reserved_bytes();
          check_allocated_bounds();
        }
        for (auto& slot : live) {
          if (slot) {
            worker_live_bytes -= slot->bytes();
            verify_and_free(slot);
            check_allocated_bounds();
          }
        }
        wait_for_stream(own.get());
      });
  });

  team.guard([&]() noexcept { shared.abandon(); }, [&] { wait_for_stream(shared.get()); });
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Concurrent allocations contend cleanly at max_pool_bytes",
          "[pinned_host_pool][pinned_host_pool_concurrency][stress]")
{
  constexpr std::size_t limit        = 16 * mib;
  constexpr std::size_t slice        = 4 * mib;
  constexpr std::size_t thread_count = 8;
  constexpr std::size_t iterations   = 80;

  pinned_host_pool_memory_resource pool{test_numa_node, limit};
  std::atomic<std::size_t> oom_count{0};
  worker_team team{thread_count};
  worker_team::phase burst_done;

  team.run([&](std::size_t worker) {
    auto handle = pool;
    test_stream stream;

    // Keep the fallback free outside guard so the timeout is published before cleanup.
    void* held           = nullptr;
    auto const free_held = cucascade::utils::on_scope_exit([&]() noexcept {
      if (held != nullptr && !team.timed_out()) { handle.deallocate_sync(held, slice); }
    });

    team.guard(
      [&]() noexcept { stream.abandon(); },
      [&] {
        // Phase 1: all 8 threads request 4 MiB simultaneously against a 16 MiB limit, so 4 succeed
        // and 4 observe rmm::out_of_memory before anyone frees.
        try {
          held = handle.allocate_sync(slice);
        } catch (rmm::out_of_memory const&) {
          oom_count.fetch_add(1, std::memory_order_relaxed);
        }
        if (handle.allocated_bytes() > limit) {
          throw std::runtime_error{"allocated_bytes() exceeded max_pool_bytes() in burst"};
        }
        if (!team.rendezvous(burst_done, "waiting for burst allocations")) { return; }
        if (held != nullptr) {
          bool const ok = host_fill_and_check(held, 4096);
          if (!ok) { throw std::runtime_error{"burst allocation corrupted"}; }
          handle.deallocate_sync(std::exchange(held, nullptr), slice);
        }

        // Phase 2: free-running mixed sync/async churn at the byte limit.
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
          if (team.aborted()) { return; }
          bool const synchronous = (iteration + worker) % 2 == 0;
          std::uint8_t* ptr      = nullptr;
          try {
            ptr = static_cast<std::uint8_t*>(
              synchronous ? handle.allocate_sync(slice)
                          : handle.allocate(stream.ref(), slice, pool_alignment));
          } catch (rmm::out_of_memory const&) {
            oom_count.fetch_add(1, std::memory_order_relaxed);
            continue;
          }

          auto const free_ptr = cucascade::utils::on_scope_exit([&]() noexcept {
            if (ptr == nullptr || team.timed_out()) { return; }
            if (synchronous) {
              handle.deallocate_sync(ptr, slice);
            } else {
              handle.deallocate(stream.ref(), ptr, slice, pool_alignment);
            }
          });

          if (handle.allocated_bytes() > limit) {
            throw std::runtime_error{"allocated_bytes() exceeded max_pool_bytes()"};
          }
          if (!synchronous) {
            try {
              wait_for_stream(stream.get());
            } catch (wait_timeout_error const&) {
              // Allocation is still pending on `stream`; defer reclamation to process exit.
              ptr = nullptr;
              throw;
            }
          }
          auto const pattern = static_cast<std::uint8_t>((iteration + worker) & std::size_t{0xFF});
          std::memset(ptr, pattern, 4096);
          bool const intact = std::all_of(
            ptr, ptr + 4096, [pattern](std::uint8_t value) { return value == pattern; });
          if (synchronous) {
            handle.deallocate_sync(std::exchange(ptr, nullptr), slice);
          } else {
            handle.deallocate(stream.ref(), std::exchange(ptr, nullptr), slice, pool_alignment);
            wait_for_stream(stream.get());
          }
          if (!intact) { throw std::runtime_error{"concurrent limit churn corrupted data"}; }
        }
        wait_for_stream(stream.get());
      });
  });

  CHECK(oom_count.load(std::memory_order_relaxed) >= thread_count - (limit / slice));
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

namespace {

/// Makes `device` the calling thread's current device for the guard's lifetime.
class current_device_guard {
 public:
  explicit current_device_guard(int device)
  {
    REQUIRE(cudaGetDevice(&_previous) == cudaSuccess);
    REQUIRE(cudaSetDevice(device) == cudaSuccess);
  }
  ~current_device_guard() { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaSetDevice(_previous)); }
  current_device_guard(current_device_guard const&)            = delete;
  current_device_guard& operator=(current_device_guard const&) = delete;

 private:
  int _previous{};
};

[[nodiscard]] pinned_host_pool_memory_resource make_pool_for(std::vector<int> devices)
{
  return pinned_host_pool_memory_resource{
    test_numa_node, pool_limit, pinned_host_pool_options{.accessing_devices = std::move(devices)}};
}

[[nodiscard]] std::vector<int> resolved_devices(pinned_host_pool_memory_resource const& pool)
{
  auto const devices = pool.accessing_devices();
  return {devices.begin(), devices.end()};
}

/// Bounds CUDA waits in the child and avoids reserving device memory for a second test GPU pool.
[[nodiscard]] bool run_in_child_without_gpu_pool(char const* marker)
{
  using namespace std::chrono_literals;
  return cucascade::test::run_in_child(marker, 60s, {{"CUCASCADE_TEST_GPU_POOL_BYTES", "0"}});
}

/// On `device`, the host writes a position-dependent pattern into pool memory, a kernel adds one
/// to every byte, and the host checks the result.
void require_kernel_access(pinned_host_pool_memory_resource& pool, int device)
{
  INFO("device " << device);
  current_device_guard const guard{device};
  test_stream stream;
  sync_allocation const allocation{pool, mib};
  auto const data    = allocation.bytes();
  auto const pattern = [](std::size_t i) { return static_cast<std::uint8_t>(i * 7u); };
  for (std::size_t i = 0; i < data.size(); ++i) {
    data[i] = pattern(i);
  }
  REQUIRE(increment_bytes(data.data(), data.size(), stream.get()) == cudaSuccess);
  stream.sync();
  CHECK(std::ranges::all_of(std::views::iota(std::size_t{0}, data.size()), [&](std::size_t i) {
    return data[i] == static_cast<std::uint8_t>(pattern(i) + 1u);
  }));
}

}  // namespace

TEST_CASE("accessing_devices defaults to every visible GPU", "[pinned_host_pool]")
{
  auto const device_count = visible_device_count();
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  std::vector<int> expected(static_cast<std::size_t>(device_count));
  std::iota(expected.begin(), expected.end(), 0);
  CHECK(resolved_devices(pool) == expected);
  for (int device = 0; device < device_count; ++device) {
    INFO("device " << device);
    CHECK(pool.is_accessible_from(device));
  }
}

TEST_CASE("accessing_devices is sorted and de-duplicated", "[pinned_host_pool]")
{
  auto const last = visible_device_count() - 1;
  CHECK(resolved_devices(make_pool_for({0, 0})) == std::vector<int>{0});
  auto const expected = last == 0 ? std::vector<int>{0} : std::vector<int>{0, last};
  CHECK(resolved_devices(make_pool_for({last, 0, last})) == expected);
}

TEST_CASE("Invalid device ids throw logic_error", "[pinned_host_pool]")
{
  auto const device_count = visible_device_count();
  for (int const device : {-1, device_count, std::numeric_limits<int>::max()}) {
    INFO("device " << device);
    CHECK_THROWS_AS(make_pool_for({0, device}), cucascade::logic_error);
  }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  CHECK_THROWS_AS((void)pool.is_accessible_from(-1), cucascade::logic_error);
  CHECK_THROWS_AS((void)pool.is_accessible_from(device_count), cucascade::logic_error);
}

TEST_CASE("Allocate on a stream, kernel writes on it, sync, host reads", "[pinned_host_pool]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_STREAM_KERNEL_CHILD")) { return; }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream stream;
  void* const ptr = pool.allocate(stream.ref(), mib, pool_alignment);
  REQUIRE(cudaMemsetAsync(ptr, 0x41, mib, stream.get()) == cudaSuccess);
  REQUIRE(increment_bytes(ptr, mib, stream.get()) == cudaSuccess);
  stream.sync();
  auto const* const data = static_cast<std::uint8_t const*>(ptr);
  CHECK(std::all_of(data, data + mib, [](std::uint8_t b) { return b == 0x42; }));
  pool.deallocate(stream.ref(), ptr, mib, pool_alignment);
  stream.sync();
}

TEST_CASE("A kernel dereferences pool memory on each configured device", "[pinned_host_pool]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_DEVICE_KERNEL_CHILD")) { return; }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  for (int const device : pool.accessing_devices()) {
    require_kernel_access(pool, device);
  }
  CHECK(pool.used_bytes() == 0);
}

// No test runs a kernel on an unlisted GPU: the resulting fault makes CUDA unusable in the process.
TEST_CASE("A pool limited to GPUs other than device 0", "[pinned_host_pool][.multi-device]")
{
  auto const device_count = require_multi_device();
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_NARROW_KERNEL_CHILD")) { return; }

  std::vector<int> devices(static_cast<std::size_t>(device_count - 1));
  std::iota(devices.begin(), devices.end(), 1);
  auto pool = make_pool_for(devices);
  CHECK(resolved_devices(pool) == devices);
  CHECK_FALSE(pool.is_accessible_from(0));
  for (int const device : devices) {
    CHECK(pool.is_accessible_from(device));
    require_kernel_access(pool, device);
  }

  // The current device is 0 here, which the pool does not list.
  current_device_guard const guard{0};
  void* const ptr = pool.allocate_sync(mib);
  CHECK(host_fill_and_check(ptr, mib));
  pool.deallocate_sync(ptr, mib);
  CHECK(pool.used_bytes() == 0);
}

// Runs in a child process without the test binary's GPU pool, so nothing has created device 0's
// primary context before the test body, and the calling thread is in its default state (current
// device 0, no active context).
TEST_CASE("A pool without device 0 never creates a context on device 0",
          "[pinned_host_pool][.multi-device]")
{
  (void)require_multi_device();
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_NO_DEVICE_0_CHILD")) { return; }

  for (std::size_t const initial : {std::size_t{0}, mib}) {
    INFO("initial_pool_bytes: " << initial);
    REQUIRE_FALSE(primary_context_active(0));
    REQUIRE(current_context() == nullptr);
    {
      pinned_host_pool_memory_resource pool{
        test_numa_node, pool_limit, {.initial_pool_bytes = initial, .accessing_devices = {1}}};
      CHECK_FALSE(primary_context_active(0));
      CHECK(primary_context_active(1));
      CHECK(current_context() == nullptr);
      CHECK(pool.reserved_bytes() >= initial);
      CHECK(pool.used_bytes() == 0);
      CHECK(pool.allocated_bytes() == 0);

      {
        sync_allocation buffer{pool, mib};
        CHECK(host_fill_and_check(buffer.bytes().data(), buffer.bytes().size()));
      }
      CHECK(current_context() == nullptr);

      check_sync_calls_on_fresh_thread(pool);
      CHECK(pool.used_bytes() == 0);
      pool.trim_to(0);
      CHECK(pool.reserved_bytes() == 0);
    }
    CHECK_FALSE(primary_context_active(0));
    CHECK(current_context() == nullptr);
  }
}

TEST_CASE("Steady-state calls, noexcept frees, and destruction do not heap-allocate",
          "[pinned_host_pool]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_NO_HEAP_ALLOC_CHILD")) { return; }

  // Warm any one-time CUDA runtime and driver-table state before arming the allocation counter,
  // using only sync calls so the calling thread stays without a current context for the sweep.
  {
    pinned_host_pool_memory_resource warm{
      test_numa_node, pool_limit, pinned_host_pool_options{.initial_pool_bytes = mib}};
    void* const ptr = warm.allocate_sync(mib);
    warm.deallocate_sync(ptr, mib);
  }
  REQUIRE(current_context() == nullptr);

  // Sweeping `fail_at` across construction with pre-growth verifies that each injected allocation
  // failure surfaces as `std::bad_alloc`, leaves the calling thread without a context or sticky
  // CUDA error, and leaves construction able to succeed.
  for (std::size_t n = 1;; ++n) {
    std::optional<pinned_host_pool_memory_resource> constructed;
    bool injected = false;
    std::size_t made{};
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        constructed.emplace(
          test_numa_node,
          pool_limit,
          pinned_host_pool_options{.initial_pool_bytes = mib, .accessing_devices = {0}});
      } catch (std::bad_alloc const&) {
        injected = true;
      }
      made = counter.count();
    }
    INFO("fault armed at allocation " << n);
    CHECK(current_context() == nullptr);
    CHECK(cudaGetLastError() == cudaSuccess);
    if (made < n) {
      REQUIRE_FALSE(injected);
      REQUIRE(constructed.has_value());
      CHECK(constructed->allocated_bytes() == 0);
      CHECK(constructed->reserved_bytes() >= mib);
      break;
    }
    REQUIRE(injected);
  }

  test_stream stream;
  std::optional<pinned_host_pool_memory_resource> pool{
    std::in_place, test_numa_node, pool_limit, pinned_host_pool_options{.initial_pool_bytes = mib}};
  void* const warm = pool->allocate_sync(mib);
  pool->deallocate_sync(warm, mib);

  // If a CUDA allocation fails and formatting the diagnostic string throws `std::bad_alloc`,
  // the sticky CUDA error must already have been cleared and the byte reservation released.
  {
    test_stream bad_stream;
    REQUIRE(cudaStreamBeginCapture(bad_stream.get(), cudaStreamCaptureModeRelaxed) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(bad_stream.get()) == cudaErrorStreamCaptureUnsupported);
    (void)cudaGetLastError();

    bool caught_bad_alloc = false;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      try {
        (void)pool->allocate(bad_stream.ref(), mib, pool_alignment);
      } catch (std::bad_alloc const&) {
        caught_bad_alloc = true;
      }
    }
    CHECK(caught_bad_alloc);
    CHECK(cudaGetLastError() == cudaSuccess);
    CHECK(pool->allocated_bytes() == 0);

    cudaGraph_t abandoned{};
    (void)cudaStreamEndCapture(bad_stream.get(), &abandoned);
    (void)cudaGetLastError();
  }

  std::size_t steady_state_allocations{};
  {
    cucascade::test::scoped_allocation_counter counter;
    counter.fail_from(1);
    void* const async_ptr = pool->allocate(stream.ref(), mib, pool_alignment);
    pool->deallocate(stream.ref(), async_ptr, mib, pool_alignment);
    void* const sync_ptr = pool->allocate_sync(mib);
    pool->deallocate_sync(sync_ptr, mib);
    stream.sync();
    pool.reset();
    steady_state_allocations = counter.count();
  }
  CHECK(steady_state_allocations == 0);
}

// Runs in a child process without the test binary's GPU pool, which `cudaDeviceReset` would
// invalidate.
TEST_CASE("A pool built after cudaDeviceReset works", "[pinned_host_pool]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_RESET_CHILD")) { return; }

  auto const use_new_pool = [] {
    std::exception_ptr failure;
    bool intact{};
    std::size_t used_bytes{};
    // A fresh thread has no context, so only the pool's own state can supply one.
    std::thread{[&] {
      try {
        pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
        void* const ptr = pool.allocate_sync(mib);
        intact          = host_fill_and_check(ptr, mib);
        pool.deallocate_sync(ptr, mib);
        used_bytes = pool.used_bytes();
      } catch (...) {
        failure = std::current_exception();
      }
    }}.join();
    if (failure) { std::rethrow_exception(failure); }
    CHECK(intact);
    CHECK(used_bytes == 0);
  };
  use_new_pool();
  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  REQUIRE(cudaDeviceReset() == cudaSuccess);
  use_new_pool();
}

TEST_CASE("An over-limit allocate_sync throws out_of_memory without leaving a context",
          "[pinned_host_pool]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_SYNC_LIMIT_CHILD")) { return; }

  REQUIRE(current_context() == nullptr);
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  CHECK_THROWS_AS(pool.allocate_sync(pool_limit + 1), rmm::out_of_memory);
  CHECK(current_context() == nullptr);
  CHECK(pool.allocated_bytes() == 0);

  void* const ptr = pool.allocate_sync(mib);
  pool.deallocate_sync(ptr, mib);
  CHECK(pool.allocated_bytes() == 0);
}

TEST_CASE("is_accessible_from matches accessing_devices for every subset",
          "[pinned_host_pool][.multi-device]")
{
  auto const device_count = require_multi_device();
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_POOL_SUBSET_KERNEL_CHILD")) { return; }

  CHECK(resolved_devices(make_pool_for({1, 0, 1})) == std::vector<int>{0, 1});

  // Subsets of the first few devices keep the number of pools small on large machines.
  int const subset_devices = std::min(device_count, 4);
  for (unsigned mask = 1; mask < (1u << subset_devices); ++mask) {
    std::vector<int> devices;
    for (int device = 0; device < subset_devices; ++device) {
      if ((mask >> device) & 1u) { devices.push_back(device); }
    }
    INFO("subset mask " << mask);
    auto pool = make_pool_for(devices);
    CHECK(resolved_devices(pool) == devices);
    for (int device = 0; device < device_count; ++device) {
      INFO("device " << device);
      bool const expected = std::ranges::find(devices, device) != devices.end();
      CHECK(pool.is_accessible_from(device) == expected);
      if (expected) { require_kernel_access(pool, device); }
    }
  }
}

TEST_CASE("Concurrent first allocations grow an empty pool",
          "[pinned_host_pool][pinned_host_pool_concurrency]")
{
  constexpr std::size_t thread_count = 8;
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  REQUIRE(pool.reserved_bytes() == 0);
  live_range_tracker ranges{thread_count};
  worker_team team{thread_count};
  worker_team::phase ready;
  worker_team::phase allocated;

  team.run([&](std::size_t worker) {
    auto handle = pool;
    // 1 to 3 MiB plus an uneven tail; together well under `pool_limit`.
    std::size_t const bytes =
      (std::size_t{1} + worker % std::size_t{3}) * mib + worker * std::size_t{4099};
    test_stream stream;
    device_buffer device{bytes};
    std::optional<patterned_allocation> allocation;

    team.guard(
      [&]() noexcept {
        if (allocation) { allocation->abandon(); }
        device.abandon();
        stream.abandon();
      },
      [&] {
        if (!team.rendezvous(ready, "waiting for each worker to finish setup")) { return; }
        allocation.emplace(handle, ranges, stream.get(), bytes, static_cast<std::uint8_t>(worker))
          .round_trip_pattern(device.get());

        if (!team.rendezvous(allocated, "waiting for each worker to allocate")) { return; }
        allocation->require_intact();
        allocation.reset();
        wait_for_stream(stream.get());
      });
  });

  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("NUMA test helpers parse node lists", "[pinned_host_pool]")
{
  using cucascade::test::detail::parse_node_list;
  CHECK(parse_node_list("").empty());
  CHECK(parse_node_list(" \t\r\n ").empty());
  CHECK(parse_node_list("0") == std::vector<int>{0});
  CHECK(parse_node_list("0-1,4") == std::vector<int>{0, 1, 4});
  CHECK(parse_node_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11});
  CHECK(parse_node_list(" 3-5,1,2-4\n") == std::vector<int>{1, 2, 3, 4, 5});
  CHECK(parse_node_list("\t0-1\r\n") == std::vector<int>{0, 1});
  CHECK(parse_node_list("2048") == std::vector<int>{2048});
  CHECK(parse_node_list("4194303") == std::vector<int>{4194303});
  CHECK_THROWS_AS(parse_node_list("-1"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("4-2"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("3-1"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("abc"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("0,a"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("1-"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list(",1"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("1,,2"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("0,"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("4194304"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("0-2147483647"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("2147483647"), std::runtime_error);
  CHECK_THROWS_AS(parse_node_list("18446744073709551616"), std::runtime_error);
}

// Placement on `numa_node` is requested through `cudaMemLocationTypeHostNuma`, not guaranteed by
// CUDA's contract (`docs/memory-management.md`). A first failure on a multi-socket host may
// therefore be a CUDA driver finding rather than a bug in `pinned_host_pool_memory_resource`.
TEST_CASE("Pool pages land on the configured NUMA node", "[pinned_host_pool][.numa-placement]")
{
  auto const nodes = cucascade::test::host_numa_nodes();
  CHECK(cucascade::test::numa_node_count() == nodes.size());
  if (nodes.size() < 2) {
    CUCASCADE_SKIP_MISSING_HARDWARE("needs at least two host NUMA nodes, found " << nodes.size());
  }
  long const raw_page_bytes = ::sysconf(_SC_PAGESIZE);
  REQUIRE(raw_page_bytes > 0);
  auto const page_bytes = static_cast<std::uintptr_t>(raw_page_bytes);
  REQUIRE(std::has_single_bit(page_bytes));
  constexpr std::size_t bytes = 8 * mib;

  for (int const node : nodes) {
    CAPTURE(node);
    pinned_host_pool_memory_resource pool{node, pool_limit};
    void* const ptr  = pool.allocate_sync(bytes);
    auto const freed = cucascade::utils::on_scope_exit(
      [&pool, ptr]() noexcept { pool.deallocate_sync(ptr, bytes); });
    // Touch every byte so each spanned page is backed before the kernel is asked where it is.
    std::memset(ptr, 0xA5, bytes);

    auto const base       = reinterpret_cast<std::uintptr_t>(ptr);
    auto const mask       = ~(page_bytes - std::uintptr_t{1});
    auto const first_page = base & mask;
    auto const last_page  = (base + bytes - std::size_t{1}) & mask;

    std::size_t total_pages = 0;
    std::size_t misplaced   = 0;
    std::optional<int> first_misplaced_node;
    for (std::uintptr_t page = first_page;; page += page_bytes) {
      ++total_pages;
      int const page_node = cucascade::test::numa_node_of_page(reinterpret_cast<void const*>(page));
      if (page_node != node) {
        ++misplaced;
        if (!first_misplaced_node) { first_misplaced_node = page_node; }
      }
      if (page == last_page) { break; }
    }
    INFO(misplaced << " of " << total_pages << " pages are on another node, first on node "
                   << first_misplaced_node.value_or(-1));
    CHECK(misplaced == 0);
  }
}
