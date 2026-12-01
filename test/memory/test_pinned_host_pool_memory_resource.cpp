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

#include "utils/child_test_runner.hpp"
#include "utils/numa_test_utils.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <cudaTypedefs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using cucascade::memory::pinned_host_pool_memory_resource;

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

/** @brief Thrown when a bounded wait in a test helper exceeds `wait_timeout`. */
struct wait_timeout_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/**
 * @brief Polls `done` until it returns true.
 *
 * Yields between the first polls and then sleeps briefly, so a long wait does not occupy a core.
 *
 * @throws wait_timeout_error naming `what` if `done` is still false after `wait_timeout`.
 */
template <typename Predicate>
void wait_until(Predicate&& done, char const* what)
{
  constexpr int yielding_polls = 64;
  auto const deadline          = std::chrono::steady_clock::now() + wait_timeout;
  for (int poll = 0; !done(); ++poll) {
    if (std::chrono::steady_clock::now() > deadline) {
      throw wait_timeout_error{std::string{what} + " timed out"};
    }
    if (poll < yielding_polls) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds{50});
    }
  }
}

/** @brief Owns a non-blocking CUDA stream on the current device. */
class test_stream {
 public:
  test_stream() { CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&_stream, cudaStreamNonBlocking)); }
  ~test_stream() { (void)cudaStreamDestroy(_stream); }
  test_stream(test_stream const&)            = delete;
  test_stream& operator=(test_stream const&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return _stream; }
  [[nodiscard]] cuda::stream_ref ref() const noexcept { return cuda::stream_ref{_stream}; }
  void sync() const { CUCASCADE_CUDA_TRY(cudaStreamSynchronize(_stream)); }

 private:
  cudaStream_t _stream{};
};

/** @brief Owns a CUDA event created without timing. */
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

/** @brief Owns a device buffer from `cudaMalloc`. */
class device_buffer {
 public:
  explicit device_buffer(std::size_t bytes) { CUCASCADE_CUDA_TRY(cudaMalloc(&_ptr, bytes)); }
  ~device_buffer() { (void)cudaFree(_ptr); }
  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;

  [[nodiscard]] void* get() const noexcept { return _ptr; }

 private:
  void* _ptr{};
};

/** @brief Records `event` on `stream` and waits up to `wait_timeout` for it to complete. */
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
 * @brief Waits for the work queued so far on `stream`.
 *
 * Waits on an event rather than the whole stream, so work that other threads keep adding to a
 * shared stream cannot delay the caller indefinitely.
 */
void wait_for_stream(cudaStream_t stream)
{
  test_event const event;
  wait_for_event(event.get(), stream);
}

/** @brief Returns byte `i` of the test pattern derived from `seed`. */
[[nodiscard]] constexpr std::uint8_t pattern_byte(std::size_t i, std::uint8_t seed) noexcept
{
  auto const mixed = i ^ (i >> 8) ^ (i >> 16);
  return static_cast<std::uint8_t>((mixed * std::size_t{131} + std::size_t{seed}) &
                                   std::size_t{0xFF});
}

/** @brief Throws `std::runtime_error` unless `pinned` holds the pattern for `seed`. */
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
 * @brief Checks that `pinned` holds data through a host -> device -> host trip on `stream`.
 *
 * The host writes the pattern for `seed`, the pattern is copied to `device`, the host clears
 * `pinned`, the device copy is copied back and the bytes are compared. The caller must have made
 * `pinned` usable by the host and by `stream`, and `device` must hold `bytes`.
 *
 * @throws std::runtime_error if a CUDA call fails, a wait times out or the bytes differ.
 */
void round_trip(
  void* pinned, std::size_t bytes, void* device, cudaStream_t stream, std::uint8_t seed)
{
  test_event const event;
  bool copy_in_flight         = false;
  bool copy_timed_out         = false;
  auto const drain_on_failure = cucascade::utils::on_scope_exit([&]() noexcept {
    if (!copy_in_flight || copy_timed_out) { return; }
    auto const deadline = std::chrono::steady_clock::now() + wait_timeout;
    while (cudaStreamQuery(stream) == cudaErrorNotReady) {
      if (std::chrono::steady_clock::now() > deadline) { return; }
      std::this_thread::sleep_for(std::chrono::microseconds{50});
    }
  });

  auto const run_copy = [&](void* dst, void const* src, cudaMemcpyKind kind) {
    CUCASCADE_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, kind, stream));
    copy_in_flight = true;
    try {
      wait_for_event(event.get(), stream);
      copy_in_flight = false;
    } catch (wait_timeout_error const&) {
      copy_timed_out = true;
      throw;
    }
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

/** @brief Runs `round_trip` for `pinned` through a new device buffer of `bytes`. */
void require_round_trip(void* pinned, std::size_t bytes, cudaStream_t stream, std::uint8_t seed = 0)
{
  REQUIRE(pinned != nullptr);
  device_buffer const device{bytes};
  round_trip(pinned, bytes, device.get(), stream, seed);
}

/**
 * @brief Returns the CUDA driver function `name` as a `Function` pointer.
 *
 * The driver functions in this file are reached through the runtime's driver entry point, so the
 * test needs no link to `libcuda`. They throw `std::runtime_error` instead of using Catch2 so
 * worker threads may call them.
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

/** @brief Returns the calling thread's current CUDA context, or `nullptr` if it has none. */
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

TEST_CASE("Invalid arguments throw logic_error", "[pinned_host_pool]")
{
  // -1 means "any node" elsewhere in cuCascade, so it must be rejected rather than misread here.
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(-1, pool_limit), cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(std::numeric_limits<int>::min(), pool_limit),
                  cucascade::logic_error);
  CHECK_THROWS_AS(pinned_host_pool_memory_resource(test_numa_node, 0), cucascade::logic_error);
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

/// What one fresh thread observed in "Default streams work on a thread without a CUDA context".
struct fresh_thread_result {
  std::exception_ptr failure;
  CUcontext before{};
  CUcontext after{};
  int device{-1};
  bool intact{false};
};

/// Fills `bytes` of host-visible `ptr` with 0x5A from the host and checks it reads back.
[[nodiscard]] bool host_fill_and_check(void* ptr, std::size_t bytes)
{
  auto* const data = static_cast<std::uint8_t*>(ptr);
  std::memset(data, 0x5A, bytes);
  return std::all_of(data, data + bytes, [](std::uint8_t b) { return b == 0x5A; });
}

/// Throws `std::runtime_error` naming `what` if `status` is not `cudaSuccess`.
void require_success(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    throw std::runtime_error{std::string{what} + " failed: " + cudaGetErrorName(status)};
  }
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
    INFO("synchronous calls");
    fresh_thread_result result;
    std::thread{[&] {
      try {
        result.before   = current_context();
        void* const ptr = pool.allocate_sync(mib);
        result.intact   = host_fill_and_check(ptr, mib);
        pool.deallocate_sync(ptr, mib);
        (void)pool.used_bytes();
        result.after = current_context();
        require_success(cudaGetDevice(&result.device), "cudaGetDevice");
      } catch (...) {
        result.failure = std::current_exception();
      }
    }}.join();
    check(result);
  }
  CHECK(pool.used_bytes() == 0);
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

namespace {

/// Shared state between "Destroying the last handle with a free still queued" and its host task.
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

TEST_CASE("Every visible device can use the pool; sync calls from another device",
          "[pinned_host_pool][.multi-device]")
{
  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  if (device_count < 2) { SKIP("needs at least two GPUs, found " << device_count); }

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

  std::exception_ptr failure;
  bool intact = false;
  std::thread{[&] {
    try {
      require_success(cudaSetDevice(1), "cudaSetDevice");
      void* const ptr = pool.allocate_sync(mib);
      intact          = host_fill_and_check(ptr, mib);
      pool.deallocate_sync(ptr, mib);
    } catch (...) {
      failure = std::current_exception();
    }
  }}.join();
  if (failure) { std::rethrow_exception(failure); }
  CHECK(intact);
  CHECK(pool.used_bytes() == 0);
}

namespace {

/// Returns whether the primary context of visible device `device` is active in this process.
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
  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  if (device_count < 2) { SKIP("needs at least two GPUs, found " << device_count); }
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
 * @brief Allocates `oom_step` bytes at a time on `stream` until the pool throws.
 *
 * Requires the throw to be `rmm::out_of_memory` and to come within `pool_limit / oom_step + 1`
 * tries. Returns the allocations that succeeded; the caller frees them.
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

/// Round-trips data through each allocation from `fill_until_out_of_memory`, then frees it.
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

/// Installs a temporary log sink for the lifetime of a test and restores the previous sink on exit.
class scoped_log_capture {
 public:
  scoped_log_capture()
    : _previous_sink{cucascade::log::get_current_sink()},
      _previous_level{cucascade::log::get_min_level()}
  {
    cucascade::log::set_sink(cucascade::log::make_sink([this](cucascade::log::record const& rec) {
                               std::lock_guard const lock{_mutex};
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
    std::lock_guard const lock{_mutex};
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

/** @brief Checks that all allocations registered before use have disjoint address ranges. */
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

  // Erase after the last use and before queuing the free. CUDA can return the address to
  // another caller before deallocate returns.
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
    _ranges->erase(_ptr);
    _pool->deallocate(cuda::stream_ref{_stream}, _ptr, _bytes, pool_alignment);
  }
  patterned_allocation(patterned_allocation const&)            = delete;
  patterned_allocation& operator=(patterned_allocation const&) = delete;

  /**
   * @brief Writes the pattern and checks it through a trip to `device_scratch` and back.
   *
   * Waits for the allocation to become usable on its stream first. `device_scratch` must hold the
   * allocation's size.
   */
  void round_trip_pattern(void* device_scratch) const
  {
    wait_for_stream(_stream);
    round_trip(_ptr, _bytes, device_scratch, _stream, _seed);
  }

  /** @brief Throws `std::runtime_error` unless the allocation still holds the pattern. */
  void require_intact() const { require_pattern(_ptr, _bytes, _seed); }

 private:
  pinned_host_pool_memory_resource* _pool;
  live_range_tracker* _ranges;
  cudaStream_t _stream;
  std::size_t _bytes;
  std::uint8_t _seed;
  void* _ptr;
};

/** @brief Checks that `slot`, if engaged, still holds its pattern and frees it. */
void verify_and_free(std::optional<patterned_allocation>& slot)
{
  if (slot) {
    slot->require_intact();
    slot.reset();
  }
}

/**
 * @brief Coordinates a fixed-size team of worker threads with a start gate and rendezvous.
 *
 * The start gate and each rendezvous are bounded by `wait_timeout`. They release waiting
 * threads if thread creation fails or a worker reports an exception.
 */
class worker_team {
 public:
  explicit worker_team(std::size_t thread_count) : _thread_count{thread_count} {}

  template <typename Body>
  void run(Body const& body)
  {
    {
      std::vector<std::jthread> workers;
      workers.reserve(_thread_count);
      // Destroyed before `workers`, so every waiting thread is released before join.
      auto const release_all = cucascade::utils::on_scope_exit([this, &workers]() noexcept {
        if (workers.size() < _thread_count) { _aborted.store(true, std::memory_order_release); }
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
              "waiting at the start gate");
            if (_aborted.load(std::memory_order_acquire)) { return; }
            body(worker);
          } catch (...) {
            // Only the first failing thread records its exception; joining publishes it.
            if (!_failed.exchange(true, std::memory_order_relaxed)) {
              _first_failure = std::current_exception();
            }
            _aborted.store(true, std::memory_order_release);
          }
        });
      }
    }
    if (_first_failure) { std::rethrow_exception(_first_failure); }
  }

  /** @brief Waits for every worker at this phase's counter. Returns false on team abort. */
  [[nodiscard]] bool rendezvous(std::atomic<std::size_t>& arrived, char const* what) const
  {
    arrived.fetch_add(1, std::memory_order_acq_rel);
    wait_until(
      [this, &arrived] {
        return arrived.load(std::memory_order_acquire) == _thread_count ||
               _aborted.load(std::memory_order_acquire);
      },
      what);
    return !_aborted.load(std::memory_order_acquire);
  }

 private:
  std::size_t _thread_count;
  std::atomic<bool> _gate_open{false};
  std::atomic<bool> _aborted{false};
  std::atomic<bool> _failed{false};
  std::exception_ptr _first_failure;
};

}  // namespace

TEST_CASE("Concurrent mixed-size allocations on per-thread and shared streams",
          "[pinned_host_pool][pinned_host_pool_concurrency]")
{
  constexpr std::size_t thread_count = 8;
  constexpr std::size_t iterations   = 200;
  constexpr std::size_t slot_count   = 4;
  constexpr std::size_t max_bytes    = 512 * 1024;
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  test_stream const shared;
  live_range_tracker ranges{thread_count * (slot_count + 1)};

  worker_team{thread_count}.run([&](std::size_t worker) {
    auto handle = pool;
    test_stream const own;
    device_buffer const device{max_bytes};
    // Keep allocations live across iterations to exercise overlap checks during allocation churn.
    // Declared after `own` so they are freed before it is destroyed.
    std::array<std::optional<patterned_allocation>, slot_count> live;

    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
      std::size_t const bytes = 1 + (iteration * 7919 + worker * 997) % max_bytes;
      auto const seed =
        static_cast<std::uint8_t>((worker * std::size_t{31} + iteration) & std::size_t{0xFF});
      if (iteration % 4 == 3) {
        // The sync calls share the pool's private stream with every other thread.
        void* const ptr = handle.allocate_sync(bytes);
        ranges.insert(ptr, bytes);
        bool round_trip_complete = false;
        auto const freed         = cucascade::utils::on_scope_exit([&]() noexcept {
          ranges.erase(ptr);
          if (round_trip_complete) {
            handle.deallocate_sync(ptr, bytes);
          } else {
            // A failed event record or wait can leave a copy pending on `own`.
            handle.deallocate(own.ref(), ptr, bytes, pool_alignment);
          }
        });
        round_trip(ptr, bytes, device.get(), own.get(), seed);
        round_trip_complete = true;
        continue;
      }
      auto& slot = live[iteration % slot_count];
      verify_and_free(slot);
      cudaStream_t const stream = (iteration + worker) % 2 == 0 ? own.get() : shared.get();
      slot.emplace(handle, ranges, stream, bytes, seed).round_trip_pattern(device.get());
      // Read the counters while other threads queue allocations and frees.
      (void)handle.used_bytes();
      (void)handle.reserved_bytes();
      if (handle.allocated_bytes() > handle.max_pool_bytes()) {
        throw std::runtime_error{"allocated_bytes() exceeded max_pool_bytes()"};
      }
    }
    for (auto& slot : live) {
      verify_and_free(slot);
    }
    wait_for_stream(own.get());
  });

  wait_for_stream(shared.get());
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
  std::array<std::exception_ptr, thread_count> failures{};
  std::atomic<std::size_t> arrived{0};
  std::atomic<std::size_t> oom_count{0};
  std::atomic<bool> timed_out{false};

  {
    std::vector<std::jthread> workers;
    workers.reserve(thread_count);
    for (std::size_t worker = 0; worker < thread_count; ++worker) {
      workers.emplace_back(
        [copy = pool, worker, &failures, &arrived, &oom_count, &timed_out]() mutable {
          bool counted_arrival    = false;
          auto const mark_arrived = [&]() noexcept {
            if (!counted_arrival) {
              counted_arrival = true;
              arrived.fetch_add(1, std::memory_order_acq_rel);
            }
          };

          try {
            cuda::stream stream{cuda::device_ref{0}};

            // Phase 1: all 8 threads request 4 MiB simultaneously against a 16 MiB limit, so 4
            // succeed and 4 observe rmm::out_of_memory before anyone frees.
            void* held = nullptr;
            try {
              held = copy.allocate_sync(slice);
            } catch (rmm::out_of_memory const&) {
              oom_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (copy.allocated_bytes() > limit) {
              throw std::runtime_error{"allocated_bytes exceeded max_pool_bytes in burst"};
            }
            mark_arrived();

            auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
            while (arrived.load(std::memory_order_acquire) < thread_count) {
              if (std::chrono::steady_clock::now() > deadline) {
                timed_out.store(true, std::memory_order_release);
                break;
              }
              std::this_thread::yield();
            }
            if (held != nullptr) {
              bool const ok = host_fill_and_check(held, 4096);
              copy.deallocate_sync(held, slice);
              if (!ok) { throw std::runtime_error{"burst allocation corrupted"}; }
            }

            // Phase 2: free-running mixed sync/async churn at the byte limit.
            for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
              bool const synchronous = ((iteration + worker) % 2 == 0);
              unsigned char* ptr     = nullptr;
              try {
                ptr = static_cast<unsigned char*>(synchronous
                                                    ? copy.allocate_sync(slice)
                                                    : copy.allocate(stream, slice, pool_alignment));
              } catch (rmm::out_of_memory const&) {
                oom_count.fetch_add(1, std::memory_order_relaxed);
                continue;
              }
              if (copy.allocated_bytes() > limit) {
                if (synchronous) {
                  copy.deallocate_sync(ptr, slice);
                } else {
                  copy.deallocate(stream, ptr, slice, pool_alignment);
                  stream.sync();
                }
                throw std::runtime_error{"allocated_bytes exceeded max_pool_bytes"};
              }
              if (!synchronous) { stream.sync(); }
              auto const pattern = static_cast<unsigned char>((iteration + worker) & 0xFFu);
              std::memset(ptr, pattern, 4096);
              bool const intact = std::all_of(
                ptr, ptr + 4096, [pattern](unsigned char value) { return value == pattern; });
              if (synchronous) {
                copy.deallocate_sync(ptr, slice);
              } else {
                copy.deallocate(stream, ptr, slice, pool_alignment);
                stream.sync();
              }
              if (!intact) { throw std::runtime_error{"concurrent limit churn corrupted data"}; }
            }
          } catch (...) {
            mark_arrived();
            failures[worker] = std::current_exception();
          }
        });
    }
  }

  for (auto const& failure : failures) {
    if (failure) { std::rethrow_exception(failure); }
  }
  CHECK_FALSE(timed_out.load(std::memory_order_acquire));
  CHECK(oom_count.load(std::memory_order_relaxed) >= thread_count - (limit / slice));
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Concurrent first allocations grow an empty pool",
          "[pinned_host_pool][pinned_host_pool_concurrency]")
{
  constexpr std::size_t thread_count = 8;
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  REQUIRE(pool.reserved_bytes() == 0);
  live_range_tracker ranges{thread_count};
  worker_team team{thread_count};
  std::atomic<std::size_t> ready{0};
  std::atomic<std::size_t> allocated{0};

  team.run([&](std::size_t worker) {
    auto handle = pool;
    // 1 to 3 MiB plus an uneven tail; together well under `pool_limit`.
    std::size_t const bytes =
      (std::size_t{1} + worker % std::size_t{3}) * mib + worker * std::size_t{4099};
    test_stream const stream;
    device_buffer const device{bytes};
    std::optional<patterned_allocation> allocation;
    if (!team.rendezvous(ready, "waiting for each worker to finish setup")) { return; }
    allocation.emplace(handle, ranges, stream.get(), bytes, static_cast<std::uint8_t>(worker))
      .round_trip_pattern(device.get());

    if (!team.rendezvous(allocated, "waiting for each worker to allocate")) { return; }
    allocation->require_intact();
    allocation.reset();
    wait_for_stream(stream.get());
  });

  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}

TEST_CASE("Pool pages land on the configured NUMA node", "[pinned_host_pool][.numa-placement]")
{
  auto const node_count = cucascade::test::numa_node_count();
  if (node_count < 2) { SKIP("needs at least two host NUMA nodes, found " << node_count); }
  auto const nodes          = cucascade::test::host_numa_nodes();
  long const raw_page_bytes = ::sysconf(_SC_PAGESIZE);
  REQUIRE(raw_page_bytes > 0);
  auto const page_bytes       = static_cast<std::size_t>(raw_page_bytes);
  constexpr std::size_t bytes = 8 * mib;

  for (int const node : nodes) {
    CAPTURE(node);
    pinned_host_pool_memory_resource pool{node, pool_limit};
    void* const ptr  = pool.allocate_sync(bytes);
    auto const freed = cucascade::utils::on_scope_exit(
      [&pool, ptr]() noexcept { pool.deallocate_sync(ptr, bytes); });
    // Touch every page so each is backed before the kernel is asked where it is.
    std::memset(ptr, 0xA5, bytes);

    std::size_t misplaced = 0;
    std::optional<int> first_misplaced_node;
    for (std::size_t offset = 0; offset < bytes; offset += page_bytes) {
      int const page_node = cucascade::test::numa_node_of_page(static_cast<char*>(ptr) + offset);
      if (page_node != node) {
        ++misplaced;
        if (!first_misplaced_node) { first_misplaced_node = page_node; }
      }
    }
    INFO(misplaced << " of " << bytes / page_bytes << " pages are on another node, first on node "
                   << first_misplaced_node.value_or(-1));
    CHECK(misplaced == 0);
  }
}
