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

#include <cucascade/memory/pinned_host_slab_resource.hpp>

#if defined(__cuda_cuda_h__) || defined(__CUDA_RUNTIME_API_H__)
#error "pinned_host_slab_resource.hpp must not transitively include CUDA driver or runtime headers"
#endif

#include "memory/driver_stream.hpp"
#include "test_gpu_kernels.cuh"
#include "utils/allocation_counter.hpp"
#include "utils/child_test_runner.hpp"
#include "utils/detached_task.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/detail/private_stream.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <cudaTypedefs.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 4
#include "log/log_test_utils.hpp"

#include <cucascade/log/logging.hpp>

#include <mutex>
#endif

using cucascade::memory::pinned_host_pool_memory_resource;
using cucascade::memory::pinned_host_slab_options;
using cucascade::memory::pinned_host_slab_resource;

namespace {

constexpr int test_numa_node     = 0;
constexpr std::size_t pool_limit = 64ULL << 20;
constexpr auto wait_timeout      = std::chrono::seconds{30};

struct wait_timeout_error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template <typename Predicate>
[[nodiscard]] bool wait_until_noexcept(Predicate&& done, int yielding_polls = 64) noexcept
{
  auto const deadline = std::chrono::steady_clock::now() + wait_timeout;
  for (int poll = 0; !done();) {
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    if (poll < yielding_polls) {
      ++poll;
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds{50});
    }
  }
  return true;
}

template <typename Predicate>
void wait_until(Predicate&& done, char const* what, int yielding_polls = 64)
{
  if (!wait_until_noexcept(std::forward<Predicate>(done), yielding_polls)) {
    throw wait_timeout_error{std::string{what} + " timed out"};
  }
}

class test_stream {
 public:
  test_stream() { CUCASCADE_CUDA_TRY(cudaStreamCreateWithFlags(&_stream, cudaStreamNonBlocking)); }
  ~test_stream()
  {
    if (_stream != nullptr) { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaStreamDestroy(_stream)); }
  }
  test_stream(test_stream const&)            = delete;
  test_stream& operator=(test_stream const&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return _stream; }
  void abandon() noexcept { _stream = nullptr; }

 private:
  cudaStream_t _stream{};
};

class test_event {
 public:
  test_event() { CUCASCADE_CUDA_TRY(cudaEventCreateWithFlags(&_event, cudaEventDisableTiming)); }
  ~test_event() { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaEventDestroy(_event)); }
  test_event(test_event const&)            = delete;
  test_event& operator=(test_event const&) = delete;

  [[nodiscard]] cudaEvent_t get() const noexcept { return _event; }

 private:
  cudaEvent_t _event{};
};

class device_buffer {
 public:
  explicit device_buffer(std::size_t bytes) { CUCASCADE_CUDA_TRY(cudaMalloc(&_ptr, bytes)); }
  ~device_buffer()
  {
    if (_ptr != nullptr) { CUCASCADE_ASSERT_CUDA_SUCCESS(cudaFree(_ptr)); }
  }
  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;

  [[nodiscard]] void* get() const noexcept { return _ptr; }
  void abandon() noexcept { _ptr = nullptr; }

 private:
  void* _ptr{};
};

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

[[nodiscard]] constexpr std::uint8_t pattern_byte(std::size_t i, std::uint8_t seed) noexcept
{
  auto const mixed = i ^ (i >> 8) ^ (i >> 16);
  return static_cast<std::uint8_t>((mixed * std::size_t{131} + std::size_t{seed}) &
                                   std::size_t{0xFF});
}

// Pre-allocates heap storage for one `allocation` before async GPU work is submitted so a
// stalled-stream catch path can leak block + slab + pool ownership until process exit with zero
// allocations and no fallback branch.
class reserved_abandon_slot {
 public:
  reserved_abandon_slot() : _slot{std::make_unique<pinned_host_slab_resource::allocation>()} {}

  void abandon(pinned_host_slab_resource::allocation& alloc) noexcept
  {
    if (alloc.empty() || !_slot) { return; }
    *_slot = std::move(alloc);
    (void)_slot.release();
  }

 private:
  std::unique_ptr<pinned_host_slab_resource::allocation> _slot;
};

void require_round_trip(pinned_host_slab_resource::allocation& alloc,
                        std::size_t block_index,
                        test_stream& stream,
                        std::uint8_t seed)
{
  auto const block = alloc.at(block_index);
  REQUIRE(block.data() != nullptr);
  auto const bytes = block.size();
  reserved_abandon_slot leak_slot;
  device_buffer device{bytes};
  test_event const event;
  bool copy_in_flight = false;
  try {
    auto* const host = reinterpret_cast<std::uint8_t*>(block.data());
    for (std::size_t i = 0; i < bytes; ++i) {
      host[i] = pattern_byte(i, seed);
    }
    CUCASCADE_CUDA_TRY(
      cudaMemcpyAsync(device.get(), host, bytes, cudaMemcpyHostToDevice, stream.get()));
    copy_in_flight = true;
    wait_for_event(event.get(), stream.get());
    copy_in_flight = false;
    std::memset(host, 0, bytes);
    CUCASCADE_CUDA_TRY(
      cudaMemcpyAsync(host, device.get(), bytes, cudaMemcpyDeviceToHost, stream.get()));
    copy_in_flight = true;
    wait_for_event(event.get(), stream.get());
    copy_in_flight = false;
    for (std::size_t i = 0; i < bytes; ++i) {
      if (host[i] != pattern_byte(i, seed)) { FAIL("round_trip mismatch at byte " << i); }
    }
  } catch (...) {
    if (copy_in_flight) {
      device.abandon();
      stream.abandon();
      leak_slot.abandon(alloc);
    }
    throw;
  }
}

void verify_kernel_increment(pinned_host_slab_resource::allocation& alloc,
                             test_stream& stream,
                             int seed_base)
{
  reserved_abandon_slot leak_slot;
  test_event const done;
  for (std::size_t b = 0; b < alloc.size(); ++b) {
    auto* const bytes = reinterpret_cast<std::uint8_t*>(alloc[b].data());
    auto const seed   = static_cast<std::uint8_t>(seed_base + static_cast<int>(b));
    for (std::size_t i = 0; i < alloc.block_size(); ++i) {
      bytes[i] = pattern_byte(i, seed);
    }
    CUCASCADE_CUDA_TRY(increment_bytes(bytes, alloc.block_size(), stream.get()));
    try {
      wait_for_event(done.get(), stream.get());
      CUCASCADE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    } catch (...) {
      stream.abandon();
      leak_slot.abandon(alloc);
      throw;
    }
    for (std::size_t i = 0; i < alloc.block_size(); ++i) {
      if (bytes[i] != static_cast<std::uint8_t>(pattern_byte(i, seed) + 1u)) {
        throw std::runtime_error{"kernel output mismatch on block " + std::to_string(b) + " byte " +
                                 std::to_string(i)};
      }
    }
  }
}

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

[[nodiscard]] CUcontext current_context()
{
  static auto const get_current = driver_function<PFN_cuCtxGetCurrent_v4000>("cuCtxGetCurrent");
  CUcontext context{};
  if (get_current(&context) != CUDA_SUCCESS) { throw std::runtime_error{"cuCtxGetCurrent failed"}; }
  return context;
}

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

[[nodiscard]] int visible_device_count()
{
  int device_count{};
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  return device_count;
}

[[nodiscard]] int require_multi_device()
{
  auto const device_count = visible_device_count();
  if (device_count < 2) {
    CUCASCADE_SKIP_MISSING_HARDWARE("needs at least two GPUs, found " << device_count);
  }
  return device_count;
}

[[nodiscard]] bool run_in_child_without_gpu_pool(char const* marker)
{
  using namespace std::chrono_literals;
  return cucascade::test::run_in_child(marker, 60s, {{"CUCASCADE_TEST_GPU_POOL_BYTES", "0"}});
}

class scoped_driver_api {
 public:
  explicit scoped_driver_api(cucascade::memory::detail::driver_api table) : _table{table}
  {
    cucascade::memory::detail::set_driver_api_for_testing(&_table);
  }
  ~scoped_driver_api() { cucascade::memory::detail::set_driver_api_for_testing(nullptr); }
  scoped_driver_api(scoped_driver_api const&)            = delete;
  scoped_driver_api& operator=(scoped_driver_api const&) = delete;

 private:
  cucascade::memory::detail::driver_api _table;
};

struct driver_fault_tracker {
  static inline std::atomic<std::size_t> retained_contexts{0};
  static inline std::atomic<std::size_t> released_contexts{0};
  static inline std::atomic<std::size_t> created_streams{0};
  static inline std::atomic<std::size_t> destroyed_streams{0};
  static inline std::atomic<int> fail_pop_call{0};
  static inline std::atomic<int> pop_calls{0};

  static void reset(int fail_pop_at = 0) noexcept
  {
    retained_contexts.store(0, std::memory_order_relaxed);
    released_contexts.store(0, std::memory_order_relaxed);
    created_streams.store(0, std::memory_order_relaxed);
    destroyed_streams.store(0, std::memory_order_relaxed);
    fail_pop_call.store(fail_pop_at, std::memory_order_relaxed);
    pop_calls.store(0, std::memory_order_relaxed);
  }

  [[nodiscard]] static cucascade::memory::detail::driver_api make_counting_table()
  {
    auto table                   = cucascade::memory::detail::loaded_driver_api("pinned_host_slab");
    table.retain_primary_context = [](CUcontext* pctx, CUdevice dev) -> CUresult {
      auto const st = cucascade::memory::detail::loaded_driver_api("pinned_host_slab")
                        .retain_primary_context(pctx, dev);
      if (st == CUDA_SUCCESS) { retained_contexts.fetch_add(1, std::memory_order_relaxed); }
      return st;
    };
    table.release_primary_context = [](CUdevice dev) -> CUresult {
      auto const st = cucascade::memory::detail::loaded_driver_api("pinned_host_slab")
                        .release_primary_context(dev);
      if (st == CUDA_SUCCESS) { released_contexts.fetch_add(1, std::memory_order_relaxed); }
      return st;
    };
    table.create_stream = [](CUstream* pstream, unsigned int flags) -> CUresult {
      auto const st = cucascade::memory::detail::loaded_driver_api("pinned_host_slab")
                        .create_stream(pstream, flags);
      if (st == CUDA_SUCCESS) { created_streams.fetch_add(1, std::memory_order_relaxed); }
      return st;
    };
    table.destroy_stream = [](CUstream stream) -> CUresult {
      auto const st =
        cucascade::memory::detail::loaded_driver_api("pinned_host_slab").destroy_stream(stream);
      if (st == CUDA_SUCCESS) { destroyed_streams.fetch_add(1, std::memory_order_relaxed); }
      return st;
    };
    table.pop_current_context = [](CUcontext* pctx) -> CUresult {
      auto const st =
        cucascade::memory::detail::loaded_driver_api("pinned_host_slab").pop_current_context(pctx);
      auto const call = pop_calls.fetch_add(1, std::memory_order_relaxed) + 1;
      if (st == CUDA_SUCCESS && call == fail_pop_call.load(std::memory_order_relaxed)) {
        return CUDA_ERROR_INVALID_CONTEXT;
      }
      return st;
    };
    return table;
  }
};

}  // namespace

TEST_CASE("Slab validates constructor configuration before touching CUDA", "[pinned_host_slab]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  SECTION("invalid block_alignment throws logic_error")
  {
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4096, {.block_alignment = 0}}),
                    cucascade::logic_error);
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4096, {.block_alignment = 128}}),
                    cucascade::logic_error);
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4096, {.block_alignment = 768}}),
                    cucascade::logic_error);
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4000, {.block_alignment = 4000}}),
                    cucascade::logic_error);
  }

  SECTION("invalid block_size throws logic_error")
  {
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 0}), cucascade::logic_error);
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 2048}), cucascade::logic_error);
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4096 + 256}), cucascade::logic_error);
  }

  SECTION("invalid blocks_per_chunk or chunk size overflow throws logic_error")
  {
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, 4096, {.blocks_per_chunk = 0}}),
                    cucascade::logic_error);
    constexpr auto max_aligned = (std::numeric_limits<std::size_t>::max() / 4096) * 4096;
    CHECK_THROWS_AS((pinned_host_slab_resource{pool, max_aligned, {.blocks_per_chunk = 2}}),
                    cucascade::logic_error);
  }

  SECTION("config validation fails on a contextless thread without setting a CUDA context")
  {
    std::exception_ptr failure;
    bool logic_error_thrown    = false;
    bool context_remained_null = false;
    std::thread{[&] {
      try {
        if (current_context() != nullptr) {
          throw std::runtime_error{"fresh thread unexpectedly had a CUDA context"};
        }
        try {
          (void)pinned_host_slab_resource{pool, 0};
        } catch (cucascade::logic_error const&) {
          logic_error_thrown = true;
        }
        context_remained_null = (current_context() == nullptr);
      } catch (...) {
        failure = std::current_exception();
      }
    }}.join();
    if (failure) { std::rethrow_exception(failure); }
    CHECK(logic_error_thrown);
    CHECK(context_remained_null);
  }

  SECTION("valid boundary configurations succeed and expose immutable geometry")
  {
    pinned_host_slab_resource min_align{pool, 256, {.blocks_per_chunk = 1, .block_alignment = 256}};
    CHECK(min_align.block_size() == 256);
    CHECK(min_align.chunk_bytes() == 256);
    CHECK(min_align.total_blocks() == 0);
    CHECK(min_align.free_blocks() == 0);
    CHECK(min_align.allocated_blocks() == 0);
    CHECK(min_align.peak_allocated_blocks() == 0);

    pinned_host_slab_resource large_align{
      pool, 16384, {.blocks_per_chunk = 4, .block_alignment = 8192}};
    CHECK(large_align.block_size() == 16384);
    CHECK(large_align.chunk_bytes() == 65536);
  }
}

TEST_CASE("Slab constructor private-stream failures throw cuda_error with pinned_host_slab prefix",
          "[pinned_host_slab]")
{
  pinned_host_pool_memory_resource const pool{test_numa_node, pool_limit};

  struct case_outcome {
    std::string message;
    std::size_t retained{0};
    std::size_t released{0};
    std::size_t created{0};
    std::size_t destroyed{0};
    bool stayed_contextless{false};
    cudaError_t sticky_error{cudaSuccess};
  };

  auto const run_failing_ctor = [&](cucascade::memory::detail::driver_api const& table,
                                    int fail_pop_at = 0) {
    driver_fault_tracker::reset(fail_pop_at);
    scoped_driver_api const guard{table};

    case_outcome out;
    std::exception_ptr unexpected;
    std::thread{[&] {
      try {
        if (current_context() != nullptr) {
          throw std::runtime_error{"fresh thread started with a CUDA context"};
        }
        try {
          (void)pinned_host_slab_resource{pool, 4096};
          throw std::runtime_error{"expected pinned_host_slab_resource construction to throw"};
        } catch (cucascade::cuda_error const& err) {
          out.message = err.what();
        }
        out.retained           = driver_fault_tracker::retained_contexts.load();
        out.released           = driver_fault_tracker::released_contexts.load();
        out.created            = driver_fault_tracker::created_streams.load();
        out.destroyed          = driver_fault_tracker::destroyed_streams.load();
        out.stayed_contextless = (current_context() == nullptr);
        out.sticky_error       = cudaGetLastError();
      } catch (...) {
        unexpected = std::current_exception();
      }
    }}.join();
    if (unexpected) { std::rethrow_exception(unexpected); }
    return out;
  };

  SECTION("cuDeviceGet failure in public slab constructor")
  {
    auto table       = driver_fault_tracker::make_counting_table();
    table.get_device = [](CUdevice*, int) -> CUresult { return CUDA_ERROR_INVALID_DEVICE; };
    auto const out   = run_failing_ctor(table);
    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.retained == 0);
    CHECK(out.released == 0);
    CHECK(out.created == 0);
    CHECK(out.destroyed == 0);
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
  }

  SECTION("cuDevicePrimaryCtxRetain failure in public slab constructor")
  {
    auto table                   = driver_fault_tracker::make_counting_table();
    table.retain_primary_context = [](CUcontext*, CUdevice) -> CUresult {
      return CUDA_ERROR_OUT_OF_MEMORY;
    };
    auto const out = run_failing_ctor(table);
    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.retained == 0);
    CHECK(out.released == 0);
    CHECK(out.created == 0);
    CHECK(out.destroyed == 0);
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
  }

  SECTION("cuCtxPushCurrent failure releases retained primary context")
  {
    auto table                 = driver_fault_tracker::make_counting_table();
    table.push_current_context = [](CUcontext) -> CUresult { return CUDA_ERROR_INVALID_CONTEXT; };
    auto const out             = run_failing_ctor(table);
    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.retained == 1);
    CHECK(out.released == 1);
    CHECK(out.created == 0);
    CHECK(out.destroyed == 0);
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
  }

  SECTION("cuStreamCreate failure restores context and releases retained primary context")
  {
    auto table          = driver_fault_tracker::make_counting_table();
    table.create_stream = [](CUstream*, unsigned int) -> CUresult {
      return CUDA_ERROR_OUT_OF_MEMORY;
    };
    auto const out = run_failing_ctor(table);
    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.retained == 1);
    CHECK(out.released == 1);
    CHECK(out.created == 0);
    CHECK(out.destroyed == 0);
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
  }

  SECTION("cuCtxPopCurrent failure destroys stream and releases retained primary context")
  {
    auto const table = driver_fault_tracker::make_counting_table();
    auto const out   = run_failing_ctor(table, 1);
    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.retained == 1);
    CHECK(out.released == 1);
    CHECK(out.created == 1);
    CHECK(out.destroyed == 1);
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
  }

  CHECK(pool.allocated_bytes() == 0);
}

TEST_CASE(
  "Private-stream setup with no visible devices throws cuda_error with pinned_host_slab prefix",
  "[pinned_host_slab]")
{
  using namespace std::chrono_literals;
  if (cucascade::test::run_in_child(
        "CUCASCADE_PINNED_HOST_SLAB_NO_DEVICE_CHILD",
        60s,
        {{"CUDA_VISIBLE_DEVICES", "-1"}, {"CUCASCADE_TEST_GPU_POOL_BYTES", "0"}})) {
    return;
  }

  CHECK_THROWS_WITH((cucascade::memory::detail::private_stream{0, "pinned_host_slab"}),
                    Catch::Matchers::StartsWith("pinned_host_slab: "));
  CHECK_THROWS_AS((cucascade::memory::detail::private_stream{0, "pinned_host_slab"}),
                  cucascade::cuda_error);
}

TEST_CASE("Chunk growth context-switch and context-restore failures roll back and throw bad_alloc",
          "[pinned_host_slab]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

  SECTION("context push failure throws rmm::bad_alloc without allocating or committing a chunk")
  {
    auto table                 = driver_fault_tracker::make_counting_table();
    table.push_current_context = [](CUcontext) -> CUresult { return CUDA_ERROR_INVALID_CONTEXT; };
    driver_fault_tracker::reset();

    std::string message;
    bool stayed_contextless = false;
    std::exception_ptr unexpected;
    {
      scoped_driver_api const guard{table};
      std::thread{[&] {
        try {
          if (current_context() != nullptr) {
            throw std::runtime_error{"fresh thread started with a CUDA context"};
          }
          try {
            (void)slab.allocate_blocks(4096);
            throw std::runtime_error{"expected allocate_blocks to throw rmm::bad_alloc"};
          } catch (rmm::bad_alloc const& err) {
            message = err.what();
          }
          stayed_contextless = (current_context() == nullptr);
        } catch (...) {
          unexpected = std::current_exception();
        }
      }}.join();
    }
    if (unexpected) { std::rethrow_exception(unexpected); }

    CHECK_THAT(message,
               Catch::Matchers::ContainsSubstring(
                 "pinned_host_slab: switch to the private stream's context"));
    CHECK(stayed_contextless);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);
  }

  SECTION("context restore failure rolls back raw chunk, throws rmm::bad_alloc, and allows retry")
  {
    auto const table = driver_fault_tracker::make_counting_table();
    driver_fault_tracker::reset(1);

    std::string message;
    bool stayed_contextless = false;
    std::exception_ptr unexpected;
    {
      scoped_driver_api const guard{table};
      std::thread{[&] {
        try {
          if (current_context() != nullptr) {
            throw std::runtime_error{"fresh thread started with a CUDA context"};
          }
          try {
            (void)slab.allocate_blocks(4096);
            throw std::runtime_error{"expected allocate_blocks to throw rmm::bad_alloc"};
          } catch (rmm::bad_alloc const& err) {
            message = err.what();
          }
          stayed_contextless = (current_context() == nullptr);
        } catch (...) {
          unexpected = std::current_exception();
        }
      }}.join();
    }
    if (unexpected) { std::rethrow_exception(unexpected); }

    CHECK_THAT(
      message,
      Catch::Matchers::ContainsSubstring("pinned_host_slab: restore the calling thread's context"));
    CHECK(stayed_contextless);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);

    // Once the fault is cleared, a subsequent allocation grows and succeeds normally.
    auto ok = slab.allocate_blocks(4096);
    REQUIRE(ok.size() == 1);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.allocated_blocks() == 1);
    CHECK(slab.peak_allocated_blocks() == 1);
  }
}

TEST_CASE("Pre-reserved timeout abandon slot retains slab and pool under zero-allocation OOM",
          "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_ABANDON_OOM_CHILD")) { return; }

  std::optional<pinned_host_pool_memory_resource> pool{std::in_place, test_numa_node, pool_limit};
  std::optional<pinned_host_slab_resource> slab{
    std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

  auto alloc = slab->allocate_blocks(4096);
  REQUIRE(alloc.size() == 1);
  auto const expected_pool_bytes = pool->allocated_bytes();
  REQUIRE(expected_pool_bytes > 0);

  reserved_abandon_slot leak_slot;
  std::size_t abandon_allocs = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    counter.fail_from(1);
    leak_slot.abandon(alloc);
    abandon_allocs = counter.count();
  }

  CHECK(abandon_allocs == 0);
  CHECK(alloc.empty());
  CHECK(alloc.block_size() == 0);

  // Destroying the caller's `alloc` and `slab` handles must NOT run `~impl()` or free the chunk.
  slab.reset();
  CHECK(pool->allocated_bytes() == expected_pool_bytes);
}

TEST_CASE(
  "Slab handle copies compare equal and unused teardown leaves contextless threads untouched",
  "[pinned_host_slab]")
{
  static_assert(std::is_nothrow_copy_constructible_v<pinned_host_slab_resource>);
  static_assert(std::is_nothrow_copy_assignable_v<pinned_host_slab_resource>);
  static_assert(std::is_nothrow_move_constructible_v<pinned_host_slab_resource>);
  static_assert(std::is_nothrow_move_assignable_v<pinned_host_slab_resource>);

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  pinned_host_slab_resource slab_a{pool, 4096, {.blocks_per_chunk = 8}};
  pinned_host_slab_resource slab_a_copy = slab_a;
  pinned_host_slab_resource const slab_b{pool, 8192, {.blocks_per_chunk = 8}};

  CHECK(slab_a == slab_a_copy);
  CHECK(slab_a != slab_b);

  // Move-constructing transfers identity cleanly; moved-from handles can be destroyed or
  // reassigned without issue.
  pinned_host_slab_resource moved_from_a = std::move(slab_a);
  CHECK(moved_from_a == slab_a_copy);
  CHECK(moved_from_a != slab_b);
  {
    pinned_host_slab_resource transient_copy = slab_a_copy;
    pinned_host_slab_resource sink_move      = std::move(transient_copy);
    CHECK(sink_move == moved_from_a);
  }  // `transient_copy` is destroyed in its moved-from state here.

  slab_a = slab_b;
  CHECK(slab_a == slab_b);
  CHECK(slab_a != moved_from_a);
  slab_a_copy = std::move(moved_from_a);
  CHECK(slab_a_copy != slab_b);
  auto reassigned_alloc = slab_a.allocate_blocks(8192);
  CHECK(reassigned_alloc.size() == 1);
  CHECK(reassigned_alloc.block_size() == 8192);

  std::exception_ptr failure;
  bool context_remained_null = false;
  std::thread{[&] {
    try {
      if (current_context() != nullptr) {
        throw std::runtime_error{"fresh thread unexpectedly had a CUDA context"};
      }
      {
        pinned_host_slab_resource unused_slab{pool, 4096, {.blocks_per_chunk = 4}};
        if (current_context() != nullptr) {
          throw std::runtime_error{"slab construction polluted thread CUDA context"};
        }
      }
      context_remained_null = (current_context() == nullptr);
    } catch (...) {
      failure = std::current_exception();
    }
  }}.join();
  if (failure) { std::rethrow_exception(failure); }
  CHECK(context_remained_null);
}

TEST_CASE("block_handle and allocation RAII lifecycle, spans, moves, and pool lifetime",
          "[pinned_host_slab]")
{
  static_assert(std::is_trivially_copyable_v<pinned_host_slab_resource::block_handle>);
  static_assert(std::is_nothrow_default_constructible_v<pinned_host_slab_resource::allocation>);
  static_assert(std::is_nothrow_move_constructible_v<pinned_host_slab_resource::allocation>);
  static_assert(std::is_nothrow_move_assignable_v<pinned_host_slab_resource::allocation>);

  pinned_host_slab_resource::block_handle const default_handle{};
  CHECK(default_handle.data() == nullptr);

  pinned_host_slab_resource::allocation default_alloc{};
  CHECK(default_alloc.empty());
  CHECK(default_alloc.size() == 0);
  CHECK(default_alloc.size_bytes() == 0);
  CHECK(default_alloc.block_size() == 0);
  CHECK(default_alloc.blocks().empty());
  CHECK_THROWS_AS(default_alloc.at(0), std::out_of_range);

  SECTION("allocate_blocks(0) returns empty allocation retaining slab block_size without growing")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 8}};

    auto zero_alloc = slab.allocate_blocks(0);
    CHECK(zero_alloc.empty());
    CHECK(zero_alloc.size() == 0);
    CHECK(zero_alloc.size_bytes() == 0);
    CHECK(zero_alloc.block_size() == 4096);
    CHECK_THROWS_AS(zero_alloc.at(0), std::out_of_range);
    CHECK(slab.total_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
  }

  SECTION("single-chunk allocation, spans, move construction, move assignment, and teardown")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    {
      pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 8, .block_alignment = 4096}};

      // 8193 bytes rounds up to 3 blocks of 4096 bytes.
      auto alloc = slab.allocate_blocks(8193);
      REQUIRE_FALSE(alloc.empty());
      REQUIRE(alloc.size() == 3);
      CHECK(alloc.block_size() == 4096);
      CHECK(alloc.size_bytes() == 3 * 4096);
      CHECK(slab.total_blocks() == 8);
      CHECK(slab.allocated_blocks() == 3);
      CHECK(slab.free_blocks() == 5);
      CHECK(slab.peak_allocated_blocks() == 3);
      // 1 chunk of 8 * 4096 + (4096 - 256) = 36608 raw bytes in the pool.
      CHECK(pool.allocated_bytes() == 8 * 4096 + (4096 - 256));

      for (std::size_t i = 0; i < alloc.size(); ++i) {
        auto const span_op = alloc[i];
        auto const span_at = alloc.at(i);
        REQUIRE(alloc.blocks()[i].data() != nullptr);
        CHECK(span_op.data() == alloc.blocks()[i].data());
        CHECK(span_op.size() == 4096);
        CHECK(span_at.data() == alloc.blocks()[i].data());
        CHECK(span_at.size() == 4096);
        span_op[0] = static_cast<std::byte>(i + 1);
      }
      CHECK_THROWS_AS(alloc.at(3), std::out_of_range);

      // Move construction leaves source empty with block_size() == 0.
      auto moved = std::move(alloc);
      CHECK(alloc.empty());
      CHECK(alloc.size() == 0);
      CHECK(alloc.size_bytes() == 0);
      CHECK(alloc.block_size() == 0);
      CHECK(moved.size() == 3);
      CHECK(moved.block_size() == 4096);
      CHECK(slab.allocated_blocks() == 3);

      // Self-move assignment is a safe no-op.
      auto* const self_ptr = &moved;
      moved                = std::move(*self_ptr);
      CHECK(moved.size() == 3);
      CHECK(moved.block_size() == 4096);
      CHECK(slab.allocated_blocks() == 3);

      // Move-assigning over a non-empty allocation returns its blocks immediately.
      auto second = slab.allocate_blocks(2 * 4096);
      CHECK(slab.allocated_blocks() == 5);
      CHECK(slab.peak_allocated_blocks() == 5);

      second = std::move(moved);
      CHECK(moved.empty());
      CHECK(moved.block_size() == 0);
      CHECK(second.size() == 3);
      CHECK(slab.allocated_blocks() == 3);
      CHECK(slab.free_blocks() == 5);
      CHECK(slab.peak_allocated_blocks() == 5);
    }

    // Slab teardown drops pool.allocated_bytes() immediately and pool.used_bytes() after sync.
    CHECK(pool.allocated_bytes() == 0);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(pool.used_bytes() == 0);
  }

  SECTION("sole-owner lifetime across slab handle and all allocation states")
  {
    // (a) Only a pinned_host_slab_resource handle outliving pool.
    {
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

      pool.reset();

      auto alloc = slab->allocate_blocks(4096);
      REQUIRE(alloc.size() == 1);
      test_stream stream;
      require_round_trip(alloc, 0, stream, 0x41);
      alloc = {};
      CHECK(slab->total_blocks() == 4);
      CHECK(slab->free_blocks() == 4);
      slab.reset();
    }

    // (b) Only an allocation from allocate_blocks(0) outliving all pool and slab handles.
    {
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

      auto zero_alloc = slab->allocate_blocks(0);
      pool.reset();
      slab.reset();

      CHECK(zero_alloc.empty());
      CHECK(zero_alloc.size() == 0);
      CHECK(zero_alloc.block_size() == 4096);
    }
    {
      // Also verify with a live chunk that zero_alloc retains impl past slab.reset() and then
      // cleanly tears down both impl and pool as sole owner after pool.reset().
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};
      {
        auto warm = slab->allocate_blocks(4096);
        REQUIRE(warm.size() == 1);
      }
      REQUIRE(pool->allocated_bytes() > 0);

      auto zero_alloc = slab->allocate_blocks(0);
      slab.reset();
      CHECK(pool->allocated_bytes() > 0);
      pool.reset();

      CHECK(zero_alloc.empty());
      CHECK(zero_alloc.block_size() == 4096);
    }

    // (c) Only a non-empty allocation outliving all pool and slab handles.
    {
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

      auto live_alloc = slab->allocate_blocks(2 * 4096);
      REQUIRE(live_alloc.size() == 2);
      pool.reset();
      slab.reset();

      test_stream stream;
      require_round_trip(live_alloc, 0, stream, 0x5A);
      require_round_trip(live_alloc, 1, stream, 0xA5);
    }

    // (d) Only a post-release_blocks() allocation outliving all pool and slab handles.
    {
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

      auto released_alloc = slab->allocate_blocks(2 * 4096);
      auto handles        = released_alloc.release_blocks();
      REQUIRE(handles.size() == 2);
      slab->return_blocks(handles);
      REQUIRE(slab->allocated_blocks() == 0);
      REQUIRE(slab->free_blocks() == slab->total_blocks());

      pool.reset();
      slab.reset();

      CHECK(released_alloc.empty());
      CHECK(released_alloc.size() == 0);
      CHECK(released_alloc.block_size() == 4096);
    }
    {
      // Also verify via pool->allocated_bytes() before pool.reset() that released_alloc alone
      // retains impl and its live chunk after slab.reset(), then destroys cleanly as sole owner.
      std::optional<pinned_host_pool_memory_resource> pool{
        std::in_place, test_numa_node, pool_limit};
      std::optional<pinned_host_slab_resource> slab{
        std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

      auto released_alloc = slab->allocate_blocks(2 * 4096);
      auto handles        = released_alloc.release_blocks();
      slab->return_blocks(handles);

      slab.reset();
      CHECK(pool->allocated_bytes() > 0);
      pool.reset();

      CHECK(released_alloc.empty());
      CHECK(released_alloc.block_size() == 4096);
    }
  }
}

TEST_CASE("release_blocks, return_blocks, shared slab copies, and lowest-index-first placement",
          "[pinned_host_slab]")
{
  SECTION(
    "release_blocks detaches handles while retaining slab lifetime and return_blocks accepts "
    "arbitrary order")
  {
    std::optional<pinned_host_pool_memory_resource> pool{std::in_place, test_numa_node, pool_limit};
    std::optional<pinned_host_slab_resource> slab{
      std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};
    pinned_host_slab_resource slab_copy = *slab;

    // Empty return_blocks is a no-op.
    slab->return_blocks({});

    auto a1 = slab->allocate_blocks(3 * 4096);
    auto a2 = slab_copy.allocate_blocks(3 * 4096);
    CHECK(slab->total_blocks() == 8);
    CHECK(slab->allocated_blocks() == 6);
    CHECK(slab->free_blocks() == 2);
    CHECK(slab_copy.peak_allocated_blocks() == 6);

    auto h1 = a1.release_blocks();
    auto h2 = a2.release_blocks();
    REQUIRE(h1.size() == 3);
    REQUIRE(h2.size() == 3);
    CHECK(a1.empty());
    CHECK(a1.size() == 0);
    CHECK(a1.block_size() == 4096);
    CHECK(slab->allocated_blocks() == 6);

    // Post-release_blocks allocation still retains slab and pool when caller handles are reset.
    pool.reset();
    slab.reset();
    for (auto const& h : h1) {
      h.data()[0] = std::byte{0x33};
    }

    // Return handles in interleaved / reversed groupings through the copied slab handle.
    std::vector<pinned_host_slab_resource::block_handle> batch_a{h2[2], h1[0], h2[0]};
    std::vector<pinned_host_slab_resource::block_handle> batch_b{h1[2], h2[1], h1[1]};
    slab_copy.return_blocks(batch_a);
    CHECK(slab_copy.allocated_blocks() == 3);
    CHECK(slab_copy.free_blocks() == 5);

    slab_copy.return_blocks(batch_b);
    CHECK(slab_copy.allocated_blocks() == 0);
    CHECK(slab_copy.free_blocks() == 8);
    CHECK(slab_copy.total_blocks() == 8);
    CHECK(slab_copy.peak_allocated_blocks() == 6);
  }

  SECTION("distinct slabs on one pool use independent block sizes within shared pool budget")
  {
    // Budget for one 4 KiB * 4 chunk (16384 + 3840 = 20224) + one 8 KiB * 2 chunk (16384 + 3840 =
    // 20224).
    constexpr std::size_t two_slab_budget = 2 * (16384 + (4096 - 256));
    pinned_host_pool_memory_resource pool{test_numa_node, two_slab_budget};
    pinned_host_slab_resource slab_4k{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};
    pinned_host_slab_resource slab_8k{pool, 8192, {.blocks_per_chunk = 2, .block_alignment = 4096}};

    auto a4 = slab_4k.allocate_blocks(4096);
    auto a8 = slab_8k.allocate_blocks(8192);
    CHECK(a4.block_size() == 4096);
    CHECK(a8.block_size() == 8192);
    CHECK(pool.allocated_bytes() == two_slab_budget);
    CHECK(slab_4k.allocated_blocks() == 1);
    CHECK(slab_8k.allocated_blocks() == 1);
  }

  SECTION(
    "lowest-index-first placement draws from chunk 0 before chunk 1 and across 64-chunk word "
    "boundaries")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    auto chunk0 = slab.allocate_blocks(4 * 4096);
    auto chunk1 = slab.allocate_blocks(4 * 4096);
    REQUIRE(slab.total_blocks() == 8);
    REQUIRE(slab.free_blocks() == 0);

    std::set<std::byte*> chunk0_ptrs;
    for (auto const& h : chunk0.blocks()) {
      chunk0_ptrs.insert(h.data());
    }
    std::set<std::byte*> chunk1_ptrs;
    for (auto const& h : chunk1.blocks()) {
      chunk1_ptrs.insert(h.data());
    }

    auto c0_handles = chunk0.release_blocks();
    auto c1_handles = chunk1.release_blocks();

    // Return 1 block in chunk 1 first, then 1 block in chunk 0.
    slab.return_blocks(std::span{&c1_handles[2], 1});
    slab.return_blocks(std::span{&c0_handles[1], 1});
    CHECK(slab.free_blocks() == 2);

    // Subsequent 1-block allocation must draw from chunk 0 before chunk 1.
    auto next_one = slab.allocate_blocks(4096);
    REQUIRE(next_one.size() == 1);
    CHECK(chunk0_ptrs.contains(next_one.blocks()[0].data()));

    // Next 1-block allocation draws the remaining free block in chunk 1.
    auto second_one = slab.allocate_blocks(4096);
    REQUIRE(second_one.size() == 1);
    CHECK(chunk1_ptrs.contains(second_one.blocks()[0].data()));

    // Return remaining detached handles so slab drains cleanly.
    slab.return_blocks(std::span{&c0_handles[0], 1});
    slab.return_blocks(std::span{&c0_handles[2], 2});
    slab.return_blocks(std::span{&c1_handles[0], 2});
    slab.return_blocks(std::span{&c1_handles[3], 1});

    // Multi-word bitmap check: 70 chunks of 1 block each cross word 0 (0..63) and word 1 (64..69).
    pinned_host_slab_resource many_chunks_slab{
      pool, 4096, {.blocks_per_chunk = 1, .block_alignment = 256}};
    auto all_seventy = many_chunks_slab.allocate_blocks(70 * 4096);
    REQUIRE(all_seventy.size() == 70);
    auto seventy_handles = all_seventy.release_blocks();

    // Return slot 66 first (word 1), then slot 5 (word 0).
    many_chunks_slab.return_blocks(std::span{&seventy_handles[66], 1});
    many_chunks_slab.return_blocks(std::span{&seventy_handles[5], 1});

    auto pick_word0 = many_chunks_slab.allocate_blocks(4096);
    auto pick_word1 = many_chunks_slab.allocate_blocks(4096);
    CHECK(pick_word0.blocks()[0].data() == seventy_handles[5].data());
    CHECK(pick_word1.blocks()[0].data() == seventy_handles[66].data());

    for (std::size_t i = 0; i < seventy_handles.size(); ++i) {
      if (i == 5 || i == 66) { continue; }
      many_chunks_slab.return_blocks(std::span{&seventy_handles[i], 1});
    }
  }
}

TEST_CASE("Block alignments, disjoint ownership, DMA round-trips, and GPU kernel access",
          "[pinned_host_slab]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  SECTION("every block pointer satisfies block_alignment at 256, 4096, and 65536 across chunks")
  {
    for (std::size_t const alignment : {std::size_t{256}, std::size_t{4096}, std::size_t{65536}}) {
      INFO("alignment=" << alignment);
      auto const block_bytes = alignment * 2;
      pinned_host_slab_resource slab{
        pool, block_bytes, {.blocks_per_chunk = 4, .block_alignment = alignment}};

      // Allocate 3 chunks (12 blocks).
      auto alloc = slab.allocate_blocks(12 * block_bytes);
      REQUIRE(alloc.size() == 12);
      auto const expected_raw_chunk = slab.chunk_bytes() + (alignment - 256);
      CHECK(pool.allocated_bytes() == 3 * expected_raw_chunk);

      for (std::size_t i = 0; i < alloc.size(); ++i) {
        auto const addr = reinterpret_cast<std::uintptr_t>(alloc.blocks()[i].data());
        CHECK((addr % alignment) == 0);
      }
    }
  }

  SECTION("distinct per-block patterns across allocations and chunks prove disjoint ownership")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    std::vector<pinned_host_slab_resource::allocation> allocations;
    for (std::size_t a = 0; a < 4; ++a) {
      allocations.push_back(slab.allocate_blocks(3 * 4096));
    }
    REQUIRE(slab.total_blocks() == 12);
    REQUIRE(slab.allocated_blocks() == 12);

    std::uint8_t seed = 1;
    for (auto const& alloc : allocations) {
      for (std::size_t b = 0; b < alloc.size(); ++b) {
        auto const span = alloc[b];
        for (std::size_t i = 0; i < span.size(); ++i) {
          span[i] = static_cast<std::byte>(pattern_byte(i, seed));
        }
        ++seed;
      }
    }

    seed = 1;
    for (auto const& alloc : allocations) {
      for (std::size_t b = 0; b < alloc.size(); ++b) {
        auto const span = alloc[b];
        for (std::size_t i = 0; i < span.size(); ++i) {
          if (span[i] != static_cast<std::byte>(pattern_byte(i, seed))) {
            FAIL("block corruption at seed=" << static_cast<int>(seed) << " byte=" << i);
          }
        }
        ++seed;
      }
    }
  }

  SECTION(
    "cudaMemcpyAsync round-trip and GPU kernel increment_bytes work on each configured device")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};
    auto alloc = slab.allocate_blocks(6 * 4096);
    REQUIRE(alloc.size() == 6);

    test_stream copy_stream;
    for (std::size_t i = 0; i < alloc.size(); ++i) {
      require_round_trip(alloc, i, copy_stream, static_cast<std::uint8_t>(i + 10));
    }

    for (int const device : pool.accessing_devices()) {
      INFO("device=" << device);
      current_device_guard const dev_guard{device};
      test_stream kernel_stream;
      REQUIRE_NOTHROW(verify_kernel_increment(alloc, kernel_stream, device * 17 + 1));
    }
  }

  SECTION(
    "chunk growth, return_blocks, and teardown leave a contextless thread without a CUDA context")
  {
    std::exception_ptr failure;
    bool stayed_contextless = false;
    std::thread{[&] {
      try {
        if (current_context() != nullptr) {
          throw std::runtime_error{"fresh thread started with a CUDA context"};
        }
        {
          pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};
          if (current_context() != nullptr) {
            throw std::runtime_error{"slab construction set a CUDA context"};
          }
          auto alloc = slab.allocate_blocks(5 * 4096);
          if (current_context() != nullptr) {
            throw std::runtime_error{"chunk growth set a CUDA context"};
          }
          auto handles = alloc.release_blocks();
          slab.return_blocks(handles);
          if (current_context() != nullptr) {
            throw std::runtime_error{"return_blocks set a CUDA context"};
          }
        }
        stayed_contextless = (current_context() == nullptr);
      } catch (...) {
        failure = std::current_exception();
      }
    }}.join();
    if (failure) { std::rethrow_exception(failure); }
    CHECK(stayed_contextless);
  }
}

TEST_CASE("Slab on a pool narrowed to device 1 never activates device 0 or pollutes caller context",
          "[pinned_host_slab][.multi-device]")
{
  (void)require_multi_device();
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_DEVICE_1_ONLY_CHILD")) { return; }

  REQUIRE_FALSE(primary_context_active(0));
  REQUIRE(current_context() == nullptr);

  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit, {.accessing_devices = {1}}};
    CHECK_FALSE(primary_context_active(0));
    CHECK(primary_context_active(1));
    CHECK(current_context() == nullptr);

    {
      pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};
      CHECK_FALSE(primary_context_active(0));
      CHECK(current_context() == nullptr);

      auto alloc = slab.allocate_blocks(6 * 4096);
      REQUIRE(alloc.size() == 6);
      CHECK_FALSE(primary_context_active(0));
      CHECK(current_context() == nullptr);

      // Verify GPU kernel access on device 1 from a worker thread so the main thread remains
      // completely contextless throughout the slab lifecycle.
      std::exception_ptr worker_failure;
      std::thread{[&] {
        try {
          CUCASCADE_CUDA_TRY(cudaSetDevice(1));
          test_stream stream;
          verify_kernel_increment(alloc, stream, 21);
        } catch (...) {
          worker_failure = std::current_exception();
        }
      }}.join();
      if (worker_failure) { std::rethrow_exception(worker_failure); }

      CHECK_FALSE(primary_context_active(0));
      CHECK(current_context() == nullptr);

      auto handles = alloc.release_blocks();
      slab.return_blocks(handles);
      CHECK(slab.allocated_blocks() == 0);
      CHECK_FALSE(primary_context_active(0));
      CHECK(current_context() == nullptr);
    }

    CHECK(pool.allocated_bytes() == 0);
    CHECK_FALSE(primary_context_active(0));
    CHECK(current_context() == nullptr);
  }

  CHECK_FALSE(primary_context_active(0));
  CHECK(current_context() == nullptr);
}

TEST_CASE("Scripted counter sequence and mid-growth pool OOM rollback", "[pinned_host_slab]")
{
  SECTION("scripted sequence tracks free, total, allocated, and peak_allocated_blocks")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

    CHECK(slab.block_size() == 4096);
    CHECK(slab.chunk_bytes() == 16384);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);

    // Step 1: 1 byte -> 1 block (grows chunk 0 -> 4 total).
    auto a = slab.allocate_blocks(1);
    CHECK(a.size() == 1);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 3);
    CHECK(slab.allocated_blocks() == 1);
    CHECK(slab.peak_allocated_blocks() == 1);

    // Step 2: 5 * 4096 bytes -> 5 blocks (takes 3 from chunk 0 + grows chunk 1 -> 8 total).
    auto b = slab.allocate_blocks(5 * 4096);
    CHECK(b.size() == 5);
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 2);
    CHECK(slab.allocated_blocks() == 6);
    CHECK(slab.peak_allocated_blocks() == 6);

    // Step 3: release `a` via destruction -> allocated drops to 5, peak stays 6.
    a = {};
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 3);
    CHECK(slab.allocated_blocks() == 5);
    CHECK(slab.peak_allocated_blocks() == 6);

    // Step 4: allocate 2 blocks -> allocated reaches 7, new peak 7, no new chunk grown.
    auto c = slab.allocate_blocks(2 * 4096);
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 1);
    CHECK(slab.allocated_blocks() == 7);
    CHECK(slab.peak_allocated_blocks() == 7);

    // Step 5: drop `b` and `c` -> all 8 blocks free, peak remains 7.
    b = {};
    c = {};
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 8);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 7);
  }

  SECTION(
    "strong guarantee on mid-call pool OOM retains committed chunk 0 free with peak unchanged")
  {
    // Size pool so `needed_blocks <= max_pool_bytes / block_size` passes pre-lock check for 8
    // blocks (8 * 4096 = 32768), while raw_chunk_bytes = 16384 + (4096 - 256) = 20224 allows only
    // 1 chunk (2 * 20224 = 40448 > 36864).
    constexpr std::size_t one_chunk_raw  = (4 * 4096) + (4096 - 256);  // 20224
    constexpr std::size_t tight_pool_cap = 36864;                      // >= 8*4096, < 2*20224
    pinned_host_pool_memory_resource pool{test_numa_node, tight_pool_cap};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

    CHECK_THROWS_AS((void)slab.allocate_blocks(8 * 4096), rmm::out_of_memory);

    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 4);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);
    CHECK(pool.allocated_bytes() == one_chunk_raw);

    // Subsequent 1-chunk request succeeds from the retained chunk without growing again.
    auto ok = slab.allocate_blocks(4 * 4096);
    REQUIRE(ok.size() == 4);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 0);
    CHECK(slab.allocated_blocks() == 4);
    CHECK(slab.peak_allocated_blocks() == 4);
  }
}

TEST_CASE("Pre-lock OOM fast-fail rejects over-limit and SIZE_MAX requests without context switch",
          "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_PRELOCK_OOM_CHILD")) { return; }

  constexpr std::size_t small_limit = 64 * 1024;  // 16 blocks of 4096 bytes max
  pinned_host_pool_memory_resource pool{test_numa_node, small_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

  std::exception_ptr failure;
  bool over_limit_threw = false;
  bool size_max_threw   = false;
  bool stayed_null_ctx  = false;

  std::thread{[&] {
    try {
      if (current_context() != nullptr) {
        throw std::runtime_error{"fresh thread started with a CUDA context"};
      }
      try {
        // 16 * 4096 + 1 rounds to 17 blocks > 65536 / 4096 (16).
        (void)slab.allocate_blocks(small_limit + 1);
      } catch (rmm::out_of_memory const&) {
        over_limit_threw = true;
      }
      try {
        (void)slab.allocate_blocks(std::numeric_limits<std::size_t>::max());
      } catch (rmm::out_of_memory const&) {
        size_max_threw = true;
      }
      stayed_null_ctx = (current_context() == nullptr);
    } catch (...) {
      failure = std::current_exception();
    }
  }}.join();
  if (failure) { std::rethrow_exception(failure); }

  CHECK(over_limit_threw);
  CHECK(size_max_threw);
  CHECK(stayed_null_ctx);
  CHECK(slab.total_blocks() == 0);
  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.peak_allocated_blocks() == 0);
  CHECK(pool.allocated_bytes() == 0);
}

TEST_CASE("Heap-allocation counts and std::bad_alloc strong exception guarantees",
          "[pinned_host_slab]")
{
  SECTION("zero-allocation operations under fail_from(1) and 1-allocation warm allocate_blocks")
  {
    std::optional<pinned_host_pool_memory_resource> pool{std::in_place, test_numa_node, pool_limit};
    std::optional<pinned_host_slab_resource> slab{
      std::in_place, *pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

    // Warm 1 chunk and return its blocks so warm paths are ready.
    {
      auto warm = slab->allocate_blocks(4 * 4096);
      REQUIRE(warm.size() == 4);
    }
    REQUIRE(slab->total_blocks() == 4);
    REQUIRE(slab->free_blocks() == 4);

    // Measure warm allocate_blocks(bytes): must make exactly 1 heap allocation (owner vector).
    std::optional<pinned_host_slab_resource::allocation> warm_alloc_a;
    std::optional<pinned_host_slab_resource::allocation> warm_alloc_b;
    std::optional<pinned_host_slab_resource::allocation> warm_alloc_c;
    std::size_t warm_alloc_count = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      warm_alloc_a.emplace(slab->allocate_blocks(2 * 4096));
      warm_alloc_count = counter.count();
    }
    CHECK(warm_alloc_count == 1);
    warm_alloc_b.emplace(slab->allocate_blocks(4096));
    warm_alloc_c.emplace(slab->allocate_blocks(4096));
    REQUIRE(warm_alloc_c->size() == 1);

    // Pre-allocate destination vector for detached handles before arming fail_from(1).
    std::vector<pinned_host_slab_resource::block_handle> detached;
    bool zero_alloc_paths_succeeded   = false;
    std::size_t zero_path_allocs      = 0;
    std::size_t allocated_before_dtor = 0;
    std::size_t allocated_after_dtor  = 0;
    std::size_t free_after_dtor       = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);

      auto zero_bytes = slab->allocate_blocks(0);
      auto moved_ctor = std::move(*warm_alloc_a);
      *warm_alloc_b   = std::move(moved_ctor);  // returns warm_alloc_b's 1 block with 0 allocs
      detached        = warm_alloc_b->release_blocks();
      slab->return_blocks(detached);

      allocated_before_dtor = slab->allocated_blocks();
      warm_alloc_c.reset();  // ~allocation() on non-empty allocation returns its block
      allocated_after_dtor = slab->allocated_blocks();
      free_after_dtor      = slab->free_blocks();

      warm_alloc_a.reset();
      warm_alloc_b.reset();
      zero_bytes = {};
      slab.reset();  // ~pinned_host_slab_resource() + ~impl()

      zero_path_allocs           = counter.count();
      zero_alloc_paths_succeeded = true;
    }
    CHECK(zero_alloc_paths_succeeded);
    CHECK(zero_path_allocs == 0);
    CHECK(allocated_before_dtor == 1);
    CHECK(allocated_after_dtor == 0);
    CHECK(free_after_dtor == 4);
    CHECK(pool->allocated_bytes() == 0);
  }

  SECTION("fail_at sweep across pinned_host_slab_resource construction leaks nothing")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

    for (std::size_t n = 1;; ++n) {
      std::optional<pinned_host_slab_resource> constructed;
      bool injected    = false;
      std::size_t made = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        try {
          constructed.emplace(pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4});
        } catch (std::bad_alloc const&) {
          injected = true;
        }
        made = counter.count();
      }
      INFO("construction fault at allocation " << n);
      if (made < n) {
        REQUIRE_FALSE(injected);
        REQUIRE(constructed.has_value());
        CHECK(constructed->block_size() == 4096);
        CHECK(constructed->total_blocks() == 0);
        break;
      }
      REQUIRE(injected);
    }
  }

  SECTION("fail_at sweep across multi-chunk allocate_blocks preserves strong exception guarantee")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    constexpr std::size_t blocks_per_chunk = 4;
    constexpr std::size_t raw_chunk_bytes  = (blocks_per_chunk * 4096) + (4096 - 256);

    bool saw_zero_chunks_retained    = false;
    bool saw_partial_chunks_retained = false;

    for (std::size_t n = 1;; ++n) {
      pinned_host_slab_resource slab{
        pool, 4096, {.blocks_per_chunk = blocks_per_chunk, .block_alignment = 4096}};
      std::optional<pinned_host_slab_resource::allocation> result;
      bool injected    = false;
      std::size_t made = 0;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        try {
          // Request 3 chunks (12 blocks) on an empty slab to hit owner reserve, chunk 0, chunk 1,
          // and chunk 2 host-bookkeeping allocations.
          result.emplace(slab.allocate_blocks(3 * blocks_per_chunk * 4096));
        } catch (std::bad_alloc const&) {
          injected = true;
        }
        made = counter.count();
      }
      INFO("multi-chunk growth fault at allocation " << n);
      if (made < n) {
        REQUIRE_FALSE(injected);
        REQUIRE(result.has_value());
        CHECK(result->size() == 12);
        CHECK(slab.allocated_blocks() == 12);
        CHECK(slab.peak_allocated_blocks() == 12);
        break;
      }
      REQUIRE(injected);
      CHECK(slab.allocated_blocks() == 0);
      CHECK(slab.free_blocks() == slab.total_blocks());
      CHECK(slab.peak_allocated_blocks() == 0);
      auto const committed_chunks = slab.total_blocks() / blocks_per_chunk;
      CHECK(pool.allocated_bytes() == committed_chunks * raw_chunk_bytes);
      if (committed_chunks == 0) { saw_zero_chunks_retained = true; }
      if (committed_chunks > 0) { saw_partial_chunks_retained = true; }
    }

    CHECK(saw_zero_chunks_retained);
    CHECK(saw_partial_chunks_retained);
    CHECK(pool.allocated_bytes() == 0);
  }
}

#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 1
namespace {

class callback_recording_sink final : public cucascade::log::sink {
 public:
  struct entry {
    cucascade::log::level lvl;
    std::string message;
    std::size_t observed_total;
    std::size_t observed_allocated;
  };

  explicit callback_recording_sink(pinned_host_slab_resource const* slab) : _slab{slab} {}

  void write(cucascade::log::record const& rec) override
  {
    std::size_t total     = 0;
    std::size_t allocated = 0;
    if (_slab != nullptr) {
      total     = _slab->total_blocks();
      allocated = _slab->allocated_blocks();
    }
    std::scoped_lock const lock{_mutex};
    _entries.push_back(entry{
      .lvl                = rec.lvl,
      .message            = std::string{rec.message},
      .observed_total     = total,
      .observed_allocated = allocated,
    });
  }

  void clear_slab() noexcept { _slab = nullptr; }

  [[nodiscard]] std::vector<entry> entries() const
  {
    std::scoped_lock const lock{_mutex};
    return _entries;
  }

 private:
  pinned_host_slab_resource const* _slab;
  mutable std::mutex _mutex;
  std::vector<entry> _entries;
};

}  // namespace
#endif

TEST_CASE("Debug logging emits outside _mutex only when chunks grow", "[pinned_host_slab]")
{
#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 1
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_LOGGING_CHILD")) { return; }

  {
    INFO(
      "multi-chunk growth emits one debug record outside _mutex and warm/teardown paths emit "
      "none");
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    std::optional<pinned_host_slab_resource> slab{
      std::in_place, pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

    auto sink = std::make_shared<callback_recording_sink>(&(*slab));
    cucascade::test::scoped_sink const guard{sink, cucascade::log::level::debug};

    // Request 6 blocks -> grows 2 chunks (8 total blocks, 6 allocated).
    auto first = slab->allocate_blocks(6 * 4096);
    auto recs  = sink->entries();
    REQUIRE(recs.size() == 1);
    CHECK(recs[0].lvl == cucascade::log::level::debug);
    CHECK(recs[0].observed_total == 8);
    CHECK(recs[0].observed_allocated == 6);
    CHECK(recs[0].message.find("pinned_host_slab") != std::string::npos);
    CHECK(recs[0].message.find("2") != std::string::npos);
    CHECK(recs[0].message.find("16384") != std::string::npos);
    CHECK(recs[0].message.find("8") != std::string::npos);

    // Warm paths and teardown: 0-byte alloc, warm 2-block alloc, release_blocks, return_blocks,
    // allocation destruction, and slab teardown emit zero records.
    auto zero    = slab->allocate_blocks(0);
    auto warm    = slab->allocate_blocks(2 * 4096);
    auto handles = warm.release_blocks();
    slab->return_blocks(handles);
    first = {};
    zero  = {};
    sink->clear_slab();
    slab.reset();
    CHECK(sink->entries().size() == 1);
  }

  {
    INFO("partial growth before mid-call OOM still emits one debug record outside _mutex");
    constexpr std::size_t tight_pool_cap = 36864;
    pinned_host_pool_memory_resource pool{test_numa_node, tight_pool_cap};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

    auto sink = std::make_shared<callback_recording_sink>(&slab);
    cucascade::test::scoped_sink const guard{sink, cucascade::log::level::debug};

    CHECK_THROWS_AS((void)slab.allocate_blocks(8 * 4096), rmm::out_of_memory);

    auto const recs = sink->entries();
    REQUIRE(recs.size() == 1);
    CHECK(recs[0].lvl == cucascade::log::level::debug);
    CHECK(recs[0].observed_total == 4);
    CHECK(recs[0].observed_allocated == 0);
  }
#endif
}

TEST_CASE("Concurrent multi-threaded slab allocation, return_blocks, and counter reads",
          "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_CONCURRENCY_CHILD")) { return; }

  constexpr std::size_t thread_count = 8;
  constexpr std::size_t iterations   = 200;

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 8}};

  std::atomic<bool> start_gate{false};
  std::atomic<bool> aborted{false};
  std::atomic<bool> recorded_failure{false};
  std::exception_ptr first_failure;

  {
    std::vector<std::jthread> workers;
    workers.reserve(thread_count);
    auto const release_gate = cucascade::utils::on_scope_exit([&]() noexcept {
      if (workers.size() < thread_count) { aborted.store(true, std::memory_order_release); }
      start_gate.store(true, std::memory_order_release);
    });

    for (std::size_t tid = 0; tid < thread_count; ++tid) {
      workers.emplace_back([&, tid] {
        try {
          wait_until(
            [&] {
              return start_gate.load(std::memory_order_acquire) ||
                     aborted.load(std::memory_order_acquire);
            },
            "waiting for concurrent slab start gate",
            4096);
          if (aborted.load(std::memory_order_acquire)) { return; }

          auto const tag = static_cast<std::byte>((tid + 1) * 19u);
          for (std::size_t iter = 0; iter < iterations; ++iter) {
            if ((iter % 17) == 0) {
              auto empty_alloc = slab.allocate_blocks(0);
              if (!empty_alloc.empty() || empty_alloc.block_size() != 4096) {
                throw std::runtime_error{"concurrent zero-byte allocation invariant broken"};
              }
              continue;
            }

            auto const nblocks = ((iter + tid) % 6) + 1;
            auto alloc         = slab.allocate_blocks(nblocks * 4096);
            if (alloc.size() != nblocks) {
              throw std::runtime_error{"unexpected block count in concurrent test"};
            }

            for (std::size_t b = 0; b < alloc.size(); ++b) {
              alloc[b][0]    = tag;
              alloc[b][4095] = tag;
            }

            // Interleave stats reads under contention.
            (void)slab.free_blocks();
            (void)slab.total_blocks();
            (void)slab.allocated_blocks();
            (void)slab.peak_allocated_blocks();

            for (std::size_t b = 0; b < alloc.size(); ++b) {
              if (alloc[b][0] != tag || alloc[b][4095] != tag) {
                throw std::runtime_error{"concurrent block ownership collision detected"};
              }
            }

            if ((iter & 1u) == 0u) {
              auto handles = alloc.release_blocks();
              std::ranges::reverse(handles);
              auto const mid = handles.size() / 2;
              slab.return_blocks(std::span{handles.data(), mid});
              slab.return_blocks(std::span{handles.data() + mid, handles.size() - mid});
            }
          }
        } catch (...) {
          aborted.store(true, std::memory_order_release);
          if (!recorded_failure.exchange(true, std::memory_order_acq_rel)) {
            first_failure = std::current_exception();
          }
        }
      });
    }
  }

  if (first_failure) { std::rethrow_exception(first_failure); }

  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.free_blocks() == slab.total_blocks());
  CHECK(slab.total_blocks() > 0);
  CHECK(slab.peak_allocated_blocks() >= 1);
}

TEST_CASE(
  "Concurrent return_blocks and waiting allocators proceed while chunk growth runs unlocked",
  "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_UNLOCKED_GROWTH_CHILD")) { return; }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

  // Fill chunk 0 completely and detach its 4 handles so the next allocation must grow chunk 1.
  auto seed    = slab.allocate_blocks(4 * 4096);
  auto handles = seed.release_blocks();
  REQUIRE(handles.size() == 4);
  REQUIRE(slab.total_blocks() == 4);
  REQUIRE(slab.free_blocks() == 0);
  std::array<bool, 4> handle_returned{false, false, false, false};
  auto const return_remaining_handles = cucascade::utils::on_scope_exit([&]() noexcept {
    for (std::size_t i = 0; i < handles.size(); ++i) {
      if (!handle_returned[i]) { slab.return_blocks(std::span{&handles[i], 1}); }
    }
  });

  static std::atomic<bool> pause_armed{false};
  static std::atomic<bool> grower_paused{false};
  static std::atomic<bool> release_grower{false};
  static std::atomic<bool> hook_timed_out{false};
  static std::atomic<int> growth_pushes{0};
  static PFN_cuCtxPushCurrent_v4000 real_push = nullptr;
  static PFN_cuCtxPopCurrent_v4000 real_pop   = nullptr;
  pause_armed.store(true, std::memory_order_relaxed);
  grower_paused.store(false, std::memory_order_relaxed);
  release_grower.store(false, std::memory_order_relaxed);
  hook_timed_out.store(false, std::memory_order_relaxed);
  growth_pushes.store(0, std::memory_order_relaxed);

  auto table                 = driver_fault_tracker::make_counting_table();
  real_push                  = table.push_current_context;
  real_pop                   = table.pop_current_context;
  table.push_current_context = [](CUcontext ctx) noexcept -> CUresult {
    auto const st = real_push(ctx);
    if (st == CUDA_SUCCESS && pause_armed.exchange(false, std::memory_order_acq_rel)) {
      growth_pushes.fetch_add(1, std::memory_order_acq_rel);
      grower_paused.store(true, std::memory_order_release);
      if (!wait_until_noexcept(
            []() noexcept { return release_grower.load(std::memory_order_acquire); })) {
        hook_timed_out.store(true, std::memory_order_release);
        CUcontext popped{};
        (void)real_pop(&popped);
        return CUDA_ERROR_OPERATING_SYSTEM;
      }
    } else if (st == CUDA_SUCCESS) {
      growth_pushes.fetch_add(1, std::memory_order_acq_rel);
    }
    return st;
  };

  scoped_driver_api const driver_guard{table};
  std::future<pinned_host_slab_resource::allocation> grower;
  std::future<void> returner;
  std::future<pinned_host_slab_resource::allocation> small_waiter;
  auto const unblock_all = cucascade::utils::on_scope_exit([&]() noexcept {
    pause_armed.store(false, std::memory_order_release);
    release_grower.store(true, std::memory_order_release);
    if (grower.valid()) { (void)cucascade::test::becomes_ready(grower); }
    if (returner.valid()) { (void)cucascade::test::becomes_ready(returner); }
    if (small_waiter.valid()) { (void)cucascade::test::becomes_ready(small_waiter); }
  });

  grower =
    cucascade::test::run_detached([slab]() mutable { return slab.allocate_blocks(4 * 4096); });

  wait_until([&] { return grower_paused.load(std::memory_order_acquire); },
             "waiting for grower to enter chunk growth");

  // 1. While `grower` is paused inside chunk growth, `return_blocks` and counter getters must
  //    complete without waiting for chunk growth to finish.
  auto const returned_h0 = handles[0];
  handle_returned[0]     = true;
  returner               = cucascade::test::run_detached([slab, returned_h0]() mutable {
    (void)slab.free_blocks();
    (void)slab.total_blocks();
    (void)slab.allocated_blocks();
    (void)slab.peak_allocated_blocks();
    slab.return_blocks(std::span{&returned_h0, 1});
  });

  bool const returner_ready = cucascade::test::becomes_ready(returner);
  if (!returner_ready) {
    release_grower.store(true, std::memory_order_release);
    (void)cucascade::test::becomes_ready(grower);
    FAIL("return_blocks / counter getters blocked behind in-flight chunk growth");
  }
  returner.get();

  // Re-consume that returned block while `grower` is still paused so chunk 0 is full again.
  auto reclaimed_one = slab.allocate_blocks(4096);
  CHECK(reclaimed_one.size() == 1);
  CHECK(slab.free_blocks() == 0);
  CHECK(growth_pushes.load(std::memory_order_acquire) == 1);

  // 2. A second thread requesting 1 block while chunk 0 is full and `grower` owns single-flight
  //    growth stays blocked rather than launching a second chunk growth, and wakes as soon as
  //    another block is returned — still before `grower` finishes.
  small_waiter =
    cucascade::test::run_detached([slab]() mutable { return slab.allocate_blocks(4096); });

  CHECK(cucascade::test::stays_blocked(small_waiter));
  CHECK(growth_pushes.load(std::memory_order_acquire) == 1);

  handle_returned[1] = true;
  slab.return_blocks(std::span{&handles[1], 1});
  REQUIRE(cucascade::test::becomes_ready(small_waiter));
  CHECK_FALSE(release_grower.load(std::memory_order_acquire));
  CHECK(growth_pushes.load(std::memory_order_acquire) == 1);
  auto waiter_alloc = small_waiter.get();
  CHECK(waiter_alloc.size() == 1);

  // Now release `grower` and verify both allocations and all remaining returns settle cleanly.
  release_grower.store(true, std::memory_order_release);
  REQUIRE(cucascade::test::becomes_ready(grower));
  auto grown_alloc = grower.get();
  CHECK_FALSE(hook_timed_out.load(std::memory_order_acquire));
  CHECK(grown_alloc.size() == 4);
  CHECK(slab.total_blocks() == 8);

  reclaimed_one      = {};
  waiter_alloc       = {};
  grown_alloc        = {};
  handle_returned[2] = true;
  handle_returned[3] = true;
  slab.return_blocks(std::span{handles.data() + 2, 2});
  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.free_blocks() == 8);
}

TEST_CASE(
  "Unlocked mid-call multi-chunk OOM does not inflate peak_allocated_blocks via concurrent "
  "allocation",
  "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_UNLOCKED_OOM_PEAK_CHILD")) {
    return;
  }

  // Tight pool allows 1 chunk (20224 raw bytes) while passing pre-lock check for up to 9 blocks
  // (36864 / 4096 = 9), so chunk 1 growth fails with rmm::out_of_memory.
  constexpr std::size_t tight_pool_cap = 36864;
  pinned_host_pool_memory_resource pool{test_numa_node, tight_pool_cap};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};

  // Seed chunk 0 with 1 allocated block and 3 free blocks (completed peak == 1).
  auto held_one    = slab.allocate_blocks(4096);
  auto held_handle = held_one.release_blocks();
  REQUIRE(held_handle.size() == 1);
  REQUIRE(slab.total_blocks() == 4);
  REQUIRE(slab.free_blocks() == 3);
  REQUIRE(slab.allocated_blocks() == 1);
  REQUIRE(slab.peak_allocated_blocks() == 1);
  bool held_returned              = false;
  auto const return_held_on_error = cucascade::utils::on_scope_exit([&]() noexcept {
    if (!held_returned) { slab.return_blocks(held_handle); }
  });

  static std::atomic<bool> pause_chunk1{false};
  static std::atomic<bool> paused_in_chunk1{false};
  static std::atomic<bool> resume_chunk1{false};
  static std::atomic<bool> hook_timed_out{false};
  static PFN_cuCtxPushCurrent_v4000 real_push = nullptr;
  static PFN_cuCtxPopCurrent_v4000 real_pop   = nullptr;
  pause_chunk1.store(true, std::memory_order_relaxed);
  paused_in_chunk1.store(false, std::memory_order_relaxed);
  resume_chunk1.store(false, std::memory_order_relaxed);
  hook_timed_out.store(false, std::memory_order_relaxed);

  auto table                 = driver_fault_tracker::make_counting_table();
  real_push                  = table.push_current_context;
  real_pop                   = table.pop_current_context;
  table.push_current_context = [](CUcontext ctx) noexcept -> CUresult {
    auto const st = real_push(ctx);
    if (st == CUDA_SUCCESS && pause_chunk1.exchange(false, std::memory_order_acq_rel)) {
      paused_in_chunk1.store(true, std::memory_order_release);
      if (!wait_until_noexcept(
            []() noexcept { return resume_chunk1.load(std::memory_order_acquire); })) {
        hook_timed_out.store(true, std::memory_order_release);
        CUcontext popped{};
        (void)real_pop(&popped);
        return CUDA_ERROR_OPERATING_SYSTEM;
      }
    }
    return st;
  };

  std::atomic<bool> doomed_saw_oom{false};
  std::exception_ptr unexpected_error;
  scoped_driver_api const driver_guard{table};
  // Declared before `unblock` so stack unwinding on an exception releases the latch before
  // `doomed_grower`'s destructor joins, and joins before `driver_guard` tears down `table`.
  std::jthread doomed_grower;
  auto const unblock = cucascade::utils::on_scope_exit([&]() noexcept {
    pause_chunk1.store(false, std::memory_order_release);
    resume_chunk1.store(true, std::memory_order_release);
  });

  // Request 7 blocks: pops the 3 free blocks from chunk 0, then unlocks _mutex to grow chunk 1.
  doomed_grower = std::jthread{[&] {
    try {
      (void)slab.allocate_blocks(7 * 4096);
    } catch (rmm::out_of_memory const&) {
      doomed_saw_oom.store(true, std::memory_order_release);
    } catch (...) {
      unexpected_error = std::current_exception();
    }
  }};

  wait_until([&] { return paused_in_chunk1.load(std::memory_order_acquire); },
             "waiting for doomed_grower to enter chunk 1 growth");

  // Return `held_handle` (1 block) and complete a 1-block allocation while `doomed_grower` holds 3
  // tentative uncompleted blocks. Completed simultaneous ownership never exceeds 1 block!
  held_returned = true;
  slab.return_blocks(held_handle);
  {
    auto concurrent_one = slab.allocate_blocks(4096);
    REQUIRE(concurrent_one.size() == 1);
  }

  resume_chunk1.store(true, std::memory_order_release);
  doomed_grower.join();
  if (unexpected_error) { std::rethrow_exception(unexpected_error); }

  CHECK_FALSE(hook_timed_out.load(std::memory_order_acquire));
  CHECK(doomed_saw_oom.load(std::memory_order_acquire));
  CHECK(slab.total_blocks() == 4);
  CHECK(slab.free_blocks() == 4);
  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.peak_allocated_blocks() == 1);
}

#ifdef NDEBUG
TEST_CASE(
  "Release return_blocks rejects invalid and duplicate handles without allocating and logs "
  "outside _mutex",
  "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_RELEASE_RETURN_GUARD_CHILD")) {
    return;
  }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 8, .block_alignment = 4096}};

#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 4
  auto error_records = std::make_shared<std::atomic<std::size_t>>(0);
  auto sink = cucascade::log::make_sink([slab, error_records](cucascade::log::record const& rec) {
    // Re-entering slab getters inside write() verifies logging occurs after releasing _mutex.
    (void)slab.total_blocks();
    (void)slab.allocated_blocks();
    if (rec.lvl == cucascade::log::level::error &&
        rec.message.find("pinned_host_slab") != std::string::npos) {
      error_records->fetch_add(1, std::memory_order_relaxed);
    }
  });
  cucascade::test::scoped_sink const installed{sink, cucascade::log::level::error};
#endif

  // 1. Double return into a non-full chunk (2 blocks out; block 0 returned twice while block 1
  //    stays live) must reject the duplicate without aliasing future allocations or dropping
  //    block 1's later return.
  auto two         = slab.allocate_blocks(2 * 4096);
  auto two_handles = two.release_blocks();
  REQUIRE(two_handles.size() == 2);
  slab.return_blocks(std::span{&two_handles[0], 1});
  REQUIRE(slab.allocated_blocks() == 1);
  REQUIRE(slab.free_blocks() == 7);

  slab.return_blocks(std::span{&two_handles[0], 1});  // duplicate return into non-full chunk
  REQUIRE(slab.allocated_blocks() == 1);
  REQUIRE(slab.free_blocks() == 7);

  {
    auto rest = slab.allocate_blocks(7 * 4096);
    REQUIRE(rest.size() == 7);
    std::set<std::byte*> distinct_ptrs{two_handles[1].data()};
    for (auto const& h : rest.blocks()) {
      distinct_ptrs.insert(h.data());
    }
    CHECK(distinct_ptrs.size() == 8);
  }
  slab.return_blocks(std::span{&two_handles[1], 1});
  REQUIRE(slab.allocated_blocks() == 0);
  REQUIRE(slab.free_blocks() == 8);

  // 1b. Stale handle returned AFTER the block has been returned and reallocated to a new owner
  //     (which the LIFO free list favors) must be rejected without releasing the live owner's
  //     block, allocating on the heap, or allowing aliasing with subsequent allocations.
  {
    auto first        = slab.allocate_blocks(4096);
    auto first_handle = first.release_blocks();
    REQUIRE(first_handle.size() == 1);
    auto const stale_handle = first_handle[0];
    slab.return_blocks(first_handle);
    REQUIRE(slab.allocated_blocks() == 0);

    auto live_owner = slab.allocate_blocks(4096);
    REQUIRE(live_owner.size() == 1);
    REQUIRE(live_owner.blocks()[0].data() == stale_handle.data());
    std::memset(live_owner[0].data(), 0x5A, live_owner.block_size());

    std::size_t stale_allocs = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      slab.return_blocks(std::span{&stale_handle, 1});
      stale_allocs = counter.count();
    }
    CHECK(stale_allocs == 0);
    CHECK(slab.allocated_blocks() == 1);
    CHECK(slab.free_blocks() == 7);

    // Every remaining free block must be distinct from the live owner's block.
    auto others = slab.allocate_blocks(7 * 4096);
    REQUIRE(others.size() == 7);
    std::set<std::byte*> distinct_ptrs{live_owner.blocks()[0].data()};
    for (auto const& h : others.blocks()) {
      distinct_ptrs.insert(h.data());
      std::memset(h.data(), 0xA5, slab.block_size());
    }
    CHECK(distinct_ptrs.size() == 8);
    CHECK(live_owner[0][0] == std::byte{0x5A});
    CHECK(live_owner[0][4095] == std::byte{0x5A});
  }
  REQUIRE(slab.allocated_blocks() == 0);
  REQUIRE(slab.free_blocks() == 8);

  // 1c. Duplicate copy of the same live handle within a single return_blocks span accepts the
  //     first copy and rejects the second without allocating.
  {
    auto single = slab.allocate_blocks(4096);
    auto h      = single.release_blocks();
    REQUIRE(h.size() == 1);
    std::array<pinned_host_slab_resource::block_handle, 2> const dup_pair{h[0], h[0]};
    std::size_t dup_pair_allocs = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      slab.return_blocks(dup_pair);
      dup_pair_allocs = counter.count();
    }
    CHECK(dup_pair_allocs == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.free_blocks() == 8);
  }

  // 2. Double return into an already-full chunk, default-constructed null handle, and foreign
  //    handles (both same-slot foreign pointer and out-of-range slot index) are rejected with
  //    zero heap allocations even while emitting error diagnostics.
  pinned_host_slab_resource foreign_slab{
    pool, 4096, {.blocks_per_chunk = 2, .block_alignment = 4096}};
  auto foreign_alloc   = foreign_slab.allocate_blocks(4 * 4096);  // slots 0 and 1
  auto foreign_handles = foreign_alloc.release_blocks();
  REQUIRE(foreign_handles.size() == 4);

  pinned_host_slab_resource::block_handle const null_handle{};
  std::size_t diagnostic_allocs = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    counter.fail_from(1);
    slab.return_blocks(std::span{&two_handles[0], 1});      // duplicate into full chunk
    slab.return_blocks(std::span{&null_handle, 1});         // null handle
    slab.return_blocks(std::span{&foreign_handles[0], 1});  // slot 0, foreign pointer
    slab.return_blocks(std::span{&foreign_handles[3], 1});  // slot 1 >= slab chunk count (1)
    diagnostic_allocs = counter.count();
  }
  CHECK(diagnostic_allocs == 0);
  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.free_blocks() == 8);
  CHECK(slab.total_blocks() == 8);

  foreign_slab.return_blocks(foreign_handles);
  CHECK(foreign_slab.allocated_blocks() == 0);
  CHECK(foreign_slab.free_blocks() == 4);

  // 2b. Stale handle from a destroyed slab passed to a new slab on the same backing pool that
  //     reuses the exact same chunk address (and initial block generation) must still be rejected
  //     by slab identity without releasing the new slab's live block or allocating on the heap.
  {
    pinned_host_pool_memory_resource reuse_pool{test_numa_node, pool_limit};
    pinned_host_slab_resource::block_handle stale_from_destroyed{};
    {
      pinned_host_slab_resource slab_a{
        reuse_pool, 4096, {.blocks_per_chunk = 8, .block_alignment = 4096}};
      auto alloc_a   = slab_a.allocate_blocks(4096);
      auto handles_a = alloc_a.release_blocks();
      REQUIRE(handles_a.size() == 1);
      stale_from_destroyed = handles_a[0];
      slab_a.return_blocks(handles_a);
    }
    // Wait for slab_a's async chunk deallocation to drain so reuse_pool can hand the same address
    // back to slab_b.
    wait_until([&] { return reuse_pool.used_bytes() == 0; },
               "waiting for destroyed slab chunk free to drain");

    pinned_host_slab_resource slab_b{
      reuse_pool, 4096, {.blocks_per_chunk = 8, .block_alignment = 4096}};
    auto live_b = slab_b.allocate_blocks(4096);
    REQUIRE(live_b.size() == 1);
    REQUIRE(live_b.blocks()[0].data() == stale_from_destroyed.data());
    std::memset(live_b[0].data(), 0x3C, live_b.block_size());

    std::size_t cross_slab_allocs = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      slab_b.return_blocks(std::span{&stale_from_destroyed, 1});
      cross_slab_allocs = counter.count();
    }
    CHECK(cross_slab_allocs == 0);
    CHECK(slab_b.allocated_blocks() == 1);
    CHECK(slab_b.free_blocks() == 7);

    // Every remaining free block in slab_b must be distinct from live_b (no aliasing).
    auto rest_b = slab_b.allocate_blocks(7 * 4096);
    REQUIRE(rest_b.size() == 7);
    std::set<std::byte*> distinct_b{live_b.blocks()[0].data()};
    for (auto const& h : rest_b.blocks()) {
      distinct_b.insert(h.data());
      std::memset(h.data(), 0xC3, slab_b.block_size());
    }
    CHECK(distinct_b.size() == 8);
    CHECK(live_b[0][0] == std::byte{0x3C});
    CHECK(live_b[0][4095] == std::byte{0x3C});
  }

  // 3. Large chunk (`blocks_per_chunk > 128`) also rejects duplicate and stale handles at block
  //    indices >= 128 in O(1) with zero heap allocations.
  pinned_host_slab_resource wide_slab{
    pool, 4096, {.blocks_per_chunk = 130, .block_alignment = 4096}};
  auto wide_alloc   = wide_slab.allocate_blocks(130 * 4096);
  auto wide_handles = wide_alloc.release_blocks();
  REQUIRE(wide_handles.size() == 130);

  wide_slab.return_blocks(std::span{&wide_handles[129], 1});
  REQUIRE(wide_slab.allocated_blocks() == 129);
  std::size_t wide_diagnostic_allocs = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    counter.fail_from(1);
    wide_slab.return_blocks(std::span{&wide_handles[129], 1});  // duplicate at index 129
    wide_diagnostic_allocs = counter.count();
  }
  CHECK(wide_diagnostic_allocs == 0);
  CHECK(wide_slab.allocated_blocks() == 129);
  CHECK(wide_slab.free_blocks() == 1);

  {
    auto one_back = wide_slab.allocate_blocks(4096);
    REQUIRE(one_back.size() == 1);
    CHECK(one_back.blocks()[0].data() == wide_handles[129].data());
    // Stale copy of wide_handles[129] after reallocation must also be rejected.
    std::size_t wide_stale_allocs = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      wide_slab.return_blocks(std::span{&wide_handles[129], 1});
      wide_stale_allocs = counter.count();
    }
    CHECK(wide_stale_allocs == 0);
    CHECK(wide_slab.allocated_blocks() == 130);
    CHECK(wide_slab.free_blocks() == 0);
  }
  wide_slab.return_blocks(std::span{wide_handles.data(), 129});
  CHECK(wide_slab.allocated_blocks() == 0);
  CHECK(wide_slab.free_blocks() == 130);

#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 4
  CHECK(error_records->load(std::memory_order_relaxed) == 10);
#endif
}
#endif
