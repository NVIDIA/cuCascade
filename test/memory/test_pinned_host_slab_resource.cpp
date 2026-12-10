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
#include "utils/hardware_requirements.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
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

#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 1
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

[[nodiscard]] std::set<std::byte*> block_pointer_set(
  pinned_host_slab_resource::allocation const& alloc)
{
  std::set<std::byte*> ptrs;
  for (auto const& h : alloc.blocks()) {
    ptrs.insert(h.data());
  }
  return ptrs;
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
  static inline std::atomic<cudaStream_t> last_created_stream{nullptr};
  static inline std::atomic<int> fail_pop_call{0};
  static inline std::atomic<int> pop_calls{0};

  static void reset(int fail_pop_at = 0) noexcept
  {
    retained_contexts.store(0, std::memory_order_relaxed);
    released_contexts.store(0, std::memory_order_relaxed);
    created_streams.store(0, std::memory_order_relaxed);
    destroyed_streams.store(0, std::memory_order_relaxed);
    last_created_stream.store(nullptr, std::memory_order_relaxed);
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
      if (st == CUDA_SUCCESS) {
        created_streams.fetch_add(1, std::memory_order_relaxed);
        last_created_stream.store(*pstream, std::memory_order_relaxed);
      }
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

struct slab_with_captured_stream {
  pinned_host_slab_resource slab;
  cudaStream_t stream;
};

[[nodiscard]] slab_with_captured_stream make_slab_with_captured_stream(
  pinned_host_pool_memory_resource const& pool,
  std::size_t block_size,
  pinned_host_slab_options const& options)
{
  driver_fault_tracker::reset();
  scoped_driver_api const guard{driver_fault_tracker::make_counting_table()};
  pinned_host_slab_resource slab{pool, block_size, options};
  cudaStream_t const stream =
    driver_fault_tracker::last_created_stream.load(std::memory_order_relaxed);
  REQUIRE(stream != nullptr);
  return slab_with_captured_stream{.slab = std::move(slab), .stream = stream};
}

class scoped_invalidated_stream_capture {
 public:
  scoped_invalidated_stream_capture(int device, cudaStream_t stream) : _stream{stream}
  {
    REQUIRE(cudaSetDevice(device) == cudaSuccess);
    REQUIRE(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(_stream) == cudaErrorStreamCaptureUnsupported);
    (void)cudaGetLastError();
  }

  ~scoped_invalidated_stream_capture() noexcept { reset(); }

  scoped_invalidated_stream_capture(scoped_invalidated_stream_capture const&)            = delete;
  scoped_invalidated_stream_capture& operator=(scoped_invalidated_stream_capture const&) = delete;

  void reset() noexcept
  {
    if (cudaStream_t const stream = std::exchange(_stream, nullptr); stream != nullptr) {
      cudaGraph_t abandoned{};
      (void)cudaStreamEndCapture(stream, &abandoned);
      (void)cudaGetLastError();
    }
  }

 private:
  cudaStream_t _stream{nullptr};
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
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  pinned_host_slab_resource slab_a{pool, 4096, {.blocks_per_chunk = 8}};
  pinned_host_slab_resource const slab_a_copy = slab_a;
  pinned_host_slab_resource const slab_b{pool, 8192, {.blocks_per_chunk = 8}};

  CHECK(slab_a == slab_a_copy);
  CHECK(slab_a != slab_b);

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

    auto const chunk0_ptrs = block_pointer_set(chunk0);
    auto const chunk1_ptrs = block_pointer_set(chunk1);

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

      CHECK(slab.release_free_chunks() == 32768);
      CHECK(slab.total_blocks() == 0);
      CHECK(pool.allocated_bytes() == 0);
      CHECK(pool.used_bytes() == 0);
      CHECK_FALSE(primary_context_active(0));
      CHECK(current_context() == nullptr);

      // Regrow one chunk and return its block so ~impl() also exercises live-chunk teardown on
      // device 1 without activating device 0 or polluting the caller's context.
      {
        auto regrown = slab.allocate_blocks(4096);
        REQUIRE(regrown.size() == 1);
      }
      REQUIRE(slab.total_blocks() == 4);
      REQUIRE(slab.free_blocks() == 4);
      REQUIRE(pool.allocated_bytes() > 0);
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

  SECTION(
    "release_free_chunks performs zero heap allocations without an active debug sink and "
    "preserves slot index-stack capacity for regrowth")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    auto c0         = slab.allocate_blocks(4 * 4096);
    auto c0_handles = c0.release_blocks();
    std::optional<pinned_host_slab_resource::allocation> c1{slab.allocate_blocks(4 * 4096)};
    REQUIRE(slab.total_blocks() == 8);

    std::size_t noop_partial  = 1;
    std::size_t released_two  = 0;
    std::size_t noop_empty    = 1;
    std::size_t release_alloc = 1;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);

      slab.return_blocks(std::span{&c0_handles[1], 3});
      noop_partial = slab.release_free_chunks();
      slab.return_blocks(std::span{&c0_handles[0], 1});
      c1.reset();  // ~allocation() returns chunk 1's 4 blocks
      released_two  = slab.release_free_chunks();
      noop_empty    = slab.release_free_chunks();
      release_alloc = counter.count();
    }
    CHECK(noop_partial == 0);
    CHECK(released_two == 32768);
    CHECK(noop_empty == 0);
    CHECK(release_alloc == 0);
    CHECK(slab.total_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);

    // Regrowing into released slot 0 makes only 1 heap allocation (the owner's block_handle
    // vector) because _chunks, _non_full_words, and slot.free_indices preserved their capacity.
    std::optional<pinned_host_slab_resource::allocation> regrown;
    std::size_t regrow_allocs = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(2);
      regrown.emplace(slab.allocate_blocks(4 * 4096));
      regrow_allocs = counter.count();
    }
    REQUIRE(regrown.has_value());
    CHECK(regrown->size() == 4);
    CHECK(regrow_allocs == 1);

    // return_blocks and ~allocation() after slot reuse still make zero heap allocations.
    auto regrown_handles = regrown->release_blocks();
    std::optional<pinned_host_slab_resource::allocation> second_regrown{
      slab.allocate_blocks(4 * 4096)};
    std::size_t post_reuse_return_allocs = 1;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_from(1);
      slab.return_blocks(regrown_handles);
      second_regrown.reset();
      post_reuse_return_allocs = counter.count();
    }
    CHECK(post_reuse_return_allocs == 0);
    CHECK(slab.free_blocks() == 8);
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

TEST_CASE("Debug logging emits outside _mutex only when chunks grow or release",
          "[pinned_host_slab]")
{
#if !defined(CUCASCADE_MIN_LOG_LEVEL) || CUCASCADE_MIN_LOG_LEVEL <= 1
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_LOGGING_CHILD")) { return; }

  {
    INFO(
      "multi-chunk growth and multi-chunk release each emit one debug record outside _mutex while "
      "no-op, warm, and teardown paths emit none");
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    std::optional<pinned_host_slab_resource> slab{
      std::in_place, pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};

    auto sink = std::make_shared<callback_recording_sink>(&(*slab));
    cucascade::test::scoped_sink const guard{sink, cucascade::log::level::debug};

    // Empty-slab release_free_chunks emits zero records.
    CHECK(slab->release_free_chunks() == 0);
    CHECK(sink->entries().empty());

    // Request 10 blocks -> grows 3 chunks (12 total blocks, 10 allocated) -> 1 growth record.
    auto first = slab->allocate_blocks(10 * 4096);
    auto recs  = sink->entries();
    REQUIRE(recs.size() == 1);
    CHECK(recs[0].lvl == cucascade::log::level::debug);
    CHECK(recs[0].observed_total == 12);
    CHECK(recs[0].observed_allocated == 10);
    CHECK(recs[0].message.find("pinned_host_slab") != std::string::npos);
    CHECK(recs[0].message.find("3") != std::string::npos);
    CHECK(recs[0].message.find("16384") != std::string::npos);
    CHECK(recs[0].message.find("12") != std::string::npos);

    // Partially occupied chunks: return 1 block in chunk 2 (now 3 free across slab, 0 chunks fully
    // free) -> no-op release_free_chunks emits zero records.
    auto first_handles = first.release_blocks();
    slab->return_blocks(std::span{&first_handles[9], 1});
    CHECK(slab->release_free_chunks() == 0);
    CHECK(sink->entries().size() == 1);

    // Free chunks 1 and 2 while keeping 1 block in chunk 0 -> releasing 2 chunks emits one summary
    // debug record outside _mutex.
    slab->return_blocks(std::span{&first_handles[1], 8});
    CHECK(slab->release_free_chunks() == 32768);
    recs = sink->entries();
    REQUIRE(recs.size() == 2);
    CHECK(recs[1].lvl == cucascade::log::level::debug);
    CHECK(recs[1].observed_total == 4);
    CHECK(recs[1].observed_allocated == 1);
    CHECK(recs[1].message.find("pinned_host_slab") != std::string::npos);
    CHECK(recs[1].message.find("released 2 chunk(s)") != std::string::npos);
    CHECK(recs[1].message.find("16384 bytes") != std::string::npos);
    CHECK(recs[1].message.find("total_blocks=4") != std::string::npos);

    // Warm paths and teardown: 0-byte alloc, warm 2-block alloc, release_blocks, return_blocks,
    // allocation destruction, and slab teardown emit zero records.
    auto zero    = slab->allocate_blocks(0);
    auto warm    = slab->allocate_blocks(2 * 4096);
    auto handles = warm.release_blocks();
    slab->return_blocks(handles);
    slab->return_blocks(std::span{&first_handles[0], 1});
    zero = {};
    sink->clear_slab();
    slab.reset();
    CHECK(sink->entries().size() == 2);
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

  {
    INFO(
      "release_free_chunks emits zero records on push or rejected-free failure and one record "
      "outside _mutex if restore throws after freeing chunks");
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    auto [slab, slab_stream] =
      make_slab_with_captured_stream(pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4});
    {
      auto alloc = slab.allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
    }

    auto sink = std::make_shared<callback_recording_sink>(&slab);
    cucascade::test::scoped_sink const guard{sink, cucascade::log::level::debug};

    // Context push fails before any chunk is freed -> 0 records.
    {
      auto table                 = driver_fault_tracker::make_counting_table();
      table.push_current_context = [](CUcontext) -> CUresult { return CUDA_ERROR_INVALID_CONTEXT; };
      scoped_driver_api const api_guard{table};
      CHECK_THROWS_AS((void)slab.release_free_chunks(), cucascade::cuda_error);
    }
    CHECK(sink->entries().empty());

    // Rejected chunk free before any chunk is accepted -> 0 records.
    {
      scoped_invalidated_stream_capture const bad_capture{pool.accessing_devices().front(),
                                                          slab_stream};
      CHECK_THROWS_AS((void)slab.release_free_chunks(), cucascade::cuda_error);
    }
    CHECK(sink->entries().empty());

    // Context restore fails after freeing 2 chunks -> 1 debug summary record outside _mutex.
    {
      auto const table = driver_fault_tracker::make_counting_table();
      driver_fault_tracker::reset(1);
      scoped_driver_api const api_guard{table};
      CHECK_THROWS_AS((void)slab.release_free_chunks(), cucascade::cuda_error);
    }
    auto const recs = sink->entries();
    REQUIRE(recs.size() == 1);
    CHECK(recs[0].lvl == cucascade::log::level::debug);
    CHECK(recs[0].observed_total == 0);
    CHECK(recs[0].observed_allocated == 0);
  }

  {
    INFO(
      "debug sink reassigning the last owning slab handle during release_free_chunks still "
      "returns the released byte count safely");
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    pinned_host_slab_resource replacement{pool, 8192, {.blocks_per_chunk = 2}};
    pinned_host_slab_resource target{pool, 4096, {.blocks_per_chunk = 4}};
    {
      auto alloc = target.allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
    }

    bool sink_reassigned = false;
    auto sink            = cucascade::log::make_sink([&](cucascade::log::record const&) {
      target          = replacement;
      sink_reassigned = true;
    });
    cucascade::test::scoped_sink const guard{sink, cucascade::log::level::debug};

    CHECK(target.release_free_chunks() == 32768);
    CHECK(sink_reassigned);
    CHECK(target == replacement);
    CHECK(pool.allocated_bytes() == 0);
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

TEST_CASE("release_free_chunks accounting, synchronous pool reclamation, no-trim, and no-auto-OOM",
          "[pinned_host_slab]")
{
  SECTION(
    "returns usable chunk bytes, synchronously lowers pool allocated and used bytes without "
    "trimming, and keeps chunks with live blocks")
  {
    pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
    // block_size=8192, blocks_per_chunk=4, block_alignment=8192:
    // usable chunk_bytes = 32768; raw_chunk_bytes = 32768 + (8192 - 256) = 40704.
    pinned_host_slab_resource slab{pool, 8192, {.blocks_per_chunk = 4, .block_alignment = 8192}};

    // Empty slab releases nothing.
    CHECK(slab.release_free_chunks() == 0);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);

    // Grow 3 chunks (12 blocks total).
    auto c0 = slab.allocate_blocks(4 * 8192);
    auto c1 = slab.allocate_blocks(4 * 8192);
    auto c2 = slab.allocate_blocks(4 * 8192);
    REQUIRE(slab.total_blocks() == 12);
    REQUIRE(slab.allocated_blocks() == 12);
    REQUIRE(slab.peak_allocated_blocks() == 12);
    REQUIRE(pool.allocated_bytes() == 122112);  // 3 * 40704
    auto const used_at_peak = pool.used_bytes();
    REQUIRE(used_at_peak >= 122112);
    auto const reserved_at_peak = pool.reserved_bytes();
    REQUIRE(reserved_at_peak >= used_at_peak);

    // While every chunk has >= 1 block out (even with 3 of 4 blocks free in each), nothing
    // releases.
    auto c0_handles = c0.release_blocks();
    auto c1_handles = c1.release_blocks();
    auto c2_handles = c2.release_blocks();
    slab.return_blocks(std::span{&c0_handles[1], 3});
    slab.return_blocks(std::span{&c1_handles[1], 3});
    slab.return_blocks(std::span{&c2_handles[1], 3});
    REQUIRE(slab.free_blocks() == 9);
    REQUIRE(slab.allocated_blocks() == 3);

    CHECK(slab.release_free_chunks() == 0);
    CHECK(slab.total_blocks() == 12);
    CHECK(slab.free_blocks() == 9);
    CHECK(slab.allocated_blocks() == 3);
    CHECK(slab.peak_allocated_blocks() == 12);
    CHECK(pool.allocated_bytes() == 122112);
    CHECK(pool.used_bytes() == used_at_peak);

    // Return the last live block in chunks 1 and 2 while keeping 1 block in chunk 0.
    slab.return_blocks(std::span{&c1_handles[0], 1});
    slab.return_blocks(std::span{&c2_handles[0], 1});
    REQUIRE(slab.free_blocks() == 11);
    REQUIRE(slab.allocated_blocks() == 1);

    // Releasing 2 chunks returns 2 * 32768 = 65536 usable bytes, lowers pool.allocated_bytes() by
    // 2 * 40704 = 81408, and synchronously reduces pool.used_bytes() without trimming reserved OS
    // pages.
    CHECK(slab.release_free_chunks() == 65536);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 3);
    CHECK(slab.allocated_blocks() == 1);
    CHECK(slab.peak_allocated_blocks() == 12);
    CHECK(pool.allocated_bytes() == 40704);
    auto const used_after_partial = pool.used_bytes();
    CHECK(used_after_partial >= 40704);
    CHECK(used_after_partial < used_at_peak);
    CHECK(pool.reserved_bytes() == reserved_at_peak);

    // Return the final block in chunk 0 and release the remaining chunk.
    slab.return_blocks(std::span{&c0_handles[0], 1});
    CHECK(slab.release_free_chunks() == 32768);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 12);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);
    CHECK(pool.reserved_bytes() == reserved_at_peak);
  }

  SECTION(
    "unblocks contiguous pool allocations after a block spike and is never called automatically on "
    "OOM")
  {
    // Pool sized for exactly 2 chunks of 4 * 4096 B (2 * 20224 = 40448 B).
    constexpr std::size_t two_chunk_cap = 2 * ((4 * 4096) + (4096 - 256));
    pinned_host_pool_memory_resource pool{test_numa_node, two_chunk_cap};
    pinned_host_slab_resource spike_slab{pool, 4096, {.blocks_per_chunk = 4}};
    pinned_host_slab_resource second_slab{pool, 4096, {.blocks_per_chunk = 4}};

    {
      auto spike = spike_slab.allocate_blocks(8 * 4096);
      REQUIRE(spike.size() == 8);
    }
    REQUIRE(spike_slab.total_blocks() == 8);
    REQUIRE(spike_slab.free_blocks() == 8);
    REQUIRE(pool.allocated_bytes() == two_chunk_cap);

    // Free blocks cached in spike_slab starve both contiguous pool requests and another slab on
    // the same pool; OOM never triggers automatic chunk release.
    CHECK_THROWS_AS((void)pool.allocate_sync(32768), rmm::out_of_memory);
    CHECK_THROWS_AS((void)second_slab.allocate_blocks(4096), rmm::out_of_memory);
    CHECK(spike_slab.total_blocks() == 8);
    CHECK(spike_slab.free_blocks() == 8);

    // Explicit release_free_chunks hands both chunks back to the pool so contiguous allocation
    // succeeds immediately.
    CHECK(spike_slab.release_free_chunks() == 32768);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);

    void* const contiguous = pool.allocate_sync(32768);
    REQUIRE(contiguous != nullptr);
    std::memset(contiguous, 0xAB, 32768);
    pool.deallocate_sync(contiguous, 32768);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);
  }
}

TEST_CASE("release_free_chunks placement, interior-hole release, and lowest-slot reuse",
          "[pinned_host_slab]")
{
  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  SECTION(
    "retaining 1 block in chunk 0 releases chunks 1 and 2, draws from chunk 0 before growing, and "
    "reuses released slots lowest-first")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    auto c0 = slab.allocate_blocks(4 * 4096);
    auto c1 = slab.allocate_blocks(4 * 4096);
    auto c2 = slab.allocate_blocks(4 * 4096);
    REQUIRE(slab.total_blocks() == 12);

    auto const c0_ptrs = block_pointer_set(c0);

    auto c0_handles = c0.release_blocks();
    // Keep 1 block in chunk 0; return the other 3 blocks in chunk 0 and all blocks in chunks 1 & 2.
    slab.return_blocks(std::span{&c0_handles[1], 3});
    c1 = {};
    c2 = {};

    CHECK(slab.release_free_chunks() == 32768);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 3);
    CHECK(slab.allocated_blocks() == 1);

    // New 3-block allocation draws from chunk 0's remaining free blocks without growing.
    auto from_c0 = slab.allocate_blocks(3 * 4096);
    REQUIRE(from_c0.size() == 3);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 0);
    for (auto const& h : from_c0.blocks()) {
      CHECK(c0_ptrs.contains(h.data()));
    }

    // Grow two replacement chunks into the released slots (slots 1 and 2).
    auto new_s1 = slab.allocate_blocks(4 * 4096);
    auto new_s2 = slab.allocate_blocks(4 * 4096);
    REQUIRE(slab.total_blocks() == 12);
    REQUIRE(slab.free_blocks() == 0);

    test_stream stream;
    require_round_trip(new_s1, 0, stream, 0x5A);

    auto const new_s1_ptrs = block_pointer_set(new_s1);
    auto const new_s2_ptrs = block_pointer_set(new_s2);

    auto s1_handles = new_s1.release_blocks();
    auto s2_handles = new_s2.release_blocks();

    // Return 1 block to slot 2 first, then slot 1, then slot 0.
    slab.return_blocks(std::span{&s2_handles[0], 1});
    slab.return_blocks(std::span{&s1_handles[0], 1});
    slab.return_blocks(std::span{&c0_handles[0], 1});

    auto pick0 = slab.allocate_blocks(4096);
    auto pick1 = slab.allocate_blocks(4096);
    auto pick2 = slab.allocate_blocks(4096);
    CHECK(c0_ptrs.contains(pick0.blocks()[0].data()));
    CHECK(new_s1_ptrs.contains(pick1.blocks()[0].data()));
    CHECK(new_s2_ptrs.contains(pick2.blocks()[0].data()));

    slab.return_blocks(std::span{&s1_handles[1], 3});
    slab.return_blocks(std::span{&s2_handles[1], 3});
  }

  SECTION(
    "releasing interior chunks 0 and 1 below live chunk 2 leaves holes that subsequent growth "
    "reuses ahead of chunk 2")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    auto c0 = slab.allocate_blocks(4 * 4096);
    auto c1 = slab.allocate_blocks(4 * 4096);
    auto c2 = slab.allocate_blocks(4 * 4096);

    auto const c2_ptrs = block_pointer_set(c2);

    // Free chunks 0 and 1 completely; retain 1 block in chunk 2 (slot 2).
    c0              = {};
    c1              = {};
    auto c2_handles = c2.release_blocks();
    slab.return_blocks(std::span{&c2_handles[1], 3});

    CHECK(slab.release_free_chunks() == 32768);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 3);
    CHECK(slab.allocated_blocks() == 1);

    // Exhaust chunk 2's 3 remaining free blocks without growing.
    auto fill_c2 = slab.allocate_blocks(3 * 4096);
    REQUIRE(fill_c2.size() == 3);
    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 0);
    for (auto const& h : fill_c2.blocks()) {
      CHECK(c2_ptrs.contains(h.data()));
    }

    // Grow two new chunks: they must reuse interior slots 0 and 1 rather than appending at slots
    // 3 and 4 past live slot 2.
    auto new_a = slab.allocate_blocks(4 * 4096);
    auto new_b = slab.allocate_blocks(4 * 4096);
    REQUIRE(slab.total_blocks() == 12);
    REQUIRE(slab.free_blocks() == 0);

    auto const new_a_ptrs = block_pointer_set(new_a);
    auto const new_b_ptrs = block_pointer_set(new_b);

    auto a_handles = new_a.release_blocks();
    auto b_handles = new_b.release_blocks();

    // Return 1 block to chunk 2 first, then new_b, then new_a. Lowest-slot-first placement proves
    // new_a occupies slot 0 and new_b occupies slot 1 ahead of chunk 2 at slot 2.
    slab.return_blocks(std::span{&c2_handles[0], 1});
    slab.return_blocks(std::span{&b_handles[0], 1});
    slab.return_blocks(std::span{&a_handles[0], 1});

    auto first_pick  = slab.allocate_blocks(4096);
    auto second_pick = slab.allocate_blocks(4096);
    auto third_pick  = slab.allocate_blocks(4096);
    CHECK(new_a_ptrs.contains(first_pick.blocks()[0].data()));
    CHECK(new_b_ptrs.contains(second_pick.blocks()[0].data()));
    CHECK(c2_ptrs.contains(third_pick.blocks()[0].data()));

    slab.return_blocks(std::span{&a_handles[1], 3});
    slab.return_blocks(std::span{&b_handles[1], 3});
  }

  SECTION(
    "multi-word bitmap (> 64 chunks) releases across 64-bit word boundaries and reuses slot 0")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 1, .block_alignment = 256}};

    auto all = slab.allocate_blocks(70 * 4096);
    REQUIRE(all.size() == 70);
    auto handles            = all.release_blocks();
    std::byte* const slot68 = handles[68].data();

    // Return every chunk except slot 68 (in bitmap word 1).
    for (std::size_t i = 0; i < handles.size(); ++i) {
      if (i == 68) { continue; }
      slab.return_blocks(std::span{&handles[i], 1});
    }

    CHECK(slab.release_free_chunks() == 69 * 4096);
    CHECK(slab.total_blocks() == 1);
    CHECK(slab.free_blocks() == 0);
    CHECK(slab.allocated_blocks() == 1);

    // Regrow 2 chunks (reusing slots 0 and 1 in word 0), then return slot 68, slot 1, and slot 0.
    auto regrown_0 = slab.allocate_blocks(4096);
    auto regrown_1 = slab.allocate_blocks(4096);
    CHECK(slab.total_blocks() == 3);

    auto r0 = regrown_0.release_blocks();
    auto r1 = regrown_1.release_blocks();
    slab.return_blocks(std::span{&handles[68], 1});
    slab.return_blocks(r1);
    slab.return_blocks(r0);

    auto p0  = slab.allocate_blocks(4096);
    auto p1  = slab.allocate_blocks(4096);
    auto p68 = slab.allocate_blocks(4096);
    CHECK(p0.blocks()[0].data() == r0[0].data());
    CHECK(p1.blocks()[0].data() == r1[0].data());
    CHECK(p68.blocks()[0].data() == slot68);
  }
}

TEST_CASE(
  "release_free_chunks preserves caller CUDA context and handles driver switch/restore "
  "errors",
  "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_RELEASE_CONTEXT_CHILD")) { return; }

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};

  SECTION("contextless caller thread stays contextless across no-op and active release_free_chunks")
  {
    std::exception_ptr failure;
    bool stayed_contextless = false;
    std::size_t released    = 0;

    std::thread{[&] {
      try {
        if (current_context() != nullptr) {
          throw std::runtime_error{"fresh thread started with a CUDA context"};
        }
        pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};
        if (slab.release_free_chunks() != 0 || current_context() != nullptr) {
          throw std::runtime_error{"empty release_free_chunks altered context"};
        }
        {
          auto alloc = slab.allocate_blocks(8 * 4096);
          if (alloc.size() != 8) { throw std::runtime_error{"unexpected alloc size"}; }
        }
        released = slab.release_free_chunks();
        if (current_context() != nullptr) {
          throw std::runtime_error{"active release_free_chunks left a CUDA context"};
        }
        stayed_contextless = true;
      } catch (...) {
        failure = std::current_exception();
      }
    }}.join();
    if (failure) { std::rethrow_exception(failure); }

    CHECK(stayed_contextless);
    CHECK(released == 32768);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);
  }

  SECTION(
    "no-op release_free_chunks never pushes a CUDA context even when free_blocks >= "
    "blocks_per_chunk across partially occupied chunks")
  {
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

    auto table                 = driver_fault_tracker::make_counting_table();
    table.push_current_context = [](CUcontext) -> CUresult { return CUDA_ERROR_INVALID_CONTEXT; };

    // Case 1: completely empty slab (free_blocks < blocks_per_chunk).
    {
      scoped_driver_api const guard{table};
      CHECK(slab.release_free_chunks() == 0);
    }

    // Case 2: 2 chunks of 4 blocks with 1 block held in each -> free_blocks() == 6 >= 4, yet no
    // chunk is completely free.
    auto c0         = slab.allocate_blocks(4 * 4096);
    auto c1         = slab.allocate_blocks(4 * 4096);
    auto c0_handles = c0.release_blocks();
    auto c1_handles = c1.release_blocks();
    slab.return_blocks(std::span{&c0_handles[1], 3});
    slab.return_blocks(std::span{&c1_handles[1], 3});
    REQUIRE(slab.free_blocks() == 6);

    {
      scoped_driver_api const guard{table};
      CHECK(slab.release_free_chunks() == 0);
    }

    slab.return_blocks(std::span{&c0_handles[0], 1});
    slab.return_blocks(std::span{&c1_handles[0], 1});
    CHECK(slab.release_free_chunks() == 32768);
  }

  struct release_fault_outcome {
    std::string message;
    bool stayed_contextless{false};
    cudaError_t sticky_error{cudaSuccess};
  };

  auto const run_failing_release = [](pinned_host_slab_resource& target,
                                      cucascade::memory::detail::driver_api const& table,
                                      int fail_pop_at = 0) {
    driver_fault_tracker::reset(fail_pop_at);
    scoped_driver_api const guard{table};

    release_fault_outcome out;
    std::exception_ptr unexpected;
    std::thread{[&] {
      try {
        if (current_context() != nullptr) {
          throw std::runtime_error{"fresh thread started with a CUDA context"};
        }
        try {
          (void)target.release_free_chunks();
          throw std::runtime_error{"expected release_free_chunks to throw cucascade::cuda_error"};
        } catch (cucascade::cuda_error const& err) {
          out.message = err.what();
        }
        out.stayed_contextless = (current_context() == nullptr);
        out.sticky_error       = cudaGetLastError();
      } catch (...) {
        unexpected = std::current_exception();
      }
    }}.join();
    if (unexpected) { std::rethrow_exception(unexpected); }
    return out;
  };

  SECTION(
    "cuCtxPushCurrent failure when releasing chunks throws cuda_error with strong guarantee "
    "and allows retry")
  {
    constexpr std::size_t raw_chunk = (4 * 4096) + (4096 - 256);
    pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4, .block_alignment = 4096}};
    {
      auto alloc = slab.allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
    }
    REQUIRE(slab.total_blocks() == 8);
    REQUIRE(slab.free_blocks() == 8);
    REQUIRE(pool.allocated_bytes() == 2 * raw_chunk);
    auto const used_before = pool.used_bytes();
    REQUIRE(used_before >= 2 * raw_chunk);

    auto table                 = driver_fault_tracker::make_counting_table();
    table.push_current_context = [](CUcontext) -> CUresult { return CUDA_ERROR_INVALID_CONTEXT; };
    auto const out             = run_failing_release(slab, table);

    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 8);
    CHECK(pool.allocated_bytes() == 2 * raw_chunk);
    CHECK(pool.used_bytes() == used_before);

    // Retry after restoring the real driver table succeeds cleanly.
    CHECK(slab.release_free_chunks() == 32768);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);
  }

  SECTION(
    "cuCtxPopCurrent failure after releasing chunks throws cuda_error with consistent slab "
    "and pool state")
  {
    std::optional<pinned_host_slab_resource> slab{
      std::in_place, pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4}};
    {
      auto alloc = slab->allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
    }

    auto const table = driver_fault_tracker::make_counting_table();
    auto const out   = run_failing_release(*slab, table, 1);

    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
    CHECK(slab->total_blocks() == 0);
    CHECK(slab->free_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);

    // Destroying the slab does not double-free or assert because released slots are empty.
    slab.reset();
    CHECK(pool.allocated_bytes() == 0);
  }

  SECTION(
    "rejected chunk free throws cuda_error while leaving unfreed chunks live, charged, and "
    "retryable")
  {
    constexpr std::size_t raw_chunk = (4 * 4096) + (4096 - 256);

    auto [slab, slab_stream] = make_slab_with_captured_stream(
      pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4, .block_alignment = 4096});

    std::set<std::byte*> original_ptrs;
    {
      auto alloc = slab.allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
      original_ptrs = block_pointer_set(alloc);
    }
    REQUIRE(slab.total_blocks() == 8);
    REQUIRE(slab.free_blocks() == 8);
    REQUIRE(pool.allocated_bytes() == 2 * raw_chunk);
    auto const used_before = pool.used_bytes();
    REQUIRE(used_before >= 2 * raw_chunk);

    // Put the slab's private stream into an invalidated capture state so cudaFreeAsync rejects the
    // free without releasing the pool allocation.
    scoped_invalidated_stream_capture bad_capture{pool.accessing_devices().front(), slab_stream};

    auto const out = run_failing_release(slab, driver_fault_tracker::make_counting_table());

    CHECK_THAT(out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(out.stayed_contextless);
    CHECK(out.sticky_error == cudaSuccess);
    CHECK(cudaGetLastError() == cudaSuccess);

    // Combined rejected free + context-restore failure must also throw cleanly without aborting
    // debug builds or losing ownership of the chunks.
    auto const combined_out =
      run_failing_release(slab, driver_fault_tracker::make_counting_table(), 1);
    CHECK_THAT(combined_out.message, Catch::Matchers::StartsWith("pinned_host_slab: "));
    CHECK(combined_out.stayed_contextless);
    CHECK(combined_out.sticky_error == cudaSuccess);

    // Both chunks remain live in the slab and charged to the pool.
    CHECK(slab.total_blocks() == 8);
    CHECK(slab.free_blocks() == 8);
    CHECK(pool.allocated_bytes() == 2 * raw_chunk);
    CHECK(pool.used_bytes() == used_before);

    // Warm allocation still reuses the retained free blocks without growing.
    {
      auto reused = slab.allocate_blocks(8 * 4096);
      REQUIRE(reused.size() == 8);
      CHECK(slab.total_blocks() == 8);
      CHECK(slab.free_blocks() == 0);
      CHECK(block_pointer_set(reused) == original_ptrs);
    }
    CHECK(slab.free_blocks() == 8);

    // Clear the invalidated capture state and verify retry releases both chunks cleanly.
    bad_capture.reset();

    CHECK(slab.release_free_chunks() == 32768);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.free_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(pool.used_bytes() == 0);
  }

  SECTION(
    "host heap exhaustion while formatting a CUDA error throws bad_alloc without corrupting slab "
    "or context state")
  {
    constexpr std::size_t raw_chunk = (4 * 4096) + (4096 - 256);
    std::optional<pinned_host_slab_resource> slab;
    cudaStream_t slab_stream{};
    {
      auto [built_slab, captured_stream] = make_slab_with_captured_stream(
        pool, 4096, pinned_host_slab_options{.blocks_per_chunk = 4, .block_alignment = 4096});
      slab.emplace(std::move(built_slab));
      slab_stream = captured_stream;
    }
    {
      auto alloc = slab->allocate_blocks(8 * 4096);
      REQUIRE(alloc.size() == 8);
    }

    auto const run_oom_fault = [](pinned_host_slab_resource& target) {
      bool caught_bad_alloc   = false;
      bool stayed_contextless = false;
      cudaError_t sticky      = cudaErrorUnknown;
      std::exception_ptr unexpected;
      std::thread{[&] {
        try {
          if (current_context() != nullptr) {
            throw std::runtime_error{"fresh thread started with a CUDA context"};
          }
          {
            cucascade::test::scoped_allocation_counter counter;
            counter.fail_from(1);
            try {
              (void)target.release_free_chunks();
            } catch (std::bad_alloc const&) {
              caught_bad_alloc = true;
            }
          }
          stayed_contextless = (current_context() == nullptr);
          sticky             = cudaGetLastError();
        } catch (...) {
          unexpected = std::current_exception();
        }
      }}.join();
      if (unexpected) { std::rethrow_exception(unexpected); }
      return std::tuple{caught_bad_alloc, stayed_contextless, sticky};
    };

    // Rejected free + fail_from(1): formatting cucascade::cuda_error throws std::bad_alloc after
    // restoring the caller's context, leaving both chunks live and retryable.
    {
      scoped_invalidated_stream_capture const bad_capture{pool.accessing_devices().front(),
                                                          slab_stream};
      auto const [caught_bad_alloc, stayed_contextless, sticky] = run_oom_fault(*slab);
      CHECK(caught_bad_alloc);
      CHECK(stayed_contextless);
      CHECK(sticky == cudaSuccess);
      CHECK(slab->total_blocks() == 8);
      CHECK(slab->free_blocks() == 8);
      CHECK(pool.allocated_bytes() == 2 * raw_chunk);
    }

    // Post-release pop failure + fail_from(1): chunks are already freed and cleared before the
    // error message fails to allocate, so slab teardown does not double-free or assert.
    {
      auto const table = driver_fault_tracker::make_counting_table();
      driver_fault_tracker::reset(1);
      scoped_driver_api const guard{table};
      auto const [caught_bad_alloc, stayed_contextless, sticky] = run_oom_fault(*slab);
      CHECK(caught_bad_alloc);
      CHECK(stayed_contextless);
      CHECK(sticky == cudaSuccess);
      CHECK(slab->total_blocks() == 0);
      CHECK(slab->free_blocks() == 0);
      CHECK(pool.allocated_bytes() == 0);
      CHECK(pool.used_bytes() == 0);
    }

    slab.reset();
    CHECK(pool.allocated_bytes() == 0);
  }
}

TEST_CASE("Concurrent allocate_blocks and return_blocks racing release_free_chunks",
          "[pinned_host_slab]")
{
  if (run_in_child_without_gpu_pool("CUCASCADE_PINNED_HOST_SLAB_RELEASE_CONCURRENCY_CHILD")) {
    return;
  }

  constexpr std::size_t alloc_threads   = 6;
  constexpr std::size_t release_threads = 2;
  constexpr std::size_t total_threads   = alloc_threads + release_threads;
  constexpr std::size_t iterations      = 200;

  pinned_host_pool_memory_resource pool{test_numa_node, pool_limit};
  pinned_host_slab_resource slab{pool, 4096, {.blocks_per_chunk = 4}};

  std::atomic<bool> start_gate{false};
  std::atomic<bool> aborted{false};
  std::atomic<bool> recorded_failure{false};
  std::atomic<std::size_t> finished_workers{0};
  std::exception_ptr first_failure;

  auto const record_worker_exception = [&]() noexcept {
    aborted.store(true, std::memory_order_release);
    if (!recorded_failure.exchange(true, std::memory_order_acq_rel)) {
      first_failure = std::current_exception();
    }
  };

  {
    std::vector<std::jthread> workers;
    workers.reserve(total_threads);
    auto const abort_on_exit = cucascade::utils::on_scope_exit(
      [&]() noexcept { aborted.store(true, std::memory_order_release); });

    auto const spawn_worker = [&](char const* gate_label, auto body) {
      workers.emplace_back([&, gate_label, body = std::move(body)] {
        auto const mark_done = cucascade::utils::on_scope_exit(
          [&]() noexcept { finished_workers.fetch_add(1, std::memory_order_release); });
        try {
          wait_until(
            [&] {
              return start_gate.load(std::memory_order_acquire) ||
                     aborted.load(std::memory_order_acquire);
            },
            gate_label,
            4096);
          if (aborted.load(std::memory_order_acquire)) { return; }
          body();
        } catch (...) {
          record_worker_exception();
        }
      });
    };

    {
      auto const release_gate = cucascade::utils::on_scope_exit([&]() noexcept {
        if (workers.size() < total_threads) { aborted.store(true, std::memory_order_release); }
        start_gate.store(true, std::memory_order_release);
      });

      for (std::size_t tid = 0; tid < alloc_threads; ++tid) {
        spawn_worker("waiting for concurrent release_free_chunks start gate", [&, tid] {
          auto const tag = static_cast<std::byte>((tid + 1) * 29u);
          for (std::size_t iter = 0; iter < iterations; ++iter) {
            if (aborted.load(std::memory_order_acquire)) { return; }

            auto const nblocks = ((iter + tid) % 7) + 1;
            auto primary       = slab.allocate_blocks(nblocks * 4096);
            std::optional<pinned_host_slab_resource::allocation> burst;
            if ((iter % 5) == 0) {
              // Periodically spike an extra whole chunk so chunks drain and regrow under race.
              burst.emplace(slab.allocate_blocks(4 * 4096));
            }

            for (std::size_t b = 0; b < primary.size(); ++b) {
              primary[b][0]    = tag;
              primary[b][2048] = tag;
              primary[b][4095] = tag;
            }
            if (burst.has_value()) {
              for (std::size_t b = 0; b < burst->size(); ++b) {
                (*burst)[b][0]    = tag;
                (*burst)[b][4095] = tag;
              }
            }

            (void)slab.free_blocks();
            (void)slab.total_blocks();
            (void)slab.allocated_blocks();
            (void)slab.peak_allocated_blocks();

            for (std::size_t b = 0; b < primary.size(); ++b) {
              if (primary[b][0] != tag || primary[b][2048] != tag || primary[b][4095] != tag) {
                throw std::runtime_error{"concurrent block tag corruption during chunk release"};
              }
            }
            if (burst.has_value()) {
              for (std::size_t b = 0; b < burst->size(); ++b) {
                if ((*burst)[b][0] != tag || (*burst)[b][4095] != tag) {
                  throw std::runtime_error{"concurrent burst block tag corruption"};
                }
              }
              burst.reset();
            }

            if ((iter & 1u) == 0u) {
              auto handles = primary.release_blocks();
              std::ranges::reverse(handles);
              auto const split = handles.size() / 2;
              slab.return_blocks(std::span{handles.data(), split});
              slab.return_blocks(std::span{handles.data() + split, handles.size() - split});
            } else {
              primary = {};
            }

            if ((iter % 11) == 0) {
              auto const bytes = slab.release_free_chunks();
              if ((bytes % slab.chunk_bytes()) != 0) {
                throw std::runtime_error{"released byte count not a multiple of chunk_bytes()"};
              }
            }
          }
        });
      }

      for (std::size_t r = 0; r < release_threads; ++r) {
        spawn_worker("waiting for concurrent releaser start gate", [&] {
          for (std::size_t iter = 0; iter < iterations; ++iter) {
            if (aborted.load(std::memory_order_acquire)) { return; }
            auto const bytes = slab.release_free_chunks();
            if ((bytes % slab.chunk_bytes()) != 0) {
              throw std::runtime_error{"releaser saw byte count not a multiple of chunk_bytes()"};
            }
            (void)slab.free_blocks();
            (void)slab.total_blocks();
          }
        });
      }
    }

    wait_until([&] { return finished_workers.load(std::memory_order_acquire) == total_threads; },
               "waiting for concurrent release_free_chunks workers");
  }

  if (first_failure) { std::rethrow_exception(first_failure); }

  auto const remaining_total = slab.total_blocks();
  CHECK(slab.allocated_blocks() == 0);
  CHECK(slab.free_blocks() == remaining_total);
  CHECK(slab.peak_allocated_blocks() >= 1);

  CHECK(slab.release_free_chunks() == remaining_total * slab.block_size());
  CHECK(slab.total_blocks() == 0);
  CHECK(slab.free_blocks() == 0);
  CHECK(slab.allocated_blocks() == 0);
  CHECK(pool.allocated_bytes() == 0);
  CHECK(pool.used_bytes() == 0);
}
