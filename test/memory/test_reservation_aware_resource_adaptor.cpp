/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
 * Test Tags:
 * [reservation_aware] - reservation_aware_resource_adaptor behavior
 * [oom]               - out-of-memory diagnostics
 * [pool]              - borrowed CUDA memory-pool identity
 * [gpu]               - requires a CUDA device
 *
 * These tests cover the adaptor's borrowed pool accessor and its OOM diagnostics. The adaptor
 * recovers a handle from supported upstream resources via cuda::mr::resource_cast, accepts an
 * explicit handle for resources that cannot expose one, and otherwise reports a null handle.
 *
 * They also cover how growing a reservation is charged to the adaptor's allocated bytes.
 */

#include "utils/allocation_counter.hpp"
#include "utils/detached_task.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/cuda/stream.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/null_device_memory_resource.hpp>
#include <cucascade/memory/oom_handling_policy.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace cucascade::memory;

namespace {

// A capacity far smaller than the request below, so the adaptor's own tracked
// limit is exceeded before it ever touches the upstream allocator. This yields a
// deterministic OOM without depending on how much GPU memory is actually free.
constexpr std::size_t tiny_capacity   = 1024;
constexpr std::size_t oversized_bytes = 1ULL << 20;  // 1 MiB >> tiny_capacity

reservation_aware_resource_adaptor make_adaptor(::cuda::mr::device_resource_ref upstream,
                                                cudaMemPool_t pool = nullptr)
{
  return reservation_aware_resource_adaptor{
    memory_space_id{Tier::GPU, 0},
    upstream,
    tiny_capacity,
    tiny_capacity,
    nullptr,
    nullptr,
    reservation_aware_resource_adaptor::AllocationTrackingScope::PER_STREAM,
    pool};
}

bool has_cuda_device()
{
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

// Builds an adaptor over `upstream` with a tiny capacity, forces an OOM, and
// returns the pool handle carried by the thrown cucascade_out_of_memory.
cudaMemPool_t oom_pool_handle_for(::cuda::mr::device_resource_ref upstream)
{
  reservation_aware_resource_adaptor adaptor{
    memory_space_id{Tier::GPU, 0}, upstream, tiny_capacity, tiny_capacity};

  try {
    adaptor.allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, oversized_bytes, 256);
  } catch (const cucascade_out_of_memory& e) {
    // Compare underlying values rather than the enums directly: MemoryError has an
    // is_error_code_enum specialization, so a Catch2 comparison of MemoryError would
    // instantiate the error-code streaming path and pull in make_error_code(), which
    // error.hpp declares inline but never defines.
    REQUIRE(static_cast<int>(e.error_kind) == static_cast<int>(MemoryError::LIMIT_EXCEEDED));
    return e.pool_handle;
  }
  FAIL("expected the oversized allocation to throw cucascade_out_of_memory");
  return nullptr;
}

constexpr std::size_t chunk = 1 << 20;

/// One GPU space (device 0) over the current device resource, so a test can reserve from it and
/// attach the reservation to a stream.
std::unique_ptr<memory_reservation_manager> make_gpu_memory(std::size_t capacity,
                                                            bool per_stream_reservation = true)
{
  gpu_memory_space_config config;
  config.device_id                  = 0;
  config.memory_capacity            = capacity;
  config.per_stream_reservation     = per_stream_reservation;
  config.reservation_limit_fraction = 1.0;
  config.mr_factory_fn              = cucascade::test::make_shared_current_device_resource;
  std::vector<memory_space_config> configs;
  configs.emplace_back(config);
  return std::make_unique<memory_reservation_manager>(std::move(configs));
}

reservation_aware_resource_adaptor* gpu_adaptor(memory_reservation_manager& memory)
{
  return memory.get_memory_space(Tier::GPU, 0)
    ->get_memory_resource_as<reservation_aware_resource_adaptor>();
}

/// Lets allocations run past the reservation, like the ignore policy, and hands the test the
/// reservation's arena, which only the stream's tracker holds once the reservation is attached.
class capture_arena_policy : public reservation_limit_policy {
 public:
  explicit capture_arena_policy(reserved_arena** arena) : _arena(arena) {}

  void handle_over_reservation([[maybe_unused]] ::cuda::stream_ref stream,
                               [[maybe_unused]] std::size_t requested_bytes,
                               [[maybe_unused]] std::size_t current_allocated,
                               reserved_arena* reserved_bytes) override
  {
    *_arena = reserved_bytes;
  }

  std::string get_policy_name() const override { return "capture_arena"; }

 private:
  reserved_arena** _arena;
};

/// Counts its calls and gives up, as the default OOM policy does.
class counting_oom_policy : public oom_handling_policy {
 public:
  explicit counting_oom_policy(std::atomic<int>& calls) : _calls(calls) {}

  std::string get_policy_name() const noexcept override { return "counting_oom"; }

 protected:
  void* do_handle_oom([[maybe_unused]] std::size_t bytes,
                      [[maybe_unused]] ::cuda::stream_ref stream,
                      std::exception_ptr eptr,
                      [[maybe_unused]] RetryFunc retry_alloc) override
  {
    _calls.fetch_add(1);
    std::rethrow_exception(eptr);
  }

 private:
  std::atomic<int>& _calls;
};

/// Resets the key of the failed allocation, then gives up. The key's state owns this policy, so
/// the reset must not destroy it while its callback runs; `destroyed_in_callback` records that.
class resetting_oom_policy : public oom_handling_policy {
 public:
  struct shared_state {
    std::atomic<bool> in_callback{false};
    std::atomic<bool> destroyed_in_callback{false};
  };

  resetting_oom_policy(reservation_aware_resource_adaptor& mr, shared_state& state)
    : _mr(mr), _state(state)
  {
  }

  ~resetting_oom_policy() override
  {
    if (_state.in_callback.load()) { _state.destroyed_in_callback.store(true); }
  }

  std::string get_policy_name() const noexcept override { return "resetting_oom"; }

 protected:
  void* do_handle_oom([[maybe_unused]] std::size_t bytes,
                      ::cuda::stream_ref stream,
                      std::exception_ptr eptr,
                      [[maybe_unused]] RetryFunc retry_alloc) override
  {
    // Through a local, so nothing below reads this object after the reset.
    auto& state = _state;
    state.in_callback.store(true);
    _mr.reset_stream_reservation(stream);
    state.in_callback.store(false);
    std::rethrow_exception(eptr);
  }

 private:
  reservation_aware_resource_adaptor& _mr;
  shared_state& _state;
};

/// Asks the resource about a key from its destructor, which takes the tracker's lock.
class querying_oom_policy : public oom_handling_policy {
 public:
  querying_oom_policy(reservation_aware_resource_adaptor& mr,
                      ::cuda::stream_ref stream,
                      std::atomic<int>& destroyed)
    : _mr(mr), _stream(stream), _destroyed(destroyed)
  {
  }

  ~querying_oom_policy() override
  {
    static_cast<void>(_mr.is_stream_tracked(_stream));
    _destroyed.fetch_add(1);
  }

  std::string get_policy_name() const noexcept override { return "querying_oom"; }

 protected:
  void* do_handle_oom([[maybe_unused]] std::size_t bytes,
                      [[maybe_unused]] ::cuda::stream_ref stream,
                      std::exception_ptr eptr,
                      [[maybe_unused]] RetryFunc retry_alloc) override
  {
    std::rethrow_exception(eptr);
  }

 private:
  reservation_aware_resource_adaptor& _mr;
  ::cuda::stream_ref _stream;
  std::atomic<int>& _destroyed;
};

/// Blocks in its callback until the test releases it, then gives up. Records whether it was
/// destroyed, and whether that happened while the callback was still running.
class blocking_oom_policy : public oom_handling_policy {
 public:
  struct shared_state {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered{false};
    bool released{false};
    std::atomic<bool> in_callback{false};
    std::atomic<bool> policy_destroyed{false};
    std::atomic<bool> destroyed_while_in_callback{false};

    /// False if the callback was not entered in time.
    [[nodiscard]] bool wait_until_entered()
    {
      std::unique_lock lock(mutex);
      return changed.wait_for(lock, std::chrono::seconds(30), [this] { return entered; });
    }

    void release()
    {
      {
        std::lock_guard lock(mutex);
        released = true;
      }
      changed.notify_all();
    }
  };

  explicit blocking_oom_policy(shared_state& state) : _state(state) {}

  ~blocking_oom_policy() override
  {
    if (_state.in_callback.load()) { _state.destroyed_while_in_callback.store(true); }
    _state.policy_destroyed.store(true);
  }

  std::string get_policy_name() const noexcept override { return "blocking_oom"; }

 protected:
  void* do_handle_oom([[maybe_unused]] std::size_t bytes,
                      [[maybe_unused]] ::cuda::stream_ref stream,
                      std::exception_ptr eptr,
                      [[maybe_unused]] RetryFunc retry_alloc) override
  {
    _state.in_callback.store(true);
    {
      std::unique_lock lock(_state.mutex);
      _state.entered = true;
      _state.changed.notify_all();
      // Bounded, so a failed test does not hang.
      _state.changed.wait_for(lock, std::chrono::seconds(30), [this] { return _state.released; });
    }
    _state.in_callback.store(false);
    std::rethrow_exception(eptr);
  }

 private:
  shared_state& _state;
};

}  // namespace

TEST_CASE("Pool accessor exposes pools discovered from supported RMM resources",
          "[reservation_aware][pool][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  SECTION("cuda_async_memory_resource")
  {
    rmm::mr::cuda_async_memory_resource upstream{};
    auto adaptor = make_adaptor(::cuda::mr::device_resource_ref{upstream});
    CHECK(adaptor.pool_handle() == upstream.pool_handle());
  }

  SECTION("cuda_async_view_memory_resource")
  {
    cudaMemPool_t default_pool = nullptr;
    REQUIRE(cudaDeviceGetDefaultMemPool(&default_pool, 0) == cudaSuccess);
    rmm::mr::cuda_async_view_memory_resource upstream{default_pool};
    auto adaptor = make_adaptor(::cuda::mr::device_resource_ref{upstream});
    CHECK(adaptor.pool_handle() == upstream.pool_handle());
  }

#if CUDART_VERSION >= 13000
  SECTION("cuda_async_managed_memory_resource")
  {
    rmm::mr::cuda_async_managed_memory_resource upstream{};
    auto adaptor = make_adaptor(::cuda::mr::device_resource_ref{upstream});
    CHECK(adaptor.pool_handle() == upstream.pool_handle());
  }
#endif
}

TEST_CASE("Pool accessor is null when the upstream pool is unknown",
          "[reservation_aware][pool][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  rmm::mr::cuda_memory_resource upstream{};
  auto adaptor = make_adaptor(::cuda::mr::device_resource_ref{upstream});
  CHECK(adaptor.pool_handle() == nullptr);
}

TEST_CASE("Pool accessor preserves explicit handles through shared wrapper copies",
          "[reservation_aware][pool][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  rmm::mr::cuda_async_memory_resource upstream{};
  cudaMemPool_t explicit_pool = nullptr;
  REQUIRE(cudaDeviceGetDefaultMemPool(&explicit_pool, 0) == cudaSuccess);
  // Otherwise the copy could report the upstream pool and still match.
  REQUIRE(explicit_pool != upstream.pool_handle());

  auto copy = [&] {
    auto adaptor = make_adaptor(::cuda::mr::device_resource_ref{upstream}, explicit_pool);
    CHECK(adaptor.pool_handle() == explicit_pool);
    // Construct from an lvalue so the shared wrapper is copied rather than moved or elided.
    return reservation_aware_resource_adaptor{adaptor};
  }();

  CHECK(copy.pool_handle() == explicit_pool);
}

TEST_CASE("OOM reports the pool of a cuda_async_memory_resource upstream",
          "[reservation_aware][oom][gpu]")
{
  if (!has_cuda_device()) { return; }

  rmm::mr::cuda_async_memory_resource async_mr{};
  auto reported = oom_pool_handle_for(::cuda::mr::device_resource_ref{async_mr});

  CHECK(reported != nullptr);
  CHECK(reported == async_mr.pool_handle());
}

TEST_CASE("OOM reports the viewed pool of a cuda_async_view_memory_resource upstream",
          "[reservation_aware][oom][gpu]")
{
  if (!has_cuda_device()) { return; }

  cudaMemPool_t default_pool = nullptr;
  REQUIRE(cudaDeviceGetDefaultMemPool(&default_pool, 0) == cudaSuccess);
  REQUIRE(default_pool != nullptr);

  rmm::mr::cuda_async_view_memory_resource view_mr{default_pool};
  auto reported = oom_pool_handle_for(::cuda::mr::device_resource_ref{view_mr});

  CHECK(reported == default_pool);
  CHECK(reported == view_mr.pool_handle());
}

// cuda_async_managed_memory_resource requires CUDA 13.0 or higher (stream-ordered
// managed memory pools). Guarded at compile time so the CUDA 12 track skips it.
#if CUDART_VERSION >= 13000
TEST_CASE("OOM reports the default managed pool of a cuda_async_managed_memory_resource upstream",
          "[reservation_aware][oom][gpu]")
{
  if (!has_cuda_device()) { return; }

  rmm::mr::cuda_async_managed_memory_resource managed_mr{};
  auto reported = oom_pool_handle_for(::cuda::mr::device_resource_ref{managed_mr});

  CHECK(reported != nullptr);
  CHECK(reported == managed_mr.pool_handle());
}
#endif

TEST_CASE("OOM reports a null pool for a non-pool upstream (cuda_memory_resource)",
          "[reservation_aware][oom][gpu]")
{
  if (!has_cuda_device()) { return; }

  rmm::mr::cuda_memory_resource cuda_mr{};
  auto reported = oom_pool_handle_for(::cuda::mr::device_resource_ref{cuda_mr});

  CHECK(reported == nullptr);
}

TEST_CASE("An explicitly supplied pool handle overrides upstream introspection",
          "[reservation_aware][oom][gpu]")
{
  if (!has_cuda_device()) { return; }

  // Upstream owns pool A, but we hand the adaptor a different handle B; the OOM
  // must report B, proving the explicit argument wins over recovery.
  rmm::mr::cuda_async_memory_resource async_mr{};
  cudaMemPool_t explicit_pool = nullptr;
  REQUIRE(cudaDeviceGetDefaultMemPool(&explicit_pool, 0) == cudaSuccess);
  REQUIRE(explicit_pool != async_mr.pool_handle());

  reservation_aware_resource_adaptor adaptor{
    memory_space_id{Tier::GPU, 0},
    ::cuda::mr::device_resource_ref{async_mr},
    tiny_capacity,
    tiny_capacity,
    nullptr,
    nullptr,
    reservation_aware_resource_adaptor::AllocationTrackingScope::PER_STREAM,
    explicit_pool};

  CHECK(adaptor.pool_handle() == explicit_pool);

  try {
    adaptor.allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, oversized_bytes, 256);
    FAIL("expected the oversized allocation to throw cucascade_out_of_memory");
  } catch (const cucascade_out_of_memory& e) {
    CHECK(e.pool_handle == explicit_pool);
    CHECK(e.pool_handle != async_mr.pool_handle());
  }
}

TEST_CASE("Growing a device reservation over bytes allocated past it does not charge them again",
          "[reservation_aware][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  constexpr std::size_t reserved = 2 * chunk;
  auto memory                    = make_gpu_memory(64 * chunk);
  auto* mr                       = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;
  reserved_arena* arena = nullptr;
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, reserved),
    std::make_unique<capture_arena_policy>(&arena)));

  // Two chunks inside the reservation and two past it, already charged.
  void* ptr = mr->allocate(stream, 4 * chunk, 256);
  REQUIRE(arena != nullptr);
  REQUIRE(mr->get_total_allocated_bytes() == baseline + 4 * chunk);

  // The grown reservation covers exactly the four chunks in use: nothing new is charged.
  REQUIRE(arena->grow_by(2 * chunk));
  REQUIRE(arena->size() == static_cast<std::int64_t>(4 * chunk));
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);

  mr->deallocate(stream, ptr, 4 * chunk, 256);
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);  // the reservation stays charged

  mr->reset_stream_reservation(stream);  // releases the reservation
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("Growing a device reservation partly over bytes allocated past it charges only the rest",
          "[reservation_aware][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  constexpr std::size_t reserved = 2 * chunk;
  auto memory                    = make_gpu_memory(64 * chunk);
  auto* mr                       = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;
  reserved_arena* arena = nullptr;
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, reserved),
    std::make_unique<capture_arena_policy>(&arena)));

  // One chunk past the reservation; growing by two covers it and reserves one new chunk.
  void* ptr = mr->allocate(stream, 3 * chunk, 256);
  REQUIRE(arena != nullptr);
  REQUIRE(mr->get_total_allocated_bytes() == baseline + 3 * chunk);
  REQUIRE(arena->grow_by(2 * chunk));
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);

  mr->deallocate(stream, ptr, 3 * chunk, 256);
  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("Reservation growth uses a bounded deficit", "[reservation_aware][reservation_growth]")
{
  struct recording_arena final : reserved_arena {
    using reserved_arena::reserved_arena;

    bool grow_by(std::size_t bytes) override
    {
      attempts.push_back(bytes);
      return false;
    }

    void shrink_to_fit() override {}

    std::vector<std::size_t> attempts;
  } arena(4 * chunk);

  auto const stream = ::cuda::stream_ref{cudaStream_t{nullptr}};
  SECTION("A request covered by the current reservation does not call grow")
  {
    increase_reservation_limit_policy policy;
    policy.handle_over_reservation(stream, 2 * chunk, chunk, &arena);
    policy.handle_over_reservation(stream, 3 * chunk, chunk, &arena);
    CHECK(arena.attempts.empty());
  }

  SECTION("Excessive padding falls back to the required growth")
  {
    increase_reservation_limit_policy policy(std::numeric_limits<double>::max());
    auto const max_growth = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) -
                            static_cast<std::size_t>(arena.size());
    REQUIRE_THROWS_AS(policy.handle_over_reservation(stream, 4 * chunk, chunk, &arena),
                      rmm::out_of_memory);
    REQUIRE((arena.attempts == std::vector<std::size_t>{max_growth, chunk}));
  }
}

TEST_CASE("Competing requests on one stream grow from the latest allocation count",
          "[reservation_aware][reservation_growth][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }
  using namespace std::chrono_literals;
  struct gated_growth : increase_reservation_limit_policy {
    gated_growth() : increase_reservation_limit_policy(1.0) {}
    std::promise<void> first_callback;
    std::promise<void> competing_request;
    std::vector<std::size_t> observed;

    void handle_over_reservation(::cuda::stream_ref stream,
                                 std::size_t bytes,
                                 std::size_t allocated,
                                 reserved_arena* arena) override
    {
      observed.push_back(allocated);
      if (observed.size() == 1) {
        first_callback.set_value();
        if (competing_request.get_future().wait_for(5s) != std::future_status::ready) {
          throw std::runtime_error("timed out waiting for competing allocation");
        }
        // Allow the contender to reach arbitration while this request still owns it.
        std::this_thread::sleep_for(50ms);
      }
      increase_reservation_limit_policy::handle_over_reservation(stream, bytes, allocated, arena);
    }
  };
  auto memory = make_gpu_memory(8 * chunk);
  auto* mr    = gpu_adaptor(*memory);
  rmm::cuda_stream stream;
  auto policy  = std::make_unique<gated_growth>();
  auto* gate   = policy.get();
  auto entered = gate->first_callback.get_future();
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, chunk),
    std::move(policy)));
  auto allocate = [&] { return mr->allocate(stream, 2 * chunk, 256); };
  auto first    = std::async(std::launch::async, allocate);
  REQUIRE(entered.wait_for(5s) == std::future_status::ready);
  gate->competing_request.set_value();
  auto* second_ptr = allocate();
  auto* first_ptr  = first.get();
  CHECK((gate->observed == std::vector<std::size_t>{0, 2 * chunk}));
  CHECK(mr->get_total_reserved_bytes() == 4 * chunk);
  mr->deallocate(stream, first_ptr, 2 * chunk, 256);
  mr->deallocate(stream, second_ptr, 2 * chunk, 256);
  mr->reset_stream_reservation(stream);
}

TEST_CASE("A free from before stream attachment credits the next reservation growth",
          "[reservation_aware][reservation_growth][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }
  auto memory = make_gpu_memory(4 * chunk);
  auto* mr    = gpu_adaptor(*memory);
  rmm::cuda_stream stream;
  auto* original = mr->allocate(stream, chunk, 256);
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, 2 * chunk),
    std::make_unique<increase_reservation_limit_policy>(1.0)));
  mr->deallocate(stream, original, chunk, 256);
  auto* allocation = mr->allocate(stream, 4 * chunk, 256);
  CHECK(mr->get_total_reserved_bytes() == 3 * chunk);
  mr->deallocate(stream, allocation, 4 * chunk, 256);
  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A policy that grows a device reservation charges the triggering allocation once",
          "[reservation_aware][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  constexpr std::size_t reserved = 2 * chunk;
  auto memory                    = make_gpu_memory(64 * chunk);
  auto* mr                       = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, reserved),
    std::make_unique<increase_reservation_limit_policy>(1.0)));

  // The policy grows the reservation to exactly the allocation, so the allocation is covered by
  // the reservation and charges nothing on top of it.
  void* ptr = mr->allocate(stream, 4 * chunk, 256);
  REQUIRE(mr->get_total_reserved_bytes() == 4 * chunk);
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);

  mr->deallocate(stream, ptr, 4 * chunk, 256);
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);  // the reservation stays charged

  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A failed allocation past a device reservation leaves the charged bytes unchanged",
          "[reservation_aware][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  constexpr std::size_t reserved = 2 * chunk;
  auto memory                    = make_gpu_memory(64 * chunk);
  auto* mr                       = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;  // the default policy lets allocations run past the reservation
  REQUIRE(mr->attach_reservation_to_tracker(
    stream, memory->request_reservation(specific_memory_space{Tier::GPU, 0}, reserved)));

  void* ptr = mr->allocate(stream, chunk, 256);  // inside the reservation

  // Crosses the end of the reservation and exceeds the capacity, so it is undone.
  REQUIRE_THROWS_AS(mr->allocate(stream, 128 * chunk, 256), cucascade_out_of_memory);
  CHECK(mr->get_total_allocated_bytes() == baseline + reserved);
  CHECK(mr->get_allocated_bytes(stream) == chunk);

  mr->deallocate(stream, ptr, chunk, 256);
  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
}

TEST_CASE("Growing a device reservation while another thread allocates past it keeps the charges",
          "[reservation_aware][gpu]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  constexpr std::size_t reserved   = chunk;
  constexpr std::size_t alloc_size = 32 * chunk;
  constexpr std::size_t grow_step  = 4096;
  constexpr int max_grows          = 12288;  // 48 chunks, less than the two allocations
  constexpr int rounds             = 500;
  auto memory                      = make_gpu_memory(256 * chunk);
  auto* mr                         = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;
  reserved_arena* arena = nullptr;
  REQUIRE(mr->attach_reservation_to_tracker(
    stream,
    memory->request_reservation(specific_memory_space{Tier::GPU, 0}, reserved),
    std::make_unique<capture_arena_policy>(&arena)));

  // Hand the test the arena before the threads start.
  mr->deallocate(stream, mr->allocate(stream, 2 * chunk, 256), 2 * chunk, 256);
  REQUIRE(arena != nullptr);

  // The two allocations together always end past the reservation, and the first one crosses its
  // end until the reservation has grown past it.
  std::atomic<bool> allocator_done{false};
  int grows = 0;
  // A copy, since the policy writes arena again on every allocation past the end.
  std::thread grower([&, target = arena]() {
    while (!allocator_done.load() && grows < max_grows) {
      if (target->grow_by(grow_step)) { ++grows; }
      std::this_thread::yield();
    }
  });
  std::thread allocator([&]() {
    for (int i = 0; i < rounds; ++i) {
      void* first  = mr->allocate(stream, alloc_size, 256);
      void* second = mr->allocate(stream, alloc_size, 256);
      mr->deallocate(stream, first, alloc_size, 256);
      mr->deallocate(stream, second, alloc_size, 256);
    }
    allocator_done.store(true);
  });
  allocator.join();
  grower.join();
  stream.synchronize();

  REQUIRE(grows > 0);
  auto const grown = reserved + static_cast<std::size_t>(grows) * grow_step;
  CHECK(arena->size() == static_cast<std::int64_t>(grown));
  CHECK(mr->get_total_allocated_bytes() == baseline + grown);  // the reservation stays charged

  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE(
  "A reservation override charges memory that outlives its work to a reservation of its own",
  "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};

  // The surrounding work: a reservation of four chunks, one of them in use.
  rmm::cuda_stream stream;
  REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, 4 * chunk)));
  void* working = mr->allocate(stream, chunk, 256);
  REQUIRE(mr->get_allocated_bytes(stream) == chunk);

  // Memory that outlives the work is allocated under a reservation of two chunks of its own.
  void* kept = nullptr;
  {
    auto const charged =
      mr->override_reservation(stream, memory->request_reservation(gpu, 2 * chunk));
    kept = mr->allocate(stream, chunk, 256);
    CHECK(mr->get_allocated_bytes(stream) == chunk);  // the override's, not the work's
    CHECK(mr->get_total_allocated_bytes() == baseline + 6 * chunk);
  }
  // The work's reservation is back and never saw the kept chunk. The override's unused chunk
  // is released; the kept chunk stays counted, held by no reservation.
  CHECK(mr->is_stream_tracked(stream));
  CHECK(mr->get_allocated_bytes(stream) == chunk);
  CHECK(mr->get_peak_allocated_bytes(stream) == chunk);
  CHECK(mr->get_total_allocated_bytes() == baseline + 5 * chunk);

  // Freed under an override with no reservation, the kept chunk leaves the total at once and
  // is not credited to the work's reservation.
  {
    auto const uncharged = mr->override_reservation(stream, nullptr);
    CHECK_FALSE(mr->is_stream_tracked(stream));
    mr->deallocate(stream, kept, chunk, 256);
  }
  CHECK(mr->get_allocated_bytes(stream) == chunk);
  CHECK(mr->get_total_allocated_bytes() == baseline + 4 * chunk);

  mr->deallocate(stream, working, chunk, 256);
  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation override leaves an untracked key untracked",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  void* kept = nullptr;
  {
    auto const charged = mr->override_reservation(stream, memory->request_reservation(gpu, chunk));
    CHECK(mr->is_stream_tracked(stream));
    kept = mr->allocate(stream, chunk, 256);
  }
  CHECK_FALSE(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_allocated_bytes() == baseline + chunk);

  // The key takes a reservation as any untracked key does.
  REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, chunk)));
  mr->reset_stream_reservation(stream);

  mr->deallocate(stream, kept, chunk, 256);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("Nested reservation overrides are put back in reverse order",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, 4 * chunk)));
  void* working = mr->allocate(stream, 2 * chunk, 256);
  {
    auto const outer = mr->override_reservation(stream, memory->request_reservation(gpu, chunk));
    void* in_outer   = mr->allocate(stream, chunk, 256);
    {
      auto const inner = mr->override_reservation(stream, nullptr);
      CHECK_FALSE(mr->is_stream_tracked(stream));
    }
    CHECK(mr->get_allocated_bytes(stream) == chunk);  // the outer override again
    mr->deallocate(stream, in_outer, chunk, 256);
  }
  CHECK(mr->get_allocated_bytes(stream) == 2 * chunk);  // the work's reservation again

  mr->deallocate(stream, working, 2 * chunk, 256);
  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation override rejects a reservation made by another resource",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  auto memory = make_gpu_memory(64 * chunk);
  auto other  = make_gpu_memory(64 * chunk);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const gpu = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  REQUIRE_THROWS_AS(mr->override_reservation(stream, other->request_reservation(gpu, chunk)),
                    std::invalid_argument);
  CHECK_FALSE(mr->is_stream_tracked(stream));
  CHECK(gpu_adaptor(*other)->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation override without a limit policy uses the resource's default",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};
  mr->set_default_policy(std::make_unique<fail_reservation_limit_policy>());

  rmm::cuda_stream stream;
  {
    auto const charged = mr->override_reservation(stream, memory->request_reservation(gpu, chunk));
    CHECK_THROWS_AS(mr->allocate(stream, 2 * chunk, 256), rmm::out_of_memory);
  }
  {
    // A policy named for the override wins over the default.
    auto const charged =
      mr->override_reservation(stream,
                               memory->request_reservation(gpu, chunk),
                               std::make_unique<ignore_reservation_limit_policy>());
    void* over = mr->allocate(stream, 2 * chunk, 256);
    mr->deallocate(stream, over, 2 * chunk, 256);
  }
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation override with no reservation still uses its OOM policy",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();

  rmm::cuda_stream stream;
  std::atomic<int> calls{0};
  {
    auto const uncharged = mr->override_reservation(
      stream, nullptr, nullptr, std::make_unique<counting_oom_policy>(calls));
    CHECK_FALSE(mr->is_stream_tracked(stream));
    CHECK_THROWS_AS(mr->allocate(stream, 128 * chunk, 256), rmm::out_of_memory);
    CHECK(calls.load() == 1);
  }
  // Outside the override the resource's own OOM policy is back.
  CHECK_THROWS_AS(mr->allocate(stream, 128 * chunk, 256), rmm::out_of_memory);
  CHECK(calls.load() == 1);
  CHECK(mr->get_total_allocated_bytes() == baseline);
}

TEST_CASE("Ending a reservation override after a reset restores the reservation without allocating",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const gpu = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, 4 * chunk)));
  {
    cucascade::test::scoped_allocation_counter host_allocations;
    {
      auto const charged =
        mr->override_reservation(stream, memory->request_reservation(gpu, chunk));
      mr->reset_stream_reservation(stream);  // drops the override's reservation only
      CHECK_FALSE(mr->is_stream_tracked(stream));
      CHECK(mr->get_total_reserved_bytes() == 4 * chunk);

      // A host memory shortage must not cost the key its reservation.
      host_allocations.fail_from(host_allocations.count() + 1);
    }
  }
  CHECK(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_reserved_bytes() == 4 * chunk);

  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation override of an untracked key leaves no tracker entry behind",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);

  rmm::cuda_stream stream;
  // The first pass may grow the tracker's table; a later one must find it as the first left it.
  {
    auto const uncharged = mr->override_reservation(stream, nullptr);
  }
  cucascade::test::scoped_allocation_counter host_allocations;
  {
    auto const uncharged = mr->override_reservation(stream, nullptr);
  }
  auto const per_override = host_allocations.count();
  CHECK(per_override > 0);  // the entry was released, so it is made again
  {
    auto const uncharged = mr->override_reservation(stream, nullptr);
  }
  CHECK(host_allocations.count() == 2 * per_override);
}

TEST_CASE("An allocation outlives the reservation override it started under",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  // Per stream: another thread can allocate on the stream while this one ends the override.
  auto memory = make_gpu_memory(64 * chunk, true);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  blocking_oom_policy::shared_state oom;
  std::atomic<bool> threw{false};
  bool entered = false;
  std::thread allocating;
  {
    auto const charged = mr->override_reservation(stream,
                                                  memory->request_reservation(gpu, chunk),
                                                  nullptr,
                                                  std::make_unique<blocking_oom_policy>(oom));
    allocating         = std::thread([&] {
      try {
        mr->allocate(stream, 128 * chunk, 256);
      } catch (rmm::out_of_memory const&) {
        threw.store(true);
      } catch (...) {
        // Reported below by `threw`; an exception leaving the thread would abort the binary.
      }
    });
    entered            = oom.wait_until_entered();
  }
  // The override is over, but its state must live until the blocked callback has returned.
  bool const destroyed_early = oom.policy_destroyed.load();
  // Nothing may fail fatally before the worker is joined.
  oom.release();
  allocating.join();
  REQUIRE(entered);
  CHECK_FALSE(destroyed_early);
  CHECK(threw.load());
  CHECK(oom.policy_destroyed.load());
  CHECK(oom.destroyed_while_in_callback.load() == false);
  CHECK_FALSE(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A reservation attached under an override with no reservation ends with the override",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const gpu = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, 4 * chunk)));
  {
    auto const charged = mr->override_reservation(stream, memory->request_reservation(gpu, chunk));
    // An override that holds a reservation refuses another, as a key outside an override does.
    CHECK_FALSE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, chunk)));
  }
  {
    auto const uncharged = mr->override_reservation(stream, nullptr);
    REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, chunk)));
    CHECK(mr->is_stream_tracked(stream));
    CHECK(mr->get_total_reserved_bytes() == 5 * chunk);
  }
  // The attached reservation went with the override; the one set aside is back.
  CHECK(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_reserved_bytes() == 4 * chunk);

  mr->reset_stream_reservation(stream);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("An OOM policy may reset the key its allocation is charged to",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const baseline = mr->get_total_allocated_bytes();
  auto const gpu      = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  resetting_oom_policy::shared_state oom;
  REQUIRE(mr->attach_reservation_to_tracker(stream,
                                            memory->request_reservation(gpu, chunk),
                                            nullptr,
                                            std::make_unique<resetting_oom_policy>(*mr, oom)));
  // The policy drops the key's state and gives up. The allocation still uses that state: it owns
  // the running policy, and undoing the allocation needs its reservation.
  CHECK_THROWS_AS(mr->allocate(stream, 128 * chunk, 256), rmm::out_of_memory);
  CHECK_FALSE(oom.destroyed_in_callback.load());
  CHECK_FALSE(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_allocated_bytes() == baseline);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("A policy displaced by an attach may call the resource from its destructor",
          "[reservation_aware][gpu][override]")
{
  if (!has_cuda_device()) { SKIP("requires a CUDA device"); }

  bool const per_stream = GENERATE(true, false);
  CAPTURE(per_stream);
  auto memory = make_gpu_memory(64 * chunk, per_stream);
  auto* mr    = gpu_adaptor(*memory);
  REQUIRE(mr != nullptr);
  auto const gpu = specific_memory_space{Tier::GPU, 0};

  rmm::cuda_stream stream;
  std::atomic<int> destroyed{0};
  {
    auto const uncharged = mr->override_reservation(
      stream, nullptr, nullptr, std::make_unique<querying_oom_policy>(*mr, stream, destroyed));
    // Replaces the override's state, whose policy asks the resource about the key as it dies.
    REQUIRE(mr->attach_reservation_to_tracker(stream, memory->request_reservation(gpu, chunk)));
    CHECK(destroyed.load() == 1);
  }
  CHECK_FALSE(mr->is_stream_tracked(stream));
  CHECK(mr->get_total_reserved_bytes() == 0);
}

TEST_CASE("Failed arena allocation in reserve and reserve_upto leaves adaptor accounting intact",
          "[reservation_aware]")
{
  auto const scope =
    GENERATE(reservation_aware_resource_adaptor::AllocationTrackingScope::PER_STREAM,
             reservation_aware_resource_adaptor::AllocationTrackingScope::PER_THREAD);
  bool const exact        = GENERATE(true, false);
  bool const has_existing = GENERATE(true, false);
  CAPTURE(scope, exact, has_existing);

  constexpr std::size_t charge = 112ULL << 20;
  constexpr std::size_t cap    = 4 * charge;

  null_device_memory_resource upstream;
  reservation_aware_resource_adaptor adaptor{memory_space_id{Tier::GPU, 0},
                                             ::cuda::mr::device_resource_ref{upstream},
                                             cap,
                                             cap,
                                             nullptr,
                                             nullptr,
                                             scope};

  std::unique_ptr<reserved_arena> live;
  if (has_existing) {
    live = adaptor.reserve(charge);
    REQUIRE(live != nullptr);
  }
  std::size_t const baseline_bytes = has_existing ? charge : 0;
  std::size_t const baseline_count = has_existing ? 1 : 0;
  std::size_t const baseline_peak  = adaptor.get_peak_total_allocated_bytes();

  auto channel = std::make_shared<notification_channel>();
  std::unique_ptr<reserved_arena> arena;
  std::size_t faults = 0;
  for (std::size_t n = 1;; ++n) {
    auto notifier = channel->get_notifier();
    auto waiter   = std::make_shared<notification_channel::scoped_waiter>(*channel);

    bool injected    = false;
    std::size_t made = 0;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        arena = exact ? adaptor.reserve(charge, std::move(notifier))
                      : adaptor.reserve_upto(charge, std::move(notifier));
      } catch (std::bad_alloc const&) {
        injected = true;
      }
      made = counter.count();
    }
    INFO("fault armed at allocation " << n);
    if (made < n) {
      REQUIRE_FALSE(injected);
      break;
    }
    ++faults;
    REQUIRE(injected);
    CHECK(arena == nullptr);
    CHECK(adaptor.get_total_allocated_bytes() == baseline_bytes);
    CHECK(adaptor.get_total_reserved_bytes() == baseline_bytes);
    CHECK(adaptor.get_peak_total_allocated_bytes() == baseline_peak);
    CHECK(adaptor.get_active_reservation_count() == baseline_count);
    CHECK(adaptor.get_available_memory() == cap - baseline_bytes);

    auto status_future =
      cucascade::test::run_detached([waiter = std::move(waiter)] { return waiter->wait(); });
    bool const ready = cucascade::test::becomes_ready(status_future);
    if (!ready) { channel->shutdown(); }
    REQUIRE(ready);
    CHECK(status_future.get() == notification_channel::wait_status::IDLE);
  }

  CHECK(faults >= 1);
  REQUIRE(arena != nullptr);
  CHECK(static_cast<std::size_t>(arena->size()) == charge);
  CHECK(adaptor.get_total_allocated_bytes() == baseline_bytes + charge);
  CHECK(adaptor.get_total_reserved_bytes() == baseline_bytes + charge);
  CHECK(adaptor.get_active_reservation_count() == baseline_count + 1);

  arena.reset();
  live.reset();
  CHECK(adaptor.get_total_allocated_bytes() == 0);
  CHECK(adaptor.get_total_reserved_bytes() == 0);
  CHECK(adaptor.get_active_reservation_count() == 0);

  auto full = adaptor.reserve(cap);
  REQUIRE(full != nullptr);
  CHECK(static_cast<std::size_t>(full->size()) == cap);

  // Over-limit exact reserve returns null without allocating an arena.
  std::unique_ptr<reserved_arena> rejected;
  std::size_t rejected_allocs = 0;
  {
    cucascade::test::scoped_allocation_counter counter;
    rejected        = adaptor.reserve(1);
    rejected_allocs = counter.count();
  }
  CHECK(rejected == nullptr);
  CHECK(rejected_allocs == 0);

  // At full capacity, a failed zero-byte reserve_upto must not leak active reservation count.
  bool zero_byte_threw = false;
  {
    cucascade::test::scoped_allocation_counter counter;
    counter.fail_at(1);
    try {
      (void)adaptor.reserve_upto(charge);
    } catch (std::bad_alloc const&) {
      zero_byte_threw = true;
    }
  }
  CHECK(zero_byte_threw);
  CHECK(adaptor.get_total_allocated_bytes() == cap);
  CHECK(adaptor.get_total_reserved_bytes() == cap);
  CHECK(adaptor.get_active_reservation_count() == 1);
}
