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

// The device copy engine, driven through its CUDA seam: every "CUDA" call here is a host
// function, streams advance when the test says so, and host memory stands in for device memory.
// No GPU and no CUDA context are involved.

#include "io/execution/cuda_copy_engine.hpp"
#include "io/execution/exec_test_utils.hpp"

#include <cucascade/error.hpp>
#include <cucascade/io/execution/managed_reader.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_storage_pool;
using namespace std::chrono_literals;

// ---- a host stand-in for the CUDA calls of the engine ---------------------------------------

/// The device "current" on each thread.
thread_local int t_device = 0;

struct fake_stream {
  std::vector<copy_segment> queued;  ///< copies the stream has not reached yet
  std::uint64_t submitted{0};        ///< points queued on the stream
  std::uint64_t completed{0};        ///< points the stream has passed
  cudaError_t query_status{cudaSuccess};
};

struct fake_event {
  cudaStream_t stream{nullptr};
  std::uint64_t ticket{0};
  int device{-1};
  bool recorded{false};
  bool destroyed{false};
};

struct fake_cuda_state {
  std::mutex mutex;
  std::map<cudaStream_t, fake_stream> streams;
  std::vector<fake_event> events;

  // Injected failures.  One-shot unless said otherwise.
  cudaError_t get_device_status{cudaSuccess};
  cudaError_t set_device_status{cudaSuccess};
  cudaError_t event_create_status{cudaSuccess};
  cudaError_t enqueue_status{cudaSuccess};
  std::size_t enqueue_partial{0};  ///< segments queued before the injected failure
  cudaError_t record_status{cudaSuccess};
  cudaError_t event_query_status{cudaSuccess};  ///< sticky: what every event query answers

  // Observations.
  std::size_t calls{0};
  std::size_t events_created{0};
  std::size_t events_destroyed{0};
  std::size_t enqueues{0};
  std::vector<int> enqueue_devices;
  std::vector<cudaStream_t> enqueue_streams;
  std::vector<int> query_devices;
};

fake_cuda_state& cuda_state()
{
  static fake_cuda_state state;
  return state;
}

[[nodiscard]] cudaEvent_t event_handle(std::size_t index)
{
  return reinterpret_cast<cudaEvent_t>(static_cast<std::uintptr_t>(index + 1));
}

[[nodiscard]] fake_event& event_of(fake_cuda_state& state, cudaEvent_t handle)
{
  return state.events.at(static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(handle)) - 1);
}

cudaError_t fake_get_device(int* device)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  if (state.get_device_status != cudaSuccess) {
    return std::exchange(state.get_device_status, cudaSuccess);
  }
  *device = t_device;
  return cudaSuccess;
}

cudaError_t fake_set_device(int device)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  if (state.set_device_status != cudaSuccess) {
    return std::exchange(state.set_device_status, cudaSuccess);
  }
  t_device = device;
  return cudaSuccess;
}

cudaError_t fake_event_create(cudaEvent_t* event)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  if (state.event_create_status != cudaSuccess) {
    return std::exchange(state.event_create_status, cudaSuccess);
  }
  fake_event created;
  created.device = t_device;
  state.events.push_back(created);
  ++state.events_created;
  *event = event_handle(state.events.size() - 1);
  return cudaSuccess;
}

cudaError_t fake_event_destroy(cudaEvent_t event)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  event_of(state, event).destroyed = true;
  ++state.events_destroyed;
  return cudaSuccess;
}

cudaError_t fake_event_record(cudaEvent_t event, cudaStream_t stream)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  if (state.record_status != cudaSuccess) {
    return std::exchange(state.record_status, cudaSuccess);
  }
  auto& recorded    = event_of(state, event);
  recorded.stream   = stream;
  recorded.ticket   = state.streams[stream].submitted;
  recorded.recorded = true;
  return cudaSuccess;
}

cudaError_t fake_event_query(cudaEvent_t event)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  state.query_devices.push_back(t_device);
  if (state.event_query_status != cudaSuccess) { return state.event_query_status; }
  auto const& asked = event_of(state, event);
  return state.streams[asked.stream].completed >= asked.ticket ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t fake_stream_query(cudaStream_t stream)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  auto const& asked = state.streams[stream];
  if (asked.query_status != cudaSuccess) { return asked.query_status; }
  return asked.completed == asked.submitted ? cudaSuccess : cudaErrorNotReady;
}

cudaError_t fake_enqueue(copy_plan const& plan, cudaStream_t stream)
{
  auto& state = cuda_state();
  std::lock_guard lock(state.mutex);
  ++state.calls;
  ++state.enqueues;
  state.enqueue_devices.push_back(t_device);
  state.enqueue_streams.push_back(stream);
  auto& target = state.streams[stream];
  if (state.enqueue_status != cudaSuccess) {
    for (std::size_t i = 0; i < state.enqueue_partial && i < plan.segments.size(); ++i) {
      target.queued.push_back(plan.segments[i]);
    }
    if (state.enqueue_partial != 0) { ++target.submitted; }
    state.enqueue_partial = 0;
    return std::exchange(state.enqueue_status, cudaSuccess);
  }
  target.queued.insert(target.queued.end(), plan.segments.begin(), plan.segments.end());
  ++target.submitted;
  return cudaSuccess;
}

cudaError_t fake_clear_error() { return cudaSuccess; }

[[nodiscard]] detail::copy_cuda_api fake_api()
{
  detail::copy_cuda_api api;
  api.get_device    = &fake_get_device;
  api.set_device    = &fake_set_device;
  api.event_create  = &fake_event_create;
  api.event_destroy = &fake_event_destroy;
  api.event_record  = &fake_event_record;
  api.event_query   = &fake_event_query;
  api.stream_query  = &fake_stream_query;
  api.enqueue       = &fake_enqueue;
  api.clear_error   = &fake_clear_error;
  return api;
}

/// Resets the stand-in for one test case and gives the test its controls.
struct fake_cuda {
  fake_cuda()
  {
    auto& state = cuda_state();
    std::lock_guard lock(state.mutex);
    state.streams.clear();
    state.events.clear();
    state.get_device_status   = cudaSuccess;
    state.set_device_status   = cudaSuccess;
    state.event_create_status = cudaSuccess;
    state.enqueue_status      = cudaSuccess;
    state.enqueue_partial     = 0;
    state.record_status       = cudaSuccess;
    state.event_query_status  = cudaSuccess;
    state.calls               = 0;
    state.events_created      = 0;
    state.events_destroyed    = 0;
    state.enqueues            = 0;
    state.enqueue_devices.clear();
    state.enqueue_streams.clear();
    state.query_devices.clear();
    t_device = 0;
  }

  /// A stream handle; nothing is behind it.
  [[nodiscard]] static cudaStream_t stream(int index)
  {
    return reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(0x1000 + 0x10 * index));
  }

  /// Let @p stream reach everything queued on it: the copies run now.
  static void run(cudaStream_t stream)
  {
    auto& state = cuda_state();
    std::lock_guard lock(state.mutex);
    auto& target = state.streams[stream];
    for (auto const& segment : target.queued) {
      std::memcpy(segment.dst, segment.src, segment.size);
    }
    target.queued.clear();
    target.completed = target.submitted;
  }

  /// Queue work of the caller's own on @p stream: it is busy until the next @ref run.
  static void occupy(cudaStream_t stream)
  {
    auto& state = cuda_state();
    std::lock_guard lock(state.mutex);
    ++state.streams[stream].submitted;
  }

  template <class Fn>
  static auto with(Fn&& fn)
  {
    auto& state = cuda_state();
    std::lock_guard lock(state.mutex);
    return fn(state);
  }

  [[nodiscard]] static std::size_t calls()
  {
    return with([](fake_cuda_state& state) { return state.calls; });
  }
  [[nodiscard]] static std::size_t events_created()
  {
    return with([](fake_cuda_state& state) { return state.events_created; });
  }
  [[nodiscard]] static std::size_t events_destroyed()
  {
    return with([](fake_cuda_state& state) { return state.events_destroyed; });
  }
  [[nodiscard]] static std::size_t enqueues()
  {
    return with([](fake_cuda_state& state) { return state.enqueues; });
  }
};

// ---- helpers ----------------------------------------------------------------------------------

/// Poll @p ready until it holds or the bound passes.
template <class Predicate>
[[nodiscard]] bool eventually(Predicate ready)
{
  auto const deadline = std::chrono::steady_clock::now() + wait_bound;
  while (!ready()) {
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

[[nodiscard]] cuda_copy_options polled()
{
  cuda_copy_options options;
  options.driver = false;
  return options;
}

[[nodiscard]] std::shared_ptr<copy_engine> make_engine(cuda_copy_options options = polled())
{
  return detail::make_cuda_copy_engine(options, fake_api());
}

/// Staged bytes with a recognisable pattern.
[[nodiscard]] owned_span staged(std::size_t bytes, std::uint8_t seed)
{
  auto span = make_span(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    span.data[i] = static_cast<std::uint8_t>(seed + i * 7);
  }
  return span;
}

[[nodiscard]] bool holds_pattern(std::vector<std::uint8_t> const& bytes, std::uint8_t seed)
{
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] != static_cast<std::uint8_t>(seed + i * 7)) { return false; }
  }
  return true;
}

/// One copy of all of @p source to @p destination.
[[nodiscard]] copy_request device_copy(owned_span const& source,
                                       std::vector<std::uint8_t>& destination,
                                       cudaStream_t stream,
                                       int device = 0)
{
  copy_request request;
  request.plan.segments.push_back(copy_segment{source.data, destination.data(), source.size, 0, 0});
  request.plan.bytes = source.size;
  request.sources.push_back(source);
  request.kind   = copy_kind::host_to_device;
  request.stream = stream;
  request.device = device;
  return request;
}

/// A source the test no longer refers to, so only the engine keeps it alive.
struct handed_over {
  handed_over(std::size_t bytes, std::uint8_t seed) : destination(bytes, 0)
  {
    auto span = staged(bytes, seed);
    alive     = span.owner;
    source    = std::move(span);
  }

  [[nodiscard]] copy_request request(cudaStream_t stream, int device = 0)
  {
    auto out = device_copy(source, destination, stream, device);
    source.reset();
    return out;
  }

  owned_span source;
  std::weak_ptr<void> alive;
  std::vector<std::uint8_t> destination;
};

[[nodiscard]] cudaError_t cuda_code_of(std::exception_ptr const& error)
{
  if (error == nullptr) { return cudaSuccess; }
  try {
    std::rethrow_exception(error);
  } catch (cucascade::cuda_status_error const& e) {
    return e.error_code();
  } catch (...) {
    return cudaErrorUnknown;
  }
}

[[nodiscard]] std::error_code code_of(std::exception_ptr const& error)
{
  if (error == nullptr) { return {}; }
  try {
    std::rethrow_exception(error);
  } catch (std::system_error const& e) {
    return e.code();
  } catch (...) {
    return std::make_error_code(std::errc::io_error);
  }
}

}  // namespace

TEST_CASE("empty plans and host copies complete inline without a CUDA call", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine = make_engine();

  copy_request nothing;
  nothing.sources.push_back(staged(64, 1));
  auto empty = engine->submit(std::move(nothing));
  REQUIRE(empty->ready());
  CHECK(empty->result().ok());
  CHECK(empty->result().bytes == 0);

  handed_over host(4 * KiB, 3);
  auto request = host.request(nullptr, -1);
  request.kind = copy_kind::host_to_host;
  auto copied  = engine->submit(std::move(request));
  REQUIRE(copied->ready());
  CHECK(copied->result().ok());
  CHECK(copied->result().bytes == 4 * KiB);
  CHECK(holds_pattern(host.destination, 3));
  CHECK(host.alive.expired());

  CHECK(engine->pending() == 0);
  CHECK(engine->poll() == 0);
  CHECK(fake_cuda::calls() == 0);
}

TEST_CASE("the linked engine serves host copies and stops cleanly", "[io_exec][copy]")
{
  // The real factory, with its completion thread: nothing here reaches the CUDA runtime.
  auto engine = make_cuda_copy_engine();
  handed_over host(64 * KiB, 9);
  auto request = host.request(nullptr, -1);
  request.kind = copy_kind::host_to_host;
  auto copied  = engine->submit(std::move(request));
  REQUIRE(copied->ready());
  CHECK(copied->result().bytes == 64 * KiB);
  CHECK(holds_pattern(host.destination, 9));
  CHECK(engine->pending() == 0);
  CHECK(engine->quarantined() == 0);
  engine.reset();
}

TEST_CASE("a device copy holds its sources until its stream has passed it", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);
  handed_over window(256 * KiB, 5);

  auto operation = engine->submit(window.request(stream));
  CHECK(engine->pending() == 1);
  CHECK_FALSE(operation->ready());
  CHECK_FALSE(window.alive.expired());
  CHECK(window.destination[0] == 0);  // queued, not run
  CHECK(engine->poll() == 0);
  CHECK(engine->poll() == 0);
  CHECK_FALSE(operation->ready());
  CHECK_FALSE(window.alive.expired());

  // The storage is back before the completion runs: a continuation can take it again.
  bool released_first = false;
  operation->on_complete(
    [&](copy_result const&) { released_first = window.alive.expired() && engine->pending() == 0; });

  fake_cuda::run(stream);
  CHECK(engine->poll() == 1);
  REQUIRE(operation->ready());
  CHECK(operation->result().ok());
  CHECK(operation->result().bytes == 256 * KiB);
  CHECK(holds_pattern(window.destination, 5));
  CHECK(released_first);
  CHECK(engine->pending() == 0);
  CHECK(engine->quarantined() == 0);
}

TEST_CASE("copies on separate streams retire in the order their streams finish", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine  = make_engine();
  auto const a = fake_cuda::stream(1);
  auto const b = fake_cuda::stream(2);
  handed_over first(64 * KiB, 1);
  handed_over second(64 * KiB, 2);
  handed_over third(64 * KiB, 3);

  auto on_a  = engine->submit(first.request(a));
  auto on_b  = engine->submit(second.request(b));
  auto later = engine->submit(third.request(a));
  CHECK(engine->pending() == 3);

  // A copy held behind its caller's stream delays no other.
  fake_cuda::run(b);
  CHECK(engine->poll() == 1);
  CHECK(on_b->ready());
  CHECK_FALSE(on_a->ready());
  CHECK_FALSE(later->ready());
  CHECK(second.alive.expired());
  CHECK_FALSE(first.alive.expired());

  fake_cuda::run(a);
  CHECK(engine->poll() == 2);
  CHECK(on_a->ready());
  CHECK(later->ready());
  CHECK(holds_pattern(first.destination, 1));
  CHECK(holds_pattern(third.destination, 3));
  CHECK(engine->pending() == 0);
}

TEST_CASE("the completion thread retires copies with nobody polling", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine(cuda_copy_options{});
  auto const stream = fake_cuda::stream(1);
  handed_over window(128 * KiB, 4);

  auto operation = engine->submit(window.request(stream));
  std::this_thread::sleep_for(5ms);
  CHECK_FALSE(operation->ready());
  CHECK_FALSE(window.alive.expired());

  fake_cuda::run(stream);
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
  CHECK(operation->result().bytes == 128 * KiB);
  CHECK(holds_pattern(window.destination, 4));
  CHECK(window.alive.expired());
  REQUIRE(eventually([&] { return engine->pending() == 0; }));
}

TEST_CASE("copies run with their device current and the caller's device is put back",
          "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);
  t_device          = 3;

  handed_over on_one(4 * KiB, 1);
  auto first = engine->submit(on_one.request(stream, 1));
  CHECK(t_device == 3);

  // A negative device means the one current on the submitting thread.
  handed_over on_current(4 * KiB, 2);
  auto second = engine->submit(on_current.request(stream, -1));
  CHECK(t_device == 3);

  // A null stream is the legacy default stream.
  handed_over on_default(4 * KiB, 3);
  auto third = engine->submit(on_default.request(nullptr, 2));
  CHECK(t_device == 3);

  fake_cuda::with([&](fake_cuda_state& state) {
    REQUIRE(state.enqueue_devices.size() == 3);
    CHECK(state.enqueue_devices[0] == 1);
    CHECK(state.enqueue_devices[1] == 3);
    CHECK(state.enqueue_devices[2] == 2);
    CHECK(state.enqueue_streams[0] == stream);
    CHECK(state.enqueue_streams[2] == cudaStreamLegacy);
    // Each event belongs to the device of its copy.
    REQUIRE(state.events.size() == 3);
    CHECK(state.events[0].device == 1);
    CHECK(state.events[1].device == 3);
    CHECK(state.events[2].device == 2);
  });

  fake_cuda::run(stream);
  fake_cuda::run(cudaStreamLegacy);
  t_device = 5;
  CHECK(engine->poll() == 3);
  CHECK(t_device == 5);
  fake_cuda::with([&](fake_cuda_state& state) {
    REQUIRE(state.query_devices.size() == 3);
    CHECK(state.query_devices[0] == 1);
    CHECK(state.query_devices[1] == 3);
    CHECK(state.query_devices[2] == 2);
  });
  CHECK(first->result().ok());
  CHECK(second->result().ok());
  CHECK(third->result().ok());
}

TEST_CASE("completion events are pooled per device", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto const stream = fake_cuda::stream(1);

  SECTION("an event is reused once its copy retired")
  {
    auto engine = make_engine();
    for (std::uint8_t round = 0; round < 3; ++round) {
      handed_over window(4 * KiB, round);
      auto operation = engine->submit(window.request(stream));
      fake_cuda::run(stream);
      CHECK(engine->poll() == 1);
      CHECK(operation->result().ok());
    }
    CHECK(fake_cuda::events_created() == 1);
    CHECK(fake_cuda::events_destroyed() == 0);

    // Two in flight need two; a second device has a pool of its own.
    handed_over one(4 * KiB, 1);
    handed_over two(4 * KiB, 2);
    handed_over other(4 * KiB, 3);
    auto first  = engine->submit(one.request(stream));
    auto second = engine->submit(two.request(stream));
    auto third  = engine->submit(other.request(stream, 1));
    CHECK(fake_cuda::events_created() == 3);
    fake_cuda::run(stream);
    CHECK(engine->poll() == 3);
    engine.reset();
    CHECK(fake_cuda::events_destroyed() == 3);  // the pools go with the engine
  }

  SECTION("no pool keeps no event")
  {
    auto options        = polled();
    options.max_pending = 0;
    auto engine         = make_engine(options);
    for (std::uint8_t round = 0; round < 2; ++round) {
      handed_over window(4 * KiB, round);
      auto operation = engine->submit(window.request(stream));
      fake_cuda::run(stream);
      CHECK(engine->poll() == 1);
    }
    CHECK(fake_cuda::events_created() == 2);
    CHECK(fake_cuda::events_destroyed() == 2);
  }
}

TEST_CASE("a submission that cannot be set up throws before anything is queued", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);
  handed_over window(4 * KiB, 1);

  SECTION("no completion event")
  {
    fake_cuda::with(
      [](fake_cuda_state& state) { state.event_create_status = cudaErrorMemoryAllocation; });
    CHECK_THROWS_AS(engine->submit(window.request(stream)), cucascade::cuda_status_error);
  }
  SECTION("the device cannot be selected")
  {
    fake_cuda::with(
      [](fake_cuda_state& state) { state.set_device_status = cudaErrorInvalidDevice; });
    CHECK_THROWS_AS(engine->submit(window.request(stream, 4)), cucascade::cuda_status_error);
    CHECK(t_device == 0);
  }
  SECTION("the current device is unknown")
  {
    fake_cuda::with(
      [](fake_cuda_state& state) { state.get_device_status = cudaErrorInitializationError; });
    CHECK_THROWS_AS(engine->submit(window.request(stream, -1)), cucascade::cuda_status_error);
  }
  SECTION("a segment has no address")
  {
    auto request                 = window.request(stream);
    request.plan.segments[0].dst = nullptr;
    CHECK_THROWS_AS(engine->submit(std::move(request)), std::system_error);
  }

  CHECK(fake_cuda::enqueues() == 0);
  CHECK(engine->pending() == 0);
  // Nothing was queued, so nothing reads the sources: they went with the refused request.
  CHECK(window.alive.expired());

  // The engine is usable afterwards.
  handed_over next(4 * KiB, 2);
  auto operation = engine->submit(next.request(stream));
  fake_cuda::run(stream);
  CHECK(engine->poll() == 1);
  CHECK(operation->result().ok());
  CHECK(holds_pattern(next.destination, 2));
}

TEST_CASE("a batch the driver rejects settles with the error once its stream has passed it",
          "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);

  // Two segments; the first is queued, then the driver refuses.
  auto source               = staged(8 * KiB, 6);
  std::weak_ptr<void> alive = source.owner;
  std::vector<std::uint8_t> destination(8 * KiB, 0);
  copy_request request;
  request.plan.segments.push_back(copy_segment{source.data, destination.data(), 4 * KiB, 0, 0});
  request.plan.segments.push_back(
    copy_segment{source.data + 4 * KiB, destination.data() + 4 * KiB, 4 * KiB, 0, 0});
  request.plan.bytes = 8 * KiB;
  request.sources.push_back(std::move(source));
  request.stream = stream;
  request.device = 0;
  fake_cuda::with([](fake_cuda_state& state) {
    state.enqueue_status  = cudaErrorInvalidValue;
    state.enqueue_partial = 1;
  });

  std::shared_ptr<copy_operation> operation;
  REQUIRE_NOTHROW(operation = engine->submit(std::move(request)));
  // The queued part may still read the source, so it stays alive and the copy stays pending.
  CHECK(engine->pending() == 1);
  CHECK(engine->poll() == 0);
  CHECK_FALSE(operation->ready());
  CHECK_FALSE(alive.expired());

  fake_cuda::run(stream);
  CHECK(engine->poll() == 1);
  REQUIRE(operation->ready());
  CHECK_FALSE(operation->result().ok());
  CHECK(operation->result().bytes == 0);
  CHECK(cuda_code_of(operation->result().error) == cudaErrorInvalidValue);
  CHECK(alive.expired());
  CHECK(engine->quarantined() == 0);
  CHECK(engine->pending() == 0);
}

TEST_CASE("without a usable event the stream itself is asked", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);
  handed_over window(16 * KiB, 8);

  SECTION("the event could not be recorded")
  {
    fake_cuda::with([](fake_cuda_state& state) { state.record_status = cudaErrorInvalidValue; });
    auto operation = engine->submit(window.request(stream));
    CHECK(engine->poll() == 0);
    CHECK_FALSE(window.alive.expired());
    fake_cuda::run(stream);
    CHECK(engine->poll() == 1);
    REQUIRE(operation->ready());
    // The copies ran, but their completion could not be observed properly: reported as failed.
    CHECK(cuda_code_of(operation->result().error) == cudaErrorInvalidValue);
    CHECK(window.alive.expired());
  }

  SECTION("the event query reports an error of earlier work")
  {
    auto operation = engine->submit(window.request(stream));
    fake_cuda::with(
      [](fake_cuda_state& state) { state.event_query_status = cudaErrorInvalidResourceHandle; });
    CHECK(engine->poll() == 0);  // the stream says: still running
    CHECK_FALSE(operation->ready());
    CHECK_FALSE(window.alive.expired());
    fake_cuda::run(stream);
    CHECK(engine->poll() == 1);
    REQUIRE(operation->ready());
    CHECK(operation->result().ok());
    CHECK(operation->result().bytes == 16 * KiB);
    CHECK(holds_pattern(window.destination, 8));
    CHECK(window.alive.expired());
  }
  CHECK(engine->quarantined() == 0);
}

TEST_CASE("a status that takes the context out of service fails the copy at once",
          "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine();
  auto const stream = fake_cuda::stream(1);
  handed_over window(16 * KiB, 8);

  auto operation = engine->submit(window.request(stream));
  fake_cuda::with([&](fake_cuda_state& state) {
    state.event_query_status           = cudaErrorLaunchFailure;
    state.streams[stream].query_status = cudaErrorLaunchFailure;
  });
  CHECK(engine->poll() == 1);
  REQUIRE(operation->ready());
  CHECK(cuda_code_of(operation->result().error) == cudaErrorLaunchFailure);
  // Nothing queued on that GPU runs any more, so the sources are free to go.
  CHECK(window.alive.expired());
  CHECK(engine->quarantined() == 0);
  CHECK(engine->pending() == 0);
}

TEST_CASE("a copy whose state cannot be established is quarantined after the limit",
          "[io_exec][copy]")
{
  fake_cuda cuda;
  auto options              = polled();
  options.undecided_timeout = 40ms;
  auto engine               = make_engine(options);
  auto const stream         = fake_cuda::stream(1);
  handed_over window(16 * KiB, 8);

  auto operation = engine->submit(window.request(stream));
  fake_cuda::with([&](fake_cuda_state& state) {
    state.event_query_status           = cudaErrorInvalidResourceHandle;
    state.streams[stream].query_status = cudaErrorInvalidResourceHandle;
  });
  // Within the limit the copy stays pending and its sources stay alive.
  CHECK(engine->poll() == 0);
  CHECK_FALSE(operation->ready());
  CHECK_FALSE(window.alive.expired());

  REQUIRE(eventually([&] {
    std::ignore = engine->poll();
    return operation->ready();
  }));
  CHECK(cuda_code_of(operation->result().error) == cudaErrorInvalidResourceHandle);
  CHECK(operation->result().bytes == 0);
  CHECK(engine->quarantined() == 1);
  CHECK(engine->pending() == 0);
  // The caller is settled; the staging is never freed, because a DMA may still read it.
  CHECK_FALSE(window.alive.expired());
  engine.reset();
  CHECK_FALSE(window.alive.expired());
}

TEST_CASE("with no limit an undecided copy is watched until its stream answers", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto const stream = fake_cuda::stream(1);
  handed_over window(16 * KiB, 8);

  auto options              = polled();
  options.undecided_timeout = 0ms;
  auto engine               = make_engine(options);
  auto operation            = engine->submit(window.request(stream));
  fake_cuda::with([&](fake_cuda_state& state) {
    state.event_query_status           = cudaErrorInvalidResourceHandle;
    state.streams[stream].query_status = cudaErrorInvalidResourceHandle;
  });
  for (int i = 0; i < 50; ++i) {
    CHECK(engine->poll() == 0);
    std::this_thread::sleep_for(1ms);
  }
  CHECK_FALSE(operation->ready());
  CHECK(engine->quarantined() == 0);

  // The stream answers again and the copy retires normally.
  fake_cuda::with(
    [&](fake_cuda_state& state) { state.streams[stream].query_status = cudaSuccess; });
  CHECK(engine->poll() == 0);
  fake_cuda::run(stream);
  CHECK(engine->poll() == 1);
  REQUIRE(operation->ready());
  CHECK(operation->result().ok());
  CHECK(holds_pattern(window.destination, 8));
  CHECK(window.alive.expired());
  CHECK(engine->quarantined() == 0);
}

TEST_CASE("destroying the engine waits for the copies in flight", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto const with_driver = GENERATE(false, true);
  CAPTURE(with_driver);
  auto options      = polled();
  options.driver    = with_driver;
  auto engine       = make_engine(options);
  auto const stream = fake_cuda::stream(1);
  handed_over window(64 * KiB, 2);

  auto operation = engine->submit(window.request(stream));
  std::thread gpu([&] {
    std::this_thread::sleep_for(30ms);
    fake_cuda::run(stream);
  });
  engine.reset();  // returns once the copy retired
  gpu.join();
  REQUIRE(operation->ready());
  CHECK(operation->result().ok());
  CHECK(operation->result().bytes == 64 * KiB);
  CHECK(holds_pattern(window.destination, 2));
  CHECK(window.alive.expired());
}

TEST_CASE("destroying the engine with a stalled copy quarantines its sources", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto const with_driver = GENERATE(false, true);
  CAPTURE(with_driver);
  auto options             = polled();
  options.driver           = with_driver;
  options.shutdown_timeout = 40ms;
  auto engine              = make_engine(options);
  auto const stream        = fake_cuda::stream(1);
  handed_over window(64 * KiB, 2);

  auto operation = engine->submit(window.request(stream));
  fake_cuda::occupy(stream);  // the caller's own work never finishes
  engine.reset();
  REQUIRE(operation->ready());
  CHECK(code_of(operation->result().error) == make_error_code(io_exec_errc::shutdown));
  CHECK(operation->result().bytes == 0);
  CHECK_FALSE(window.alive.expired());
}

TEST_CASE("the engine may be dropped from a completion callback", "[io_exec][copy]")
{
  fake_cuda cuda;
  auto engine       = make_engine(cuda_copy_options{});
  auto const stream = fake_cuda::stream(1);
  handed_over window(64 * KiB, 2);

  auto operation = engine->submit(window.request(stream));
  // Only the callback keeps the engine: it lets go on the completion thread.
  auto holder = std::make_shared<std::shared_ptr<copy_engine>>(std::move(engine));
  operation->on_complete([holder](copy_result const&) { holder->reset(); });
  holder.reset();

  fake_cuda::run(stream);
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
  CHECK(holds_pattern(window.destination, 2));
  // The thread finishes on its own and the pooled event goes with the engine's state.
  REQUIRE(eventually([] { return fake_cuda::events_destroyed() == 1; }));
}

TEST_CASE("a managed device read settles only when its copies retired", "[io_exec][copy][managed]")
{
  fake_cuda cuda;
  auto backend = fake_backend::create({.units = 1, .control_units = 0});
  auto pool    = std::make_shared<fake_storage_pool>(16, MiB);
  auto engine  = make_engine();
  auto reader =
    managed_reader::create(backend->rx_shared(),
                           engine,
                           pool,
                           {.window_bytes = 8 * MiB, .floor_windows = 1, .max_windows = 2});
  auto const stream = fake_cuda::stream(1);

  std::vector<std::uint8_t> device(16 * MiB, 0);
  managed_read request;
  request.destinations.push_back(logical_destination{range{0, 16 * MiB}, device.data()});
  request.kind   = copy_kind::host_to_device;
  request.stream = stream;
  request.device = 0;
  auto operation = reader->read(std::move(request));

  // Both windows are read on the one connection while neither copy has run.
  CHECK(backend->rx().progress(1) == 1);
  CHECK(backend->rx().progress(1) == 1);
  CHECK(engine->pending() == 2);
  CHECK(backend->rx().capacity().unleased_busy_units == 0);
  CHECK(pool->outstanding_blocks() == 16);
  CHECK(engine->poll() == 0);
  CHECK_FALSE(operation->ready());
  CHECK(device[0] == 0);

  // The stream reaches the copies: the windows drain and the read reports its logical bytes.
  fake_cuda::run(stream);
  CHECK(engine->poll() == 2);
  REQUIRE(operation->ready());
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 16 * MiB);
  CHECK(operation->result().windows == 2);
  CHECK(holds_fake_bytes(device.data(), 0, 16 * MiB));
  CHECK(pool->outstanding_blocks() == 8);  // the floor window stays backed
  CHECK(engine->pending() == 0);
  CHECK(fake_cuda::events_created() == 2);
}
