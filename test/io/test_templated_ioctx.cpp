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

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/templated_ioctx.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

struct fake_config {
  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept { return 1; }
  [[nodiscard]] std::size_t merge_gap_size() const noexcept { return 0; }

  std::size_t n_max_concurrent_scans{0};
  std::size_t range_batch_slices{0};
};

class fake_object final : public cucascade::io::io_object {
 public:
  fake_object(std::string path, std::size_t size) : _path(std::move(path)), _size(size) {}

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }

 private:
  std::string _path;
  std::size_t _size;
};

class fake_reactor {
 public:
  using io_object_type                  = fake_object;
  using reactor_config_type             = fake_config;
  static constexpr bool prefers_bulk_io = false;

  explicit fake_reactor(std::size_t backlog = 0) : backlog(backlog) {}

  [[nodiscard]] fake_config const& get_config() const noexcept { return config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    requests.push_back(std::move(request));
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return backlog; }

  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_object const&, std::size_t, std::size_t size, std::uint8_t*) const
  {
    return size;
  }

  void start() {}
  void shutdown() {}
  void interrupt() {}

  [[nodiscard]] static std::unique_ptr<fake_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_object>(std::move(path), 4096);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

  fake_config config;
  std::size_t backlog;
  std::vector<std::unique_ptr<cucascade::io::grouped_io_request>> requests;
};

static_assert(cucascade::io::io_reactor_c<fake_reactor>);

class fake_context final : public cucascade::io::templated_ioctx<fake_reactor> {
 public:
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

void complete_request(cucascade::io::grouped_io_request& request)
{
  while (!request.empty()) {
    static_cast<void>(request.take_front());
    request.coordinator->on_complete();
  }
}

}  // namespace

namespace {

struct placed_reactor : fake_reactor {
  placed_reactor(int gpu, int node, std::size_t bytes) : fake_reactor(bytes), where{gpu, node} {}
  [[nodiscard]] cucascade::io::reactor_affinity affinity() const noexcept { return where; }
  std::size_t host_read(fake_object const&,
                        std::size_t,
                        std::size_t size,
                        std::uint8_t*,
                        cucascade::io::io_req_hint hint = {})
  {
    sync_hint = hint;
    return size;
  }
  cucascade::io::reactor_affinity where;
  std::optional<cucascade::io::io_req_hint> sync_hint;
};

class placed_context final : public cucascade::io::templated_ioctx<placed_reactor> {
 public:
  using templated_ioctx::templated_ioctx;
  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

}  // namespace

TEST_CASE("reactor routing honors GPU ownership and NUMA backlog", "[io][reactor_affinity]")
{
  using namespace cucascade::io;
  constexpr std::size_t mib = 1UL << 20;
  std::vector<std::unique_ptr<placed_reactor>> reactors;
  int const devices[]{0, 1, 2, 3};
  for (auto where : plan_reactor_affinities(1, devices)) {
    reactors.push_back(std::make_unique<placed_reactor>(where.device, where.device / 2, 0));
  }
  REQUIRE(reactors.size() == 4);
  auto const two_per_gpu = plan_reactor_affinities(2, devices);
  REQUIRE(two_per_gpu.size() == 8);
  for (int gpu : devices) {
    CHECK(std::ranges::count(two_per_gpu, gpu, &reactor_affinity::device) == 2);
  }
  CHECK_THROWS_AS(plan_reactor_affinities(std::numeric_limits<std::size_t>::max(), devices),
                  std::length_error);
  auto* local0 = reactors[0].get();
  auto* local1 = reactors[1].get();
  auto* remote = reactors[3].get();
  placed_context context{std::move(reactors)};
  auto object = std::make_shared<fake_object>("numa", 4096);
  auto route  = [&](int gpu, int node) {
    return context.next_reactor(
      *object, 2, placed_context::io_op_type::host_vector_async, gpu, {.preferred_numa = node});
  };
  local0->backlog = 9 * mib;
  local1->backlog = 8 * mib;
  CHECK(route(-1, 0) == std::vector<placed_reactor*>{local1, local0});
  local1->backlog = 10 * mib;
  auto spilled    = route(-1, 0);
  REQUIRE(spilled.size() == 2);
  CHECK(spilled[0]->where.numa_node == 1);
  CHECK(spilled[1]->where.numa_node == 1);
  CHECK(route(0, 1) == std::vector<placed_reactor*>{local0});
  CHECK(route(7, 0).empty());
  // If no node matches, choose by queued bytes over the entire pool.
  CHECK(route(-1, 42).front()->where.numa_node == 1);

  std::uint8_t byte{};
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(range{0, 1}, device_buffer{&byte, ::cuda::stream_ref{cudaStreamLegacy}, 0});
  slices.emplace_back(range{1, 1}, device_buffer{&byte, ::cuda::stream_ref{cudaStreamLegacy}, 3});
  auto done = context.mixed_readv_async_io(*object, std::move(slices));
  REQUIRE(local0->requests.size() == 1);
  REQUIRE(remote->requests.size() == 1);
  CHECK(local0->requests.front()->targets_device(0));
  CHECK(remote->requests.front()->targets_device(3));
  complete_request(*local0->requests.front());
  complete_request(*remote->requests.front());
  CHECK(std::move(done).get(std::chrono::seconds{5}) == 2);

  local0->backlog = mib;
  io_req_hint const host_hint{.priority = io_priority::low, .preferred_numa = 0};
  CHECK(context.host_read(*object, 0, 1, &byte, nullptr, host_hint) == 1);
  REQUIRE(local0->sync_hint.has_value());
  CHECK(local0->sync_hint->priority == io_priority::low);
  CHECK(local0->sync_hint->preferred_numa == 0);
  auto host = context.host_read_async(*object, 0, 1, &byte, nullptr, host_hint);
  REQUIRE(local0->requests.size() == 2);
  CHECK(local0->requests.back()->priority == io_priority::low);
  complete_request(*local0->requests.back());
  CHECK(std::move(host).get(std::chrono::seconds{5}) == 1);

  // Mixed hints in the same vector retain their individual NUMA destinations.
  slice ranges[]{slice{0, 1, &byte}, slice{1, 1, &byte, 1}};
  auto mixed = context.host_readv_async_io(*object, ranges, {.preferred_numa = 0});
  REQUIRE(local0->requests.size() == 3);
  auto const remote_route   = route(-1, 1);
  std::size_t remote_groups = 0;
  for (auto* reactor : remote_route) {
    for (auto& request : reactor->requests) {
      if (request->empty()) continue;
      CHECK(request->front().hint.preferred_numa == 1);
      ++remote_groups;
      complete_request(*request);
    }
  }
  CHECK(remote_groups == 1);
  complete_request(*local0->requests.back());
  CHECK(std::move(mixed).get(std::chrono::seconds{5}) == 2);
}

TEST_CASE("mixed dispatch selects two least-busy reactors and shares one coordinator",
          "[io][templated_ioctx]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  std::vector<fake_reactor*> raw;
  for (auto const backlog : {1000U, 10U, 20U, 500U}) {
    reactors.push_back(std::make_unique<fake_reactor>(backlog));
    raw.push_back(reactors.back().get());
  }
  fake_context context{std::move(reactors)};
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::uint8_t byte{};
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.emplace_back(cucascade::io::range{0, 60}, cucascade::io::host_buffer{&byte});
  slices.emplace_back(cucascade::io::range{100, 40}, cucascade::io::host_buffer{&byte});
  slices.emplace_back(cucascade::io::range{200, 20}, cucascade::io::host_buffer{&byte});

  auto future = context.mixed_readv_async_io(*object, std::move(slices));

  CHECK(raw[0]->requests.empty());
  REQUIRE(raw[1]->requests.size() == 1);
  REQUIRE(raw[2]->requests.size() == 1);
  CHECK(raw[3]->requests.empty());

  auto& first  = *raw[1]->requests.front();
  auto& second = *raw[2]->requests.front();
  CHECK(first.coordinator == second.coordinator);
  CHECK(first.remaining_bytes() == 60);
  CHECK(second.remaining_bytes() == 60);
  CHECK_FALSE(future.is_ready());

  complete_request(first);
  CHECK_FALSE(future.is_ready());
  complete_request(second);

  CHECK(future.is_ready());
  CHECK(std::move(future).get() == 120);
}

TEST_CASE("mixed dispatch with no reactors fails and releases prepared cache slices",
          "[io][templated_ioctx]")
{
  fake_context context{std::vector<std::unique_ptr<fake_reactor>>{}};
  auto object = std::make_shared<fake_object>("fake", 4096);
  std::atomic<bool> callback_success{true};

  auto completion = std::make_shared<cucascade::io::prepared_io_completion>(
    [&callback_success](std::span<cucascade::io::cache::cached_chunk* const>,
                        bool success) noexcept {
      callback_success.store(success, std::memory_order_release);
    });

  std::uint8_t byte{};
  cucascade::io::prepared_io_slice slice{cucascade::io::range{0, 64},
                                         cucascade::io::host_buffer{&byte}};
  slice.on_complete = completion;
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(std::move(slice));

  auto future = context.mixed_readv_async_io(*object, std::move(slices));

  CHECK_FALSE(callback_success.load(std::memory_order_acquire));
  CHECK(future.is_ready());
  CHECK_THROWS_WITH(std::move(future).get(), "mixed_readv_async_io: no available reactors");
}

TEST_CASE("mixed dispatch reports failure for a dropped fragmented slice past EOF",
          "[io][templated_ioctx]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  reactors.push_back(std::make_unique<fake_reactor>());
  fake_context context{std::move(reactors)};
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::atomic<bool> callback_success{true};
  std::atomic<int> callback_count{0};
  auto completion = std::make_shared<cucascade::io::prepared_io_completion>(
    [&](std::span<cucascade::io::cache::cached_chunk* const>, bool success) noexcept {
      callback_success.store(success, std::memory_order_release);
      callback_count.fetch_add(1, std::memory_order_acq_rel);
    });

  cucascade::io::cache::cached_chunk chunk{object->size()};
  cucascade::io::prepared_io_slice slice{
    cucascade::io::range{object->size(), 64},
    cucascade::io::host_buffer{std::vector<cucascade::io::cache::cached_chunk*>{&chunk}}};
  slice.on_complete = completion;
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(std::move(slice));

  auto future = context.mixed_readv_async_io(*object, std::move(slices));

  CHECK_FALSE(callback_success.load(std::memory_order_acquire));
  CHECK(callback_count.load(std::memory_order_acquire) == 1);
  REQUIRE(future.is_ready());
  CHECK(std::move(future).get() == 0);
}

namespace {

/// A pool of fake reactors with the given backlogs; the pool reads
/// range_batch_slices from the first reactor's config, as uring_ioctx does.
struct reactor_pool {
  explicit reactor_pool(std::initializer_list<std::size_t> backlogs,
                        std::size_t range_batch_slices = 0)
  {
    std::vector<std::unique_ptr<fake_reactor>> reactors;
    for (auto const backlog : backlogs) {
      reactors.push_back(std::make_unique<fake_reactor>(backlog));
      reactors.back()->config.range_batch_slices = range_batch_slices;
      raw.push_back(reactors.back().get());
    }
    context = std::make_unique<fake_context>(std::move(reactors));
  }

  /// Submit one read of @p n_slices host slices stamped @p priority, plus one
  /// device slice after them when @p device_slice is set; return its future.
  /// The fake reactors never touch the buffers, so no GPU is needed.
  [[nodiscard]] cucascade::exec::semi_future<std::size_t> submit(
    std::size_t n_slices,
    cucascade::io::io_priority priority = cucascade::io::io_priority::automatic,
    bool device_slice                   = false)
  {
    std::vector<cucascade::io::prepared_io_slice> slices;
    for (std::size_t i = 0; i < n_slices; ++i) {
      slices.emplace_back(cucascade::io::range{i * 100, 40}, cucascade::io::host_buffer{&byte});
      slices.back().hint.priority = priority;
    }
    if (device_slice) {
      // An explicit device id keeps dispatch from querying the current CUDA device.
      slices.emplace_back(
        cucascade::io::range{n_slices * 100, 40},
        cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStream_t{nullptr}}, 0});
      slices.back().hint.priority = priority;
    }
    return context->mixed_readv_async_io(*object, std::move(slices));
  }

  /// Dispatch one request of @p n_slices slices stamped @p priority (plus one
  /// device slice when @p device_slice is set); return how many requests each
  /// reactor received from it.
  std::vector<std::size_t> dispatch(
    std::size_t n_slices                = 3,
    cucascade::io::io_priority priority = cucascade::io::io_priority::automatic,
    bool device_slice                   = false)
  {
    std::vector<std::size_t> before;
    for (auto* reactor : raw) {
      before.push_back(reactor->requests.size());
    }
    static_cast<void>(submit(n_slices, priority, device_slice));
    std::vector<std::size_t> received;
    for (std::size_t i = 0; i < raw.size(); ++i) {
      received.push_back(raw[i]->requests.size() - before[i]);
    }
    return received;
  }

  std::vector<fake_reactor*> raw;
  std::unique_ptr<fake_context> context;
  std::shared_ptr<fake_object> object = std::make_shared<fake_object>("fake", 4096);
  std::uint8_t byte{};
};

}  // namespace

TEST_CASE("per-thread default streams resolve to recycled stand-in streams",
          "[io][templated_ioctx][gpu]")
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::ignore = cudaGetLastError();
    SKIP("requires a CUDA device");
  }
  std::uint8_t byte{};  // named, never touched
  auto const resolve = [&](std::size_t count) {
    std::vector<cucascade::io::prepared_io_slice> slices;
    for (std::size_t i = 0; i < count; ++i) {
      slices.emplace_back(
        cucascade::io::range{i, 1},
        cucascade::io::device_buffer{&byte, ::cuda::stream_ref{cudaStreamPerThread}, 0});
    }
    cucascade::io::detail::resolve_default_streams(slices);
    return slices;
  };

  // The slices of one call share one stand-in ...
  auto const pair = resolve(2);
  CHECK(pair[0].d_buffer.stream.get() != cudaStreamPerThread);
  CHECK(pair[0].d_buffer.stream == pair[1].d_buffer.stream);
  CHECK(pair[0].d_buffer.stream_owner != nullptr);
  // ... and a call made while they hold it gets another.
  auto const other = resolve(1);
  CHECK(other[0].d_buffer.stream != pair[0].d_buffer.stream);

  // A stand-in is back in its device's pool with its last slice: the calls
  // that follow reuse the pool's streams instead of creating one each.
  std::set<cudaStream_t> seen;
  for (int call = 0; call < 200; ++call) {
    seen.insert(resolve(1)[0].d_buffer.stream.get());
  }
  CHECK(seen.size() <= 16);
}

TEST_CASE("next_reactor sends a read to the two least-backlogged reactors",
          "[io][templated_ioctx][next_reactor]")
{
  reactor_pool pool{{1000, 10, 20, 500}};
  for (int round = 0; round < 4; ++round) {
    CHECK(pool.dispatch() == std::vector<std::size_t>{0, 1, 1, 0});
    // A single-slice request goes to the least busy reactor.
    CHECK(pool.dispatch(1) == std::vector<std::size_t>{0, 1, 0, 0});
  }
}

TEST_CASE("automatic priority always resolves high; only an explicit low is low",
          "[io][templated_ioctx][priority]")
{
  using cucascade::io::io_priority;
  reactor_pool pool{{0}};
  auto& requests = pool.raw[0]->requests;
  std::uint8_t buffer[64]{};
  std::array<cucascade::io::slice, 2> const ranges{cucascade::io::slice{0, 16, buffer},
                                                   cucascade::io::slice{100, 16, buffer + 16}};

  static_cast<void>(pool.context->host_read_async_io(*pool.object, 0, 16, buffer));
  CHECK(requests.back()->priority == io_priority::high);

  // A multi-range host read is demand work too (a native decoder blocks on it).
  static_cast<void>(pool.context->host_readv_async_io(*pool.object, ranges));
  CHECK(requests.back()->priority == io_priority::high);

  static_cast<void>(pool.context->host_readv_async_io(*pool.object, ranges, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);

  static_cast<void>(pool.context->host_readv_async_io(*pool.object, ranges, io_priority::high));
  CHECK(requests.back()->priority == io_priority::high);

  static_cast<void>(
    pool.context->host_read_async_io(*pool.object, 0, 16, buffer, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);

  // Slices handed straight to mixed_readv_async_io resolve the same way,
  // whatever the call shape.
  static_cast<void>(pool.dispatch(1));
  CHECK(requests.back()->priority == io_priority::high);
  static_cast<void>(pool.dispatch(3));
  CHECK(requests.back()->priority == io_priority::high);
  // A cache prefetch stamps its slices low explicitly, and that wins.
  static_cast<void>(pool.dispatch(1, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);
  static_cast<void>(pool.dispatch(3, io_priority::low));
  CHECK(requests.back()->priority == io_priority::low);
}

TEST_CASE("a host-only range read is split into range_batch_slices-sized requests",
          "[io][templated_ioctx][range_batch_slices]")
{
  auto slice_counts = [](fake_reactor const& reactor) {
    std::vector<std::size_t> counts;
    for (auto const& request : reactor.requests) {
      counts.push_back(request->remaining_slices());
    }
    return counts;
  };

  SECTION("batch 3: each reactor's 5-slice partition becomes a 3 + 2 pair")
  {
    reactor_pool pool{{0, 0}, 3};
    CHECK(pool.context->range_batch_slices() == 3);
    CHECK(pool.dispatch(10) == std::vector<std::size_t>{2, 2});
    CHECK(slice_counts(*pool.raw[0]) == std::vector<std::size_t>{3, 2});
    CHECK(slice_counts(*pool.raw[1]) == std::vector<std::size_t>{3, 2});
  }

  SECTION("batch 3: a split read still settles as one future with the full byte count")
  {
    reactor_pool pool{{0, 0}, 3};
    auto future = pool.submit(10);
    std::vector<cucascade::io::grouped_io_request*> requests;
    for (auto* reactor : pool.raw) {
      for (auto& request : reactor->requests) {
        requests.push_back(request.get());
      }
    }
    REQUIRE(requests.size() == 4);
    for (auto* request : requests) {
      CHECK(request->coordinator == requests.front()->coordinator);
    }
    for (std::size_t i = 0; i < requests.size(); ++i) {
      CAPTURE(i);
      CHECK_FALSE(future.is_ready());
      complete_request(*requests[i]);
    }
    REQUIRE(future.is_ready());
    CHECK(std::move(future).get() == 10 * 40);
  }

  SECTION("batch 3: a read carrying a device slice is never split")
  {
    reactor_pool pool{{0, 0}, 3};
    // Nine host slices and one device slice: each reactor's 5-slice partition
    // would split at batch 3 if the read were host-only.
    CHECK(pool.dispatch(9, cucascade::io::io_priority::automatic, true) ==
          std::vector<std::size_t>{1, 1});
    CHECK(slice_counts(*pool.raw[0]) == std::vector<std::size_t>{5});
    CHECK(slice_counts(*pool.raw[1]) == std::vector<std::size_t>{5});
  }

  SECTION("batch 0 keeps one request per selected reactor")
  {
    reactor_pool pool{{0, 0}};
    CHECK(pool.context->range_batch_slices() == 0);
    CHECK(pool.dispatch(10) == std::vector<std::size_t>{1, 1});
  }
}

// ===========================================================================
// Writes
// ===========================================================================

namespace {

class fake_writable_object final : public cucascade::io::io_object {
 public:
  fake_writable_object(std::string path, std::size_t size, bool writable)
    : _path(std::move(path)), _size(size), _writable(writable)
  {
  }

  [[nodiscard]] std::string const& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] std::string const& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override
  {
    return _size.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool writable() const noexcept override { return _writable; }
  void note_written(std::size_t end) const noexcept override
  {
    if (_writable) cucascade::io::atomic_store_max(_size, end);
  }

 private:
  std::string _path;
  mutable std::atomic<std::size_t> _size;
  bool _writable;
};

struct fake_write_config {
  [[nodiscard]] std::size_t min_alignment_requirement() const noexcept { return 1; }
  [[nodiscard]] std::size_t merge_gap_size() const noexcept { return 0; }

  std::size_t n_max_concurrent_scans{0};
  std::size_t range_batch_slices{0};
  std::size_t write_split_bytes{0};
};

/** A reactor modelling io_write_reactor_c that only records what it is given. */
class fake_write_reactor {
 public:
  using io_object_type      = fake_writable_object;
  using reactor_config_type = fake_write_config;

  explicit fake_write_reactor(fake_write_config config = {}, std::size_t backlog = 0)
    : config(config), backlog(backlog)
  {
  }

  [[nodiscard]] fake_write_config const& get_config() const noexcept { return config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    requests.push_back(std::move(request));
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return backlog; }
  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_writable_object const&, std::size_t, std::size_t size, std::uint8_t*)
  {
    return size;
  }

  std::size_t host_write(fake_writable_object const& object,
                         std::size_t offset,
                         std::size_t size,
                         std::uint8_t const*)
  {
    object.note_written(offset + size);
    return size;
  }

  static void flush(fake_writable_object const&) { ++flushes; }

  void start() {}
  void shutdown() {}
  void interrupt() {}

  [[nodiscard]] static std::unique_ptr<fake_writable_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_writable_object>(std::move(path), 4096, false);
  }

  [[nodiscard]] static std::unique_ptr<fake_writable_object> create_io_object_for_write(
    std::string path, cucascade::io::write_open_options)
  {
    return std::make_unique<fake_writable_object>(std::move(path), 0, true);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

  static inline std::atomic<int> flushes{0};

  fake_write_config config;
  std::size_t backlog;
  std::vector<std::unique_ptr<cucascade::io::grouped_io_request>> requests;
};

static_assert(cucascade::io::io_reactor_c<fake_write_reactor>);
static_assert(cucascade::io::io_write_reactor_c<fake_write_reactor>);
static_assert(!cucascade::io::io_write_reactor_c<fake_reactor>);
static_assert(cucascade::io::reactor_write_traits<fake_write_reactor>::supports_device_write);
static_assert(!cucascade::io::reactor_write_traits<fake_reactor>::supports_device_write);

class fake_write_context final : public cucascade::io::templated_ioctx<fake_write_reactor> {
 public:
  using templated_ioctx::_reactors;
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

[[nodiscard]] std::unique_ptr<fake_write_context> make_write_context(
  std::vector<std::size_t> const& backlogs, fake_write_config config = {})
{
  std::vector<std::unique_ptr<fake_write_reactor>> reactors;
  for (auto const backlog : backlogs) {
    reactors.push_back(std::make_unique<fake_write_reactor>(config, backlog));
  }
  return std::make_unique<fake_write_context>(std::move(reactors));
}

template <class Future>
[[nodiscard]] std::errc error_code_of(Future&& future)
{
  try {
    std::forward<Future>(future).get();
  } catch (std::system_error const& error) {
    return static_cast<std::errc>(error.code().value());
  } catch (...) {
  }
  return std::errc{};
}

}  // namespace

TEST_CASE("a reactor without writes reports not_supported for every write API",
          "[io][templated_ioctx][write]")
{
  std::vector<std::unique_ptr<fake_reactor>> reactors;
  reactors.push_back(std::make_unique<fake_reactor>());
  fake_context context{std::move(reactors)};
  CHECK_FALSE(context.supports_write());
  CHECK_FALSE(context.supports_device_write());

  try {
    std::ignore = context.open_io_object_for_write("file:/tmp/x");
    FAIL("opened for writing without write support");
  } catch (std::system_error const& error) {
    CHECK(error.code() == std::errc::not_supported);
  }

  fake_object object{"fake", 4096};
  std::uint8_t byte{};
  CHECK_THROWS_AS(context.host_write(object, 0, 1, &byte), std::system_error);
  CHECK(error_code_of(context.host_write_async(object, 0, 1, &byte)) == std::errc::not_supported);
  CHECK(error_code_of(context.flush_async(object)) == std::errc::not_supported);
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(cucascade::io::make_host_write_slice(cucascade::io::range{0, 1}, &byte));
  CHECK(error_code_of(context.mixed_writev_async_io(object, std::move(slices))) ==
        std::errc::not_supported);
}

TEST_CASE("write dispatch spreads unclamped write slices over two reactors",
          "[io][templated_ioctx][write]")
{
  auto context = make_write_context({1000, 10, 20, 500});
  CHECK(context->supports_write());
  CHECK(context->supports_device_write());
  auto object = context->open_io_object_for_write("fake");
  REQUIRE(object->writable());

  std::array<std::uint8_t, 64> host{};
  // A device pointer the fake reactor never dereferences.
  auto* device = reinterpret_cast<std::uint8_t const*>(std::uintptr_t{0x10000});
  std::vector<cucascade::io::write_slice> host_slices{{10000, 64, host.data()}};
  std::vector<cucascade::io::write_slice> device_slices{{20000, 300, device}, {50, 0, nullptr}};
  auto future = context->mixed_writev_async(
    *object, host_slices, device_slices, ::cuda::stream_ref{cudaStream_t{nullptr}});

  auto& raw = context->_reactors;
  CHECK(raw[0]->requests.empty());
  REQUIRE(raw[1]->requests.size() == 1);
  REQUIRE(raw[2]->requests.size() == 1);
  CHECK(raw[3]->requests.empty());

  for (auto* reactor : {raw[1].get(), raw[2].get()}) {
    auto& request = *reactor->requests.front();
    CHECK(request.priority == cucascade::io::io_priority::high);
    for (auto const& slice : request.slices) {
      CHECK(slice.is_write());
      CHECK(slice.on_complete == nullptr);
      if (slice.has_device_request()) {
        CHECK(slice.rng.offset == 20000);
        CHECK(slice.rng.size == 300);
        CHECK(slice.d_buffer.device_id >= 0);
      } else {
        // Past the object's size, and still not clamped.
        CHECK(slice.rng.offset == 10000);
        CHECK(slice.rng.size == 64);
      }
    }
  }
  CHECK_FALSE(future.is_ready());
  complete_request(*raw[1]->requests.front());
  complete_request(*raw[2]->requests.front());
  CHECK(std::move(future).get() == 364);
}

TEST_CASE("write_split_bytes cuts large write slices at aligned boundaries",
          "[io][templated_ioctx][write]")
{
  auto const granule = cucascade::io::write_granule();
  fake_write_config config;
  config.write_split_bytes = 2 * granule + 100;  // rounded down to 2 granules
  auto context             = make_write_context({0, 0}, config);
  CHECK(context->write_split_bytes() == 2 * granule + 100);
  auto object = context->open_io_object_for_write("fake");

  std::vector<std::uint8_t> source(5 * granule);
  auto future = context->host_write_async(*object, 100, 5 * granule, source.data());

  std::vector<cucascade::io::prepared_io_slice> pieces;
  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      for (auto const& slice : request->slices) {
        pieces.push_back(slice);
      }
    }
  }
  std::sort(pieces.begin(), pieces.end(), [](auto const& lhs, auto const& rhs) {
    return lhs.offset() < rhs.offset();
  });
  REQUIRE(pieces.size() == 3);
  CHECK(pieces[0].rng.offset == 100);
  CHECK(pieces[0].rng.end() == 2 * granule);
  CHECK(pieces[1].rng.offset == 2 * granule);
  CHECK(pieces[1].rng.size == 2 * granule);
  CHECK(pieces[2].rng.offset == 4 * granule);
  CHECK(pieces[2].rng.end() == 5 * granule + 100);
  for (auto const& piece : pieces) {
    CHECK(std::get<std::uint8_t*>(piece.h_buffer.buffer) == source.data() + (piece.offset() - 100));
  }

  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      complete_request(*request);
    }
  }
  CHECK(std::move(future).get() == 5 * granule);
}

TEST_CASE("flush_async queues one flush slice on one reactor", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({50, 5, 7});
  auto object  = context->open_io_object_for_write("fake");
  auto future  = context->flush_async(*object, cucascade::io::io_priority::low);

  std::size_t requests = 0;
  for (auto& reactor : context->_reactors) {
    for (auto& request : reactor->requests) {
      ++requests;
      REQUIRE(request->slices.size() == 1);
      CHECK(request->slices.front().is_flush());
      CHECK(request->slices.front().rng.empty());
      CHECK(request->priority == cucascade::io::io_priority::low);
      CHECK(request->coordinator->bytes_requested() == 0);
      complete_request(*request);
    }
  }
  CHECK(requests == 1);
  CHECK_NOTHROW(std::move(future).get());

  auto const before = fake_write_reactor::flushes.load();
  context->flush(*object);
  CHECK(fake_write_reactor::flushes.load() == before + 1);
}

TEST_CASE("synchronous writes run on the caller and grow the size", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({0});
  auto object  = context->open_io_object_for_write("fake");
  std::array<std::uint8_t, 16> bytes{};
  CHECK(context->host_write(*object, 1000, bytes.size(), bytes.data()) == bytes.size());
  CHECK(object->size() == 1016);
  CHECK(context->_reactors.front()->requests.empty());
}

TEST_CASE("writes to a read-only object are bad_file_descriptor", "[io][templated_ioctx][write]")
{
  auto context = make_write_context({0});
  auto object  = context->open_io_object("fake");
  REQUIRE_FALSE(object->writable());
  std::array<std::uint8_t, 4> bytes{};
  CHECK(error_code_of(context->host_write_async(*object, 0, bytes.size(), bytes.data())) ==
        std::errc::bad_file_descriptor);
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.push_back(cucascade::io::make_host_write_slice(cucascade::io::range{0, 4}, bytes.data()));
  CHECK(error_code_of(context->mixed_writev_async_io(*object, std::move(slices))) ==
        std::errc::bad_file_descriptor);
  CHECK(error_code_of(context->flush_async(*object)) == std::errc::bad_file_descriptor);
  CHECK(context->_reactors.front()->requests.empty());
}

TEST_CASE("validate_write_slices enforces the write slice invariants",
          "[io][templated_ioctx][write]")
{
  using cucascade::io::make_device_write_slice;
  using cucascade::io::make_host_write_slice;
  using cucascade::io::prepared_io_slice;
  using cucascade::io::range;
  using cucascade::io::validate_write_slices;

  std::array<std::uint8_t, 64> host{};
  auto* device      = reinterpret_cast<std::uint8_t const*>(std::uintptr_t{0x10000});
  auto const stream = ::cuda::stream_ref{cudaStream_t{nullptr}};

  std::vector<prepared_io_slice> good{make_host_write_slice(range{100, 10}, host.data()),
                                      make_device_write_slice(range{0, 100}, device, stream)};
  CHECK(validate_write_slices(good) == 110);

  auto rejects = [](std::vector<prepared_io_slice> const& slices) {
    CHECK_THROWS_AS(validate_write_slices(slices), std::invalid_argument);
  };
  rejects({make_host_write_slice(range{0, 10}, host.data()),
           make_host_write_slice(range{9, 10}, host.data())});
  rejects({make_host_write_slice(range{0, 0}, host.data())});
  rejects({prepared_io_slice{range{0, 10}, cucascade::io::host_buffer{host.data()}}});
  rejects({cucascade::io::make_flush_slice()});
  auto both     = make_host_write_slice(range{0, 10}, host.data());
  both.d_buffer = cucascade::io::device_buffer{host.data(), stream};
  rejects({both});
  rejects(
    {make_host_write_slice(range{std::numeric_limits<std::size_t>::max() - 4, 10}, host.data())});
}

TEST_CASE("io_op_request raises the object size for writes only", "[io][templated_ioctx][write]")
{
  auto object      = std::make_shared<fake_writable_object>("fake", 100, true);
  auto coordinator = std::make_shared<cucascade::io::grouped_coordinator>(0, 2);

  cucascade::io::io_op_request read;
  read.obj         = object;
  read.coordinator = coordinator;
  read.io_rng      = cucascade::io::range{0, 5000};
  read.finish_success();
  CHECK(object->size() == 100);

  cucascade::io::io_op_request write;
  write.obj         = object;
  write.coordinator = coordinator;
  write.kind        = cucascade::io::io_op_kind::write;
  write.io_rng      = cucascade::io::range{4000, 1000};
  write.finish_success();
  CHECK(object->size() == 5000);
}

namespace {

using namespace std::chrono_literals;

/// What the threaded reactors of one test saw; shared with the test, so it outlives them.
struct threaded_record {
  /// Opened by the test once it is ready for the reactors to serve their requests.
  std::promise<void> open;
  std::shared_future<void> opened{open.get_future().share()};
  std::atomic<int> destroyed{0};
  /// Destroyed on the reactor's own worker, or before that worker had exited.
  std::atomic<int> destroyed_on_worker{0};
  std::atomic<int> destroyed_while_running{0};
  /// Requests served (counted by each worker after it settled the request).
  std::atomic<int> served{0};
};

/// A reactor whose worker thread settles each request and then, like the real reactors, goes on
/// using its own state.
class threaded_reactor {
 public:
  using io_object_type      = fake_object;
  using reactor_config_type = fake_config;

  explicit threaded_reactor(std::shared_ptr<threaded_record> record) : _record(std::move(record)) {}

  ~threaded_reactor()
  {
    if (on_worker_thread()) _record->destroyed_on_worker.fetch_add(1);
    if (_worker.joinable() && !_exited.load()) _record->destroyed_while_running.fetch_add(1);
    shutdown();
    _record->served.fetch_add(_served);
    _record->destroyed.fetch_add(1);
  }

  threaded_reactor(threaded_reactor const&)            = delete;
  threaded_reactor& operator=(threaded_reactor const&) = delete;

  [[nodiscard]] fake_config const& get_config() const noexcept { return _config; }

  void enqueue(std::unique_ptr<cucascade::io::grouped_io_request> request) noexcept
  {
    {
      std::lock_guard lock(_mutex);
      _queue.push_back(std::move(request));
    }
    _ready.notify_one();
  }

  [[nodiscard]] std::size_t queued_bytes() const noexcept { return 0; }

  [[nodiscard]] std::size_t staging_block_size() const noexcept { return 0; }

  std::size_t host_read(fake_object const&, std::size_t, std::size_t size, std::uint8_t*) const
  {
    return size;
  }

  void start()
  {
    _worker = std::jthread([this](std::stop_token const& stop) { run(stop); });
  }

  /// Joins the worker: throws std::system_error when called on it.
  void shutdown()
  {
    if (_worker.joinable()) {
      _worker.request_stop();
      _worker.join();
    }
  }

  void interrupt() {}

  [[nodiscard]] bool on_worker_thread() const noexcept
  {
    return _worker.get_id() == std::this_thread::get_id();
  }

  [[nodiscard]] static std::unique_ptr<fake_object> create_io_object(std::string path)
  {
    return std::make_unique<fake_object>(std::move(path), 4096);
  }

  [[nodiscard]] static bool supports(std::string_view) { return true; }

  [[nodiscard]] static std::vector<cucascade::io::byte_range> align_and_coalesce(
    std::span<cucascade::io::byte_range const> ranges, std::optional<std::size_t>)
  {
    return {ranges.begin(), ranges.end()};
  }

 private:
  void run(std::stop_token const& stop)
  {
    std::ignore = _record->opened.wait_for(30s);
    std::unique_lock lock(_mutex);
    while (_ready.wait(lock, stop, [this] { return !_queue.empty(); })) {
      auto request = std::move(_queue.front());
      _queue.pop_front();
      lock.unlock();
      complete_request(*request);  // an inline continuation runs here
      request.reset();
      ++_served;
      lock.lock();
    }
    _exited.store(true);
  }

  std::shared_ptr<threaded_record> _record;
  fake_config _config;
  std::mutex _mutex;
  std::condition_variable_any _ready;
  std::deque<std::unique_ptr<cucascade::io::grouped_io_request>> _queue;
  int _served{0};
  std::atomic<bool> _exited{false};
  std::jthread _worker;
};

static_assert(cucascade::io::io_reactor_c<threaded_reactor>);

class threaded_context final : public cucascade::io::templated_ioctx<threaded_reactor> {
 public:
  using templated_ioctx::templated_ioctx;

  [[nodiscard]] cucascade::io::io_context_type type() const noexcept override
  {
    return cucascade::io::io_context_type::uring;
  }
};

}  // namespace

TEST_CASE("an ioctx dropped by a continuation on its own worker hands its reactors off",
          "[io][templated_ioctx]")
{
  constexpr int n_reactors = 2;
  auto record              = std::make_shared<threaded_record>();
  std::vector<std::unique_ptr<threaded_reactor>> reactors;
  for (int i = 0; i < n_reactors; ++i) {
    reactors.push_back(std::make_unique<threaded_reactor>(record));
  }
  auto context = std::make_shared<threaded_context>(std::move(reactors));
  context->start();
  auto object = std::make_shared<fake_object>("fake", 4096);

  std::uint8_t byte{};
  std::vector<cucascade::io::prepared_io_slice> slices;
  slices.emplace_back(cucascade::io::range{0, 64}, cucascade::io::host_buffer{&byte});
  auto read = context->mixed_readv_async_io(*object, std::move(slices));

  // The continuation holds the only reference and drops it on the worker that settles the read.
  std::thread::id settled_on;
  auto done = std::move(read)
                .via(cucascade::exec::inline_executor::instance())
                .then_value([context = std::move(context), &settled_on](std::size_t bytes) mutable {
                  settled_on = std::this_thread::get_id();
                  context.reset();
                  return bytes;
                });
  record->open.set_value();
  REQUIRE(std::move(done).semi().get(10s) == 64);
  CHECK(settled_on != std::this_thread::get_id());

  // The reactors are destroyed elsewhere, once their workers (the settling one included, which
  // went on to count the request) have exited.
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  while (record->destroyed.load() < n_reactors && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(record->destroyed.load() == n_reactors);
  CHECK(record->destroyed_on_worker.load() == 0);
  CHECK(record->destroyed_while_running.load() == 0);
  CHECK(record->served.load() == 1);
}
