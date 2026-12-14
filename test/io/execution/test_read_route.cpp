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

#include "io/execution/exec_test_utils.hpp"

#include <cucascade/io/execution/managed_ioctx.hpp>
#include <cucascade/io/execution/read_route.hpp>
#include <cucascade/io/types.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_backend_config;
using cucascade::io::testing::fake_storage_pool;
using cucascade::io::testing::gated_copy_engine;
using namespace std::chrono_literals;

/// A read-only object of a given size; the fake backend supplies its bytes.
class route_object final : public io_object {
 public:
  explicit route_object(std::size_t size) : _size(size) {}

  [[nodiscard]] const std::string& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] const std::string& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }

 private:
  std::string _path{"fake://route/object"};
  std::size_t _size;
};

/// A backend, staging, a copy engine and a route over them.
struct route_rig {
  explicit route_rig(fake_backend_config backend_config = {.units = 2, .control_units = 0},
                     bool hold_copies                   = false,
                     bool shared_extents                = false,
                     std::size_t object_size            = 64 * MiB)
    : backend(fake_backend::create(backend_config)),
      pool(std::make_shared<fake_storage_pool>(32, MiB)),
      copies(std::make_shared<gated_copy_engine>(hold_copies)),
      reader(
        managed_reader::create(backend->rx_shared(),
                               copies,
                               pool,
                               {.window_bytes = 4 * MiB, .floor_windows = 1, .max_windows = 2})),
      object(std::make_shared<route_object>(object_size))
  {
    leased_route_config config;
    config.reader = reader;
    if (shared_extents) {
      registry           = read_registry::create(MiB);
      config.registry    = registry;
      config.object      = generation;
      config.object_size = object_size;
    }
    route = leased_route::create(std::move(config));
  }

  /// Turn the driver and the copy engine until @p done holds.
  template <class Done>
  [[nodiscard]] bool run_until(Done&& done)
  {
    auto const deadline = std::chrono::steady_clock::now() + wait_bound;
    while (!done()) {
      if (std::chrono::steady_clock::now() > deadline) { return false; }
      if (backend->rx().progress() + copies->poll() == 0) { std::this_thread::yield(); }
    }
    return true;
  }

  template <class Operation>
  [[nodiscard]] bool run(Operation const& operation)
  {
    return run_until([&] { return operation.ready(); });
  }

  /// Stage @p file for a speculative producer, as read-ahead would.  The handle keeps the
  /// extents; the operation is the read's.
  [[nodiscard]] std::shared_ptr<rx_operation> speculate(read_handle& handle, range file)
  {
    handle = read_handle{registry, generation, std::span<range const>{&file, 1}, object->size()};
    handle.claim(claim_kind::speculative);
    auto blocks = pool->checkout(1 + (file.size - 1) / MiB);
    return handle.start(
      backend->rx(), {}, backed_window{std::move(blocks)}, object, traffic_class::speculative);
  }

  [[nodiscard]] routed_read device_read(std::uint8_t* destination, range file) const
  {
    routed_read request;
    request.object = object;
    request.destinations.push_back(logical_destination{file, destination});
    request.kind = copy_kind::host_to_device;
    return request;
  }

  [[nodiscard]] std::size_t ops_touching(range where) const
  {
    std::size_t count = 0;
    for (auto const& op : backend->issued()) {
      if (op.file.offset < where.end() && where.offset < op.file.end()) { ++count; }
    }
    return count;
  }

  std::shared_ptr<fake_backend> backend;
  std::shared_ptr<fake_storage_pool> pool;
  std::shared_ptr<gated_copy_engine> copies;
  std::shared_ptr<managed_reader> reader;
  std::shared_ptr<route_object> object;
  object_generation generation{"fake://route/object", 1};
  std::shared_ptr<read_registry> registry;
  std::shared_ptr<leased_route> route;
};

/// What a semi_future settled with.
struct outcome {
  std::atomic<bool> done{false};
  std::size_t bytes{0};
  std::exception_ptr error;
};

[[nodiscard]] std::shared_ptr<outcome> watch(cucascade::exec::semi_future<std::size_t> future)
{
  auto seen = std::make_shared<outcome>();
  std::move(future).install_callback([seen](cucascade::exec::try_t<std::size_t>&& result) {
    if (result.has_exception()) {
      seen->error = std::move(result).exception();
    } else {
      seen->bytes = std::move(result).value();
    }
    seen->done.store(true);
  });
  return seen;
}

}  // namespace

TEST_CASE("range sets: merge, subtract and clip destinations", "[io_exec][route]")
{
  using cucascade::io::detail::clip_destinations;
  using cucascade::io::detail::destinations_overlap;
  using cucascade::io::detail::merged_ranges;
  using cucascade::io::detail::subtract_ranges;

  auto const merged = merged_ranges(
    {range{30, 10}, range{0, 10}, range{10, 5}, range{12, 0}, range{35, 20}, range{100, 1}});
  REQUIRE(merged.size() == 3);
  CHECK(merged[0].offset == 0);
  CHECK(merged[0].size == 15);
  CHECK(merged[1].offset == 30);
  CHECK(merged[1].size == 25);
  CHECK(merged[2].offset == 100);

  std::vector<range> const from{range{0, 100}, range{200, 50}};
  std::vector<range> const what{range{10, 10}, range{90, 20}, range{210, 5}, range{240, 100}};
  auto const left = subtract_ranges(from, what);
  REQUIRE(left.size() == 4);
  CHECK(left[0].offset == 0);
  CHECK(left[0].size == 10);
  CHECK(left[1].offset == 20);
  CHECK(left[1].size == 70);
  CHECK(left[2].offset == 200);
  CHECK(left[2].size == 10);
  CHECK(left[3].offset == 215);
  CHECK(left[3].size == 25);
  CHECK(subtract_ranges(from, from).empty());
  CHECK(subtract_ranges(from, {}).size() == 2);

  std::uint8_t memory[64]{};
  std::vector<logical_destination> const destinations{
    logical_destination{range{5, 30}, memory}, logical_destination{range{20, 10}, memory + 40}};
  std::vector<range> const keep{range{0, 10}, range{25, 100}};
  auto const clipped = clip_destinations(destinations, keep);
  REQUIRE(clipped.size() == 3);
  CHECK(clipped[0].file.offset == 5);
  CHECK(clipped[0].file.size == 5);
  CHECK(clipped[0].dst == memory);
  CHECK(clipped[1].file.offset == 25);
  CHECK(clipped[1].file.size == 10);
  CHECK(clipped[1].dst == memory + 20);
  CHECK(clipped[2].file.offset == 25);
  CHECK(clipped[2].file.size == 5);
  CHECK(clipped[2].dst == memory + 45);

  CHECK(destinations_overlap(destinations));
  CHECK_FALSE(destinations_overlap(
    {logical_destination{range{0, 10}, memory}, logical_destination{range{10, 10}, memory}}));
}

TEST_CASE("route without shared extents: host reads in place, device reads staged",
          "[io_exec][route]")
{
  route_rig r;

  SECTION("a plain host read needs no staging and no copy")
  {
    std::vector<std::uint8_t> host(3 * MiB, 0);
    routed_read request;
    request.object = r.object;
    request.destinations.push_back(logical_destination{range{MiB + 17, 3 * MiB}, host.data()});
    request.traffic = traffic_class::metadata;
    auto operation  = r.route->read(std::move(request));
    REQUIRE(r.run(*operation));
    REQUIRE(operation->result().ok());
    CHECK(operation->result().bytes == 3 * MiB);
    CHECK(holds_fake_bytes(host.data(), MiB + 17, 3 * MiB));
    CHECK(r.copies->submitted() == 0);
    CHECK(r.reader->idle_windows() == r.reader->windows());
    auto const issued = r.backend->issued();
    REQUIRE(issued.size() == 1);
    CHECK(issued[0].traffic == traffic_class::metadata);
  }

  SECTION("host ranges wanted at two addresses are read once and copied to both")
  {
    std::vector<std::uint8_t> first(2 * MiB, 0);
    std::vector<std::uint8_t> second(MiB, 0);
    routed_read request;
    request.object = r.object;
    request.destinations.push_back(logical_destination{range{0, 2 * MiB}, first.data()});
    request.destinations.push_back(logical_destination{range{MiB, MiB}, second.data()});
    auto operation = r.route->read(std::move(request));
    REQUIRE(r.run(*operation));
    REQUIRE(operation->result().ok());
    CHECK(operation->result().bytes == 3 * MiB);
    CHECK(operation->result().physical_bytes == 2 * MiB);
    CHECK(holds_fake_bytes(first.data(), 0, 2 * MiB));
    CHECK(holds_fake_bytes(second.data(), MiB, MiB));
  }

  SECTION("a device read settles when its copy retired, under the route's lease")
  {
    auto lease = r.backend->rx().try_acquire({traffic_class::demand, 1});
    REQUIRE(lease);
    leased_route_config config;
    config.reader = r.reader;
    config.lease  = lease;
    auto leased   = leased_route::create(std::move(config));
    r.copies->hold(true);

    std::vector<std::uint8_t> device(4 * MiB, 0);
    auto operation = leased->read(r.device_read(device.data(), range{8 * MiB, 4 * MiB}));
    REQUIRE(r.run_until([&] { return r.copies->pending() == 1; }));
    CHECK_FALSE(operation->ready());
    // The read is over: the lease's unit is idle again while the copy is still held.
    auto const capacity = r.backend->rx().capacity();
    CHECK(capacity.leased_busy_units == 0);
    CHECK(capacity.reserved_units == 1);
    auto const issued = r.backend->issued();
    REQUIRE(issued.size() == 1);
    CHECK(issued[0].leased);

    r.copies->release();
    REQUIRE(r.run(*operation));
    REQUIRE(operation->result().ok());
    CHECK(operation->result().bytes == 4 * MiB);
    CHECK(holds_fake_bytes(device.data(), 8 * MiB, 4 * MiB));
    lease.release();
  }
}

TEST_CASE("route over shared extents: ready bytes are copied, missing ones fetched",
          "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, false, true);

  // Read-ahead staged extents 2 and 3.
  read_handle ahead;
  auto staged = r.speculate(ahead, range{2 * MiB, 2 * MiB});
  REQUIRE(staged != nullptr);
  REQUIRE(r.run(*staged));
  REQUIRE(ahead.observe().complete());
  auto const before = r.backend->issued().size();

  // The consumer wants extents 1..4: two are ready, two it reads itself.
  std::vector<std::uint8_t> device(4 * MiB, 0);
  auto operation = r.route->read(r.device_read(device.data(), range{MiB, 4 * MiB}));
  REQUIRE(r.run(*operation));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 4 * MiB);
  CHECK(holds_fake_bytes(device.data(), MiB, 4 * MiB));
  // Nothing of the ready extents was read again.
  CHECK(operation->result().physical_bytes == 2 * MiB);
  CHECK(r.ops_touching(range{2 * MiB, 2 * MiB}) == 1);
  CHECK(r.backend->issued().size() == before + 2);

  // The read left no claim behind: read-ahead still holds its two extents, nothing else.
  CHECK(r.registry->tracked_extents() == 2);
  ahead.cancel();
  staged.reset();  // the operation's result references the blocks too
  operation.reset();
  CHECK(r.registry->tracked_extents() == 0);
  REQUIRE(r.run_until([&] { return r.pool->outstanding_blocks() == r.reader->window_blocks(); }));
}

TEST_CASE("route over shared extents: a read joins only the in-flight extent it asked for",
          "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, false, true);

  // Read-ahead has extent 5 on the transport and it does not come back.
  r.backend->hold_traffic(traffic_class::speculative, true);
  read_handle ahead;
  auto staged = r.speculate(ahead, range{5 * MiB, MiB});
  REQUIRE(staged != nullptr);
  REQUIRE(r.run_until([&] { return r.backend->in_flight() == 1; }));
  REQUIRE(ahead.observe().reading == 1);

  // A read of other bytes does not wait for it.
  std::vector<std::uint8_t> other(2 * MiB, 0);
  auto unrelated = r.route->read(r.device_read(other.data(), range{10 * MiB, 2 * MiB}));
  REQUIRE(r.run(*unrelated));
  REQUIRE(unrelated->result().ok());
  CHECK(holds_fake_bytes(other.data(), 10 * MiB, 2 * MiB));
  CHECK_FALSE(staged->ready());

  // A read of extents 4..6 fetches 4 and 6 now and joins 5.
  std::vector<std::uint8_t> device(3 * MiB, 0);
  auto operation = r.route->read(r.device_read(device.data(), range{4 * MiB, 3 * MiB}));
  REQUIRE(r.run_until([&] {
    return holds_fake_bytes(device.data(), 4 * MiB, MiB) &&
           holds_fake_bytes(device.data() + 2 * MiB, 6 * MiB, MiB);
  }));
  CHECK_FALSE(operation->ready());
  CHECK(r.ops_touching(range{5 * MiB, MiB}) == 1);  // nobody read extent 5 a second time

  // Extent 5 lands: the read copies it and settles.
  r.backend->hold_traffic(traffic_class::speculative, false);
  REQUIRE(r.run(*operation));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 3 * MiB);
  CHECK(holds_fake_bytes(device.data(), 4 * MiB, 3 * MiB));
  CHECK(r.ops_touching(range{5 * MiB, MiB}) == 1);
}

TEST_CASE("route over shared extents: demand takes over what was not submitted", "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, true, true);

  // Read-ahead claimed extents 0 and 1 but has not borrowed capacity yet.
  range const file{0, 2 * MiB};
  read_handle ahead{r.registry, r.generation, std::span<range const>{&file, 1}, r.object->size()};
  REQUIRE(ahead.claim(claim_kind::speculative) == 2);

  std::vector<std::uint8_t> device(2 * MiB, 0);
  auto operation = r.route->read(r.device_read(device.data(), file));
  // The late borrower finds nothing to issue and backs out.
  auto blocks = r.pool->checkout(2);
  REQUIRE(blocks.size() == 2);
  CHECK(ahead.start(r.backend->rx(), {}, backed_window{std::move(blocks)}, r.object) == nullptr);
  CHECK(ahead.observe().mine == 0);

  REQUIRE(r.run_until([&] { return r.copies->pending() == 1; }));
  CHECK_FALSE(operation->ready());
  r.copies->release();
  REQUIRE(r.run(*operation));
  REQUIRE(operation->result().ok());
  CHECK(holds_fake_bytes(device.data(), 0, 2 * MiB));
  CHECK(r.backend->issued().size() == 1);

  // The claims went back with the read: the extents are unstarted for whoever still wants them.
  auto const coverage = ahead.observe();
  CHECK(coverage.unstarted == 2);
  CHECK(ahead.claim(claim_kind::speculative) == 2);
}

TEST_CASE("route over shared extents: failures", "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, false, true);

  SECTION("a joined extent that fails is fetched by the read itself")
  {
    r.backend->hold_traffic(traffic_class::speculative, true);
    r.backend->fail_next(1);  // the read-ahead operation, once it is let go
    read_handle ahead;
    auto staged = r.speculate(ahead, range{3 * MiB, MiB});
    REQUIRE(staged != nullptr);
    REQUIRE(r.run_until([&] { return r.backend->in_flight() == 1; }));

    std::vector<std::uint8_t> device(MiB, 0);
    auto operation = r.route->read(r.device_read(device.data(), range{3 * MiB, MiB}));
    for (int turn = 0; turn < 4; ++turn) {
      r.backend->rx().progress();
      r.copies->poll();
    }
    CHECK_FALSE(operation->ready());
    CHECK(r.ops_touching(range{3 * MiB, MiB}) == 1);  // joined, not read a second time

    r.backend->hold_traffic(traffic_class::speculative, false);
    REQUIRE(r.run(*operation));
    REQUIRE(operation->result().ok());
    CHECK(holds_fake_bytes(device.data(), 3 * MiB, MiB));
    CHECK(r.ops_touching(range{3 * MiB, MiB}) == 2);  // the failed attempt and the read's own
    CHECK(ahead.observe().failed == 1);
  }

  SECTION("a failed fetch fails the read after its other parts drained")
  {
    read_handle ahead;
    auto staged = r.speculate(ahead, range{0, MiB});
    REQUIRE(staged != nullptr);
    REQUIRE(r.run(*staged));

    r.backend->fail_range(range{MiB, MiB});
    std::vector<std::uint8_t> device(2 * MiB, 0);
    auto operation = r.route->read(r.device_read(device.data(), range{0, 2 * MiB}));
    REQUIRE(r.run(*operation));
    CHECK_FALSE(operation->result().ok());
    CHECK(operation->result().bytes == MiB);  // the ready extent was still copied
    CHECK(holds_fake_bytes(device.data(), 0, MiB));
    // Shared bytes stay valid for their other subscribers.
    CHECK(ahead.observe().complete());
    CHECK(ahead.pin().size() == 1);
  }

  SECTION("a copy that cannot be queued fails the read; the extent stays shared")
  {
    read_handle ahead;
    auto staged = r.speculate(ahead, range{0, MiB});
    REQUIRE(staged != nullptr);
    REQUIRE(r.run(*staged));

    r.copies->fail_next_submit(1);
    std::vector<std::uint8_t> device(MiB, 0);
    auto operation = r.route->read(r.device_read(device.data(), range{0, MiB}));
    REQUIRE(r.run(*operation));
    CHECK_FALSE(operation->result().ok());
    CHECK(ahead.pin().size() == 1);
    CHECK(r.registry->tracked_extents() == 1);
  }
}

TEST_CASE("routed reads keep the public read contract", "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, true, false, 10 * MiB + 100);

  SECTION("host ranges are clamped to the object and a range past it reads nothing")
  {
    std::vector<std::uint8_t> tail(MiB, 0);
    std::vector<std::uint8_t> past(MiB, 0x5A);
    std::vector<slice> slices;
    slices.emplace_back(10 * MiB, MiB, tail.data());
    slices.emplace_back(11 * MiB, MiB, past.data());
    auto seen = watch(route_host_read(r.route, r.object, slices));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    CHECK(seen->bytes == 100);
    CHECK(holds_fake_bytes(tail.data(), 10 * MiB, 100));
    CHECK(past[0] == 0x5A);
    CHECK(r.backend->issued().size() == 1);

    auto nothing = watch(route_host_read(r.route, r.object, std::span<slice const>{}));
    CHECK(nothing->done.load());
    CHECK(nothing->bytes == 0);
  }

  SECTION("a device read resolves once its copy retired, on the legacy stream for a null one")
  {
    std::vector<std::uint8_t> device(2 * MiB, 0);
    std::vector<slice> slices;
    slices.emplace_back(0, MiB, device.data());
    slices.emplace_back(4 * MiB, MiB, device.data() + MiB);
    auto seen = watch(route_device_read(r.route,
                                        r.object,
                                        slices,
                                        ::cuda::stream_ref{cudaStream_t{nullptr}},
                                        io_priority::automatic,
                                        0));
    REQUIRE(r.run_until([&] { return r.copies->pending() == 1; }));
    CHECK_FALSE(seen->done.load());
    r.copies->release();
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    CHECK(seen->bytes == 2 * MiB);
    CHECK(holds_fake_bytes(device.data(), 0, MiB));
    CHECK(holds_fake_bytes(device.data() + MiB, 4 * MiB, MiB));
  }

  SECTION("an object shorter than recorded fails the read instead of resolving short")
  {
    r.backend->set_object_size(MiB / 2);
    std::vector<std::uint8_t> host(MiB, 0);
    std::vector<slice> slices;
    slices.emplace_back(0, MiB, host.data());
    auto seen = watch(route_host_read(r.route, r.object, slices));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    CHECK(seen->error != nullptr);
  }

  SECTION("errors arrive through the future")
  {
    auto missing = watch(route_host_read(nullptr, r.object, std::span<slice const>{}));
    CHECK(missing->done.load());
    CHECK(missing->error != nullptr);

    r.backend->fail_next(1);
    std::vector<std::uint8_t> host(MiB, 0);
    std::vector<slice> slices;
    slices.emplace_back(0, MiB, host.data());
    auto seen = watch(route_host_read(r.route, r.object, slices));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error != nullptr);
    CHECK_THROWS_AS(std::rethrow_exception(seen->error), std::system_error);
  }
}

TEST_CASE("route: bytes a persistent cache holds are copied from its pins, the rest is read",
          "[io_exec][route]")
{
  route_rig r({.units = 2, .control_units = 0}, true, true);

  // The cache holds [2 MiB, 4 MiB) of the object.
  auto resident_bytes = std::make_shared<std::vector<std::uint8_t>>(2 * MiB);
  for (std::size_t i = 0; i < resident_bytes->size(); ++i) {
    (*resident_bytes)[i] = testing::fake_byte(0, 2 * MiB + i);
  }
  std::atomic<int> asked{0};
  bool refuse = false;
  leased_route_config config;
  config.reader      = r.reader;
  config.registry    = r.registry;
  config.object      = r.generation;
  config.object_size = r.object->size();
  config.resident    = [&](std::span<range const> wanted) {
    ++asked;
    if (refuse) { throw std::runtime_error("cache is shutting down"); }
    std::vector<staged_extent> held;
    for (auto const& want : wanted) {
      auto const part = intersect(want, range{2 * MiB, 2 * MiB});
      if (part.empty()) { continue; }
      staged_extent extent;
      extent.file = part;
      extent.storage =
        owned_span{resident_bytes->data() + (part.offset - 2 * MiB), part.size, resident_bytes};
      extent.status = extent_status::valid;
      held.push_back(std::move(extent));
    }
    return held;
  };
  auto route = leased_route::create(std::move(config));

  std::vector<std::uint8_t> device(4 * MiB, 0);
  auto operation = route->read(r.device_read(device.data(), range{MiB, 4 * MiB}));
  CHECK(asked.load() == 1);
  // The cache's bytes are pinned by their copy; the transport reads only what it lacks.
  CHECK(resident_bytes.use_count() > 1);
  REQUIRE(r.run_until([&] { return r.copies->pending() == 2; }));
  CHECK_FALSE(operation->ready());
  r.copies->release();
  REQUIRE(r.run(*operation));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 4 * MiB);
  CHECK(operation->result().physical_bytes == 2 * MiB);
  CHECK(holds_fake_bytes(device.data(), MiB, 4 * MiB));
  CHECK(r.ops_touching(range{2 * MiB, 2 * MiB}) == 0);
  operation.reset();
  CHECK(resident_bytes.use_count() == 1);  // the pins went with the copy
  CHECK(r.registry->tracked_extents() == 0);

  // A cache that cannot answer does not fail the read.
  refuse = true;
  r.copies->hold(false);
  std::vector<std::uint8_t> again(MiB, 0);
  auto second = route->read(r.device_read(again.data(), range{2 * MiB, MiB}));
  REQUIRE(r.run(*second));
  REQUIRE(second->result().ok());
  CHECK(holds_fake_bytes(again.data(), 2 * MiB, MiB));
  CHECK(r.ops_touching(range{2 * MiB, MiB}) == 1);
}
