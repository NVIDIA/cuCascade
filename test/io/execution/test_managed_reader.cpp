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
#include "utils/allocation_counter.hpp"

#include <cucascade/io/execution/managed_reader.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_backend_config;
using cucascade::io::testing::fake_storage_pool;
using cucascade::io::testing::gated_copy_engine;
using cucascade::test::scoped_allocation_counter;
using namespace std::chrono_literals;

/// A backend, a staging pool and a copy engine, wired into a managed reader.
struct rig {
  explicit rig(fake_backend_config backend_config,
               std::size_t pool_blocks,
               managed_reader_config reader_config,
               bool hold_copies = false)
    : backend(fake_backend::create(backend_config)),
      pool(std::make_shared<fake_storage_pool>(pool_blocks, MiB)),
      copies(std::make_shared<gated_copy_engine>(hold_copies)),
      reader(managed_reader::create(backend->rx_shared(), copies, pool, reader_config))
  {
  }

  /// Turn the driver and the copy engine until @p operation completed.
  template <class Operation>
  [[nodiscard]] bool run(Operation const& operation)
  {
    auto const deadline = std::chrono::steady_clock::now() + wait_bound;
    while (!operation.ready()) {
      if (std::chrono::steady_clock::now() > deadline) { return false; }
      if (backend->rx().progress() + copies->poll() == 0) { std::this_thread::yield(); }
    }
    return true;
  }

  /// One turn of both.
  std::size_t turn() { return backend->rx().progress() + copies->poll(); }

  std::shared_ptr<fake_backend> backend;
  std::shared_ptr<fake_storage_pool> pool;
  std::shared_ptr<gated_copy_engine> copies;
  std::shared_ptr<managed_reader> reader;
};

managed_read device_read(std::uint8_t* destination, range file)
{
  managed_read request;
  request.destinations.push_back(logical_destination{file, destination});
  request.kind = copy_kind::host_to_device;
  return request;
}

}  // namespace

TEST_CASE("one connection, two windows: the second read completes before the first copy",
          "[io_exec][managed]")
{
  // One execution unit (a single REST connection, or a single cuFile lane), two windows of
  // 8 x 1 MiB, copies held as a slow GPU stream would hold them.
  rig r({.units = 1, .control_units = 0},
        16,
        {.window_bytes = 8 * MiB, .floor_windows = 1, .max_windows = 2},
        true);
  REQUIRE(r.reader->windows() == 1);
  CHECK(r.pool->outstanding_blocks() == 8);

  std::vector<std::uint8_t> device(16 * MiB, 0);
  auto operation = r.reader->read(device_read(device.data(), range{0, 16 * MiB}));
  // A second window could be backed, so the rest of the read was laid out in it right away.
  CHECK(r.reader->windows() == 2);

  // Window A's read lands.  Its copy is queued and held -- and the connection is already
  // running window B's read: execution did not wait for the copy.
  CHECK(r.backend->rx().progress(1) == 1);
  REQUIRE(r.copies->pending() == 1);
  CHECK(r.backend->in_flight() == 1);
  auto issued = r.backend->issued();
  REQUIRE(issued.size() == 2);
  CHECK(issued[0].file.offset == 0);
  CHECK(issued[0].file.size == 8 * MiB);
  CHECK(issued[1].file.offset == 8 * MiB);
  CHECK(issued[1].file.size == 8 * MiB);
  CHECK_FALSE(operation->ready());

  // The second GET completes on the same connection while the first copy is still held.
  CHECK(r.backend->rx().progress(1) == 1);
  CHECK(r.copies->pending() == 2);
  CHECK(r.copies->submitted() == 2);
  auto capacity = r.backend->rx().capacity();
  CHECK(capacity.unleased_busy_units == 0);  // the connection is free; only storage is held
  CHECK(capacity.reservable_units == 1);

  // Both windows stay pinned by their copies and the public read stays pending.
  CHECK(r.pool->outstanding_blocks() == 16);
  CHECK_FALSE(operation->ready());
  CHECK(r.reader->idle_windows() == 0);
  CHECK(device[0] == 0);  // nothing reached the destination yet

  // The first copy retires: its window is reusable, the read is still not complete.
  r.copies->release(1);
  CHECK(r.copies->poll() == 1);
  CHECK_FALSE(operation->ready());
  CHECK(holds_fake_bytes(device.data(), 0, 8 * MiB));
  CHECK(r.pool->outstanding_blocks() == 8);  // the extra window went back, the floor stays

  r.copies->release(1);
  CHECK(r.copies->poll() == 1);
  REQUIRE(operation->ready());
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == 16 * MiB);
  CHECK(result.windows == 2);
  CHECK(result.physical_ops == 2);
  CHECK(result.physical_bytes == 16 * MiB);
  CHECK(holds_fake_bytes(device.data(), 0, 16 * MiB));
  CHECK(r.reader->windows() == 1);
  CHECK(r.reader->idle_windows() == 1);
  CHECK(r.pool->outstanding_blocks() == 8);
}

TEST_CASE("one backed window drains and is reused when later allocations are refused",
          "[io_exec][managed]")
{
  rig r({.units = 1, .control_units = 0},
        64,
        {.window_bytes = 8 * MiB, .floor_windows = 1, .max_windows = 4});
  // HOST pressure arrives after the floor was backed: nothing more can be checked out.
  r.pool->refuse_checkouts(true);
  REQUIRE(r.pool->total_checkouts() == 8);

  std::vector<std::uint8_t> device(40 * MiB + 12345, 0);
  auto operation = r.reader->read(device_read(device.data(), range{3 * MiB, device.size()}));
  REQUIRE(r.run(*operation));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == device.size());
  CHECK(result.windows == 6);  // five full windows and the tail
  CHECK(holds_fake_bytes(device.data(), 3 * MiB, device.size()));

  // The geometry of the fallback path is intact: every full window was one 8 MiB read.
  auto const issued = r.backend->issued();
  REQUIRE(issued.size() == 6);
  for (std::size_t i = 0; i < 5; ++i) {
    CHECK(issued[i].file.offset == 3 * MiB + i * 8 * MiB);
    CHECK(issued[i].file.size == 8 * MiB);
    CHECK(issued[i].spans == 8);
  }
  CHECK(issued[5].file.size == 12345);

  // No growth and no extra staging charge: the same eight blocks did all of it.
  CHECK(r.pool->total_checkouts() == 8);
  CHECK(r.pool->peak_outstanding() == 8);
  CHECK(r.reader->windows() == 1);
  CHECK(r.pool->outstanding_blocks() == 8);
}

TEST_CASE("a reader that cannot back one block is refused", "[io_exec][managed]")
{
  auto backend = fake_backend::create({.units = 1, .control_units = 0});
  auto pool    = std::make_shared<fake_storage_pool>(0, MiB);
  auto copies  = std::make_shared<gated_copy_engine>(false);
  CHECK_THROWS_AS(managed_reader::create(backend->rx_shared(), copies, pool), std::runtime_error);

  // A short floor is still a floor: reads advance in smaller windows.
  auto small = std::make_shared<fake_storage_pool>(3, MiB);
  auto reader =
    managed_reader::create(backend->rx_shared(), copies, small, {.window_bytes = 8 * MiB});
  CHECK(reader->windows() == 1);
  std::vector<std::uint8_t> device(7 * MiB, 0);
  auto operation      = reader->read(device_read(device.data(), range{0, device.size()}));
  auto const deadline = std::chrono::steady_clock::now() + wait_bound;
  while (!operation->ready() && std::chrono::steady_clock::now() < deadline) {
    (void)(backend->rx().progress() + copies->poll());
  }
  REQUIRE(operation->ready());
  CHECK(operation->result().ok());
  CHECK(operation->result().windows == 3);
  CHECK(holds_fake_bytes(device.data(), 0, device.size()));
  CHECK(small->peak_outstanding() == 3);
}

TEST_CASE("repeated and overlapping destinations read every byte once", "[io_exec][managed]")
{
  rig r({.units = 1, .control_units = 0}, 8, {.window_bytes = 8 * MiB});
  std::vector<std::uint8_t> a(MiB), b(MiB), c(2 * MiB);
  managed_read request;
  request.destinations = {
    {range{4 * MiB, MiB}, a.data()},
    {range{4 * MiB, MiB}, b.data()},                  // the same range, another address
    {range{4 * MiB + 512 * KiB, 2 * MiB}, c.data()},  // overlaps both and runs on
  };
  auto operation = r.reader->read(std::move(request));
  REQUIRE(r.run(*operation));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == 4 * MiB);                       // delivered: every destination byte
  CHECK(result.physical_bytes == 2 * MiB + 512 * KiB);  // read: each file byte once
  CHECK(result.physical_ops == 1);
  CHECK(holds_fake_bytes(a.data(), 4 * MiB, a.size()));
  CHECK(holds_fake_bytes(b.data(), 4 * MiB, b.size()));
  CHECK(holds_fake_bytes(c.data(), 4 * MiB + 512 * KiB, c.size()));
}

TEST_CASE("a managed read settles once on failure, after its siblings drained",
          "[io_exec][managed][failure]")
{
  SECTION("copy setup fails")
  {
    rig r({.units = 1, .control_units = 0}, 16, {.window_bytes = 8 * MiB, .max_windows = 2});
    r.copies->fail_next_submit(1);
    std::vector<std::uint8_t> device(16 * MiB, 0);
    auto operation  = r.reader->read(device_read(device.data(), range{0, device.size()}));
    int completions = 0;
    operation->on_complete([&](managed_read_result const&) { ++completions; });
    REQUIRE(r.run(*operation));
    CHECK_FALSE(operation->result().ok());
    CHECK(completions == 1);
    // Storage and execution are all back.
    CHECK(r.reader->windows() == 1);
    CHECK(r.reader->idle_windows() == 1);
    CHECK(r.pool->outstanding_blocks() == 8);
    CHECK(r.copies->pending() == 0);
    CHECK(r.backend->in_flight() == 0);
    CHECK(r.backend->rx().capacity().unleased_busy_units == 0);
  }

  SECTION("the copy itself fails")
  {
    rig r({.units = 1, .control_units = 0}, 8, {.window_bytes = 8 * MiB});
    r.copies->fail_next_retire(1);
    std::vector<std::uint8_t> device(24 * MiB, 0);
    auto operation = r.reader->read(device_read(device.data(), range{0, device.size()}));
    REQUIRE(r.run(*operation));
    CHECK_FALSE(operation->result().ok());
    CHECK(operation->result().windows == 1);  // nothing further was issued after the failure
    CHECK(r.reader->idle_windows() == 1);
  }

  SECTION("a read fails while a sibling window is in flight")
  {
    rig r({.units = 2, .control_units = 0},
          16,
          {.window_bytes = 8 * MiB, .floor_windows = 2, .max_windows = 2},
          true);
    r.backend->hold_completions(true);
    r.backend->fail_range(range{0, 1});  // the first window's read fails
    std::vector<std::uint8_t> device(32 * MiB, 0);
    auto operation = r.reader->read(device_read(device.data(), range{0, device.size()}));
    (void)r.turn();
    REQUIRE(r.backend->in_flight() == 2);  // two windows on the transport

    r.backend->release(1);  // the failing read lands
    (void)r.turn();
    CHECK_FALSE(operation->ready());  // its sibling is still on the transport
    r.backend->release(1);
    (void)r.turn();
    CHECK_FALSE(operation->ready());  // ... and now in a copy
    REQUIRE(r.copies->pending() == 1);
    r.copies->release(1);
    (void)r.turn();
    REQUIRE(operation->ready());
    CHECK_FALSE(operation->result().ok());
    CHECK(operation->result().windows == 2);  // the third and fourth were never issued
    CHECK(r.backend->issued().size() == 2);
    CHECK(r.reader->idle_windows() == 2);
    CHECK(r.pool->outstanding_blocks() == 16);
  }
}

TEST_CASE("an ordinary host footer read uses the metadata pool while scans hold everything",
          "[io_exec][managed][metadata]")
{
  // 3 units: 1 control, 2 general; demand holds both general units and its reads never finish.
  rig r({.units = 3, .control_units = 1}, 8, {.window_bytes = 8 * MiB});
  r.backend->hold_traffic(traffic_class::demand, true);
  r.backend->hold_traffic(traffic_class::legacy, true);
  auto demand = r.backend->rx().try_acquire({traffic_class::demand, 2});
  REQUIRE(demand);
  std::vector<std::uint8_t> scan_a(MiB), scan_b(MiB), legacy(MiB), footer(64 * KiB);
  auto read_a =
    r.reader->read_host(nullptr, {{range{0, MiB}, scan_a.data()}}, traffic_class::demand, demand);
  auto read_b =
    r.reader->read_host(nullptr, {{range{MiB, MiB}, scan_b.data()}}, traffic_class::demand, demand);
  auto queued_legacy = r.reader->read_host(nullptr, {{range{5 * MiB, MiB}, legacy.data()}});
  (void)r.turn();
  REQUIRE(r.backend->in_flight() == 2);
  REQUIRE(r.backend->queued() == 1);  // the legacy read has no unit to run on
  REQUIRE(r.backend->rx().capacity().reservable_units == 0);

  // The footer, after a stash miss: an ordinary host read into the caller's buffer, marked as
  // metadata.  No lease, no staging, no copy.
  auto footer_read = r.reader->read_host(
    nullptr, {{range{700 * MiB, footer.size()}, footer.data()}}, traffic_class::metadata);
  CHECK(r.turn() == 1);
  REQUIRE(footer_read->ready());
  CHECK(footer_read->result().ok());
  CHECK(footer_read->result().bytes == footer.size());
  CHECK(holds_fake_bytes(footer.data(), 700 * MiB, footer.size()));
  CHECK(r.backend->issued().back().unit == unit_source::control);
  CHECK(r.pool->total_checkouts() == 8);  // only the floor: the footer used no staging

  CHECK_FALSE(read_a->ready());
  CHECK_FALSE(queued_legacy->ready());
  r.backend->hold_completions(false);
  REQUIRE(r.run(*read_a));
  REQUIRE(r.run(*read_b));
  // The demand lease still holds both general units, idle: legacy keeps waiting until the
  // holder gives them back.
  CHECK(r.turn() == 0);
  CHECK_FALSE(queued_legacy->ready());
  demand.release();
  REQUIRE(r.run(*queued_legacy));
  CHECK(holds_fake_bytes(scan_a.data(), 0, MiB));
  CHECK(holds_fake_bytes(legacy.data(), 5 * MiB, MiB));
}

TEST_CASE("a leased managed read keeps its geometry and its lease's units", "[io_exec][managed]")
{
  rig r({.units = 4, .control_units = 0, .min_op_bytes = 2 * MiB}, 8, {.window_bytes = 8 * MiB});
  auto lease = r.backend->rx().try_acquire({traffic_class::demand, 2});
  REQUIRE(lease);
  std::vector<std::uint8_t> device(8 * MiB, 0);
  auto operation = r.reader->read(device_read(device.data(), range{0, device.size()}), lease);
  REQUIRE(r.run(*operation));
  REQUIRE(operation->result().ok());
  // Two idle units and a 2 MiB minimum: two 4 MiB reads, both on the lease's units.
  auto const issued = r.backend->issued();
  REQUIRE(issued.size() == 2);
  CHECK(issued[0].file.size == 4 * MiB);
  CHECK(issued[1].file.size == 4 * MiB);
  CHECK(issued[0].unit == unit_source::lease);
  CHECK(issued[1].unit == unit_source::lease);
  CHECK(lease.idle_units() == 2);
  CHECK(holds_fake_bytes(device.data(), 0, device.size()));
}

TEST_CASE("an allocation failure before submission leaves nothing behind",
          "[io_exec][managed][failure]")
{
  auto backend = fake_backend::create({.units = 2, .control_units = 0});
  auto lease   = backend->rx().try_acquire({traffic_class::demand, 2});
  REQUIRE(lease);
  std::vector<range> ranges;
  for (std::size_t i = 0; i < 8; ++i) {
    ranges.push_back(range{i * MiB, MiB});
  }

  // Fail each allocation of a submission in turn: every failure must throw before anything was
  // accepted, and leave the ledger and the queues exactly as they were.
  std::size_t failures = 0;
  for (std::size_t n = 1; n < 200; ++n) {
    rx_request request;
    request.extents = extents_for(ranges);
    std::shared_ptr<rx_operation> operation;
    bool threw = false;
    {
      scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        operation = backend->rx().submit(lease, std::move(request));
      } catch (std::bad_alloc const&) {
        threw = true;
      }
    }
    if (!threw) {
      REQUIRE(operation != nullptr);
      REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
      CHECK(operation->result().ok());
      break;
    }
    ++failures;
    CHECK(backend->queued() == 0);
    CHECK(backend->in_flight() == 0);
    CHECK(lease.idle_units() == 2);
    CHECK(backend->rx().capacity().leased_busy_units == 0);
  }
  CHECK(failures > 0);
  CHECK(backend->issued().size() == 1);
}
