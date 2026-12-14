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

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_backend_config;
using namespace std::chrono_literals;

/// Eight adjacent 1 MiB ranges starting at @p offset.
std::vector<range> eight_blocks(std::size_t offset = 0)
{
  std::vector<range> ranges;
  for (std::size_t i = 0; i < 8; ++i) {
    ranges.push_back(range{offset + i * MiB, MiB});
  }
  return ranges;
}

rx_request request_for(std::vector<range> const& ranges)
{
  rx_request request;
  request.extents = extents_for(ranges);
  return request;
}

/// The @c io_exec_errc an operation's error carries, or 0.
int exec_error_of(std::exception_ptr const& error)
{
  if (error == nullptr) { return 0; }
  try {
    std::rethrow_exception(error);
  } catch (std::system_error const& e) {
    return e.code().category() == io_exec_category() ? e.code().value() : -1;
  } catch (...) {
    return -1;
  }
}

}  // namespace

TEST_CASE("fake backend reports capabilities and capacity", "[io_exec][fake]")
{
  auto backend    = fake_backend::create({.units = 6, .control_units = 2, .protected_units = 1});
  auto const caps = backend->rx().capabilities();
  CHECK(caps.backend == execution_backend::fake);
  CHECK(caps.rx_host);
  CHECK(caps.tx_host);
  CHECK(caps.leases);
  CHECK_FALSE(caps.rx_device);
  CHECK_FALSE(caps.fixed_driver);

  auto const capacity = backend->rx().warmup(4);
  CHECK(capacity.units == 6);
  CHECK(capacity.control_units == 2);
  CHECK(capacity.protected_units == 1);
  CHECK(capacity.reservable_units == 4);
  CHECK(capacity.reserved_units == 0);
  // RX and TX are two views of the same units.
  auto lease = backend->tx().try_acquire({traffic_class::spill, 1});
  REQUIRE(lease);
  CHECK(backend->rx().capacity().reserved_units == 1);
}

TEST_CASE("eight adjacent 1 MiB blocks on one unit are one 8 MiB read", "[io_exec][fake][fusion]")
{
  auto backend = fake_backend::create({.units = 2, .control_units = 0});
  auto lease   = backend->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);

  auto operation = backend->rx().submit(lease, request_for(eight_blocks(3 * MiB)));
  REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.physical_ops == 1);
  CHECK(result.physical_bytes == 8 * MiB);
  CHECK(result.logical_bytes == 8 * MiB);
  REQUIRE(result.extents.size() == 8);
  CHECK(extents_hold_fake_bytes(result));
  CHECK(result.covers(range{3 * MiB, 8 * MiB}));

  auto const issued = backend->issued();
  REQUIRE(issued.size() == 1);
  CHECK(issued[0].file.offset == 3 * MiB);
  CHECK(issued[0].file.size == 8 * MiB);
  CHECK(issued[0].spans == 8);
  CHECK(issued[0].unit == unit_source::lease);
  CHECK(issued[0].leased);
}

TEST_CASE("more idle units justify smaller reads, never below the minimum",
          "[io_exec][fake][fusion]")
{
  auto backend = fake_backend::create({.units = 8, .control_units = 0, .min_op_bytes = 2 * MiB});
  auto lease   = backend->rx().try_acquire({traffic_class::demand, 4});
  REQUIRE(lease);

  auto operation = backend->rx().submit(lease, request_for(eight_blocks()));
  REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
  REQUIRE(operation->result().ok());
  auto const issued = backend->issued();
  REQUIRE(issued.size() == 4);
  for (std::size_t i = 0; i < issued.size(); ++i) {
    CHECK(issued[i].file.offset == i * 2 * MiB);
    CHECK(issued[i].file.size == 2 * MiB);
    CHECK(issued[i].unit == unit_source::lease);
  }
  CHECK(extents_hold_fake_bytes(operation->result()));
}

TEST_CASE("a leased submission starts on the next driver turn past a legacy backlog",
          "[io_exec][fake][progress]")
{
  // 4 units, none for metadata: legacy can occupy all of the general units that are not reserved.
  auto backend = fake_backend::create({.units = 4, .control_units = 0});
  backend->hold_completions(true);

  // Speculative work holds two units; a legacy backlog queues far more than can run.
  auto speculative = backend->rx().try_acquire({traffic_class::speculative, 2});
  REQUIRE(speculative);
  std::vector<std::shared_ptr<rx_operation>> spec_ops;
  for (std::size_t i = 0; i < 2; ++i) {
    spec_ops.push_back(
      backend->rx().submit(speculative, request_for({range{(100 + i) * MiB, MiB}})));
  }
  // Demand is admitted while units are still free.
  auto demand = backend->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(demand);
  std::vector<std::shared_ptr<rx_operation>> legacy_ops;
  for (std::size_t i = 0; i < 16; ++i) {
    legacy_ops.push_back(backend->rx().submit_unleased(request_for({range{(200 + i) * MiB, MiB}})));
  }
  CHECK(backend->rx().progress() == 0);  // everything issued is held
  CHECK(backend->in_flight() == 3);      // 2 speculative + the one general unit legacy can take
  CHECK(backend->queued() == 15);

  // A new borrow fails immediately: nothing is reservable.
  CHECK_FALSE(backend->rx().try_acquire({traffic_class::speculative, 1}));
  CHECK(backend->rx().capacity().reservable_units == 0);

  // The admitted demand read is issued on the very next turn, ahead of 15 queued legacy reads.
  auto demand_op = backend->rx().submit(demand, request_for(eight_blocks()));
  CHECK(backend->rx().progress() == 0);
  CHECK(backend->in_flight() == 4);
  auto issued = backend->issued();
  REQUIRE(issued.size() == 4);
  CHECK(issued.back().traffic == traffic_class::demand);
  CHECK(issued.back().unit == unit_source::lease);
  CHECK(issued.back().file.size == 8 * MiB);

  backend->hold_completions(false);
  REQUIRE(backend->rx().run_until_complete(*demand_op, wait_bound));
  CHECK(demand_op->result().ok());
  for (auto& op : legacy_ops) {
    REQUIRE(backend->rx().run_until_complete(*op, wait_bound));
    CHECK(op->result().ok());
  }
  for (auto& op : spec_ops) {
    REQUIRE(backend->rx().run_until_complete(*op, wait_bound));
  }
  CHECK(backend->in_flight() == 0);
  CHECK(backend->queued() == 0);
}

TEST_CASE("metadata and spill complete while scan traffic is held", "[io_exec][fake][metadata]")
{
  // 5 units: 1 control, 4 general of which 3 are for leases only.
  auto backend = fake_backend::create({.units = 5, .control_units = 1, .protected_units = 3});
  // Scan traffic never completes in this test until the very end; everything else may.
  backend->hold_traffic(traffic_class::demand, true);
  backend->hold_traffic(traffic_class::legacy, true);

  auto demand = backend->rx().try_acquire({traffic_class::demand, 2});
  auto spill  = backend->tx().try_acquire({traffic_class::spill, 1});
  REQUIRE(demand);
  REQUIRE(spill);

  // Saturate: demand runs two reads, legacy backlog takes its one unit and queues the rest.
  auto demand_a = backend->rx().submit(demand, request_for({range{0, MiB}}));
  auto demand_b = backend->rx().submit(demand, request_for({range{4 * MiB, MiB}}));
  std::vector<std::shared_ptr<rx_operation>> legacy_ops;
  for (std::size_t i = 0; i < 6; ++i) {
    legacy_ops.push_back(backend->rx().submit_unleased(request_for({range{(50 + i) * MiB, MiB}})));
  }
  CHECK(backend->rx().progress() == 0);
  REQUIRE(backend->in_flight() == 3);
  REQUIRE(backend->queued() == 5);
  auto capacity = backend->rx().capacity();
  REQUIRE(capacity.leased_busy_units == 2);
  REQUIRE(capacity.unleased_busy_units == 1);
  REQUIRE(capacity.reservable_units == 0);
  REQUIRE(capacity.control_busy_units == 0);

  // An ordinary host read of the footer, submitted as metadata with no lease: it runs on the
  // control unit although every general unit is busy or reserved and legacy reads are queued.
  auto footer = backend->rx().submit_unleased(request_for({range{900 * MiB, 64 * KiB}}),
                                              traffic_class::metadata);
  CHECK(backend->rx().progress() == 1);
  REQUIRE(footer->ready());
  CHECK(footer->result().ok());
  CHECK(footer->result().logical_bytes == 64 * KiB);
  CHECK(extents_hold_fake_bytes(footer->result()));
  auto issued = backend->issued();
  REQUIRE(issued.back().traffic == traffic_class::metadata);
  CHECK(issued.back().unit == unit_source::control);
  CHECK(backend->rx().capacity().control_busy_units == 0);

  // A control call and a second footer at once: one runs, the other waits for it and for nothing
  // else.  (One control unit; the general units are all taken.)
  backend->hold_traffic(traffic_class::metadata, true);
  auto head    = backend->rx().submit_unleased(request_for({range{0, 1}}), traffic_class::metadata);
  auto footer2 = backend->rx().submit_unleased(request_for({range{901 * MiB, 64 * KiB}}),
                                               traffic_class::metadata);
  CHECK(backend->rx().progress() == 0);
  CHECK(backend->rx().capacity().control_busy_units == 1);
  CHECK(backend->queued() == 6);  // 5 legacy + the second footer
  backend->hold_traffic(traffic_class::metadata, false);
  CHECK(backend->rx().progress() == 2);
  CHECK(head->ready());
  CHECK(footer2->ready());

  // Spill writes on its own reserved unit and is flushed, with the scans still held.
  auto block = make_span(MiB);
  tx_request write;
  write.extents.push_back(tx_extent{range{0, MiB}, block, 7});
  write.flush   = true;
  auto spill_op = backend->tx().submit(spill, std::move(write));
  CHECK(backend->tx().progress() == 2);  // the write, then the flush
  REQUIRE(spill_op->ready());
  CHECK(spill_op->result().ok());
  CHECK(spill_op->result().flushed);
  CHECK(backend->flushes() == 1);
  CHECK(backend->written().size() == MiB);

  // Through all of that no scan completed and none of their units moved.
  CHECK_FALSE(demand_a->ready());
  CHECK_FALSE(demand_b->ready());
  CHECK(backend->in_flight() == 3);
  capacity = backend->rx().capacity();
  CHECK(capacity.leased_busy_units == 2);
  CHECK(capacity.unleased_busy_units == 1);

  backend->hold_completions(false);
  for (auto& op : legacy_ops) {
    REQUIRE(backend->rx().run_until_complete(*op, wait_bound));
  }
  REQUIRE(backend->rx().run_until_complete(*demand_a, wait_bound));
  REQUIRE(backend->rx().run_until_complete(*demand_b, wait_bound));
  capacity = backend->rx().capacity();
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.unleased_busy_units == 0);
  CHECK(capacity.control_busy_units == 0);
}

TEST_CASE("execution is back in the lease before the result is delivered", "[io_exec][fake]")
{
  auto backend = fake_backend::create({.units = 1, .control_units = 0});
  auto lease   = backend->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);

  std::size_t idle_in_callback = 99;
  auto operation               = backend->rx().submit(lease, request_for({range{0, MiB}}));
  operation->on_complete([&](staged_result const&) { idle_in_callback = lease.idle_units(); });
  REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
  CHECK(idle_in_callback == 1);

  // The storage outlives the execution: the result still owns its bytes after the unit is reused
  // for another read.
  auto second = backend->rx().submit(lease, request_for({range{10 * MiB, MiB}}));
  REQUIRE(backend->rx().run_until_complete(*second, wait_bound));
  CHECK(extents_hold_fake_bytes(operation->result()));
  CHECK(extents_hold_fake_bytes(second->result()));
}

TEST_CASE("range boundaries: gaps, EOF, misalignment and repeated destinations",
          "[io_exec][fake][ranges]")
{
  SECTION("a gap is bridged only with scratch and never counts as logical bytes")
  {
    auto backend =
      fake_backend::create({.units = 1, .control_units = 0, .max_gap_bytes = 64 * KiB});
    auto lease = backend->rx().try_acquire({traffic_class::demand, 1});
    REQUIRE(lease);
    std::vector<range> const ranges{{0, MiB}, {MiB + 16 * KiB, MiB}};

    auto without = backend->rx().submit(lease, request_for(ranges));
    REQUIRE(backend->rx().run_until_complete(*without, wait_bound));
    CHECK(without->result().physical_ops == 2);  // no scratch: two reads
    CHECK(without->result().physical_bytes == 2 * MiB);

    auto with    = request_for(ranges);
    with.scratch = make_span(64 * KiB);
    auto bridged = backend->rx().submit(lease, std::move(with));
    REQUIRE(backend->rx().run_until_complete(*bridged, wait_bound));
    auto const& result = bridged->result();
    REQUIRE(result.ok());
    CHECK(result.physical_ops == 1);
    CHECK(result.physical_bytes == 2 * MiB + 16 * KiB);
    CHECK(result.logical_bytes == 2 * MiB);
    CHECK(extents_hold_fake_bytes(result));
    CHECK_FALSE(result.covers(range{MiB, 16 * KiB}));  // the gap was read, not kept
    auto const missing = result.uncovered(range{0, 2 * MiB + 16 * KiB});
    REQUIRE(missing.size() == 1);
    CHECK(missing[0].offset == MiB);
    CHECK(missing[0].size == 16 * KiB);
  }

  SECTION("extents are cut at the end of the object")
  {
    auto backend =
      fake_backend::create({.units = 1, .control_units = 0, .object_size = 2 * MiB + 100});
    auto lease = backend->rx().try_acquire({traffic_class::demand, 1});
    REQUIRE(lease);
    auto operation = backend->rx().submit(
      lease, request_for({range{MiB, MiB}, range{2 * MiB, MiB}, range{3 * MiB, MiB}}));
    REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
    auto const& result = operation->result();
    REQUIRE(result.ok());
    REQUIRE(result.extents.size() == 3);
    CHECK(result.extents[0].file.size == MiB);
    CHECK_FALSE(result.extents[0].at_eof);
    CHECK(result.extents[1].file.size == 100);
    CHECK(result.extents[1].at_eof);
    CHECK(result.extents[2].file.size == 0);
    CHECK(result.extents[2].at_eof);
    CHECK(result.extents[2].valid());
    CHECK(result.logical_bytes == MiB + 100);
    CHECK(result.physical_bytes == MiB + 100);
    CHECK(extents_hold_fake_bytes(result));
  }

  SECTION("misaligned ranges are read exactly")
  {
    auto backend = fake_backend::create({.units = 1, .control_units = 0});
    auto lease   = backend->rx().try_acquire({traffic_class::demand, 1});
    REQUIRE(lease);
    auto operation =
      backend->rx().submit(lease, request_for({range{4097, 123}, range{4220, 9001}}));
    REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
    REQUIRE(operation->result().ok());
    CHECK(operation->result().physical_ops == 1);
    CHECK(operation->result().logical_bytes == 9124);
    CHECK(extents_hold_fake_bytes(operation->result()));
  }

  SECTION("the same range can be copied to several destinations, logical bytes only")
  {
    auto backend = fake_backend::create({.units = 1, .control_units = 0});
    auto lease   = backend->rx().try_acquire({traffic_class::demand, 1});
    REQUIRE(lease);
    auto operation = backend->rx().submit(lease, request_for({range{0, MiB}, range{MiB, MiB}}));
    REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
    auto const& result = operation->result();

    std::vector<std::uint8_t> a(300 * KiB), b(300 * KiB), c(MiB + 10);
    std::vector<logical_destination> const destinations{
      {range{900 * KiB, 300 * KiB}, a.data()},       // straddles the two extents
      {range{900 * KiB, 300 * KiB}, b.data()},       // the same range again, elsewhere
      {range{MiB + 500 * KiB, MiB + 10}, c.data()},  // runs past what was read
    };
    auto const plan = plan_copies(result.extents, destinations);
    CHECK(plan.bytes == 300 * KiB + 300 * KiB + 524 * KiB);
    REQUIRE(plan.uncovered.size() == 1);
    CHECK(plan.uncovered[0].offset == 2 * MiB);
    CHECK(plan.uncovered[0].size == 500 * KiB + 10 - 0 * KiB - (MiB - 524 * KiB - 500 * KiB) - 0);
    host_copy_engine engine;
    copy_request copy;
    copy.plan = plan;
    copy.kind = copy_kind::host_to_host;
    auto done = engine.submit(std::move(copy));
    REQUIRE(done->ready());
    CHECK(done->result().bytes == plan.bytes);
    CHECK(holds_fake_bytes(a.data(), 900 * KiB, a.size()));
    CHECK(holds_fake_bytes(b.data(), 900 * KiB, b.size()));
    CHECK(holds_fake_bytes(c.data(), MiB + 500 * KiB, 524 * KiB));
  }
}

TEST_CASE("a failed physical read publishes nothing of the extents it touched",
          "[io_exec][fake][failure]")
{
  auto backend = fake_backend::create(
    {.units = 4, .control_units = 0, .min_op_bytes = 2 * MiB, .target_op_bytes = 2 * MiB});
  auto lease = backend->rx().try_acquire({traffic_class::demand, 4});
  REQUIRE(lease);
  backend->fail_range(range{4 * MiB, 1});  // the third 2 MiB read fails

  auto operation = backend->rx().submit(lease, request_for(eight_blocks()));
  REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  REQUIRE(result.extents.size() == 8);
  for (std::size_t i = 0; i < 8; ++i) {
    INFO("extent " << i);
    if (i == 4 || i == 5) {
      CHECK(result.extents[i].status == extent_status::failed);
      CHECK(result.extents[i].error != nullptr);
    } else {
      CHECK(result.extents[i].valid());
    }
  }
  CHECK(result.logical_bytes == 6 * MiB);  // exact: only what is valid
  CHECK(extents_hold_fake_bytes(result));
  CHECK(result.covers(range{0, 4 * MiB}));
  CHECK_FALSE(result.covers(range{4 * MiB, 1}));
  // Every unit is back.
  CHECK(lease.idle_units() == 4);
  CHECK(backend->rx().capacity().leased_busy_units == 0);
}

TEST_CASE("cancellation drops what was not issued and drains what was", "[io_exec][fake][cancel]")
{
  auto backend = fake_backend::create({.units = 1, .control_units = 0, .target_op_bytes = 2 * MiB});
  backend->hold_completions(true);
  auto lease = backend->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);

  auto operation = backend->rx().submit(lease, request_for(eight_blocks()));
  (void)backend->rx().progress();
  REQUIRE(backend->in_flight() == 1);  // the first 2 MiB read is on the transport
  operation->cancel();
  CHECK_FALSE(operation->ready());  // it is still writing into the storage

  backend->hold_completions(false);
  REQUIRE(backend->rx().run_until_complete(*operation, wait_bound));
  auto const& result = operation->result();
  CHECK(exec_error_of(result.error) == static_cast<int>(io_exec_errc::cancelled));
  CHECK(result.physical_ops == 1);
  CHECK(result.extents[0].valid());
  CHECK(result.extents[1].valid());
  for (std::size_t i = 2; i < 8; ++i) {
    CHECK(result.extents[i].status == extent_status::cancelled);
  }
  CHECK(result.logical_bytes == 2 * MiB);
  CHECK(backend->issued().size() == 1);
  CHECK(lease.idle_units() == 1);
}

TEST_CASE("submissions are refused through the operation, never half accepted",
          "[io_exec][fake][failure]")
{
  auto backend = fake_backend::create({.units = 2, .control_units = 1});
  auto other   = fake_backend::create({.units = 2, .control_units = 1});
  auto lease   = backend->rx().try_acquire({traffic_class::demand, 1});
  auto foreign = other->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);
  REQUIRE(foreign);

  SECTION("no lease, or one of another context")
  {
    auto empty = backend->rx().submit(execution_lease{}, request_for({range{0, MiB}}));
    REQUIRE(empty->ready());
    CHECK(exec_error_of(empty->result().error) == static_cast<int>(io_exec_errc::no_lease));
    auto wrong = backend->rx().submit(foreign, request_for({range{0, MiB}}));
    REQUIRE(wrong->ready());
    CHECK(exec_error_of(wrong->result().error) == static_cast<int>(io_exec_errc::no_lease));
  }

  SECTION("malformed extents")
  {
    auto overlapping = backend->rx().submit(lease, request_for({range{0, MiB}, range{MiB - 1, 4}}));
    REQUIRE(overlapping->ready());
    CHECK(exec_error_of(overlapping->result().error) ==
          static_cast<int>(io_exec_errc::invalid_request));

    rx_request small;
    small.extents.push_back(rx_extent{range{0, MiB}, make_span(MiB - 1), 0});
    auto undersized = backend->rx().submit(lease, std::move(small));
    REQUIRE(undersized->ready());
    CHECK(exec_error_of(undersized->result().error) ==
          static_cast<int>(io_exec_errc::invalid_request));
  }

  SECTION("after shutdown")
  {
    backend->hold_completions(true);
    auto pending = backend->rx().submit_unleased(request_for({range{0, MiB}, range{8 * MiB, MiB}}));
    backend->rx().shutdown();
    REQUIRE(pending->ready());  // settled exactly once, as shutdown
    CHECK(exec_error_of(pending->result().error) == static_cast<int>(io_exec_errc::shutdown));
    auto late = backend->rx().submit(lease, request_for({range{0, MiB}}));
    REQUIRE(late->ready());
    CHECK(exec_error_of(late->result().error) == static_cast<int>(io_exec_errc::shutdown));
    CHECK_FALSE(backend->rx().try_acquire({traffic_class::demand, 1}));
  }

  CHECK(backend->in_flight() == 0);
  CHECK(lease.idle_units() == lease.units());
}

TEST_CASE("a fixed driver completes leased work without the owner driving",
          "[io_exec][fake][driver]")
{
  auto backend = fake_backend::create({.units = 2, .control_units = 0, .fixed_driver = true});
  CHECK(backend->rx().capabilities().fixed_driver);
  auto lease = backend->rx().try_acquire({traffic_class::demand, 2});
  REQUIRE(lease);

  std::atomic<int> completions{0};
  std::vector<std::shared_ptr<rx_operation>> operations;
  for (std::size_t i = 0; i < 8; ++i) {
    auto op = backend->rx().submit(lease, request_for({range{i * 2 * MiB, MiB}}));
    op->on_complete([&completions](staged_result const&) { completions.fetch_add(1); });
    operations.push_back(std::move(op));
  }
  for (auto& op : operations) {
    REQUIRE(op->wait_for(wait_bound));  // progress() is not needed: the backend thread drives
    CHECK(op->result().ok());
    CHECK(extents_hold_fake_bytes(op->result()));
  }
  CHECK(completions.load() == 8);
  CHECK(backend->rx().progress() == 0);
  lease.release();
  backend->stop();
}

TEST_CASE("writes land where they were sent and are flushed after them", "[io_exec][fake][tx]")
{
  auto backend = fake_backend::create({.units = 2, .control_units = 0});
  auto lease   = backend->tx().try_acquire({traffic_class::spill, 2});
  REQUIRE(lease);

  auto first  = make_span(64 * KiB);
  auto second = make_span(64 * KiB);
  std::fill(first.data, first.data + first.size, std::uint8_t{0x11});
  std::fill(second.data, second.data + second.size, std::uint8_t{0x22});
  tx_request request;
  request.extents.push_back(tx_extent{range{0, 64 * KiB}, first, 0});
  request.extents.push_back(tx_extent{range{128 * KiB, 64 * KiB}, second, 1});
  request.flush  = true;
  auto operation = backend->tx().submit(lease, std::move(request));
  REQUIRE(backend->tx().run_until_complete(*operation, wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == 128 * KiB);
  CHECK(result.flushed);
  REQUIRE(result.extents.size() == 2);
  CHECK(result.extents[0] == extent_status::valid);
  CHECK(result.extents[1] == extent_status::valid);

  auto const image = backend->written();
  REQUIRE(image.size() == 192 * KiB);
  CHECK(image[0] == 0x11);
  CHECK(image[64 * KiB] == 0x00);  // the hole
  CHECK(image[128 * KiB] == 0x22);
  auto const issued = backend->issued();
  REQUIRE(issued.size() == 3);
  CHECK(issued[2].file.size == 0);  // the flush comes last

  // What was written reads back through the RX side of the same driver, once spill gave its
  // units back: RX and TX share them.
  CHECK_FALSE(backend->rx().try_acquire({traffic_class::restore, 1}));
  lease.release();
  auto read_lease = backend->rx().try_acquire({traffic_class::restore, 1});
  REQUIRE(read_lease);
  auto read = backend->rx().submit(read_lease, request_for({range{128 * KiB, 64 * KiB}}));
  REQUIRE(backend->rx().run_until_complete(*read, wait_bound));
  CHECK(read->result().extents[0].storage.data[0] == 0x22);
}
