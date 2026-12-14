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

#include <cucascade/io/io_execution.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace std::chrono_literals;

/// Take @p count units as unleased work of @p traffic would; returns how many started.
std::size_t start_unleased(execution_ledger& ledger,
                           std::size_t count,
                           std::vector<unit_source>& held,
                           traffic_class traffic = traffic_class::legacy)
{
  std::size_t started = 0;
  for (std::size_t i = 0; i < count; ++i) {
    auto const unit = ledger.try_begin(traffic, nullptr);
    if (unit == unit_source::none) { break; }
    held.push_back(unit);
    ++started;
  }
  return started;
}

}  // namespace

TEST_CASE("ledger counts every unit in exactly one pool", "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(8, 2, 3);
  auto counts = ledger->counts();
  CHECK(counts.units == 8);
  CHECK(counts.control_units == 2);
  CHECK(counts.protected_units == 3);
  CHECK(counts.general_units() == 6);
  CHECK(counts.unleased_limit() == 3);
  CHECK(counts.reservable_units() == 6);
  CHECK(counts.consistent());

  auto lease = ledger->try_acquire({traffic_class::demand, 2});
  REQUIRE(lease);
  CHECK(lease.exclusive());
  CHECK(lease.units() == 2);
  CHECK(lease.idle_units() == 2);

  std::vector<unit_source> legacy;
  CHECK(start_unleased(*ledger, 10, legacy) == 3);  // stops at general - protected

  counts = ledger->counts();
  CHECK(counts.reserved_units == 2);
  CHECK(counts.unleased_busy_units == 3);
  CHECK(counts.reservable_units() == 1);
  CHECK(counts.control_busy_units == 0);
  CHECK(counts.consistent());
  // units = control + reserved + unleased busy + reservable
  CHECK(counts.control_units + counts.reserved_units + counts.unleased_busy_units +
          counts.reservable_units() ==
        counts.units);

  for (auto unit : legacy) {
    ledger->end(unit, nullptr);
  }
  lease.release();
  counts = ledger->counts();
  CHECK(counts.reserved_units == 0);
  CHECK(counts.unleased_busy_units == 0);
  CHECK(counts.reservable_units() == 6);
}

TEST_CASE("a lease holds its units from the grant to the release, submitted or not",
          "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(4, 1);  // 3 general units

  auto lease = ledger->try_acquire({traffic_class::demand, 2});
  REQUIRE(lease);

  // Between the grant and any submission, nobody else can take those units: one general unit
  // is left for legacy work, and a second lease cannot be granted from what the first holds.
  std::vector<unit_source> legacy;
  CHECK(start_unleased(*ledger, 5, legacy) == 1);
  CHECK_FALSE(ledger->try_acquire({traffic_class::demand, 1}));
  CHECK(ledger->counts().reservable_units() == 0);

  // The holder's own operations start at once, however saturated everything else is.
  auto const first  = ledger->try_begin(traffic_class::demand, lease.state().get());
  auto const second = ledger->try_begin(traffic_class::demand, lease.state().get());
  CHECK(first == unit_source::lease);
  CHECK(second == unit_source::lease);
  CHECK(lease.busy_units() == 2);
  CHECK(lease.idle_units() == 0);
  // A third must wait for the lease's own units, not for anyone else's.
  CHECK(ledger->try_begin(traffic_class::demand, lease.state().get()) == unit_source::none);

  // Finishing an operation makes the unit idle in the lease, not reservable by others.
  ledger->end(first, lease.state().get());
  CHECK(lease.idle_units() == 1);
  CHECK(ledger->counts().reserved_units == 2);
  CHECK(ledger->counts().reservable_units() == 0);

  ledger->end(second, lease.state().get());
  for (auto unit : legacy) {
    ledger->end(unit, nullptr);
  }
  lease.release();
  CHECK(ledger->counts().reservable_units() == 3);
}

TEST_CASE("leases are granted whole or not at all and extend without losing the grant",
          "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(4, 0);
  auto lease  = ledger->try_acquire({traffic_class::speculative, 3});
  REQUIRE(lease);

  CHECK_FALSE(ledger->try_acquire({traffic_class::demand, 2}));  // only 1 left: no partial grant
  CHECK(ledger->counts().reserved_units == 3);

  CHECK_FALSE(lease.try_extend(2));  // a failed extension changes nothing
  CHECK(lease.units() == 3);
  CHECK(lease.try_extend(1));
  CHECK(lease.units() == 4);
  CHECK(ledger->counts().reservable_units() == 0);

  CHECK(lease.shrink(3) == 3);
  CHECK(lease.units() == 1);
  CHECK(ledger->counts().reservable_units() == 3);

  // Busy units are never taken by a shrink.
  auto const unit = ledger->try_begin(traffic_class::speculative, lease.state().get());
  REQUIRE(unit == unit_source::lease);
  CHECK(lease.shrink(4) == 0);
  ledger->end(unit, lease.state().get());
}

TEST_CASE("the control pool serves metadata while legacy and demand saturate the driver",
          "[io_exec][ledger][metadata]")
{
  // 6 units: 2 for metadata, 4 general of which 2 only leases may take.
  auto ledger = execution_ledger::create(6, 2, 2);

  // Demand takes everything it can; legacy fills what is left.
  auto demand = ledger->try_acquire({traffic_class::demand, 2});
  REQUIRE(demand);
  std::vector<unit_source> legacy;
  CHECK(start_unleased(*ledger, 100, legacy) == 2);
  std::vector<unit_source> demand_ops;
  demand_ops.push_back(ledger->try_begin(traffic_class::demand, demand.state().get()));
  demand_ops.push_back(ledger->try_begin(traffic_class::demand, demand.state().get()));
  REQUIRE(demand_ops[0] == unit_source::lease);
  REQUIRE(demand_ops[1] == unit_source::lease);

  auto counts = ledger->counts();
  REQUIRE(counts.reservable_units() == 0);
  REQUIRE(counts.unleased_busy_units == 2);
  REQUIRE(counts.leased_busy_units == 2);

  // Nothing but metadata can reach the control pool.
  CHECK(ledger->try_begin(traffic_class::legacy, nullptr) == unit_source::none);
  CHECK(ledger->try_begin(traffic_class::demand, nullptr) == unit_source::none);
  CHECK(ledger->try_begin(traffic_class::spill, nullptr) == unit_source::none);
  CHECK_FALSE(ledger->try_acquire({traffic_class::demand, 1}));

  SECTION("a control call and an ordinary footer read each get a control unit")
  {
    // The context's own control call (HEAD, LIST): unleased metadata.
    auto const control_call = ledger->try_begin(traffic_class::metadata, nullptr);
    CHECK(control_call == unit_source::control);
    // An ordinary host read submitted as metadata (the footer, after a stash miss).
    auto const footer = ledger->try_begin(traffic_class::metadata, nullptr);
    CHECK(footer == unit_source::control);

    counts = ledger->counts();
    CHECK(counts.control_busy_units == 2);
    CHECK(counts.unleased_busy_units == 2);  // metadata did not displace or join legacy
    CHECK(counts.consistent());

    // A third metadata operation waits for metadata only: it starts the moment one finishes,
    // with scans still saturating everything else.
    CHECK(ledger->try_begin(traffic_class::metadata, nullptr) == unit_source::none);
    auto const before = ledger->execution_returned().generation();
    ledger->end(footer, nullptr);
    CHECK(ledger->execution_returned().generation() == before + 1);
    auto const third = ledger->try_begin(traffic_class::metadata, nullptr);
    CHECK(third == unit_source::control);
    ledger->end(third, nullptr);
    ledger->end(control_call, nullptr);
  }

  SECTION("a metadata lease is a ticket for the pool, not a reservation")
  {
    auto footer_lease = ledger->try_acquire({traffic_class::metadata, 1});
    REQUIRE(footer_lease);
    CHECK_FALSE(footer_lease.exclusive());
    CHECK(ledger->counts().reserved_units == 2);  // only demand's: the ticket reserved nothing

    // A ticket for more than the pool holds is refused.
    CHECK_FALSE(ledger->try_acquire({traffic_class::metadata, 3}));

    auto const footer = ledger->try_begin(traffic_class::metadata, footer_lease.state().get());
    CHECK(footer == unit_source::control);
    // Its holder's cap is one operation at a time.
    CHECK(ledger->try_begin(traffic_class::metadata, footer_lease.state().get()) ==
          unit_source::none);
    // The other control unit still serves unleased control calls.
    auto const control_call = ledger->try_begin(traffic_class::metadata, nullptr);
    CHECK(control_call == unit_source::control);

    ledger->end(footer, footer_lease.state().get());
    ledger->end(control_call, nullptr);
    CHECK(ledger->counts().control_busy_units == 0);
  }

  SECTION("metadata overflows into free general units and is accounted as unleased")
  {
    for (auto unit : legacy) {
      ledger->end(unit, nullptr);
    }
    legacy.clear();
    std::vector<unit_source> metadata;
    CHECK(start_unleased(*ledger, 10, metadata, traffic_class::metadata) == 4);
    CHECK(metadata[0] == unit_source::control);
    CHECK(metadata[1] == unit_source::control);
    CHECK(metadata[2] == unit_source::general);
    CHECK(metadata[3] == unit_source::general);
    counts = ledger->counts();
    CHECK(counts.control_busy_units == 2);
    CHECK(counts.unleased_busy_units == 2);
    // Overflow respects the protected units like any unleased work.
    CHECK(counts.unleased_busy_units <= counts.unleased_limit());
    for (auto unit : metadata) {
      ledger->end(unit, nullptr);
    }
  }

  for (auto unit : legacy) {
    ledger->end(unit, nullptr);
  }
  for (auto unit : demand_ops) {
    ledger->end(unit, demand.state().get());
  }
  demand.release();
  counts = ledger->counts();
  CHECK(counts.reserved_units == 0);
  CHECK(counts.unleased_busy_units == 0);
  CHECK(counts.control_busy_units == 0);
  CHECK(counts.leased_busy_units == 0);
}

TEST_CASE("protected units keep a lease grantable under any legacy backlog", "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(4, 0);
  CHECK(ledger->set_protected_units(1) == 1);

  // A legacy backlog that restarts a unit the moment one finishes never holds more than 3.
  std::vector<unit_source> legacy;
  CHECK(start_unleased(*ledger, 100, legacy) == 3);
  for (int round = 0; round < 8; ++round) {
    ledger->end(legacy.back(), nullptr);
    legacy.pop_back();
    CHECK(start_unleased(*ledger, 100, legacy) == 1);
    CHECK(ledger->counts().unleased_busy_units == 3);
  }
  auto lease = ledger->try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);
  CHECK(ledger->try_begin(traffic_class::demand, lease.state().get()) == unit_source::lease);
  ledger->end(unit_source::lease, lease.state().get());

  // Raising the protection does not interrupt running work; it stops new legacy work.
  CHECK(ledger->set_protected_units(3) == 3);
  CHECK(ledger->counts().unleased_busy_units == 3);
  ledger->end(legacy.back(), nullptr);
  legacy.pop_back();
  CHECK(start_unleased(*ledger, 100, legacy) == 0);
  CHECK(ledger->set_protected_units(100) == 4);  // clamped to the general units
  for (auto unit : legacy) {
    ledger->end(unit, nullptr);
  }
}

TEST_CASE("a released lease returns idle units at once and busy units as they finish",
          "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(3, 0);
  auto lease  = ledger->try_acquire({traffic_class::demand, 3});
  REQUIRE(lease);
  auto state      = lease.state();  // what an operation in flight holds
  auto const unit = ledger->try_begin(traffic_class::demand, state.get());
  REQUIRE(unit == unit_source::lease);

  auto const before = ledger->execution_returned().generation();
  lease.release();
  CHECK_FALSE(lease);
  auto counts = ledger->counts();
  CHECK(counts.reserved_units == 1);  // the busy unit is still accounted to the lease
  CHECK(counts.leased_busy_units == 1);
  CHECK(counts.reservable_units() == 2);
  CHECK(ledger->execution_returned().generation() == before + 1);

  // Work that was still queued under the released lease runs as unreserved work.
  auto const late = ledger->try_begin(traffic_class::demand, state.get());
  CHECK(late == unit_source::general);
  ledger->end(late, state.get());

  ledger->end(unit, state.get());
  counts = ledger->counts();
  CHECK(counts.reserved_units == 0);
  CHECK(counts.leased_busy_units == 0);
  CHECK(counts.reservable_units() == 3);
}

TEST_CASE("execution-return notifications cannot be lost", "[io_exec][ledger][notifier]")
{
  auto ledger = execution_ledger::create(1, 0);
  std::vector<unit_source> legacy;
  REQUIRE(start_unleased(*ledger, 1, legacy) == 1);

  // The waiter protocol: read the generation, try, and wait for the generation to move.
  auto const seen = ledger->execution_returned().generation();
  REQUIRE_FALSE(ledger->try_acquire({traffic_class::demand, 1}));

  std::atomic<int> calls{0};
  auto subscription =
    ledger->execution_returned().subscribe([&calls](std::uint64_t) { calls.fetch_add(1); });

  std::thread returner([&] { ledger->end(legacy.front(), nullptr); });
  REQUIRE(ledger->execution_returned().wait_for_change(seen, 5s));
  returner.join();
  CHECK(calls.load() == 1);
  auto lease = ledger->try_acquire({traffic_class::demand, 1});
  CHECK(lease);

  // A return that happened before the wait began is still seen: the generation already moved.
  CHECK(ledger->execution_returned().wait_for_change(seen, 0ms));

  // After the subscription is dropped no new call starts.
  subscription.reset();
  lease.release();
  CHECK(calls.load() == 1);
}

TEST_CASE("a closed ledger grants nothing further", "[io_exec][ledger]")
{
  auto ledger = execution_ledger::create(2, 1);
  auto lease  = ledger->try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);
  ledger->close();
  CHECK_FALSE(ledger->try_acquire({traffic_class::demand, 1}));
  CHECK_FALSE(ledger->try_acquire({traffic_class::metadata, 1}));
  CHECK_FALSE(lease.try_extend(1));
  lease.release();
  CHECK(ledger->counts().reserved_units == 0);
}
