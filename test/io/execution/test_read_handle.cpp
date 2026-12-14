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

#include <cucascade/io/execution/read_handle.hpp>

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
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_storage_pool;
using namespace std::chrono_literals;

object_generation const object_a{"s3://bucket/a.parquet", 1};

/// A registry of 1 MiB extents, a pool of 1 MiB blocks and a one-connection backend.
struct fixture {
  explicit fixture(std::size_t units = 1, std::size_t pool_blocks = 64)
    : backend(fake_backend::create({.units = units, .control_units = 0})),
      pool(std::make_shared<fake_storage_pool>(pool_blocks, MiB)),
      registry(read_registry::create(MiB))
  {
  }

  [[nodiscard]] backed_window window(std::size_t blocks)
  {
    auto spans = pool->checkout(blocks);
    REQUIRE(spans.size() == blocks);
    return backed_window{std::move(spans)};
  }

  [[nodiscard]] read_handle open(range wanted, object_generation const& object = object_a)
  {
    return read_handle{registry, object, std::span<range const>(&wanted, 1)};
  }

  std::size_t drive() { return backend->rx().progress(); }

  std::shared_ptr<fake_backend> backend;
  std::shared_ptr<fake_storage_pool> pool;
  std::shared_ptr<read_registry> registry;
};

/// Whether every pinned extent of @p handle holds the fake object's bytes.
bool pinned_bytes_ok(read_handle const& handle)
{
  for (auto const& extent : handle.pin()) {
    if (!holds_fake_bytes(extent.storage.data, extent.file.offset, extent.file.size)) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST_CASE("a handle registers ranges as extents and reports coverage per extent",
          "[io_exec][handle]")
{
  fixture f;
  auto handle   = f.open(range{MiB + 100, 3 * MiB});  // touches extents 1..4
  auto coverage = handle.observe();
  CHECK(coverage.extents == 4);
  CHECK(coverage.unstarted == 4);
  CHECK(coverage.total_bytes == 4 * MiB);
  CHECK_FALSE(coverage.complete());
  CHECK_FALSE(coverage.settled());
  CHECK(f.registry->tracked_extents() == 4);

  handle.add(range{10 * MiB, 1});   // one more range, one more extent
  handle.add(range{2 * MiB, MiB});  // already covered
  CHECK(handle.observe().extents == 5);

  // Attaching a handle proves nothing about readiness: nothing was claimed or read.
  CHECK(handle.pin().empty());
  CHECK(f.backend->issued().empty());

  handle.cancel();
  CHECK_FALSE(handle);
  CHECK(f.registry->tracked_extents() == 0);
}

TEST_CASE("demand before issue takes the claim; the late borrower backs out",
          "[io_exec][handle][promote]")
{
  fixture f;
  auto speculative = f.open(range{0, 8 * MiB});
  auto demand      = f.open(range{0, 8 * MiB});

  // Readahead claimed the split when it was published, but has not borrowed capacity yet.
  CHECK(speculative.claim(claim_kind::speculative) == 8);
  CHECK(speculative.observe().mine == 8);
  CHECK(demand.observe().queued == 8);
  CHECK(demand.observe().mine == 0);

  // Demand arrives first: it owns every unissued extent now.
  CHECK(demand.promote() == 8);
  CHECK(demand.observe().mine == 8);
  CHECK(speculative.observe().mine == 0);

  // The borrower finally gets its window: there is nothing left for it to issue.
  auto borrowed = f.window(8);
  auto lease    = f.backend->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease);
  CHECK(speculative.start(f.backend->rx(), {}, borrowed, nullptr, traffic_class::speculative) ==
        nullptr);
  CHECK(f.backend->queued() == 0);

  // Demand issues the eight adjacent extents as one 8 MiB read (the cache path fuses like the
  // fallback path does).
  auto window    = f.window(8);
  auto operation = demand.start(f.backend->rx(), lease, window);
  REQUIRE(operation != nullptr);
  CHECK(demand.observe().reading == 8);
  REQUIRE(f.backend->rx().run_until_complete(*operation, wait_bound));
  auto const issued = f.backend->issued();
  REQUIRE(issued.size() == 1);  // one producer per extent
  CHECK(issued[0].file.size == 8 * MiB);
  CHECK(issued[0].spans == 8);

  // Both subscribers see the same immutable storage; each takes its own pin.
  CHECK(demand.observe().complete());
  CHECK(speculative.observe().complete());
  auto const demand_pin = demand.pin();
  auto const spec_pin   = speculative.pin();
  REQUIRE(demand_pin.size() == 8);
  REQUIRE(spec_pin.size() == 8);
  for (std::size_t i = 0; i < 8; ++i) {
    CHECK(demand_pin[i].storage.data == spec_pin[i].storage.data);
  }
  CHECK(pinned_bytes_ok(demand));
}

TEST_CASE("demand during partial issue claims only what is not on a driver",
          "[io_exec][handle][promote]")
{
  fixture f(2);
  f.backend->hold_completions(true);
  auto speculative = f.open(range{0, 8 * MiB});
  auto demand      = f.open(range{0, 8 * MiB});
  REQUIRE(speculative.claim(claim_kind::speculative) == 8);

  // The borrower could back four of the eight extents and submitted them.
  auto spec_lease = f.backend->rx().try_acquire({traffic_class::speculative, 1});
  auto half       = f.window(4);
  auto spec_op    = speculative.start(f.backend->rx(), spec_lease, half);
  REQUIRE(spec_op != nullptr);
  (void)f.drive();
  REQUIRE(f.backend->in_flight() == 1);
  CHECK(speculative.observe().reading == 4);
  CHECK(speculative.observe().mine == 4);

  // Demand promotes: the four unissued extents become its own; the four being read keep their
  // driver and their producer.
  CHECK(demand.promote() == 4);
  auto views = demand.extents();
  for (std::size_t i = 0; i < 8; ++i) {
    INFO("extent " << i);
    CHECK(views[i].phase == (i < 4 ? extent_phase::reading : extent_phase::queued));
    CHECK(views[i].mine == (i >= 4));
  }
  CHECK(speculative.observe().mine == 0);

  auto demand_lease = f.backend->rx().try_acquire({traffic_class::demand, 1});
  auto rest         = f.window(4);
  auto demand_op    = demand.start(f.backend->rx(), demand_lease, rest);
  REQUIRE(demand_op != nullptr);
  (void)f.drive();
  REQUIRE(f.backend->in_flight() == 2);

  // Demand's own read lands first.  The handle is not settled: it joined the speculative read
  // for the other half, and waits for exactly that operation.
  std::atomic<int> settled{0};
  demand.on_settled([&] { settled.fetch_add(1); });
  f.backend->hold_traffic(traffic_class::demand, false);
  (void)f.drive();
  REQUIRE(demand_op->ready());
  CHECK(demand.observe().ready == 4);
  CHECK(demand.observe().reading == 4);
  CHECK(settled.load() == 0);
  CHECK_FALSE(demand.wait_for(0ms));

  f.backend->hold_completions(false);
  (void)f.drive();
  CHECK(settled.load() == 1);
  CHECK(demand.wait_for(0ms));
  CHECK(demand.observe().complete());
  CHECK(pinned_bytes_ok(demand));

  // Exactly eight extents were read, each once.
  auto const issued = f.backend->issued();
  REQUIRE(issued.size() == 2);
  CHECK(issued[0].file.offset == 0);
  CHECK(issued[0].file.size == 4 * MiB);
  CHECK(issued[1].file.offset == 4 * MiB);
  CHECK(issued[1].file.size == 4 * MiB);
}

TEST_CASE("an inline hit settles at once and needs no producer", "[io_exec][handle]")
{
  fixture f;
  auto first = f.open(range{0, 4 * MiB});
  REQUIRE(first.promote() == 4);
  auto window = f.window(4);
  auto op     = first.start(f.backend->rx(), {}, window);
  REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));

  // A second split wants a part of what is already there.
  auto second = f.open(range{MiB + 5, 2 * MiB});
  CHECK(second.observe().complete());
  CHECK(second.promote() == 0);  // nothing to issue
  bool ran = false;
  second.on_settled([&] { ran = true; });  // runs inline: state was ready before the call
  CHECK(ran);
  CHECK(second.wait_for(0ms));
  CHECK(second.pin().size() == 3);
  CHECK(pinned_bytes_ok(second));
  CHECK(f.backend->issued().size() == 1);
}

TEST_CASE("a handle never waits on extents it did not ask for", "[io_exec][handle]")
{
  fixture f(2);
  f.backend->hold_traffic(traffic_class::speculative, true);
  auto far  = f.open(range{16 * MiB, 4 * MiB});
  auto near = f.open(range{0, 2 * MiB});

  REQUIRE(far.claim(claim_kind::speculative) == 4);
  auto far_window = f.window(4);
  auto far_op     = far.start(f.backend->rx(), {}, far_window, nullptr, traffic_class::speculative);
  REQUIRE(near.promote() == 2);
  auto near_window = f.window(2);
  auto near_op     = near.start(f.backend->rx(), {}, near_window, nullptr, traffic_class::demand);
  (void)f.drive();

  // The speculative read of another part of the same file is still held; this handle is done.
  CHECK_FALSE(far_op->ready());
  CHECK(near.wait_for(0ms));
  CHECK(near.observe().complete());
  CHECK(far.observe().reading == 4);

  f.backend->hold_completions(false);
  (void)f.drive();
  CHECK(far.observe().complete());
}

TEST_CASE("cancelling one subscriber keeps the others and their extents",
          "[io_exec][handle][cancel]")
{
  fixture f;
  SECTION("the producer leaves before issuing: another subscriber takes the claim")
  {
    auto producer = f.open(range{0, 4 * MiB});
    auto consumer = f.open(range{2 * MiB, 4 * MiB});  // shares extents 2 and 3
    REQUIRE(producer.claim(claim_kind::speculative) == 4);
    CHECK(consumer.observe().queued == 2);

    producer.cancel();
    // Extents only the producer wanted are gone; the shared ones are unclaimed again.
    CHECK(f.registry->tracked_extents() == 4);
    auto const coverage = consumer.observe();
    CHECK(coverage.unstarted == 4);
    CHECK(consumer.promote() == 4);
    auto window = f.window(4);
    auto op     = consumer.start(f.backend->rx(), {}, window);
    REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));
    CHECK(consumer.observe().complete());
    CHECK(pinned_bytes_ok(consumer));
  }

  SECTION("the producer leaves while reading: the read drains and still serves the others")
  {
    f.backend->hold_completions(true);
    auto producer = f.open(range{0, 4 * MiB});
    auto consumer = f.open(range{2 * MiB, MiB});
    REQUIRE(producer.promote() == 4);
    auto window = f.window(4);
    auto op     = producer.start(f.backend->rx(), {}, window);
    (void)f.drive();
    REQUIRE(f.backend->in_flight() == 1);

    producer.cancel();
    window = backed_window{};  // the split is gone, with its window
    // The operation still holds the blocks it writes into: nothing went back to the pool.
    CHECK(f.pool->outstanding_blocks() == 4);
    CHECK(consumer.observe().reading == 1);

    f.backend->hold_completions(false);
    (void)f.drive();
    REQUIRE(op->ready());
    CHECK(consumer.observe().complete());
    CHECK(pinned_bytes_ok(consumer));
    // The three extents nobody else wanted were dropped when the read ended; one block stays,
    // held by the surviving subscriber's extent.
    CHECK(f.registry->tracked_extents() == 1);
    op.reset();
    CHECK(f.pool->outstanding_blocks() == 1);

    // A pin outlives the handle and the registry entry.
    auto pinned = consumer.pin();
    consumer.cancel();
    CHECK(f.registry->tracked_extents() == 0);
    CHECK(f.pool->outstanding_blocks() == 1);
    CHECK(holds_fake_bytes(pinned[0].storage.data, pinned[0].file.offset, pinned[0].file.size));
    pinned.clear();
    CHECK(f.pool->outstanding_blocks() == 0);
  }
}

TEST_CASE("a failed fill publishes nothing and is retried by demand only while attempts last",
          "[io_exec][handle][failure]")
{
  fixture f;
  auto handle = f.open(range{0, 4 * MiB});
  REQUIRE(handle.promote() == 4);
  f.backend->fail_next(1);
  auto window = f.window(4);
  auto op     = handle.start(f.backend->rx(), {}, window);
  REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));

  auto coverage = handle.observe();
  CHECK(coverage.failed == 4);
  CHECK(coverage.settled());
  CHECK_FALSE(coverage.complete());
  CHECK(handle.pin().empty());  // unwritten bytes are never published
  CHECK(handle.error() != nullptr);
  op.reset();
  CHECK(f.pool->outstanding_blocks() == 4);  // only the caller's window; the extents let go

  // Demand retries the missing extents, in the same window.
  CHECK(handle.promote() == 4);
  op = handle.start(f.backend->rx(), {}, window);
  REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));
  CHECK(handle.observe().complete());
  CHECK(handle.error() == nullptr);
  CHECK(pinned_bytes_ok(handle));

  // A second handle on other extents: two failures are final.
  auto other = f.open(range{32 * MiB, MiB});
  auto block = f.window(1);
  for (int attempt = 0; attempt < 2; ++attempt) {
    REQUIRE(other.promote() == 1);
    f.backend->fail_next(1);
    auto failing = other.start(f.backend->rx(), {}, block);
    REQUIRE(f.backend->rx().run_until_complete(*failing, wait_bound));
    CHECK(other.observe().failed == 1);
  }
  CHECK(other.promote() == 0);  // no attempts left: the error is terminal
  CHECK(other.error() != nullptr);
}

TEST_CASE("after every subscriber left, a new handle starts from nothing", "[io_exec][handle]")
{
  fixture f;
  {
    auto handle = f.open(range{0, 2 * MiB});
    REQUIRE(handle.promote() == 2);
    auto window = f.window(2);
    auto op     = handle.start(f.backend->rx(), {}, window);
    REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));
    CHECK(handle.observe().complete());
  }
  // The split is gone: its extents were reclaimed and its blocks went back.
  CHECK(f.registry->tracked_extents() == 0);
  CHECK(f.pool->outstanding_blocks() == 0);

  auto again = f.open(range{0, 2 * MiB});
  CHECK(again.observe().unstarted == 2);
  CHECK(again.promote() == 2);
  auto window = f.window(2);
  auto op     = again.start(f.backend->rx(), {}, window);
  REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));
  CHECK(again.observe().complete());
  CHECK(f.backend->issued().size() == 2);
}

TEST_CASE("generations of an object never share extents", "[io_exec][handle]")
{
  fixture f;
  auto old_generation = f.open(range{0, MiB}, object_generation{"s3://bucket/a.parquet", 1});
  auto new_generation = f.open(range{0, MiB}, object_generation{"s3://bucket/a.parquet", 2});
  REQUIRE(old_generation.promote() == 1);
  auto window = f.window(1);
  auto op     = old_generation.start(f.backend->rx(), {}, window);
  REQUIRE(f.backend->rx().run_until_complete(*op, wait_bound));
  CHECK(old_generation.observe().complete());
  CHECK(new_generation.observe().unstarted == 1);  // a stale object's bytes are not a hit
  CHECK(new_generation.pin().empty());
}

TEST_CASE("a waiter is woken by the producer's publication, not by polling", "[io_exec][handle]")
{
  fixture f;
  auto producer = f.open(range{0, 4 * MiB});
  auto consumer = f.open(range{0, 4 * MiB});
  REQUIRE(producer.promote() == 4);
  f.backend->hold_completions(true);
  auto window = f.window(4);
  auto op     = producer.start(f.backend->rx(), {}, window);
  (void)f.drive();

  std::atomic<bool> woke{false};
  std::thread waiter([&] {
    // Bounded: a missed wakeup fails the test instead of hanging it.
    woke.store(consumer.wait_for(wait_bound));
  });
  f.backend->hold_completions(false);
  auto const deadline = std::chrono::steady_clock::now() + wait_bound;
  while (!op->ready() && std::chrono::steady_clock::now() < deadline) {
    (void)f.drive();
  }
  waiter.join();
  CHECK(woke.load());
  CHECK(consumer.observe().complete());
}

TEST_CASE("extents are cut at the end of the object", "[io_exec][handle]")
{
  auto backend  = fake_backend::create({.units = 1, .control_units = 0, .object_size = MiB + 77});
  auto pool     = std::make_shared<fake_storage_pool>(8, MiB);
  auto registry = read_registry::create(MiB);
  range const wanted{0, 4 * MiB};
  read_handle handle{registry, object_a, std::span<range const>(&wanted, 1), MiB + 77};
  auto const coverage = handle.observe();
  CHECK(coverage.extents == 2);
  CHECK(coverage.total_bytes == MiB + 77);
  REQUIRE(handle.promote() == 2);
  backed_window window{pool->checkout(2)};
  auto op = handle.start(backend->rx(), {}, window);
  REQUIRE(backend->rx().run_until_complete(*op, wait_bound));
  CHECK(handle.observe().complete());
  CHECK(handle.observe().ready_bytes == MiB + 77);
  CHECK(backend->issued()[0].file.size == MiB + 77);
}
