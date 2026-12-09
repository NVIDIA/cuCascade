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

#include "utils/allocation_counter.hpp"
#include "utils/detached_task.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/host_reservation_ledger.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>

#include <rmm/error.hpp>

#include <catch2/catch_all.hpp>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

using cucascade::memory::host_reservation_ledger;
using cucascade::memory::notification_channel;
using cucascade::memory::pinned_host_pool_memory_resource;
using cucascade::memory::reserved_arena;
using cucascade::test::scoped_allocation_counter;

namespace {

constexpr std::size_t mib            = 1ull << 20;
constexpr std::size_t capacity       = 64 * mib;
constexpr std::size_t mem_limit      = 32 * mib;
constexpr std::size_t pool_alignment = pinned_host_pool_memory_resource::pool_alignment;

constexpr auto wait_timeout = std::chrono::seconds{10};

pinned_host_pool_memory_resource make_pool()
{
  return pinned_host_pool_memory_resource{0, capacity};
}

/** @brief An arena that no @c host_reservation_ledger made. */
struct foreign_arena final : reserved_arena {
  foreign_arena() : reserved_arena(0) {}
  bool grow_by(std::size_t) override { return false; }
  void shrink_to_fit() override {}
};

/** @brief Runs the wait on a detached thread and returns its status, or no value on timeout. */
std::optional<notification_channel::wait_status> wait_bounded(
  std::shared_ptr<notification_channel> const& channel,
  std::shared_ptr<notification_channel::scoped_waiter> waiter)
{
  auto result =
    cucascade::test::run_detached([waiter = std::move(waiter)] { return waiter->wait(); });
  if (!cucascade::test::becomes_ready(result)) {
    channel->shutdown();
    return std::nullopt;
  }
  return result.get();
}

/** @brief Checks that @p waiter stays blocked until @p wake runs, then observes @c NOTIFIED. */
template <typename Wake>
void expect_blocks_until_notified(std::shared_ptr<notification_channel> const& channel,
                                  std::shared_ptr<notification_channel::scoped_waiter> waiter,
                                  Wake&& wake)
{
  auto result =
    cucascade::test::run_detached([waiter = std::move(waiter)] { return waiter->wait(); });
  CHECK(cucascade::test::stays_blocked(result));
  wake();
  bool const ready = cucascade::test::becomes_ready(result);
  if (!ready) { channel->shutdown(); }
  REQUIRE(ready);
  CHECK(result.get() == notification_channel::wait_status::NOTIFIED);
}

}  // namespace

TEST_CASE("mem_limit must be between 1 and the pool's capacity", "[host_reservation_ledger]")
{
  auto pool = make_pool();
  CHECK_THROWS_AS(host_reservation_ledger(pool, 0), cucascade::logic_error);
  CHECK_THROWS_AS(host_reservation_ledger(pool, capacity + 1), cucascade::logic_error);
  CHECK_NOTHROW(host_reservation_ledger(pool, 1));
  CHECK_NOTHROW(host_reservation_ledger(pool, capacity));
}

TEST_CASE("A new ledger counts nothing", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_available_memory() == capacity);
}

TEST_CASE("reserve admits what fits and refuses what does not fit now", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};

  auto first = ledger.reserve(20 * mib);
  REQUIRE(first != nullptr);
  CHECK(static_cast<std::size_t>(first->size()) == 20 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 20 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 20 * mib);
  CHECK(ledger.get_active_reservation_count() == 1);

  // 13 MiB would bring the counter to 33 MiB, past the 32 MiB limit.
  CHECK(ledger.reserve(13 * mib) == nullptr);
  CHECK(ledger.get_active_reservation_count() == 1);

  auto second = ledger.reserve(12 * mib);
  REQUIRE(second != nullptr);
  CHECK(ledger.get_total_reserved_bytes() == 32 * mib);

  first.reset();
  CHECK(ledger.get_total_reserved_bytes() == 12 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 12 * mib);
  CHECK(ledger.get_active_reservation_count() == 1);
  CHECK(ledger.reserve(13 * mib) != nullptr);
}

TEST_CASE("reserve above mem_limit throws logic_error", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  CHECK_THROWS_AS(ledger.reserve(mem_limit + 1), cucascade::logic_error);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(ledger.reserve(mem_limit) != nullptr);
}

TEST_CASE("Zero bytes gives a size-0 arena that counts as active", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto full = ledger.reserve(mem_limit);
  REQUIRE(full != nullptr);

  auto empty = ledger.reserve(0);
  REQUIRE(empty != nullptr);
  CHECK(empty->size() == 0);
  CHECK(ledger.get_active_reservation_count() == 2);

  empty.reset();
  CHECK(ledger.get_active_reservation_count() == 1);
}

TEST_CASE("reserve_upto clamps to the room left and never returns null",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};

  auto first = ledger.reserve_upto(20 * mib);
  REQUIRE(first != nullptr);
  CHECK(static_cast<std::size_t>(first->size()) == 20 * mib);

  auto second = ledger.reserve_upto(20 * mib);
  REQUIRE(second != nullptr);
  CHECK(static_cast<std::size_t>(second->size()) == 12 * mib);

  auto third = ledger.reserve_upto(1 * mib);
  REQUIRE(third != nullptr);
  CHECK(third->size() == 0);

  // A request far above mem_limit is clamped rather than rejected.
  second.reset();
  auto fourth = ledger.reserve_upto(capacity * 4);
  REQUIRE(fourth != nullptr);
  CHECK(static_cast<std::size_t>(fourth->size()) == 12 * mib);
  CHECK(ledger.get_active_reservation_count() == 3);
  CHECK(ledger.get_total_allocated_bytes() == mem_limit);
}

TEST_CASE("reserve_upto is clamped to 0 when charges pass mem_limit", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  ledger.charge(40 * mib, nullptr);

  auto arena = ledger.reserve_upto(1 * mib);
  REQUIRE(arena != nullptr);
  CHECK(arena->size() == 0);
  CHECK(ledger.reserve(1 * mib) == nullptr);

  ledger.credit(40 * mib, nullptr);
}

TEST_CASE("Copies share one counter and arenas keep the ledger alive", "[host_reservation_ledger]")
{
  std::unique_ptr<reserved_arena> arena;
  {
    host_reservation_ledger ledger{make_pool(), mem_limit};
    host_reservation_ledger copy = ledger;
    arena                        = copy.reserve(10 * mib);
    REQUIRE(arena != nullptr);
    CHECK(ledger.get_total_reserved_bytes() == 10 * mib);
    ledger.charge(1 * mib, nullptr);
    CHECK(copy.get_total_allocated_bytes() == 11 * mib);
    copy.credit(1 * mib, nullptr);
  }
  // Both handles are gone; the arena still resizes and releases through the ledger it holds.
  CHECK(arena->grow_by(1 * mib));
  CHECK(static_cast<std::size_t>(arena->size()) == 11 * mib);
  arena->shrink_to_fit();
  CHECK(arena->size() == 0);
  arena.reset();
}

TEST_CASE("The per-arena notifier is posted when the arena is destroyed",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto channel = std::make_shared<notification_channel>();

  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto arena  = ledger.reserve(1 * mib, channel->get_notifier());
  REQUIRE(arena != nullptr);
  arena.reset();

  // The notifier posted and then released, so the channel reports one notification, then idles.
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
}

TEST_CASE("A refused reservation does not post its notifier", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto channel = std::make_shared<notification_channel>();

  auto full = ledger.reserve(mem_limit);
  REQUIRE(full != nullptr);
  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  CHECK(ledger.reserve(1 * mib, channel->get_notifier()) == nullptr);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
}

TEST_CASE("Charges outside a reservation count every byte", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};

  // Charges are bounded by capacity, not by mem_limit.
  ledger.charge(40 * mib, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 40 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_available_memory() == 24 * mib);

  // Exact bytes, no rounding.
  ledger.charge(3, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 40 * mib + 3);

  ledger.credit(40 * mib + 3, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("A charge past capacity throws and changes nothing", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(8 * mib);
  REQUIRE(arena != nullptr);
  ledger.charge(4 * mib, arena.get());
  ledger.charge(50 * mib, nullptr);
  REQUIRE(ledger.get_total_allocated_bytes() == 58 * mib);

  // 6 MiB are left. Under the arena 4 MiB fit inside the reservation and 7 MiB overflow it.
  constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
  CHECK_THROWS_AS(ledger.charge(11 * mib, arena.get()), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(max_bytes - 2 * mib, arena.get()), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(7 * mib, nullptr), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(capacity * 4, nullptr), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(max_bytes, nullptr), rmm::out_of_memory);
  CHECK(ledger.get_total_allocated_bytes() == 58 * mib);

  // The arena's own state is unchanged too: 4 MiB still fit inside it at no charge.
  ledger.charge(4 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 58 * mib);
  ledger.charge(6 * mib, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == capacity);

  ledger.credit(56 * mib, nullptr);
  ledger.credit(8 * mib, arena.get());
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Bytes inside a reservation are not charged again; overflow is",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);

  ledger.charge(6 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  ledger.charge(6 * mib, arena.get());  // 2 MiB past the reservation
  CHECK(ledger.get_total_allocated_bytes() == 12 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 10 * mib);

  // Credits mirror the charges: the overflow goes first, then the reservation's own bytes.
  ledger.credit(3 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  ledger.credit(9 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);

  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

TEST_CASE("Growing a reservation over bytes charged past it does not charge them again",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(2 * mib);
  REQUIRE(arena != nullptr);

  // Two MiB inside the reservation and two past it, already charged.
  ledger.charge(4 * mib, arena.get());
  REQUIRE(ledger.get_total_allocated_bytes() == 4 * mib);

  // The grown reservation covers exactly the bytes in use: nothing new is charged.
  REQUIRE(arena->grow_by(2 * mib));
  REQUIRE(static_cast<std::size_t>(arena->size()) == 4 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 4 * mib);

  ledger.credit(4 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);  // the reservation stays counted

  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_available_memory() == capacity);
}

TEST_CASE("Growing a reservation partly over bytes charged past it charges only the rest",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(2 * mib);
  REQUIRE(arena != nullptr);

  // One MiB past the reservation; growing by two covers it and reserves one new MiB.
  ledger.charge(3 * mib, arena.get());
  REQUIRE(ledger.get_total_allocated_bytes() == 3 * mib);
  REQUIRE(arena->grow_by(2 * mib));
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);

  ledger.credit(3 * mib, arena.get());
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("grow_by is refused past mem_limit and changes nothing", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(30 * mib);
  REQUIRE(arena != nullptr);

  constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
  CHECK_FALSE(arena->grow_by(3 * mib));
  CHECK_FALSE(arena->grow_by(capacity * 4));
  CHECK_FALSE(arena->grow_by(max_bytes));
  CHECK_FALSE(arena->grow_by(max_bytes - 10 * mib));
  CHECK(static_cast<std::size_t>(arena->size()) == 30 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 30 * mib);

  CHECK(arena->grow_by(2 * mib));
  CHECK(ledger.get_total_reserved_bytes() == mem_limit);
}

TEST_CASE("grow_by is refused when charges push the counter past mem_limit",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(20 * mib);
  REQUIRE(arena != nullptr);

  // Charges are bounded by capacity, raising the counter above mem_limit.
  ledger.charge(40 * mib, arena.get());
  REQUIRE(ledger.get_total_allocated_bytes() == 40 * mib);

  // Even though the overflow bytes are already charged, growing the reservation while the counter
  // exceeds mem_limit (or past mem_limit itself) is refused.
  CHECK_FALSE(arena->grow_by(20 * mib));
  CHECK_FALSE(arena->grow_by(1 * mib));
  CHECK(arena->grow_by(0));
  CHECK(static_cast<std::size_t>(arena->size()) == 20 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 20 * mib);

  ledger.credit(40 * mib, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 20 * mib);
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("shrink_to_fit shrinks the reservation to the bytes charged under it",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);
  ledger.charge(3 * mib, arena.get());

  arena->shrink_to_fit();
  CHECK(static_cast<std::size_t>(arena->size()) == 3 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 3 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 3 * mib);

  // Past the reservation, shrinking does nothing.
  ledger.charge(2 * mib, arena.get());
  arena->shrink_to_fit();
  CHECK(static_cast<std::size_t>(arena->size()) == 3 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 5 * mib);

  ledger.credit(5 * mib, arena.get());
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Releasing a reservation in use credits only its unused part",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);
  ledger.charge(4 * mib, arena.get());

  arena.reset();
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);

  // With the arena gone, its bytes come back without it.
  ledger.credit(4 * mib, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Releasing a reservation with bytes past it keeps them all counted",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(2 * mib);
  REQUIRE(arena != nullptr);
  ledger.charge(5 * mib, arena.get());
  REQUIRE(ledger.get_total_allocated_bytes() == 5 * mib);

  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 5 * mib);
  ledger.credit(5 * mib, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("charge rejects arenas from elsewhere", "[host_reservation_ledger]")
{
  auto pool = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  host_reservation_ledger other{pool, mem_limit};
  auto other_arena = other.reserve(1 * mib);
  REQUIRE(other_arena != nullptr);
  foreign_arena foreign;

  CHECK_THROWS_AS(ledger.charge(1 * mib, other_arena.get()), cucascade::logic_error);
  CHECK_THROWS_AS(ledger.charge(1 * mib, &foreign), cucascade::logic_error);
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(other.get_total_allocated_bytes() == 1 * mib);
}

TEST_CASE("Available memory drops when a contiguous pool allocation is made",
          "[host_reservation_ledger]")
{
  auto pool = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  ledger.charge(4 * mib, nullptr);
  REQUIRE(ledger.get_available_memory() == 60 * mib);

  // The contiguous allocation is not counted, but available memory sees the pool's use.
  void* contiguous = pool.allocate_sync(16 * mib, pool_alignment);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);
  CHECK(ledger.get_available_memory() <= 48 * mib);

  pool.deallocate_sync(contiguous, 16 * mib, pool_alignment);
  CHECK(ledger.get_available_memory() == 60 * mib);
  ledger.credit(4 * mib, nullptr);
}

TEST_CASE("The channel is posted after every credit and idles when the ledger is empty",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);

  // With nothing reserved or charged, no notifier is active on the channel.
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);

  ledger.charge(1 * mib, nullptr);
  ledger.credit(1 * mib, nullptr);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);

  auto arena = ledger.reserve(4 * mib);
  REQUIRE(arena != nullptr);
  ledger.charge(2 * mib, arena.get());

  // shrink_to_fit posts when it releases unused bytes, and stays silent when nothing is freed.
  expect_blocks_until_notified(channel,
                               std::make_shared<notification_channel::scoped_waiter>(*channel),
                               [&] { arena->shrink_to_fit(); });
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);

  auto noop_shrink_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  arena->shrink_to_fit();
  expect_blocks_until_notified(
    channel, std::move(noop_shrink_waiter), [&] { ledger.credit(2 * mib, arena.get()); });
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);

  arena.reset();
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
}

TEST_CASE("A receiver woken by a credit can call back into the ledger", "[host_reservation_ledger]")
{
  bool const shrink_instead_of_release = GENERATE(false, true);
  auto channel                         = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  auto full = ledger.reserve(mem_limit);
  REQUIRE(full != nullptr);

  // The receiver waits for room, then reserves it from inside its wake-up.
  auto waiter   = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto receiver = cucascade::test::run_detached([waiter, ledger]() mutable {
    while (waiter->wait() == notification_channel::wait_status::NOTIFIED) {
      if (auto arena = ledger.reserve(1 * mib); arena != nullptr) { return true; }
    }
    return false;
  });

  if (shrink_instead_of_release) {
    full->shrink_to_fit();
  } else {
    full.reset();
  }
  bool const finished = cucascade::test::becomes_ready(receiver);
  if (!finished) { channel->shutdown(); }
  REQUIRE(finished);
  CHECK(receiver.get());
  full.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("credit, shrink_to_fit, arena destruction and refused reserve do not allocate",
          "[host_reservation_ledger]")
{
  auto ledger_channel  = std::make_shared<notification_channel>();
  auto release_channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, ledger_channel};

  auto arena = ledger.reserve(8 * mib, release_channel->get_notifier());
  REQUIRE(arena != nullptr);
  ledger.charge(4 * mib, arena.get());
  ledger.charge(2 * mib, nullptr);
  auto rest = ledger.reserve(22 * mib);
  REQUIRE(rest != nullptr);

  std::size_t allocations = 0;
  std::unique_ptr<reserved_arena> refused;
  {
    scoped_allocation_counter counter;
    refused = ledger.reserve(3 * mib);
    arena->shrink_to_fit();
    arena->shrink_to_fit();  // no-op path
    ledger.credit(2 * mib, arena.get());
    arena.reset();
    ledger.credit(2 * mib, nullptr);
    ledger.credit(2 * mib, nullptr);
    rest.reset();
    allocations = counter.count();
  }

  CHECK(refused == nullptr);
  CHECK(allocations == 0);
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

TEST_CASE("A failed allocation in reserve or reserve_upto leaves the ledger unchanged",
          "[host_reservation_ledger]")
{
  bool const exact        = GENERATE(true, false);
  bool const has_existing = GENERATE(false, true);
  auto ledger_channel     = std::make_shared<notification_channel>();
  auto release_channel    = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, ledger_channel};

  std::unique_ptr<reserved_arena> anchor;
  if (has_existing) {
    anchor = ledger.reserve(2 * mib);
    REQUIRE(anchor != nullptr);
  }
  std::size_t const base_bytes = has_existing ? 2 * mib : 0;
  std::size_t const base_count = has_existing ? 1 : 0;

  std::unique_ptr<reserved_arena> arena;
  std::size_t faults = 0;
  for (std::size_t n = 1;; ++n) {
    auto notifier       = release_channel->get_notifier();
    auto ledger_waiter  = std::make_shared<notification_channel::scoped_waiter>(*ledger_channel);
    auto release_waiter = std::make_shared<notification_channel::scoped_waiter>(*release_channel);

    bool injected    = false;
    std::size_t made = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        arena = exact ? ledger.reserve(4 * mib, std::move(notifier))
                      : ledger.reserve_upto(4 * mib, std::move(notifier));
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
    CHECK(ledger.get_total_allocated_bytes() == base_bytes);
    CHECK(ledger.get_total_reserved_bytes() == base_bytes);
    CHECK(ledger.get_active_reservation_count() == base_count);
    CHECK(wait_bounded(release_channel, release_waiter) == notification_channel::wait_status::IDLE);

    if (has_existing) {
      // Wake the detached waiter cleanly without shutting down the channel by crediting 0 bytes.
      expect_blocks_until_notified(
        ledger_channel, ledger_waiter, [&] { ledger.credit(0, nullptr); });
    } else {
      CHECK(wait_bounded(ledger_channel, ledger_waiter) == notification_channel::wait_status::IDLE);
    }
  }
  CHECK(faults >= 1);
  REQUIRE(arena != nullptr);
  CHECK(static_cast<std::size_t>(arena->size()) == 4 * mib);
  CHECK(ledger.get_total_allocated_bytes() == base_bytes + 4 * mib);
  CHECK(ledger.get_active_reservation_count() == base_count + 1);
}

TEST_CASE("Concurrent reserve, charge and credit leave the counter at 0",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  constexpr int n_threads    = 8;
  constexpr int n_iterations = 2000;
  auto const deadline        = std::chrono::steady_clock::now() + wait_timeout;

  std::vector<std::future<void>> workers;
  workers.reserve(n_threads);
  for (int t = 0; t < n_threads; ++t) {
    workers.push_back(std::async(std::launch::async, [&, t] {
      for (int i = 0; i < n_iterations; ++i) {
        if (std::chrono::steady_clock::now() > deadline) {
          throw std::runtime_error{"the worker did not finish in time"};
        }
        std::size_t const bytes = static_cast<std::size_t>((t + i) % 3 + 1) * mib;
        auto arena              = (i % 2 == 0) ? ledger.reserve(bytes) : ledger.reserve_upto(bytes);
        ledger.charge(bytes / 2, arena.get());
        ledger.charge(bytes, arena.get());  // past the reservation when the arena is short
        ledger.charge(mib, nullptr);
        if (arena != nullptr && i % 3 == 0) { arena->grow_by(mib); }
        if (arena != nullptr && i % 5 == 0) { arena->shrink_to_fit(); }
        ledger.credit(mib, nullptr);
        ledger.credit(bytes / 2, arena.get());
        if (i % 4 == 0) {
          // Release the reservation first; the rest is credited without it.
          arena.reset();
          ledger.credit(bytes, nullptr);
        } else {
          ledger.credit(bytes, arena.get());
        }
      }
    }));
  }
  // A worker stuck on the ledger's mutex can never be joined, so stop the process rather than hang.
  for (auto& worker : workers) {
    if (worker.wait_until(deadline + wait_timeout) != std::future_status::ready) {
      std::fputs("host_reservation_ledger concurrency test: a worker is stuck\n", stderr);
      std::_Exit(EXIT_FAILURE);
    }
  }
  for (auto& worker : workers) {
    CHECK_NOTHROW(worker.get());
  }

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}
