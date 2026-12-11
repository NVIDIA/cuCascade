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

#include <cucascade/memory/host_reservation_ledger.hpp>

// Verify host_reservation_ledger.hpp is self-contained for constructing a ledger and destroying
// the std::unique_ptr<reserved_arena> returned by reserve() and reserve_upto().
namespace {
[[maybe_unused]] void verify_ledger_header_self_contained(
  cucascade::memory::pinned_host_pool_memory_resource const& pool)
{
  cucascade::memory::host_reservation_ledger ledger{pool, 4096};
  auto exact = ledger.reserve(1);
  auto upto  = ledger.reserve_upto(1);
  (void)exact;
  (void)upto;
}
}  // namespace

#include "utils/allocation_counter.hpp"
#include "utils/cuda_device_utils.hpp"
#include "utils/detached_task.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>
#include <cucascade/memory/pinned_host_slab_resource.hpp>
#include <cucascade/utils/cleanup_utils.hpp>

#include <rmm/error.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

using cucascade::memory::host_reservation_ledger;
using cucascade::memory::notification_channel;
using cucascade::memory::pinned_host_pool_memory_resource;
using cucascade::memory::pinned_host_slab_options;
using cucascade::memory::pinned_host_slab_resource;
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

/**
 * @brief Blocks on @p waiter on a detached thread until woken, then reserves @p bytes on @p ledger
 * and allocates @p bytes from @p slab under that reservation.
 */
[[nodiscard]] std::future<bool> wait_to_reserve_and_allocate(
  std::shared_ptr<notification_channel::scoped_waiter> waiter,
  host_reservation_ledger ledger,
  pinned_host_slab_resource slab,
  std::size_t bytes)
{
  auto const expected_blocks = bytes / slab.block_size();
  return cucascade::test::run_detached([waiter = std::move(waiter),
                                        ledger = std::move(ledger),
                                        slab   = std::move(slab),
                                        bytes,
                                        expected_blocks]() mutable {
    while (waiter->wait() == notification_channel::wait_status::NOTIFIED) {
      if (auto reserved = ledger.reserve(bytes); reserved != nullptr) {
        auto claimed = slab.allocate_blocks(bytes, reserved.get());
        return claimed.size() == expected_blocks;
      }
    }
    return false;
  });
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

  auto aborted = std::make_shared<std::atomic<bool>>(false);
  std::vector<std::future<void>> workers;
  workers.reserve(n_threads);
  auto const await_workers = cucascade::utils::on_scope_exit([&]() noexcept {
    aborted->store(true, std::memory_order_release);
    cucascade::test::await_detached_workers(
      std::span{workers},
      deadline + wait_timeout,
      "host_reservation_ledger concurrency test: a worker is stuck\n");
  });

  for (int t = 0; t < n_threads; ++t) {
    workers.push_back(cucascade::test::run_detached([ledger, aborted, deadline, t]() mutable {
      for (int i = 0; i < n_iterations; ++i) {
        if (aborted->load(std::memory_order_acquire)) { return; }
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
  cucascade::test::await_detached_workers(
    std::span{workers},
    deadline + wait_timeout,
    "host_reservation_ledger concurrency test: a worker is stuck\n");
  for (auto& worker : workers) {
    CHECK_NOTHROW(worker.get());
  }

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

TEST_CASE("Slab construction validates ledger pool match and ledger-less slabs do no accounting",
          "[host_reservation_ledger]")
{
  auto pool_a      = make_pool();
  auto pool_a_copy = pool_a;
  auto pool_b      = make_pool();
  auto ledger_a    = host_reservation_ledger{pool_a, mem_limit};
  auto ledger_b    = host_reservation_ledger{pool_b, mem_limit};

  CHECK_NOTHROW(
    pinned_host_slab_resource{pool_a_copy, 4096, pinned_host_slab_options{.ledger = ledger_a}});
  CHECK_THROWS_AS(
    (pinned_host_slab_resource{pool_a, 4096, pinned_host_slab_options{.ledger = ledger_b}}),
    cucascade::logic_error);

  // Validation rejects a wrong-pool ledger before touching any CUDA context.
  struct contextless_probe_result {
    bool wrong_pool_threw{false};
    bool stayed_null_ctx{false};
  };
  auto contextless_probe = cucascade::test::run_detached([pool_a, ledger_b] {
    if (cucascade::test::current_cuda_context() != nullptr) {
      throw std::runtime_error{"fresh thread unexpectedly started with a CUDA context"};
    }
    contextless_probe_result out{};
    try {
      (void)pinned_host_slab_resource{pool_a, 4096, {.ledger = ledger_b}};
    } catch (cucascade::logic_error const&) {
      out.wrong_pool_threw = true;
    }
    out.stayed_null_ctx = (cucascade::test::current_cuda_context() == nullptr);
    return out;
  });
  REQUIRE(cucascade::test::becomes_ready(contextless_probe));
  auto const probe_result = contextless_probe.get();
  CHECK(probe_result.wrong_pool_threw);
  CHECK(probe_result.stayed_null_ctx);

  pinned_host_slab_resource unwired{pool_a, 4096, {.blocks_per_chunk = 4}};
  auto alloc = unwired.allocate_blocks(2 * 4096);
  CHECK(alloc.size() == 2);
  CHECK(ledger_a.get_total_allocated_bytes() == 0);
}

TEST_CASE("Slab allocate_blocks rounds to whole blocks and charges reserved and unreserved bytes",
          "[host_reservation_ledger]")
{
  constexpr std::size_t block_size = 4096;
  auto pool                        = make_pool();
  auto channel                     = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{pool, mem_limit, channel};
  pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 8, .ledger = ledger}};

  // Zero bytes under an arena or without one charges nothing, does not allocate, and stays IDLE.
  auto arena = ledger.reserve(3 * block_size);
  REQUIRE(arena != nullptr);
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    auto empty_unreserved = slab.allocate_blocks(0);
    auto empty_reserved   = slab.allocate_blocks(0, arena.get());
    CHECK(empty_unreserved.empty());
    CHECK(empty_reserved.empty());
    CHECK(counter.count() == 0);
  }
  CHECK(ledger.get_total_allocated_bytes() == 3 * block_size);

  // Unreserved allocation rounds 4097 up to 2 blocks (8192 bytes) and charges every rounded byte.
  {
    auto unreserved = slab.allocate_blocks(block_size + 1);
    CHECK(unreserved.size() == 2);
    CHECK(ledger.get_total_allocated_bytes() == 5 * block_size);
  }
  CHECK(ledger.get_total_allocated_bytes() == 3 * block_size);

  // Reserved allocation: 2 blocks (rounded from 4097) fit inside the 3-block reservation (0 extra);
  // a second allocation of 3 blocks overflows by 2 blocks and charges only the 2-block overflow.
  auto inside = slab.allocate_blocks(block_size + 1, arena.get());
  CHECK(inside.size() == 2);
  CHECK(ledger.get_total_allocated_bytes() == 3 * block_size);

  auto overflow = slab.allocate_blocks(2 * block_size + 1, arena.get());
  CHECK(overflow.size() == 3);
  CHECK(ledger.get_total_allocated_bytes() == 5 * block_size);

  // Move-assigning over a non-empty allocation returns and credits its blocks first.
  overflow = slab.allocate_blocks(block_size, nullptr);
  CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

  inside   = {};
  overflow = {};
  CHECK(ledger.get_total_allocated_bytes() == 3 * block_size);

  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Slab allocate_blocks rejects wrong-wiring arenas with logic_error",
          "[host_reservation_ledger]")
{
  auto pool   = make_pool();
  auto ledger = host_reservation_ledger{pool, mem_limit};
  auto other  = host_reservation_ledger{pool, mem_limit};
  pinned_host_slab_resource wired{pool, 4096, {.blocks_per_chunk = 4, .ledger = ledger}};
  pinned_host_slab_resource unwired{pool, 4096, {.blocks_per_chunk = 4}};

  auto own_arena   = ledger.reserve(4096);
  auto other_arena = other.reserve(4096);
  REQUIRE(own_arena != nullptr);
  REQUIRE(other_arena != nullptr);
  foreign_arena foreign;

  constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
  for (std::size_t bytes : {std::size_t{0}, std::size_t{4096}, max_bytes}) {
    INFO("bytes = " << bytes);
    CHECK_THROWS_AS((void)unwired.allocate_blocks(bytes, own_arena.get()), cucascade::logic_error);
    CHECK_THROWS_AS((void)unwired.allocate_blocks(bytes, &foreign), cucascade::logic_error);
    CHECK_THROWS_AS((void)wired.allocate_blocks(bytes, other_arena.get()), cucascade::logic_error);
    CHECK_THROWS_AS((void)wired.allocate_blocks(bytes, &foreign), cucascade::logic_error);
  }

  CHECK(wired.allocated_blocks() == 0);
  CHECK(unwired.allocated_blocks() == 0);
  CHECK(ledger.get_total_allocated_bytes() == 4096);
  CHECK(other.get_total_allocated_bytes() == 4096);
}

TEST_CASE("Slab allocations outlive their reservation and keep slab, ledger and pool alive",
          "[host_reservation_ledger]")
{
  constexpr std::size_t block_size = 4096;

  SECTION(
    "releasing a reservation with blocks out credits only unused bytes; owner return credits the "
    "rest")
  {
    bool const overflow = GENERATE(false, true);
    auto pool           = make_pool();
    host_reservation_ledger ledger{pool, mem_limit};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 8, .ledger = ledger}};

    auto arena = ledger.reserve(4 * block_size);
    REQUIRE(arena != nullptr);

    std::size_t const alloc_blocks = overflow ? 6 : 3;
    auto first                     = slab.allocate_blocks(2 * block_size, arena.get());
    auto second = slab.allocate_blocks((alloc_blocks - 2) * block_size, arena.get());
    CHECK(ledger.get_total_allocated_bytes() ==
          std::max<std::size_t>(4, alloc_blocks) * block_size);

    // Release the reservation while both allocations are still out, then create a fresh arena to
    // ensure no raw-pointer ABA confusion affects the surviving shared allocation state.
    arena.reset();
    CHECK(ledger.get_total_reserved_bytes() == 0);
    CHECK(ledger.get_active_reservation_count() == 0);
    CHECK(ledger.get_total_allocated_bytes() == alloc_blocks * block_size);

    auto fresh_arena = ledger.reserve(2 * block_size);
    REQUIRE(fresh_arena != nullptr);
    CHECK(ledger.get_total_allocated_bytes() == (alloc_blocks + 2) * block_size);

    first = {};
    CHECK(ledger.get_total_allocated_bytes() == (alloc_blocks - 2 + 2) * block_size);
    second = {};
    CHECK(ledger.get_total_allocated_bytes() == 2 * block_size);

    fresh_arena.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
    CHECK(slab.allocated_blocks() == 0);
  }

  SECTION("an allocation alone keeps slab, ledger, arena state and pool alive until destroyed")
  {
    pinned_host_slab_resource::allocation lone_owner;
    {
      auto pool   = make_pool();
      auto ledger = host_reservation_ledger{pool, mem_limit};
      pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};
      auto arena = ledger.reserve(2 * block_size);
      REQUIRE(arena != nullptr);
      lone_owner = slab.allocate_blocks(block_size, arena.get());
      arena.reset();
    }
    REQUIRE(lone_owner.size() == 1);
    lone_owner[0][0] = std::byte{0x5A};
    CHECK(lone_owner[0][0] == std::byte{0x5A});
    lone_owner = {};
  }
}

TEST_CASE("return_blocks credits live or released reservations without allocating",
          "[host_reservation_ledger]")
{
  constexpr std::size_t block_size = 4096;

  SECTION("detached blocks returned under a live arena or with nullptr after arena release")
  {
    bool const owned_returns_first = GENERATE(true, false);
    auto pool                      = make_pool();
    host_reservation_ledger ledger{pool, mem_limit};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};

    auto arena = ledger.reserve(4 * block_size);
    REQUIRE(arena != nullptr);

    // Allocate 6 blocks across 2 chunks (2 blocks past the 4-block reservation): keep 2 owned and
    // detach 4 so both return paths interact on the same reservation.
    auto owned                  = slab.allocate_blocks(2 * block_size, arena.get());
    auto to_detach              = slab.allocate_blocks(4 * block_size, arena.get());
    auto detached               = to_detach.release_blocks();
    std::size_t next_unreturned = 0;
    auto const return_remaining = cucascade::utils::on_scope_exit([&]() noexcept {
      if (next_unreturned < detached.size()) {
        slab.return_blocks(
          std::span{detached.data() + next_unreturned, detached.size() - next_unreturned},
          arena.get());
      }
    });
    REQUIRE(detached.size() == 4);
    CHECK(to_detach.empty());
    CHECK(ledger.get_total_allocated_bytes() == 6 * block_size);

    // Return 1 detached block while the arena is still alive -> lowers overflow from 2 to 1 block.
    slab.return_blocks(std::span{detached.data(), 1}, arena.get());
    next_unreturned = 1;
    CHECK(ledger.get_total_allocated_bytes() == 5 * block_size);

    // Return 2 more detached blocks while the arena is still alive -> drops inside the 4-block
    // reservation, so counted bytes clamp at the 4-block reservation size.
    slab.return_blocks(std::span{detached.data() + 1, 2}, arena.get());
    next_unreturned = 3;
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    // Destroy to_detach (empty after release_blocks): must not double-credit anything.
    to_detach = {};
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    // Release the arena with 2 owned blocks + 1 detached block (3 blocks total) still out.
    arena.reset();
    CHECK(ledger.get_total_reserved_bytes() == 0);
    CHECK(ledger.get_total_allocated_bytes() == 3 * block_size);

    if (owned_returns_first) {
      owned = {};
      CHECK(ledger.get_total_allocated_bytes() == block_size);
      slab.return_blocks(std::span{detached.data() + 3, 1}, nullptr);
      next_unreturned = 4;
    } else {
      slab.return_blocks(std::span{detached.data() + 3, 1}, nullptr);
      next_unreturned = 4;
      CHECK(ledger.get_total_allocated_bytes() == 2 * block_size);
      owned = {};
    }
    CHECK(ledger.get_total_allocated_bytes() == 0);
    CHECK(slab.allocated_blocks() == 0);
  }

#ifdef NDEBUG
  SECTION("in release builds, a wrong-ledger or foreign arena in return_blocks credits all bytes")
  {
    auto pool   = make_pool();
    auto ledger = host_reservation_ledger{pool, mem_limit};
    auto other  = host_reservation_ledger{pool, mem_limit};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};

    auto other_arena = other.reserve(2 * block_size);
    REQUIRE(other_arena != nullptr);
    foreign_arena foreign;

    auto batch   = slab.allocate_blocks(2 * block_size);
    auto handles = batch.release_blocks();
    REQUIRE(handles.size() == 2);
    CHECK(ledger.get_total_allocated_bytes() == 2 * block_size);

    slab.return_blocks(std::span{handles.data(), 1}, other_arena.get());
    CHECK(ledger.get_total_allocated_bytes() == block_size);

    slab.return_blocks(std::span{handles.data() + 1, 1}, &foreign);
    CHECK(ledger.get_total_allocated_bytes() == 0);
    CHECK(other.get_total_allocated_bytes() == 2 * block_size);
  }
#endif

  SECTION("return_blocks, release_blocks, owner move/dtor and slab teardown make zero allocations")
  {
    auto channel = std::make_shared<notification_channel>();
    auto pool    = make_pool();
    host_reservation_ledger ledger{pool, mem_limit, channel};
    std::optional<pinned_host_slab_resource> slab{
      std::in_place,
      pool,
      block_size,
      pinned_host_slab_options{.blocks_per_chunk = 4, .ledger = ledger}};

    auto arena = ledger.reserve(2 * block_size);
    REQUIRE(arena != nullptr);

    std::optional<pinned_host_slab_resource::allocation> owned_a{
      slab->allocate_blocks(block_size, arena.get())};
    std::optional<pinned_host_slab_resource::allocation> owned_b{
      slab->allocate_blocks(block_size, nullptr)};
    std::optional<pinned_host_slab_resource::allocation> to_detach{
      slab->allocate_blocks(2 * block_size, arena.get())};
    std::vector<pinned_host_slab_resource::block_handle> handles;

    std::size_t alloc_count = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_from(1);

      handles = to_detach->release_blocks();
      slab->return_blocks(std::span{handles.data(), 1}, arena.get());
      slab->return_blocks(std::span<pinned_host_slab_resource::block_handle const>{}, arena.get());
      arena->shrink_to_fit();
      arena.reset();
      slab->return_blocks(std::span{handles.data() + 1, 1}, nullptr);

      auto moved_ctor = std::move(*owned_a);
      *owned_b        = std::move(moved_ctor);
      owned_b.reset();
      owned_a.reset();
      to_detach.reset();
      slab.reset();

      alloc_count = counter.count();
    }

    CHECK(alloc_count == 0);
    CHECK(ledger.get_total_allocated_bytes() == 0);
    CHECK(ledger.get_total_reserved_bytes() == 0);
    CHECK(ledger.get_active_reservation_count() == 0);
  }
}

TEST_CASE(
  "Slab charges past capacity throw out_of_memory and mid-growth failures roll back cleanly",
  "[host_reservation_ledger]")
{
  SECTION("charges may pass mem_limit up to capacity, and exceeding capacity throws before growing")
  {
    constexpr std::size_t small_cap  = 64 * 4096;  // 256 KiB
    constexpr std::size_t small_lim  = 16 * 4096;  // 64 KiB
    constexpr std::size_t block_size = 4096;
    pinned_host_pool_memory_resource pool{0, small_cap};
    host_reservation_ledger ledger{pool, small_lim};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 8, .ledger = ledger}};

    auto arena = ledger.reserve(8 * block_size);
    REQUIRE(arena != nullptr);

    // Pre-charge 52 blocks on the ledger directly so 60 of 64 blocks of capacity are counted
    // (well past small_lim = 16 blocks), while the slab still has 0 chunks grown.
    ledger.charge(52 * block_size, nullptr);
    REQUIRE(ledger.get_total_allocated_bytes() == 60 * block_size);
    REQUIRE(slab.total_blocks() == 0);

    // Under the 8-block arena, 13 blocks overflow by 5 > 4 remaining blocks of capacity -> throws
    // rmm::out_of_memory before growing any chunk in the slab or pool.
    CHECK_THROWS_AS((void)slab.allocate_blocks(13 * block_size, arena.get()), rmm::out_of_memory);
    CHECK_THROWS_AS((void)slab.allocate_blocks(5 * block_size, nullptr), rmm::out_of_memory);
    CHECK(slab.total_blocks() == 0);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);
    CHECK(pool.allocated_bytes() == 0);
    CHECK(ledger.get_total_allocated_bytes() == 60 * block_size);

    // The arena's own state is unchanged: 8 blocks inside it + 4 overflow blocks fit in capacity.
    auto fits = slab.allocate_blocks(12 * block_size, arena.get());
    CHECK(fits.size() == 12);
    CHECK(ledger.get_total_allocated_bytes() == small_cap);

    fits = {};
    CHECK(ledger.get_total_allocated_bytes() == 60 * block_size);
    ledger.credit(52 * block_size, nullptr);
    arena.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
  }

  SECTION("physical pool OOM after ledger charge credits the counter back and notifies")
  {
    bool const use_arena             = GENERATE(false, true);
    bool const has_existing          = GENERATE(false, true);
    constexpr std::size_t block_size = 4096;
    // Each 4-block chunk requests 4 * 4096 + (4096 - 256) = 20224 raw bytes from the pool.
    // A 36864-byte pool (9 * 4096) admits an 8-block ledger charge (32768 <= 36864, transiently
    // exceeding tight_lim = 6 * 4096), grows chunk 0 (20224 bytes), and fails on chunk 1
    // (40448 > 36864).
    constexpr std::size_t tight_cap = 9 * block_size;
    constexpr std::size_t tight_lim = 6 * block_size;
    auto channel                    = std::make_shared<notification_channel>();
    pinned_host_pool_memory_resource pool{0, tight_cap};
    host_reservation_ledger ledger{pool, tight_lim, channel};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};

    std::unique_ptr<reserved_arena> anchor;
    if (has_existing) {
      anchor = ledger.reserve(block_size);
      REQUIRE(anchor != nullptr);
    }

    std::unique_ptr<reserved_arena> arena;
    if (use_arena) {
      arena = ledger.reserve(2 * block_size);
      REQUIRE(arena != nullptr);
    }

    auto const baseline_counted = ledger.get_total_allocated_bytes();
    auto waiter                 = std::make_shared<notification_channel::scoped_waiter>(*channel);

    CHECK_THROWS_AS((void)slab.allocate_blocks(8 * block_size, arena.get()), rmm::out_of_memory);

    CHECK(slab.total_blocks() == 4);
    CHECK(slab.free_blocks() == 4);
    CHECK(slab.allocated_blocks() == 0);
    CHECK(slab.peak_allocated_blocks() == 0);
    CHECK(ledger.get_total_allocated_bytes() == baseline_counted);

    CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
    if (!has_existing && !use_arena) {
      CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
    }

    // If an arena was used, its 2-block reservation is still intact and uncharged.
    if (use_arena) {
      auto ok = slab.allocate_blocks(2 * block_size, arena.get());
      CHECK(ok.size() == 2);
      CHECK(ledger.get_total_allocated_bytes() == baseline_counted);
    }
  }

  SECTION("blocked reserver wakes on mid-growth rollback and can reserve and allocate on the slab")
  {
    constexpr std::size_t block_size = 4096;
    constexpr std::size_t tight_cap  = 9 * block_size;
    constexpr std::size_t tight_lim  = 6 * block_size;
    auto channel                     = std::make_shared<notification_channel>();
    pinned_host_pool_memory_resource pool{0, tight_cap};
    host_reservation_ledger ledger{pool, tight_lim, channel};
    pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};

    // Keep an active reservation alive so _active_notifier stays non-empty across rollback:
    // without an explicit notify() on rollback, waiter->wait() stays blocked indefinitely.
    auto anchor = ledger.reserve(block_size);
    REQUIRE(anchor != nullptr);

    auto waiter   = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto reserver = wait_to_reserve_and_allocate(waiter, ledger, slab, 2 * block_size);
    CHECK(cucascade::test::stays_blocked(reserver));

    // Admits the 8-block ledger charge (9 * 4096 <= tight_cap), grows chunk 0 (20224 raw bytes),
    // fails growing chunk 1 (40448 > tight_cap), and credits the transient charge back after
    // releasing both locks, waking reserver to reserve and claim 2 blocks from chunk 0.
    CHECK_THROWS_AS((void)slab.allocate_blocks(8 * block_size), rmm::out_of_memory);

    bool const woke = cucascade::test::becomes_ready(reserver);
    if (!woke) { channel->shutdown(); }
    REQUIRE(woke);
    CHECK(reserver.get());
    CHECK(ledger.get_total_allocated_bytes() == block_size);
    CHECK(slab.allocated_blocks() == 0);

    anchor.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
  }

  SECTION("std::bad_alloc during multi-chunk growth credits the charge back with zero allocations")
  {
    bool const use_arena             = GENERATE(false, true);
    constexpr std::size_t block_size = 4096;
    auto channel                     = std::make_shared<notification_channel>();
    auto pool                        = make_pool();
    host_reservation_ledger ledger{pool, mem_limit, channel};

    std::unique_ptr<reserved_arena> arena;
    if (use_arena) {
      arena = ledger.reserve(4 * block_size);
      REQUIRE(arena != nullptr);
    }
    auto const baseline_counted = ledger.get_total_allocated_bytes();

    std::size_t faults             = 0;
    std::size_t notified_rollbacks = 0;
    for (std::size_t n = 1;; ++n) {
      pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 4, .ledger = ledger}};
      auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);

      std::optional<pinned_host_slab_resource::allocation> result;
      bool injected    = false;
      std::size_t made = 0;
      {
        scoped_allocation_counter counter;
        counter.fail_from(n);
        try {
          result.emplace(slab.allocate_blocks(12 * block_size, arena.get()));
        } catch (std::bad_alloc const&) {
          injected = true;
        }
        made = counter.count();
      }
      INFO("fault from allocation " << n);
      if (made < n) {
        REQUIRE_FALSE(injected);
        REQUIRE(result.has_value());
        CHECK(result->size() == 12);
        CHECK(ledger.get_total_allocated_bytes() == 12 * block_size);
        expect_blocks_until_notified(channel, waiter, [&] { result.reset(); });
        CHECK(ledger.get_total_allocated_bytes() == baseline_counted);
        break;
      }
      ++faults;
      REQUIRE(injected);
      CHECK(made == n);
      CHECK(slab.allocated_blocks() == 0);
      CHECK(slab.peak_allocated_blocks() == 0);
      CHECK(ledger.get_total_allocated_bytes() == baseline_counted);

      if (slab.total_blocks() > 0) {
        // Chunk 0 already grew, so charge_state ran and rolled back via credit_state.
        CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
        ++notified_rollbacks;
        if (!use_arena) {
          CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
        }
      } else if (!use_arena) {
        auto const status = wait_bounded(channel, waiter);
        if (status == notification_channel::wait_status::NOTIFIED) {
          ++notified_rollbacks;
          CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
        } else {
          CHECK(status == notification_channel::wait_status::IDLE);
        }
      }
    }
    CHECK(faults >= 2);
    CHECK(notified_rollbacks >= 1);
  }
}

TEST_CASE(
  "Growing a reservation over blocks allocated past it through the slab does not double-charge",
  "[host_reservation_ledger]")
{
  constexpr std::size_t block_size = 4096;
  auto pool                        = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 8, .ledger = ledger}};

  SECTION("growing to match overflow blocks adds nothing to the counter")
  {
    auto arena = ledger.reserve(2 * block_size);
    REQUIRE(arena != nullptr);

    // 2 blocks inside the reservation and 2 blocks past it, already charged.
    auto alloc = slab.allocate_blocks(4 * block_size, arena.get());
    REQUIRE(alloc.size() == 4);
    REQUIRE(ledger.get_total_allocated_bytes() == 4 * block_size);

    REQUIRE(arena->grow_by(2 * block_size));
    CHECK(static_cast<std::size_t>(arena->size()) == 4 * block_size);
    CHECK(ledger.get_total_reserved_bytes() == 4 * block_size);
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    // Returning the blocks leaves the grown reservation counted until the arena is released.
    alloc = {};
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    arena.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
  }

  SECTION("growing past overflow blocks charges only the newly added headroom")
  {
    auto arena = ledger.reserve(2 * block_size);
    REQUIRE(arena != nullptr);

    // 1 block past the reservation; growing by 2 blocks covers it and adds 1 newly reserved block.
    auto alloc = slab.allocate_blocks(3 * block_size, arena.get());
    REQUIRE(alloc.size() == 3);
    REQUIRE(ledger.get_total_allocated_bytes() == 3 * block_size);

    REQUIRE(arena->grow_by(2 * block_size));
    CHECK(static_cast<std::size_t>(arena->size()) == 4 * block_size);
    CHECK(ledger.get_total_reserved_bytes() == 4 * block_size);
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    alloc = {};
    CHECK(ledger.get_total_allocated_bytes() == 4 * block_size);

    arena.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
  }
}

TEST_CASE("Returning slab blocks posts to the notification channel and allows callbacks",
          "[host_reservation_ledger]")
{
  bool const detach_handles        = GENERATE(false, true);
  constexpr std::size_t block_size = 4096;
  auto channel                     = std::make_shared<notification_channel>();
  auto pool                        = make_pool();
  host_reservation_ledger ledger{pool, 8 * block_size, channel};
  pinned_host_slab_resource slab{pool, block_size, {.blocks_per_chunk = 8, .ledger = ledger}};

  // Returning blocks inside a live reservation still posts a notification.
  auto arena = ledger.reserve(4 * block_size);
  REQUIRE(arena != nullptr);
  auto inside = slab.allocate_blocks(2 * block_size, arena.get());
  if (detach_handles) {
    auto handles = inside.release_blocks();
    expect_blocks_until_notified(channel,
                                 std::make_shared<notification_channel::scoped_waiter>(*channel),
                                 [&] { slab.return_blocks(handles, arena.get()); });
  } else {
    expect_blocks_until_notified(channel,
                                 std::make_shared<notification_channel::scoped_waiter>(*channel),
                                 [&] { inside = {}; });
  }
  arena.reset();

  // Hold all 8 blocks unreserved so ledger.reserve(2 * block_size) is refused until blocks return.
  auto blocking_alloc        = slab.allocate_blocks(8 * block_size);
  auto blocking_handles      = detach_handles ? blocking_alloc.release_blocks()
                                              : std::vector<pinned_host_slab_resource::block_handle>{};
  auto const return_blocking = cucascade::utils::on_scope_exit([&]() noexcept {
    if (!blocking_handles.empty()) {
      slab.return_blocks(blocking_handles, nullptr);
      blocking_handles.clear();
    }
  });
  REQUIRE(ledger.reserve(2 * block_size) == nullptr);

  auto waiter   = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto receiver = wait_to_reserve_and_allocate(waiter, ledger, slab, 2 * block_size);
  CHECK(cucascade::test::stays_blocked(receiver));

  if (detach_handles) {
    slab.return_blocks(blocking_handles, nullptr);
    blocking_handles.clear();
  } else {
    blocking_alloc = {};
  }

  bool const finished = cucascade::test::becomes_ready(receiver);
  if (!finished) { channel->shutdown(); }
  REQUIRE(finished);
  CHECK(receiver.get());
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(slab.allocated_blocks() == 0);
}

TEST_CASE("Two slabs on one pool share one ledger and scripted sequences end at 0",
          "[host_reservation_ledger]")
{
  constexpr std::size_t small_block = 4096;
  constexpr std::size_t large_block = 16384;
  constexpr std::size_t pool_bytes  = 64 * small_block;  // 256 KiB
  constexpr std::size_t limit_bytes = 48 * small_block;  // 192 KiB

  pinned_host_pool_memory_resource pool{0, pool_bytes};
  host_reservation_ledger ledger{pool, limit_bytes};
  pinned_host_slab_resource small_slab{
    pool, small_block, {.blocks_per_chunk = 8, .ledger = ledger}};
  pinned_host_slab_resource large_slab{
    pool, large_block, {.blocks_per_chunk = 2, .ledger = ledger}};

  // One reservation of 8 * 4 KiB = 32 KiB shared across both slabs:
  // 2 small blocks (8 KiB) + 1 large block (16 KiB) = 24 KiB fit inside the 32 KiB reservation.
  auto arena = ledger.reserve(8 * small_block);
  REQUIRE(arena != nullptr);

  auto s1 = small_slab.allocate_blocks(small_block + 1, arena.get());  // 2 small blocks = 8 KiB
  auto l1 = large_slab.allocate_blocks(large_block, arena.get());      // 1 large block  = 16 KiB
  CHECK(ledger.get_total_allocated_bytes() == 8 * small_block);

  // Another large block (16 KiB) brings arena allocations to 40 KiB -> 8 KiB overflow -> 40 KiB.
  auto l2 = large_slab.allocate_blocks(large_block, arena.get());
  CHECK(ledger.get_total_allocated_bytes() == 10 * small_block);
  REQUIRE(large_slab.total_blocks() == 2);

  // Reserve 32 * 4 KiB = 128 KiB on a second arena and take 20 unreserved small blocks (80 KiB):
  // the pool still has ample physical room, while the shared ledger reaches 62 / 64 small blocks.
  auto anchor = ledger.reserve(32 * small_block);
  REQUIRE(anchor != nullptr);
  auto unreserved = small_slab.allocate_blocks(20 * small_block);
  CHECK(ledger.get_total_allocated_bytes() == 62 * small_block);

  // 1 large block (4 small blocks = 16 KiB) exceeds the 2-block ledger headroom and fails before
  // growing a second chunk on large_slab.
  CHECK_THROWS_AS((void)large_slab.allocate_blocks(large_block), rmm::out_of_memory);
  CHECK(large_slab.total_blocks() == 2);
  CHECK(ledger.get_total_allocated_bytes() == 62 * small_block);

  // Scripted unwind across detached handles, shrink_to_fit, move-assignment, and post-arena return.
  auto l2_handles = l2.release_blocks();
  large_slab.return_blocks(l2_handles, arena.get());  // drops from 40 KiB back to 32 KiB reserved
  CHECK(ledger.get_total_allocated_bytes() == 60 * small_block);

  arena->shrink_to_fit();  // shrinks 32 KiB reservation down to 24 KiB (s1 + l1)
  CHECK(ledger.get_total_reserved_bytes() == 38 * small_block);
  CHECK(ledger.get_total_allocated_bytes() == 58 * small_block);

  anchor.reset();
  CHECK(ledger.get_total_allocated_bytes() == 26 * small_block);

  unreserved = small_slab.allocate_blocks(small_block);  // replaces 20 blocks with 1 block
  CHECK(ledger.get_total_allocated_bytes() == 7 * small_block);

  arena.reset();  // s1 (8 KiB) + l1 (16 KiB) stay counted alongside unreserved (4 KiB) = 28 KiB
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(ledger.get_total_allocated_bytes() == 7 * small_block);

  s1         = {};
  l1         = {};
  unreserved = {};

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(small_slab.allocated_blocks() == 0);
  CHECK(large_slab.allocated_blocks() == 0);
}

TEST_CASE("Concurrent reserve, allocate_blocks and return_blocks across slabs end at 0",
          "[host_reservation_ledger]")
{
  constexpr std::size_t small_block = 4096;
  constexpr std::size_t large_block = 16384;
  auto channel                      = std::make_shared<notification_channel>();
  auto pool                         = make_pool();
  host_reservation_ledger ledger{pool, mem_limit, channel};
  pinned_host_slab_resource small_slab{
    pool, small_block, {.blocks_per_chunk = 16, .ledger = ledger}};
  pinned_host_slab_resource large_slab{
    pool, large_block, {.blocks_per_chunk = 8, .ledger = ledger}};

  constexpr int n_threads    = 8;
  constexpr int n_iterations = 400;
  auto const deadline        = std::chrono::steady_clock::now() + wait_timeout;

  auto aborted = std::make_shared<std::atomic<bool>>(false);
  std::vector<std::future<void>> workers;
  workers.reserve(n_threads);
  auto const await_workers = cucascade::utils::on_scope_exit([&]() noexcept {
    aborted->store(true, std::memory_order_release);
    cucascade::test::await_detached_workers(
      std::span{workers},
      deadline + wait_timeout,
      "host_reservation_ledger slab concurrency test: a worker is stuck\n");
  });

  for (int t = 0; t < n_threads; ++t) {
    workers.push_back(cucascade::test::run_detached(
      [ledger, small_slab, large_slab, aborted, deadline, t]() mutable {
        for (int i = 0; i < n_iterations; ++i) {
          if (aborted->load(std::memory_order_acquire)) { return; }
          if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error{"slab-ledger concurrency worker exceeded deadline"};
          }
          auto& slab        = ((t + i) % 2 == 0) ? small_slab : large_slab;
          auto const bs     = slab.block_size();
          auto const res_sz = static_cast<std::size_t>((t + i) % 3 + 1) * bs;
          auto arena        = (i % 2 == 0) ? ledger.reserve(res_sz) : ledger.reserve_upto(res_sz);
          auto owned        = slab.allocate_blocks(bs, arena.get());
          auto second       = slab.allocate_blocks(2 * bs, arena.get());
          auto unreserved   = slab.allocate_blocks(bs);

          if (arena != nullptr && (i % 3 == 0)) { (void)arena->grow_by(bs); }
          if (arena != nullptr && (i % 5 == 0)) { arena->shrink_to_fit(); }

          if (i % 2 == 0) {
            auto handles = second.release_blocks();
            if (i % 4 == 0) {
              arena.reset();
              slab.return_blocks(handles, nullptr);
            } else {
              slab.return_blocks(handles, arena.get());
            }
          } else if (i % 3 == 0) {
            arena.reset();
          }

          unreserved = {};
          second     = {};
          owned      = {};
        }
      }));
  }

  cucascade::test::await_detached_workers(
    std::span{workers},
    deadline + wait_timeout,
    "host_reservation_ledger slab concurrency test: a worker is stuck\n");
  for (auto& worker : workers) {
    CHECK_NOTHROW(worker.get());
  }

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(small_slab.allocated_blocks() == 0);
  CHECK(large_slab.allocated_blocks() == 0);
}
