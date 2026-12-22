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

#include "log/log_test_utils.hpp"
#include "utils/allocation_counter.hpp"
#include "utils/detached_task.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/host_reservation_ledger.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/notification_channel.hpp>
#include <cucascade/memory/pinned_host_pool_memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <catch2/catch_all.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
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

/** @brief Waits for worker futures up to @p deadline + @c wait_timeout, exiting rather than
 * hanging if a worker is wedged on a mutex. */
void join_workers_or_exit(std::vector<std::future<void>>& workers,
                          std::chrono::steady_clock::time_point deadline,
                          char const* stuck_message)
{
  for (auto& worker : workers) {
    if (worker.wait_until(deadline + wait_timeout) != std::future_status::ready) {
      std::fputs(stuck_message, stderr);
      std::_Exit(EXIT_FAILURE);
    }
  }
  for (auto& worker : workers) {
    CHECK_NOTHROW(worker.get());
  }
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

TEST_CASE("A new ledger counts nothing and exposes its backing pool", "[host_reservation_ledger]")
{
  auto pool    = make_pool();
  auto another = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  static_assert(noexcept(ledger.get_available_memory()));
  static_assert(noexcept(ledger.pool()));

  CHECK(ledger.pool() == pool);
  CHECK_FALSE(ledger.pool() == another);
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
  ledger.charge(40 * mib);

  auto arena = ledger.reserve_upto(1 * mib);
  REQUIRE(arena != nullptr);
  CHECK(arena->size() == 0);
  CHECK(ledger.reserve(1 * mib) == nullptr);

  ledger.credit(40 * mib);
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
    ledger.charge(1 * mib);
    CHECK(copy.get_total_allocated_bytes() == 11 * mib);
    copy.credit(1 * mib);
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

template <typename T>
concept has_arena_charge_overload =
  requires(T& ledger, std::size_t bytes, reserved_arena* arena) { ledger.charge(bytes, arena); };

TEST_CASE("Charges outside a reservation count every byte", "[host_reservation_ledger]")
{
  static_assert(!has_arena_charge_overload<host_reservation_ledger>);
  static_assert(
    std::is_same_v<decltype(std::declval<host_reservation_ledger&>().charge(std::size_t{})), void>);

  host_reservation_ledger ledger{make_pool(), mem_limit};

  // Charges are bounded by capacity, not by mem_limit.
  ledger.charge(40 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 40 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_available_memory() == 24 * mib);

  // Exact bytes, no rounding; brace-initialized empty charge_token is unambiguous.
  ledger.charge(3, {});
  CHECK(ledger.get_total_allocated_bytes() == 40 * mib + 3);

  ledger.credit(40 * mib + 3, {});
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("A charge past capacity throws and changes nothing", "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(8 * mib);
  REQUIRE(arena != nullptr);
  auto const tok = ledger.token_for(arena.get());
  REQUIRE_FALSE(tok.empty());
  ledger.charge(4 * mib, tok);
  ledger.charge(50 * mib);
  REQUIRE(ledger.get_total_allocated_bytes() == 58 * mib);

  // 6 MiB are left. Under the arena 4 MiB fit inside the reservation and 7 MiB overflow it.
  constexpr auto max_bytes = std::numeric_limits<std::size_t>::max();
  CHECK_THROWS_AS(ledger.charge(11 * mib, tok), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(max_bytes - 2 * mib, tok), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(7 * mib), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(capacity * 4), rmm::out_of_memory);
  CHECK_THROWS_AS(ledger.charge(max_bytes), rmm::out_of_memory);
  CHECK(ledger.get_total_allocated_bytes() == 58 * mib);

  // The arena's own state is unchanged too: 4 MiB still fit inside it at no charge.
  ledger.charge(4 * mib, tok);
  CHECK(ledger.get_total_allocated_bytes() == 58 * mib);
  ledger.charge(6 * mib);
  CHECK(ledger.get_total_allocated_bytes() == capacity);

  ledger.credit(56 * mib);
  ledger.credit(8 * mib, tok);
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Bytes inside a reservation are not charged again; overflow is",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);

  auto const tok1 = ledger.token_for(arena.get());
  ledger.charge(6 * mib, tok1);
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  auto const tok2 = ledger.token_for(arena.get());
  ledger.charge(6 * mib, tok2);  // 2 MiB past the reservation
  CHECK(tok1 == tok2);
  CHECK(ledger.get_total_allocated_bytes() == 12 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 10 * mib);

  // Credits mirror the charges: the overflow goes first, then the reservation's own bytes.
  ledger.credit(3 * mib, tok1);
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  ledger.credit(9 * mib, tok2);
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
  auto const tok = ledger.token_for(arena.get());
  ledger.charge(4 * mib, tok);
  REQUIRE(ledger.get_total_allocated_bytes() == 4 * mib);

  // The grown reservation covers exactly the bytes in use: nothing new is charged.
  REQUIRE(arena->grow_by(2 * mib));
  REQUIRE(static_cast<std::size_t>(arena->size()) == 4 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 4 * mib);

  ledger.credit(4 * mib, tok);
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
  auto const tok = ledger.token_for(arena.get());
  ledger.charge(3 * mib, tok);
  REQUIRE(ledger.get_total_allocated_bytes() == 3 * mib);
  REQUIRE(arena->grow_by(2 * mib));
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);

  ledger.credit(3 * mib, tok);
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
  SECTION("single arena exceeding mem_limit")
  {
    host_reservation_ledger ledger{make_pool(), mem_limit};
    auto arena = ledger.reserve(20 * mib);
    REQUIRE(arena != nullptr);

    // Charges are bounded by capacity, raising the counter above mem_limit.
    auto const tok = ledger.token_for(arena.get());
    ledger.charge(40 * mib, tok);
    REQUIRE(ledger.get_total_allocated_bytes() == 40 * mib);

    // Even though the overflow bytes are already charged, growing the reservation while the
    // counter exceeds mem_limit (or past mem_limit itself) is refused.
    CHECK_FALSE(arena->grow_by(20 * mib));
    CHECK_FALSE(arena->grow_by(1 * mib));
    CHECK(arena->grow_by(0));
    CHECK(static_cast<std::size_t>(arena->size()) == 20 * mib);
    CHECK(ledger.get_total_reserved_bytes() == 20 * mib);

    ledger.credit(40 * mib, tok);
    CHECK(ledger.get_total_allocated_bytes() == 20 * mib);
    arena.reset();
    CHECK(ledger.get_total_allocated_bytes() == 0);
  }

  SECTION("refusing zero-increase grow_by prevents laundering overflow above mem_limit")
  {
    host_reservation_ledger ledger{make_pool(), mem_limit};
    auto first  = ledger.reserve(20 * mib);
    auto second = ledger.reserve(12 * mib);
    REQUIRE(first != nullptr);
    REQUIRE(second != nullptr);

    // 5 MiB overflow on `first` pushes counted bytes to 37 MiB > 32 MiB mem_limit.
    auto const tok = ledger.token_for(first.get());
    ledger.charge(25 * mib, tok);
    REQUIRE(ledger.get_total_allocated_bytes() == 37 * mib);

    // Growing `first` by 5 MiB would add 0 to counted bytes right now, but would leave 37 MiB
    // permanently reserved once `tok` is credited back.
    CHECK_FALSE(first->grow_by(5 * mib));
    CHECK(ledger.get_total_reserved_bytes() == 32 * mib);

    ledger.credit(25 * mib, tok);
    CHECK(ledger.get_total_reserved_bytes() == 32 * mib);
    CHECK(ledger.get_total_allocated_bytes() == 32 * mib);
  }
}

TEST_CASE("shrink_to_fit shrinks the reservation to the bytes charged under it",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);
  auto const tok = ledger.token_for(arena.get());
  ledger.charge(3 * mib, tok);

  arena->shrink_to_fit();
  CHECK(static_cast<std::size_t>(arena->size()) == 3 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 3 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 3 * mib);

  // Past the reservation, shrinking does nothing.
  ledger.charge(2 * mib, tok);
  arena->shrink_to_fit();
  CHECK(static_cast<std::size_t>(arena->size()) == 3 * mib);
  CHECK(ledger.get_total_allocated_bytes() == 5 * mib);

  ledger.credit(5 * mib, tok);
  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Releasing a reservation in use credits only its unused part and keeps charge_token live",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(10 * mib);
  REQUIRE(arena != nullptr);
  auto const tok = ledger.token_for(arena.get());
  REQUIRE_FALSE(tok.empty());
  ledger.charge(4 * mib, tok);

  arena.reset();
  CHECK_FALSE(tok.empty());
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);

  // Charging more against a token whose arena was destroyed counts every byte against capacity.
  ledger.charge(3 * mib, tok);
  CHECK(ledger.get_total_allocated_bytes() == 7 * mib);

  // With the arena gone, its token still credits back all bytes charged under it.
  ledger.credit(7 * mib, tok);
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("Releasing a reservation with bytes past it keeps them all counted",
          "[host_reservation_ledger]")
{
  host_reservation_ledger ledger{make_pool(), mem_limit};
  auto arena = ledger.reserve(2 * mib);
  REQUIRE(arena != nullptr);
  auto const tok = ledger.token_for(arena.get());
  ledger.charge(5 * mib, tok);
  REQUIRE(ledger.get_total_allocated_bytes() == 5 * mib);

  arena.reset();
  CHECK(ledger.get_total_allocated_bytes() == 5 * mib);
  ledger.credit(5 * mib, tok);
  CHECK(ledger.get_total_allocated_bytes() == 0);
}

TEST_CASE("token_for and charge reject arenas and tokens from elsewhere",
          "[host_reservation_ledger]")
{
  auto pool = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  host_reservation_ledger other{pool, mem_limit};
  auto other_arena = other.reserve(1 * mib);
  REQUIRE(other_arena != nullptr);
  auto const other_tok = other.token_for(other_arena.get());
  REQUIRE_FALSE(other_tok.empty());
  foreign_arena foreign;

  CHECK(ledger.token_for(nullptr).empty());
  CHECK_THROWS_AS(ledger.token_for(other_arena.get()), cucascade::logic_error);
  CHECK_THROWS_AS(ledger.token_for(&foreign), cucascade::logic_error);
  CHECK_THROWS_AS(ledger.charge(1 * mib, other_tok), cucascade::logic_error);
  CHECK_THROWS_AS(ledger.charge(0, other_tok), cucascade::logic_error);
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(other.get_total_allocated_bytes() == 1 * mib);
}

TEST_CASE("Available memory uses exact pool allocated_bytes and reflects optimistic bound",
          "[host_reservation_ledger]")
{
  auto pool = make_pool();
  host_reservation_ledger ledger{pool, mem_limit};
  ledger.charge(4 * mib);
  REQUIRE(ledger.get_available_memory() == 60 * mib);

  // Sync contiguous allocation updates pool.allocated_bytes() exactly without driver rounding.
  void* contiguous = pool.allocate_sync(16 * mib, pool_alignment);
  CHECK(ledger.get_total_allocated_bytes() == 4 * mib);
  CHECK(ledger.get_available_memory() == 48 * mib);

  // Stream-ordered allocation updates pool.allocated_bytes() immediately upon enqueue.
  {
    rmm::cuda_stream const stream{rmm::cuda_stream::flags::non_blocking};
    void* stream_alloc = pool.allocate(stream, 8 * mib, pool_alignment);
    CHECK(ledger.get_available_memory() == 40 * mib);
    pool.deallocate(stream, stream_alloc, 8 * mib, pool_alignment);
    CHECK(ledger.get_available_memory() == 48 * mib);
    stream.synchronize();
  }

  pool.deallocate_sync(contiguous, 16 * mib, pool_alignment);
  CHECK(ledger.get_available_memory() == 60 * mib);
  ledger.credit(4 * mib);

  // Unmaterialized reservations and contiguous pool allocations combine via max (optimistic bound).
  auto arena       = ledger.reserve(30 * mib);
  void* thirty_mib = pool.allocate_sync(30 * mib, pool_alignment);
  CHECK(ledger.get_available_memory() == 34 * mib);
  pool.deallocate_sync(thirty_mib, 30 * mib, pool_alignment);
  arena.reset();
  CHECK(ledger.get_available_memory() == capacity);
}

TEST_CASE("The channel is posted iff counted bytes decrease and idles when the ledger is empty",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);

  // With nothing reserved or charged, no notifier is active on the channel.
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);

  // A size-0 arena keeps the channel non-IDLE while live, then idles without posting NOTIFIED.
  auto empty_arena = ledger.reserve(0);
  REQUIRE(empty_arena != nullptr);
  auto empty_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto empty_wait = cucascade::test::run_detached([empty_waiter] { return empty_waiter->wait(); });
  CHECK(cucascade::test::stays_blocked(empty_wait));
  empty_arena.reset();
  REQUIRE(cucascade::test::becomes_ready(empty_wait));
  CHECK(empty_wait.get() == notification_channel::wait_status::IDLE);

  // Unreserved zero-byte credit does not post; non-zero credit posts NOTIFIED and then idles.
  ledger.charge(1 * mib);
  auto zero_credit_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  ledger.credit(0);
  expect_blocks_until_notified(
    channel, std::move(zero_credit_waiter), [&] { ledger.credit(1 * mib); });
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);

  auto arena = ledger.reserve(4 * mib);
  REQUIRE(arena != nullptr);
  auto const tok = ledger.token_for(arena.get());
  ledger.charge(3 * mib, tok);

  // Crediting bytes absorbed inside a live reservation does not lower counted bytes and stays
  // silent.
  auto absorbed_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  ledger.credit(1 * mib, tok);  // 2 MiB charged <= 4 MiB reserved
  expect_blocks_until_notified(
    channel, std::move(absorbed_waiter), [&] { arena->shrink_to_fit(); });
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::NOTIFIED);

  // No-op shrink_to_fit and releasing an arena whose reservation is fully covered by charges stay
  // silent, while keeping the channel non-IDLE until those charged bytes are credited.
  auto full_release_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  arena->shrink_to_fit();
  arena.reset();  // 2 MiB reserved == 2 MiB charged -> unused_bytes() == 0
  expect_blocks_until_notified(
    channel, std::move(full_release_waiter), [&] { ledger.credit(2 * mib, tok); });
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

TEST_CASE(
  "token_for, charge, credit, shrink_to_fit, arena destruction and refused reserve do not "
  "allocate",
  "[host_reservation_ledger]")
{
  auto ledger_channel  = std::make_shared<notification_channel>();
  auto release_channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, ledger_channel};

  // Cold idle-to-active charge and return-to-idle credit on a channel-backed ledger do not allocate
  // on the heap.
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    ledger.charge(4 * mib);
    ledger.credit(4 * mib);
    CHECK(counter.count() == 0);
  }
  REQUIRE(ledger.get_total_allocated_bytes() == 0);

  auto arena = ledger.reserve(8 * mib, release_channel->get_notifier());
  REQUIRE(arena != nullptr);
  auto rest = ledger.reserve(22 * mib);
  REQUIRE(rest != nullptr);

  std::size_t allocations = 0;
  std::unique_ptr<reserved_arena> refused;
  {
    scoped_allocation_counter counter;
    auto const tok_from_arena = ledger.token_for(arena.get());
    auto const tok_second     = ledger.token_for(arena.get());
    ledger.charge(2 * mib, tok_second);
    ledger.charge(2 * mib, tok_from_arena);
    ledger.charge(2 * mib);
    refused = ledger.reserve(3 * mib);
    arena->shrink_to_fit();
    arena->shrink_to_fit();  // no-op path
    ledger.credit(2 * mib, tok_second);
    arena.reset();
    ledger.credit(2 * mib, tok_from_arena);
    ledger.credit(2 * mib);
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
      // Confirm `anchor` kept the channel non-IDLE across the failed reserve.
      expect_blocks_until_notified(ledger_channel, ledger_waiter, [&] {
        ledger.charge(1);
        ledger.credit(1);
      });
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

TEST_CASE("Concurrent credit and non-notifying idle transition never drop NOTIFIED before IDLE",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  constexpr int n_iterations = 500;
  auto const deadline        = std::chrono::steady_clock::now() + wait_timeout;

  for (int i = 0; i < n_iterations; ++i) {
    REQUIRE(std::chrono::steady_clock::now() <= deadline);
    auto empty_arena = ledger.reserve(0);
    REQUIRE(empty_arena != nullptr);
    ledger.charge(mem_limit);

    auto waiter     = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto first_wait = cucascade::test::run_detached([waiter] { return waiter->wait(); });

    auto sync_point = std::make_shared<std::barrier<>>(2);
    auto crediter   = cucascade::test::run_detached([ledger, sync_point]() mutable {
      sync_point->arrive_and_wait();
      ledger.credit(mem_limit);
    });
    sync_point->arrive_and_wait();
    empty_arena.reset();
    if (!cucascade::test::becomes_ready(crediter)) {
      channel->shutdown();
      FAIL("crediter timed out in concurrent credit/idle test");
    }
    crediter.get();

    if (!cucascade::test::becomes_ready(first_wait)) {
      channel->shutdown();
      FAIL("existing waiter timed out waiting for NOTIFIED");
    }
    REQUIRE(first_wait.get() == notification_channel::wait_status::NOTIFIED);

    // Without any intervening reserve() or charge(), the active notifier must have retired so
    // both the existing waiter and a freshly created waiter immediately observe IDLE.
    REQUIRE(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
    auto fresh_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    REQUIRE(wait_bounded(channel, fresh_waiter) == notification_channel::wait_status::IDLE);
  }

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

#ifdef NDEBUG
TEST_CASE("In release builds, foreign tokens are ignored and over-credits clamp with error logs",
          "[host_reservation_ledger]")
{
  auto pool    = make_pool();
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{pool, mem_limit, channel};
  host_reservation_ledger other{pool, mem_limit};

  auto error_records = std::make_shared<std::atomic<std::size_t>>(0);
  auto sink = cucascade::log::make_sink([ledger, error_records](cucascade::log::record const& rec) {
    // Querying the ledger inside write() catches any regression that logs while holding _mutex.
    (void)ledger.get_total_allocated_bytes();
    if (rec.lvl == cucascade::log::level::error && !rec.message.empty()) {
      error_records->fetch_add(1, std::memory_order_relaxed);
    }
  });
  cucascade::test::scoped_sink const installed{sink, cucascade::log::level::error};

  auto credit_bounded = [&](std::size_t bytes, host_reservation_ledger::charge_token tok = {}) {
    auto fut = cucascade::test::run_detached(
      [ledger, bytes, tok = std::move(tok)]() mutable { ledger.credit(bytes, tok); });
    if (!cucascade::test::becomes_ready(fut)) {
      channel->shutdown();
      std::fputs(
        "host_reservation_ledger release credit test: credit() timed out (possible deadlock)\n",
        stderr);
      std::_Exit(EXIT_FAILURE);
    }
    fut.get();
  };

  auto live_arena = ledger.reserve(10 * mib);
  REQUIRE(live_arena != nullptr);
  ledger.charge(6 * mib);  // 6 MiB unreserved + 10 MiB reserved = 16 MiB counted

  auto other_arena = other.reserve(4 * mib);
  REQUIRE(other_arena != nullptr);
  auto const other_tok = other.token_for(other_arena.get());
  other.charge(4 * mib, other_tok);

  // 1. Foreign charge_token is a no-op on `ledger` (does not touch unreserved bytes or post).
  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  credit_bounded(4 * mib, other_tok);
  CHECK(ledger.get_total_allocated_bytes() == 16 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 10 * mib);
  CHECK(other.get_total_allocated_bytes() == 4 * mib);

  // 2. Unreserved over-credit clamps to the 6 MiB unreserved charge without eating into live_arena
  //    or wrapping std::size_t.
  expect_blocks_until_notified(channel, waiter, [&] { credit_bounded(9 * mib); });
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 10 * mib);
  CHECK_THROWS_AS(ledger.charge(capacity), rmm::out_of_memory);

  // 3. Token over-credit clamps to the token's charged bytes both while the arena is live and
  //    after it is destroyed.
  auto const live_tok = ledger.token_for(live_arena.get());
  ledger.charge(12 * mib, live_tok);  // 2 MiB overflow -> 12 MiB counted
  credit_bounded(20 * mib, live_tok);
  CHECK(ledger.get_total_allocated_bytes() == 10 * mib);
  CHECK(ledger.get_total_reserved_bytes() == 10 * mib);

  ledger.charge(3 * mib, live_tok);
  live_arena.reset();
  REQUIRE(ledger.get_total_allocated_bytes() == 3 * mib);
  credit_bounded(8 * mib, live_tok);
  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);

  // 4. All diagnostic paths in credit() format on the stack with zero heap allocations.
  host_reservation_ledger no_channel_ledger{pool, mem_limit};
  auto zero_alloc_arena = no_channel_ledger.reserve(2 * mib);
  REQUIRE(zero_alloc_arena != nullptr);
  auto const zero_alloc_tok = no_channel_ledger.token_for(zero_alloc_arena.get());
  no_channel_ledger.charge(1 * mib, zero_alloc_tok);
  no_channel_ledger.charge(1 * mib);
  std::size_t diagnostic_allocs = 0;
  {
    scoped_allocation_counter counter;
    counter.fail_from(1);
    no_channel_ledger.credit(4 * mib, other_tok);       // foreign-token diagnostic
    no_channel_ledger.credit(2 * mib);                  // unreserved over-credit diagnostic
    no_channel_ledger.credit(2 * mib, zero_alloc_tok);  // token over-credit diagnostic
    diagnostic_allocs = counter.count();
  }
  CHECK(diagnostic_allocs == 0);
  zero_alloc_arena.reset();
  CHECK(no_channel_ledger.get_total_allocated_bytes() == 0);

#if CUCASCADE_MIN_LOG_LEVEL <= 4
  CHECK(error_records->load(std::memory_order_relaxed) == 7);
#else
  CHECK(error_records->load(std::memory_order_relaxed) == 0);
#endif

  other.credit(4 * mib, other_tok);
  other_arena.reset();
}
#endif

TEST_CASE("Concurrent credit via charge_token racing arena destruction leaves the counter at 0",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  constexpr int n_pairs      = 4;
  constexpr int n_iterations = 1500;
  auto const deadline        = std::chrono::steady_clock::now() + wait_timeout;

  std::vector<std::future<void>> pair_tasks;
  pair_tasks.reserve(n_pairs);
  for (int p = 0; p < n_pairs; ++p) {
    pair_tasks.push_back(std::async(std::launch::async, [&, p] {
      for (int i = 0; i < n_iterations; ++i) {
        if (std::chrono::steady_clock::now() > deadline) {
          throw std::runtime_error{"arena/credit race worker timed out"};
        }
        std::size_t const res_bytes = static_cast<std::size_t>((p + i) % 3 + 1) * mib;
        auto arena                  = ledger.reserve_upto(res_bytes);
        auto const tok1             = ledger.token_for(arena.get());
        auto const tok2             = ledger.token_for(arena.get());
        ledger.charge(mib, tok1);
        ledger.charge(2 * mib, tok2);

        auto sync_point = std::make_shared<std::barrier<>>(2);
        auto crediter = std::async(std::launch::async, [ledger, tok1, tok2, sync_point]() mutable {
          sync_point->arrive_and_wait();
          ledger.credit(mib, tok1);
          ledger.credit(2 * mib, tok2);
        });

        sync_point->arrive_and_wait();
        if (i % 3 == 0) { arena->shrink_to_fit(); }
        arena.reset();
        crediter.get();
      }
    }));
  }

  join_workers_or_exit(
    pair_tasks, deadline, "host_reservation_ledger arena/credit race test: a worker is stuck\n");

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  CHECK(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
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
        auto const tok          = ledger.token_for(arena.get());
        ledger.charge(bytes / 2, tok);
        ledger.charge(bytes, tok);  // past the reservation when the arena is short
        ledger.charge(mib);
        if (arena != nullptr && i % 3 == 0) { arena->grow_by(mib); }
        if (arena != nullptr && i % 5 == 0) { arena->shrink_to_fit(); }
        ledger.credit(mib);
        ledger.credit(bytes / 2, tok);
        if (i % 4 == 0) {
          // Release the reservation first; the remaining charge is credited through `tok`.
          arena.reset();
        }
        ledger.credit(bytes, tok);
      }
    }));
  }
  join_workers_or_exit(
    workers, deadline, "host_reservation_ledger concurrency test: a worker is stuck\n");

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

TEST_CASE(
  "Concurrent active-idle churn, size-0 releases, and reactivation preserve NOTIFIED-before-IDLE "
  "and never leak active_notifier",
  "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  constexpr int n_cycles = 400;
  auto const deadline    = std::chrono::steady_clock::now() + wait_timeout;

  // Overlapping credit() + size-0 arena release + rapid reactivation via reserve/charge.
  for (int i = 0; i < n_cycles; ++i) {
    REQUIRE(std::chrono::steady_clock::now() <= deadline);
    auto empty_arena = ledger.reserve(0);
    REQUIRE(empty_arena != nullptr);
    ledger.charge(mib);
    ledger.charge(mib);

    auto gate = std::make_shared<cucascade::test::bounded_start_gate>(4);
    struct iteration_cleanup {
      std::shared_ptr<cucascade::test::bounded_start_gate> gate;
      std::shared_ptr<notification_channel> channel;
      bool completed{false};

      ~iteration_cleanup() noexcept
      {
        if (gate) { gate->cancel(); }
        if (!completed && channel) { channel->shutdown(); }
      }
    } cleanup{gate, channel};

    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto wait_f = cucascade::test::run_detached([waiter] { return waiter->wait(); });

    auto t1 = cucascade::test::run_detached([ledger, gate]() mutable {
      if (!gate->arrive_and_wait()) { return false; }
      ledger.credit(mib);
      return true;
    });
    auto t2 = cucascade::test::run_detached([ledger, gate]() mutable {
      if (!gate->arrive_and_wait()) { return false; }
      ledger.credit(mib);
      return true;
    });
    auto t3 = cucascade::test::run_detached([ledger, gate, i]() mutable {
      if (!gate->arrive_and_wait()) { return false; }
      if (i % 2 == 0) {
        if (auto a = ledger.reserve(mib); a != nullptr) { a.reset(); }
      } else {
        ledger.charge(mib);
        ledger.credit(mib);
      }
      return true;
    });

    REQUIRE(gate->arrive_and_wait());
    empty_arena.reset();

    for (auto* f : {&t1, &t2, &t3}) {
      if (!cucascade::test::becomes_ready(*f)) {
        FAIL("worker timed out in active-idle churn test");
      }
      REQUIRE(f->get());
    }

    if (!cucascade::test::becomes_ready(wait_f)) {
      FAIL("waiter timed out in active-idle churn test");
    }
    REQUIRE(wait_f.get() == notification_channel::wait_status::NOTIFIED);

    // After all work completes, the channel must settle cleanly to IDLE (no leaked notifier).
    auto fresh_waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    REQUIRE(wait_bounded(channel, fresh_waiter) == notification_channel::wait_status::IDLE);
    cleanup.completed = true;
  }

  CHECK(ledger.get_total_allocated_bytes() == 0);
  CHECK(ledger.get_total_reserved_bytes() == 0);
  CHECK(ledger.get_active_reservation_count() == 0);
}

TEST_CASE("bad_alloc in reserve racing an active-to-idle drain does not leak active_notifier",
          "[host_reservation_ledger]")
{
  auto channel = std::make_shared<notification_channel>();
  host_reservation_ledger ledger{make_pool(), mem_limit, channel};
  constexpr int n_iterations = 300;
  auto const deadline        = std::chrono::steady_clock::now() + wait_timeout;

  struct reserve_fault_result {
    bool started{false};
    bool threw_bad_alloc{false};
    std::size_t allocations{0};
  };

  for (int i = 0; i < n_iterations; ++i) {
    REQUIRE(std::chrono::steady_clock::now() <= deadline);
    auto empty_arena = ledger.reserve(0);
    REQUIRE(empty_arena != nullptr);
    ledger.charge(mib);

    auto gate = std::make_shared<cucascade::test::bounded_start_gate>(3);
    cucascade::test::scoped_gate_cancel cancel_on_exit{gate};

    // Thread A credits while Thread B releases the size-0 arena -> triggers IDLE_PENDING drain.
    auto crediter = cucascade::test::run_detached([ledger, gate]() mutable {
      if (!gate->arrive_and_wait()) { return false; }
      ledger.credit(mib);
      return true;
    });

    // Thread C attempts reserve() with injected std::bad_alloc at allocation 1 or 2 while the
    // ledger is draining (idle_pending_bit potentially set).
    std::size_t const fail_idx = static_cast<std::size_t>(i % 2) + 1;
    auto failing_reserver =
      cucascade::test::run_detached([ledger, gate, fail_idx]() mutable -> reserve_fault_result {
        reserve_fault_result out;
        if (!gate->arrive_and_wait()) { return out; }
        out.started = true;
        {
          scoped_allocation_counter counter;
          counter.fail_at(fail_idx);
          try {
            auto a = ledger.reserve(mib);
            (void)a;
          } catch (std::bad_alloc const&) {
            out.threw_bad_alloc = true;
          }
          out.allocations = counter.count();
        }
        return out;
      });

    REQUIRE(gate->arrive_and_wait());
    empty_arena.reset();

    if (!cucascade::test::becomes_ready(crediter)) {
      channel->shutdown();
      FAIL("crediter timed out in bad_alloc drain race test");
    }
    REQUIRE(crediter.get());

    if (!cucascade::test::becomes_ready(failing_reserver)) {
      channel->shutdown();
      FAIL("failing_reserver timed out in bad_alloc drain race test");
    }
    auto const result = failing_reserver.get();
    INFO("iteration " << i << ", fault armed at allocation " << fail_idx);
    REQUIRE(result.started);
    REQUIRE(result.threw_bad_alloc);
    CHECK(result.allocations == fail_idx);

    REQUIRE(ledger.get_total_allocated_bytes() == 0);
    REQUIRE(ledger.get_active_reservation_count() == 0);
    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    REQUIRE(wait_bounded(channel, waiter) == notification_channel::wait_status::IDLE);
  }
}
