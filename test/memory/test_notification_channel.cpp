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

#include "utils/detached_task.hpp"

#include <cucascade/memory/notification_channel.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <future>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

using cucascade::memory::event_notifier;
using cucascade::memory::notification_channel;
using cucascade::memory::notify_on_exit;
using cucascade::test::becomes_ready;
using cucascade::test::bounded_start_gate;
using cucascade::test::run_detached;
using cucascade::test::scoped_gate_cancel;
using cucascade::test::stays_blocked;
using wait_status = notification_channel::wait_status;

static_assert(!std::is_copy_constructible_v<event_notifier>);
static_assert(!std::is_copy_assignable_v<event_notifier>);
static_assert(std::is_nothrow_default_constructible_v<event_notifier>);
static_assert(std::is_nothrow_move_constructible_v<event_notifier>);
static_assert(std::is_nothrow_move_assignable_v<event_notifier>);
static_assert(std::is_nothrow_destructible_v<event_notifier>);
static_assert(noexcept(std::declval<event_notifier const&>().post()));
static_assert(noexcept(std::declval<event_notifier&>().post_and_release()));
static_assert(noexcept(std::declval<event_notifier&>().reset()));
static_assert(noexcept(static_cast<bool>(std::declval<event_notifier const&>())));

static_assert(!std::is_copy_constructible_v<notify_on_exit>);
static_assert(!std::is_copy_assignable_v<notify_on_exit>);
static_assert(!std::is_move_constructible_v<notify_on_exit>);
static_assert(!std::is_move_assignable_v<notify_on_exit>);
static_assert(std::is_nothrow_destructible_v<notify_on_exit>);

namespace {

std::future<wait_status> wait_detached(std::shared_ptr<notification_channel::scoped_waiter> waiter)
{
  return run_detached([waiter = std::move(waiter)] { return waiter->wait(); });
}

}  // namespace

TEST_CASE("notification_channel wakes every waiter on a notification",
          "[notification_channel][threading]")
{
  constexpr int num_waiters = 4;
  auto channel              = std::make_shared<notification_channel>();
  // An active notifier keeps wait() from returning IDLE.
  auto notifier = channel->get_notifier();

  std::vector<std::future<wait_status>> statuses;
  for (int i = 0; i < num_waiters; ++i) {
    statuses.push_back(
      wait_detached(std::make_shared<notification_channel::scoped_waiter>(*channel)));
  }
  for (auto& status : statuses) {
    CHECK(stays_blocked(status));
  }

  notifier->post();
  for (auto& status : statuses) {
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::NOTIFIED);
  }
}

TEST_CASE("notification_channel keeps a notification posted before wait()",
          "[notification_channel][threading]")
{
  auto channel  = std::make_shared<notification_channel>();
  auto notifier = channel->get_notifier();

  auto first  = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto second = std::make_shared<notification_channel::scoped_waiter>(*channel);
  notifier->post();

  auto first_status = wait_detached(first);
  REQUIRE(becomes_ready(first_status));
  CHECK(first_status.get() == wait_status::NOTIFIED);

  // The first waiter observing the notification does not hide it from the second.
  auto second_status = wait_detached(second);
  REQUIRE(becomes_ready(second_status));
  CHECK(second_status.get() == wait_status::NOTIFIED);

  // Each notification is observed once per waiter.
  CHECK(stays_blocked(wait_detached(first)));
}

TEST_CASE("notification_channel ignores notifications posted before the waiter",
          "[notification_channel][threading]")
{
  auto channel  = std::make_shared<notification_channel>();
  auto notifier = channel->get_notifier();
  notifier->post();

  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  CHECK(stays_blocked(wait_detached(waiter)));
}

TEST_CASE("notification_channel shutdown wakes every waiter", "[notification_channel][threading]")
{
  constexpr int num_waiters = 4;
  auto channel              = std::make_shared<notification_channel>();
  auto notifier             = channel->get_notifier();

  std::vector<std::future<wait_status>> statuses;
  for (int i = 0; i < num_waiters; ++i) {
    statuses.push_back(
      wait_detached(std::make_shared<notification_channel::scoped_waiter>(*channel)));
  }
  for (auto& status : statuses) {
    CHECK(stays_blocked(status));
  }

  channel->shutdown();
  for (auto& status : statuses) {
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::SHUTDOWN);
  }
}

TEST_CASE("notification_channel reports idle to every waiter", "[notification_channel][threading]")
{
  constexpr int num_waiters = 4;
  auto channel              = std::make_shared<notification_channel>();
  auto notifier             = channel->get_notifier();

  std::vector<std::future<wait_status>> statuses;
  for (int i = 0; i < num_waiters; ++i) {
    statuses.push_back(
      wait_detached(std::make_shared<notification_channel::scoped_waiter>(*channel)));
  }
  for (auto& status : statuses) {
    CHECK(stays_blocked(status));
  }

  notifier.reset();
  for (auto& status : statuses) {
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::IDLE);
  }
}

TEST_CASE("event_notifier default construction is disengaged and operations are no-ops",
          "[notification_channel]")
{
  event_notifier notifier;
  CHECK_FALSE(static_cast<bool>(notifier));

  // All operations on a disengaged notifier are safe noexcept no-ops.
  notifier.post();
  notifier.post_and_release();
  notifier.reset();
  CHECK_FALSE(static_cast<bool>(notifier));
}

TEST_CASE("event_notifier move construction transfers ownership without idling channel",
          "[notification_channel][threading]")
{
  auto channel = std::make_shared<notification_channel>();
  event_notifier src(*channel);
  REQUIRE(static_cast<bool>(src));

  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto status = wait_detached(waiter);
  CHECK(stays_blocked(status));

  event_notifier dst(std::move(src));
  CHECK_FALSE(static_cast<bool>(src));
  CHECK(static_cast<bool>(dst));

  // Moved-from notifier is disengaged; operations on it are safe no-ops and do not wake waiters.
  src.post();
  src.post_and_release();
  src.reset();
  CHECK(stays_blocked(status));

  dst.reset();
  CHECK_FALSE(static_cast<bool>(dst));
  REQUIRE(becomes_ready(status));
  CHECK(status.get() == wait_status::IDLE);
}

TEST_CASE("event_notifier move assignment handles all ownership transitions",
          "[notification_channel][threading]")
{
  SECTION("self-move keeps notifier active and channel non-IDLE")
  {
    auto channel = std::make_shared<notification_channel>();
    event_notifier notifier(*channel);
    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto status = wait_detached(waiter);
    CHECK(stays_blocked(status));

    event_notifier* alias = &notifier;
    notifier              = std::move(*alias);
    CHECK(static_cast<bool>(notifier));
    CHECK(stays_blocked(status));

    notifier.reset();
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::IDLE);
  }

  SECTION("active target on channel A overwritten by active source on channel B")
  {
    auto channel_a = std::make_shared<notification_channel>();
    auto channel_b = std::make_shared<notification_channel>();

    event_notifier target(*channel_a);
    event_notifier source(*channel_b);

    auto waiter_a = std::make_shared<notification_channel::scoped_waiter>(*channel_a);
    auto waiter_b = std::make_shared<notification_channel::scoped_waiter>(*channel_b);
    auto status_a = wait_detached(waiter_a);
    auto status_b = wait_detached(waiter_b);
    CHECK(stays_blocked(status_a));
    CHECK(stays_blocked(status_b));

    target = std::move(source);
    CHECK(static_cast<bool>(target));
    CHECK_FALSE(static_cast<bool>(source));

    REQUIRE(becomes_ready(status_a));
    CHECK(status_a.get() == wait_status::IDLE);
    CHECK(stays_blocked(status_b));

    target.reset();
    REQUIRE(becomes_ready(status_b));
    CHECK(status_b.get() == wait_status::IDLE);
  }

  SECTION("active target and active source on the same channel collapse count from 2 to 1")
  {
    auto channel = std::make_shared<notification_channel>();
    event_notifier target(*channel);
    event_notifier source(*channel);

    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto status = wait_detached(waiter);
    CHECK(stays_blocked(status));

    target = std::move(source);
    CHECK(static_cast<bool>(target));
    CHECK_FALSE(static_cast<bool>(source));
    // Active count dropped 2 -> 1; channel must remain non-IDLE.
    CHECK(stays_blocked(status));

    // Dropping the remaining notifier transitions 1 -> 0 immediately (no leaked registration).
    target.reset();
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::IDLE);
  }

  SECTION("active target overwritten by disengaged source idles channel")
  {
    auto channel = std::make_shared<notification_channel>();
    event_notifier target(*channel);
    event_notifier disengaged;

    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto status = wait_detached(waiter);
    CHECK(stays_blocked(status));

    target = std::move(disengaged);
    CHECK_FALSE(static_cast<bool>(target));
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::IDLE);
  }

  SECTION("disengaged target overwritten by active source transfers ownership cleanly")
  {
    auto channel = std::make_shared<notification_channel>();
    event_notifier target;
    event_notifier source(*channel);

    auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
    auto status = wait_detached(waiter);
    CHECK(stays_blocked(status));

    target = std::move(source);
    CHECK(static_cast<bool>(target));
    CHECK_FALSE(static_cast<bool>(source));
    CHECK(stays_blocked(status));

    target.reset();
    REQUIRE(becomes_ready(status));
    CHECK(status.get() == wait_status::IDLE);
  }
}

TEST_CASE("event_notifier reset is idempotent and does not post NOTIFIED",
          "[notification_channel][threading]")
{
  auto channel = std::make_shared<notification_channel>();
  event_notifier notifier(*channel);

  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto status = wait_detached(waiter);
  CHECK(stays_blocked(status));

  notifier.reset();
  CHECK_FALSE(static_cast<bool>(notifier));
  notifier.reset();  // idempotent

  REQUIRE(becomes_ready(status));
  CHECK(status.get() == wait_status::IDLE);
}

TEST_CASE("event_notifier post_and_release is idempotent and orders NOTIFIED before IDLE",
          "[notification_channel][threading]")
{
  constexpr int num_waiters = 4;

  SECTION("direct post_and_release on last active notifier")
  {
    auto channel = std::make_shared<notification_channel>();
    event_notifier notifier(*channel);

    std::vector<std::shared_ptr<notification_channel::scoped_waiter>> waiters;
    std::vector<std::future<wait_status>> statuses;
    waiters.reserve(num_waiters);
    statuses.reserve(num_waiters);
    for (int i = 0; i < num_waiters; ++i) {
      waiters.push_back(std::make_shared<notification_channel::scoped_waiter>(*channel));
      statuses.push_back(wait_detached(waiters.back()));
    }
    for (auto& status : statuses) {
      CHECK(stays_blocked(status));
    }

    notifier.post_and_release();
    CHECK_FALSE(static_cast<bool>(notifier));
    // Second call must be a no-op (does not post a second notification).
    notifier.post_and_release();

    for (auto& status : statuses) {
      REQUIRE(becomes_ready(status));
      CHECK(status.get() == wait_status::NOTIFIED);
    }
    // Subsequent wait on every waiter observes IDLE (and not a second NOTIFIED).
    for (auto& waiter : waiters) {
      auto next = wait_detached(waiter);
      REQUIRE(becomes_ready(next));
      CHECK(next.get() == wait_status::IDLE);
    }
  }

  SECTION("notify_on_exit destructor orders NOTIFIED before IDLE across concurrent waiters")
  {
    auto channel = std::make_shared<notification_channel>();
    std::vector<std::shared_ptr<notification_channel::scoped_waiter>> waiters;
    std::vector<std::future<wait_status>> statuses;
    waiters.reserve(num_waiters);
    statuses.reserve(num_waiters);

    {
      notify_on_exit guard(channel->get_notifier());
      for (int i = 0; i < num_waiters; ++i) {
        waiters.push_back(std::make_shared<notification_channel::scoped_waiter>(*channel));
        statuses.push_back(wait_detached(waiters.back()));
      }
      for (auto& status : statuses) {
        CHECK(stays_blocked(status));
      }
    }

    for (auto& status : statuses) {
      REQUIRE(becomes_ready(status));
      CHECK(status.get() == wait_status::NOTIFIED);
    }
    for (auto& waiter : waiters) {
      auto next = wait_detached(waiter);
      REQUIRE(becomes_ready(next));
      CHECK(next.get() == wait_status::IDLE);
    }
  }
}

TEST_CASE("event_notifier concurrent post() calls on the same engaged notifier are thread-safe",
          "[notification_channel][threading]")
{
  constexpr std::size_t num_posters = 4;
  constexpr int posts_each          = 500;
  auto channel                      = std::make_shared<notification_channel>();
  auto notifier                     = std::make_shared<event_notifier const>(*channel);

  auto waiter = std::make_shared<notification_channel::scoped_waiter>(*channel);
  auto gate   = std::make_shared<bounded_start_gate>(num_posters + 1);
  scoped_gate_cancel cancel_on_exit{gate};

  std::vector<std::future<bool>> posters;
  posters.reserve(num_posters);
  for (std::size_t t = 0; t < num_posters; ++t) {
    posters.push_back(run_detached([gate, notifier]() {
      if (!gate->arrive_and_wait()) { return false; }
      for (int i = 0; i < posts_each; ++i) {
        notifier->post();
      }
      return true;
    }));
  }

  REQUIRE(gate->arrive_and_wait());
  for (auto& poster : posters) {
    REQUIRE(becomes_ready(poster));
    CHECK(poster.get());
  }

  auto status = wait_detached(waiter);
  REQUIRE(becomes_ready(status));
  CHECK(status.get() == wait_status::NOTIFIED);
}
