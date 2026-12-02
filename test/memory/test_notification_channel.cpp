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

#include <future>
#include <memory>
#include <vector>

using cucascade::memory::notification_channel;
using cucascade::test::becomes_ready;
using cucascade::test::run_detached;
using cucascade::test::stays_blocked;
using wait_status = notification_channel::wait_status;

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
