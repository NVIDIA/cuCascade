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

// staging_arena_manager: what jobs are promised of a node's staging.  No GPU, no I/O.

#include <cucascade/io/file/staging.hpp>

#include <catch2/catch_all.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>

namespace {

using namespace cucascade::io::file;
using namespace std::chrono_literals;

constexpr std::size_t mib = 1UL << 20;

[[nodiscard]] staging_request device_read(std::size_t bytes, std::size_t cached = 0)
{
  return {store_kind::local, 0, io_intent::IN, io_capabilities::DEVICE, bytes, 1, cached};
}

}  // namespace

TEST_CASE("the default staging policy sizes a job by what it still has to move",
          "[io][file][staging]")
{
  CHECK(default_staging_policy(device_read(10 * mib)).host_bytes == 10 * mib);
  CHECK(default_staging_policy(device_read(10 * mib, 4 * mib)).host_bytes == 6 * mib);
  CHECK(default_staging_policy(device_read(10 * mib, 20 * mib)).host_bytes == 0);
  CHECK(default_staging_policy(device_read(1000 * mib)).host_bytes == 64 * mib);

  auto object = device_read(1000 * mib);
  object.kind = store_kind::s3;
  CHECK(default_staging_policy(object).host_bytes == 256 * mib);

  auto host         = device_read(10 * mib);
  host.capabilities = io_capabilities::HOST;
  CHECK(default_staging_policy(host).host_bytes == 0);
}

TEST_CASE("a job that does not wait gets what is free of a node's staging", "[io][file][staging]")
{
  std::array const nodes{staging_arena_manager::node{0, 8 * mib},
                         staging_arena_manager::node{1, 2 * mib}};
  staging_arena_manager manager{nodes};

  auto first = manager.reserve(device_read(6 * mib), 0, false);
  CHECK(first.host_bytes() == 6 * mib);
  auto second = manager.reserve(device_read(6 * mib), 0, false);
  CHECK(second.host_bytes() == 2 * mib);  // what was left
  auto third = manager.reserve(device_read(6 * mib), 0, false);
  CHECK(third.host_bytes() == 0);  // nothing: the job is slowed, not refused
  CHECK(manager.reserved(0) == 8 * mib);

  // Another node has its own account, and a job never gets more than a node has.
  auto other = manager.reserve(device_read(6 * mib), 1, false);
  CHECK(other.host_bytes() == 2 * mib);

  first = {};
  CHECK(manager.reserved(0) == 2 * mib);
  auto moved = std::move(second);
  CHECK(second.host_bytes() == 0);
  CHECK(manager.reserved(0) == 2 * mib);
  moved = {};
  CHECK(manager.reserved(0) == 0);

  CHECK_THROWS_AS(manager.reserve(device_read(mib), 7, false), std::out_of_range);
  CHECK_THROWS_AS(manager.reserved(7), std::out_of_range);
}

TEST_CASE("a job that waits gets its staging once it is free", "[io][file][staging]")
{
  std::array const nodes{staging_arena_manager::node{0, 8 * mib}};
  staging_arena_manager manager{nodes};
  auto held = manager.reserve(device_read(6 * mib), 0, false);

  std::atomic<bool> got{false};
  auto waiter = std::async(std::launch::async, [&] {
    auto mine = manager.reserve(device_read(4 * mib), 0, true);
    got.store(true);
    return mine.host_bytes();
  });
  std::this_thread::sleep_for(50ms);
  CHECK_FALSE(got.load());  // 2 MiB are free, and it wants 4

  held = {};
  REQUIRE(waiter.wait_for(20s) == std::future_status::ready);
  CHECK(waiter.get() == 4 * mib);
  CHECK(manager.reserved(0) == 0);
}

TEST_CASE("a wait for staging ends when it is stopped", "[io][file][staging]")
{
  std::array const nodes{staging_arena_manager::node{0, 8 * mib}};
  staging_arena_manager manager{nodes};
  auto held = manager.reserve(device_read(8 * mib), 0, false);

  std::stop_source stop;
  auto waiter = std::async(std::launch::async, [&] {
    return manager.reserve(device_read(mib), 0, true, stop.get_token()).host_bytes();
  });
  std::this_thread::sleep_for(20ms);
  stop.request_stop();
  REQUIRE(waiter.wait_for(20s) == std::future_status::ready);
  CHECK(waiter.get() == 0);
  CHECK(manager.reserved(0) == 8 * mib);
}

TEST_CASE("a store kind is sized by the policy set for it", "[io][file][staging]")
{
  std::array const nodes{staging_arena_manager::node{0, 64 * mib}};
  staging_arena_manager manager{nodes};
  manager.set_policy(store_kind::local, [](staging_request const& request) {
    return staging_size{request.n_request * mib};
  });

  auto request      = device_read(40 * mib);
  request.n_request = 3;
  CHECK(manager.reserve(request, 0, false).host_bytes() == 3 * mib);

  request.kind = store_kind::s3;  // still the default
  CHECK(manager.reserve(request, 0, false).host_bytes() == 40 * mib);

  manager.set_policy(store_kind::local, {});
  request.kind = store_kind::local;
  CHECK(manager.reserve(request, 0, false).host_bytes() == 40 * mib);
}
