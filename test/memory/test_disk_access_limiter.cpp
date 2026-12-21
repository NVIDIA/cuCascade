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

#include <cucascade/memory/config.hpp>
#include <cucascade/memory/disk_access_limiter.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/notification_channel.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <memory>
#include <new>
#include <string>
#include <utility>

using namespace cucascade::memory;
using cucascade::test::scoped_allocation_counter;

namespace {

// Exceeds standard SSO buffer sizes so disk_reserved_arena's std::string copy performs a second
// heap allocation alongside make_unique<disk_reserved_arena>.
constexpr char const* long_mount_path =
  "/tmp/cucascade_disk_access_limiter_mount_path_longer_than_sso_buffer";

}  // namespace

TEST_CASE("Failed arena or path allocation in disk reserve leaves accounting intact",
          "[disk_access_limiter]")
{
  bool const exact        = GENERATE(true, false);
  bool const has_existing = GENERATE(true, false);
  CAPTURE(exact, has_existing);

  constexpr std::size_t charge = 64ULL << 20;
  constexpr std::size_t cap    = 4 * charge;
  disk_access_limiter limiter{memory_space_id{Tier::DISK, 0}, cap, cap, long_mount_path};

  std::unique_ptr<reserved_arena> live;
  if (has_existing) {
    live = limiter.reserve(charge);
    REQUIRE(live != nullptr);
  }
  std::size_t const baseline_bytes = has_existing ? charge : 0;
  std::size_t const baseline_count = has_existing ? 1 : 0;
  std::size_t const baseline_peak  = limiter.get_peak_reserved_bytes();

  auto channel = std::make_shared<notification_channel>();
  std::unique_ptr<reserved_arena> arena;
  std::size_t faults = 0;
  for (std::size_t n = 1;; ++n) {
    auto notifier = channel->get_notifier();
    auto waiter   = std::make_shared<notification_channel::scoped_waiter>(*channel);

    bool injected    = false;
    std::size_t made = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        arena = exact ? limiter.reserve(charge, std::move(notifier))
                      : limiter.reserve_upto(charge, std::move(notifier));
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
    CHECK(limiter.get_total_reserved_bytes() == baseline_bytes);
    CHECK(limiter.get_peak_reserved_bytes() == baseline_peak);
    CHECK(limiter.get_active_reservation_count() == baseline_count);
    CHECK(limiter.get_available_memory() == cap - baseline_bytes);

    auto status_future =
      cucascade::test::run_detached([waiter = std::move(waiter)] { return waiter->wait(); });
    bool const ready = cucascade::test::becomes_ready(status_future);
    if (!ready) { channel->shutdown(); }
    REQUIRE(ready);
    CHECK(status_future.get() == notification_channel::wait_status::IDLE);
  }

  // Covers both make_unique<disk_reserved_arena> and copying the long mount path into _base_name.
  CHECK(faults >= 2);
  REQUIRE(arena != nullptr);
  CHECK(static_cast<std::size_t>(arena->size()) == charge);
  CHECK(limiter.get_total_reserved_bytes() == baseline_bytes + charge);
  CHECK(limiter.get_active_reservation_count() == baseline_count + 1);

  arena.reset();
  live.reset();
  CHECK(limiter.get_total_reserved_bytes() == 0);
  CHECK(limiter.get_active_reservation_count() == 0);
  CHECK(limiter.get_available_memory() == cap);

  auto full = limiter.reserve(cap);
  REQUIRE(full != nullptr);
  CHECK(static_cast<std::size_t>(full->size()) == cap);

  // Over-limit exact reserve returns null without allocating an arena.
  std::unique_ptr<reserved_arena> rejected;
  std::size_t rejected_allocs = 0;
  {
    scoped_allocation_counter counter;
    rejected        = limiter.reserve(1);
    rejected_allocs = counter.count();
  }
  CHECK(rejected == nullptr);
  CHECK(rejected_allocs == 0);

  // At full capacity, a failed zero-byte reserve_upto must not leak active reservation count.
  for (std::size_t n = 1; n <= 2; ++n) {
    bool zero_byte_threw = false;
    {
      scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        (void)limiter.reserve_upto(charge);
      } catch (std::bad_alloc const&) {
        zero_byte_threw = true;
      }
    }
    CHECK(zero_byte_threw);
  }
  CHECK(limiter.get_total_reserved_bytes() == cap);
  CHECK(limiter.get_active_reservation_count() == 1);
}

TEST_CASE("Failed allocations in disk memory_space make_reservation paths leave space intact",
          "[disk_access_limiter][memory_space]")
{
  bool const exact = GENERATE(true, false);
  CAPTURE(exact);

  constexpr std::size_t charge = 64ULL << 20;
  constexpr std::size_t cap    = 4 * charge;
  disk_memory_space_config config;
  config.disk_id         = 0;
  config.memory_capacity = cap;
  config.mount_paths     = long_mount_path;

  memory_space space{config};
  auto live = space.make_reservation_or_null(charge);
  REQUIRE(live != nullptr);

  std::unique_ptr<reservation> res;
  std::size_t faults = 0;
  for (std::size_t n = 1;; ++n) {
    bool injected    = false;
    std::size_t made = 0;
    {
      scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        res = exact ? space.make_reservation_or_null(charge) : space.make_reservation_upto(charge);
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
    CHECK(res == nullptr);
    CHECK(space.get_total_reserved_memory() == charge);
    CHECK(space.get_active_reservation_count() == 1);
    CHECK(space.get_available_memory() == cap - charge);
  }

  // Covers notifier allocation, arena allocation, path copy, and reservation wrapper allocation.
  CHECK(faults >= 4);
  REQUIRE(res != nullptr);
  CHECK(res->size() == charge);

  res.reset();
  live.reset();
  CHECK(space.get_total_reserved_memory() == 0);
  CHECK(space.get_active_reservation_count() == 0);
  CHECK(space.get_available_memory() == cap);

  auto full = space.make_reservation_or_null(cap);
  REQUIRE(full != nullptr);
  CHECK(full->size() == cap);
}
