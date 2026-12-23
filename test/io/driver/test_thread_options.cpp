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

#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/driver/thread_options.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <climits>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace tu  = cucascade::exec::thread_util;
using options = cucascade::io::driver::thread_options;

/// The affinity a thread gets when @p creator_cpus pins the thread that creates it and it then
/// applies @p requested, as a driver's worker does.
std::vector<int> affinity_applied_under(std::vector<int> const& creator_cpus,
                                        std::vector<int> const& requested)
{
  std::vector<int> got;
  std::thread creator([&] {
    if (!tu::set_current_thread_affinity(creator_cpus)) { return; }
    std::thread worker([&] {
      options o;
      o.cpus = requested;
      o.apply("affinity-test");
      got = tu::get_current_thread_affinity();
    });
    worker.join();
  });
  creator.join();
  return got;
}

}  // namespace

TEST_CASE("a driver thread gets its CPUs whatever its creator was pinned to",
          "[driver][thread_options][affinity]")
{
  auto const startup = tu::startup_affinity();
  if (startup.size() < 2) { SKIP("needs at least two CPUs in the startup affinity"); }
  int const creator = startup.front();
  int const mine    = startup.back();

  SECTION("its CPUs, not the creator's")
  {
    CHECK(affinity_applied_under({creator}, {mine}) == std::vector<int>{mine});
  }
  SECTION("CPUs outside the startup affinity are dropped")
  {
    int outside = -1;
    for (int cpu = 1023; cpu >= 0 && outside < 0; --cpu) {
      if (std::find(startup.begin(), startup.end(), cpu) == startup.end()) { outside = cpu; }
    }
    if (outside < 0) { SKIP("every CPU id is in the startup affinity"); }
    CHECK(affinity_applied_under({creator}, {mine, outside}) == std::vector<int>{mine});
  }
  SECTION("none allowed: the thread keeps what it inherited")
  {
    CHECK(affinity_applied_under({creator}, {-1}) == std::vector<int>{creator});
  }
}
