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

#include <cucascade/io/execution/range_planner.hpp>

#include <catch2/catch_all.hpp>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;

/// Check the invariants every plan must keep, whatever the limits.
void check_plan(std::vector<range> const& extents, plan_limits const& limits, read_plan const& plan)
{
  std::vector<std::size_t> filled(extents.size(), 0);
  std::vector<std::size_t> ops(extents.size(), 0);
  std::size_t logical  = 0;
  std::size_t physical = 0;
  std::size_t scratch  = 0;
  std::size_t previous = 0;
  for (auto const& op : plan.ops) {
    REQUIRE_FALSE(op.parts.empty());
    CHECK(op.file.offset >= previous);  // operations are in file order and never overlap
    previous           = op.file.end();
    std::size_t cursor = op.file.offset;
    std::size_t bytes  = 0;
    for (auto const& part : op.parts) {
      REQUIRE(part.size != 0);
      if (part.is_gap()) {
        CHECK(part.offset == scratch);  // gaps get distinct scratch
        scratch += part.size;
      } else {
        REQUIRE(part.extent < extents.size());
        // The piece sits at its file position, and extends what the extent already has.
        CHECK(plan.clamped[part.extent].offset + part.offset == cursor);
        CHECK(part.offset == filled[part.extent]);
        filled[part.extent] += part.size;
        ++ops[part.extent];
        logical += part.size;
      }
      cursor += part.size;
      bytes += part.size;
    }
    CHECK(bytes == op.file.size);
    CHECK(op.logical_bytes + op.gap_bytes == op.file.size);
    CHECK_FALSE(op.parts.front().is_gap());
    CHECK_FALSE(op.parts.back().is_gap());
    if (limits.max_op_bytes != 0) { CHECK(op.file.size <= limits.max_op_bytes); }
    if (limits.max_spans_per_op != 0) { CHECK(op.parts.size() <= limits.max_spans_per_op); }
    CHECK(op.file.end() <= limits.eof);
    physical += op.file.size;
  }
  for (std::size_t i = 0; i < extents.size(); ++i) {
    INFO("extent " << i);
    CHECK(filled[i] == plan.clamped[i].size);  // every byte exactly once
    CHECK(ops[i] == plan.ops_per_extent[i]);
  }
  CHECK(logical == plan.logical_bytes);
  CHECK(physical == plan.physical_bytes);
  CHECK(scratch == plan.scratch_bytes);
  CHECK(scratch <= limits.scratch_bytes);
  CHECK(physical == logical + scratch);
}

std::vector<range> adjacent(std::size_t count, std::size_t size, std::size_t offset = 0)
{
  std::vector<range> out;
  for (std::size_t i = 0; i < count; ++i) {
    out.push_back(range{offset + i * size, size});
  }
  return out;
}

}  // namespace

TEST_CASE("planner fuses adjacent extents up to the target", "[io_exec][planner]")
{
  auto const extents = adjacent(8, MiB);

  SECTION("one unit, 8 MiB target: one read")
  {
    plan_limits limits;
    limits.target_op_bytes = 8 * MiB;
    auto const plan        = plan_physical_reads(extents, limits);
    REQUIRE(plan.ops.size() == 1);
    CHECK(plan.ops[0].file.offset == 0);
    CHECK(plan.ops[0].file.size == 8 * MiB);
    CHECK(plan.ops[0].parts.size() == 8);
    check_plan(extents, limits, plan);
  }

  SECTION("no backlog and no target still gives one read")
  {
    plan_limits limits;  // everything unbounded
    auto const plan = plan_physical_reads(extents, limits);
    REQUIRE(plan.ops.size() == 1);
    check_plan(extents, limits, plan);
  }

  SECTION("a 2 MiB target gives four reads")
  {
    plan_limits limits;
    limits.target_op_bytes = 2 * MiB;
    auto const plan        = plan_physical_reads(extents, limits);
    REQUIRE(plan.ops.size() == 4);
    for (auto const& op : plan.ops) {
      CHECK(op.file.size == 2 * MiB);
    }
    check_plan(extents, limits, plan);
  }

  SECTION("parallelism cuts the run only while pieces hold the minimum")
  {
    plan_limits limits;
    limits.target_op_bytes = 8 * MiB;
    limits.min_op_bytes    = 3 * MiB;
    limits.parallelism     = 8;
    auto const plan        = plan_physical_reads(extents, limits);
    CHECK(plan.ops.size() == 2);  // 8 / 3 = 2 pieces of 4 MiB, not 8 of 1
    check_plan(extents, limits, plan);

    limits.min_op_bytes = 0;  // no minimum: parallelism alone never shrinks a read
    CHECK(plan_physical_reads(extents, limits).ops.size() == 1);
  }

  SECTION("the hard cap wins over the target")
  {
    plan_limits limits;
    limits.target_op_bytes = 8 * MiB;
    limits.max_op_bytes    = 3 * MiB;
    auto const plan        = plan_physical_reads(extents, limits);
    CHECK(plan.ops.size() == 3);
    check_plan(extents, limits, plan);
  }

  SECTION("the span limit splits a read that the byte limits allow")
  {
    plan_limits limits;
    limits.target_op_bytes  = 8 * MiB;
    limits.max_spans_per_op = 3;
    auto const plan         = plan_physical_reads(extents, limits);
    CHECK(plan.ops.size() == 3);  // 3 + 3 + 2 extents
    check_plan(extents, limits, plan);
  }
}

TEST_CASE("planner bridges gaps only with scratch and never past the gap limit",
          "[io_exec][planner]")
{
  std::vector<range> const extents{{0, MiB}, {MiB + 4 * KiB, MiB}, {3 * MiB, MiB}};
  plan_limits limits;
  limits.target_op_bytes = 16 * MiB;

  auto plan = plan_physical_reads(extents, limits);
  CHECK(plan.ops.size() == 3);  // no scratch, no bridging
  CHECK(plan.scratch_bytes == 0);
  check_plan(extents, limits, plan);

  limits.max_gap_bytes = 64 * KiB;
  limits.scratch_bytes = 64 * KiB;
  plan                 = plan_physical_reads(extents, limits);
  REQUIRE(plan.ops.size() == 2);  // the 4 KiB gap is bridged, the ~1 MiB one is not
  CHECK(plan.ops[0].file.size == 2 * MiB + 4 * KiB);
  CHECK(plan.ops[0].gap_bytes == 4 * KiB);
  CHECK(plan.ops[0].logical_bytes == 2 * MiB);
  CHECK(plan.scratch_bytes == 4 * KiB);
  CHECK(plan.logical_bytes == 3 * MiB);
  check_plan(extents, limits, plan);

  limits.scratch_bytes = 4 * KiB - 1;  // not enough scratch for the gap
  plan                 = plan_physical_reads(extents, limits);
  CHECK(plan.ops.size() == 3);
  CHECK(plan.scratch_bytes == 0);
  check_plan(extents, limits, plan);
}

TEST_CASE("planner cuts at the end of the object and on aligned offsets", "[io_exec][planner]")
{
  SECTION("EOF")
  {
    std::vector<range> const extents{{0, MiB}, {MiB, MiB}, {2 * MiB, MiB}};
    plan_limits limits;
    limits.eof      = MiB + 10;
    auto const plan = plan_physical_reads(extents, limits);
    REQUIRE(plan.ops.size() == 1);
    CHECK(plan.ops[0].file.size == MiB + 10);
    CHECK(plan.clamped[1].size == 10);
    CHECK(plan.clamped[2].size == 0);
    CHECK(plan.ops_per_extent[2] == 0);
    check_plan(extents, limits, plan);
  }

  SECTION("cuts inside a run are aligned file offsets")
  {
    std::vector<range> const extents{{4096, 10 * MiB}};
    plan_limits limits;
    limits.target_op_bytes = 3 * MiB + 17;  // an awkward target
    limits.alignment       = 4096;
    auto const plan        = plan_physical_reads(extents, limits);
    REQUIRE(plan.ops.size() >= 3);
    for (std::size_t i = 0; i + 1 < plan.ops.size(); ++i) {
      CHECK(plan.ops[i].file.end() % 4096 == 0);
    }
    check_plan(extents, limits, plan);
  }

  SECTION("unsorted or overlapping extents are refused")
  {
    plan_limits limits;
    std::vector<range> const overlapping{{0, MiB}, {MiB - 1, MiB}};
    CHECK_THROWS_AS(plan_physical_reads(overlapping, limits), std::invalid_argument);
    std::vector<range> const unsorted{{MiB, MiB}, {0, MiB}};
    CHECK_THROWS_AS(plan_physical_reads(unsorted, limits), std::invalid_argument);
  }
}

TEST_CASE("planner keeps exact byte counts for arbitrary extents and limits", "[io_exec][planner]")
{
  std::mt19937_64 rng(20261214);  // fixed: a failure must reproduce
  for (int round = 0; round < 400; ++round) {
    std::vector<range> extents;
    std::size_t cursor = rng() % 8192;
    auto const count   = 1 + rng() % 24;
    for (std::size_t i = 0; i < count; ++i) {
      auto const gap  = (rng() % 4 == 0) ? rng() % 9000 : 0;
      auto const size = 1 + rng() % (300 * KiB);
      cursor += gap;
      extents.push_back(range{cursor, size});
      cursor += size;
    }
    plan_limits limits;
    limits.target_op_bytes  = (rng() % 3 == 0) ? 0 : 1 + rng() % (2 * MiB);
    limits.max_op_bytes     = (rng() % 3 == 0) ? 0 : 4096 + rng() % (4 * MiB);
    limits.min_op_bytes     = (rng() % 2 == 0) ? 0 : 1 + rng() % (512 * KiB);
    limits.max_spans_per_op = (rng() % 2 == 0) ? 0 : 1 + rng() % 16;
    limits.parallelism      = 1 + rng() % 8;
    limits.max_gap_bytes    = (rng() % 2 == 0) ? 0 : rng() % 16384;
    limits.scratch_bytes    = (rng() % 2 == 0) ? 0 : rng() % 32768;
    limits.alignment        = (rng() % 3 == 0) ? 4096 : 1;
    limits.eof              = (rng() % 4 == 0) ? cursor - rng() % (cursor / 2 + 1)
                                               : std::numeric_limits<std::size_t>::max();
    INFO("round " << round);
    auto const plan = plan_physical_reads(extents, limits);
    check_plan(extents, limits, plan);
  }
}
