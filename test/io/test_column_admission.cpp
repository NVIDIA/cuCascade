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

#include "utils/allocation_counter.hpp"

#include <cucascade/io/column_admission.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using cucascade::io::column_admission;
using cucascade::io::column_admission_config;
using cucascade::io::column_stats;

constexpr std::uint64_t chunk       = 1000;
constexpr std::uint64_t object_size = 100000;

column_admission_config config(std::size_t budget_bytes)
{
  return {.budget_bytes = budget_bytes, .chunk_bytes = chunk, .rank_margin = 1.5};
}

/// One row group of file @p path in table "t": column "a" at [0, 4000) and column "b" at
/// [4000, 8000).
void register_file(column_admission& policy, std::string const& path)
{
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 4000};
  std::array<std::uint64_t, 2> const sizes{4000, 4000};
  policy.register_layout(path, "t", columns, column_of_chunk, offsets, sizes);
}

/// The statistics of the column "<table>/<column>" named by @p name, split at its first '/'.
column_stats stat(column_admission const& policy, std::string const& name)
{
  auto const slash  = name.find('/');
  auto const table  = name.substr(0, slash);
  auto const column = name.substr(slash + 1);
  auto const all    = policy.stats();
  auto const it     = std::ranges::find_if(
    all, [&](column_stats const& s) { return s.table == table && s.column == column; });
  REQUIRE(it != all.end());
  return *it;
}

}  // namespace

TEST_CASE("a read of one column is advised as whole chunks", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  auto const advice = policy.advise("f1", 500, 3000, object_size);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 0);
  CHECK(advice.ranges[0].size() == 4000);
  CHECK(stat(policy, "t/a").requested == 3000);
  CHECK(stat(policy, "t/b").requested == 0);
}

TEST_CASE("a read across two columns is split by column and touching ranges merge",
          "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  auto const advice = policy.advise("f1", 0, 8000, object_size);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 0);
  CHECK(advice.ranges[0].size() == 8000);
  CHECK(stat(policy, "t/a").admitted == 4000);
  CHECK(stat(policy, "t/b").admitted == 4000);
}

TEST_CASE("advised ranges are clipped to the object", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  auto const advice = policy.advise("f1", 4000, 4000, 7500);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 4000);
  CHECK(advice.ranges[0].size() == 3500);
}

TEST_CASE("an unregistered file is advised whole, at priority 0", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  CHECK_FALSE(policy.has_layout("other"));
  auto const advice = policy.advise("other", 1500, 700, object_size);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 1000);
  CHECK(advice.ranges[0].size() == 2000);
  CHECK(advice.eviction_priority == 0);
}

TEST_CASE("eviction priority follows the rank relative to the most-read column",
          "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  // The only column read so far is the most-read one.
  CHECK(policy.advise("f1", 0, 4000, object_size).eviction_priority == 250);
  CHECK(policy.advise("f1", 0, 4000, object_size).eviction_priority == 250);
  // b is read once, a twice: 1 + 249 x 1/2.
  CHECK(policy.advise("f1", 4000, 4000, object_size).eviction_priority == 125);
  // However often both are read, a column read half as often keeps half the priority.
  for (int i = 0; i < 300; ++i) {
    std::ignore = policy.advise("f1", 0, 4000, object_size);
    std::ignore = policy.advise("f1", 0, 4000, object_size);
    std::ignore = policy.advise("f1", 4000, 4000, object_size);
  }
  CHECK(policy.advise("f1", 0, 4000, object_size).eviction_priority == 250);
  CHECK(policy.advise("f1", 4000, 4000, object_size).eviction_priority == 125);
}

TEST_CASE("a column that does not fit the budget is refused", "[cache][admission]")
{
  column_admission policy(config(4000));  // room for one column of one file
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());
  auto const refused = policy.advise("f1", 4000, 4000, object_size);
  CHECK(refused.ranges.empty());
  CHECK(stat(policy, "t/b").refused == 4000);
  CHECK(stat(policy, "t/a").admitted_footprint == 4000);
}

TEST_CASE("a column that ranks clearly higher replaces the lowest-ranked one", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());  // a admitted, rank 1
  CHECK(policy.advise("f1", 4000, 4000, object_size).ranges.empty());       // b rank 1: not 1.5 x a
  auto const replaced = policy.advise("f1", 4000, 4000, object_size);       // b rank 2 > 1.5 x 1
  REQUIRE_FALSE(replaced.ranges.empty());
  CHECK(stat(policy, "t/b").admitted_footprint == 4000);
  CHECK(stat(policy, "t/a").admitted_footprint == 0);
}

TEST_CASE("an admitted piece stays admitted", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());
  // A narrower read of the same column in the same file is admitted without new budget.
  CHECK_FALSE(policy.advise("f1", 1000, 500, object_size).ranges.empty());
  CHECK(stat(policy, "t/a").admitted_footprint == 4000);
}

TEST_CASE("the budget counts whole cache chunks", "[cache][admission]")
{
  column_admission policy(config(1500));
  std::vector<std::string> const columns{"c"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{950};
  std::array<std::uint64_t, 1> const sizes{100};  // straddles two chunks: a footprint of 2000
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  CHECK(policy.advise("f1", 950, 100, object_size).ranges.empty());
}

/// Columns "a" at [0, 2500) and "b" at [2500, 5000): chunk 2 holds the end of a and the start of b.
static void register_sharing_file(column_admission& policy, std::string const& path)
{
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 2500};
  std::array<std::uint64_t, 2> const sizes{2500, 2500};
  policy.register_layout(path, "t", columns, column_of_chunk, offsets, sizes);
}

TEST_CASE("a chunk shared by two admitted columns is counted once", "[cache][admission]")
{
  column_admission policy(config(5000));  // a and b alone are 3000 each, together 5 chunks
  register_sharing_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 2500, object_size).ranges.empty());
  CHECK_FALSE(policy.advise("f1", 2500, 2500, object_size).ranges.empty());
  CHECK(stat(policy, "t/a").admitted_footprint == 3000);
  CHECK(stat(policy, "t/b").admitted_footprint == 2000);  // chunk 2 was already paid for
}

TEST_CASE("a column replaces as many lower-ranked columns as it needs room for",
          "[cache][admission]")
{
  column_admission policy(config(5000));
  std::vector<std::string> const columns{"a", "b", "c"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 2500, 5000};
  std::array<std::uint64_t, 3> const sizes{2500, 2500, 4000};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 0, 2500, object_size).ranges.empty());     // a: chunks 0 to 2
  REQUIRE_FALSE(policy.advise("f1", 2500, 2500, object_size).ranges.empty());  // b: chunks 3 and 4
  // c ranks above both. Dropping a frees only chunks 0 and 1 (b still holds chunk 2), which is not
  // enough room for c's four chunks, so b is dropped as well.
  CHECK(policy.advise("f1", 5000, 4000, object_size).ranges.empty());  // rank 1: not 1.5 x 1
  CHECK_FALSE(policy.advise("f1", 5000, 4000, object_size).ranges.empty());
  CHECK(stat(policy, "t/a").admitted_footprint == 0);
  CHECK(stat(policy, "t/b").admitted_footprint == 0);
  CHECK(stat(policy, "t/c").admitted_footprint == 4000);
}

TEST_CASE("nothing is replaced for a column that cannot fit", "[cache][admission]")
{
  column_admission policy(config(2000));  // two chunks
  std::vector<std::string> const columns{"a", "b", "c"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 1000, 2000};
  std::array<std::uint64_t, 3> const sizes{1000, 1000, 3000};  // c needs three chunks
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 0, 1000, object_size).ranges.empty());
  REQUIRE_FALSE(policy.advise("f1", 1000, 1000, object_size).ranges.empty());
  for (int i = 0; i < 4; ++i) {
    CHECK(policy.advise("f1", 2000, 3000, object_size).ranges.empty());
  }
  CHECK(stat(policy, "t/a").admitted_footprint == 1000);
  CHECK(stat(policy, "t/b").admitted_footprint == 1000);
}

TEST_CASE("a column admitted only on shared chunks can still be replaced", "[cache][admission]")
{
  column_admission policy(config(2000));
  std::vector<std::string> const columns{"a", "b", "c"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 1500, 2000};
  std::array<std::uint64_t, 3> const sizes{1500, 400, 2000};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 0, 1500, object_size).ranges.empty());    // a: chunks 0, 1
  REQUIRE_FALSE(policy.advise("f1", 1500, 400, object_size).ranges.empty());  // b: chunk 1 only
  REQUIRE(stat(policy, "t/b").admitted_footprint == 0);
  CHECK(policy.advise("f1", 2000, 2000, object_size).ranges.empty());  // c rank 1
  // c ranks above a and b: dropping a alone leaves chunk 1 to b, so b goes too.
  CHECK_FALSE(policy.advise("f1", 2000, 2000, object_size).ranges.empty());
  CHECK(stat(policy, "t/c").admitted_footprint == 2000);
  CHECK(stat(policy, "t/a").admitted_footprint == 0);
  CHECK(stat(policy, "t/b").admitted_footprint == 0);
}

TEST_CASE("a read does not replace a column it admitted itself", "[cache][admission]")
{
  column_admission policy(config(2000));
  // Columns in file order: a, then c (two chunks), then b.
  std::vector<std::string> const columns{"a", "c", "b"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 1000, 3000};
  std::array<std::uint64_t, 3> const sizes{1000, 2000, 1000};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 3000, 1000, object_size).ranges.empty());  // b, rank 1
  REQUIRE(policy.advise("f1", 1000, 2000, object_size).ranges.empty());        // c refused, rank 1
  // One read of a and c: a fits and is admitted; c then ranks 2, above a and b, but only b may make
  // room for it, which is not enough.
  auto const advice = policy.advise("f1", 0, 3000, object_size);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 0);
  CHECK(advice.ranges[0].size() == 1000);
  CHECK(stat(policy, "t/a").admitted_footprint == 1000);
  CHECK(stat(policy, "t/b").admitted_footprint == 1000);
  CHECK(stat(policy, "t/c").admitted_footprint == 0);
}

TEST_CASE("a column in several row groups is counted and advised once per chunk",
          "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  // Two row groups, a0 b0 a1 b1, registered out of offset order. Chunk 1 holds the end of a0, all
  // of b0 and the start of a1.
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 4> const column_of_chunk{0, 1, 0, 1};
  std::array<std::uint64_t, 4> const offsets{1600, 2500, 0, 1500};
  std::array<std::uint64_t, 4> const sizes{900, 1500, 1500, 100};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  CHECK(stat(policy, "t/a").registered == 2400);

  // A read of a0 alone is charged for a0's chunks 0 and 1, not for a1.
  auto const advice = policy.advise("f1", 0, 1500, object_size);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(advice.ranges[0].offset() == 0);
  CHECK(advice.ranges[0].size() == 2000);
  CHECK(stat(policy, "t/a").admitted_footprint == 2000);

  // A read across both row groups (a0, b0 and a1) is advised as one range. b0 lies in chunk 1,
  // which a0 already holds, and a1 adds only chunk 2.
  auto const both = policy.advise("f1", 0, 2500, object_size);
  REQUIRE(both.ranges.size() == 1);
  CHECK(both.ranges[0].offset() == 0);
  CHECK(both.ranges[0].size() == 3000);
  CHECK(stat(policy, "t/a").admitted_footprint == 3000);
  CHECK(stat(policy, "t/b").admitted_footprint == 0);
}

TEST_CASE("columns are ranked across the files of a table", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  register_file(policy, "f2");
  (void)policy.advise("f1", 0, 4000, object_size);
  auto const a = stat(policy, "t/a");
  CHECK(a.registered == 8000);
  CHECK(a.rank == Catch::Approx(0.5));
}

TEST_CASE("registering a file twice has no effect", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  register_file(policy, "f1");
  CHECK(policy.has_layout("f1"));
  CHECK(stat(policy, "t/a").registered == 4000);
}

TEST_CASE("a malformed layout is rejected", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  std::vector<std::string> const columns{"a"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint32_t, 1> const bad_column{3};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 2> const two_sizes{10, 10};
  std::array<std::uint64_t, 1> const sizes{10};
  CHECK_THROWS_AS(policy.register_layout("f1", "t", columns, column_of_chunk, offsets, two_sizes),
                  std::invalid_argument);
  CHECK_THROWS_AS(policy.register_layout("f1", "t", columns, bad_column, offsets, sizes),
                  std::invalid_argument);
  // A corrupt footer whose range wraps past the end of the address space.
  std::array<std::uint64_t, 1> const wrapping{std::numeric_limits<std::uint64_t>::max() - 9};
  CHECK_THROWS_AS(policy.register_layout("f1", "t", columns, column_of_chunk, wrapping, sizes),
                  std::invalid_argument);
  // A range that does not wrap but ends past the largest signed 64-bit offset.
  std::array<std::uint64_t, 1> const past_int64{
    static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - 5};
  CHECK_THROWS_AS(policy.register_layout("f1", "t", columns, column_of_chunk, past_int64, sizes),
                  std::invalid_argument);
  CHECK_FALSE(policy.has_layout("f1"));
}

TEST_CASE("a read that does not fit a signed 64-bit range is rejected", "[cache][admission]")
{
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  for (std::string const path : {"f1", "other"}) {
    CHECK_THROWS_AS(policy.advise(path, 0, max + 1, object_size), std::invalid_argument);
    CHECK_THROWS_AS(policy.advise(path, max - 5, 10, object_size), std::invalid_argument);
    CHECK_THROWS_AS(policy.advise(path, 0, 10, max + 1), std::invalid_argument);
  }
  // A read that ends exactly at the largest offset is widened without overflowing.
  auto const advice = policy.advise("other", max - 10, 10, max);
  REQUIRE(advice.ranges.size() == 1);
  CHECK(static_cast<std::uint64_t>(advice.ranges[0].offset() + advice.ranges[0].size()) == max);
}

TEST_CASE("a chunk covered by more than 65535 admitted pieces is counted once",
          "[cache][admission]")
{
  // One-byte columns, all in the first cache chunk, and a budget of that one chunk. Each is read
  // on its own, so a wrapped count shows as a refusal as soon as it wraps.
  constexpr std::uint32_t n_columns = 65540;
  constexpr std::size_t big_chunk   = 1 << 20;
  column_admission policy(
    {.budget_bytes = big_chunk, .chunk_bytes = big_chunk, .rank_margin = 1.5});
  std::vector<std::string> columns;
  std::vector<std::uint32_t> column_of_chunk;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint64_t> const sizes(n_columns, 1);
  for (std::uint32_t c = 0; c < n_columns; ++c) {
    columns.push_back("c" + std::to_string(c));
    column_of_chunk.push_back(c);
    offsets.push_back(c);
  }
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  for (std::uint32_t c = 0; c < n_columns; ++c) {
    std::ignore = policy.advise("f1", c, 1, big_chunk);
  }
  auto const all = policy.stats();
  REQUIRE(all.size() == n_columns);
  CHECK(std::ranges::all_of(all, [](column_stats const& s) { return s.refused == 0; }));
}

TEST_CASE("a zero chunk size is rejected", "[cache][admission]")
{
  CHECK_THROWS_AS(column_admission({.budget_bytes = 1, .chunk_bytes = 0}), std::invalid_argument);
}

TEST_CASE("table and column names that join to the same path stay distinct", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 1> const sizes{4000};
  policy.register_layout("f1", "a/b", {"c"}, column_of_chunk, offsets, sizes);
  policy.register_layout("f2", "a", {"b/c"}, column_of_chunk, offsets, sizes);
  std::ignore    = policy.advise("f1", 0, 4000, object_size);
  auto const all = policy.stats();
  REQUIRE(all.size() == 2);
  auto const read =
    std::ranges::find_if(all, [](column_stats const& s) { return s.table == "a/b"; });
  REQUIRE(read != all.end());
  CHECK(read->column == "c");
  CHECK(read->requested == 4000);
  auto const other =
    std::ranges::find_if(all, [](column_stats const& s) { return s.table == "a"; });
  REQUIRE(other != all.end());
  CHECK(other->column == "b/c");
  CHECK(other->registered == 4000);
  CHECK(other->requested == 0);
}

TEST_CASE("overlapping column chunks are rejected", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 1000};
  std::array<std::uint64_t, 2> const sizes{4000, 1000};
  CHECK_THROWS_AS(policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes),
                  std::invalid_argument);
  CHECK_FALSE(policy.has_layout("f1"));
  CHECK(policy.stats().empty());
}

TEST_CASE("an empty column chunk is ignored", "[cache][admission]")
{
  // "e" is empty at 1500, inside chunk 1; "b" starts at 1500.
  column_admission policy(config(1 << 20));
  std::vector<std::string> const columns{"a", "e", "b"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 1500, 1500};
  std::array<std::uint64_t, 3> const sizes{1500, 0, 1500};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  std::ignore = policy.advise("f1", 1000, 1000, object_size);
  CHECK(stat(policy, "t/e").requested == 0);
  CHECK(stat(policy, "t/e").admitted_footprint == 0);
  CHECK(stat(policy, "t/a").requested == 500);
  CHECK(stat(policy, "t/b").requested == 500);
}

TEST_CASE("an empty read, or one past the end of the object, gets no advice", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  for (std::string const path : {"f1", "other"}) {
    CHECK(policy.advise(path, 1000, 0, object_size).ranges.empty());
    CHECK(policy.advise(path, 3000, 100, 2000).ranges.empty());
  }
  CHECK(stat(policy, "t/a").requested == 0);
  // A read that runs past the end is clipped to it.
  auto const clipped = policy.advise("other", 1500, 1000, 2000);
  REQUIRE(clipped.ranges.size() == 1);
  CHECK(clipped.ranges[0].offset() == 1000);
  CHECK(clipped.ranges[0].size() == 1000);
}

TEST_CASE("a column chunk at a huge offset needs no memory sized by the offset",
          "[cache][admission]")
{
  constexpr std::uint64_t far = std::uint64_t{1} << 50;
  column_admission policy(config(1000));
  std::vector<std::string> const columns{"a"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{far};
  std::array<std::uint64_t, 1> const sizes{1};
  cucascade::test::scoped_allocation_counter counter;
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  auto const advice = policy.advise("f1", far, 1, far + 1);
  CHECK(counter.count() < 64);  // a few bookkeeping entries, nothing per chunk of the offset
  REQUIRE(advice.ranges.size() == 1);
  CHECK(stat(policy, "t/a").admitted_footprint == 1000);
}

TEST_CASE("an unregistered read is advised only if it fits the free budget", "[cache][admission]")
{
  column_admission policy(config(4000));
  CHECK(policy.advise("other", 0, 5000, object_size).ranges.empty());
  CHECK_FALSE(policy.advise("other", 0, 4000, object_size).ranges.empty());
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());  // budget now full
  CHECK(policy.advise("other", 0, 1000, object_size).ranges.empty());
}

TEST_CASE("a failed registration leaves nothing behind", "[cache][admission]")
{
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 4000};
  std::array<std::uint64_t, 2> const sizes{4000, 4000};
  for (std::size_t n = 1;; ++n) {
    column_admission policy(config(1 << 20));
    register_file(policy, "f0");  // so that some columns exist already
    bool failed = false;
    {
      cucascade::test::scoped_allocation_counter counter;
      counter.fail_at(n);
      try {
        policy.register_layout("f1", "u", columns, column_of_chunk, offsets, sizes);
      } catch (std::bad_alloc const&) {
        failed = true;
      }
      if (!failed) { break; }
    }
    INFO("allocation " << n);
    CHECK_FALSE(policy.has_layout("f1"));
    CHECK(policy.stats().size() == 2);
    // A retry registers the file, and its columns work.
    policy.register_layout("f1", "u", columns, column_of_chunk, offsets, sizes);
    CHECK_FALSE(policy.advise("f1", 4000, 4000, object_size).ranges.empty());
    CHECK(stat(policy, "u/b").admitted_footprint == 4000);
  }
}

static std::vector<std::uint64_t> footprints(column_admission const& policy)
{
  std::vector<std::uint64_t> out;
  for (auto const& s : policy.stats()) {
    out.push_back(s.admitted_footprint);
  }
  return out;
}

TEST_CASE("a failed admission or replacement admits and releases nothing", "[cache][admission]")
{
  // As in the replacement test above: b is admitted after a, sharing chunk 2, then c replaces both.
  std::vector<std::string> const columns{"a", "b", "c"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, 2500, 5000};
  std::array<std::uint64_t, 3> const sizes{2500, 2500, 4000};
  std::array<std::pair<std::uint64_t, std::uint64_t>, 2> const reads{{{2500, 2500}, {5000, 4000}}};
  // Fail each allocation of the first read, then each allocation of the second.
  for (std::size_t r = 0; r < reads.size(); ++r) {
    for (std::size_t n = 1;; ++n) {
      column_admission policy(config(5000));
      policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
      REQUIRE_FALSE(policy.advise("f1", 0, 2500, object_size).ranges.empty());
      REQUIRE(policy.advise("f1", 5000, 4000, object_size).ranges.empty());  // c rank 1
      for (std::size_t k = 0; k < r; ++k) {
        std::ignore = policy.advise("f1", reads[k].first, reads[k].second, object_size);
      }
      auto const before = footprints(policy);
      bool failed       = false;
      {
        cucascade::test::scoped_allocation_counter counter;
        counter.fail_at(n);
        try {
          std::ignore = policy.advise("f1", reads[r].first, reads[r].second, object_size);
        } catch (std::bad_alloc const&) {
          failed = true;
        }
      }
      if (!failed) { break; }
      INFO("read " << r << ", allocation " << n);
      CHECK(footprints(policy) == before);
      // The policy still works: c replaces a and b, and nothing else fits next to it.
      for (int i = 0; i < 3; ++i) {
        std::ignore = policy.advise("f1", 5000, 4000, object_size);
      }
      CHECK(footprints(policy) == std::vector<std::uint64_t>{0, 0, 4000});
      CHECK(policy.advise("f1", 2500, 2500, object_size).ranges.empty());
    }
  }
}

TEST_CASE("a read of one row group is charged only for that row group", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  // Column a in two row groups, each two chunks: [0, 2000) and [4000, 6000).
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 4> const column_of_chunk{0, 1, 0, 1};
  std::array<std::uint64_t, 4> const offsets{0, 2000, 4000, 6000};
  std::array<std::uint64_t, 4> const sizes{2000, 2000, 2000, 2000};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 4000, 2000, object_size).ranges.empty());
  CHECK(stat(policy, "t/a").admitted_footprint == 2000);
  REQUIRE_FALSE(policy.advise("f1", 0, 2000, object_size).ranges.empty());
  CHECK(stat(policy, "t/a").admitted_footprint == 4000);
}

TEST_CASE("a corrupt column chunk size is refused without sizing anything by it",
          "[cache][admission]")
{
  constexpr std::uint64_t huge = std::uint64_t{1} << 50;
  column_admission policy(config(1 << 20));
  std::vector<std::string> const columns{"a"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 1> const sizes{huge};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  cucascade::test::scoped_allocation_counter counter;
  CHECK(policy.advise("f1", 0, 4000, huge).ranges.empty());
  CHECK(counter.count() < 16);  // nothing per chunk of the corrupt size
  CHECK(stat(policy, "t/a").refused == 4000);
}

TEST_CASE("a recorded read counts towards the rank but is not admitted", "[cache][admission]")
{
  column_admission policy(config(1 << 20));
  register_file(policy, "f1");
  policy.record("f1", 0, 2000, object_size);
  policy.record("f1", 3000, 2000, object_size);  // 1000 bytes of a, 1000 of b
  policy.record("other", 0, 2000, object_size);  // unregistered: nothing to count
  CHECK(stat(policy, "t/a").requested == 3000);
  CHECK(stat(policy, "t/b").requested == 1000);
  CHECK(stat(policy, "t/a").admitted == 0);
  CHECK(stat(policy, "t/a").admitted_footprint == 0);
}

TEST_CASE("replacing a column lists the chunks it released", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  register_file(policy, "f2");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());  // a in f1, rank 0.5
  CHECK(policy.advise("f2", 4000, 4000, object_size).ranges.empty());       // b rank 0.5: not 1.5 x
  auto const advice = policy.advise("f2", 4000, 4000, object_size);         // b rank 1 > 1.5 x 0.5
  REQUIRE_FALSE(advice.ranges.empty());
  REQUIRE(advice.released.size() == 1);
  CHECK(advice.released[0].path == "f1");
  REQUIRE(advice.released[0].ranges.size() == 1);
  CHECK(advice.released[0].ranges[0].offset() == 0);
  CHECK(advice.released[0].ranges[0].size() == 4000);
}

TEST_CASE("a forgotten layout releases its pieces and can be registered again",
          "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());
  auto const released = policy.forget_layout("f1");
  REQUIRE(released.size() == 1);
  CHECK(released[0].offset() == 0);
  CHECK(released[0].size() == 4000);
  CHECK_FALSE(policy.has_layout("f1"));
  CHECK(stat(policy, "t/a").registered == 0);
  CHECK(stat(policy, "t/a").admitted_footprint == 0);
  CHECK(policy.forget_layout("f1").empty());

  // The new version's layout takes effect, and its columns fit the whole budget again.
  std::vector<std::string> const columns{"b"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 1> const sizes{4000};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());
  CHECK(stat(policy, "t/b").admitted_footprint == 4000);
}

TEST_CASE("a column chunk smaller than min_chunk_bytes is not registered", "[cache][admission]")
{
  auto cfg            = config(1 << 20);
  cfg.min_chunk_bytes = 1000;
  column_admission policy(cfg);
  // "s" is too small to be advised, so it is neither ranked nor cached.
  std::vector<std::string> const columns{"a", "s"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 4000};
  std::array<std::uint64_t, 2> const sizes{4000, 999};
  policy.register_layout("f1", "t", columns, column_of_chunk, offsets, sizes);
  policy.record("f1", 4000, 999, object_size);
  CHECK(stat(policy, "t/s").registered == 0);
  CHECK(stat(policy, "t/s").requested == 0);
  CHECK(stat(policy, "t/a").registered == 4000);
}

TEST_CASE("advise passes the released chunks to its callback", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  register_file(policy, "f2");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size).ranges.empty());
  std::vector<std::pair<std::string, std::vector<cucascade::io::byte_range>>> seen;
  auto const record = [&](std::string const& path,
                          std::string const& /*version*/,
                          std::span<cucascade::io::byte_range const> ranges) {
    seen.emplace_back(path, std::vector<cucascade::io::byte_range>(ranges.begin(), ranges.end()));
  };
  CHECK(policy.advise("f2", 4000, 4000, object_size, record).ranges.empty());
  CHECK(seen.empty());
  REQUIRE_FALSE(policy.advise("f2", 4000, 4000, object_size, record).ranges.empty());
  REQUIRE(seen.size() == 1);
  CHECK(seen[0].first == "f1");
  REQUIRE(seen[0].second.size() == 1);
  CHECK(seen[0].second[0].offset() == 0);
  CHECK(seen[0].second[0].size() == 4000);
}

TEST_CASE("a layout registered before any version describes the first one", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  CHECK(policy.adopt_version("f1", "v1", {}).released.empty());
  CHECK(policy.has_layout("f1"));
  CHECK_FALSE(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());
}

TEST_CASE("a new version forgets the layout of the old one", "[cache][admission]")
{
  column_admission policy(config(4000));
  REQUIRE(policy.adopt_version("f1", "v1", {}).released.empty());
  register_file(policy, "f1");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());

  auto const forgotten = policy.adopt_version("f1", "v2", {});
  CHECK(forgotten.version == "v1");
  REQUIRE(forgotten.released.size() == 1);
  CHECK(forgotten.released[0].offset() == 0);
  CHECK(forgotten.released[0].size() == 4000);
  CHECK_FALSE(policy.has_layout("f1"));

  // A reader of the old version gets no advice, before and after the new layout is registered.
  CHECK(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());
  register_file(policy, "f1");
  CHECK(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());
  CHECK_FALSE(policy.advise("f1", 0, 4000, object_size, {}, "v2").ranges.empty());

  // A read of the old version that fails now keeps the new version's layout.
  CHECK(policy.forget_layout("f1", "v1").empty());
  CHECK(policy.has_layout("f1"));
  CHECK(policy.forget_layout("f1", "v2").size() == 1);
  CHECK_FALSE(policy.has_layout("f1"));
}

TEST_CASE("a stale handle does not replace the version a newer open recorded", "[cache][admission]")
{
  column_admission policy(config(4000));
  REQUIRE(policy.adopt_version("f1", "v2", {}).released.empty());
  register_file(policy, "f1");
  CHECK(policy.adopt_version("f1", "v1", [] { return false; }).released.empty());
  CHECK(policy.has_layout("f1"));
  CHECK_FALSE(policy.advise("f1", 0, 4000, object_size, {}, "v2").ranges.empty());
  CHECK(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());
}

TEST_CASE("released chunks carry the version of their layout", "[cache][admission]")
{
  column_admission policy(config(4000));
  REQUIRE(policy.adopt_version("f1", "v1", {}).released.empty());
  register_file(policy, "f1");
  register_file(policy, "f2");
  REQUIRE_FALSE(policy.advise("f1", 0, 4000, object_size, {}, "v1").ranges.empty());
  CHECK(policy.advise("f2", 4000, 4000, object_size).ranges.empty());
  auto const advice = policy.advise("f2", 4000, 4000, object_size);
  REQUIRE(advice.released.size() == 1);
  CHECK(advice.released[0].path == "f1");
  CHECK(advice.released[0].version == "v1");
}

TEST_CASE("settle lowers what a replacement released after the advice", "[cache][admission]")
{
  column_admission policy(config(4000));
  register_file(policy, "f1");
  register_file(policy, "f2");
  std::vector<std::pair<std::string, std::vector<cucascade::io::byte_range>>> seen;
  auto const record = [&](std::string const& path,
                          std::string const& /*version*/,
                          std::span<cucascade::io::byte_range const> ranges) {
    seen.emplace_back(path, std::vector<cucascade::io::byte_range>(ranges.begin(), ranges.end()));
  };

  // Nothing was released since the advice: settle does nothing.
  auto const advice = policy.advise("f1", 0, 4000, object_size);
  REQUIRE_FALSE(advice.ranges.empty());
  policy.settle("f1", advice, record);
  CHECK(seen.empty());

  // Another read replaces a before this one raised its chunks: settle lowers them.
  CHECK(policy.advise("f2", 4000, 4000, object_size).ranges.empty());
  auto const replacing = policy.advise("f2", 4000, 4000, object_size);
  REQUIRE_FALSE(replacing.ranges.empty());
  policy.settle("f1", advice, record);
  REQUIRE(seen.size() == 1);
  CHECK(seen[0].first == "f1");
  REQUIRE(seen[0].second.size() == 1);
  CHECK(seen[0].second[0].offset() == 0);
  CHECK(seen[0].second[0].size() == 4000);

  // The replacing read's own chunks stay admitted: its release came before its advice.
  seen.clear();
  policy.settle("f2", replacing, record);
  CHECK(seen.empty());
}
