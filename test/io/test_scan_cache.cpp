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

#include <cucascade/io/scan_cache.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cucascade::io::scan_cache;
using cucascade::io::scan_cache_config;

/// A small cache against an endpoint that nothing listens on: creating it pins host memory but
/// makes no request.
scan_cache_config small_cache()
{
  scan_cache_config config{.cache_bytes = 256UL << 20};
  config.object_store.endpoint   = "http://127.0.0.1:9";
  config.object_store.region     = "us-east-1";
  config.object_store.access_key = "test";
  config.object_store.secret_key = "test";
  return config;
}

void register_two_columns(scan_cache& cache, std::string const& path)
{
  std::vector<std::string> const columns{"a", "b"};
  std::array<std::uint32_t, 2> const column_of_chunk{0, 1};
  std::array<std::uint64_t, 2> const offsets{0, 4000};
  std::array<std::uint64_t, 2> const sizes{4000, 4000};
  cache.register_layout(path, "s3://bucket/t", columns, column_of_chunk, offsets, sizes);
}

}  // namespace

TEST_CASE("a scan cache needs a size", "[cache][scan_cache]")
{
  scan_cache_config options = small_cache();
  options.cache_bytes       = 0;
  CHECK_THROWS_AS(scan_cache(options), std::invalid_argument);
}

TEST_CASE("a scan cache rejects a chunk size the cache cannot use", "[cache][scan_cache]")
{
  // Zero, not a power of two, and larger than the largest cache chunk (64 MiB).
  for (std::size_t block_bytes :
       {std::size_t{0}, std::size_t{12} << 10, std::size_t{3} << 20, std::size_t{128} << 20}) {
    scan_cache_config options = small_cache();
    options.block_bytes       = block_bytes;
    CHECK_THROWS_AS(scan_cache(options), std::invalid_argument);
  }
  scan_cache_config largest = small_cache();
  largest.block_bytes       = std::size_t{64} << 20;
  CHECK_NOTHROW(scan_cache(largest));
}

TEST_CASE("a scan cache must hold at least one block", "[cache][scan_cache]")
{
  scan_cache_config options = small_cache();
  options.cache_bytes       = 128UL << 10;
  CHECK_THROWS_AS(scan_cache(options), std::invalid_argument);
  options.cache_bytes = options.block_bytes;
  CHECK_NOTHROW(scan_cache(options));
}

TEST_CASE("a scan cache rejects an eviction batch of zero", "[cache][scan_cache]")
{
  scan_cache_config options = small_cache();
  options.eviction_batch    = 0.0;
  CHECK_THROWS_AS(scan_cache(options), std::invalid_argument);
}

TEST_CASE("a scan cache rejects fractions outside [0, 1]", "[cache][scan_cache]")
{
  for (double bad : {-0.1, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    scan_cache_config threshold  = small_cache();
    threshold.eviction_threshold = bad;
    CHECK_THROWS_AS(scan_cache(threshold), std::invalid_argument);
    scan_cache_config batch = small_cache();
    batch.eviction_batch    = bad;
    CHECK_THROWS_AS(scan_cache(batch), std::invalid_argument);
    scan_cache_config budget = small_cache();
    budget.admission_budget  = bad;
    CHECK_THROWS_AS(scan_cache(budget), std::invalid_argument);
  }
}

TEST_CASE("a registered layout shows up in the column statistics", "[cache][scan_cache]")
{
  // Column chunks smaller than min_advise_bytes are not registered.
  auto config             = small_cache();
  config.min_advise_bytes = 1000;
  scan_cache cache(config);
  CHECK(cache.stats().empty());
  register_two_columns(cache, "s3://bucket/t/f1.parquet");

  auto const stats = cache.stats();
  REQUIRE(stats.size() == 2);
  CHECK(stats[0].table == "s3://bucket/t");
  CHECK(stats[0].column == "a");
  CHECK(stats[0].registered == 4000);
  CHECK(stats[0].requested == 0);
  CHECK(stats[1].table == "s3://bucket/t");
  CHECK(stats[1].column == "b");
}

TEST_CASE("a malformed layout is rejected", "[cache][scan_cache]")
{
  scan_cache cache(small_cache());
  std::vector<std::string> const columns{"a"};
  std::array<std::uint32_t, 1> const column_of_chunk{3};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 1> const sizes{10};
  CHECK_THROWS_AS(
    cache.register_layout("s3://bucket/t/f.parquet", "t", columns, column_of_chunk, offsets, sizes),
    std::invalid_argument);
  CHECK(cache.stats().empty());
}

TEST_CASE("the summary reports the prefetching cache", "[cache][scan_cache]")
{
  scan_cache cache(small_cache());
  CHECK(cache.summary().starts_with("fs_cache:"));
}

TEST_CASE("the cache can be placed on a NUMA node or left to the driver", "[cache][scan_cache]")
{
  for (int node : {0, -1}) {
    scan_cache_config options = small_cache();
    options.numa_node         = node;
    scan_cache cache(options);
    CHECK(cache.stats().empty());
  }
}

TEST_CASE("a scan cache can be created again after one is destroyed", "[cache][scan_cache]")
{
  {
    scan_cache first(small_cache());
  }
  scan_cache second(small_cache());
  CHECK(second.stats().empty());
}

TEST_CASE("column chunks smaller than min_advise_bytes are not registered", "[cache][scan_cache]")
{
  scan_cache cache(small_cache());  // the default min_advise_bytes is 256 KiB
  register_two_columns(cache, "s3://bucket/t/f1.parquet");
  auto const stats = cache.stats();
  REQUIRE(stats.size() == 2);
  CHECK(std::ranges::all_of(stats, [](auto const& s) { return s.registered == 0; }));
}
