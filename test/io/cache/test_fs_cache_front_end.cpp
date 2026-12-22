/*
 * Copyright 2026, cuCascade Contributors.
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

// The cache's front end without I/O: fadvise, prepare, pin, insert, on a cache with no ioctx.

#include "utils/test_memory_resources.hpp"

#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/file/hints.hpp>
#include <cucascade/io/object_identity.hpp>
#include <cucascade/io/range.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <catch2/catch_all.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {

using cucascade::io::range;
using cucascade::io::cache::cache_handle;
using cucascade::io::cache::chunk_view;
using cucascade::io::cache::fs_cache;
using cucascade::io::cache::prepare_result;
using cucascade::io::file::file_identity;

constexpr std::size_t chunk     = 64UL << 10;
constexpr std::size_t file_size = 10 * chunk + 1234;  // its last chunk is short

/// A cache over one HOST arena of @p chunks chunks, with no ioctx.
struct front_end {
  explicit front_end(std::size_t chunks = 64)
    : memory(std::vector<cucascade::memory::memory_space_config>{
        cucascade::test::malloc_host_space_config(0, chunks * chunk, chunk, 4)}),
      cache(memory, nullptr, config(), nullptr)
  {
  }

  [[nodiscard]] static cucascade::io::cache::config config()
  {
    cucascade::io::cache::config cfg;
    cfg.mode     = cucascade::io::cache::cache_mode::cucs;
    cfg.eviction = cucascade::io::cache::eviction_policy::lru;
    cfg.apply_mode();
    return cfg;
  }

  cucascade::memory::memory_reservation_manager memory;
  fs_cache cache;
};

[[nodiscard]] file_identity file(std::string version = "v1")
{
  file_identity id;
  id.uri        = "s3://bucket/table.parquet";
  id.id.kind    = cucascade::io::identity_kind::object_tag;
  id.id.size    = file_size;
  id.id.version = std::move(version);
  return id;
}

/// The byte a file holds at @p offset.
[[nodiscard]] std::uint8_t byte_at(std::size_t offset)
{
  return static_cast<std::uint8_t>((offset * 131) ^ (offset >> 9));
}

/// What a reader does with the fills of @p handle: the file's bytes into each.
void read_fills(cache_handle const& handle)
{
  for (auto const& fill : handle.fills()) {
    for (std::size_t i = 0; i < fill.size; ++i) {
      fill.data[i] = byte_at(fill.offset + i);
    }
  }
}

[[nodiscard]] bool holds_file(std::span<chunk_view const> views)
{
  for (auto const& view : views) {
    for (std::size_t i = 0; i < view.size; ++i) {
      if (view.data[i] != byte_at(view.offset + i)) { return false; }
    }
  }
  return true;
}

[[nodiscard]] std::size_t bytes_of(std::span<chunk_view const> views)
{
  std::size_t bytes = 0;
  for (auto const& view : views) {
    bytes += view.size;
  }
  return bytes;
}

}  // namespace

TEST_CASE("a job fills the chunks it prepared and the next job finds them cached",
          "[cache][front_end]")
{
  front_end f;
  // Two whole chunks, and the short tail of the file.
  std::array<range, 2> const ranges{range{2 * chunk, 2 * chunk}, range{10 * chunk, 5000}};
  auto const wanted = 2 * chunk + 1234;

  {
    auto first = f.cache.fadvise(file(), ranges, -1);
    REQUIRE(first);
    REQUIRE(f.cache.prepare(first, false) == prepare_result::prepared);
    CHECK(f.cache.pin(first) == wanted);
    CHECK(first.hits().empty());
    CHECK(first.unbacked_bytes() == 0);
    REQUIRE(first.fills().size() == 3);
    CHECK(bytes_of(first.fills()) == wanted);  // the tail's fill ends with the file

    read_fills(first);
    f.cache.insert(first, true);
    CHECK(first.fills().empty());
    REQUIRE(first.hits().size() == 3);
    CHECK(first.hits()[0].offset == 2 * chunk);
    CHECK(first.hits()[2].offset == 10 * chunk);
    CHECK(holds_file(first.hits()));
  }

  // Nothing to read, and nothing to prepare.
  auto second = f.cache.fadvise(file(), ranges, -1);
  CHECK(f.cache.pin(second) == 0);
  CHECK(second.fills().empty());
  CHECK(bytes_of(second.hits()) == wanted);
  CHECK(holds_file(second.hits()));
}

TEST_CASE("a chunk without memory is the caller's to read around", "[cache][front_end]")
{
  front_end f;
  std::array<range, 1> const ranges{range{0, 3 * chunk}};
  auto handle = f.cache.fadvise(file(), ranges, -1);
  // Not prepared: there is no memory to claim.
  CHECK(f.cache.pin(handle) == 3 * chunk);
  CHECK(handle.unbacked_bytes() == 3 * chunk);
  CHECK(handle.hits().empty());
  CHECK(handle.fills().empty());
  f.cache.insert(handle, true);  // nothing claimed, nothing published

  // Prepared since: the same handle claims them on its next look.
  REQUIRE(f.cache.prepare(handle, false) == prepare_result::prepared);
  CHECK(f.cache.pin(handle) == 3 * chunk);
  CHECK(handle.unbacked_bytes() == 0);
  CHECK(handle.fills().size() == 3);
}

TEST_CASE("two jobs want one chunk: one fills it and the other reads around it",
          "[cache][front_end]")
{
  front_end f;
  std::array<range, 1> const ranges{range{chunk, chunk}};
  auto filler = f.cache.fadvise(file(), ranges, -1);
  auto other  = f.cache.fadvise(file(), ranges, -1);
  REQUIRE(f.cache.prepare(filler, false) == prepare_result::prepared);
  CHECK(f.cache.pin(filler) == chunk);
  REQUIRE(filler.fills().size() == 1);

  // Being filled: neither a hit nor a claim for the second job.
  CHECK(f.cache.pin(other) == chunk);
  CHECK(other.unbacked_bytes() == chunk);
  CHECK(other.fills().empty());

  read_fills(filler);
  f.cache.insert(filler, true);
  // Published: the second job's next look finds it.
  CHECK(f.cache.pin(other) == 0);
  CHECK(holds_file(other.hits()));
}

TEST_CASE("a read that failed, or was given up, publishes nothing", "[cache][front_end]")
{
  front_end f;
  std::array<range, 1> const ranges{range{4 * chunk, 2 * chunk}};

  SECTION("failed")
  {
    auto handle = f.cache.fadvise(file(), ranges, -1);
    REQUIRE(f.cache.prepare(handle, false) == prepare_result::prepared);
    CHECK(f.cache.pin(handle) == 2 * chunk);
    f.cache.insert(handle, false);
    CHECK(handle.fills().empty());
    CHECK(handle.hits().empty());
    // The chunks kept their memory: the same job can try again.
    CHECK(f.cache.pin(handle) == 2 * chunk);
    CHECK(handle.fills().size() == 2);
  }

  SECTION("given up while the read still held its claims")
  {
    std::shared_ptr<void const> read;
    {
      auto handle = f.cache.fadvise(file(), ranges, -1);
      REQUIRE(f.cache.prepare(handle, false) == prepare_result::prepared);
      CHECK(f.cache.pin(handle) == 2 * chunk);
      read = handle.pins();
    }
    // The claims are the read's until it lets go: nobody else may fill them.
    auto next = f.cache.fadvise(file(), ranges, -1);
    CHECK(f.cache.pin(next) == 2 * chunk);
    CHECK(next.fills().empty());
    read.reset();
    CHECK(f.cache.pin(next) == 2 * chunk);
    CHECK(next.fills().size() == 2);
  }

  // Nothing was published either way.
  auto after = f.cache.fadvise(file(), ranges, -1);
  CHECK(f.cache.pin(after) == 2 * chunk);
  CHECK(after.hits().empty());
}

TEST_CASE("pinned chunks stay while a copy holds them and go under pressure once it lets go",
          "[cache][front_end]")
{
  front_end f;
  std::array<range, 1> const ranges{range{0, 4 * chunk}};
  std::shared_ptr<void const> copy;
  {
    auto handle = f.cache.fadvise(file(), ranges, -1);
    REQUIRE(f.cache.prepare(handle, false) == prepare_result::prepared);
    CHECK(f.cache.pin(handle) == 4 * chunk);
    read_fills(handle);
    f.cache.insert(handle, true);
    copy = handle.pins();
  }
  using cucascade::io::cache::reclaim_mode;
  CHECK(f.cache.reclaim(reclaim_mode::forced, 4 * chunk) == 0);
  copy.reset();
  CHECK(f.cache.reclaim(reclaim_mode::forced, 4 * chunk) == 4 * chunk);

  auto after = f.cache.fadvise(file(), ranges, -1);
  CHECK(f.cache.pin(after) == 4 * chunk);
  CHECK(after.hits().empty());
}

TEST_CASE("another version of a file shares nothing with the one cached", "[cache][front_end]")
{
  front_end f;
  std::array<range, 1> const ranges{range{0, chunk}};
  {
    auto handle = f.cache.fadvise(file("v1"), ranges, -1);
    REQUIRE(f.cache.prepare(handle, false) == prepare_result::prepared);
    CHECK(f.cache.pin(handle) == chunk);
    read_fills(handle);
    f.cache.insert(handle, true);
  }
  auto same = f.cache.fadvise(file("v1"), ranges, -1);
  CHECK(f.cache.pin(same) == 0);
  auto newer = f.cache.fadvise(file("v2"), ranges, -1);
  CHECK(f.cache.pin(newer) == chunk);
  CHECK(newer.hits().empty());
}
