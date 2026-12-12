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

// Read fusion: a backend whose reads are round trips (REST) asks the cache to
// hand over runs of adjacent chunks as one slice (io_context::read_fusion), so a
// run costs a few large GETs instead of one GET per 1 MiB cache chunk.
//
// These tests drive the real fs_cache and the real REST reactor against a
// loopback S3 server and assert on what reaches the wire: how many GETs, which
// byte ranges, and that every destination holds the right bytes.  Most cases give
// the reactor a single connection, so it always reads in its largest GETs and the
// expected ranges do not depend on timing; the cases about spare connections say so.

#include "cache_test_fixture.hpp"
#include "io/cache/controlled_reactor.hpp"
#include "io/rest/loopback_range_server.hpp"
#include "io/rest/mock_authorizer.hpp"
#include "launched_read.hpp"
#include "utils/test_memory_resources.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/config.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using cucascade::io::datasource;
using cucascade::io::read_fusion_hint;
using cucascade::io::slice;
using cucascade::io::cache::prefetch_result;
using cucascade::io::rest::rest_ioctx;
using cucascade::io::rest::rest_reactor;
using cucascade::test::identity_cache_config;
using cucascade::test::identity_memory;
using cucascade::test::list_capable_mock_authorizer;
using cucascade::test::loopback_range_server;
using cucascade::test::range_fault_policy;

constexpr std::size_t KiB          = 1UL << 10;
constexpr std::size_t MiB          = 1UL << 20;
constexpr std::size_t chunk_bytes  = cucascade::test::controlled_chunk_bytes;
constexpr std::size_t object_bytes = 12 * MiB;
constexpr std::size_t large_bytes  = 64 * MiB;  // the latency comparison's object
constexpr char const* object_uri   = "s3://bucket/object.bin";

/// A server that names the object's version, so every open of it shares one cache generation.
range_fault_policy tagged()
{
  range_fault_policy fault;
  fault.successful_head_etag = "\"v1\"";
  fault.successful_get_etag  = "\"v1\"";
  return fault;
}

std::vector<std::uint8_t> object_content(std::size_t size = object_bytes)
{
  std::vector<std::uint8_t> bytes(size);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    // Period 251 (prime): no two chunks, and no two ranges at different offsets, look alike.
    bytes[i] = static_cast<std::uint8_t>((i % 251U) ^ ((i >> 20U) * 37U));
  }
  return bytes;
}

struct wire_range {
  std::size_t offset;
  std::size_t size;
  bool operator==(wire_range const&) const = default;
};

std::ostream& operator<<(std::ostream& out, wire_range const& r)
{
  return out << "[" << r.offset << ", +" << r.size << ")";
}

/// The byte ranges of the GETs the server saw from request number @p from on, by offset.
std::vector<wire_range> wire_ranges(loopback_range_server const& server, std::size_t from = 0)
{
  std::vector<wire_range> result;
  auto const requests = server.get_requests();
  for (std::size_t i = from; i < requests.size(); ++i) {
    REQUIRE(requests[i].ranges.size() == 1);
    auto const& header = requests[i].ranges.front();  // "bytes=<first>-<last>"
    auto const equals  = header.find('=');
    auto const dash    = header.find('-', equals);
    REQUIRE(equals != std::string::npos);
    REQUIRE(dash != std::string::npos);
    auto const first = std::stoull(header.substr(equals + 1, dash - equals - 1));
    auto const last  = std::stoull(header.substr(dash + 1));
    result.push_back({first, last - first + 1});
  }
  std::ranges::sort(result, {}, &wire_range::offset);
  return result;
}

struct fusion_options {
  std::size_t min_segment{4 * MiB};
  std::size_t max_segment{4 * MiB};
  bool fuse{true};
  std::size_t merge_gap{512 * KiB};
  std::size_t n_reactors{1};
  /// One connection: the reactor then has no connection to spare and reads every slice in
  /// the largest GETs its segment size allows, whatever the backlog.
  std::size_t max_connections{1};
  /// Each connection pins 1 MiB of staging, so a large pool needs a larger HOST space.
  std::size_t host_bytes{256 * MiB};
};

/// A REST ioctx on a loopback server with the cache over the HOST space.  By default one
/// reactor with one connection and GETs of at most 4 MiB.
struct fusion_fixture {
  explicit fusion_fixture(loopback_range_server const& server, fusion_options options = {})
    : memory(identity_memory(1.0, options.host_bytes))
  {
    auto* host = memory->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
    REQUIRE(host != nullptr);
    cucascade::io::rest::config cfg{};
    cfg.request_timeout_s       = 5;
    cfg.tls_verify              = false;
    cfg.max_connections         = options.max_connections;
    cfg.max_retry_attempts      = 2;
    cfg.max_auth_retry_attempts = 1;
    cfg.retry_backoff_base      = 1ms;
    cfg.retry_jitter            = 0ms;
    cfg.honor_retry_after       = false;
    cfg.min_segment_bytes       = options.min_segment;
    cfg.max_segment_bytes       = options.max_segment;
    cfg.merge_max_gap           = options.merge_gap;
    cfg.fuse_cache_reads        = options.fuse;
    auto authorizer             = std::make_shared<list_capable_mock_authorizer>(server.endpoint());
    auto reactor_context        = std::make_shared<rest_reactor::reactor_context>(
      cfg,
      std::move(authorizer),
      const_cast<cucascade::memory::memory_space*>(host)
        ->get_memory_resource_of<cucascade::memory::Tier::HOST>());
    context = std::make_shared<rest_ioctx>(options.n_reactors, std::move(reactor_context));
    context->start();
    context->initialize_cache(*memory, identity_cache_config(), nullptr);
    REQUIRE(context->cache() != nullptr);
    REQUIRE(context->cache()->chunk_size() == chunk_bytes);
  }

  ~fusion_fixture()
  {
    if (context) {
      context->shutdown_cache();
      context->shutdown();
    }
  }

  fusion_fixture(fusion_fixture const&)            = delete;
  fusion_fixture& operator=(fusion_fixture const&) = delete;

  [[nodiscard]] std::unique_ptr<datasource> open()
  {
    return cucascade::io::open_datasource(context, object_uri);
  }

  std::unique_ptr<cucascade::memory::memory_reservation_manager> memory;
  std::shared_ptr<rest_ioctx> context;
};

/// Hint [offset, offset + size) and attach buffers to its chunks, without reading them.
void stage(datasource& source, std::size_t offset, std::size_t size)
{
  cucascade::test::advise_range(source, offset, size);
  REQUIRE(source.prepare_prefetch(false) == cucascade::io::prepare_result::prepared);
}

/// Prefetch what @p source was staged for and wait for it.
prefetch_result prefetch(datasource& source)
{
  auto done      = std::make_shared<std::promise<prefetch_result>>();
  auto completed = done->get_future();
  REQUIRE(source.prefetch_async([done](prefetch_result result) noexcept {
    done->set_value(result);
  }) == cucascade::io::prefetch_refusal::issued);
  REQUIRE(completed.wait_for(10s) == std::future_status::ready);
  return completed.get();
}

std::vector<std::uint8_t> host_bytes(datasource& source, std::size_t offset, std::size_t size)
{
  std::vector<std::uint8_t> bytes(size);
  REQUIRE(source.host_read(offset, size, bytes.data()) == size);
  return bytes;
}

std::vector<std::uint8_t> expected(std::vector<std::uint8_t> const& content,
                                   std::size_t offset,
                                   std::size_t size)
{
  return {content.begin() + static_cast<std::ptrdiff_t>(offset),
          content.begin() + static_cast<std::ptrdiff_t>(offset + size)};
}

/// One device destination per range, as a parquet scan allocates one per column chunk.
struct device_read {
  explicit device_read(std::vector<wire_range> wanted) : ranges(std::move(wanted))
  {
    buffers.reserve(ranges.size());
    for (auto const& r : ranges) {
      buffers.emplace_back(r.size, stream);
      slices.emplace_back(r.offset, r.size, static_cast<std::uint8_t*>(buffers.back().data()));
    }
  }

  void run(datasource& source)
  {
    std::size_t total = 0;
    for (auto const& r : ranges) {
      total += r.size;
    }
    auto read = cucascade::test::launched(source.device_read_ranges_async(slices, stream));
    REQUIRE(read.wait_for(10s) == std::future_status::ready);
    REQUIRE(read.get() == total);
    stream.synchronize();
  }

  void check(std::vector<std::uint8_t> const& content) const
  {
    for (std::size_t i = 0; i < ranges.size(); ++i) {
      std::vector<std::uint8_t> got(ranges[i].size);
      REQUIRE(cudaMemcpy(got.data(), buffers[i].data(), got.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      INFO("range " << i << " at " << ranges[i].offset);
      CHECK(got == expected(content, ranges[i].offset, ranges[i].size));
    }
  }

  rmm::cuda_stream stream;
  std::vector<wire_range> ranges;
  std::vector<rmm::device_buffer> buffers;
  std::vector<slice> slices;
};

}  // namespace

TEST_CASE("read_fusion_hint cuts a run for the reactors of a read", "[cache][fusion]")
{
  read_fusion_hint const off{};
  CHECK_FALSE(off.enabled());
  CHECK(off.slice_bytes(64 * MiB) == 64 * MiB);

  read_fusion_hint const hint{
    .max_bytes = 16 * MiB, .min_bytes = 4 * MiB, .fan_out = 2, .scatter = true};
  CHECK(hint.enabled());
  CHECK(hint.slice_bytes(0) == 0);
  // Too small to give two reactors a minimal GET each: one slice.
  CHECK(hint.slice_bytes(1 * MiB) == 1 * MiB);
  CHECK(hint.slice_bytes(6 * MiB) == 6 * MiB);
  // Two reactors, a slice each.
  CHECK(hint.slice_bytes(8 * MiB) == 4 * MiB);
  CHECK(hint.slice_bytes(16 * MiB) == 8 * MiB);
  CHECK(hint.slice_bytes(32 * MiB) == 16 * MiB);
  // Past that, slices of at most one maximal GET.
  CHECK(hint.slice_bytes(64 * MiB) == 16 * MiB);
  CHECK(hint.slice_bytes(65 * MiB) <= 16 * MiB);
  // An even number of slices, so two reactors get the same bytes.
  CHECK(hint.slice_count(40 * MiB) == 4);
  CHECK(hint.slice_count(70 * MiB) == 6);
  CHECK(hint.slice_count(6 * MiB) == 1);

  read_fusion_hint const single{.max_bytes = 16 * MiB, .min_bytes = 4 * MiB, .fan_out = 1};
  CHECK(single.slice_bytes(16 * MiB) == 16 * MiB);
  CHECK(single.slice_bytes(17 * MiB) <= 16 * MiB);
}

TEST_CASE("a prefetch of adjacent chunks is fetched with segment-sized GETs",
          "[cache][fusion][rest]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());

  SECTION("fused")
  {
    fusion_fixture fixture(server);
    auto source = fixture.open();
    stage(*source, 0, 8 * MiB);
    auto const before = server.get_count();
    auto const result = prefetch(*source);
    CHECK(result.ok);
    CHECK(result.covered);
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 4 * MiB}, {4 * MiB, 4 * MiB}});
    // Every chunk was published: reading them back issues nothing.
    CHECK(host_bytes(*source, 0, 8 * MiB) == expected(content, 0, 8 * MiB));
    CHECK(server.get_count() == before + 2);
  }

  SECTION("not fused when the backend opts out")
  {
    fusion_fixture fixture(server, {.fuse = false});
    auto source = fixture.open();
    stage(*source, 0, 8 * MiB);
    auto const before = server.get_count();
    CHECK(prefetch(*source).ok);
    CHECK(server.get_count() == before + 8);
    CHECK(host_bytes(*source, 0, 8 * MiB) == expected(content, 0, 8 * MiB));
  }

  SECTION("a run ends at a chunk that is already resident")
  {
    fusion_fixture fixture(server);
    auto resident = fixture.open();
    stage(*resident, 2 * MiB, 1 * MiB);
    CHECK(prefetch(*resident).ok);

    auto source = fixture.open();
    stage(*source, 0, 5 * MiB);
    auto const before = server.get_count();
    auto const result = prefetch(*source);
    CHECK(result.ok);
    CHECK(result.covered);
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 2 * MiB}, {3 * MiB, 2 * MiB}});
    CHECK(host_bytes(*source, 0, 5 * MiB) == expected(content, 0, 5 * MiB));
    CHECK(server.get_count() == before + 2);
  }

  SECTION("ranges that do not touch stay separate")
  {
    fusion_fixture fixture(server);
    auto source = fixture.open();
    // [100 KiB, 300 KiB) and [9 MiB + 100 KiB, 10 MiB): two partly filled chunks far apart.
    std::array<cudf::io::text::byte_range_info, 2> ranges{
      cudf::io::text::byte_range_info{static_cast<std::int64_t>(100 * KiB),
                                      static_cast<std::int64_t>(200 * KiB)},
      cudf::io::text::byte_range_info{static_cast<std::int64_t>(9 * MiB + 100 * KiB),
                                      static_cast<std::int64_t>(MiB - 100 * KiB)}};
    source->fadvise(ranges, 0);
    REQUIRE(source->prepare_prefetch(false) == cucascade::io::prepare_result::prepared);
    auto const before = server.get_count();
    CHECK(prefetch(*source).ok);
    CHECK(server.get_count() == before + 2);
    CHECK(host_bytes(*source, 100 * KiB, 200 * KiB) == expected(content, 100 * KiB, 200 * KiB));
    CHECK(host_bytes(*source, 9 * MiB + 100 * KiB, MiB - 100 * KiB) ==
          expected(content, 9 * MiB + 100 * KiB, MiB - 100 * KiB));
    CHECK(server.get_count() == before + 2);
  }
}

TEST_CASE("fusion steps aside while the reactor has connections to spare", "[cache][fusion][rest]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());

  SECTION("a prefetch is read chunk by chunk on idle connections")
  {
    // 8 MiB queued and 8 free connections: a chunk each, exactly as without fusion.
    fusion_fixture fixture(server, {.max_connections = 8});
    auto source = fixture.open();
    stage(*source, 0, 8 * MiB);
    auto const before = server.get_count();
    CHECK(prefetch(*source).ok);
    auto const gets = wire_ranges(server, before);
    REQUIRE(gets.size() == 8);
    for (std::size_t i = 0; i < gets.size(); ++i) {
      CHECK(gets[i] == wire_range{i * MiB, 1 * MiB});
    }
    CHECK(host_bytes(*source, 0, 8 * MiB) == expected(content, 0, 8 * MiB));
  }

  SECTION("and in larger GETs as connections run short")
  {
    // 8 MiB and two connections per reactor: more than a chunk per connection, so the GETs
    // grow past one chunk.  How far depends on how many reactors share the run.
    fusion_fixture fixture(server, {.max_connections = 2});
    auto source = fixture.open();
    stage(*source, 0, 8 * MiB);
    auto const before = server.get_count();
    CHECK(prefetch(*source).ok);
    auto const gets = wire_ranges(server, before);
    CHECK(gets.size() < 8);
    std::size_t next = 0;
    for (auto const& get : gets) {
      CHECK(get.offset == next);
      CHECK(get.size > 1 * MiB);
      CHECK(get.size <= 4 * MiB);
      next = get.offset + get.size;
    }
    CHECK(next == 8 * MiB);
    CHECK(host_bytes(*source, 0, 8 * MiB) == expected(content, 0, 8 * MiB));
  }

  SECTION("a miss bridges no gap while every range can have its own connection")
  {
    fusion_fixture fixture(server, {.max_connections = 8});
    auto source = fixture.open();
    device_read read(
      {{1 * MiB, 200 * KiB}, {1 * MiB + 600 * KiB, 200 * KiB}, {1 * MiB + 1200 * KiB, 200 * KiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) ==
          std::vector<wire_range>{{1 * MiB, 200 * KiB},
                                  {1 * MiB + 600 * KiB, 200 * KiB},
                                  {1 * MiB + 1200 * KiB, 200 * KiB}});
    read.check(content);
  }
}

TEST_CASE("a device read that misses the cache fuses neighbouring ranges",
          "[cache][fusion][rest][gpu]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());

  SECTION("adjacent ranges with their own buffers share one GET")
  {
    fusion_fixture fixture(server);
    auto source = fixture.open();
    // Six 300 KiB "column chunks" back to back, crossing a cache chunk boundary, in an order
    // that is not the file's.
    std::vector<wire_range> wanted;
    for (std::size_t i : {3U, 0U, 5U, 1U, 4U, 2U}) {
      wanted.push_back({500 * KiB + i * 300 * KiB, 300 * KiB});
    }
    device_read read(wanted);
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{500 * KiB, 1800 * KiB}});
    read.check(content);
  }

  SECTION("many equal ranges whose device buffers may sit back to back")
  {
    // Buffers of one size allocated in a row tend to be neighbours in memory.  Each is still
    // its own allocation and must be its own copy destination.
    fusion_fixture fixture(server);
    auto source = fixture.open();
    std::vector<wire_range> wanted;
    for (std::size_t i = 0; i < 30; ++i) {
      wanted.push_back({1 * MiB + i * 300 * KiB, 300 * KiB});
    }
    device_read read(wanted);
    auto const before = server.get_count();
    read.run(*source);
    // 9000 KiB is more than two maximal GETs: three equal ones.
    CHECK(wire_ranges(server, before) ==
          std::vector<wire_range>{{1 * MiB, 3000 * KiB},
                                  {1 * MiB + 3000 * KiB, 3000 * KiB},
                                  {1 * MiB + 6000 * KiB, 3000 * KiB}});
    read.check(content);
  }

  SECTION("a small gap is bridged, a large one is not")
  {
    fusion_fixture fixture(server);
    auto source = fixture.open();
    // 200 KiB ranges: three 400 KiB apart (bridged), then one 2 MiB further on.
    device_read read({{1 * MiB, 200 * KiB},
                      {1 * MiB + 600 * KiB, 200 * KiB},
                      {1 * MiB + 1200 * KiB, 200 * KiB},
                      {5 * MiB, 200 * KiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) ==
          std::vector<wire_range>{{1 * MiB, 1400 * KiB}, {5 * MiB, 200 * KiB}});
    read.check(content);
  }

  SECTION("one large range is cut at the segment size")
  {
    fusion_fixture fixture(server);
    auto source = fixture.open();
    device_read read({{1 * MiB + 17, 8 * MiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) ==
          std::vector<wire_range>{{1 * MiB + 17, 4 * MiB}, {5 * MiB + 17, 4 * MiB}});
    read.check(content);
  }

  SECTION("without fusion every chunk-sized piece is its own GET")
  {
    fusion_fixture fixture(server, {.fuse = false});
    auto source = fixture.open();
    device_read read({{0, 300 * KiB}, {300 * KiB, 300 * KiB}, {600 * KiB, 3 * MiB}});
    auto const before = server.get_count();
    read.run(*source);
    // Two pieces in chunk 0, and the third range is cut at every chunk boundary: four more.
    CHECK(server.get_count() == before + 6);
    read.check(content);
  }
}

TEST_CASE("fusion never joins a read into cache buffers with one that has none",
          "[cache][fusion][rest][gpu]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());
  fusion_fixture fixture(server);

  SECTION("a resident chunk between two misses ends both runs")
  {
    auto resident = fixture.open();
    stage(*resident, 1 * MiB, 1 * MiB);
    CHECK(prefetch(*resident).ok);

    auto source = fixture.open();
    device_read read({{0, 3 * MiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 1 * MiB}, {2 * MiB, 1 * MiB}});
    read.check(content);
  }

  SECTION("chunks with buffers are filled together, and the misses around them apart")
  {
    // Chunks 1 and 2 have buffers attached but were never fetched; 0 and 3 have none.
    auto source = fixture.open();
    stage(*source, 1 * MiB, 2 * MiB);
    device_read read({{0, 4 * MiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) ==
          std::vector<wire_range>{{0, 1 * MiB}, {1 * MiB, 2 * MiB}, {3 * MiB, 1 * MiB}});
    read.check(content);
    // The middle two were cached by that read; the outer two were not.
    auto const after = server.get_count();
    CHECK(host_bytes(*source, 1 * MiB, 2 * MiB) == expected(content, 1 * MiB, 2 * MiB));
    CHECK(server.get_count() == after);
  }

  SECTION("loads into separate device buffers share one GET")
  {
    auto source = fixture.open();
    stage(*source, 4 * MiB, 3 * MiB);
    device_read read({{6 * MiB, 1 * MiB}, {4 * MiB, 1 * MiB}, {5 * MiB, 1 * MiB}});
    auto const before = server.get_count();
    read.run(*source);
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{4 * MiB, 3 * MiB}});
    read.check(content);
    CHECK(host_bytes(*source, 4 * MiB, 3 * MiB) == expected(content, 4 * MiB, 3 * MiB));
    CHECK(server.get_count() == before + 1);
  }
}

TEST_CASE("a host read fuses the chunks of one range", "[cache][fusion][rest]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());
  fusion_fixture fixture(server);
  auto source = fixture.open();

  SECTION("misses read straight into the caller's buffer")
  {
    auto const before = server.get_count();
    CHECK(host_bytes(*source, 300 * KiB, 3 * MiB) == expected(content, 300 * KiB, 3 * MiB));
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{300 * KiB, 3 * MiB}});
  }

  SECTION("loads fill their chunks and are served from them afterwards")
  {
    stage(*source, 0, 3 * MiB);
    auto const before = server.get_count();
    CHECK(host_bytes(*source, 0, 3 * MiB) == expected(content, 0, 3 * MiB));
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 3 * MiB}});
    CHECK(host_bytes(*source, 0, 3 * MiB) == expected(content, 0, 3 * MiB));
    CHECK(server.get_count() == before + 1);
  }

  SECTION("a resident chunk in the middle splits the read")
  {
    auto resident = fixture.open();
    stage(*resident, 1 * MiB, 1 * MiB);
    CHECK(prefetch(*resident).ok);
    auto const before = server.get_count();
    CHECK(host_bytes(*source, 0, 3 * MiB) == expected(content, 0, 3 * MiB));
    CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 1 * MiB}, {2 * MiB, 1 * MiB}});
  }
}

TEST_CASE("a fused run is spread over the reactors of a read", "[cache][fusion][rest]")
{
  auto const content = object_content();
  loopback_range_server server(content, tagged());
  // Two reactors, fan-out 2: an 8 MiB run is cut in two so each reactor gets a 4 MiB GET.
  fusion_fixture fixture(server, {.n_reactors = 2});
  auto const hint = fixture.context->read_fusion();
  REQUIRE(hint.enabled());
  CHECK(hint.fan_out == 2);
  CHECK(hint.scatter);

  auto source = fixture.open();
  stage(*source, 0, 8 * MiB);
  auto const before = server.get_count();
  CHECK(prefetch(*source).ok);
  CHECK(wire_ranges(server, before) == std::vector<wire_range>{{0, 4 * MiB}, {4 * MiB, 4 * MiB}});
  CHECK(host_bytes(*source, 0, 8 * MiB) == expected(content, 0, 8 * MiB));
}

// Not a pass/fail test: prints how long the same reads take with fusion on and off against a
// server with a per-request latency and a per-connection bandwidth, under the default GET sizing
// (4-16 MiB, two reactors).  Run it by tag: ./cucascade_cudf_tests "[fusion-latency]".
TEST_CASE("read fusion latency comparison", "[.][fusion-latency]")
{
  struct network {
    char const* name;
    std::chrono::milliseconds latency;
    std::size_t chunk_bytes;  // 0: unthrottled
    std::chrono::milliseconds chunk_delay;
  };
  // 128 KiB per millisecond is about 125 MiB/s per connection.
  std::array const networks{network{"30ms + ~125MiB/s", 30ms, 128 * KiB, 1ms},
                            network{"5ms, unthrottled", 5ms, 0, 0ms}};
  struct pool {
    char const* name;
    std::size_t max_connections;
  };
  std::array const pools{pool{"64 conn", 64}, pool{"4 conn", 4}};

  auto const content = object_content(large_bytes);
  auto column_chunks = [](std::size_t count, std::size_t size, std::size_t stride) {
    std::vector<wire_range> ranges;
    for (std::size_t i = 0; i < count; ++i) {
      ranges.push_back({1 * MiB + i * stride, size});
    }
    return ranges;
  };
  struct scenario {
    char const* name;
    std::size_t prefetch_bytes;      // non-zero: a prefetch of this many bytes
    std::vector<wire_range> device;  // else: a device read of these ranges
  };
  std::vector<scenario> const scenarios{
    {"prefetch 4 MiB", 4 * MiB, {}},
    {"prefetch 16 MiB", 16 * MiB, {}},
    {"prefetch 64 MiB", 64 * MiB, {}},
    {"miss: 40 x 300 KiB adjacent", 0, column_chunks(40, 300 * KiB, 300 * KiB)},
    {"miss: 20 x 300 KiB, 400 KiB gaps", 0, column_chunks(20, 300 * KiB, 700 * KiB)},
    {"miss: one 40 MiB range", 0, column_chunks(1, 40 * MiB, 0)},
  };

  auto run = [&](network const& net, pool const& p, scenario const& what, bool fuse) {
    auto fault             = tagged();
    fault.response_delay   = net.latency;
    fault.body.chunk_bytes = net.chunk_bytes;
    fault.body.chunk_delay = net.chunk_delay;
    INFO(what.name << ", fuse=" << fuse << ", " << net.name << ", " << p.name);
    std::vector<double> millis;
    std::size_t gets = 0;
    for (int repeat = 0; repeat < 3; ++repeat) {
      loopback_range_server server(content, fault);
      fusion_fixture fixture(server,
                             {.min_segment     = 4 * MiB,
                              .max_segment     = 16 * MiB,
                              .fuse            = fuse,
                              .n_reactors      = 2,
                              .max_connections = p.max_connections,
                              .host_bytes      = 1024 * MiB});
      auto source = fixture.open();
      std::chrono::steady_clock::time_point start;
      std::size_t before = 0;
      if (what.prefetch_bytes != 0) {
        stage(*source, 0, what.prefetch_bytes);
        before = server.get_count();
        start  = std::chrono::steady_clock::now();
        REQUIRE(prefetch(*source).ok);
      } else {
        device_read read(what.device);
        before = server.get_count();
        start  = std::chrono::steady_clock::now();
        read.run(*source);
      }
      millis.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count());
      gets = server.get_count() - before;
    }
    std::ranges::sort(millis);
    return std::pair{millis[1], gets};
  };

  for (auto const& net : networks) {
    for (auto const& p : pools) {
      std::printf("\n%s, %s per reactor\n", net.name, p.name);
      std::printf("  %-34s %10s %6s %10s %6s %8s\n",
                  "scenario",
                  "old ms",
                  "GETs",
                  "fused ms",
                  "GETs",
                  "speedup");
      for (auto const& what : scenarios) {
        auto const [old_ms, old_gets]     = run(net, p, what, false);
        auto const [fused_ms, fused_gets] = run(net, p, what, true);
        std::printf("  %-34s %10.1f %6zu %10.1f %6zu %7.2fx\n",
                    what.name,
                    old_ms,
                    old_gets,
                    fused_ms,
                    fused_gets,
                    old_ms / fused_ms);
      }
    }
  }
  std::fflush(stdout);
}
