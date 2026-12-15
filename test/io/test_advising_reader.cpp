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

#include "io/rest/loopback_range_server.hpp"

#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/column_admission.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/scan_cache.hpp>

#include <cuda_runtime.h>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

using cucascade::io::scan_cache;
using cucascade::io::scan_cache_config;
using cucascade::test::loopback_range_server;
using cucascade::test::range_fault_policy;

constexpr char const* object_path  = "s3://bucket/object.bin";
constexpr std::size_t object_bytes = 8UL << 20;
constexpr std::size_t read_bytes   = 1UL << 20;
constexpr std::size_t small_bytes  = 4UL << 10;

std::vector<std::uint8_t> payload(std::size_t n)
{
  std::vector<std::uint8_t> bytes(n);
  for (std::size_t i = 0; i < n; ++i) {
    bytes[i] = static_cast<std::uint8_t>((i * 131U + 7U) & 0xffU);
  }
  return bytes;
}

/// A small cache against the loopback server: creating it pins host memory. It holds the largest
/// column these tests admit (half the object) within the admission budget.
scan_cache_config config_for(loopback_range_server const& server)
{
  scan_cache_config config{.cache_bytes = 16UL << 20};
  config.object_store.endpoint   = server.endpoint();
  config.object_store.region     = "us-east-1";
  config.object_store.access_key = "test";
  config.object_store.secret_key = "test";
  return config;
}

/// One column that covers the first half of the object.
void register_first_half(scan_cache& cache)
{
  std::vector<std::string> const columns{"a"};
  std::array<std::uint32_t, 1> const column_of_chunk{0};
  std::array<std::uint64_t, 1> const offsets{0};
  std::array<std::uint64_t, 1> const sizes{object_bytes / 2};
  cache.register_layout(object_path, "s3://bucket/t", columns, column_of_chunk, offsets, sizes);
}

bool matches_object(std::vector<std::uint8_t> const& bytes, std::size_t offset)
{
  auto const expected = payload(object_bytes);
  return std::equal(
    bytes.begin(), bytes.end(), expected.begin() + static_cast<std::ptrdiff_t>(offset));
}

}  // namespace

TEST_CASE("an advising reader knows the size of its object", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  auto reader = cache.open(object_path);
  CHECK(reader->size() == object_bytes);
  CHECK(reader->supports_device_read());
}

TEST_CASE("an advising reader rejects null handles", "[io][advising_reader]")
{
  using cucascade::io::advising_reader;
  using cucascade::io::column_admission;
  auto const admission = std::make_shared<column_admission>(
    cucascade::io::column_admission_config{.budget_bytes = 1UL << 20});
  CHECK_THROWS_AS(advising_reader(nullptr, nullptr, admission), std::invalid_argument);
  CHECK_THROWS_AS(advising_reader(nullptr, nullptr, nullptr), std::invalid_argument);
}

TEST_CASE("a read the policy admits is served from the cache the next time",
          "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  register_first_half(cache);
  auto reader = cache.open(object_path);

  std::vector<std::uint8_t> first(read_bytes);
  std::vector<std::uint8_t> second(read_bytes);
  auto const after_open = server.get_count();

  CHECK(reader->host_read(0, read_bytes, first.data()) == read_bytes);
  auto const after_first = server.get_count();
  CHECK(after_first > after_open);
  CHECK(matches_object(first, 0));

  CHECK(reader->host_read(0, read_bytes, second.data()) == read_bytes);
  CHECK(server.get_count() == after_first);
  CHECK(second == first);
}

TEST_CASE("a read the policy refuses is read again, not cached", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache_config config = config_for(server);
  config.admission_budget  = 0.0;
  scan_cache cache(config);
  register_first_half(cache);
  auto reader = cache.open(object_path);

  std::vector<std::uint8_t> bytes(read_bytes);
  CHECK(reader->host_read(0, read_bytes, bytes.data()) == read_bytes);
  auto const after_first = server.get_count();
  CHECK(matches_object(bytes, 0));

  CHECK(reader->host_read(0, read_bytes, bytes.data()) == read_bytes);
  CHECK(server.get_count() > after_first);
  CHECK(matches_object(bytes, 0));
}

TEST_CASE("a read smaller than min_advise_bytes is not cached", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  register_first_half(cache);
  auto reader = cache.open(object_path);

  std::vector<std::uint8_t> bytes(small_bytes);
  CHECK(reader->host_read(0, small_bytes, bytes.data()) == small_bytes);
  auto const after_first = server.get_count();

  CHECK(reader->host_read(0, small_bytes, bytes.data()) == small_bytes);
  CHECK(server.get_count() > after_first);
  CHECK(matches_object(bytes, 0));
}

TEST_CASE("an asynchronous host read is served from the cache the next time",
          "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  register_first_half(cache);
  auto reader = cache.open(object_path);

  constexpr std::size_t offset = 2UL << 20;
  std::vector<std::uint8_t> bytes(read_bytes);
  CHECK(reader->host_read_async(offset, read_bytes, bytes.data()).get() == read_bytes);
  CHECK(matches_object(bytes, offset));
  auto const after_first = server.get_count();

  std::ranges::fill(bytes, std::uint8_t{0});
  CHECK(reader->host_read_async(offset, read_bytes, bytes.data()).get() == read_bytes);
  CHECK(server.get_count() == after_first);
  CHECK(matches_object(bytes, offset));
}

/// A server whose responses carry @p etag, the version tag that lets a handle be kept.
static range_fault_policy tagged(std::string const& etag)
{
  return range_fault_policy{.successful_get_etag = etag, .successful_head_etag = etag};
}

TEST_CASE("reopening a path makes no request", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes), tagged("\"v1\""));
  scan_cache cache(config_for(server));
  auto first        = cache.open(object_path);
  auto const opened = server.head_count() + server.get_count();
  auto second       = cache.open(object_path);
  CHECK(server.head_count() + server.get_count() == opened);
  CHECK(first->size() == object_bytes);
  CHECK(second->size() == object_bytes);
}

TEST_CASE("a path without a strong version tag is opened again every time", "[io][advising_reader]")
{
  for (std::string const etag : {"", "W/\"v1\""}) {
    DYNAMIC_SECTION("etag=" << etag)
    {
      loopback_range_server server(payload(object_bytes), tagged(etag));
      scan_cache cache(config_for(server));
      auto first        = cache.open(object_path);
      auto const opened = server.head_count() + server.get_count();
      auto second       = cache.open(object_path);
      CHECK(server.head_count() + server.get_count() > opened);
      CHECK(second->size() == object_bytes);
    }
  }
}

TEST_CASE("concurrent first opens of a path make one open request", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes), tagged("\"v1\""));
  auto const config    = config_for(server);
  std::size_t one_open = 0;
  {
    scan_cache cache(config);
    std::ignore = cache.open(object_path);
    one_open    = server.head_count() + server.get_count();
  }
  REQUIRE(one_open > 0);

  scan_cache cache(config);
  auto const before = server.head_count() + server.get_count();
  // Catch2 assertions are not thread-safe: each thread stores its result, checked after the join.
  // An exception is caught too: escaping a std::thread would end the whole test binary.
  std::vector<std::size_t> sizes(8);
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < sizes.size(); ++t) {
    threads.emplace_back([&cache, &sizes, t] {
      try {
        sizes[t] = cache.open(object_path)->size();
      } catch (...) {
        sizes[t] = 0;
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  CHECK(std::ranges::all_of(sizes, [](std::size_t n) { return n == object_bytes; }));
  CHECK(server.head_count() + server.get_count() - before == one_open);
}

TEST_CASE("a read of an overwritten object fails and the next open reads the new version",
          "[io][advising_reader]")
{
  using cucascade::io::object_changed_error;
  using cucascade::test::key_response_script;
  using cucascade::test::scripted_response;
  constexpr std::uint8_t overwrite = 0x5a;
  // The open's footer probe sees v1. The object is then overwritten: the store refuses the next
  // read's If-Match, and every response after it is v2, whose bytes differ.
  std::unordered_map<std::string, key_response_script> scripts;
  scripts["object.bin"].gets = {
    scripted_response{.etag = "\"v1\""},
    scripted_response{.status = 412},
    scripted_response{.etag = "\"v2\"", .body_xor = overwrite},
  };
  loopback_range_server server(payload(object_bytes), {}, {}, std::move(scripts));
  scan_cache cache(config_for(server));

  // Small reads go straight to the store. Reads of a registered column go through the cache, whose
  // fill is refused, and must neither return nor keep the old version's bytes. Device reads are the
  // path a cudf datasource uses for column chunks.
  for (bool const cached : {false, true}) {
    for (std::string const mode : {"host", "host_async", "device"}) {
      DYNAMIC_SECTION("cached=" << cached << " mode=" << mode)
      {
        auto const n            = cached ? read_bytes : small_bytes;
        auto const read_through = [&](auto& reader) {
          std::vector<std::uint8_t> bytes(n);
          std::size_t got = 0;
          if (mode == "device") {
            void* raw = nullptr;
            REQUIRE(cudaMalloc(&raw, n) == cudaSuccess);
            std::unique_ptr<void, void (*)(void*)> device(raw, [](void* p) { cudaFree(p); });
            got = reader
                    ->device_read_async(0,
                                        n,
                                        static_cast<std::uint8_t*>(device.get()),
                                        ::cuda::stream_ref{cudaStreamPerThread})
                    .get();
            REQUIRE(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
            REQUIRE(cudaMemcpy(bytes.data(), device.get(), n, cudaMemcpyDeviceToHost) ==
                    cudaSuccess);
          } else if (mode == "host_async") {
            got = reader->host_read_async(0, n, bytes.data()).get();
          } else {
            got = reader->host_read(0, n, bytes.data());
          }
          CHECK(got == n);
          return bytes;
        };
        if (cached) { register_first_half(cache); }
        auto stale = cache.open(object_path);
        CHECK_THROWS_AS(read_through(stale), object_changed_error);
        CHECK(server.get_requests().back().if_match == std::vector<std::string>{"\"v1\""});
        if (cached) {
          // The old version's layout is forgotten, so the new footer can be registered.
          auto const stats = cache.stats();
          REQUIRE(stats.size() == 1);
          CHECK(stats[0].registered == 0);
          register_first_half(cache);
        }

        auto const before = server.get_count();
        auto fresh        = cache.open(object_path);
        CHECK(server.get_count() > before);
        auto const original = payload(n);
        for (int pass = 0; pass < (cached ? 2 : 1); ++pass) {
          auto const bytes = read_through(fresh);
          for (std::size_t i = 0; i < n; ++i) {
            REQUIRE(bytes[i] == (original[i] ^ overwrite));
          }
        }
        CHECK(server.get_requests().back().if_match == std::vector<std::string>{"\"v2\""});

        // The new version's handle is kept, and a cached read of it needs no request.
        auto const reopened = server.get_count();
        auto again          = cache.open(object_path);
        if (cached) { std::ignore = read_through(again); }
        CHECK(server.get_count() == reopened);
      }
    }
  }
}

TEST_CASE("a reader can outlive its scan cache", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  std::unique_ptr<cucascade::io::advising_reader> reader;
  {
    scan_cache cache(config_for(server));
    register_first_half(cache);
    reader = cache.open(object_path);
  }
  // The cache itself outlives the scan_cache object: the second read is served from it.
  std::vector<std::uint8_t> bytes(read_bytes);
  CHECK(reader->host_read(0, read_bytes, bytes.data()) == read_bytes);
  CHECK(matches_object(bytes, 0));
  auto const after_first = server.get_count();
  CHECK(reader->host_read(0, read_bytes, bytes.data()) == read_bytes);
  CHECK(server.get_count() == after_first);
  CHECK(matches_object(bytes, 0));
}

TEST_CASE("a hot column outlives a cold one when the cache evicts", "[io][advising_reader]")
{
  // A 256 MiB cache filled exactly by one hot column (64 MiB) and two cold ones (96 MiB each),
  // with the whole cache open to admission. The hot column is read first, so oldest-first
  // eviction alone would evict it first; its higher eviction priority keeps it.
  constexpr std::size_t mib        = 1UL << 20;
  constexpr std::size_t hot_bytes  = 64 * mib;
  constexpr std::size_t cold_bytes = 96 * mib;
  constexpr std::size_t big_bytes  = hot_bytes + 2 * cold_bytes;
  loopback_range_server server(payload(big_bytes));
  scan_cache_config config = config_for(server);
  config.cache_bytes       = 256 * mib;
  config.admission_budget  = 1.0;
  scan_cache cache(config);
  std::vector<std::string> const columns{"hot", "cold1", "cold2"};
  std::array<std::uint32_t, 3> const column_of_chunk{0, 1, 2};
  std::array<std::uint64_t, 3> const offsets{0, hot_bytes, hot_bytes + cold_bytes};
  std::array<std::uint64_t, 3> const sizes{hot_bytes, cold_bytes, cold_bytes};
  cache.register_layout(object_path, "s3://bucket/t", columns, column_of_chunk, offsets, sizes);
  auto reader = cache.open(object_path);

  std::vector<std::uint8_t> bytes(cold_bytes);
  for (int i = 0; i < 3; ++i) {  // rank 3, the highest: priority 250
    CHECK(reader->host_read(0, hot_bytes, bytes.data()) == hot_bytes);
  }
  // Rank 1, priority 84. Together they fill the cache, which starts the evictor.
  CHECK(reader->host_read(hot_bytes, cold_bytes, bytes.data()) == cold_bytes);
  CHECK(reader->host_read(hot_bytes + cold_bytes, cold_bytes, bytes.data()) == cold_bytes);

  auto const evicted  = [&] { return cache.counters().evictions > 0; };
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  while (!evicted() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
  }
  INFO(cache.summary());
  REQUIRE(evicted());

  auto const before = server.get_count();
  CHECK(reader->host_read(0, hot_bytes, bytes.data()) == hot_bytes);
  CHECK(server.get_count() == before);
}

TEST_CASE("a device read returns the bytes of its range", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  register_first_half(cache);
  auto reader = cache.open(object_path);

  cudaStream_t stream{};
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, read_bytes) == cudaSuccess);

  // The first read goes through the cache; the second is served from it.
  std::size_t after_first = 0;
  for (int pass = 0; pass < 2; ++pass) {
    REQUIRE(cudaMemsetAsync(device, 0, read_bytes, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(reader
            ->device_read_async(
              0, read_bytes, static_cast<std::uint8_t*>(device), ::cuda::stream_ref{stream})
            .get() == read_bytes);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<std::uint8_t> bytes(read_bytes);
    REQUIRE(cudaMemcpy(bytes.data(), device, read_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(matches_object(bytes, 0));
    if (pass == 0) {
      after_first = server.get_count();
    } else {
      CHECK(server.get_count() == after_first);
    }
  }

  CHECK(cudaFree(device) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("a read inside the footer the open saved makes no request", "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  auto reader       = cache.open(object_path);
  auto const opened = server.get_count();
  // Larger than min_advise_bytes, inside the 512 KiB the footer probe saved.
  constexpr std::size_t footer_read = 300UL << 10;
  std::vector<std::uint8_t> bytes(footer_read);
  CHECK(reader->host_read(object_bytes - footer_read, bytes.size(), bytes.data()) == footer_read);
  CHECK(matches_object(bytes, object_bytes - footer_read));
  CHECK(server.get_count() == opened);
}

TEST_CASE("a device read inside the footer the open saved is cached", "[io][advising_reader]")
{
  // The footer bytes serve host reads only, so a device read of them goes through the cache.
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  auto reader                       = cache.open(object_path);
  constexpr std::size_t footer_read = 300UL << 10;
  cudaStream_t stream{};
  REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, footer_read) == cudaSuccess);
  std::size_t after_first = 0;
  for (int pass = 0; pass < 2; ++pass) {
    CHECK(reader
            ->device_read_async(object_bytes - footer_read,
                                footer_read,
                                static_cast<std::uint8_t*>(device),
                                ::cuda::stream_ref{stream})
            .get() == footer_read);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<std::uint8_t> bytes(footer_read);
    REQUIRE(cudaMemcpy(bytes.data(), device, footer_read, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(matches_object(bytes, object_bytes - footer_read));
    if (pass == 0) {
      after_first = server.get_count();
    } else {
      CHECK(server.get_count() == after_first);
    }
  }
  CHECK(cudaFree(device) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

TEST_CASE("a read smaller than min_advise_bytes counts towards its column's rank",
          "[io][advising_reader]")
{
  loopback_range_server server(payload(object_bytes));
  scan_cache cache(config_for(server));
  register_first_half(cache);
  auto reader = cache.open(object_path);
  std::vector<std::uint8_t> bytes(small_bytes);
  CHECK(reader->host_read(0, small_bytes, bytes.data()) == small_bytes);
  auto const stats = cache.stats();
  REQUIRE(stats.size() == 1);
  CHECK(stats[0].requested == small_bytes);
  CHECK(stats[0].admitted == 0);
}
