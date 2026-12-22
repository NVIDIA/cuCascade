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

// io_executor and io_context over an S3 store on the loopback; the device reads on a real GPU.

#include "io/driver/driver_gpu_test_utils.hpp"
#include "io/driver/driver_test_utils.hpp"
#include "io/driver/rest_test_utils.hpp"
#include "utils/hardware_requirements.hpp"

#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/rest/object_store_lister.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <catch2/catch_all.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io::file;
using namespace cucascade::test::driver;
using cucascade::io::driver::segment;
using cucascade::test::range_fault_policy;

constexpr std::size_t block       = 64UL << 10;          // of the staging
constexpr std::size_t object_size = (1UL << 20) + 4321;  // of every object of the store

/// Pinned host blocks for the staging of one test case.
struct staging_blocks {
  explicit staging_blocks(std::size_t blocks)
    : capacity(blocks * block), mr(0, upstream, capacity, capacity, block, 16, 1)
  {
  }

  cucascade::memory::numa_region_pinned_host_memory_resource upstream{0};
  std::size_t capacity;
  cucascade::memory::fixed_size_host_memory_resource mr;
};

constexpr char const* etag = "\"version-1\"";

/// A store whose objects all hold the same bytes and answer with one strong ETag.
struct tagged_store {
  [[nodiscard]] static range_fault_policy tagged()
  {
    range_fault_policy fault;
    fault.successful_get_etag  = etag;
    fault.successful_head_etag = etag;
    return fault;
  }

  object_store store{patterned(object_size), tagged()};
};

#define REQUIRE_GPU()                                                                   \
  do {                                                                                  \
    if (!gpu_visible()) { CUCASCADE_SKIP_MISSING_HARDWARE("device reads need a GPU"); } \
  } while (false)

}  // namespace

TEST_CASE("a host context opens and reads objects of an S3 store", "[io][file][executor][rest]")
{
  tagged_store s3;
  io_executor_options options;
  options.nodes        = {{0, nullptr, 0}};
  options.object_store = options_for(s3.store, 2);
  io_executor io{std::move(options)};
  auto context = io.acquire_io_context(io.acquire_ticket(io_capabilities::HOST,
                                                         io_intent::IN,
                                                         io_priority::METADATA,
                                                         1000,
                                                         1,
                                                         placement{.kind = store_kind::s3}));

  SECTION("by name: one HEAD tells its size and version")
  {
    auto const opened = context->open("s3://bucket/table.parquet");
    CHECK(opened.size() == object_size);
    CHECK(opened.identity().id.kind == cucascade::io::identity_kind::object_tag);
    CHECK(opened.identity().id.version == etag);
    CHECK(opened.tail().empty());
    CHECK(s3.store.head_count() == 1);

    // Out of order, across the end of the object.
    std::vector<std::uint8_t> first(1000);
    std::vector<std::uint8_t> last(100);
    std::array<segment, 2> segments{segment{object_size - 21, last.size(), last.data()},
                                    segment{7, first.size(), first.data()}};
    auto bytes = context->host_readv_async(opened, segments);
    CHECK(std::move(bytes).get(patience) == 1021);
    CHECK(holds_file_bytes(first.data(), 7, 1000));
    CHECK(holds_file_bytes(last.data(), object_size - 21, 21));
  }

  SECTION("with its tail: one request, and no HEAD")
  {
    auto const opened = context->open("s3://bucket/footer.parquet", 1000);
    CHECK(opened.size() == object_size);
    CHECK(opened.identity().id.version == etag);
    CHECK(opened.tail_offset() == object_size - 1000);
    REQUIRE(opened.tail().size() == 1000);
    CHECK(holds_file_bytes(
      reinterpret_cast<std::uint8_t const*>(opened.tail().data()), object_size - 1000, 1000));
    CHECK(s3.store.head_count() == 0);
  }

  SECTION("by its identity: no request until it is read")
  {
    auto const known  = context->open("s3://bucket/table.parquet").identity();
    auto const asked  = s3.store.head_count() + s3.store.get_count();
    auto const opened = context->open(known);
    CHECK(opened.size() == object_size);
    CHECK(s3.store.head_count() + s3.store.get_count() == asked);

    std::vector<std::uint8_t> memory(object_size);
    std::array<segment, 1> segments{segment{0, memory.size(), memory.data()}};
    CHECK(context->host_readv_async(opened, segments).get(patience) == object_size);
    CHECK(holds_file_bytes(memory.data(), 0, object_size));
  }

  SECTION("a local path is not of this ticket's store")
  {
    CHECK_THROWS_AS(context->open("/tmp/file"), std::invalid_argument);
  }
}

TEST_CASE("a lister made from the executor's reader lists the objects of a store",
          "[io][file][executor][rest]")
{
  object_store store(patterned(1000), {}, {{"first.parquet", 10}, {"second.parquet", 20}});
  io_executor_options options;
  options.nodes        = {{0, nullptr, 0}};
  options.object_store = options_for(store, 2);
  io_executor io{std::move(options)};

  cucascade::io::rest::object_store_lister lister{io.object_reader()};
  std::vector<std::string> keys;
  lister.list_objects_paged("bucket", "", 1000, [&](auto const& page) {
    for (auto const& entry : page.entries) {
      keys.push_back(entry.key);
    }
    return true;
  });
  CHECK(std::find(keys.begin(), keys.end(), "first.parquet") != keys.end());
  CHECK(std::find(keys.begin(), keys.end(), "second.parquet") != keys.end());
  CHECK(keys.size() == 2);
  CHECK(store.list_count() == 1);
  CHECK(store.head_count() == 0);

  CHECK_THROWS_AS(io.object_reader(1), std::invalid_argument);
  CHECK_THROWS_AS(io.object_reader(0, 7), std::invalid_argument);
}

TEST_CASE("warmup tells where a path is read from and opens an object store's connections",
          "[io][file][executor][rest]")
{
  tagged_store s3;
  io_executor_options options;
  options.nodes        = {{0, nullptr, 0}};
  options.object_store = options_for(s3.store, 3);
  io_executor io{std::move(options)};

  SECTION("an object: the connections of the node's shared reader are opened ahead")
  {
    CHECK(io.warmup("s3://bucket/table/part-0.parquet") == store_kind::s3);
    REQUIRE(eventually([&] { return s3.store.accepted_connection_count() == 3; }));
    // A footer read then finds them open.
    auto context = io.acquire_io_context(io.acquire_ticket(io_capabilities::HOST,
                                                           io_intent::IN,
                                                           io_priority::METADATA,
                                                           1000,
                                                           1,
                                                           placement{.kind = store_kind::s3}));
    CHECK(context->open("s3://bucket/table/part-0.parquet").size() == object_size);
    CHECK(s3.store.accepted_connection_count() == 3);
    CHECK_THROWS_AS(io.warmup("s3://bucket/x", 4), std::invalid_argument);
    CHECK_THROWS_AS(io.warmup("s3:///x"), std::invalid_argument);
  }
  SECTION("a file of a memory file system is read without cuFile")
  {
    std::string path = "/dev/shm/cucascade_warmup_XXXXXX";
    auto const fd    = ::mkstemp(path.data());
    REQUIRE(fd >= 0);
    ::close(fd);
    CHECK(io.warmup(path) == store_kind::local);
    CHECK(io.warmup("file://" + path) == store_kind::local);
    std::filesystem::remove(path);
    CHECK(s3.store.accepted_connection_count() == 0);
  }
  SECTION("a file that is not there, and a store that is no object store")
  {
    CHECK(io.warmup("/nonexistent/cucascade/file.parquet") == store_kind::local);
    CHECK_THROWS_AS(io.warmup("gs://bucket/key"), std::invalid_argument);
  }
}

TEST_CASE("a ticket names the store its job reads among those of the executor",
          "[io][file][executor][rest]")
{
  tagged_store first;
  tagged_store second;
  io_executor_options options;
  options.nodes        = {{0, nullptr, 0}};
  options.object_store = options_for(first.store, 2);
  io_executor io{std::move(options)};
  CHECK(io.add_store(options_for(second.store, 2)) == 1);
  CHECK_THROWS_AS(io.add_store({}), std::invalid_argument);

  auto const read_from = [&](int store) {
    auto context =
      io.acquire_io_context(io.acquire_ticket(io_capabilities::HOST,
                                              io_intent::IN,
                                              io_priority::METADATA,
                                              100,
                                              1,
                                              placement{.kind = store_kind::s3, .store = store}));
    std::vector<std::uint8_t> memory(100);
    std::array<segment, 1> segments{segment{5, memory.size(), memory.data()}};
    auto const opened = context->open("s3://bucket/table.parquet");
    CHECK(context->host_readv_async(opened, segments).get(patience) == 100);
    CHECK(holds_file_bytes(memory.data(), 5, 100));
  };
  read_from(1);
  CHECK(first.store.head_count() + first.store.get_count() == 0);
  CHECK(second.store.head_count() == 1);
  CHECK(second.store.get_count() == 1);
  read_from(0);
  CHECK(first.store.get_count() == 1);
  CHECK(second.store.get_count() == 1);

  CHECK_THROWS_AS(io.acquire_ticket(io_capabilities::HOST,
                                    io_intent::IN,
                                    io_priority::METADATA,
                                    100,
                                    1,
                                    placement{.kind = store_kind::s3, .store = 2}),
                  std::invalid_argument);
}

TEST_CASE("a device context reads an object into device memory within its ticket's staging",
          "[io][file][executor][rest]")
{
  REQUIRE_GPU();
  tagged_store s3;
  staging_blocks staging(32);
  io_executor_options options;
  options.nodes              = {{0, &staging.mr, 2 * block}};  // far less than the read
  options.gpus               = {{0, 0}};
  options.object_chunk_bytes = 4 * block;
  options.object_store       = options_for(s3.store, 4);
  io_executor io{std::move(options)};

  device_ranges read({{1234, object_size - 5000}, {100, 300000}, {object_size - 70000, 70000}});
  auto ticket = io.acquire_ticket(io_capabilities::DEVICE,
                                  io_intent::IN,
                                  io_priority::TASK,
                                  device_ranges::total(read.ranges),
                                  read.ranges.size(),
                                  placement{.gpu = 0, .kind = store_kind::s3});
  CHECK(ticket.staging.host_bytes() == 2 * block);
  auto context = io.acquire_io_context(std::move(ticket));

  {
    // The footer comes with the open; the column chunks are read by the identity it gave.
    auto const footer = context->open("s3://bucket/table.parquet", 4096);
    REQUIRE(footer.tail().size() == 4096);
    auto bytes = context->device_readv_async(
      context->open(footer.identity()), read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == device_ranges::total(read.ranges));
    CHECK(read.holds(object_size));
  }

  // The staging goes back with the context and the last of its files.
  context.reset();
  CHECK(eventually([&] { return io.staging().reserved(0) == 0; }));
}

TEST_CASE("an S3 set that idles holds what its staging slots keep and no more",
          "[io][file][executor][rest]")
{
  REQUIRE_GPU();
  tagged_store s3;
  staging_blocks staging(64);
  io_executor_options options;
  options.nodes                = {{0, &staging.mr, 16 * block}};
  options.gpus                 = {{0, 0}};
  options.object_chunk_bytes   = 4 * block;
  options.object_staging_slots = 2;  // of the set's 8 connections
  options.object_store         = options_for(s3.store, 8);

  auto const keep = GENERATE(std::size_t{0}, 3 * block);
  CAPTURE(keep);
  options.object_staging_keep_bytes = keep;
  io_executor io{std::move(options)};

  device_ranges read({{0, object_size}});
  {
    auto context =
      io.acquire_io_context(io.acquire_ticket(io_capabilities::DEVICE,
                                              io_intent::IN,
                                              io_priority::TASK,
                                              object_size,
                                              1,
                                              placement{.gpu = 0, .kind = store_kind::s3}));
    auto bytes = context->device_readv_async(
      context->open("s3://bucket/table.parquet"), read.segments, read.memory.stream);
    CHECK(std::move(bytes).get(patience) == object_size);
    CHECK(read.holds(object_size));
  }
  auto const kept = 2 * std::max(keep, block);
  CHECK(eventually([&] { return staging.mr.get_total_allocated_bytes() == kept; }));
}

TEST_CASE("a context for writes puts an object and commits it by its ETag",
          "[io][file][executor][rest][write]")
{
  tagged_store s3;
  io_executor_options options;
  options.nodes        = {{0, nullptr, 0}};
  options.object_store = options_for(s3.store, 2);
  io_executor io{std::move(options)};
  auto context = io.acquire_io_context(io.acquire_ticket(io_capabilities::HOST,
                                                         io_intent::OUT,
                                                         io_priority::SPILLING,
                                                         300000,
                                                         2,
                                                         placement{.kind = store_kind::s3}));

  std::vector<std::uint8_t> content(300000);
  for (std::size_t i = 0; i < content.size(); ++i) {
    content[i] = static_cast<std::uint8_t>(i * 7);
  }
  std::array<segment, 2> segments{segment{0, 100000, content.data()},
                                  segment{100000, 200000, content.data() + 100000}};
  auto made = context->create("s3://bucket/spilled.bin");
  CHECK_THROWS_AS(context->commit(made), std::logic_error);  // nothing is written yet
  auto written = context->host_writev_async(made, segments);
  CHECK_THROWS_AS(context->host_writev_async(made, segments), std::logic_error);
  CHECK(std::move(written).get(patience) == content.size());

  auto const identity = context->commit(made);
  CHECK(identity.uri == "s3://bucket/spilled.bin");
  CHECK(identity.id.size == content.size());
  CHECK(identity.id.kind == cucascade::io::identity_kind::object_tag);
  CHECK(identity.id.version == s3.store.stored_etag("spilled.bin"));
  REQUIRE(s3.store.stored_object("spilled.bin"));
  CHECK(*s3.store.stored_object("spilled.bin") == content);
}

namespace {

constexpr std::size_t part_bytes = 5UL << 20;  // the least the store takes

/// An executor of one GPU whose objects go to @p store in parts of `part_bytes`.
[[nodiscard]] io_executor_options writes_parts(object_store const& store, staging_blocks& staging)
{
  io_executor_options options;
  options.nodes                                 = {{0, &staging.mr, 2 * block}};
  options.gpus                                  = {{0, 0}};
  options.object_store                          = options_for(store, 4);
  options.object_store.config.write_split_bytes = part_bytes;
  return options;
}

[[nodiscard]] std::unique_ptr<io_context> device_writes(io_executor& io, std::size_t bytes)
{
  return io.acquire_io_context(io.acquire_ticket(io_capabilities::DEVICE,
                                                 io_intent::OUT,
                                                 io_priority::SPILLING,
                                                 bytes,
                                                 1,
                                                 placement{.gpu = 0, .kind = store_kind::s3}));
}

[[nodiscard]] std::vector<std::uint8_t> spilled(std::size_t bytes)
{
  std::vector<std::uint8_t> content(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    content[i] = static_cast<std::uint8_t>(i * 11 + i / 4099);
  }
  return content;
}

}  // namespace

TEST_CASE("a device context writes device memory to an object a part at a time",
          "[io][file][executor][rest][write]")
{
  REQUIRE_GPU();
  constexpr std::size_t slots = 4;  // parts in staging at once: s3_set_options::write_slots
  tagged_store s3;
  staging_blocks staging(slots * part_bytes / block + 8);
  io_executor io{writes_parts(s3.store, staging)};

  // Five parts, the last a short one: more than the staging ever holds.
  auto const content = spilled(4 * part_bytes + 123457);
  device_bytes source(content.size());
  source.upload(content);
  std::array<segment, 3> const segments{segment{0, 777, source.data},
                                        segment{777, 2 * part_bytes, source.data + 777},
                                        segment{777 + 2 * part_bytes,
                                                content.size() - 777 - 2 * part_bytes,
                                                source.data + 777 + 2 * part_bytes}};

  auto context = device_writes(io, content.size());
  auto made    = context->create("s3://bucket/parts.bin");
  auto written = context->device_writev_async(made, segments, source.stream);
  CHECK_THROWS_AS(context->device_writev_async(made, segments, source.stream), std::logic_error);
  CHECK(std::move(written).get(patience) == content.size());
  CHECK(staging.mr.get_total_allocated_bytes() <= slots * part_bytes);

  auto const identity = context->commit(made);
  CHECK(identity.id.size == content.size());
  CHECK(identity.id.version == s3.store.stored_etag("parts.bin"));
  REQUIRE(s3.store.stored_object("parts.bin"));
  CHECK(*s3.store.stored_object("parts.bin") == content);
  CHECK(s3.store.active_upload_count() == 0);
}

TEST_CASE("a device context writes a small object of device memory in one request",
          "[io][file][executor][rest][write]")
{
  REQUIRE_GPU();
  tagged_store s3;
  staging_blocks staging(4 * part_bytes / block + 8);
  io_executor io{writes_parts(s3.store, staging)};

  auto const content = spilled(300001);
  device_bytes source(content.size());
  source.upload(content);
  std::array<segment, 2> const segments{segment{0, 100000, source.data},
                                        segment{100000, 200001, source.data + 100000}};
  auto context = device_writes(io, content.size());
  auto made    = context->create("s3://bucket/small.bin");
  CHECK(context->device_writev_async(made, segments, nullptr).get(patience) == content.size());
  CHECK(context->commit(made).id.version == s3.store.stored_etag("small.bin"));
  REQUIRE(s3.store.stored_object("small.bin"));
  CHECK(*s3.store.stored_object("small.bin") == content);

  // Bytes that no segment names are zeros; segments out of order are refused before anything
  // is sent.
  std::array<segment, 2> const holes{segment{4096, 1000, source.data},
                                     segment{70000, 5000, source.data + 1000}};
  auto holed = context->create("s3://bucket/hole.bin");
  CHECK(context->device_writev_async(holed, holes, nullptr).get(patience) == 6000);
  auto expected = std::vector<std::uint8_t>(75000, 0);
  std::copy_n(content.begin(), 1000, expected.begin() + 4096);
  std::copy_n(content.begin() + 1000, 5000, expected.begin() + 70000);
  REQUIRE(s3.store.stored_object("hole.bin"));
  CHECK(*s3.store.stored_object("hole.bin") == expected);

  std::array<segment, 2> const unordered{holes[1], holes[0]};
  CHECK_THROWS_AS(
    context->device_writev_async(context->create("s3://bucket/unordered.bin"), unordered, nullptr),
    std::invalid_argument);
  CHECK_FALSE(s3.store.stored_object("unordered.bin"));
}

TEST_CASE("a device write of an object whose part the store refuses fails and frees its staging",
          "[io][file][executor][rest][write]")
{
  REQUIRE_GPU();
  tagged_store s3;
  staging_blocks staging(4 * part_bytes / block + 8);
  io_executor io{writes_parts(s3.store, staging)};

  auto const content = spilled(6 * part_bytes);
  device_bytes source(content.size());
  source.upload(content);
  std::array<segment, 1> const segments{segment{0, content.size(), source.data}};

  cucascade::test::write_fault refused;
  refused.kind        = cucascade::test::write_kind::upload_part;
  refused.part_number = 2;
  refused.status      = 400;
  refused.code        = "InvalidRequest";
  s3.store.add_write_fault(refused);

  auto context = device_writes(io, content.size());
  auto failed  = context->create("s3://bucket/refused.bin");
  CHECK_THROWS_AS(context->device_writev_async(failed, segments, source.stream).get(patience),
                  std::system_error);
  CHECK_THROWS_AS(context->commit(failed), std::logic_error);
  CHECK_FALSE(s3.store.stored_object("refused.bin"));
  CHECK(eventually([&] { return s3.store.active_upload_count() == 0; }));  // aborted

  // The parts it had in staging are free for the next object.
  auto made = context->create("s3://bucket/after.bin");
  CHECK(context->device_writev_async(made, segments, source.stream).get(patience) ==
        content.size());
  REQUIRE(s3.store.stored_object("after.bin"));
  CHECK(*s3.store.stored_object("after.bin") == content);
}
