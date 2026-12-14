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

// The local io_uring RX and TX contexts on real files.  A pipe stands in for a slow device where
// a test needs an operation to stay on the ring: a read of it completes when the test writes.

#include "io/execution/exec_test_utils.hpp"

#include <cucascade/io/uring/exec_context.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>

#include <catch2/catch_all.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using namespace std::chrono_literals;
using cucascade::io::uring::exec_context;
using cucascade::io::uring::exec_context_config;
using cucascade::io::uring::local_io_object;
using cucascade::io::uring::uring_reactor;

/// The byte file offset @p offset holds in every file these tests write.
[[nodiscard]] constexpr std::uint8_t file_byte(std::size_t offset) noexcept
{
  return static_cast<std::uint8_t>((offset * 131) ^ (offset >> 9));
}

[[nodiscard]] bool holds_file_bytes(std::uint8_t const* data, std::size_t offset, std::size_t size)
{
  for (std::size_t i = 0; i < size; ++i) {
    if (data[i] != file_byte(offset + i)) { return false; }
  }
  return true;
}

/// A directory of its own for one test case, removed with it.
struct scratch_dir {
  scratch_dir()
  {
    static std::atomic<int> counter{0};
    path = std::filesystem::temp_directory_path() /
           ("cucascade_uring_exec_" + std::to_string(::getpid()) + "_" +
            std::to_string(counter.fetch_add(1)));
    std::filesystem::create_directories(path);
  }
  ~scratch_dir()
  {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  scratch_dir(scratch_dir const&)            = delete;
  scratch_dir& operator=(scratch_dir const&) = delete;

  /// Create a file of @p bytes patterned bytes and open it for reading.
  [[nodiscard]] std::shared_ptr<local_io_object> file(std::string const& name, std::size_t bytes)
  {
    auto const where = (path / name).string();
    {
      std::vector<std::uint8_t> content(bytes);
      for (std::size_t i = 0; i < bytes; ++i) {
        content[i] = file_byte(i);
      }
      std::ofstream out(where, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<char const*>(content.data()),
                static_cast<std::streamsize>(content.size()));
    }
    return std::shared_ptr<local_io_object>(uring_reactor::create_io_object(where));
  }

  /// Open (creating) a file for writing.
  [[nodiscard]] std::shared_ptr<local_io_object> writable(std::string const& name)
  {
    return std::shared_ptr<local_io_object>(
      uring_reactor::create_io_object_for_write((path / name).string(), write_open_options{}));
  }

  [[nodiscard]] std::vector<std::uint8_t> contents(std::string const& name) const
  {
    std::ifstream in(path / name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  }

  std::filesystem::path path;
};

/// A "file" whose read stays on the ring until the test feeds it.
struct held_file {
  explicit held_file(std::size_t bytes) : size(bytes)
  {
    int ends[2] = {-1, -1};
    REQUIRE(::pipe2(ends, O_CLOEXEC) == 0);
    writer = ends[1];
    // Declared writable so that the object keeps the size given here instead of the pipe's.
    object = std::make_shared<local_io_object>(
      "held", file_descriptor{ends[0]}, file_descriptor{}, bytes, io_access::read_write);
  }
  ~held_file() { close_writer(); }
  held_file(held_file const&)            = delete;
  held_file& operator=(held_file const&) = delete;

  /// Let the read complete with the bytes a real file would hold.
  void feed()
  {
    std::vector<std::uint8_t> content(size);
    for (std::size_t i = 0; i < size; ++i) {
      content[i] = file_byte(i);
    }
    REQUIRE(::write(writer, content.data(), content.size()) ==
            static_cast<ssize_t>(content.size()));
  }

  /// End the "file": a read in flight fails with an unexpected end.
  void close_writer() noexcept
  {
    if (writer >= 0) {
      ::close(writer);
      writer = -1;
    }
  }

  std::size_t size;
  int writer{-1};
  std::shared_ptr<local_io_object> object;
};

/// Block-aligned memory as an owned span.
[[nodiscard]] owned_span aligned_span(std::size_t bytes)
{
  auto const rounded = bytes + (IO_BLOCK_SIZE - bytes % IO_BLOCK_SIZE) % IO_BLOCK_SIZE;
  auto* const raw    = static_cast<std::uint8_t*>(std::aligned_alloc(IO_BLOCK_SIZE, rounded));
  REQUIRE(raw != nullptr);
  std::fill(raw, raw + rounded, std::uint8_t{0xEE});
  std::shared_ptr<void> owner(raw, [](void* pointer) { std::free(pointer); });
  return owned_span{raw, bytes, std::move(owner)};
}

/// A read of @p ranges of @p object, each into aligned storage of its own.
[[nodiscard]] rx_request read_of(std::shared_ptr<const io_object> object,
                                 std::vector<range> const& ranges)
{
  rx_request request;
  request.object = std::move(object);
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    rx_extent extent;
    extent.file    = ranges[i];
    extent.storage = aligned_span(ranges[i].size);
    extent.tag     = i;
    request.extents.push_back(std::move(extent));
  }
  return request;
}

[[nodiscard]] exec_context_config small_ring(std::size_t depth = 4, std::size_t metadata = 0)
{
  exec_context_config config;
  config.queue_depth     = depth;
  config.metadata_units  = metadata;
  config.target_op_bytes = 8 * MiB;
  config.min_op_bytes    = 1 * MiB;
  config.max_gap_bytes   = 64 * KiB;
  return config;
}

template <class Predicate>
[[nodiscard]] bool eventually(Predicate ready)
{
  auto const deadline = std::chrono::steady_clock::now() + wait_bound;
  while (!ready()) {
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

[[nodiscard]] std::error_code code_of(std::exception_ptr const& error)
{
  if (error == nullptr) { return {}; }
  try {
    std::rethrow_exception(error);
  } catch (std::system_error const& e) {
    return e.code();
  } catch (...) {
    return std::make_error_code(std::errc::io_error);
  }
}

/// Whether every valid extent of @p result holds the file's bytes.
[[nodiscard]] bool extents_hold_file_bytes(staged_result const& result)
{
  for (auto const& extent : result.extents) {
    if (!extent.valid()) { continue; }
    if (!holds_file_bytes(extent.storage.data, extent.file.offset, extent.file.size)) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST_CASE("uring exec context: capabilities, capacity and lazy start", "[io_exec][uring]")
{
  auto context = exec_context::create(small_ring(8, 1));
  auto caps    = context->rx().capabilities();
  CHECK(caps.backend == execution_backend::uring);
  CHECK(caps.rx_host);
  CHECK(caps.tx_host);
  CHECK_FALSE(caps.rx_device);
  CHECK_FALSE(caps.tx_device);
  CHECK(caps.leases);
  CHECK(caps.fixed_driver);
  CHECK(caps.gather);
  CHECK(caps.gap_fusion);
  CHECK(caps.alignment == IO_BLOCK_SIZE);
  CHECK(caps.target_op_bytes == 8 * MiB);
  CHECK(caps.max_gap_bytes == 64 * KiB);

  // Nothing exists until the context is first used.
  auto capacity = context->rx().capacity();
  CHECK(capacity.units == 8);
  CHECK(capacity.control_units == 1);
  CHECK(capacity.reservable_units == 7);
  CHECK(capacity.ready_units == 0);

  capacity = context->rx().warmup(4);
  CHECK(capacity.ready_units == 8);  // a ring is ready as a whole
  CHECK(context->tx().capacity().ready_units == 8);

  // Both directions draw on the same units.
  auto lease = context->rx().try_acquire({traffic_class::demand, 5});
  REQUIRE(lease.valid());
  CHECK(context->rx().warm(lease) == 5);
  CHECK(context->tx().capacity().reserved_units == 5);
  CHECK_FALSE(context->tx().try_acquire({traffic_class::spill, 3}).valid());
  CHECK(context->tx().try_acquire({traffic_class::spill, 2}).valid());
  // A host backend has no GPU slots to reserve.
  CHECK_FALSE(context->rx().try_acquire({traffic_class::demand, 1, 1}).valid());
}

TEST_CASE("uring exec context: eight adjacent blocks are one read under a one-unit lease",
          "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("blocks", 16 * MiB);
  auto context = exec_context::create(small_ring());
  auto lease   = context->rx().try_acquire({traffic_class::demand, 1});
  REQUIRE(lease.valid());

  std::vector<range> ranges;
  for (std::size_t i = 0; i < 8; ++i) {
    ranges.push_back(range{2 * MiB + i * MiB, MiB});
  }
  auto operation = context->rx().submit(lease, read_of(file, ranges));
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.logical_bytes == 8 * MiB);
  CHECK(result.physical_bytes == 8 * MiB);
  CHECK(result.physical_ops == 1);
  CHECK(extents_hold_file_bytes(result));

  auto const stats = context->stats();
  CHECK(stats.reads == 1);
  CHECK(stats.read_bytes == 8 * MiB);
  // Offsets, lengths and addresses are block aligned: the direct descriptor is used when the
  // filesystem has one (a refusal falls back to the page cache).
  if (file->fd_direct() >= 0) {
    CHECK(stats.direct_ops >= 1);
  } else {
    CHECK(stats.direct_ops == 0);
    CHECK(stats.buffered_ops >= 1);
  }

  // The unit was idle in the lease again before the result was delivered.
  auto const capacity = context->rx().capacity();
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.reserved_units == 1);
}

TEST_CASE("uring exec context: a wider lease cuts a run to use its units", "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("blocks", 16 * MiB);
  auto context = exec_context::create(small_ring(8));
  auto lease   = context->rx().try_acquire({traffic_class::demand, 4});
  REQUIRE(lease.valid());

  std::vector<range> ranges;
  for (std::size_t i = 0; i < 8; ++i) {
    ranges.push_back(range{i * MiB, MiB});
  }
  auto operation = context->rx().submit(lease, read_of(file, ranges));
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().physical_ops == 4);  // four units, 2 MiB each
  CHECK(operation->result().logical_bytes == 8 * MiB);
  CHECK(extents_hold_file_bytes(operation->result()));
}

TEST_CASE("uring exec context: unaligned ranges, gaps and the end of the file", "[io_exec][uring]")
{
  scratch_dir dir;
  auto const size = 3 * MiB + 1234;
  auto file       = dir.file("odd", size);
  auto context    = exec_context::create(small_ring());

  SECTION("unaligned ranges go through the page cache")
  {
    auto operation =
      context->rx().submit_unleased(read_of(file, {range{777, 100 * KiB}, range{MiB + 5, 4097}}));
    REQUIRE(operation->wait_for(wait_bound));
    REQUIRE(operation->result().ok());
    CHECK(operation->result().logical_bytes == 100 * KiB + 4097);
    CHECK(operation->result().physical_ops == 2);
    CHECK(extents_hold_file_bytes(operation->result()));
    CHECK(context->stats().direct_ops == 0);
    CHECK(context->stats().buffered_ops == 2);
  }

  SECTION("a gap is read through only when scratch is attached")
  {
    std::vector<range> const ranges{range{0, 64 * KiB}, range{96 * KiB, 64 * KiB}};
    auto apart = context->rx().submit_unleased(read_of(file, ranges));
    REQUIRE(apart->wait_for(wait_bound));
    REQUIRE(apart->result().ok());
    CHECK(apart->result().physical_ops == 2);
    CHECK(apart->result().physical_bytes == 128 * KiB);

    auto request    = read_of(file, ranges);
    request.scratch = aligned_span(64 * KiB);
    auto bridged    = context->rx().submit_unleased(std::move(request));
    REQUIRE(bridged->wait_for(wait_bound));
    REQUIRE(bridged->result().ok());
    CHECK(bridged->result().physical_ops == 1);
    CHECK(bridged->result().physical_bytes == 160 * KiB);  // the gap is physical, never logical
    CHECK(bridged->result().logical_bytes == 128 * KiB);
    CHECK(extents_hold_file_bytes(bridged->result()));
  }

  SECTION("reads are cut at the end of the file")
  {
    auto operation =
      context->rx().submit_unleased(read_of(file, {range{3 * MiB, MiB}, range{8 * MiB, 4 * KiB}}));
    REQUIRE(operation->wait_for(wait_bound));
    auto const& result = operation->result();
    REQUIRE(result.ok());
    REQUIRE(result.extents.size() == 2);
    CHECK(result.extents[0].file.size == 1234);
    CHECK(result.extents[0].at_eof);
    CHECK(result.extents[0].valid());
    CHECK(result.extents[1].file.size == 0);  // wholly past the end
    CHECK(result.extents[1].at_eof);
    CHECK(result.logical_bytes == 1234);
    CHECK(extents_hold_file_bytes(result));
  }
}

TEST_CASE("uring exec context: demand, metadata and spill run while scans and legacy are held",
          "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("data", 4 * MiB);
  auto context = exec_context::create(small_ring(6, 1));
  auto& rx     = context->rx();
  auto& tx     = context->tx();
  // Five general units; four of them only leases may take.
  CHECK(rx.set_protected_units(4) == 4);

  // Legacy traffic: two reads, on a slow device.  It may hold one unit, so one waits.
  held_file slow_a(4 * KiB);
  held_file slow_b(4 * KiB);
  auto legacy_a = rx.submit_unleased(read_of(slow_a.object, {range{0, 4 * KiB}}));
  auto legacy_b = rx.submit_unleased(read_of(slow_b.object, {range{0, 4 * KiB}}));
  REQUIRE(eventually([&] { return rx.capacity().unleased_busy_units == 1; }));

  // A scan under a two-unit lease, both units busy on a slow device.
  auto scan = rx.try_acquire({traffic_class::demand, 2});
  REQUIRE(scan.valid());
  held_file slow_c(4 * KiB);
  held_file slow_d(4 * KiB);
  auto scan_c = rx.submit(scan, read_of(slow_c.object, {range{0, 4 * KiB}}));
  auto scan_d = rx.submit(scan, read_of(slow_d.object, {range{0, 4 * KiB}}));
  REQUIRE(eventually([&] { return rx.capacity().leased_busy_units == 2; }));

  // What is left: a borrow that needs two units fails at once and holds nothing.
  auto capacity = rx.capacity();
  CHECK(capacity.reserved_units == 2);
  CHECK(capacity.reservable_units == 2);
  CHECK_FALSE(rx.try_acquire({traffic_class::speculative, 3}).valid());
  CHECK(rx.capacity().reserved_units == 2);

  // An admitted demand read starts on the driver's next turn, ahead of the legacy backlog.
  auto demand = rx.try_acquire({traffic_class::demand, 1});
  REQUIRE(demand.valid());
  auto wanted = rx.submit(demand, read_of(file, {range{MiB, MiB}}));
  REQUIRE(wanted->wait_for(wait_bound));
  REQUIRE(wanted->result().ok());
  CHECK(extents_hold_file_bytes(wanted->result()));

  // A footer read as unleased metadata, and under a metadata ticket.
  auto footer =
    rx.submit_unleased(read_of(file, {range{4 * MiB - 8 * KiB, 8 * KiB}}), traffic_class::metadata);
  REQUIRE(footer->wait_for(wait_bound));
  REQUIRE(footer->result().ok());
  CHECK(extents_hold_file_bytes(footer->result()));
  auto ticket = rx.try_acquire({traffic_class::metadata, 1});
  REQUIRE(ticket.valid());
  auto probe = rx.submit(ticket, read_of(file, {range{0, 4 * KiB}}));
  REQUIRE(probe->wait_for(wait_bound));
  CHECK(probe->result().ok());

  // Spill: a write and its flush on the same ring, under its own lease.
  auto spill = tx.try_acquire({traffic_class::spill, 1});
  REQUIRE(spill.valid());
  auto target = dir.writable("spill");
  auto source = aligned_span(256 * KiB);
  for (std::size_t i = 0; i < source.size; ++i) {
    source.data[i] = file_byte(i);
  }
  tx_request write;
  write.object = target;
  write.extents.push_back(tx_extent{range{0, 256 * KiB}, source, 0});
  write.flush  = true;
  auto spilled = tx.submit(spill, std::move(write));
  REQUIRE(spilled->wait_for(wait_bound));
  REQUIRE(spilled->result().ok());
  CHECK(spilled->result().bytes == 256 * KiB);
  CHECK(spilled->result().flushed);

  // All that while nothing moved for the held traffic, and legacy never got a second unit.
  CHECK_FALSE(legacy_a->ready());
  CHECK_FALSE(legacy_b->ready());
  CHECK_FALSE(scan_c->ready());
  CHECK_FALSE(scan_d->ready());
  CHECK(rx.capacity().unleased_busy_units == 1);

  slow_c.feed();
  slow_d.feed();
  slow_a.feed();
  slow_b.feed();
  for (auto const& operation : {legacy_a, legacy_b, scan_c, scan_d}) {
    REQUIRE(operation->wait_for(wait_bound));
    CHECK(operation->result().ok());
    CHECK(extents_hold_file_bytes(operation->result()));
  }
  scan.release();
  demand.release();
  ticket.release();
  spill.release();
  capacity = rx.capacity();
  CHECK(capacity.reserved_units == 0);
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.unleased_busy_units == 0);
  CHECK(capacity.control_busy_units == 0);
}

TEST_CASE("uring exec context: writes, flush and what a write is refused for", "[io_exec][uring]")
{
  scratch_dir dir;
  auto context = exec_context::create(small_ring());
  auto& tx     = context->tx();

  SECTION("aligned and unaligned extents land where they belong")
  {
    auto target  = dir.writable("out");
    auto aligned = aligned_span(MiB);
    auto ragged  = make_span(5000);
    for (std::size_t i = 0; i < aligned.size; ++i) {
      aligned.data[i] = file_byte(i);
    }
    for (std::size_t i = 0; i < ragged.size; ++i) {
      ragged.data[i] = file_byte(MiB + 100 + i);
    }
    tx_request request;
    request.object = target;
    // Submitted out of file order: a write need not be sorted.
    request.extents.push_back(tx_extent{range{MiB + 100, 5000}, ragged, 1});
    request.extents.push_back(tx_extent{range{0, MiB}, aligned, 0});
    request.flush  = true;
    auto operation = tx.submit_unleased(std::move(request), traffic_class::spill);
    REQUIRE(operation->wait_for(wait_bound));
    auto const& result = operation->result();
    REQUIRE(result.ok());
    CHECK(result.bytes == MiB + 5000);
    CHECK(result.physical_ops == 3);
    CHECK(result.flushed);
    REQUIRE(result.extents.size() == 2);
    CHECK(result.extents[0] == extent_status::valid);
    CHECK(result.extents[1] == extent_status::valid);
    CHECK(target->size() == MiB + 100 + 5000);  // the object grew with the writes

    auto const written = dir.contents("out");
    REQUIRE(written.size() == MiB + 100 + 5000);
    CHECK(holds_file_bytes(written.data(), 0, MiB));
    CHECK(holds_file_bytes(written.data() + MiB + 100, MiB + 100, 5000));
    CHECK(context->stats().writes == 2);
    CHECK(context->stats().flushes == 1);

    // And it reads back through the RX side of the same ring.
    auto back = context->rx().submit_unleased(read_of(target, {range{0, MiB}}));
    REQUIRE(back->wait_for(wait_bound));
    REQUIRE(back->result().ok());
    CHECK(extents_hold_file_bytes(back->result()));
  }

  SECTION("a flush alone")
  {
    tx_request request;
    request.object = dir.writable("empty");
    request.flush  = true;
    auto operation = tx.submit_unleased(std::move(request));
    REQUIRE(operation->wait_for(wait_bound));
    CHECK(operation->result().ok());
    CHECK(operation->result().flushed);
    CHECK(operation->result().bytes == 0);
  }

  SECTION("refusals complete the operation before submit returns")
  {
    auto source = make_span(8 * KiB);

    tx_request read_only;
    read_only.object = dir.file("ro", 4 * KiB);
    read_only.extents.push_back(tx_extent{range{0, 4 * KiB}, source, 0});
    auto refused = tx.submit_unleased(std::move(read_only));
    REQUIRE(refused->ready());
    CHECK(code_of(refused->result().error) == std::errc::bad_file_descriptor);

    tx_request overlapping;
    overlapping.object = dir.writable("overlap");
    overlapping.extents.push_back(tx_extent{range{0, 4 * KiB}, source, 0});
    overlapping.extents.push_back(tx_extent{range{2 * KiB, 4 * KiB}, source, 1});
    refused = tx.submit_unleased(std::move(overlapping));
    REQUIRE(refused->ready());
    CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::invalid_request));

    // A lease of another context is no lease here.
    auto other   = exec_context::create(small_ring());
    auto foreign = other->tx().try_acquire({traffic_class::spill, 1});
    REQUIRE(foreign.valid());
    tx_request request;
    request.object = dir.writable("foreign");
    request.extents.push_back(tx_extent{range{0, 4 * KiB}, source, 0});
    refused = tx.submit(foreign, std::move(request));
    REQUIRE(refused->ready());
    CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::no_lease));
    CHECK(context->stats().writes == 0);
  }
}

TEST_CASE("uring exec context: cancellation and a failed read", "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("data", MiB);
  auto context = exec_context::create(small_ring(2));
  auto& rx     = context->rx();
  CHECK(rx.set_protected_units(1) == 1);  // unleased work runs one operation at a time

  held_file slow(4 * KiB);
  auto held   = rx.submit_unleased(read_of(slow.object, {range{0, 4 * KiB}}));
  auto queued = rx.submit_unleased(read_of(file, {range{0, 64 * KiB}}));
  REQUIRE(eventually([&] { return rx.capacity().unleased_busy_units == 1; }));
  CHECK_FALSE(queued->ready());

  // Interest withdrawn before the read was issued: it never touches the ring.
  queued->cancel();
  REQUIRE(queued->wait_for(wait_bound));
  CHECK(code_of(queued->result().error) == make_error_code(io_exec_errc::cancelled));
  REQUIRE(queued->result().extents.size() == 1);
  CHECK(queued->result().extents[0].status == extent_status::cancelled);
  CHECK(context->stats().reads == 0);

  // The device ends the held read short: a failure, with the unit back before it is reported.
  slow.close_writer();
  REQUIRE(held->wait_for(wait_bound));
  CHECK_FALSE(held->result().ok());
  REQUIRE(held->result().extents.size() == 1);
  CHECK(held->result().extents[0].status == extent_status::failed);
  CHECK(rx.capacity().unleased_busy_units == 0);

  // The context keeps working.
  auto next = rx.submit_unleased(read_of(file, {range{0, 64 * KiB}}));
  REQUIRE(next->wait_for(wait_bound));
  CHECK(next->result().ok());
}

TEST_CASE("uring exec context: stop settles queued work and a later use restarts the ring",
          "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("data", MiB);
  auto context = exec_context::create(small_ring(2));
  auto& rx     = context->rx();
  CHECK(rx.set_protected_units(1) == 1);

  held_file slow(4 * KiB);
  auto held   = rx.submit_unleased(read_of(slow.object, {range{0, 4 * KiB}}));
  auto queued = rx.submit_unleased(read_of(file, {range{0, 64 * KiB}}));
  REQUIRE(eventually([&] { return rx.capacity().unleased_busy_units == 1; }));

  // Stop waits for what is on the ring; what was never issued settles as shutdown first.
  std::thread stopper([&] { context->stop(); });
  bool const settled = queued->wait_for(wait_bound);
  slow.feed();  // on every path, so that the stopper can finish
  stopper.join();
  REQUIRE(settled);
  CHECK(code_of(queued->result().error) == make_error_code(io_exec_errc::shutdown));
  REQUIRE(held->wait_for(wait_bound));
  CHECK(held->result().ok());
  CHECK(rx.capacity().ready_units == 0);

  // The units outlive a stop: a lease can still be taken, and the next submission starts a new
  // ring.
  auto lease = rx.try_acquire({traffic_class::demand, 1});
  REQUIRE(lease.valid());
  auto again = rx.submit(lease, read_of(file, {range{0, 64 * KiB}}));
  REQUIRE(again->wait_for(wait_bound));
  REQUIRE(again->result().ok());
  CHECK(extents_hold_file_bytes(again->result()));
  CHECK(rx.capacity().ready_units == 2);

  // Shutdown is for good.
  context->shutdown();
  CHECK_FALSE(rx.try_acquire({traffic_class::demand, 1}).valid());
  auto refused = rx.submit_unleased(read_of(file, {range{0, 64 * KiB}}));
  REQUIRE(refused->ready());
  CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::shutdown));
}

TEST_CASE("uring exec context: the context may be dropped from a completion callback",
          "[io_exec][uring]")
{
  scratch_dir dir;
  auto file    = dir.file("data", MiB);
  auto context = exec_context::create(small_ring(2));
  held_file slow(4 * KiB);
  auto operation = context->rx().submit_unleased(read_of(slow.object, {range{0, 4 * KiB}}));

  auto holder = std::make_shared<std::shared_ptr<exec_context>>(std::move(context));
  std::atomic<bool> dropped{false};
  operation->on_complete([holder, &dropped](staged_result const&) {
    holder->reset();  // the last reference, on the driver thread
    dropped.store(true);
  });
  holder.reset();
  slow.feed();
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
  REQUIRE(eventually([&] { return dropped.load(); }));
}

TEST_CASE("uring reactor exposes its execution contexts", "[io_exec][uring]")
{
  scratch_dir dir;
  auto file = dir.file("data", 2 * MiB);
  // A host-only reactor: no staging, no GPU.  Its legacy worker is never started here.
  cucascade::io::uring::config config;
  config.exec_queue_depth    = 4;
  config.exec_metadata_units = 1;
  uring_reactor reactor(std::make_shared<uring_reactor::reactor_context>(config, nullptr), "t");

  auto capacity = reactor.rx().capacity();
  CHECK(capacity.units == 4);
  CHECK(capacity.control_units == 1);
  CHECK(reactor.rx().capabilities().backend == execution_backend::uring);
  CHECK(reactor.tx().capabilities().tx_host);

  auto lease = reactor.rx().try_acquire({traffic_class::demand, 2});
  REQUIRE(lease.valid());
  auto operation = reactor.rx().submit(lease, read_of(file, {range{0, MiB}, range{MiB, MiB}}));
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  CHECK(extents_hold_file_bytes(operation->result()));

  // The reactor's shutdown stops the ring; using the context again brings it back.
  reactor.shutdown();
  CHECK(reactor.rx().capacity().ready_units == 0);
  operation = reactor.rx().submit(lease, read_of(file, {range{4 * KiB, 8 * KiB}}));
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  CHECK(extents_hold_file_bytes(operation->result()));
}
