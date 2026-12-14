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

// The REST reactor's connections as an rx_context of the I/O execution contract, against the
// loopback range server.  Host-only: every read goes into attached host spans and no test makes
// a CUDA call.  Every wait is bounded and the fixture releases the server's holds and stops the
// reactor on every exit path.

#include "io/execution/exec_test_utils.hpp"
#include "io/rest/rest_contract_test_utils.hpp"

#include <cucascade/io/execution/managed_reader.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::rest::rest_io_object;
using cucascade::io::rest::rest_reactor;
using cucascade::io::testing::fake_storage_pool;
using cucascade::io::testing::gated_copy_engine;
using cucascade::test::key_response_script;
using cucascade::test::loopback_range_server;
using cucascade::test::range_fault_policy;
using cucascade::test::range_response_control;
using cucascade::test::response_body_policy;
using cucascade::test::rest_test_payload;
using cucascade::test::scripted_response;
using namespace std::chrono_literals;

/// Geometry small enough for a loopback object: GETs of 64 KiB to 256 KiB, 128 KiB preferred.
rest::config exec_config(std::size_t connections, std::size_t metadata_connections = 0)
{
  auto cfg                 = cucascade::test::rest_contract_config();
  cfg.max_connections      = connections;
  cfg.metadata_connections = metadata_connections;
  cfg.min_segment_bytes    = 64 * KiB;
  cfg.max_segment_bytes    = 256 * KiB;
  cfg.exec_target_bytes    = 128 * KiB;
  cfg.exec_max_gap_bytes   = 16 * KiB;
  // A held response must outlast the test's own bound, not time out under it.
  cfg.request_timeout_s = 120;
  return cfg;
}

/// A response script that holds every GET of a key before its first body byte.
key_response_script held_by(std::shared_ptr<range_response_control> const& control)
{
  response_body_policy body;
  body.hold_after_bytes = 0;
  body.control          = control;
  scripted_response step;
  step.body = std::move(body);
  key_response_script script;
  script.gets.push_back(std::move(step));
  return script;
}

/// A loopback server and one started reactor.  GETs of the keys "scan" and "legacy" are held
/// until released (when the rig was asked to hold them); every other key answers at once.
struct rest_rig {
  explicit rest_rig(rest::config cfg, bool hold = false, range_fault_policy fault = {})
    : payload(rest_test_payload(MiB)),
      scan_hold(std::make_shared<range_response_control>()),
      legacy_hold(std::make_shared<range_response_control>()),
      server(payload, std::move(fault), {}, scripts(hold)),
      reactor(cucascade::test::make_rest_contract_reactor(server, cfg))
  {
    reactor->start();
  }

  ~rest_rig()
  {
    scan_hold->release_all();
    legacy_hold->release_all();
    reactor->shutdown();
  }

  rest_rig(rest_rig const&)            = delete;
  rest_rig& operator=(rest_rig const&) = delete;

  [[nodiscard]] std::unordered_map<std::string, key_response_script> scripts(bool hold) const
  {
    std::unordered_map<std::string, key_response_script> out;
    if (hold) {
      out.emplace("scan", held_by(scan_hold));
      out.emplace("legacy", held_by(legacy_hold));
    }
    return out;
  }

  [[nodiscard]] rx_context& rx() const { return reactor->rx(); }

  [[nodiscard]] std::shared_ptr<rest_io_object> object(std::string const& key,
                                                       std::string etag = {}) const
  {
    return std::make_shared<rest_io_object>(
      "s3://bucket/" + key, "bucket", key, payload.size(), std::move(etag));
  }

  /// A read of @p ranges of @p key, each range into its own heap span.
  [[nodiscard]] rx_request request(std::string const& key, std::vector<range> const& ranges) const
  {
    rx_request out;
    out.object  = object(key);
    out.extents = extents_for(ranges);
    return out;
  }

  /// Whether every valid extent of @p result holds the object's bytes of its range.
  [[nodiscard]] bool holds_payload(staged_result const& result) const
  {
    return std::ranges::all_of(result.extents, [&](staged_extent const& extent) {
      return !extent.valid() ||
             std::equal(extent.storage.data,
                        extent.storage.data + extent.file.size,
                        payload.begin() + static_cast<std::ptrdiff_t>(extent.file.offset));
    });
  }

  /// A managed (unleased, load-balanced-path) host read of @p where of key "legacy", as
  /// rest_reactor::host_read issues it, without blocking.
  [[nodiscard]] cucascade::exec::semi_future<std::size_t> legacy_read(range where,
                                                                      std::uint8_t* destination)
  {
    auto coordinator = std::make_shared<grouped_coordinator>(where.size, 1);
    auto future      = coordinator->get_future();
    std::vector<prepared_io_slice> slices;
    slices.emplace_back(where, host_buffer{destination});
    reactor->enqueue(grouped_io_request::create(object("legacy"), std::move(slices), coordinator));
    return future;
  }

  std::vector<std::uint8_t> payload;
  std::shared_ptr<range_response_control> scan_hold;
  std::shared_ptr<range_response_control> legacy_hold;
  loopback_range_server server;
  std::unique_ptr<rest_reactor> reactor;
};

/// Poll @p ready until it holds or the bound passes.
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

/// The context as the shared pointer the managed reader takes; the rig owns the reactor.
[[nodiscard]] std::shared_ptr<rx_context> borrow(rx_context& context)
{
  return std::shared_ptr<rx_context>(std::shared_ptr<void>{}, &context);
}

}  // namespace

TEST_CASE("rest rx: capabilities and capacity describe the connections", "[io_exec][rest]")
{
  rest_rig r(exec_config(4));
  auto const caps = r.rx().capabilities();
  CHECK(caps.backend == execution_backend::rest);
  CHECK(caps.rx_host);
  CHECK_FALSE(caps.rx_device);
  CHECK_FALSE(caps.tx_host);
  CHECK_FALSE(caps.tx_device);
  CHECK(caps.leases);
  CHECK(caps.fixed_driver);
  CHECK(caps.gather);
  CHECK(caps.gap_fusion);
  CHECK(caps.alignment == 1);
  CHECK(caps.min_op_bytes == 64 * KiB);
  CHECK(caps.target_op_bytes == 128 * KiB);
  CHECK(caps.max_op_bytes == 256 * KiB);
  CHECK(caps.max_gap_bytes == 16 * KiB);

  // No metadata pool unless one is configured: existing callers keep every connection.
  auto const capacity = r.rx().capacity();
  CHECK(capacity.units == 4);
  CHECK(capacity.control_units == 0);
  CHECK(capacity.protected_units == 0);
  CHECK(capacity.reservable_units == 4);
  CHECK(capacity.reserved_units == 0);

  // The pool can be set at run time, but never to every connection.
  CHECK(r.rx().set_control_units(1) == 1);
  CHECK(r.rx().capacity().control_units == 1);
  CHECK(r.rx().capacity().reservable_units == 3);
  CHECK(r.rx().set_control_units(99) == 3);
  CHECK(r.rx().set_control_units(0) == 0);
  CHECK(r.rx().capacity().reservable_units == 4);
}

TEST_CASE("rest rx: eight adjacent chunks under a one-connection lease are one GET",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(2));
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(lease);

  std::vector<range> chunks;
  for (std::size_t i = 0; i < 8; ++i) {
    chunks.push_back(range{64 * KiB + i * 16 * KiB, 16 * KiB});
  }
  auto operation = r.rx().submit(lease, r.request("scan", chunks));
  REQUIRE(operation->wait_for(wait_bound));

  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.physical_ops == 1);
  CHECK(result.physical_bytes == 128 * KiB);
  CHECK(result.logical_bytes == 128 * KiB);
  REQUIRE(result.extents.size() == 8);
  CHECK(std::ranges::all_of(result.extents, [](auto const& extent) { return extent.valid(); }));
  CHECK(r.holds_payload(result));

  auto const gets = r.server.get_requests();
  REQUIRE(gets.size() == 1);
  REQUIRE(gets[0].ranges.size() == 1);
  CHECK(gets[0].ranges[0] == "bytes=65536-196607");

  // The GET is over: its connection is idle again and still the lease's.
  auto const capacity = r.rx().capacity();
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.reserved_units == 1);
  CHECK(lease.idle_units() == 1);
  CHECK(r.reactor->stats().exec_reads + r.reactor->stats().exec_gets >= 1);
}

TEST_CASE("rest rx: a read is cut for the connections its lease holds", "[io_exec][rest]")
{
  rest_rig r(exec_config(4), /*hold=*/true);
  auto lease = r.rx().try_acquire({traffic_class::demand, 2, 0});
  REQUIRE(lease);

  // 256 KiB with two idle connections: two GETs of the preferred 128 KiB, both at once.
  auto operation = r.rx().submit(lease, r.request("scan", {range{0, 256 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(2, wait_bound));
  CHECK(r.rx().capacity().leased_busy_units == 2);
  CHECK(lease.idle_units() == 0);
  CHECK_FALSE(operation->ready());

  r.scan_hold->release_all();
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.physical_ops == 2);
  CHECK(result.logical_bytes == 256 * KiB);
  CHECK(r.holds_payload(result));
  CHECK(r.server.peak_active_gets() == 2);
  CHECK(r.rx().capacity().leased_busy_units == 0);
}

TEST_CASE("rest rx: a gap is bridged into scratch only when the request brings scratch",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(2));
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(lease);
  std::vector<range> const parts{range{0, 32 * KiB}, range{40 * KiB, 24 * KiB}};

  SECTION("with scratch: one GET, the gap is read and dropped")
  {
    auto request    = r.request("scan", parts);
    request.scratch = make_span(8 * KiB);
    auto operation  = r.rx().submit(lease, std::move(request));
    REQUIRE(operation->wait_for(wait_bound));
    auto const& result = operation->result();
    REQUIRE(result.ok());
    CHECK(result.physical_ops == 1);
    CHECK(result.physical_bytes == 64 * KiB);
    CHECK(result.logical_bytes == 56 * KiB);  // the gap is not counted
    CHECK(r.holds_payload(result));
    CHECK(r.server.get_count() == 1);
  }

  SECTION("without scratch: one GET per range")
  {
    auto operation = r.rx().submit(lease, r.request("scan", parts));
    REQUIRE(operation->wait_for(wait_bound));
    auto const& result = operation->result();
    REQUIRE(result.ok());
    CHECK(result.physical_ops == 2);
    CHECK(result.physical_bytes == 56 * KiB);
    CHECK(result.logical_bytes == 56 * KiB);
    CHECK(r.holds_payload(result));
    CHECK(r.server.get_count() == 2);
  }
}

TEST_CASE("rest rx: a range past the end is cut at the end of the object", "[io_exec][rest]")
{
  rest_rig r(exec_config(1));
  auto operation = r.rx().submit_unleased(
    r.request("scan", {range{MiB - 4 * KiB, 16 * KiB}, range{2 * MiB, 4 * KiB}}),
    traffic_class::demand);
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  REQUIRE(result.extents.size() == 2);
  CHECK(result.extents[0].valid());
  CHECK(result.extents[0].at_eof);
  CHECK(result.extents[0].file.size == 4 * KiB);
  CHECK(result.extents[1].valid());
  CHECK(result.extents[1].at_eof);
  CHECK(result.extents[1].file.empty());
  CHECK(result.logical_bytes == 4 * KiB);
  CHECK(r.holds_payload(result));
  CHECK(r.server.get_count() == 1);
}

TEST_CASE("rest rx: leased demand, metadata and the managed backlog each get their connections",
          "[io_exec][rest]")
{
  // Four connections: one for metadata, three general, two of those protected for leases.
  rest_rig r(exec_config(4, /*metadata_connections=*/1), /*hold=*/true);
  REQUIRE(r.rx().set_protected_units(2) == 2);
  auto capacity = r.rx().capacity();
  CHECK(capacity.units == 4);
  CHECK(capacity.control_units == 1);
  CHECK(capacity.protected_units == 2);
  CHECK(capacity.reservable_units == 3);

  // A managed backlog of four reads.  Unleased work may hold one general connection, so one
  // GET goes out (and is held by the server) and three reads wait.
  std::vector<std::vector<std::uint8_t>> legacy_bytes(4, std::vector<std::uint8_t>(64 * KiB));
  std::vector<cucascade::exec::semi_future<std::size_t>> legacy;
  for (std::size_t i = 0; i < legacy_bytes.size(); ++i) {
    legacy.push_back(r.legacy_read(range{i * 64 * KiB, 64 * KiB}, legacy_bytes[i].data()));
  }
  REQUIRE(r.legacy_hold->wait_for_holds(1, wait_bound));
  CHECK(r.rx().capacity().unleased_busy_units == 1);

  // The protected connections are there for a lease whatever the backlog...
  auto demand = r.rx().try_acquire({traffic_class::demand, 2, 0});
  REQUIRE(demand);
  // ...and once they are taken a further borrow fails at once: nothing is reservable.
  CHECK(r.rx().capacity().reservable_units == 0);
  CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1, 0}));
  CHECK_FALSE(r.rx().try_acquire({traffic_class::speculative, 1, 0}));

  // The admitted read starts on the worker's next turn, ahead of the three queued reads.
  auto scan = r.rx().submit(demand, r.request("scan", {range{0, 256 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(2, wait_bound));
  capacity = r.rx().capacity();
  CHECK(capacity.leased_busy_units == 2);
  CHECK(capacity.unleased_busy_units == 1);
  CHECK(capacity.control_busy_units == 0);
  CHECK(r.server.get_count("legacy") == 1);

  // Every general connection is busy and held.  Metadata still completes: an ordinary host read
  // submitted as metadata (a footer read that missed the stash)...
  auto footer = r.rx().submit_unleased(r.request("meta", {range{MiB - 8 * KiB, 8 * KiB}}),
                                       traffic_class::metadata);
  REQUIRE(footer->wait_for(wait_bound));
  REQUIRE(footer->result().ok());
  CHECK(r.holds_payload(footer->result()));
  // ...the same under a metadata lease, a ticket for the pool...
  auto ticket = r.rx().try_acquire({traffic_class::metadata, 1, 0});
  REQUIRE(ticket);
  CHECK_FALSE(r.rx().try_acquire({traffic_class::metadata, 2, 0}));  // larger than the pool
  auto leased_footer = r.rx().submit(ticket, r.request("meta", {range{0, 4 * KiB}}));
  REQUIRE(leased_footer->wait_for(wait_bound));
  REQUIRE(leased_footer->result().ok());
  CHECK(r.holds_payload(leased_footer->result()));
  // ...and a control-plane call.
  auto head =
    std::async(std::launch::async, [&] { return r.reactor->head_object("bucket", "meta"); });
  REQUIRE(head.wait_for(wait_bound) == std::future_status::ready);
  CHECK(head.get().object_size == r.payload.size());

  // Nothing else moved meanwhile.
  CHECK_FALSE(scan->ready());
  CHECK(r.server.get_count("legacy") == 1);
  CHECK(std::ranges::none_of(legacy, [](auto const& future) { return future.is_ready(); }));
  capacity = r.rx().capacity();
  CHECK(capacity.leased_busy_units == 2);
  CHECK(capacity.unleased_busy_units == 1);
  CHECK(capacity.control_busy_units == 0);

  // The scan completes; its connections are idle in the lease and the backlog still cannot
  // have them.
  r.scan_hold->release_all();
  REQUIRE(scan->wait_for(wait_bound));
  REQUIRE(scan->result().ok());
  CHECK(r.holds_payload(scan->result()));
  CHECK(demand.idle_units() == 2);
  CHECK(r.server.get_count("legacy") == 1);

  // The backlog drains on its one connection once its responses are let go.
  r.legacy_hold->release_all();
  for (std::size_t i = 0; i < legacy.size(); ++i) {
    REQUIRE(eventually([&] { return legacy[i].is_ready(); }));
    CHECK(std::move(legacy[i]).get() == 64 * KiB);
    CHECK(std::equal(legacy_bytes[i].begin(),
                     legacy_bytes[i].end(),
                     r.payload.begin() + static_cast<std::ptrdiff_t>(i * 64 * KiB)));
  }
  demand.release();
  capacity = r.rx().capacity();
  CHECK(capacity.reserved_units == 0);
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.unleased_busy_units == 0);
  CHECK(capacity.control_busy_units == 0);
}

TEST_CASE("rest rx: without a metadata pool the managed path keeps every connection",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(4), /*hold=*/true);
  std::vector<std::vector<std::uint8_t>> bytes(4, std::vector<std::uint8_t>(64 * KiB));
  std::vector<cucascade::exec::semi_future<std::size_t>> reads;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    reads.push_back(r.legacy_read(range{i * 64 * KiB, 64 * KiB}, bytes[i].data()));
  }
  // All four at once, as before the ledger existed.
  REQUIRE(r.legacy_hold->wait_for_holds(4, wait_bound));
  auto const capacity = r.rx().capacity();
  CHECK(capacity.unleased_busy_units == 4);
  CHECK(capacity.reservable_units == 0);
  CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1, 0}));

  r.legacy_hold->release_all();
  for (auto& read : reads) {
    REQUIRE(eventually([&] { return read.is_ready(); }));
    CHECK(std::move(read).get() == 64 * KiB);
  }
  REQUIRE(eventually([&] { return r.rx().capacity().unleased_busy_units == 0; }));
  CHECK(r.rx().capacity().reservable_units == 4);
}

TEST_CASE("rest rx: lowering the protected units wakes the worker for the managed backlog",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(2));
  REQUIRE(r.rx().set_protected_units(2) == 2);
  std::vector<std::uint8_t> bytes(64 * KiB);
  auto read = r.legacy_read(range{0, 64 * KiB}, bytes.data());
  // Both connections are for leases only: the managed read waits, with nothing in flight.
  std::this_thread::sleep_for(50ms);
  CHECK_FALSE(read.is_ready());
  CHECK(r.server.get_count() == 0);

  CHECK(r.rx().set_protected_units(0) == 0);
  REQUIRE(eventually([&] { return read.is_ready(); }));
  CHECK(std::move(read).get() == 64 * KiB);
  CHECK(std::equal(bytes.begin(), bytes.end(), r.payload.begin()));
}

TEST_CASE("rest rx: one connection, two windows, the second GET completes before the first copy",
          "[io_exec][rest][managed]")
{
  rest_rig r(exec_config(1));
  auto pool   = std::make_shared<fake_storage_pool>(16, 16 * KiB);
  auto copies = std::make_shared<gated_copy_engine>(/*held=*/true);
  auto reader =
    managed_reader::create(borrow(r.rx()),
                           copies,
                           pool,
                           {.window_bytes = 128 * KiB, .floor_windows = 1, .max_windows = 2});
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(lease);

  std::vector<std::uint8_t> device(256 * KiB, 0);
  managed_read request;
  request.object = r.object("scan");
  request.destinations.push_back(logical_destination{range{0, 256 * KiB}, device.data()});
  request.kind   = copy_kind::host_to_device;
  auto operation = reader->read(std::move(request), lease);

  // Both windows are read on the one connection while neither copy has retired: the GET of
  // window B did not wait for the copy of window A.
  REQUIRE(eventually([&] { return copies->submitted() == 2; }));
  CHECK(copies->pending() == 2);
  CHECK(r.server.get_count() == 2);
  CHECK(r.server.peak_active_gets() == 1);
  CHECK_FALSE(operation->ready());
  // Execution is back (the connection is idle in the lease); only storage is held.
  REQUIRE(eventually([&] { return r.rx().capacity().leased_busy_units == 0; }));
  CHECK(lease.idle_units() == 1);
  CHECK(pool->outstanding_blocks() == 16);
  CHECK(device[0] == 0);

  // The first copy retires: its window is reusable, the read is still pending.
  copies->release(1);
  CHECK(copies->poll() == 1);
  CHECK_FALSE(operation->ready());
  CHECK(std::equal(device.begin(), device.begin() + 128 * KiB, r.payload.begin()));

  copies->release(1);
  CHECK(copies->poll() == 1);
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().bytes == 256 * KiB);
  CHECK(operation->result().physical_ops == 2);
  CHECK(std::equal(device.begin(), device.end(), r.payload.begin()));
  CHECK(pool->outstanding_blocks() == 8);  // the extra window went back, the floor stays
}

TEST_CASE("rest rx: a read inside the footer stash completes inline, without a connection",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(1), /*hold=*/true);
  auto const window_lo = r.payload.size() - 16 * KiB;
  auto stash           = rest::make_shared_byte_span(std::vector<std::uint8_t>(
    r.payload.begin() + static_cast<std::ptrdiff_t>(window_lo), r.payload.end()));
  auto object          = std::make_shared<rest_io_object>(
    "s3://bucket/scan", "bucket", "scan", r.payload.size(), window_lo, stash);

  // The one connection is busy and held: a stash hit does not need it.
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(lease);
  auto busy = r.rx().submit(lease, r.request("scan", {range{0, 64 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(1, wait_bound));

  rx_request footer;
  footer.object  = object;
  footer.extents = extents_for(std::vector<range>{range{window_lo + KiB, 8 * KiB}});
  auto hit       = r.rx().submit_unleased(std::move(footer), traffic_class::metadata);
  REQUIRE(hit->ready());  // before submit returned
  REQUIRE(hit->result().ok());
  CHECK(hit->result().physical_ops == 0);
  CHECK(hit->result().logical_bytes == 8 * KiB);
  CHECK(r.holds_payload(hit->result()));
  CHECK(r.server.get_count() == 1);  // only the held scan

  r.scan_hold->release_all();
  REQUIRE(busy->wait_for(wait_bound));
  CHECK(busy->result().ok());
}

TEST_CASE("rest rx: a transient failure is retried on the transport", "[io_exec][rest]")
{
  range_fault_policy fault;
  fault.fail_first_gets = 1;
  rest_rig r(exec_config(1), /*hold=*/false, fault);
  auto lease     = r.rx().try_acquire({traffic_class::demand, 1, 0});
  auto operation = r.rx().submit(lease, r.request("scan", {range{0, 64 * KiB}}));
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.physical_ops == 1);  // one operation, however many attempts it took
  CHECK(r.holds_payload(result));
  CHECK(r.server.get_count() == 2);
  CHECK(r.rx().capacity().leased_busy_units == 0);
}

TEST_CASE("rest rx: a changed object fails the extents it touches and publishes nothing",
          "[io_exec][rest]")
{
  range_fault_policy fault;
  fault.successful_get_etag = "\"v2\"";
  rest_rig r(exec_config(1), /*hold=*/false, fault);
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});

  rx_request request;
  request.object  = r.object("scan", "\"v1\"");
  request.extents = extents_for(std::vector<range>{range{0, 64 * KiB}});
  auto operation  = r.rx().submit(lease, std::move(request));
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  REQUIRE(result.extents.size() == 1);
  CHECK(result.extents[0].status == extent_status::failed);
  CHECK(result.logical_bytes == 0);
  CHECK_FALSE(result.covers(range{0, 64 * KiB}));
  CHECK_THROWS_AS(std::rethrow_exception(result.error), object_changed_error);
  // The precondition travelled with the GET, and a version mismatch is not retried.
  auto const gets = r.server.get_requests();
  REQUIRE(gets.size() == 1);
  REQUIRE(gets[0].if_match.size() == 1);
  CHECK(gets[0].if_match[0] == "\"v1\"");
  CHECK(r.rx().capacity().leased_busy_units == 0);
  CHECK(lease.idle_units() == 1);
}

TEST_CASE("rest rx: cancelling drops what was not issued and keeps what is in flight",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(1), /*hold=*/true);
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  // Three ranges that cannot share a GET (each is a whole preferred GET): three operations,
  // one connection.
  auto operation = r.rx().submit(
    lease,
    r.request("scan",
              {range{0, 128 * KiB}, range{256 * KiB, 128 * KiB}, range{512 * KiB, 128 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(1, wait_bound));

  operation->cancel();
  CHECK_FALSE(operation->ready());  // the GET in flight keeps its connection until it is over
  r.scan_hold->release_all();
  REQUIRE(operation->wait_for(wait_bound));

  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  CHECK(code_of(result.error) == make_error_code(io_exec_errc::cancelled));
  REQUIRE(result.extents.size() == 3);
  CHECK(result.extents[0].valid());
  CHECK(result.extents[1].status == extent_status::cancelled);
  CHECK(result.extents[2].status == extent_status::cancelled);
  CHECK(result.physical_ops == 1);
  CHECK(r.holds_payload(result));
  CHECK(r.server.get_count() == 1);
  CHECK(r.rx().capacity().leased_busy_units == 0);
  CHECK(lease.idle_units() == 1);
}

TEST_CASE("rest rx: work queued under a released lease still runs, unreserved", "[io_exec][rest]")
{
  rest_rig r(exec_config(1), /*hold=*/true);
  auto lease  = r.rx().try_acquire({traffic_class::demand, 1, 0});
  auto first  = r.rx().submit(lease, r.request("scan", {range{0, 64 * KiB}}));
  auto second = r.rx().submit(lease, r.request("scan", {range{64 * KiB, 64 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(1, wait_bound));

  lease.release();
  CHECK(r.rx().capacity().reserved_units == 1);  // the busy unit returns with its GET
  r.scan_hold->release_all();
  REQUIRE(first->wait_for(wait_bound));
  REQUIRE(second->wait_for(wait_bound));
  CHECK(first->result().ok());
  CHECK(second->result().ok());
  CHECK(r.holds_payload(second->result()));
  REQUIRE(eventually([&] { return r.rx().capacity().unleased_busy_units == 0; }));
  auto const capacity = r.rx().capacity();
  CHECK(capacity.reserved_units == 0);
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.reservable_units == 1);
}

TEST_CASE("rest rx: warming a lease connects its units", "[io_exec][rest]")
{
  rest_rig r(exec_config(4));
  // One read tells the worker which endpoint its connections go to.
  auto first =
    r.rx().submit_unleased(r.request("scan", {range{0, 4 * KiB}}), traffic_class::demand);
  REQUIRE(first->wait_for(wait_bound));
  REQUIRE(first->result().ok());
  REQUIRE(eventually([&] { return r.rx().capacity().ready_units == 1; }));

  auto lease = r.rx().try_acquire({traffic_class::demand, 3, 0});
  REQUIRE(lease);
  CHECK(r.rx().warm(lease) <= 3);
  REQUIRE(eventually([&] { return r.rx().capacity().ready_units == 3; }));
  // The warm-up exchanges ran on the lease's own units and gave them back.
  REQUIRE(eventually([&] { return r.rx().capacity().leased_busy_units == 0; }));
  CHECK(lease.idle_units() == 3);
  CHECK(r.server.list_count() == 2);
  CHECK(r.rx().capacity().unleased_busy_units == 0);
}

TEST_CASE("rest rx: shutdown settles accepted reads once and refuses new ones", "[io_exec][rest]")
{
  rest_rig r(exec_config(1), /*hold=*/true);
  auto lease    = r.rx().try_acquire({traffic_class::demand, 1, 0});
  auto inflight = r.rx().submit(lease, r.request("scan", {range{0, 64 * KiB}}));
  auto queued   = r.rx().submit(lease, r.request("scan", {range{64 * KiB, 64 * KiB}}));
  REQUIRE(r.scan_hold->wait_for_holds(1, wait_bound));

  r.reactor->shutdown();
  REQUIRE(inflight->wait_for(wait_bound));
  REQUIRE(queued->wait_for(wait_bound));
  CHECK(code_of(inflight->result().error) == make_error_code(io_exec_errc::shutdown));
  CHECK(code_of(queued->result().error) == make_error_code(io_exec_errc::shutdown));
  CHECK(inflight->result().extents[0].status == extent_status::failed);
  CHECK(queued->result().extents[0].status == extent_status::cancelled);

  auto refused = r.rx().submit(lease, r.request("scan", {range{0, 4 * KiB}}));
  REQUIRE(refused->ready());
  CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::shutdown));

  // Every unit is accounted for once the worker is gone.
  auto const capacity = r.rx().capacity();
  CHECK(capacity.leased_busy_units == 0);
  CHECK(capacity.unleased_busy_units == 0);
  lease.release();
  CHECK(r.rx().capacity().reserved_units == 0);
}

TEST_CASE("rest rx: the context refuses bad submissions before anything is published",
          "[io_exec][rest]")
{
  rest_rig r(exec_config(2));
  rest_rig other(exec_config(2));
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});

  // A lease of another context.
  auto foreign = other.rx().submit(lease, other.request("scan", {range{0, 4 * KiB}}));
  REQUIRE(foreign->ready());
  CHECK(code_of(foreign->result().error) == make_error_code(io_exec_errc::no_lease));

  // An empty lease.
  auto none = r.rx().submit(execution_lease{}, r.request("scan", {range{0, 4 * KiB}}));
  REQUIRE(none->ready());
  CHECK(code_of(none->result().error) == make_error_code(io_exec_errc::no_lease));

  // No object.
  auto request = r.request("scan", {range{0, 4 * KiB}});
  request.object.reset();
  auto objectless = r.rx().submit(lease, std::move(request));
  REQUIRE(objectless->ready());
  CHECK(code_of(objectless->result().error) == make_error_code(io_exec_errc::invalid_request));

  // The context's own shutdown stops leases and reads, not the reactor's other callers.
  r.rx().shutdown();
  CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1, 0}));
  auto late = r.rx().submit(lease, r.request("scan", {range{0, 4 * KiB}}));
  REQUIRE(late->ready());
  CHECK(code_of(late->result().error) == make_error_code(io_exec_errc::shutdown));
  std::vector<std::uint8_t> bytes(4 * KiB);
  auto managed = r.legacy_read(range{0, 4 * KiB}, bytes.data());
  REQUIRE(eventually([&] { return managed.is_ready(); }));
  CHECK(std::move(managed).get() == 4 * KiB);
}
