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

// The REST reactor's connections as a tx_context of the I/O execution contract, against the
// loopback server's in-memory object store.  Host-only: every source is a heap span, the context
// has no host memory resource (part buffers are pageable) and no test makes a CUDA call.  Every
// wait is bounded and the fixture releases the server's holds and stops the reactors on every
// exit path.

#include "io/execution/exec_test_utils.hpp"
#include "io/rest/rest_contract_test_utils.hpp"

#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <cucascade/io/rest/s3/sigv4_authorizer.hpp>
#include <cucascade/io/rest/s3/static_credentials.hpp>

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
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::rest::rest_io_object;
using cucascade::io::rest::rest_ioctx;
using cucascade::io::rest::rest_reactor;
using cucascade::test::loopback_range_server;
using cucascade::test::range_fault_policy;
using cucascade::test::range_response_control;
using cucascade::test::rest_test_payload;
using cucascade::test::s3_write_policy;
using cucascade::test::write_fault;
using cucascade::test::write_kind;
using namespace std::chrono_literals;

constexpr std::size_t part_bytes = 5 * MiB;  // S3's minimum part size

/// @p connections per reactor, parts of 5 MiB.
rest::config tx_config(std::size_t connections, std::size_t write_connections = 0)
{
  auto cfg = cucascade::test::rest_contract_config();
  // No GPU is named: with every GPU hidden (as CTest runs this binary) the pool is the reactors
  // asked for, bound to no device.  With GPUs visible it is that many per GPU.
  cfg.devices.clear();
  cfg.max_connections       = connections;
  cfg.max_write_connections = write_connections;
  cfg.write_split_bytes     = part_bytes;
  // A held response must outlast the test's own bound, not time out under it.
  cfg.request_timeout_s = 120;
  return cfg;
}

/// @p size bytes that differ from part to part (the shared test payload repeats every 256).
std::shared_ptr<std::vector<std::uint8_t>> make_payload(std::size_t size)
{
  auto bytes          = std::make_shared<std::vector<std::uint8_t>>(size);
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  for (auto& byte : *bytes) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    byte = static_cast<std::uint8_t>(state >> 24);
  }
  return bytes;
}

/// A fault that holds the answers of the first @p count requests of @p kind on @p control.
write_fault hold_first(write_kind kind,
                       std::size_t count,
                       std::shared_ptr<range_response_control> const& control)
{
  write_fault fault;
  fault.kind    = kind;
  fault.nth     = 0;
  fault.count   = count;
  fault.what    = write_fault::action::hold;
  fault.control = control;
  return fault;
}

/// A loopback object store (keys never written are 404) and a started pool of reactors over it.
struct tx_rig {
  explicit tx_rig(rest::config cfg, std::vector<write_fault> faults = {}, std::size_t reactors = 1)
    : hold(std::make_shared<range_response_control>()),
      server(rest_test_payload(4096), range_fault_policy{}, {}, {}, policy_of(std::move(faults))),
      ioctx(std::make_shared<rest_ioctx>(
        reactors,
        std::make_shared<rest_reactor::reactor_context>(std::move(cfg), authorizer(), nullptr)))
  {
    ioctx->start();
    contexts = ioctx->tx_contexts();
  }

  ~tx_rig()
  {
    hold->release_all();
    ioctx->shutdown();
  }

  tx_rig(tx_rig const&)            = delete;
  tx_rig& operator=(tx_rig const&) = delete;

  [[nodiscard]] static s3_write_policy policy_of(std::vector<write_fault> faults)
  {
    s3_write_policy policy;
    policy.missing_key_404 = true;
    policy.faults          = std::move(faults);
    return policy;
  }

  [[nodiscard]] std::shared_ptr<rest::request_authorizer> authorizer() const
  {
    rest::s3::static_credentials creds;
    creds.access_key_id     = "AKIAIOSFODNN7EXAMPLE";
    creds.secret_access_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    return std::make_shared<rest::s3::sigv4_presigned_authorizer>(
      creds, "us-east-1", server.endpoint());
  }

  [[nodiscard]] tx_context& tx(std::size_t reactor = 0) const { return *contexts.at(reactor); }

  [[nodiscard]] std::shared_ptr<io_object> open(std::string const& key) const
  {
    return ioctx->open_io_object_for_write("s3://bkt/" + key);
  }

  /// Whether the store holds exactly the first @p size bytes of @p data under @p key.
  [[nodiscard]] bool stored(std::string const& key,
                            std::vector<std::uint8_t> const& data,
                            std::size_t size) const
  {
    auto const object = server.stored_object(key);
    return object.has_value() && object->size() == size &&
           std::equal(object->begin(), object->end(), data.begin());
  }

  std::shared_ptr<range_response_control> hold;  ///< released when the rig goes
  loopback_range_server server;
  std::shared_ptr<rest_ioctx> ioctx;
  std::vector<std::shared_ptr<tx_context>> contexts;
};

/// A write of @p ranges of @p object from the same offsets of @p data.
tx_request request_of(std::shared_ptr<io_object> const& object,
                      std::shared_ptr<std::vector<std::uint8_t>> const& data,
                      std::vector<range> const& ranges,
                      bool flush)
{
  tx_request out;
  out.object = object;
  out.flush  = flush;
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    tx_extent extent;
    extent.file   = ranges[i];
    extent.source = owned_span{data->data() + ranges[i].offset, ranges[i].size, data};
    extent.tag    = i;
    out.extents.push_back(std::move(extent));
  }
  return out;
}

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

[[nodiscard]] bool all_are(std::vector<extent_status> const& extents, extent_status status)
{
  return std::ranges::all_of(extents, [status](extent_status s) { return s == status; });
}

/// A request refused at submission: complete at once, nothing written, @p code as its error.
void require_refused(std::shared_ptr<tx_operation> const& operation,
                     std::size_t extents,
                     io_exec_errc code)
{
  REQUIRE(operation->ready());
  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  CHECK(code_of(result.error) == make_error_code(code));
  CHECK(result.extents.size() == extents);
  CHECK(all_are(result.extents, extent_status::cancelled));
  CHECK(result.bytes == 0);
  CHECK(result.physical_ops == 0);
  CHECK_FALSE(result.flushed);
}

}  // namespace

TEST_CASE("rest tx: capabilities and capacity describe the connections and the part size",
          "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(4));
  REQUIRE_FALSE(r.contexts.empty());
  auto const caps = r.tx().capabilities();
  CHECK(caps.backend == execution_backend::rest);
  CHECK(caps.tx_host);
  CHECK_FALSE(caps.tx_device);
  CHECK_FALSE(caps.rx_host);
  CHECK_FALSE(caps.rx_device);
  CHECK(caps.leases);
  CHECK(caps.fixed_driver);
  CHECK(caps.alignment == 1);
  CHECK(caps.min_op_bytes == 1);
  // One physical operation is one part.
  CHECK(caps.target_op_bytes == part_bytes);
  CHECK(caps.max_op_bytes == part_bytes);

  auto const capacity = r.tx().capacity();
  CHECK(capacity.units == 4);
  CHECK(capacity.reservable_units == 4);
  CHECK(capacity.reserved_units == 0);

  // Reads and writes of a reactor share its connections, so its two contexts share one ledger.
  auto const rx = r.ioctx->rx_contexts();
  REQUIRE(rx.size() == r.contexts.size());
  auto writes = r.tx().try_acquire({traffic_class::spill, 4, 0});
  REQUIRE(writes);
  CHECK(rx.front()->capacity().reserved_units == 4);
  CHECK_FALSE(rx.front()->try_acquire({traffic_class::demand, 1, 0}));
  writes.release();
  CHECK(rx.front()->try_acquire({traffic_class::demand, 1, 0}));
}

TEST_CASE("rest tx: a leased write uploads whole parts on the lease's connections and commits",
          "[io_exec][rest][tx]")
{
  // Four connections, one of them for unleased writes: the lease's two units are what bounds
  // this write, in both directions.
  auto hold = std::make_shared<range_response_control>();
  tx_rig r(tx_config(4, 1), {hold_first(write_kind::upload_part, 2, hold)});
  r.hold     = hold;
  auto lease = r.tx().try_acquire({traffic_class::spill, 2, 0});
  REQUIRE(lease);

  auto const data = make_payload(3 * part_bytes);
  auto object     = r.open("leased.bin");
  auto operation  = r.tx().submit(
    lease,
    request_of(object,
               data,
                {{0, part_bytes}, {part_bytes, part_bytes}, {2 * part_bytes, part_bytes}},
               /*flush=*/true));

  // Two UploadParts are out, their answers held.  The third waits for a unit of the lease,
  // though two connections are idle.
  REQUIRE(hold->wait_for_holds(2, wait_bound));
  CHECK(r.server.active_part_uploads() == 2);
  CHECK(r.tx().capacity().leased_busy_units == 2);
  CHECK(r.tx().capacity().unleased_busy_units == 0);
  CHECK(lease.idle_units() == 0);
  CHECK_FALSE(operation->ready());
  // Nothing is visible before the commit.
  CHECK_FALSE(r.server.stored_object("leased.bin").has_value());

  hold->release_all();
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(result.bytes == data->size());
  REQUIRE(result.extents.size() == 3);
  CHECK(all_are(result.extents, extent_status::valid));
  CHECK(result.physical_ops == 4);  // three parts and the commit

  CHECK(r.server.create_upload_count() == 1);
  CHECK(r.server.upload_part_count() == 3);
  CHECK(r.server.complete_upload_count() == 1);
  CHECK(r.server.put_object_count() == 0);
  CHECK(r.server.peak_part_uploads() == 2);
  CHECK(r.stored("leased.bin", *data, data->size()));

  // Every unit went back to the lease before the result was reported.
  CHECK(r.tx().capacity().leased_busy_units == 0);
  CHECK(lease.idle_units() == 2);
  CHECK(r.ioctx->stats().exec_writes == 1);
}

TEST_CASE("rest tx: extents are cut at part boundaries and partial pieces are assembled",
          "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(4));
  auto lease = r.tx().try_acquire({traffic_class::spill, 2, 0});
  REQUIRE(lease);

  // Extent 0 is part 1 whole and the head of part 2; extent 1 is the rest of part 2 and a short
  // part 3.
  auto const total = 2 * part_bytes + MiB + 123;
  auto const split = part_bytes + 2 * MiB + 7;
  auto const data  = make_payload(total);
  auto object      = r.open("pieces.bin");
  auto operation   = r.tx().submit(
    lease, request_of(object, data, {{0, split}, {split, total - split}}, /*flush=*/true));
  REQUIRE(operation->wait_for(wait_bound));

  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(result.bytes == total);
  REQUIRE(result.extents.size() == 2);
  CHECK(all_are(result.extents, extent_status::valid));
  CHECK(result.physical_ops == 5);  // four pieces and the commit
  CHECK(r.server.upload_part_count() == 3);
  CHECK(r.server.complete_upload_count() == 1);
  CHECK(r.stored("pieces.bin", *data, total));
  CHECK(lease.idle_units() == 2);
}

TEST_CASE("rest tx: an object smaller than a part is one PUT at the commit", "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(2));
  auto lease = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(lease);

  auto const data = make_payload(100 * KiB);
  auto object     = r.open("small.bin");
  auto operation =
    r.tx().submit(lease, request_of(object, data, {{0, data->size()}}, /*flush=*/true));
  REQUIRE(operation->wait_for(wait_bound));

  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(result.bytes == data->size());
  CHECK(r.server.put_object_count() == 1);
  CHECK(r.server.create_upload_count() == 0);
  CHECK(r.server.upload_part_count() == 0);
  CHECK(r.stored("small.bin", *data, data->size()));
}

TEST_CASE("rest tx: writes stay invisible until a request commits them", "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(2));
  auto lease = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(lease);

  auto const total = part_bytes + 1000;
  auto const data  = make_payload(total);
  auto object      = r.open("later.bin");
  auto written     = r.tx().submit(
    lease, request_of(object, data, {{0, part_bytes}, {part_bytes, 1000}}, /*flush=*/false));
  REQUIRE(written->wait_for(wait_bound));
  REQUIRE(written->result().ok());
  CHECK_FALSE(written->result().flushed);
  CHECK(written->result().bytes == total);
  CHECK(all_are(written->result().extents, extent_status::valid));
  CHECK(written->result().physical_ops == 2);
  CHECK(r.server.complete_upload_count() == 0);
  CHECK_FALSE(r.server.stored_object("later.bin").has_value());

  // A request with no extent only commits.
  auto committed = r.tx().submit(lease, request_of(object, data, {}, /*flush=*/true));
  REQUIRE(committed->wait_for(wait_bound));
  auto const& result = committed->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(result.extents.empty());
  CHECK(result.bytes == 0);
  CHECK(result.physical_ops == 1);
  CHECK(r.server.complete_upload_count() == 1);
  CHECK(r.stored("later.bin", *data, total));
  CHECK(lease.idle_units() == 1);
}

TEST_CASE("rest tx: an unleased write runs on the connections left for writes",
          "[io_exec][rest][tx]")
{
  auto hold = std::make_shared<range_response_control>();
  tx_rig r(tx_config(4, 1), {hold_first(write_kind::upload_part, 1, hold)});
  r.hold = hold;

  auto const data = make_payload(3 * part_bytes);
  auto object     = r.open("unleased.bin");
  auto operation  = r.tx().submit_unleased(
    request_of(object,
               data,
                {{0, part_bytes}, {part_bytes, part_bytes}, {2 * part_bytes, part_bytes}},
               /*flush=*/true),
    traffic_class::spill);

  REQUIRE(hold->wait_for_holds(1, wait_bound));
  CHECK(r.tx().capacity().unleased_busy_units == 1);
  CHECK(r.tx().capacity().leased_busy_units == 0);
  CHECK_FALSE(operation->ready());

  hold->release_all();
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(result.bytes == data->size());
  CHECK(all_are(result.extents, extent_status::valid));
  // max_write_connections: one part at a time, however many connections are idle.
  CHECK(r.server.peak_part_uploads() == 1);
  CHECK(r.server.upload_part_count() == 3);
  CHECK(r.stored("unleased.bin", *data, data->size()));
  REQUIRE(eventually([&] { return r.tx().capacity().unleased_busy_units == 0; }));
}

TEST_CASE("rest tx: a failed part fails its extent and the write is not committed",
          "[io_exec][rest][tx]")
{
  // Every UploadPart of part 2 is refused with a final error.
  write_fault refuse;
  refuse.kind        = write_kind::upload_part;
  refuse.part_number = 2;
  refuse.nth         = 0;
  refuse.count       = 16;
  refuse.what        = write_fault::action::status;
  refuse.status      = 400;
  refuse.code        = "InvalidRequest";
  tx_rig r(tx_config(2), {refuse});
  auto lease = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(lease);

  auto const data = make_payload(3 * part_bytes);
  auto object     = r.open("failed.bin");
  auto operation  = r.tx().submit(
    lease,
    request_of(object,
               data,
                {{0, part_bytes}, {part_bytes, part_bytes}, {2 * part_bytes, part_bytes}},
               /*flush=*/true));
  REQUIRE(operation->wait_for(wait_bound));

  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  CHECK_FALSE(result.flushed);
  REQUIRE(result.extents.size() == 3);
  CHECK(result.extents[0] == extent_status::valid);
  CHECK(result.extents[1] == extent_status::failed);
  // Part 3 was either sent before part 2 failed or stopped by its failure.
  CHECK(result.extents[2] != extent_status::failed);
  CHECK(result.extents[2] != extent_status::pending);
  std::size_t valid_bytes{0};
  for (auto status : result.extents) {
    if (status == extent_status::valid) { valid_bytes += part_bytes; }
  }
  CHECK(result.bytes == valid_bytes);
  CHECK(r.server.complete_upload_count() == 0);
  CHECK_FALSE(r.server.stored_object("failed.bin").has_value());
  CHECK(lease.idle_units() == 1);

  // The write holds nothing of the object any more: dropping it aborts the upload.
  object.reset();
  operation.reset();
  CHECK(eventually([&] { return r.server.abort_upload_count() == 1; }));
}

TEST_CASE("rest tx: requests the context cannot run are refused at submission",
          "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(2), {}, /*reactors=*/2);
  REQUIRE(r.contexts.size() >= 2);
  auto lease = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(lease);
  auto const data = make_payload(64 * KiB);
  auto object     = r.open("refused.bin");

  SECTION("a device source")
  {
    auto request                             = request_of(object, data, {{0, 4096}}, false);
    request.extents.front().source.placement = storage_placement{storage_kind::device, -1, 0};
    require_refused(r.tx().submit(lease, std::move(request)), 1, io_exec_errc::not_supported);
  }
  SECTION("an object that was not opened for writing")
  {
    auto reader =
      std::make_shared<rest_io_object>("s3://bkt/reader.bin", "bkt", "reader.bin", std::size_t{0});
    require_refused(r.tx().submit(lease, request_of(reader, data, {{0, 4096}}, true)),
                    1,
                    io_exec_errc::invalid_request);
  }
  SECTION("overlapping extents")
  {
    require_refused(
      r.tx().submit(lease, request_of(object, data, {{0, 8192}, {4096, 8192}}, false)),
      2,
      io_exec_errc::invalid_request);
  }
  SECTION("nothing to do")
  {
    require_refused(
      r.tx().submit(lease, request_of(object, data, {}, false)), 0, io_exec_errc::invalid_request);
  }
  SECTION("a lease of another reactor")
  {
    auto other = r.tx(1).try_acquire({traffic_class::spill, 1, 0});
    REQUIRE(other);
    require_refused(r.tx().submit(other, request_of(object, data, {{0, 4096}}, false)),
                    1,
                    io_exec_errc::no_lease);
  }
  SECTION("a released lease")
  {
    lease.release();
    require_refused(r.tx().submit(lease, request_of(object, data, {{0, 4096}}, false)),
                    1,
                    io_exec_errc::no_lease);
  }
  SECTION("after the context shut down")
  {
    r.tx().shutdown();
    require_refused(
      r.tx().submit_unleased(request_of(object, data, {{0, 4096}}, false), traffic_class::spill),
      1,
      io_exec_errc::shutdown);
    // Both directions of the reactor close together; the other reactor is untouched.
    CHECK_FALSE(r.ioctx->rx_contexts().front()->try_acquire({traffic_class::demand, 1, 0}));
    CHECK(r.tx(1).try_acquire({traffic_class::spill, 1, 0}));
  }
  CHECK(r.server.write_requests().empty());
}

TEST_CASE("rest tx: a write accepted before the context shut down runs to its commit",
          "[io_exec][rest][tx]")
{
  auto hold = std::make_shared<range_response_control>();
  tx_rig r(tx_config(2), {hold_first(write_kind::create_upload, 1, hold)});
  r.hold     = hold;
  auto lease = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(lease);

  auto const data = make_payload(2 * part_bytes);
  auto object     = r.open("accepted.bin");
  auto operation  = r.tx().submit(
    lease, request_of(object, data, {{0, part_bytes}, {part_bytes, part_bytes}}, /*flush=*/true));
  REQUIRE(hold->wait_for_holds(1, wait_bound));

  r.tx().shutdown();
  hold->release_all();
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.flushed);
  CHECK(all_are(result.extents, extent_status::valid));
  CHECK(r.stored("accepted.bin", *data, data->size()));
}

TEST_CASE("rest tx: stopping the reactor settles a write in flight", "[io_exec][rest][tx]")
{
  auto hold = std::make_shared<range_response_control>();
  tx_rig r(tx_config(2), {hold_first(write_kind::upload_part, 2, hold)});
  r.hold     = hold;
  auto lease = r.tx().try_acquire({traffic_class::spill, 2, 0});
  REQUIRE(lease);

  auto const data = make_payload(2 * part_bytes);
  auto object     = r.open("stopped.bin");
  auto operation  = r.tx().submit(
    lease, request_of(object, data, {{0, part_bytes}, {part_bytes, part_bytes}}, /*flush=*/true));
  REQUIRE(hold->wait_for_holds(2, wait_bound));

  // The shutdown must not wait for the held answers.  Bounded here: a shutdown that hangs fails
  // the test, and the holds are released so that it can end.
  auto stopped       = std::async(std::launch::async, [&] { r.ioctx->shutdown(); });
  bool const in_time = stopped.wait_for(wait_bound) == std::future_status::ready;
  hold->release_all();
  stopped.get();
  REQUIRE(in_time);

  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  CHECK_FALSE(result.ok());
  CHECK_FALSE(result.flushed);
  REQUIRE(result.extents.size() == 2);
  CHECK(std::ranges::none_of(result.extents, [](extent_status s) {
    return s == extent_status::valid || s == extent_status::pending;
  }));
  CHECK(result.bytes == 0);
  CHECK(r.server.complete_upload_count() == 0);
  CHECK_FALSE(r.server.stored_object("stopped.bin").has_value());
}

TEST_CASE("rest tx: an object written through two reactors commits through either",
          "[io_exec][rest][tx]")
{
  tx_rig r(tx_config(2), {}, /*reactors=*/2);
  REQUIRE(r.contexts.size() >= 2);
  auto first  = r.tx(0).try_acquire({traffic_class::spill, 1, 0});
  auto second = r.tx(1).try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(first);
  REQUIRE(second);

  // Part 1 whole through reactor 0; part 2 in two halves, one through each.
  auto const half = part_bytes / 2;
  auto const data = make_payload(2 * part_bytes);
  auto object     = r.open("shared.bin");
  auto a          = r.tx(0).submit(
    first, request_of(object, data, {{0, part_bytes}, {part_bytes, half}}, /*flush=*/false));
  auto b = r.tx(1).submit(
    second, request_of(object, data, {{part_bytes + half, part_bytes - half}}, /*flush=*/false));
  REQUIRE(a->wait_for(wait_bound));
  REQUIRE(b->wait_for(wait_bound));
  REQUIRE(a->result().ok());
  REQUIRE(b->result().ok());
  CHECK(a->result().bytes == part_bytes + half);
  CHECK(b->result().bytes == part_bytes - half);
  CHECK_FALSE(r.server.stored_object("shared.bin").has_value());

  auto committed = r.tx(1).submit(second, request_of(object, data, {}, /*flush=*/true));
  REQUIRE(committed->wait_for(wait_bound));
  REQUIRE(committed->result().ok());
  CHECK(committed->result().flushed);
  CHECK(r.server.upload_part_count() == 2);
  CHECK(r.server.complete_upload_count() == 1);
  CHECK(r.stored("shared.bin", *data, data->size()));
  CHECK(first.idle_units() == 1);
  CHECK(second.idle_units() == 1);
}

TEST_CASE("rest: a background DeleteObject waits for a connection no lease holds",
          "[io_exec][rest][delete]")
{
  auto cfg                 = tx_config(3);
  cfg.metadata_connections = 1;
  tx_rig r(cfg);
  r.server.put_stored_object("now.bin", rest_test_payload(4096));
  r.server.put_stored_object("later.bin", rest_test_payload(4096));

  // Every general connection is reserved.  A delete someone waits for is control-plane work: it
  // runs on the metadata connection.  A background one (io_priority::low) is unleased work like
  // the managed backlog, never on the metadata pool, and waits for the reservation to end.
  auto lease = r.tx().try_acquire({traffic_class::spill, 2, 0});
  REQUIRE(lease);
  auto now = r.ioctx->remove_io_object_async("s3://bkt/now.bin");
  REQUIRE(std::move(now).wait(wait_bound));
  std::move(now).get(1s);
  CHECK_FALSE(r.server.stored_object("now.bin").has_value());
  CHECK(r.server.delete_object_count() == 1);

  auto later = r.ioctx->remove_io_object_async("s3://bkt/later.bin", io_priority::low);
  CHECK_FALSE(std::move(later).wait(100ms));
  CHECK(r.server.delete_object_count() == 1);
  CHECK(r.server.stored_object("later.bin").has_value());

  lease.release();
  REQUIRE(std::move(later).wait(wait_bound));
  std::move(later).get(1s);
  CHECK_FALSE(r.server.stored_object("later.bin").has_value());
  CHECK(r.server.delete_object_count() == 2);
  CHECK(r.ioctx->stats().deletes == 2);
  REQUIRE(eventually([&] { return r.tx().capacity().unleased_busy_units == 0; }));
}
