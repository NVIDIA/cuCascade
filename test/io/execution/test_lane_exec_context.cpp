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

// The lane contexts (the shape of cuFile) over a fake lane: a transport that blocks where the
// test tells it to, and host memory standing in for the GPU's arena.

#include "io/execution/exec_test_utils.hpp"

#include <cucascade/io/execution/arena_slots.hpp>
#include <cucascade/io/execution/lane_context.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using namespace std::chrono_literals;
using cucascade::io::testing::fake_byte;
using cucascade::io::testing::gated_copy_engine;

/// A file of the fake lane.  One that is not @c registered is a file the transport has no
/// handle for.
class lane_object final : public io_object {
 public:
  lane_object(std::string path, std::size_t size, bool writable = false, bool registered = true)
    : _path(std::move(path)), _size(size), _writable(writable), _registered(registered)
  {
  }

  [[nodiscard]] const std::string& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] const std::string& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size.load(); }
  [[nodiscard]] bool writable() const noexcept override { return _writable; }
  void note_written(std::size_t end) const noexcept override
  {
    auto seen = _size.load();
    while (seen < end && !_size.compare_exchange_weak(seen, end)) {}
  }
  [[nodiscard]] bool registered() const noexcept { return _registered; }

 private:
  std::string _path;
  mutable std::atomic<std::size_t> _size;
  bool _writable;
  bool _registered;
};

/// One call the fake lane served.
struct lane_call {
  std::uint64_t offset{0};
  std::size_t size{0};
};

/// A lane transport the test steers: it serves the bytes every fake object holds, blocks reads
/// at the offsets it was told to hold, and can cut transfers short or fail them.
class fake_lane_transport final : public lane_transport {
 public:
  [[nodiscard]] std::exception_ptr accepts(io_object const& object,
                                           io_direction) const noexcept override
  {
    auto const* file = dynamic_cast<lane_object const*>(&object);
    if (file != nullptr && file->registered()) { return nullptr; }
    return make_exec_error(io_exec_errc::not_supported, "fake lane: no handle for this file");
  }

  void enter_lane(io_direction, std::size_t) override
  {
    std::lock_guard lock(_mutex);
    if (_fail_enter) { throw std::runtime_error("fake lane: cannot select the device"); }
    ++_entered;
  }

  void leave_lane(io_direction, std::size_t) noexcept override
  {
    std::lock_guard lock(_mutex);
    ++_left;
  }

  [[nodiscard]] std::size_t read(io_object const& object,
                                 std::uint64_t offset,
                                 std::uint8_t* dst,
                                 std::size_t size) override
  {
    {
      std::unique_lock lock(_mutex);
      _reads.push_back({offset, size});
      ++_active;
      _peak = std::max(_peak, _active);
      if (_held.contains(offset)) {
        ++_waiting;
        _changed.notify_all();
        bool const released =
          _changed.wait_for(lock, wait_bound, [&] { return !_held.contains(offset); });
        --_waiting;
        if (!released) {
          --_active;
          throw std::runtime_error("fake lane: a held read was never released");
        }
      }
      --_active;
      if (_failing.contains(offset)) {
        throw std::system_error(std::error_code{EIO, std::generic_category()}, "fake lane: read");
      }
    }
    if (offset >= object.size()) { return 0; }
    auto const count = std::min({size, _max_chunk.load(), object.size() - offset});
    for (std::size_t i = 0; i < count; ++i) {
      dst[i] = fake_byte(0, offset + i);
    }
    return count;
  }

  [[nodiscard]] std::size_t write(io_object const& object,
                                  std::uint64_t offset,
                                  std::uint8_t const* src,
                                  std::size_t size) override
  {
    auto const count = std::min(size, _max_chunk.load());
    std::lock_guard lock(_mutex);
    _writes.push_back({offset, count});
    auto& file = _files[object.object_path()];
    if (file.size() < offset + count) { file.resize(offset + count); }
    std::copy(src, src + count, file.begin() + static_cast<std::ptrdiff_t>(offset));
    return count;
  }

  void flush(io_object const&) override
  {
    std::lock_guard lock(_mutex);
    _flushed_after = _writes.size();
    ++_flushes;
  }

  // ---- steering ---------------------------------------------------------------------------------

  /// Reads that start at @p offset block until @ref release (or the test's bound).
  void hold(std::uint64_t offset)
  {
    std::lock_guard lock(_mutex);
    _held.insert(offset);
  }
  void release(std::uint64_t offset)
  {
    {
      std::lock_guard lock(_mutex);
      _held.erase(offset);
    }
    _changed.notify_all();
  }
  void release_all()
  {
    {
      std::lock_guard lock(_mutex);
      _held.clear();
    }
    _changed.notify_all();
  }
  /// Wait until @p count reads are blocked.
  [[nodiscard]] bool wait_blocked(std::size_t count)
  {
    std::unique_lock lock(_mutex);
    return _changed.wait_for(lock, wait_bound, [&] { return _waiting >= count; });
  }
  void fail_reads_at(std::uint64_t offset)
  {
    std::lock_guard lock(_mutex);
    _failing.insert(offset);
  }
  void fail_enter(bool fail)
  {
    std::lock_guard lock(_mutex);
    _fail_enter = fail;
  }
  void max_chunk(std::size_t bytes) { _max_chunk.store(bytes); }

  // ---- observation ------------------------------------------------------------------------------

  [[nodiscard]] std::vector<lane_call> reads() const
  {
    std::lock_guard lock(_mutex);
    return _reads;
  }
  [[nodiscard]] std::vector<lane_call> writes() const
  {
    std::lock_guard lock(_mutex);
    return _writes;
  }
  [[nodiscard]] std::vector<std::uint8_t> file(std::string const& path) const
  {
    std::lock_guard lock(_mutex);
    auto const it = _files.find(path);
    return it == _files.end() ? std::vector<std::uint8_t>{} : it->second;
  }
  [[nodiscard]] std::size_t peak_reads() const
  {
    std::lock_guard lock(_mutex);
    return _peak;
  }
  [[nodiscard]] std::size_t entered() const
  {
    std::lock_guard lock(_mutex);
    return _entered;
  }
  [[nodiscard]] std::size_t left() const
  {
    std::lock_guard lock(_mutex);
    return _left;
  }
  [[nodiscard]] std::size_t flushes() const
  {
    std::lock_guard lock(_mutex);
    return _flushes;
  }
  /// Writes that had completed when the last flush ran.
  [[nodiscard]] std::size_t flushed_after() const
  {
    std::lock_guard lock(_mutex);
    return _flushed_after;
  }

 private:
  mutable std::mutex _mutex;
  std::condition_variable _changed;
  std::set<std::uint64_t> _held;
  std::set<std::uint64_t> _failing;
  std::vector<lane_call> _reads;
  std::vector<lane_call> _writes;
  std::map<std::string, std::vector<std::uint8_t>> _files;
  std::size_t _active{0};
  std::size_t _peak{0};
  std::size_t _waiting{0};
  std::size_t _entered{0};
  std::size_t _left{0};
  std::size_t _flushes{0};
  std::size_t _flushed_after{0};
  bool _fail_enter{false};
  std::atomic<std::size_t> _max_chunk{std::numeric_limits<std::size_t>::max()};
};

constexpr std::size_t slot_bytes = 64 * KiB;

/// Lanes over the fake transport, with an arena of host memory cut into read and write slots.
struct lane_rig {
  explicit lane_rig(std::size_t read_lanes  = 1,
                    std::size_t write_lanes = 1,
                    std::size_t read_slots  = 2,
                    std::size_t write_slots = 1)
    : transport(std::make_shared<fake_lane_transport>()),
      memory((read_slots + write_slots) * slot_bytes, std::uint8_t{0}),
      reads(std::make_shared<arena_slots>(
        read_slots, slot_bytes, 0, storage_placement{storage_kind::device, -1, 0})),
      writes(std::make_shared<arena_slots>(write_slots,
                                           slot_bytes,
                                           read_slots * slot_bytes,
                                           storage_placement{storage_kind::device, -1, 0}))
  {
    reads->set_base(memory.data());
    writes->set_base(memory.data());
    lane_context_config config;
    config.read_lanes   = read_lanes;
    config.write_lanes  = write_lanes;
    config.max_op_bytes = slot_bytes;
    config.device       = 0;
    config.thread_name  = "tl";
    context             = lane_exec_context::create(config, transport);
    context->bind_slots(reads, writes);
  }

  /// Nothing may stay blocked in the transport when a test leaves, however it leaves.
  ~lane_rig() { transport->release_all(); }

  lane_rig(lane_rig const&)            = delete;
  lane_rig& operator=(lane_rig const&) = delete;

  [[nodiscard]] rx_context& rx() { return context->rx(); }
  [[nodiscard]] tx_context& tx() { return context->tx(); }

  [[nodiscard]] static std::shared_ptr<lane_object> object(std::string const& name,
                                                           std::size_t size = 4 * MiB)
  {
    return std::make_shared<lane_object>(name, size);
  }

  std::shared_ptr<fake_lane_transport> transport;
  std::vector<std::uint8_t> memory;
  std::shared_ptr<arena_slots> reads;
  std::shared_ptr<arena_slots> writes;
  std::shared_ptr<lane_exec_context> context;
};

/// A read of @p file into the whole of @p slot (or as much as the range needs).
[[nodiscard]] rx_request read_into(std::shared_ptr<const io_object> object,
                                   range file,
                                   owned_span const& slot)
{
  rx_request request;
  request.object = std::move(object);
  rx_extent extent;
  extent.file    = file;
  extent.storage = slot.subspan(0, file.size);
  request.extents.push_back(std::move(extent));
  return request;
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

}  // namespace

TEST_CASE("lane context: capabilities and capacity describe lanes and the shared arena",
          "[io_exec][lanes]")
{
  lane_rig r(2, 1, 3, 1);
  auto caps = r.rx().capabilities();
  CHECK(caps.backend == execution_backend::cufile);
  CHECK(caps.rx_device);
  CHECK_FALSE(caps.rx_host);
  CHECK_FALSE(caps.tx_device);  // the RX context does not write
  CHECK(caps.leases);
  CHECK(caps.fixed_driver);
  CHECK_FALSE(caps.gather);
  CHECK_FALSE(caps.gap_fusion);
  CHECK_FALSE(caps.cache_eligible);  // device reads stay out of the HOST prefetch cache
  CHECK(caps.alignment == IO_BLOCK_SIZE);
  CHECK(caps.max_op_bytes == slot_bytes);
  CHECK(caps.min_op_bytes == slot_bytes);  // a slot is never read by two calls at once
  CHECK(caps.max_spans_per_op == 1);
  CHECK(r.tx().capabilities().tx_device);
  CHECK_FALSE(r.tx().capabilities().rx_device);

  // Nothing runs until the context is first used.
  auto capacity = r.rx().capacity();
  CHECK(capacity.units == 2);
  CHECK(capacity.reservable_units == 2);
  CHECK(capacity.ready_units == 0);
  CHECK(capacity.device == 0);
  CHECK(capacity.device_slots == 3);
  CHECK(capacity.reservable_device_slots == 3);
  CHECK(capacity.device_slot_bytes == slot_bytes);
  CHECK(r.transport->entered() == 0);

  capacity = r.rx().warmup(1);
  CHECK(capacity.ready_units == 2);
  CHECK(r.transport->entered() == 3);  // two read lanes and the write lane
  capacity = r.tx().capacity();
  CHECK(capacity.units == 1);
  CHECK(capacity.ready_units == 1);
  CHECK(capacity.device_slots == 1);

  // The arena is shared: a slot another user of it holds is not reservable here.
  auto const legacy = r.reads->try_take();
  REQUIRE(legacy);
  CHECK(r.rx().capacity().reservable_device_slots == 2);
  r.reads->give(*legacy);

  // Without an arena bound there are lanes and no slots.
  r.context->bind_slots(nullptr, nullptr);
  capacity = r.rx().capacity();
  CHECK(capacity.device_slots == 0);
  CHECK(capacity.device_slot_bytes == 0);
  CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1, 1}).valid());
  CHECK(r.rx().try_acquire({traffic_class::demand, 1, 0}).valid());
  CHECK(r.rx().checkout_slots(lease_ref{}, 1).empty());
}

TEST_CASE("lane context: a lease holds lanes and slots together, or neither", "[io_exec][lanes]")
{
  lane_rig r(2, 1, 3, 1);
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 2});
  REQUIRE(lease.valid());
  CHECK(lease.units() == 1);
  CHECK(lease.device_slots() == 2);
  auto capacity = r.rx().capacity();
  CHECK(capacity.reserved_units == 1);
  CHECK(capacity.reservable_units == 1);
  CHECK(capacity.reservable_device_slots == 1);

  // Not enough slots: the lane taken for the attempt is back at once.
  CHECK_FALSE(r.rx().try_acquire({traffic_class::speculative, 1, 2}).valid());
  CHECK(r.rx().capacity().reserved_units == 1);
  CHECK(r.rx().capacity().reservable_device_slots == 1);
  // Not enough lanes: no slot was touched.
  CHECK_FALSE(r.rx().try_acquire({traffic_class::speculative, 2, 1}).valid());
  CHECK(r.rx().capacity().reservable_device_slots == 1);
  // Slots are never a metadata ticket's.
  CHECK_FALSE(r.rx().try_acquire({traffic_class::metadata, 1, 1}).valid());

  // What the lease reserved is there for it, without waiting; unleased work gets the rest.
  auto mine = r.rx().checkout_slots(lease, 4);
  REQUIRE(mine.size() == 2);
  CHECK(mine[0].placement.kind == storage_kind::device);
  CHECK(mine[0].size == slot_bytes);
  auto rest = r.rx().checkout_slots(lease_ref{}, 4);
  CHECK(rest.size() == 1);
  CHECK(r.rx().checkout_slots(lease, 1).empty());

  // The write side has its own lanes and its own slots.
  auto spill = r.tx().try_acquire({traffic_class::spill, 1, 1});
  REQUIRE(spill.valid());
  CHECK(r.tx().capacity().reservable_device_slots == 0);
  CHECK(r.rx().capacity().reserved_units == 1);
  // A lease of the other context reserved nothing here.
  CHECK(r.rx().checkout_slots(spill, 1).empty());
  auto spill_slot = r.tx().checkout_slots(spill, 1);
  CHECK(spill_slot.size() == 1);

  // Releasing the lease gives the lanes back now and each slot as its span goes.
  lease.release();
  CHECK(r.rx().capacity().reserved_units == 0);
  CHECK(r.rx().capacity().reservable_device_slots == 0);
  mine.clear();
  rest.clear();
  CHECK(r.rx().capacity().reservable_device_slots == 3);
}

TEST_CASE("lane context: a read fills its slot and returns the lane before the result",
          "[io_exec][lanes]")
{
  lane_rig r;
  auto file  = lane_rig::object("scan");
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 1});
  REQUIRE(lease.valid());
  CHECK(r.rx().warm(lease) == 1);
  auto slots = r.rx().checkout_slots(lease, 1);
  REQUIRE(slots.size() == 1);

  auto operation = r.rx().submit(lease, read_into(file, range{8192, slot_bytes}, slots[0]));
  std::atomic<std::size_t> busy_at_delivery{99};
  operation->on_complete(
    [&](staged_result const&) { busy_at_delivery.store(r.rx().capacity().leased_busy_units); });
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(eventually([&] { return busy_at_delivery.load() != 99; }));
  CHECK(busy_at_delivery.load() == 0);  // the lane was idle in its lease already
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.logical_bytes == slot_bytes);
  CHECK(result.physical_bytes == slot_bytes);
  CHECK(result.physical_ops == 1);
  CHECK(extents_hold_fake_bytes(result));
  CHECK(holds_fake_bytes(slots[0].data, 8192, slot_bytes));
  auto const calls = r.transport->reads();
  REQUIRE(calls.size() == 1);
  CHECK(calls[0].offset == 8192);
  CHECK(calls[0].size == slot_bytes);
  CHECK(r.context->stats().reads == 1);
  CHECK(r.context->stats().read_bytes == slot_bytes);

  // The slot is storage: out while the result (or anyone) holds it, back when the last does.
  CHECK(r.reads->outstanding_blocks() == 1);
  slots.clear();
  CHECK(r.reads->outstanding_blocks() == 1);
  operation.reset();
  // (The lane lets go of the request a moment after it delivered the result.)
  CHECK(eventually([&] { return r.reads->outstanding_blocks() == 0; }));

  // A range that reaches past the end of the file is cut there.
  auto small = lane_rig::object("small", 10'000);
  slots      = r.rx().checkout_slots(lease, 1);
  REQUIRE(slots.size() == 1);
  operation = r.rx().submit(lease, read_into(small, range{8192, 8192}, slots[0]));
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  REQUIRE(operation->result().extents.size() == 1);
  CHECK(operation->result().extents[0].file.size == 10'000 - 8192);
  CHECK(operation->result().extents[0].at_eof);
  CHECK(extents_hold_fake_bytes(operation->result()));
}

TEST_CASE("lane context: one lane, two slots, the second read completes before the first copy",
          "[io_exec][lanes][managed]")
{
  // The cuFile shape of "one connection, two windows": one lane, two slots of the arena, the
  // slot -> destination copies held as a busy GPU stream would hold them.
  lane_rig r(1, 0, 2, 0);
  auto copies = std::make_shared<gated_copy_engine>(/*held=*/true);
  auto reader =
    managed_reader::create(r.context->rx_shared(),
                           copies,
                           r.reads,
                           {.window_bytes = slot_bytes, .floor_windows = 1, .max_windows = 2});
  CHECK(r.reads->outstanding_blocks() == 1);  // the floor window is one slot
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(lease.valid());

  // An unaligned range that needs both slots.
  constexpr std::size_t begin = 10'000;
  constexpr std::size_t bytes = 100'000;
  std::vector<std::uint8_t> device(bytes, 0);
  managed_read request;
  request.object = lane_rig::object("scan");
  request.destinations.push_back(logical_destination{range{begin, bytes}, device.data()});
  request.kind   = copy_kind::device_to_device;
  auto operation = reader->read(std::move(request), lease);

  // Both slots are read on the one lane while neither copy has retired: the second read did
  // not wait for the copy out of the first slot.
  REQUIRE(eventually([&] { return copies->submitted() == 2; }));
  CHECK(copies->pending() == 2);
  CHECK(r.transport->peak_reads() == 1);
  CHECK_FALSE(operation->ready());
  // Execution is back (the lane is idle in its lease); only storage is held.
  REQUIRE(eventually([&] { return r.rx().capacity().leased_busy_units == 0; }));
  CHECK(lease.idle_units() == 1);
  CHECK(r.reads->outstanding_blocks() == 2);  // both slots stay pinned by their copies
  CHECK(r.reads->reservable() == 0);
  CHECK(device[0] == 0);  // nothing reached the destination yet

  // Each slot got the block-aligned window around its part of the range: the direct path.
  auto const calls = r.transport->reads();
  REQUIRE(calls.size() == 2);
  CHECK(calls[0].offset == 8192);
  CHECK(calls[0].size == slot_bytes);
  CHECK(calls[1].offset == 8192 + slot_bytes);
  CHECK(calls[1].size == 36'864);

  // The first copy retires: its slot is reusable, the public read is still pending.
  copies->release(1);
  CHECK(copies->poll() == 1);
  CHECK_FALSE(operation->ready());
  CHECK(holds_fake_bytes(device.data(), begin, 8192 + slot_bytes - begin));

  copies->release(1);
  CHECK(copies->poll() == 1);
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == bytes);  // logical bytes: the padding is never counted
  CHECK(result.windows == 2);
  CHECK(result.physical_ops == 2);
  CHECK(result.physical_bytes == slot_bytes + 36'864);
  CHECK(holds_fake_bytes(device.data(), begin, bytes));
  CHECK(r.reads->outstanding_blocks() == 1);  // the extra slot went back, the floor stays
}

TEST_CASE("lane context: short transfers continue on the lane and a failure returns it",
          "[io_exec][lanes]")
{
  lane_rig r;
  auto file  = lane_rig::object("scan");
  auto lease = r.rx().try_acquire({traffic_class::demand, 1, 2});
  REQUIRE(lease.valid());
  auto slots = r.rx().checkout_slots(lease, 2);
  REQUIRE(slots.size() == 2);

  // The transport moves 10 KiB a call: the lane calls again for the rest.
  r.transport->max_chunk(10 * KiB);
  auto operation = r.rx().submit(lease, read_into(file, range{0, slot_bytes}, slots[0]));
  REQUIRE(operation->wait_for(wait_bound));
  REQUIRE(operation->result().ok());
  CHECK(operation->result().physical_ops == 1);
  CHECK(extents_hold_fake_bytes(operation->result()));
  CHECK(r.transport->reads().size() == 7);
  CHECK(r.context->stats().resumed == 6);
  CHECK(r.context->stats().reads == 1);
  r.transport->max_chunk(std::numeric_limits<std::size_t>::max());

  // A failed call fails the extent, and the lane is back before that is reported.
  r.transport->fail_reads_at(slot_bytes);
  operation = r.rx().submit(lease, read_into(file, range{slot_bytes, slot_bytes}, slots[1]));
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(code_of(operation->result().error) == std::errc::io_error);
  REQUIRE(operation->result().extents.size() == 1);
  CHECK(operation->result().extents[0].status == extent_status::failed);
  CHECK(r.rx().capacity().leased_busy_units == 0);
  CHECK(r.context->stats().failures == 1);

  // A file that ended before its declared size.
  auto shrunk = std::make_shared<lane_object>("shrunk", 4 * MiB);
  r.transport->max_chunk(0);
  operation = r.rx().submit(lease, read_into(shrunk, range{2 * slot_bytes, 4096}, slots[1]));
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(code_of(operation->result().error) == std::errc::no_message_available);
  r.transport->max_chunk(std::numeric_limits<std::size_t>::max());

  // The lanes keep serving.
  operation = r.rx().submit(lease, read_into(file, range{4096, 4096}, slots[1]));
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
}

TEST_CASE("lane context: demand runs on its next turn while a scan and legacy hold their lanes",
          "[io_exec][lanes]")
{
  lane_rig r(3, 0, 4, 0);
  auto file = lane_rig::object("data");
  CHECK(r.rx().set_protected_units(2) == 2);  // unleased work runs one read at a time

  // Reads at these offsets stay in the transport until released.
  constexpr std::uint64_t legacy_at = 0;
  constexpr std::uint64_t scan_at   = slot_bytes;
  r.transport->hold(legacy_at);
  r.transport->hold(scan_at);

  auto slots = r.rx().checkout_slots(lease_ref{}, 4);
  REQUIRE(slots.size() == 4);
  auto legacy_a = r.rx().submit_unleased(read_into(file, range{legacy_at, 4096}, slots[0]));
  auto legacy_b = r.rx().submit_unleased(read_into(file, range{legacy_at, 4096}, slots[1]));
  auto scan     = r.rx().try_acquire({traffic_class::speculative, 1, 0});
  REQUIRE(scan.valid());
  auto scanned = r.rx().submit(scan, read_into(file, range{scan_at, 4096}, slots[2]));
  REQUIRE(r.transport->wait_blocked(2));
  auto capacity = r.rx().capacity();
  CHECK(capacity.unleased_busy_units == 1);  // the second legacy read waits for the first
  CHECK(capacity.leased_busy_units == 1);
  CHECK(capacity.reservable_units == 1);

  // A borrow that needs more than is left fails at once and holds nothing.
  CHECK_FALSE(r.rx().try_acquire({traffic_class::speculative, 2, 0}).valid());
  CHECK(r.rx().capacity().reserved_units == 1);

  // An admitted demand read starts on a lane's next turn, past the legacy backlog.
  auto demand = r.rx().try_acquire({traffic_class::demand, 1, 0});
  REQUIRE(demand.valid());
  auto wanted = r.rx().submit(demand, read_into(file, range{4 * slot_bytes, 8192}, slots[3]));
  REQUIRE(wanted->wait_for(wait_bound));
  REQUIRE(wanted->result().ok());
  CHECK(extents_hold_fake_bytes(wanted->result()));
  CHECK_FALSE(legacy_a->ready());
  CHECK_FALSE(legacy_b->ready());
  CHECK_FALSE(scanned->ready());
  CHECK(r.rx().capacity().unleased_busy_units == 1);

  r.transport->release(scan_at);
  r.transport->release(legacy_at);
  for (auto const& operation : {legacy_a, legacy_b, scanned}) {
    REQUIRE(operation->wait_for(wait_bound));
    CHECK(operation->result().ok());
  }
  CHECK(r.transport->peak_reads() <= 3);
}

TEST_CASE("lane context: writes go from their slots and the flush follows them", "[io_exec][lanes]")
{
  lane_rig r(1, 2, 1, 2);
  auto target = std::make_shared<lane_object>("out", 0, /*writable=*/true);
  auto lease  = r.tx().try_acquire({traffic_class::spill, 2, 2});
  REQUIRE(lease.valid());
  auto slots = r.tx().checkout_slots(lease, 2);
  REQUIRE(slots.size() == 2);
  for (std::size_t i = 0; i < slot_bytes; ++i) {
    slots[0].data[i] = fake_byte(0, i);
    slots[1].data[i] = fake_byte(0, slot_bytes + i);
  }

  tx_request request;
  request.object = target;
  // Not in file order, and the second one short of its slot.
  request.extents.push_back(tx_extent{range{slot_bytes, 20'000}, slots[1].subspan(0, 20'000), 1});
  request.extents.push_back(tx_extent{range{0, slot_bytes}, slots[0], 0});
  request.flush  = true;
  auto operation = r.tx().submit(lease, std::move(request));
  REQUIRE(operation->wait_for(wait_bound));
  auto const& result = operation->result();
  REQUIRE(result.ok());
  CHECK(result.bytes == slot_bytes + 20'000);
  CHECK(result.physical_ops == 3);
  CHECK(result.flushed);
  REQUIRE(result.extents.size() == 2);
  CHECK(result.extents[0] == extent_status::valid);
  CHECK(result.extents[1] == extent_status::valid);
  CHECK(target->size() == slot_bytes + 20'000);  // the object grew with its writes

  auto const written = r.transport->file("out");
  REQUIRE(written.size() == slot_bytes + 20'000);
  CHECK(holds_fake_bytes(written.data(), 0, written.size()));
  CHECK(r.transport->flushes() == 1);
  CHECK(r.transport->flushed_after() == 2);  // the flush ran after both writes
  CHECK(r.context->stats().writes == 2);
  CHECK(r.context->stats().write_bytes == slot_bytes + 20'000);
  CHECK(r.context->stats().flushes == 1);
  // The sources were only read: the request let go of them, the slots are the test's again.
  CHECK(eventually([&] { return slots[0].owner.use_count() == 1; }));

  // A flush alone.  The lease holds both write lanes, so an unleased one waits for it...
  tx_request flush;
  flush.object  = target;
  flush.flush   = true;
  auto unleased = r.tx().submit_unleased(flush, traffic_class::spill);
  // ...while the lease's own runs at once.
  operation = r.tx().submit(lease, std::move(flush));
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
  CHECK(operation->result().flushed);
  CHECK(r.transport->flushes() == 2);
  CHECK_FALSE(unleased->ready());
  lease.release();
  REQUIRE(unleased->wait_for(wait_bound));
  CHECK(unleased->result().ok());
  CHECK(r.transport->flushes() == 3);
}

TEST_CASE("lane context: what cannot be served is refused before anything is accepted",
          "[io_exec][lanes]")
{
  lane_rig r;
  auto slots = r.rx().checkout_slots(lease_ref{}, 1);
  REQUIRE(slots.size() == 1);

  // A file the transport has no handle for: the caller routes it to a host context instead of
  // finding out on a lane.
  auto bounced = std::make_shared<lane_object>("unregistered", MiB, false, /*registered=*/false);
  auto refused = r.rx().submit_unleased(read_into(bounced, range{0, 4096}, slots[0]));
  REQUIRE(refused->ready());
  CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::not_supported));

  rx_request nameless;
  nameless.extents.push_back(rx_extent{range{0, 4096}, slots[0].subspan(0, 4096), 0});
  refused = r.rx().submit_unleased(std::move(nameless));
  REQUIRE(refused->ready());
  CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::invalid_request));

  auto file    = lane_rig::object("scan");
  auto foreign = r.tx().try_acquire({traffic_class::spill, 1, 0});
  REQUIRE(foreign.valid());
  refused = r.rx().submit(foreign, read_into(file, range{0, 4096}, slots[0]));
  REQUIRE(refused->ready());
  CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::no_lease));

  auto source = r.tx().checkout_slots(foreign, 1);
  REQUIRE(source.size() == 1);
  tx_request read_only;
  read_only.object = file;
  read_only.extents.push_back(tx_extent{range{0, 4096}, source[0].subspan(0, 4096), 0});
  auto unwritable = r.tx().submit(foreign, std::move(read_only));
  REQUIRE(unwritable->ready());
  CHECK(code_of(unwritable->result().error) == std::errc::bad_file_descriptor);

  tx_request overlapping;
  overlapping.object = std::make_shared<lane_object>("out", 0, true);
  overlapping.extents.push_back(tx_extent{range{0, 8192}, source[0].subspan(0, 8192), 0});
  overlapping.extents.push_back(tx_extent{range{4096, 8192}, source[0].subspan(0, 8192), 1});
  unwritable = r.tx().submit(foreign, std::move(overlapping));
  REQUIRE(unwritable->ready());
  CHECK(code_of(unwritable->result().error) == make_error_code(io_exec_errc::invalid_request));

  CHECK(r.transport->reads().empty());
  CHECK(r.transport->writes().empty());
  CHECK(r.rx().capacity().unleased_busy_units == 0);

  // A direction without lanes serves nothing.
  lane_rig read_only_rig(1, 0, 1, 0);
  CHECK_FALSE(read_only_rig.tx().capabilities().tx_device);
  tx_request write;
  write.object = std::make_shared<lane_object>("out", 0, true);
  write.flush  = true;
  auto none    = read_only_rig.tx().submit_unleased(std::move(write));
  REQUIRE(none->ready());
  CHECK(code_of(none->result().error) == make_error_code(io_exec_errc::not_supported));
}

TEST_CASE("lane context: cancellation, stop and restart", "[io_exec][lanes]")
{
  lane_rig r(1, 0, 2, 0);
  auto file  = lane_rig::object("scan");
  auto slots = r.rx().checkout_slots(lease_ref{}, 2);
  REQUIRE(slots.size() == 2);
  r.transport->hold(0);
  auto held   = r.rx().submit_unleased(read_into(file, range{0, 4096}, slots[0]));
  auto queued = r.rx().submit_unleased(read_into(file, range{8192, 4096}, slots[1]));
  REQUIRE(r.transport->wait_blocked(1));

  SECTION("a read that was never handed to a lane is cancelled without touching the file")
  {
    queued->cancel();
    // The one lane is inside the held read: the cancellation is seen on its next turn.
    r.transport->release(0);
    REQUIRE(queued->wait_for(wait_bound));
    CHECK(code_of(queued->result().error) == make_error_code(io_exec_errc::cancelled));
    REQUIRE(held->wait_for(wait_bound));
    CHECK(held->result().ok());
    CHECK(r.transport->reads().size() == 1);
  }

  SECTION("stop settles queued work and a later use starts the lanes again")
  {
    std::thread stopper([&] { r.context->stop(); });
    // Once the stop is in force the lane may finish the call it is in: what waited behind it
    // settles as shutdown.
    bool const stopping = eventually([&] { return r.rx().capacity().ready_units == 0; });
    r.transport->release(0);  // on every path, so that the stopper can finish
    stopper.join();
    REQUIRE(stopping);
    REQUIRE(held->wait_for(wait_bound));
    CHECK(held->result().ok());
    REQUIRE(queued->wait_for(wait_bound));
    CHECK(code_of(queued->result().error) == make_error_code(io_exec_errc::shutdown));
    CHECK(r.rx().capacity().ready_units == 0);
    CHECK(r.transport->left() == r.transport->entered());

    auto lease = r.rx().try_acquire({traffic_class::demand, 1, 0});
    REQUIRE(lease.valid());
    auto again = r.rx().submit(lease, read_into(file, range{8192, 4096}, slots[1]));
    REQUIRE(again->wait_for(wait_bound));
    REQUIRE(again->result().ok());
    CHECK(extents_hold_fake_bytes(again->result()));
    CHECK(r.rx().capacity().ready_units == 1);

    // Shutdown is for good, for both directions.
    r.rx().shutdown();
    CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1, 0}).valid());
    auto refused = r.rx().submit_unleased(read_into(file, range{0, 4096}, slots[0]));
    REQUIRE(refused->ready());
    CHECK(code_of(refused->result().error) == make_error_code(io_exec_errc::shutdown));
  }
}

TEST_CASE("lane context: lanes that cannot enter keep the context from serving", "[io_exec][lanes]")
{
  lane_rig r(2, 1, 1, 1);
  auto file  = lane_rig::object("scan");
  auto slots = r.rx().checkout_slots(lease_ref{}, 1);
  REQUIRE(slots.size() == 1);

  r.transport->fail_enter(true);
  CHECK(r.rx().warmup(1).ready_units == 0);
  auto refused = r.rx().submit_unleased(read_into(file, range{0, 4096}, slots[0]));
  REQUIRE(refused->ready());
  CHECK_FALSE(refused->result().ok());
  CHECK_THROWS_AS(r.context->start(), std::runtime_error);
  CHECK(r.transport->reads().empty());

  // An explicit start tries again.
  r.transport->fail_enter(false);
  REQUIRE_NOTHROW(r.context->start());
  CHECK(r.rx().capacity().ready_units == 2);
  auto operation = r.rx().submit_unleased(read_into(file, range{0, 4096}, slots[0]));
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
}

TEST_CASE("lane context: the context may be dropped from a completion callback", "[io_exec][lanes]")
{
  auto transport = std::make_shared<fake_lane_transport>();
  auto memory    = std::make_shared<std::vector<std::uint8_t>>(slot_bytes);
  lane_context_config config;
  config.read_lanes  = 2;
  config.write_lanes = 0;
  auto context       = lane_exec_context::create(config, transport);
  transport->hold(0);
  rx_request request;
  request.object = lane_rig::object("scan");
  request.extents.push_back(rx_extent{range{0, 4096}, owned_span{memory->data(), 4096, memory}, 0});
  auto operation = context->rx().submit_unleased(std::move(request));
  REQUIRE(transport->wait_blocked(1));

  auto holder = std::make_shared<std::shared_ptr<lane_exec_context>>(std::move(context));
  std::atomic<bool> dropped{false};
  operation->on_complete([holder, &dropped](staged_result const&) {
    holder->reset();  // the last reference, on a lane thread
    dropped.store(true);
  });
  holder.reset();
  transport->release_all();
  REQUIRE(operation->wait_for(wait_bound));
  CHECK(operation->result().ok());
  REQUIRE(eventually([&] { return dropped.load(); }));
  // Both lanes leave on their own.
  REQUIRE(eventually([&] { return transport->left() == 2; }));
}

TEST_CASE("lane context: unleased speculative reads run behind every other unleased read",
          "[io_exec][lanes]")
{
  lane_rig r(1, 0, 3, 0);
  auto file  = lane_rig::object("order");
  auto slots = r.reads->checkout(3);
  REQUIRE(slots.size() == 3);

  // The only lane is busy; two reads queue behind it, the speculative one first.
  r.transport->hold(0);
  auto busy = r.rx().submit_unleased(read_into(file, range{0, slot_bytes}, slots[0]));
  REQUIRE(r.transport->wait_blocked(1));
  auto background = r.rx().submit_unleased(read_into(file, range{slot_bytes, slot_bytes}, slots[1]),
                                           traffic_class::speculative);
  auto ordinary   = r.rx().submit_unleased(
    read_into(file, range{2 * slot_bytes, slot_bytes}, slots[2]), traffic_class::legacy);
  r.transport->release(0);

  REQUIRE(busy->wait_for(wait_bound));
  REQUIRE(ordinary->wait_for(wait_bound));
  REQUIRE(background->wait_for(wait_bound));
  CHECK(busy->result().ok());
  CHECK(ordinary->result().ok());
  CHECK(background->result().ok());
  auto const reads = r.transport->reads();
  REQUIRE(reads.size() == 3);
  CHECK(reads[0].offset == 0);
  CHECK(reads[1].offset == 2 * slot_bytes);  // the ordinary read overtook the speculative one
  CHECK(reads[2].offset == slot_bytes);
}

TEST_CASE("lane context: a metadata lane set aside at run time serves metadata past a backlog",
          "[io_exec][lanes]")
{
  lane_rig r(2, 0, 4, 0);
  auto file  = lane_rig::object("control");
  auto slots = r.reads->checkout(4);
  REQUIRE(slots.size() == 4);

  // The context starts without a metadata pool; an admitter sets one lane aside.
  CHECK(r.rx().capacity().control_units == 0);
  CHECK(r.rx().set_control_units(1) == 1);
  auto const split = r.rx().capacity();
  CHECK(split.control_units == 1);
  CHECK(split.units == 2);
  CHECK(split.reservable_units == 1);

  // One general lane is left: the first legacy read holds it, the second waits for it.
  r.transport->hold(0);
  auto first = r.rx().submit_unleased(read_into(file, range{0, slot_bytes}, slots[0]));
  REQUIRE(r.transport->wait_blocked(1));
  auto second = r.rx().submit_unleased(read_into(file, range{slot_bytes, slot_bytes}, slots[1]));

  // Metadata runs on the lane set aside while both are still outstanding.
  auto footer = r.rx().submit_unleased(read_into(file, range{2 * slot_bytes, slot_bytes}, slots[2]),
                                       traffic_class::metadata);
  REQUIRE(footer->wait_for(wait_bound));
  CHECK(footer->result().ok());
  CHECK_FALSE(first->ready());
  CHECK_FALSE(second->ready());
  CHECK(r.rx().capacity().unleased_busy_units == 1);

  // A lease cannot take the metadata lane, and the general one is busy.
  CHECK_FALSE(r.rx().try_acquire({traffic_class::demand, 1}).valid());

  r.transport->release(0);
  REQUIRE(first->wait_for(wait_bound));
  REQUIRE(second->wait_for(wait_bound));
  CHECK(first->result().ok());
  CHECK(second->result().ok());

  // Giving the lane back makes it general again.
  CHECK(r.rx().set_control_units(0) == 0);
  CHECK(r.rx().capacity().reservable_units == 2);
}
