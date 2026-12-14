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

#include "io/execution/exec_test_utils.hpp"

#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/execution/managed_ioctx.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace cucascade::io;
using namespace cucascade::io::exec_test;
using cucascade::io::testing::fake_backend;
using cucascade::io::testing::fake_backend_config;
using cucascade::io::testing::fake_storage_pool;
using cucascade::io::testing::gated_copy_engine;
using namespace std::chrono_literals;

class plain_object final : public io_object {
 public:
  plain_object(std::string path, std::size_t size) : _path(std::move(path)), _size(size) {}

  [[nodiscard]] const std::string& raw_file_cache_id() const noexcept override { return _path; }
  [[nodiscard]] const std::string& object_path() const noexcept override { return _path; }
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }

 private:
  std::string _path;
  std::size_t _size;
};

/// What a copy request carried, in front of a gated engine.
class recording_copy_engine final : public copy_engine {
 public:
  struct record {
    copy_kind kind;
    stream_handle stream;
    int device;
  };

  explicit recording_copy_engine(bool held) : _inner(held) {}

  [[nodiscard]] std::shared_ptr<copy_operation> submit(copy_request request) override
  {
    {
      std::lock_guard lock(_mutex);
      _records.push_back(record{request.kind, request.stream, request.device});
    }
    return _inner.submit(std::move(request));
  }
  std::size_t poll() override { return _inner.poll(); }
  [[nodiscard]] std::size_t pending() const noexcept override { return _inner.pending(); }
  void release() { _inner.release(); }

  [[nodiscard]] std::vector<record> records() const
  {
    std::lock_guard lock(_mutex);
    return _records;
  }

 private:
  gated_copy_engine _inner;
  mutable std::mutex _mutex;
  std::vector<record> _records;
};

/// An @c ioctx whose reactor path fills destinations at once and whose RX contexts are fake
/// drivers the test turns.
class fake_ioctx final : public ioctx {
 public:
  explicit fake_ioctx(std::size_t drivers, std::size_t units = 1)
  {
    for (std::size_t i = 0; i < drivers; ++i) {
      backends.push_back(fake_backend::create({.units = units, .control_units = 0}));
    }
  }
  ~fake_ioctx() override { pre_destroy(); }

  [[nodiscard]] io_context_type type() const noexcept override { return io_context_type::uring; }
  void shutdown() noexcept override
  {
    for (auto& backend : backends) {
      backend->stop();
    }
  }
  [[nodiscard]] bool supports(std::string_view) const noexcept override { return true; }
  [[nodiscard]] bool supports_device_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_host_to_device_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_vector_host_read() const noexcept override { return true; }
  [[nodiscard]] bool supports_device_range_read() const noexcept override { return true; }

  [[nodiscard]] std::vector<byte_range> align_and_coalesce(
    std::span<const byte_range> ranges, std::optional<std::size_t>) const noexcept override
  {
    return {ranges.begin(), ranges.end()};
  }

  [[nodiscard]] std::vector<std::shared_ptr<rx_context>> rx_contexts() override
  {
    std::vector<std::shared_ptr<rx_context>> contexts;
    auto const self = shared_from_this();
    for (auto& backend : backends) {
      contexts.emplace_back(self, &backend->rx());
    }
    return contexts;
  }

  size_t host_read_io(const io_object& object, size_t offset, size_t size, uint8_t* dst) override
  {
    ++reactor_calls;
    if (offset >= object.size()) { return 0; }
    size = std::min(size, object.size() - offset);
    fill(dst, offset, size);
    return size;
  }

  cucascade::exec::semi_future<size_t> mixed_readv_async_io(
    const io_object& object, std::vector<prepared_io_slice>&& slices) noexcept override
  {
    ++reactor_calls;
    std::size_t total = 0;
    for (auto& current : slices) {
      if (current.rng.offset >= object.size()) { continue; }
      auto const size = std::min(current.rng.size, object.size() - current.rng.offset);
      if (current.is_contiguous()) {
        fill(std::get<std::uint8_t*>(current.h_buffer.buffer), current.rng.offset, size);
      } else if (current.has_device_request()) {
        fill(current.d_buffer.data, current.rng.offset, size);
      }
      if (current.on_complete != nullptr) { (*current.on_complete)({}, true); }
      total += size;
    }
    return cucascade::exec::make_semi_future<size_t>(std::size_t{total});
  }

  [[nodiscard]] std::size_t turn(recording_copy_engine& copies)
  {
    std::size_t done = copies.poll();
    for (auto& backend : backends) {
      done += backend->rx().progress();
    }
    return done;
  }

  template <class Done>
  [[nodiscard]] bool run_until(recording_copy_engine& copies, Done&& done)
  {
    auto const deadline = std::chrono::steady_clock::now() + wait_bound;
    while (!done()) {
      if (std::chrono::steady_clock::now() > deadline) { return false; }
      if (turn(copies) == 0) { std::this_thread::yield(); }
    }
    return true;
  }

  [[nodiscard]] std::size_t issued() const
  {
    std::size_t total = 0;
    for (auto const& backend : backends) {
      total += backend->issued().size();
    }
    return total;
  }

  std::vector<std::shared_ptr<fake_backend>> backends;
  std::atomic<std::size_t> reactor_calls{0};

 protected:
  std::shared_ptr<io_object> create_io_object(std::string path) override
  {
    return std::make_shared<plain_object>(std::move(path), 32 * MiB + 5);
  }

 private:
  static void fill(std::uint8_t* dst, std::size_t offset, std::size_t size)
  {
    for (std::size_t i = 0; i < size; ++i) {
      dst[i] = testing::fake_byte(0, offset + i);
    }
  }
};

struct outcome {
  std::atomic<bool> done{false};
  std::size_t bytes{0};
  std::exception_ptr error;
};

[[nodiscard]] std::shared_ptr<outcome> watch(cucascade::exec::semi_future<std::size_t> future)
{
  auto seen = std::make_shared<outcome>();
  std::move(future).install_callback([seen](cucascade::exec::try_t<std::size_t>&& result) {
    if (result.has_exception()) {
      seen->error = std::move(result).exception();
    } else {
      seen->bytes = std::move(result).value();
    }
    seen->done.store(true);
  });
  return seen;
}

struct ioctx_rig {
  explicit ioctx_rig(std::size_t drivers = 1, bool hold_copies = true, std::size_t pool_blocks = 64)
    : context(std::make_shared<fake_ioctx>(drivers)),
      pool(std::make_shared<fake_storage_pool>(pool_blocks, MiB)),
      copies(std::make_shared<recording_copy_engine>(hold_copies)),
      object(context->open_io_object("fake://bucket/key"))
  {
  }

  [[nodiscard]] managed_execution_config config(std::size_t max_windows = 2) const
  {
    managed_execution_config out;
    out.copies    = copies;
    out.staging   = [pool = pool](rx_context&) { return pool; };
    out.reader    = {.window_bytes = 4 * MiB, .floor_windows = 1, .max_windows = max_windows};
    out.device_of = [](std::uint8_t const*) { return 3; };
    return out;
  }

  template <class Done>
  [[nodiscard]] bool run_until(Done&& done)
  {
    return context->run_until(*copies, std::forward<Done>(done));
  }

  std::shared_ptr<fake_ioctx> context;
  std::shared_ptr<fake_storage_pool> pool;
  std::shared_ptr<recording_copy_engine> copies;
  std::shared_ptr<io_object> object;
  ::cuda::stream_ref const null_stream{cudaStream_t{nullptr}};
};

}  // namespace

TEST_CASE("managed ioctx: off by default, and enabling takes the staging floor", "[io_exec][ioctx]")
{
  ioctx_rig r(2);
  CHECK_FALSE(r.context->managed_execution_enabled());

  std::vector<std::uint8_t> device(MiB, 0);
  auto reactor =
    watch(r.context->device_read_async(*r.object, 0, MiB, device.data(), r.null_stream));
  CHECK(reactor->done.load());
  CHECK(reactor->bytes == MiB);
  CHECK(r.context->reactor_calls.load() == 1);
  CHECK(r.context->issued() == 0);

  SECTION("an incomplete config changes nothing")
  {
    auto config   = r.config();
    config.copies = nullptr;
    CHECK_THROWS_AS(r.context->enable_managed_execution(std::move(config)), std::invalid_argument);
    CHECK_FALSE(r.context->managed_execution_enabled());
    CHECK(r.pool->outstanding_blocks() == 0);
  }

  SECTION("staging that cannot back a block is refused")
  {
    r.pool->refuse_checkouts(true);
    CHECK_THROWS(r.context->enable_managed_execution(r.config()));
    CHECK_FALSE(r.context->managed_execution_enabled());
  }

  SECTION("each driver's reader holds its floor from the start")
  {
    r.context->enable_managed_execution(r.config());
    CHECK(r.context->managed_execution_enabled());
    CHECK(r.pool->outstanding_blocks() == 8);  // two drivers, one window of four blocks each
    r.context->disable_managed_execution();
    CHECK_FALSE(r.context->managed_execution_enabled());
    CHECK(r.pool->outstanding_blocks() == 0);
  }
}

TEST_CASE("managed ioctx: the device future settles when the copy retired", "[io_exec][ioctx]")
{
  ioctx_rig r(1);
  r.context->enable_managed_execution(r.config());

  // Two windows' worth on one connection: the second read runs while the first copy is held.
  std::vector<std::uint8_t> device(8 * MiB, 0);
  auto seen =
    watch(r.context->device_read_async(*r.object, MiB, 8 * MiB, device.data(), r.null_stream));
  REQUIRE(r.run_until([&] { return r.copies->pending() == 2; }));
  CHECK_FALSE(seen->done.load());
  CHECK(r.context->reactor_calls.load() == 0);
  auto const capacity = r.context->backends[0]->rx().capacity();
  CHECK(capacity.unleased_busy_units == 0);  // the connection is free; storage is what is held
  CHECK(r.pool->outstanding_blocks() == 8);

  // A null stream became the legacy stream on the submitting thread, and the GPU was resolved.
  auto const records = r.copies->records();
  REQUIRE(records.size() == 2);
  CHECK(records[0].kind == copy_kind::host_to_device);
  CHECK(records[0].stream == static_cast<stream_handle>(cudaStreamLegacy));
  CHECK(records[0].device == 3);

  r.copies->release();
  REQUIRE(r.run_until([&] { return seen->done.load(); }));
  REQUIRE(seen->error == nullptr);
  CHECK(seen->bytes == 8 * MiB);
  CHECK(holds_fake_bytes(device.data(), MiB, 8 * MiB));
  // The extra window went back; the floor stays.
  REQUIRE(r.run_until([&] { return r.pool->outstanding_blocks() == 4; }));
  auto const issued = r.context->backends[0]->issued();
  REQUIRE(issued.size() == 2);
  CHECK(issued[0].traffic == traffic_class::legacy);
  CHECK(issued[0].file.size == 4 * MiB);
}

TEST_CASE("managed ioctx: read forms, clamping and what stays on the reactors", "[io_exec][ioctx]")
{
  ioctx_rig r(1, false);
  r.context->enable_managed_execution(r.config());

  SECTION("a host read goes in place: no staging, no copy")
  {
    std::vector<std::uint8_t> host(2 * MiB, 0);
    auto seen = watch(r.context->host_read_async(*r.object, 3 * MiB + 1, 2 * MiB, host.data()));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    CHECK(seen->bytes == 2 * MiB);
    CHECK(holds_fake_bytes(host.data(), 3 * MiB + 1, 2 * MiB));
    CHECK(r.copies->records().empty());
    CHECK(r.context->reactor_calls.load() == 0);
  }

  SECTION("ranges are clamped to the object; past its end nothing is read")
  {
    std::vector<std::uint8_t> device(MiB, 0);
    std::vector<slice> slices;
    slices.emplace_back(32 * MiB, MiB, device.data());       // five bytes are left
    slices.emplace_back(40 * MiB, MiB, device.data() + 16);  // none
    auto seen = watch(r.context->device_readv_async_io(*r.object, slices, r.null_stream));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    CHECK(seen->bytes == 5);
    CHECK(holds_fake_bytes(device.data(), 32 * MiB, 5));
    CHECK(device[16] == 0);

    auto nothing =
      watch(r.context->device_read_async(*r.object, 64 * MiB, MiB, device.data(), r.null_stream));
    CHECK(nothing->done.load());
    CHECK(nothing->bytes == 0);
    CHECK(r.context->issued() == 1);
  }

  SECTION("a low-priority read is speculative traffic")
  {
    std::vector<std::uint8_t> device(MiB, 0);
    auto seen = watch(r.context->device_read_async(
      *r.object, 0, MiB, device.data(), r.null_stream, nullptr, io_priority::low));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    auto const issued = r.context->backends[0]->issued();
    REQUIRE(issued.size() == 1);
    CHECK(issued[0].traffic == traffic_class::speculative);
  }

  SECTION("a request with a completion of its own keeps the reactor path")
  {
    std::vector<std::uint8_t> host(MiB, 0);
    std::vector<prepared_io_slice> slices;
    slices.emplace_back(range{0, MiB}, host_buffer{host.data()});
    std::atomic<int> completions{0};
    slices.back().on_complete = std::make_shared<prepared_io_completion>(
      [&](std::span<cache::cached_chunk* const>, bool) noexcept { ++completions; });
    auto seen = watch(r.context->host_device_readv_async_io(*r.object, std::move(slices)));
    CHECK(seen->done.load());
    CHECK(seen->bytes == MiB);
    CHECK(completions.load() == 1);
    CHECK(r.context->reactor_calls.load() == 1);
    CHECK(r.context->issued() == 0);
  }

  SECTION("a transport failure arrives through the future")
  {
    r.context->backends[0]->fail_next(1);
    std::vector<std::uint8_t> device(MiB, 0);
    auto seen =
      watch(r.context->device_read_async(*r.object, 0, MiB, device.data(), r.null_stream));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    CHECK(seen->error != nullptr);
    CHECK(r.pool->outstanding_blocks() == 4);
  }
}

TEST_CASE("managed ioctx: reads are spread over the drivers", "[io_exec][ioctx]")
{
  ioctx_rig r(2, false);
  r.context->enable_managed_execution(r.config());
  std::vector<std::uint8_t> device(4 * MiB, 0);
  std::vector<std::shared_ptr<outcome>> seen;
  for (std::size_t i = 0; i < 4; ++i) {
    seen.push_back(watch(r.context->device_read_async(
      *r.object, i * MiB, MiB, device.data() + i * MiB, r.null_stream)));
  }
  REQUIRE(r.run_until([&] {
    return std::all_of(seen.begin(), seen.end(), [](auto const& one) { return one->done.load(); });
  }));
  CHECK(holds_fake_bytes(device.data(), 0, 4 * MiB));
  CHECK(r.context->backends[0]->issued().size() == 2);
  CHECK(r.context->backends[1]->issued().size() == 2);
}

TEST_CASE("managed ioctx: disabling and teardown", "[io_exec][ioctx]")
{
  ioctx_rig r(1, true, 4);  // staging for the floor window only
  r.context->enable_managed_execution(r.config(1));

  SECTION("a read waiting for staging fails; the one in a copy drains")
  {
    std::vector<std::uint8_t> first(4 * MiB, 0);
    std::vector<std::uint8_t> second(MiB, 0);
    auto copying =
      watch(r.context->device_read_async(*r.object, 0, 4 * MiB, first.data(), r.null_stream));
    REQUIRE(r.run_until([&] { return r.copies->pending() == 1; }));
    auto waiting =
      watch(r.context->device_read_async(*r.object, 8 * MiB, MiB, second.data(), r.null_stream));
    CHECK_FALSE(waiting->done.load());

    r.context->disable_managed_execution();
    REQUIRE(waiting->done.load());
    REQUIRE(waiting->error != nullptr);
    try {
      std::rethrow_exception(waiting->error);
    } catch (std::system_error const& failure) {
      CHECK(failure.code() == make_error_code(io_exec_errc::shutdown));
    }
    CHECK_FALSE(copying->done.load());

    r.copies->release();
    REQUIRE(r.run_until([&] { return copying->done.load(); }));
    REQUIRE(copying->error == nullptr);
    CHECK(holds_fake_bytes(first.data(), 0, 4 * MiB));
    REQUIRE(r.run_until([&] { return r.pool->outstanding_blocks() == 0; }));

    // Reads are back on the reactors.
    auto reactor =
      watch(r.context->device_read_async(*r.object, 0, MiB, second.data(), r.null_stream));
    CHECK(reactor->done.load());
    CHECK(r.context->reactor_calls.load() == 1);
  }

  SECTION("the path does not keep its context alive")
  {
    std::weak_ptr<fake_ioctx> const watcher = r.context;
    r.object.reset();
    r.context.reset();
    CHECK(watcher.expired());
    CHECK(r.pool->outstanding_blocks() == 0);
  }
}

namespace {

/// A heap block as one fragment, recording how it was settled (-1 until then).
struct fragment_probe {
  explicit fragment_probe(range file)
    : memory(std::make_shared<std::vector<std::uint8_t>>(file.size, std::uint8_t{0})),
      outcome(std::make_shared<std::atomic<int>>(-1)),
      settled(std::make_shared<std::atomic<int>>(0))
  {
    fragment.file       = file;
    fragment.data       = memory->data();
    fragment.owner      = memory;
    fragment.completion = std::make_shared<host_fragment_completion>(
      [outcome = outcome, settled = settled](bool ok) noexcept {
        outcome->store(ok ? 1 : 0);
        ++*settled;
      });
  }

  std::shared_ptr<std::vector<std::uint8_t>> memory;
  std::shared_ptr<std::atomic<int>> outcome;
  std::shared_ptr<std::atomic<int>> settled;
  host_fragment fragment;
};

[[nodiscard]] std::vector<prepared_io_slice> scattered_slice(
  range window, std::vector<fragment_probe> const& probes)
{
  std::vector<host_fragment> fragments;
  for (auto const& probe : probes) {
    fragments.push_back(probe.fragment);
  }
  std::vector<prepared_io_slice> slices;
  slices.emplace_back(window, host_buffer{std::move(fragments)});
  return slices;
}

}  // namespace

TEST_CASE("host fragments: a completion is settled exactly once", "[io_exec][ioctx][fragments]")
{
  std::atomic<int> calls{0};
  std::atomic<int> last{-1};
  {
    host_fragment_completion completion{[&](bool ok) noexcept {
      ++calls;
      last = ok ? 1 : 0;
    }};
    CHECK_FALSE(completion.settled());
    completion.settle(true);
    completion.settle(false);
    CHECK(completion.settled());
  }
  CHECK(calls.load() == 1);
  CHECK(last.load() == 1);

  // One that nobody settled reports failure when it goes.
  calls = 0;
  {
    host_fragment_completion dropped{[&](bool ok) noexcept {
      ++calls;
      last = ok ? 1 : 0;
    }};
  }
  CHECK(calls.load() == 1);
  CHECK(last.load() == 0);
}

TEST_CASE("host fragments: a cache chunk adapts to the general fragment",
          "[io_exec][ioctx][fragments]")
{
  std::vector<std::uint8_t> buffer(MiB, 0);
  cache::cached_chunk chunk{3 * MiB};
  chunk.data = buffer.data();

  auto const whole = cache::as_host_fragment(chunk, MiB, cache::chunk_fill::whole());
  CHECK(whole.file.offset == 3 * MiB);
  CHECK(whole.file.size == MiB);
  CHECK(whole.data == buffer.data());

  auto const head = cache::as_host_fragment(chunk, MiB, cache::chunk_fill::prefix_of(2));
  CHECK(head.file.offset == 3 * MiB);
  CHECK(head.file.size == 2 * IO_BLOCK_SIZE);
  CHECK(head.data == buffer.data());

  auto const tail = cache::as_host_fragment(chunk, MiB, cache::chunk_fill::suffix_of(3));
  CHECK(tail.file.offset == 4 * MiB - 3 * IO_BLOCK_SIZE);
  CHECK(tail.file.size == 3 * IO_BLOCK_SIZE);
  CHECK(tail.data == buffer.data() + MiB - 3 * IO_BLOCK_SIZE);
}

TEST_CASE("host fragments: the managed path reads straight into them",
          "[io_exec][ioctx][fragments]")
{
  ioctx_rig r(1, false);
  r.context->enable_managed_execution(r.config());

  SECTION("each fragment is filled, clamped to the object and settled once")
  {
    // The object has 32 MiB + 5 bytes: the third fragment crosses its end, the fourth is past.
    std::vector<fragment_probe> probes;
    probes.emplace_back(range{MiB, MiB});
    probes.emplace_back(range{4 * MiB, 2 * MiB});
    probes.emplace_back(range{32 * MiB, MiB});
    probes.emplace_back(range{40 * MiB, MiB});
    auto seen = watch(r.context->host_device_readv_async_io(
      *r.object, scattered_slice(range{MiB, 40 * MiB}, probes)));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    REQUIRE(seen->error == nullptr);
    CHECK(seen->bytes == 3 * MiB + 5);
    CHECK(holds_fake_bytes(probes[0].memory->data(), MiB, MiB));
    CHECK(holds_fake_bytes(probes[1].memory->data(), 4 * MiB, 2 * MiB));
    CHECK(holds_fake_bytes(probes[2].memory->data(), 32 * MiB, 5));
    CHECK(probes[0].outcome->load() == 1);
    CHECK(probes[1].outcome->load() == 1);
    CHECK(probes[2].outcome->load() == 1);
    CHECK(probes[3].outcome->load() == 0);
    for (auto const& probe : probes) {
      CHECK(probe.settled->load() == 1);
    }
    // No staging and no copy: the transport wrote into the fragments.
    CHECK(r.copies->records().empty());
    CHECK(r.context->reactor_calls.load() == 0);
    CHECK(r.pool->outstanding_blocks() == 4);
    // The read let go of the fragments' memory.
    seen.reset();
    REQUIRE(r.run_until([&] { return probes[0].memory.use_count() == 2; }));
  }

  SECTION("a failed read settles every fragment of its slice as failed")
  {
    std::vector<fragment_probe> probes;
    probes.emplace_back(range{0, MiB});
    probes.emplace_back(range{8 * MiB, MiB});
    r.context->backends[0]->fail_range(range{8 * MiB, MiB});
    auto seen = watch(
      r.context->host_device_readv_async_io(*r.object, scattered_slice(range{0, 9 * MiB}, probes)));
    REQUIRE(r.run_until([&] { return seen->done.load(); }));
    CHECK(seen->error != nullptr);
    CHECK(probes[0].outcome->load() == 0);
    CHECK(probes[1].outcome->load() == 0);
    CHECK(probes[0].settled->load() == 1);
    CHECK(probes[1].settled->load() == 1);
  }

  SECTION("malformed fragments are refused before anything is read")
  {
    std::vector<fragment_probe> probes;
    probes.emplace_back(range{4 * MiB, MiB});
    probes.emplace_back(range{0, MiB});  // not sorted
    auto seen = watch(
      r.context->host_device_readv_async_io(*r.object, scattered_slice(range{0, 5 * MiB}, probes)));
    REQUIRE(seen->done.load());
    REQUIRE(seen->error != nullptr);
    CHECK_THROWS_AS(std::rethrow_exception(seen->error), std::invalid_argument);
    CHECK(probes[0].outcome->load() == 0);
    CHECK(probes[1].outcome->load() == 0);
    CHECK(r.context->issued() == 0);
  }
}

TEST_CASE("host fragments: without the managed path they are refused, not misread",
          "[io_exec][ioctx][fragments]")
{
  ioctx_rig r(1, false);
  std::vector<fragment_probe> probes;
  probes.emplace_back(range{0, MiB});
  auto seen =
    watch(r.context->host_device_readv_async_io(*r.object, scattered_slice(range{0, MiB}, probes)));
  REQUIRE(seen->done.load());
  REQUIRE(seen->error != nullptr);
  try {
    std::rethrow_exception(seen->error);
  } catch (std::system_error const& failure) {
    CHECK(failure.code() == std::make_error_code(std::errc::not_supported));
  }
  CHECK(probes[0].outcome->load() == 0);
  CHECK(probes[0].settled->load() == 1);
  CHECK(r.context->reactor_calls.load() == 0);
}
