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

#include "io/driver/io_uring_device_planner.hpp"
#include "io/driver/io_uring_write_planner.hpp"
#include "io/driver/rest_device_planner.hpp"
#include "io/driver/rest_write_planner.hpp"
#ifdef CUCASCADE_HAS_CUFILE
#include "io/driver/cufile_device_planner.hpp"
#include "io/driver/cufile_write_planner.hpp"
#endif

#include <cucascade/io/driver/io_uring_driver.hpp>
#include <cucascade/io/file/driver_sets.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/log/logging.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace cucascade::io::file {
namespace {

/// The bytes a read moved: the sum of its segments.
[[nodiscard]] std::size_t moved(std::span<driver::segment> read) noexcept
{
  std::size_t bytes = 0;
  for (auto const& seg : read) {
    bytes += seg.size;
  }
  return bytes;
}

}  // namespace

/// The reader of a set: alone when the set has no GPU, else inside the device planner.
struct local_driver_set::read_half {
  using planner_type = driver::io_uring_device_planner<driver::io_uring_reader>;

  explicit read_half(local_set_options const& options)
  {
    driver::io_uring_options ring{.depth = options.depth, .thread = options.thread};
    if (options.device < 0) {
      reader.emplace(std::move(ring));
      return;
    }
    auto const block = options.staging->get_block_size();
    driver::device_planner_options planning;
    planning.device              = options.device;
    planning.staging.slots       = options.staging_slots;
    planning.staging.floor_bytes = block;
    planning.staging.max_bytes = std::max(block, options.chunk_bytes - options.chunk_bytes % block);
    planning.staging.soft_bytes = std::min(planning.staging.max_bytes, 4 * block);
    planning.staging.pressure   = options.pressure;
    planner.emplace(*options.staging, planning, std::move(ring));
  }

  [[nodiscard]] driver::io_uring_reader& host() noexcept
  {
    return planner ? planner->reader() : *reader;
  }

  std::optional<driver::io_uring_reader> reader;
  std::optional<planner_type> planner;
};

local_driver_set::local_driver_set(local_set_options options) : _options(std::move(options))
{
  if (_options.device >= 0 && _options.staging == nullptr) {
    throw std::invalid_argument("local_driver_set: a GPU set needs staging");
  }
}

/// The writer of a set: alone when the set has no GPU, else inside the write planner.
struct local_driver_set::write_half {
  explicit write_half(local_set_options const& options)
  {
    driver::io_uring_options ring{.depth = options.depth, .thread = options.thread};
    if (options.device < 0) {
      writer.emplace(std::move(ring));
      return;
    }
    auto const block = options.staging->get_block_size();
    driver::device_planner_options planning;
    planning.device              = options.device;
    planning.staging.slots       = options.staging_slots;
    planning.staging.floor_bytes = block;
    planning.staging.max_bytes = std::max(block, options.chunk_bytes - options.chunk_bytes % block);
    planning.staging.soft_bytes = std::min(planning.staging.max_bytes, 4 * block);
    planning.staging.pressure   = options.pressure;
    planner.emplace(*options.staging, planning, std::move(ring));
  }

  [[nodiscard]] driver::io_uring_writer& host() noexcept
  {
    return planner ? planner->writer() : *writer;
  }

  std::optional<driver::io_uring_writer> writer;
  std::optional<driver::io_uring_write_planner> planner;
};

local_driver_set::~local_driver_set() = default;

local_driver_set::write_half& local_driver_set::writes()
{
  std::call_once(_write_once, [this] { _write = std::make_unique<write_half>(_options); });
  return *_write;
}

exec::semi_future<std::size_t> local_driver_set::host_writev_async(
  int fd, std::span<driver::segment> segments, std::shared_ptr<void const> keep)
{
  return writes()
    .host()
    .enqueue({fd, segments, std::move(keep)})
    .defer_value([](std::span<driver::segment>&& written) { return moved(written); });
}

exec::semi_future<std::size_t> local_driver_set::device_writev_async(
  int fd,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  std::shared_ptr<void const> keep,
  driver::staging_budget* budget)
{
  if (_options.device < 0) { throw not_implemented_error("local_driver_set: device write"); }
  return writes().planner->device_writev_async(fd, segments, stream, std::move(keep), budget);
}

local_driver_set::read_half& local_driver_set::reads()
{
  std::call_once(_read_once, [this] { _read = std::make_unique<read_half>(_options); });
  return *_read;
}

exec::semi_future<std::size_t> local_driver_set::host_readv_async(
  int fd, std::span<driver::segment> segments, std::shared_ptr<void const> keep)
{
  return reads()
    .host()
    .enqueue({fd, segments, std::move(keep)})
    .defer_value([](std::span<driver::segment>&& read) { return moved(read); });
}

exec::semi_future<std::size_t> local_driver_set::device_readv_async(
  int fd,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  std::shared_ptr<void const> keep,
  driver::staging_budget* budget)
{
  if (_options.device < 0) { throw not_implemented_error("local_driver_set: device read"); }
  return reads().planner->device_readv_async(fd, segments, stream, std::move(keep), budget);
}

exec::semi_future<std::size_t> local_driver_set::device_copyv_async(
  std::span<driver::host_copy const> copies, cudaStream_t stream, std::shared_ptr<void const> keep)
{
  if (_options.device < 0) { throw not_implemented_error("local_driver_set: device copy"); }
  return reads().planner->device_copyv_async(copies, stream, std::move(keep));
}

shared_rest_reader::shared_rest_reader(driver::rest_options options) : _options(std::move(options))
{
  _reader.emplace(_options);
  _reader->on_reap(_fan);
}

shared_rest_reader::~shared_rest_reader()
{
  _reader.reset();  // joins the worker: no pass runs after this
}

std::uint64_t shared_rest_reader::attach(driver::reap_hook hook)
{
  std::lock_guard const lock{_lock};
  auto const id = _next_id++;
  _hooks.push_back({id, hook});
  return id;
}

void shared_rest_reader::detach(std::uint64_t id) noexcept
{
  std::unique_lock lock{_lock};
  auto const it =
    std::find_if(_hooks.begin(), _hooks.end(), [id](auto const& e) { return e.id == id; });
  if (it == _hooks.end()) { return; }
  _hooks.erase(it);
  // What the worker was in the middle of for this hook (a gets completion, a pass) ends with
  // the pass it is in: wait for one more pass to end.  A poke makes the worker pass even when
  // nothing else would; a worker that is gone makes none, so the wait is bounded.
  auto const seen     = _passes;
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  ++_waiting;
  while (_passes == seen && std::chrono::steady_clock::now() < deadline) {
    lock.unlock();
    std::ignore = _reader->poke();
    lock.lock();
    _passed.wait_for(lock, std::chrono::milliseconds(10), [&] { return _passes != seen; });
  }
  --_waiting;
  if (_passes == seen) {
    CUCASCADE_LOG_WARN("shared_rest_reader: no pass of the worker within 5 s of a detach");
  }
}

std::size_t shared_rest_reader::attached() const
{
  std::lock_guard const lock{_lock};
  return _hooks.size();
}

bool shared_rest_reader::fan_out(std::size_t free_slots) noexcept
{
  std::lock_guard const lock{_lock};
  ++_passes;
  bool again    = false;
  auto const nh = _hooks.size();
  for (std::size_t k = 0; k < nh; ++k) {
    again = _hooks[(_first + k) % nh].hook(free_slots) || again;
  }
  if (nh != 0) { _first = (_first + 1) % nh; }
  if (_waiting != 0) { _passed.notify_all(); }
  return again;
}

namespace {

/// What a device planner reads through: a shared reader, whose fan-out runs the planner's reap
/// hook from its attach to its detach.
class shared_reader_ref {
 public:
  explicit shared_reader_ref(std::shared_ptr<shared_rest_reader> shared)
    : _shared(std::move(shared))
  {
  }
  ~shared_reader_ref()
  {
    if (_id != 0) { _shared->detach(_id); }
  }
  shared_reader_ref(shared_reader_ref const&)            = delete;
  shared_reader_ref& operator=(shared_reader_ref const&) = delete;

  void on_reap(driver::reap_hook hook) { _id = _shared->attach(hook); }
  [[nodiscard]] bool poke() noexcept { return _shared->reader().poke(); }
  [[nodiscard]] std::size_t depth() const noexcept { return _shared->reader().depth(); }
  [[nodiscard]] exec::semi_future<std::span<driver::segment>> enqueue(
    driver::rest_read_request request)
  {
    return _shared->reader().enqueue(std::move(request));
  }
  [[nodiscard]] driver::rest_reader& reader() noexcept { return _shared->reader(); }

 private:
  std::shared_ptr<shared_rest_reader> _shared;
  std::uint64_t _id{0};
};

}  // namespace

/// The reader of a set, shared with other sets or its own; with a GPU, behind the device
/// planner.
struct s3_driver_set::read_half {
  using planner_type = driver::rest_device_planner<shared_reader_ref>;

  explicit read_half(s3_set_options const& options)
    : shared(options.shared != nullptr ? options.shared
                                       : std::make_shared<shared_rest_reader>(options.rest))
  {
    if (options.device < 0) { return; }
    auto const block = options.staging->get_block_size();
    driver::rest_planner_options planning;
    planning.device              = options.device;
    planning.staging.slots       = options.staging_slots;
    planning.staging.floor_bytes = block;
    planning.staging.max_bytes = std::max(block, options.chunk_bytes - options.chunk_bytes % block);
    planning.staging.soft_bytes =
      std::clamp(options.staging_keep_bytes, block, planning.staging.max_bytes);
    planning.staging.pressure = options.pressure;
    planner.emplace(*options.staging, planning, shared);
  }

  [[nodiscard]] driver::rest_reader& host() noexcept { return shared->reader(); }

  std::shared_ptr<shared_rest_reader> shared;  ///< outlives the planner, which detaches first
  std::optional<planner_type> planner;
};

s3_driver_set::s3_driver_set(s3_set_options options) : _options(std::move(options))
{
  if (_options.device >= 0 && _options.staging == nullptr) {
    throw std::invalid_argument("s3_driver_set: a GPU set needs staging");
  }
}

/// The writer of a set: alone when the set has no GPU, else inside the write planner.
struct s3_driver_set::write_half {
  explicit write_half(s3_set_options const& options)
  {
    if (options.device < 0) {
      writer.emplace(options.rest);
    } else {
      planner.emplace(*options.staging, options.device, options.write_slots, options.rest);
    }
  }

  [[nodiscard]] driver::rest_writer& host() noexcept
  {
    return planner ? planner->writer() : *writer;
  }

  std::optional<driver::rest_writer> writer;
  std::optional<driver::rest_write_planner> planner;
};

s3_driver_set::~s3_driver_set() = default;

s3_driver_set::write_half& s3_driver_set::writes()
{
  std::call_once(_write_once, [this] { _write = std::make_unique<write_half>(_options); });
  return *_write;
}

exec::semi_future<std::size_t> s3_driver_set::device_writev_async(
  driver::rest_object& object,
  std::span<driver::segment const> segments,
  bool create_new,
  cudaStream_t stream,
  std::shared_ptr<void const> keep,
  driver::staging_budget* budget)
{
  if (_options.device < 0) { throw not_implemented_error("s3_driver_set: device write"); }
  return writes().planner->device_writev_async(
    object, segments, create_new, stream, std::move(keep), budget);
}

exec::semi_future<std::size_t> s3_driver_set::host_writev_async(driver::rest_object& object,
                                                                std::span<driver::segment> segments,
                                                                bool create_new,
                                                                std::shared_ptr<void const> keep)
{
  // The writer holds nothing for its caller: `keep` rides on what the worker runs when the
  // write is over, whether or not anyone still waits for it.
  exec::promise<std::size_t> done;
  auto written = done.get_semi_future();
  writes()
    .host()
    .enqueue({&object, segments, create_new})
    .install_callback([keep = std::move(keep), done = std::move(done)](
                        exec::try_t<std::span<driver::segment>>&& result) mutable noexcept {
      if (result.has_exception()) {
        done.set_exception(std::move(result).exception());
      } else {
        done.set_value(moved(result.value()));
      }
    });
  return written;
}

exec::semi_future<void> s3_driver_set::remove(std::string bucket, std::string key)
{
  return writes().host().remove(std::move(bucket), std::move(key));
}

s3_driver_set::read_half& s3_driver_set::reads()
{
  std::call_once(_read_once, [this] { _read = std::make_unique<read_half>(_options); });
  return *_read;
}

driver::rest_reader& s3_driver_set::host_reader() { return reads().host(); }

exec::semi_future<driver::rest_object> s3_driver_set::stat(std::string bucket, std::string key)
{
  return reads().host().stat(std::move(bucket), std::move(key));
}

exec::semi_future<driver::rest_tail> s3_driver_set::tail(std::string bucket,
                                                         std::string key,
                                                         std::size_t bytes)
{
  return reads().host().tail(std::move(bucket), std::move(key), bytes);
}

exec::semi_future<std::size_t> s3_driver_set::host_readv_async(driver::rest_object const& object,
                                                               std::span<driver::segment> segments,
                                                               std::shared_ptr<void const> keep)
{
  return reads()
    .host()
    .enqueue({&object, segments, std::move(keep)})
    .defer_value([](std::span<driver::segment>&& read) { return moved(read); });
}

exec::semi_future<std::size_t> s3_driver_set::device_readv_async(
  driver::rest_object const& object,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  std::shared_ptr<void const> keep,
  driver::staging_budget* budget)
{
  if (_options.device < 0) { throw not_implemented_error("s3_driver_set: device read"); }
  // EXPERIMENT: no staging here, the transport takes the bytes to the device through its pieces.
  static bool const direct = [] {
    char const* how = std::getenv("EXP_COPY");
    return how != nullptr && std::string_view{how} == "gpu";
  }();
  if (direct) {
    struct request {
      driver::rest_object object;
      std::vector<driver::segment> segments;
      std::shared_ptr<void const> keep;
    };
    auto r = std::make_shared<request>(
      request{object, {segments.begin(), segments.end()}, std::move(keep)});
    std::ranges::sort(r->segments, {}, &driver::segment::offset);
    std::size_t total = 0;
    for (auto const& s : r->segments) {
      total += s.size;
    }
    // The destination may still be another task's on the stream.
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      throw std::runtime_error("EXP: cudaStreamSynchronize");
    }
    return reads()
      .host()
      .enqueue({&r->object, r->segments, r})
      .defer_value([r, total](std::span<driver::segment>&&) { return total; });
  }
  return reads().planner->device_readv_async(object, segments, stream, std::move(keep), budget);
}

exec::semi_future<std::size_t> s3_driver_set::device_copyv_async(
  std::span<driver::host_copy const> copies, cudaStream_t stream, std::shared_ptr<void const> keep)
{
  if (_options.device < 0) { throw not_implemented_error("s3_driver_set: device copy"); }
  return reads().planner->device_copyv_async(copies, stream, std::move(keep));
}

#ifdef CUCASCADE_HAS_CUFILE

namespace {

[[nodiscard]] driver::cufile_planner_options planned(gds_set_options const& options)
{
  driver::cufile_planner_options planning;
  planning.slots         = options.staging_slots;
  planning.slot_bytes    = options.slot_bytes;
  planning.reader.lanes  = options.lanes;
  planning.reader.device = options.device;
  planning.reader.thread = options.thread;
  return planning;
}

}  // namespace

struct gds_driver_set::read_half {
  explicit read_half(gds_set_options const& options) : planner(planned(options)) {}

  driver::cufile_device_planner<driver::cufile_reader> planner;
};

struct gds_driver_set::write_half {
  explicit write_half(gds_set_options const& options) : planner(planned(options)) {}

  driver::cufile_write_planner planner;
};

bool gds_driver_set::ready_to_write() noexcept
{
  std::call_once(_write_once, [this] {
    try {
      _write = std::make_unique<write_half>(_options);
    } catch (std::exception const& e) {
      CUCASCADE_LOG_WARN(
        "gds_driver_set: no cuFile writes on GPU {} ({}); its files are written through io_uring",
        _options.device,
        e.what());
    }
  });
  return _write != nullptr;
}

exec::semi_future<std::size_t> gds_driver_set::device_writev_async(
  void* handle,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  std::shared_ptr<void const> keep)
{
  if (!ready_to_write()) { throw not_implemented_error("gds_driver_set: cuFile is unavailable"); }
  return _write->planner.device_writev_async(handle, segments, stream, std::move(keep));
}

bool gds_driver_set::ready() noexcept
{
  std::call_once(_read_once, [this] {
    try {
      _read = std::make_unique<read_half>(_options);
    } catch (std::exception const& e) {
      CUCASCADE_LOG_WARN(
        "gds_driver_set: no cuFile reads on GPU {} ({}); its files are read through io_uring",
        _options.device,
        e.what());
    }
  });
  return _read != nullptr;
}

exec::semi_future<std::size_t> gds_driver_set::device_readv_async(
  void* handle,
  std::uint64_t size,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  std::shared_ptr<void const> keep)
{
  if (!ready()) { throw not_implemented_error("gds_driver_set: cuFile is unavailable"); }
  return _read->planner.device_readv_async({handle, size}, segments, stream, std::move(keep));
}

#else

struct gds_driver_set::read_half {};
struct gds_driver_set::write_half {};

bool gds_driver_set::ready() noexcept { return false; }

bool gds_driver_set::ready_to_write() noexcept { return false; }

exec::semi_future<std::size_t> gds_driver_set::device_writev_async(void*,
                                                                   std::span<driver::segment const>,
                                                                   cudaStream_t,
                                                                   std::shared_ptr<void const>)
{
  throw not_implemented_error("gds_driver_set: built without cuFile");
}

exec::semi_future<std::size_t> gds_driver_set::device_readv_async(
  void*, std::uint64_t, std::span<driver::segment const>, cudaStream_t, std::shared_ptr<void const>)
{
  throw not_implemented_error("gds_driver_set: built without cuFile");
}

#endif

gds_driver_set::gds_driver_set(gds_set_options options) : _options(std::move(options)) {}

gds_driver_set::~gds_driver_set() = default;

}  // namespace cucascade::io::file
