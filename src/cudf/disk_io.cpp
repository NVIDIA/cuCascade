/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "disk_io.hpp"

#include <cucascade/error.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/io_context.hpp>
#include <cucascade/io/file/io_executor.hpp>
#include <cucascade/io/io_context.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cucascade {
namespace detail {
namespace {

/**
 * @brief Holds a request's future and waits for it if the holder is destroyed unconsumed.
 *
 * The helpers below build every slice before submitting and consume the future right after, so
 * nothing is expected to throw in between; this guard keeps "the request has drained before its
 * buffers can be released" true even if that ever changes.
 */
class await_on_unwind {
 public:
  explicit await_on_unwind(exec::semi_future<std::size_t>&& future) noexcept
    : _future(std::move(future))
  {
  }

  ~await_on_unwind()
  {
    if (!_future.valid()) { return; }
    try {
      _future.wait();
    } catch (...) {
      // Already unwinding from another error; the request's own failure would only mask it.
    }
  }

  await_on_unwind(await_on_unwind const&)            = delete;
  await_on_unwind& operator=(await_on_unwind const&) = delete;
  await_on_unwind(await_on_unwind&&)                 = delete;
  await_on_unwind& operator=(await_on_unwind&&)      = delete;

  /// Wait for the request and return its byte count (rethrows its error).
  [[nodiscard]] std::size_t get() { return std::move(_future).get(); }

 private:
  exec::semi_future<std::size_t> _future;
};

template <typename Slice>
[[nodiscard]] std::size_t total_bytes(std::span<Slice const> slices) noexcept
{
  std::size_t bytes = 0;
  for (auto const& slice : slices) {
    bytes += slice.size();
  }
  return bytes;
}

void check_transferred(std::size_t transferred,
                       std::size_t expected,
                       char const* what,
                       std::string const& path)
{
  if (transferred != expected) {
    throw std::runtime_error(std::string("disk tier: ") + what + " of '" + path + "' transferred " +
                             std::to_string(transferred) + " of " + std::to_string(expected) +
                             " bytes");
  }
}

[[nodiscard]] io::write_open_options batch_file_open_options(std::size_t file_size) noexcept
{
  io::write_open_options options;
  // generate_disk_file_path() created the file; never re-create a path that was removed since.
  options.mode      = io::write_mode::open_existing;
  options.size_hint = file_size;
  return options;
}

}  // namespace

void write_disk_file_device(io::ioctx& ctx,
                            std::string const& path,
                            std::span<io::write_slice const> slices,
                            ::cuda::stream_ref stream,
                            std::size_t file_size)
{
  if (!ctx.supports_device_write()) {
    throw std::logic_error(
      "disk tier: the io context of the DISK memory space cannot write device memory");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object_for_write(path, batch_file_open_options(file_size));
  await_on_unwind request{ctx.device_writev_async(*object, slices, stream)};
  check_transferred(request.get(), expected, "write", path);
}

void write_disk_file_host(io::ioctx& ctx,
                          std::string const& path,
                          std::span<io::write_slice const> slices,
                          std::size_t file_size)
{
  if (!ctx.supports_write()) {
    throw std::logic_error("disk tier: the io context of the DISK memory space cannot write");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object_for_write(path, batch_file_open_options(file_size));
  await_on_unwind request{ctx.host_writev_async(*object, slices)};
  check_transferred(request.get(), expected, "write", path);
}

void read_disk_file_device(io::ioctx& ctx,
                           std::string const& path,
                           std::span<io::slice const> slices,
                           ::cuda::stream_ref stream)
{
  if (!ctx.supports_device_read()) {
    throw std::logic_error(
      "disk tier: the io context of the DISK memory space cannot read into device memory");
  }
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object(path);
  // The cache-unaware primitive: spill files are read once and must never enter (or be served
  // from) a prefetching cache the context may share with a scan.
  await_on_unwind request{ctx.device_readv_async_io(*object, slices, stream)};
  check_transferred(request.get(), expected, "read", path);
}

void read_disk_file_host(io::ioctx& ctx, std::string const& path, std::span<io::slice const> slices)
{
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const object   = ctx.open_io_object(path);
  await_on_unwind request{ctx.host_readv_async_io(*object, slices)};
  check_transferred(request.get(), expected, "read", path);
}

namespace {

using io::file::io_capabilities;
using io::file::io_intent;
using io::file::io_priority;

/// The segments of @p slices, which name their memory by `src` or `dst`.
template <typename Slice>
[[nodiscard]] std::vector<io::driver::segment> segments_of(std::span<Slice const> slices)
{
  std::vector<io::driver::segment> segments;
  segments.reserve(slices.size());
  for (auto const& slice : slices) {
    if constexpr (requires { slice.src; }) {
      segments.push_back({slice.offset(), slice.size(), const_cast<std::uint8_t*>(slice.src)});
    } else {
      segments.push_back({slice.offset(), slice.size(), slice.dst});
    }
  }
  return segments;
}

/// The context of one request of a conversion: of host memory, or of device memory on the
/// current device.
[[nodiscard]] std::unique_ptr<io::file::io_context> spill_context(io::file::io_executor& io,
                                                                  bool device,
                                                                  bool gds,
                                                                  io_intent intent,
                                                                  std::size_t bytes,
                                                                  std::size_t requests)
{
  io::file::placement where;
  if (device) { CUCASCADE_CUDA_TRY(cudaGetDevice(&where.gpu)); }
  if (device && gds) { where.kind = io::file::store_kind::gds; }
  return io.acquire_io_context(
    io.acquire_ticket(device ? io_capabilities::DEVICE : io_capabilities::HOST,
                      intent,
                      io_priority::SPILLING,
                      bytes,
                      requests,
                      where));
}

}  // namespace

void write_disk_file_device(io::file::io_executor& io,
                            std::string const& path,
                            std::span<io::write_slice const> slices,
                            ::cuda::stream_ref stream,
                            std::size_t file_size,
                            bool gds)
{
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const segments = segments_of(slices);
  auto context        = spill_context(io, true, gds, io_intent::OUT, expected, segments.size());
  auto const file     = context->create(path, file_size);
  check_transferred(
    context->device_writev_async(file, segments, stream.get()).get(), expected, "write", path);
  std::ignore = context->commit(file);
}

void write_disk_file_host(io::file::io_executor& io,
                          std::string const& path,
                          std::span<io::write_slice const> slices,
                          std::size_t file_size)
{
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto segments       = segments_of(slices);
  auto context        = spill_context(io, false, false, io_intent::OUT, expected, segments.size());
  auto const file     = context->create(path, file_size);
  check_transferred(context->host_writev_async(file, segments).get(), expected, "write", path);
  std::ignore = context->commit(file);
}

void read_disk_file_device(io::file::io_executor& io,
                           std::string const& path,
                           std::span<io::slice const> slices,
                           ::cuda::stream_ref stream,
                           bool gds)
{
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto const segments = segments_of(slices);
  auto context        = spill_context(io, true, gds, io_intent::IN, expected, segments.size());
  auto const file     = context->open(path);
  // The future is ready with the last copy queued; the helper's callers get the bytes.
  auto const read = context->device_readv_async(file, segments, stream.get()).get();
  CUCASCADE_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  check_transferred(read, expected, "read", path);
}

void read_disk_file_host(io::file::io_executor& io,
                         std::string const& path,
                         std::span<io::slice const> slices)
{
  if (slices.empty()) { return; }
  auto const expected = total_bytes(slices);
  auto segments       = segments_of(slices);
  auto context        = spill_context(io, false, false, io_intent::IN, expected, segments.size());
  auto const file     = context->open(path);
  check_transferred(context->host_readv_async(file, segments).get(), expected, "read", path);
}

}  // namespace detail
}  // namespace cucascade
