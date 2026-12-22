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

#include <cucascade/io/cache/fs_cache.hpp>
#ifdef CUCASCADE_HAS_CUFILE
#include <cucascade/io/cufile/cufile_api.hpp>
#endif
#include <cucascade/io/driver/planner_options.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/file/driver_sets.hpp>
#include <cucascade/io/file/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/log/logging.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <exception>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace cucascade::io::file {
namespace detail {

/// What the reads of a context share, alive until the last of them is over.
struct context_state {
  explicit context_state(io_handle from) : ticket(std::move(from))
  {
    // A ticket that got no staging still reads: a block at a time.
    budget.cap       = std::max<std::size_t>(ticket.staging.host_bytes(), 1);
    write_budget.cap = budget.cap;
  }

  io_handle ticket;
  driver::staging_budget budget;        ///< of the device reads; `held` is the planner worker's
  driver::staging_budget write_budget;  ///< of the device writes: another planner's worker
};

struct open_file {
  open_file() = default;
  ~open_file()
  {
#ifdef CUCASCADE_HAS_CUFILE
    if (cufile != nullptr) { cufile::cufile_api::get()->handle_deregister(cufile); }
#endif
    if (direct >= 0) { ::close(direct); }
    if (fd >= 0) { ::close(fd); }
    // A local file that was created and never committed.
    if (created && !remote && !committed.load()) { ::unlink(path.c_str()); }
  }
  open_file(open_file const&)            = delete;
  open_file& operator=(open_file const&) = delete;

  std::shared_ptr<context_state> owner;
  file_identity identity;
  // A local file.
  int fd{-1};      ///< buffered: reads of any offset and size
  int direct{-1};  ///< O_DIRECT, for the aligned reads of the device planner; -1 when refused
  void* cufile{nullptr};  ///< its `CUfileHandle_t` on a gds ticket; null when cuFile refused
  // An object: what the driver reads it by.
  bool remote{false};
  /// Of a created object, its size and ETag are the writer's to set, once.
  mutable driver::rest_object object;
  // A file made by create().
  bool created{false};
  bool exclusive{false};                     ///< an object's write does not replace one of its name
  std::string path;                          ///< of a local one
  mutable std::atomic<bool> written{false};  ///< an object's one write was asked for
  mutable std::atomic<bool> committed{false};  ///< a local one is kept
  /// Where the bytes written to a local one end, and whether a device write may have padded
  /// its last block: its commit then cuts the file there.
  mutable std::atomic<std::uint64_t> end{0};
  mutable std::atomic<bool> padded{false};

  /// Note a write of @p segments.
  template <class segments_t>
  void wrote(segments_t const& segments) const noexcept
  {
    std::uint64_t last = 0;
    for (auto const& seg : segments) {
      last = std::max<std::uint64_t>(last, seg.offset + seg.size);
    }
    for (auto seen = end.load(); seen < last && !end.compare_exchange_weak(seen, last);) {}
  }
  // The end of the file, when it was asked for.
  std::vector<char> tail;
  std::uint64_t tail_offset{0};
};

}  // namespace detail

namespace {

[[nodiscard]] detail::open_file const& opened(std::shared_ptr<detail::open_file const> const& file)
{
  if (file == nullptr) { throw std::invalid_argument("io_context: an empty file"); }
  return *file;
}

void require_read(io_handle const& ticket)
{
  if (ticket.intent == io_intent::OUT) {
    throw std::logic_error("io_context: a read on a context for writes");
  }
}

void require_write(io_handle const& ticket)
{
  if (ticket.intent == io_intent::IN) {
    throw std::logic_error("io_context: a write on a context for reads");
  }
}

/// Whether the local files of @p ticket are opened with O_DIRECT too: for the aligned reads of
/// the device planner, and of a read-ahead into cache chunks.
[[nodiscard]] bool wants_direct(io_handle const& ticket) noexcept
{
  return ticket.capabilities != io_capabilities::HOST ||
         ticket.priority == io_priority::PREFETCHING;
}

/// What @p uri names: an object of an S3 store (bucket and key set) or a local path (in `key`).
[[nodiscard]] rest::object_ref named(std::string const& uri)
{
  if (uri.find("://") == std::string::npos) { return {{}, uri}; }
  auto parsed = parse(uri);
  if (parsed.scheme == "s3") { return {std::move(parsed.host), std::move(parsed.path)}; }
  if (parsed.scheme == "file") { return {{}, std::move(parsed.path)}; }
  throw not_implemented_error("io_context: " + parsed.scheme + " files");
}

/// The identity of @p object: its strong ETag where it has one, else this open alone.
[[nodiscard]] object_identity identity_of(driver::rest_object const& object)
{
  object_identity id;
  id.size = object.size;
  if (driver::strong_etag(object.etag)) {
    id.kind    = identity_kind::object_tag;
    id.version = object.etag;
  } else {
    id.kind    = identity_kind::opened_handle;
    id.version = std::to_string(next_open_generation());
  }
  return id;
}

/// Open the local file at @p path into @p file: both descriptors and its identity.
void open_local(detail::open_file& file, std::string const& path, bool direct)
{
  file.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (file.fd < 0) {
    throw std::system_error(errno, std::generic_category(), "io_context: open " + path);
  }
  if (!capture_local_identity(file.fd, file.identity.id)) {
    throw std::system_error(errno, std::generic_category(), "io_context: stat " + path);
  }
  if (direct) {
    // The same file, not the path again: nothing can have replaced it in between.  A file
    // system without O_DIRECT (tmpfs) refuses, and the device reads then go buffered.
    auto const again = "/proc/self/fd/" + std::to_string(file.fd);
    file.direct      = ::open(again.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  }
}

/// Register the local @p file with cuFile, for the device reads of a gds ticket, or its device
/// writes when @p written.  A file it refuses (its file system's doing, as a rule) keeps a null
/// handle and goes through the local set.
void register_cufile([[maybe_unused]] detail::open_file& file,
                     [[maybe_unused]] io_handle const& ticket,
                     [[maybe_unused]] bool written = false)
{
#ifdef CUCASCADE_HAS_CUFILE
  if (ticket.gds == nullptr) { return; }
  if (!(written ? ticket.gds->ready_to_write() : ticket.gds->ready())) { return; }
  CUfileDescr_t descriptor{};
  descriptor.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
  descriptor.handle.fd = file.direct >= 0 ? file.direct : file.fd;
  CUfileHandle_t handle{};
  auto const status = cufile::cufile_api::get()->handle_register(&handle, &descriptor);
  if (status.err == CU_FILE_SUCCESS) {
    file.cufile = handle;
  } else {
    CUCASCADE_LOG_DEBUG("io_context: cuFile does not take '{}' ({}); it goes through io_uring",
                        file.identity.uri,
                        cufileop_status_error(status.err));
  }
#endif
}

/// Queue the device read of @p segments of @p from on the drivers of its ticket.
[[nodiscard]] exec::semi_future<std::size_t> device_read(detail::open_file const& from,
                                                         std::span<driver::segment const> segments,
                                                         cudaStream_t stream,
                                                         std::shared_ptr<void const> keep)
{
  auto const& ticket = from.owner->ticket;
  auto* const budget = &from.owner->budget;
  if (from.remote) {
    return ticket.s3->device_readv_async(from.object, segments, stream, std::move(keep), budget);
  }
  if (from.cufile != nullptr) {
    return ticket.gds->device_readv_async(
      from.cufile, from.identity.id.size, segments, stream, std::move(keep));
  }
  return ticket.local->device_readv_async(
    from.direct >= 0 ? from.direct : from.fd, segments, stream, std::move(keep), budget);
}

/// Read the last @p bytes of the local @p file (all of a shorter one).
void read_tail(detail::open_file& file, std::size_t bytes)
{
  auto const size  = file.identity.id.size;
  auto const take  = std::min<std::uint64_t>(bytes, size);
  file.tail_offset = size - take;
  file.tail.resize(take);
  for (std::size_t have = 0; have < take;) {
    auto const got = ::pread(
      file.fd, file.tail.data() + have, take - have, static_cast<off_t>(file.tail_offset + have));
    if (got < 0 && errno == EINTR) { continue; }
    if (got < 0) {
      throw std::system_error(
        errno, std::generic_category(), "io_context: read " + file.identity.uri);
    }
    if (got == 0) {  // the file shrank: what is there is its end
      file.tail.resize(have);
      break;
    }
    have += static_cast<std::size_t>(got);
  }
}

/**
 * One read with a cache handle: up to three parts, each a job of the ticket's drivers, and what
 * they share until the last of them is over.  Every job keeps it, and so the file and the pins.
 */
struct cached_read {
  std::shared_ptr<detail::open_file const> file;
  std::shared_ptr<void const> pins;  ///< the handle's chunks, as they were pinned and claimed
  cache::cache_handle* handle{nullptr};
  cudaStream_t stream{nullptr};
  bool to_device{false};

  std::vector<driver::segment> fills;  ///< the handle's claims, read into their chunks
  bool direct{false};                  ///< with O_DIRECT
  std::size_t fill_bytes{0};
  std::vector<driver::host_copy> cached;  ///< to the device, from the chunks pinned
  std::vector<driver::host_copy> filled;  ///< to the device, from the claims once they are read
  std::vector<driver::segment> rest;      ///< to the device, through staging: bytes of no chunk

  exec::promise<std::size_t> done;
  std::atomic<std::size_t> parts{1};  ///< in flight, and one for whoever is still starting them
  std::atomic<std::size_t> bytes{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;  ///< the first; written by whoever set `failed`

  void fail(std::exception_ptr why) noexcept
  {
    if (!failed.exchange(true)) { error = std::move(why); }
  }

  /// A part is over: the read is, when it was the last.
  void finish() noexcept
  {
    if (parts.fetch_sub(1) != 1) { return; }
    if (failed.load()) {
      done.set_exception(std::move(error));
    } else {
      done.set_value(bytes.load());
    }
  }
};

/// A fill that came back shorter than the cache was told the file is.
struct file_ended_early : std::exception {
  [[nodiscard]] char const* what() const noexcept override
  {
    return "io_context: a file ends before the size it was opened with";
  }
};

/// Start a part of @p read: @p submit queues it.
template <class submit_t>
void start(std::shared_ptr<cached_read> const& read, submit_t&& submit) noexcept
{
  read->parts.fetch_add(1);
  try {
    submit().install_callback([read](exec::try_t<std::size_t>&& part) noexcept {
      if (part.has_exception()) {
        read->fail(std::move(part).exception());
      } else {
        read->bytes.fetch_add(part.value());
      }
      read->finish();
    });
  } catch (...) {
    read->fail(std::current_exception());
    read->finish();
  }
}

/// Queue @p copies of @p read on its stream.
void copy(std::shared_ptr<cached_read> const& read,
          std::vector<driver::host_copy> const& copies) noexcept
{
  if (copies.empty()) { return; }
  start(read, [&] {
    auto const& ticket = read->file->owner->ticket;
    return read->file->remote ? ticket.s3->device_copyv_async(copies, read->stream, read)
                              : ticket.local->device_copyv_async(copies, read->stream, read);
  });
}

/// The claims of @p handle as the host reads of @p read, and the descriptor they go by.
void claim(cached_read& read, cache::cache_handle& handle)
{
  auto const& from = *read.file;
  read.handle      = &handle;
  read.pins        = handle.pins();
  for (auto const& claimed : handle.fills()) {
    read.fills.push_back({claimed.offset, claimed.size, claimed.data});
    read.fill_bytes += claimed.size;
  }
  // O_DIRECT where every claim is a whole number of blocks in the file and in memory.  One
  // that ends with the file is asked for to the end of its block: the file ends the read.
  auto const whole = [&](driver::segment const& claimed) {
    auto const end = claimed.offset + claimed.size;
    return claimed.offset % IO_BLOCK_SIZE == 0 &&
           reinterpret_cast<std::uintptr_t>(claimed.buffer) % IO_BLOCK_SIZE == 0 &&
           (end % IO_BLOCK_SIZE == 0 || end == from.identity.id.size);
  };
  if (from.remote || from.direct < 0 || !std::ranges::all_of(read.fills, whole)) { return; }
  read.direct = true;
  for (auto& claimed : read.fills) {
    claimed.size += (IO_BLOCK_SIZE - claimed.size % IO_BLOCK_SIZE) % IO_BLOCK_SIZE;
  }
}

/// Read the claims of @p read into their chunks, publish them, and queue the copies out of
/// them.  A read that cannot start publishes nothing: the claims go back with the pins.
void fill(std::shared_ptr<cached_read> const& read) noexcept
{
  if (read->fills.empty()) { return; }
  read->parts.fetch_add(1);
  try {
    auto const& from   = *read->file;
    auto const& ticket = from.owner->ticket;
    auto queued        = from.remote ? ticket.s3->host_readv_async(from.object, read->fills, read)
                                     : ticket.local->host_readv_async(
                                  read->direct ? from.direct : from.fd, read->fills, read);
    std::move(queued).install_callback([read](exec::try_t<std::size_t>&& got) noexcept {
      bool const ok = got.has_value() && got.value() == read->fill_bytes;
      cache::fs_cache::insert(*read->handle, ok);
      if (!ok) {
        read->fail(got.has_exception() ? std::move(got).exception()
                                       : std::make_exception_ptr(file_ended_early{}));
      } else if (read->to_device) {
        copy(read, read->filled);
      } else {
        read->bytes.fetch_add(read->fill_bytes);
      }
      read->finish();
    });
  } catch (...) {
    read->fail(std::current_exception());
    read->finish();
  }
}

}  // namespace

file_identity const& io_file::identity() const { return opened(_file).identity; }

std::span<std::byte const> io_file::tail() const
{
  return std::as_bytes(std::span<char const>{opened(_file).tail});
}

std::uint64_t io_file::tail_offset() const { return opened(_file).tail_offset; }

io_context::io_context(io_handle ticket)
  : _state(std::make_shared<detail::context_state>(std::move(ticket)))
{
  auto const& sold = _state->ticket;
  if ((sold.where.kind == store_kind::s3 ? sold.s3 == nullptr : sold.local == nullptr)) {
    throw std::invalid_argument("io_context: a ticket without drivers");
  }
}

io_context::~io_context() = default;

io_capabilities io_context::capabilities() const noexcept { return _state->ticket.capabilities; }
io_intent io_context::intent() const noexcept { return _state->ticket.intent; }
placement const& io_context::where() const noexcept { return _state->ticket.where; }
std::size_t io_context::staging_bytes() const noexcept
{
  return _state->ticket.staging.host_bytes();
}

io_file io_context::open(std::string const& uri, std::size_t tail_bytes)
{
  auto const& ticket = _state->ticket;
  auto name          = named(uri);
  auto const remote  = !name.bucket.empty();
  if (remote != (ticket.where.kind == store_kind::s3)) {
    throw std::invalid_argument("io_context: " + uri + " is not of the ticket's store");
  }
  auto file          = std::make_shared<detail::open_file>();
  file->owner        = _state;
  file->identity.uri = uri;
  if (!remote) {
    open_local(*file, name.key, wants_direct(ticket));
    register_cufile(*file, ticket);
    if (tail_bytes != 0) { read_tail(*file, tail_bytes); }
    return io_file{std::move(file)};
  }

  file->remote = true;
  if (tail_bytes != 0) {
    auto tail = ticket.s3->tail(name.bucket, name.key, tail_bytes).get();
    if (!tail.bytes.empty()) {
      file->object      = std::move(tail.object);
      file->tail        = std::move(tail.bytes);
      file->tail_offset = tail.offset;
    }
  }
  // No tail asked, or the store had none to give (an empty object): ask for size and ETag.
  if (file->tail.empty()) {
    file->object = ticket.s3->stat(std::move(name.bucket), std::move(name.key)).get();
  }
  file->identity.id = identity_of(file->object);
  return io_file{std::move(file)};
}

io_file io_context::open(file_identity const& identity)
{
  auto const& ticket = _state->ticket;
  auto name          = named(identity.uri);
  auto const remote  = !name.bucket.empty();
  if (remote != (ticket.where.kind == store_kind::s3)) {
    throw std::invalid_argument("io_context: " + identity.uri + " is not of the ticket's store");
  }
  auto file          = std::make_shared<detail::open_file>();
  file->owner        = _state;
  file->identity.uri = identity.uri;
  if (!remote) {
    open_local(*file, name.key, wants_direct(ticket));
    if (file->identity.id != identity.id) {
      throw object_changed_error(
        identity.uri, identity.id.cache_key({}), file->identity.id.cache_key({}));
    }
    register_cufile(*file, ticket);
    return io_file{std::move(file)};
  }
  file->remote        = true;
  file->identity.id   = identity.id;
  file->object.bucket = std::move(name.bucket);
  file->object.key    = std::move(name.key);
  file->object.size   = identity.id.size;
  // Only a strong ETag is an identity of this kind: the reads are conditional on it.
  if (identity.id.kind == identity_kind::object_tag) { file->object.etag = identity.id.version; }
  return io_file{std::move(file)};
}

io_file io_context::create(std::string const& uri, std::size_t size_hint, bool exclusive)
{
  auto const& ticket = _state->ticket;
  require_write(ticket);
  auto name         = named(uri);
  auto const remote = !name.bucket.empty();
  if (remote != (ticket.where.kind == store_kind::s3)) {
    throw std::invalid_argument("io_context: " + uri + " is not of the ticket's store");
  }
  auto file          = std::make_shared<detail::open_file>();
  file->owner        = _state;
  file->identity.uri = uri;
  if (remote) {
    file->remote        = true;
    file->object.bucket = std::move(name.bucket);
    file->object.key    = std::move(name.key);
    file->created       = true;
    file->exclusive     = exclusive;
    return io_file{std::move(file)};
  }
  file->fd =
    ::open(name.key.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | (exclusive ? O_EXCL : O_TRUNC), 0644);
  if (file->fd < 0) {
    throw std::system_error(errno, std::generic_category(), "io_context: create " + name.key);
  }
  file->path    = std::move(name.key);
  file->created = true;
  if (ticket.capabilities != io_capabilities::HOST) {
    // For the whole-block writes of the device planner; refused by a file system without it.
    auto const again = "/proc/self/fd/" + std::to_string(file->fd);
    file->direct     = ::open(again.c_str(), O_WRONLY | O_DIRECT | O_CLOEXEC);
    register_cufile(*file, ticket, /*written=*/true);
  }
  // A file system that cannot reserve blocks writes all the same.
  if (size_hint != 0) {
    std::ignore = ::fallocate(file->fd, FALLOC_FL_KEEP_SIZE, 0, static_cast<off_t>(size_hint));
  }
  return io_file{std::move(file)};
}

exec::semi_future<std::size_t> io_context::host_writev_async(io_file const& file,
                                                             std::span<driver::segment> segments)
{
  auto const& to     = opened(file._file);
  auto const& ticket = _state->ticket;
  require_write(ticket);
  if (ticket.capabilities == io_capabilities::DEVICE) {
    throw not_implemented_error("io_context: host write on a context of device memory");
  }
  if (!to.created) { throw std::logic_error("io_context: a write to a file that was opened"); }
  if (!to.remote) {
    to.wrote(segments);
    return ticket.local->host_writev_async(to.fd, segments, file._file);
  }
  if (to.written.exchange(true)) {
    throw std::logic_error("io_context: an object is written in one call");
  }
  return ticket.s3->host_writev_async(to.object, segments, to.exclusive, file._file);
}

exec::semi_future<std::size_t> io_context::device_writev_async(
  io_file const& file, std::span<driver::segment const> segments, cudaStream_t stream)
{
  auto const& to     = opened(file._file);
  auto const& ticket = _state->ticket;
  require_write(ticket);
  if (ticket.capabilities == io_capabilities::HOST) {
    throw not_implemented_error("io_context: device write on a context of host memory");
  }
  if (!to.created) { throw std::logic_error("io_context: a write to a file that was opened"); }
  if (to.remote) {
    if (to.written.exchange(true)) {
      throw std::logic_error("io_context: an object is written in one call");
    }
    return ticket.s3->device_writev_async(
      to.object, segments, to.exclusive, stream, file._file, &_state->write_budget);
  }
  to.wrote(segments);
  to.padded.store(true);
  if (to.cufile != nullptr) {
    return ticket.gds->device_writev_async(to.cufile, segments, stream, file._file);
  }
  return ticket.local->device_writev_async(
    to.direct >= 0 ? to.direct : to.fd, segments, stream, file._file, &_state->write_budget);
}

file_identity io_context::commit(io_file const& file)
{
  auto const& made = opened(file._file);
  if (!made.created) { throw std::logic_error("io_context: commit of a file that was opened"); }
  file_identity identity{made.identity.uri, {}};
  if (made.remote) {
    // The store answers every write with an ETag: without one the write is not over, or failed.
    if (made.object.etag.empty()) {
      throw std::logic_error("io_context: commit of an object that is not written");
    }
    identity.id = identity_of(made.object);
    return identity;
  }
  if (made.padded.load() && ::ftruncate(made.fd, static_cast<off_t>(made.end.load())) != 0) {
    throw std::system_error(errno, std::generic_category(), "io_context: truncate " + made.path);
  }
  if (!capture_local_identity(made.fd, identity.id)) {
    throw std::system_error(errno, std::generic_category(), "io_context: stat " + made.path);
  }
  made.committed.store(true);
  return identity;
}

exec::semi_future<std::size_t> io_context::host_readv_async(io_file const& file,
                                                            std::span<driver::segment> segments)
{
  auto const& from   = opened(file._file);
  auto const& ticket = _state->ticket;
  require_read(ticket);
  if (ticket.capabilities == io_capabilities::DEVICE) {
    throw not_implemented_error("io_context: host read on a context of device memory");
  }
  if (from.remote) { return ticket.s3->host_readv_async(from.object, segments, file._file); }
  return ticket.local->host_readv_async(from.fd, segments, file._file);
}

exec::semi_future<std::size_t> io_context::device_readv_async(
  io_file const& file, std::span<driver::segment const> segments, cudaStream_t stream)
{
  auto const& from   = opened(file._file);
  auto const& ticket = _state->ticket;
  require_read(ticket);
  if (ticket.capabilities == io_capabilities::HOST) {
    throw not_implemented_error("io_context: device read on a context of host memory");
  }
  return device_read(from, segments, stream, file._file);
}

exec::semi_future<std::size_t> io_context::fill_async(io_file const& file,
                                                      cache::cache_handle& handle)
{
  std::ignore        = opened(file._file);
  auto const& ticket = _state->ticket;
  require_read(ticket);
  if (ticket.capabilities == io_capabilities::DEVICE) {
    throw not_implemented_error("io_context: host read on a context of device memory");
  }
  if (handle.fills().empty()) { return exec::make_semi_future(std::size_t{0}); }

  auto read  = std::make_shared<cached_read>();
  read->file = file._file;
  claim(*read, handle);
  auto done = read->done.get_semi_future();
  fill(read);
  read->finish();
  return done;
}

exec::semi_future<std::size_t> io_context::device_readv_async(
  io_file const& file,
  std::span<driver::segment const> segments,
  cudaStream_t stream,
  cache::cache_handle& handle)
{
  auto const hits   = handle.hits();
  auto const claims = handle.fills();
  if (hits.empty() && claims.empty()) { return device_readv_async(file, segments, stream); }

  auto const& from   = opened(file._file);
  auto const& ticket = _state->ticket;
  require_read(ticket);
  if (ticket.capabilities == io_capabilities::HOST) {
    throw not_implemented_error("io_context: device read on a context of host memory");
  }

  // The handle's chunks by offset, the claims marked: no two hold the same byte.
  std::vector<std::pair<cache::chunk_view, bool>> chunks;
  chunks.reserve(hits.size() + claims.size());
  for (auto const& hit : hits) {
    chunks.emplace_back(hit, false);
  }
  for (auto const& claim : claims) {
    chunks.emplace_back(claim, true);
  }
  std::ranges::sort(chunks, {}, [](auto const& chunk) { return chunk.first.offset; });

  auto read       = std::make_shared<cached_read>();
  read->file      = file._file;
  read->stream    = stream;
  read->to_device = true;
  claim(*read, handle);
  for (auto const& segment : segments) {
    if (segment.size == 0) { continue; }
    if (segment.buffer == nullptr) {
      throw std::invalid_argument("io_context: a segment without memory");
    }
    auto* const to = static_cast<std::byte*>(segment.buffer);
    auto const end = segment.offset + segment.size;
    auto at        = segment.offset;
    auto chunk     = std::ranges::partition_point(
      chunks, [&](auto const& before) { return before.first.offset + before.first.size <= at; });
    while (at < end) {
      // Up to the next chunk, or the end of the segment: bytes of no chunk.
      auto const covered =
        chunk == chunks.end() ? end : std::clamp<std::uint64_t>(chunk->first.offset, at, end);
      if (covered > at) {
        read->rest.push_back({at, covered - at, to + (at - segment.offset)});
        at = covered;
        continue;
      }
      auto const& [view, claimed] = *chunk++;
      auto const stop             = std::min<std::uint64_t>(end, view.offset + view.size);
      (claimed ? read->filled : read->cached)
        .push_back({reinterpret_cast<std::byte const*>(view.data) + (at - view.offset),
                    to + (at - segment.offset),
                    stop - at});
      at = stop;
    }
  }

  auto done = read->done.get_semi_future();
  copy(read, read->cached);
  if (!read->rest.empty()) {
    start(read, [&] { return device_read(from, read->rest, stream, read); });
  }
  fill(read);
  read->finish();
  return done;
}

}  // namespace cucascade::io::file
