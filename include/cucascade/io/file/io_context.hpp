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

#pragma once

#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/file/hints.hpp>
#include <cucascade/io/file/staging.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

/**
 * @file io_context.hpp
 * @brief The I/O of one task: a ticket from an @c io_executor, and the context it buys.
 */

namespace cucascade::io::cache {
class cache_handle;
}  // namespace cucascade::io::cache

namespace cucascade::io::file {

class local_driver_set;
class s3_driver_set;
class gds_driver_set;

namespace detail {
struct context_state;
struct open_file;
}  // namespace detail

/**
 * @brief A ticket: what an @c io_executor set aside for one job.
 *
 * It names the drivers that serve the job and holds the job's share of staging, which goes
 * back when the ticket, or the context made from it, is gone and nothing of the job is in
 * flight.  The drivers are the executor's: a ticket does not keep them, so that a read which
 * lets go of the last of a job on a driver's worker never takes the driver down with it.
 */
struct io_handle {
  io_capabilities capabilities{io_capabilities::HOST};
  io_intent intent{io_intent::IN};
  io_priority priority{io_priority::TASK};
  placement where{};  ///< as resolved: the GPU (or -1) and the NUMA node of the drivers
  staging_reservation staging{};
  /// The drivers of `where.kind`: `s3` for objects, `local` for files.
  local_driver_set* local{nullptr};
  s3_driver_set* s3{nullptr};
  /// Of kind gds, beside `local`: device reads of the files cuFile takes go through it, and
  /// everything else through `local`.
  gds_driver_set* gds{nullptr};
};

/// A file a context opened.  A cheap value; the file stays open while a copy of it, or a read
/// of it, is alive, and so long its context's staging stays reserved: drop it with the context.
class io_file {
 public:
  io_file() noexcept = default;

  [[nodiscard]] explicit operator bool() const noexcept { return _file != nullptr; }
  /// @throws std::invalid_argument for an empty file
  [[nodiscard]] file_identity const& identity() const;
  [[nodiscard]] std::uint64_t size() const { return identity().id.size; }
  /// The last bytes of the file, when it was opened with `tail_bytes`: those from
  /// `tail_offset()` to its end.  Valid while a copy of the file is alive.
  [[nodiscard]] std::span<std::byte const> tail() const;
  [[nodiscard]] std::uint64_t tail_offset() const;

 private:
  friend class io_context;
  explicit io_file(std::shared_ptr<detail::open_file const> file) noexcept : _file(std::move(file))
  {
  }
  std::shared_ptr<detail::open_file const> _file;
};

/**
 * @brief The I/O of one task, on the drivers and within the staging of its ticket.
 *
 * A task opens as many files as it reads.  Every call may come from any thread.  A context may
 * be destroyed with reads in flight: they keep their files open and the staging reserved until
 * they are over.  The executor that sold the ticket outlives the context and its futures.
 *
 * A future is made ready on a driver's worker thread; what a caller attaches to it runs when
 * the caller takes the value.
 */
class io_context {
 public:
  explicit io_context(io_handle ticket);
  ~io_context();

  io_context(io_context const&)            = delete;
  io_context& operator=(io_context const&) = delete;

  /// What the context was made from, less its staging.
  [[nodiscard]] io_capabilities capabilities() const noexcept;
  [[nodiscard]] io_intent intent() const noexcept;
  [[nodiscard]] placement const& where() const noexcept;
  /// The staging the context's device reads share, in bytes.
  [[nodiscard]] std::size_t staging_bytes() const noexcept;

  /**
   * @brief Open a file for reading, and learn its size and version.  Blocks: for the open of a
   *        local file, for one request to the store of an object.
   *
   * @param uri An absolute path or `file://` URI, or `s3://bucket/key`: of the store kind the
   *            ticket was sold for.
   * @param tail_bytes Also read this many bytes from the end of the file (all of a shorter
   *                   one), for a file that ends in a footer: an object's come with its size
   *                   and version in the one request.
   *
   * A context for device memory opens a local file with O_DIRECT as well, where the file system
   * allows.  On a ticket of kind gds the file is registered with cuFile too, and its device
   * reads go through cuFile; a file cuFile refuses is read as on a ticket of kind local.
   *
   * @throws std::system_error when the file cannot be opened or the store refuses,
   *         std::invalid_argument for a URI of another store kind than the ticket's
   */
  [[nodiscard]] io_file open(std::string const& uri, std::size_t tail_bytes = 0);

  /**
   * @brief Open the file of @p identity, as returned by an earlier open of it.
   *
   * An object costs no request: its reads are refused by the store (@c object_changed_error)
   * when it is no longer the one of a strong ETag.  A local file is opened, and must still be
   * the one of @p identity.
   *
   * @throws object_changed_error for a local file that is no longer the one of @p identity,
   *         std::system_error when it cannot be opened, std::invalid_argument as open(uri)
   */
  [[nodiscard]] io_file open(file_identity const& identity);

  /**
   * @brief Create a file to write: a local file (made, or emptied when it exists) or an object
   *        of the ticket's store, which exists once its write is over.  Blocks for the open of
   *        a local file.
   *
   * A local file that is never committed is removed when the last copy of the returned file
   * and the last write of it are gone.
   *
   * @param size_hint The bytes the file will have, when known: a local file's blocks are
   *                  reserved.
   * @param exclusive Never replace what the name already holds: the create of a local file,
   *                  or the write of an object, then fails with @c std::errc::file_exists.
   * @throws std::logic_error for a context that does not write, std::system_error when the
   *         file cannot be made, std::invalid_argument as open(uri)
   */
  [[nodiscard]] io_file create(std::string const& uri,
                               std::size_t size_hint = 0,
                               bool exclusive        = false);

  /**
   * @brief Write @p segments to @p file, a created one, each from the host memory its
   *        @c buffer names.
   *
   * Never blocks.  The future yields the bytes written and fails with the first error, once
   * nothing of the request is in flight.  @p segments and the sources are the caller's, and
   * alive until the future is ready.  A local file takes any number of writes, at any offsets.
   * An object takes one: all of its bytes, in order from offset 0.
   *
   * @throws not_implemented_error for a context of device memory only, std::logic_error for a
   *         context that does not write, a file that was not created or a second write of an
   *         object, std::invalid_argument for an empty file or segments that are not an
   *         object's bytes in order
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_writev_async(
    io_file const& file, std::span<driver::segment> segments);

  /**
   * @brief Write @p segments to @p file, a created one, each from the device memory its
   *        @c buffer names.
   *
   * Never blocks.  The sources are read on @p stream (null: the default stream) behind the
   * work the caller had queued there, through the context's staging, and the future is ready
   * once the bytes are written, with how many.  It fails with the first error, once nothing
   * of the request is in flight.  @p segments is copied; the sources are alive and unchanged
   * until the future is ready.  Memory and stream are of the context's GPU.
   *
   * A local file is written in whole 4 KiB blocks, with O_DIRECT where the file system allows:
   * bytes of a block that the call does not name are written as zeros, so no other write in
   * flight, of host or device memory, names bytes of a block this call does.  commit() cuts
   * the file to where its last byte was written.
   *
   * An object takes one write, of host or of device memory.  Of device memory it is the
   * object's bytes in offset order: the object ends where the last segment does, and the bytes
   * that none names are zeros.  They go a part at a time through staging of the ticket's driver
   * set, which holds a few parts of it whatever the size of the object.
   *
   * @throws not_implemented_error for a context of host memory only, std::logic_error for a
   *         context that does not write, a file that was not created or a second write of an
   *         object, std::invalid_argument for an empty file, a segment without memory or
   *         segments of an object that are out of order or overlap,
   *         cucascade::cuda_error when @p stream cannot be marked
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    io_file const& file, std::span<driver::segment const> segments, cudaStream_t stream);

  /**
   * @brief Keep a created file, once its writes are over, and learn its identity: what
   *        open(identity) reads it back by.  Does no I/O beyond a stat of a local file.
   *
   * @throws std::logic_error for a file that was not created or an object whose write is not
   *         over or failed, std::system_error when a local file cannot be examined
   */
  [[nodiscard]] file_identity commit(io_file const& file);

  /**
   * @brief Read @p segments of @p file, each into the host memory its @c buffer names.
   *
   * Never blocks.  Segments may have any offset, size and order.  The future yields the bytes
   * read: less than asked only where the file ended.  It fails with the first error, once
   * nothing of the request is in flight (@c object_changed_error for an object that is no
   * longer the one opened).  @p segments and the destinations are the caller's, and alive until
   * the future is ready.
   *
   * @throws not_implemented_error for a context of device memory only, std::logic_error for a
   *         context that does not read, std::invalid_argument for an empty file
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_readv_async(
    io_file const& file, std::span<driver::segment> segments);

  /**
   * @brief Read @p segments of @p file, each into the device memory its @c buffer names.
   *
   * Never blocks.  Segments may have any offset, size and order.  The copies to the
   * destinations are queued on @p stream (null: the default stream) behind the work the caller
   * had queued there, and the future is ready once the last of them is queued, with the bytes
   * they move: the bytes are there for whatever the caller queues on @p stream next.  It fails
   * with the first error, once nothing of the request is in flight and every copy already
   * queued has run.  @p segments is the caller's, and alive until the future is ready; the
   * destinations, until the copies have run.  Memory and stream are of the context's GPU.
   *
   * @throws not_implemented_error for a context of host memory only, std::logic_error for a
   *         context that does not read, std::invalid_argument for an empty file or a segment
   *         without memory, cucascade::cuda_error when @p stream cannot be marked
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    io_file const& file, std::span<driver::segment const> segments, cudaStream_t stream);

  /**
   * @brief Read what the cache left @p handle to read (@c handle.fills()), each into its chunk,
   *        and publish it (@c fs_cache::insert): for a read ahead of the job that uses the bytes.
   *
   * Never blocks.  The future yields the bytes read, 0 for a handle with nothing to fill.  When
   * it fails, or the file ends before a fill does, nothing is published.  @p handle is of
   * @p file, pinned (@c fs_cache::pin), the caller's, and alive and left alone until the future
   * is ready.  A local file is read with O_DIRECT where the fills allow it; a context for host
   * memory opens one that way only on a PREFETCHING ticket.
   *
   * @throws as host_readv_async
   */
  [[nodiscard]] exec::semi_future<std::size_t> fill_async(io_file const& file,
                                                          cache::cache_handle& handle);

  /**
   * @brief device_readv_async, with the cache: bytes @p handle has pinned are copied from their
   *        chunks, bytes it claimed are read into their chunks, published and copied from there,
   *        and only the rest is read through the context's staging.
   *
   * The three go on at once, on the same drivers, and the future is ready when the last copy of
   * all of them is queued.  A handle that pinned and claimed nothing reads as without one.
   * @p handle is of @p file, pinned (@c fs_cache::pin), the caller's, and alive and left alone
   * until the future is ready; the chunks stay pinned until their copies have run, whatever
   * becomes of the handle then.  A failed read publishes nothing.
   *
   * @throws as device_readv_async
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    io_file const& file,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    cache::cache_handle& handle);

 private:
  std::shared_ptr<detail::context_state> _state;
};

}  // namespace cucascade::io::file
