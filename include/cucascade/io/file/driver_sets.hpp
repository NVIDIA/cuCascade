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
#include <cucascade/io/driver/planner_options.hpp>
#include <cucascade/io/driver/rest_driver.hpp>
#include <cucascade/io/driver/segment.hpp>
#include <cucascade/io/driver/thread_options.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

/**
 * @file driver_sets.hpp
 * @brief A driver set: the drivers of one thread's I/O on one kind of store, bound to one GPU
 *        or to none.
 *
 * A set starts nothing until it is used: its reader, the worker thread that comes with it and
 * its staging are made by the first read.  Every call may come from any thread.
 */

namespace cucascade::io::file {

struct local_set_options {
  /// The GPU of the destinations of device reads and of their streams; -1 for a set that reads
  /// into host memory only.
  int device{-1};
  /// The NUMA node of the set's staging and worker.
  int numa{0};
  /// Where the staging blocks of device reads come from (blocks of whole 4 KiB); it outlives
  /// the set.  Required with a `device`.
  memory::fixed_size_host_memory_resource* staging{nullptr};
  /// Chunks reading at once, and the most staging one chunk holds: what one copy to the device
  /// moves.  Each slot keeps one block of the resource for good.
  std::size_t staging_slots{8};
  std::size_t chunk_bytes{8UL << 20};
  /// Shared by the sets that stage on one resource (it outlives them), or null: a set the
  /// resource refuses more blocks makes the others give back what they hold beyond need.
  std::atomic<std::uint64_t>* pressure{nullptr};
  /// Ring operations in flight at once.
  unsigned depth{128};
  /// How the worker threads run.
  driver::thread_options thread{};
};

/// Files of a local file system, read through io_uring.
class local_driver_set {
 public:
  /// @throws std::invalid_argument for a `device` without `staging`
  explicit local_driver_set(local_set_options options);
  /// Finishes every read already made, its copies too, then stops the workers.  Not on one of
  /// the set's own workers.
  ~local_driver_set();

  local_driver_set(local_driver_set const&)            = delete;
  local_driver_set& operator=(local_driver_set const&) = delete;

  [[nodiscard]] int device() const noexcept { return _options.device; }
  [[nodiscard]] int numa() const noexcept { return _options.numa; }

  /**
   * @brief Read @p segments of @p fd, each into the host memory its @c buffer names.
   *
   * Never blocks.  The future yields the bytes read: less than asked only where the file ended.
   * It fails with the @c std::system_error of the first segment that failed, once nothing of
   * the request is in flight.  @p segments is the caller's, and alive until the future is
   * ready, as are the destinations; @p keep is held until then.  A descriptor open with
   * O_DIRECT needs segments aligned for it.
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_readv_async(int fd,
                                                                std::span<driver::segment> segments,
                                                                std::shared_ptr<void const> keep);

  /**
   * @brief Read @p segments of @p fd, each into the device memory its @c buffer names.
   *
   * Never blocks.  The copies to the destinations are queued on @p stream (null: the default
   * stream), behind the work the caller had queued there, and the future is ready once the
   * last of them is queued, with the bytes they move.  @p fd may be open with O_DIRECT.
   *
   * @param keep Held until the request is over, its copies too.
   * @param budget The staging the request may hold at once (null: no bound); kept alive by
   *               @p keep.
   * @throws not_implemented_error for a set without a GPU
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    int fd,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep,
    driver::staging_budget* budget);

  /**
   * @brief Queue copies of bytes that are in pinned host memory already (a cache's) to the
   *        device memory each names, on the set's GPU: no staging and no read.
   *
   * They are queued on @p stream like the copies of a device read, and the future is ready
   * once the last of them is queued, with the bytes they move.  @p copies is the caller's,
   * alive until then.
   *
   * @param keep Held until the copies have run: what keeps the host memory as it is.
   * @throws not_implemented_error for a set without a GPU
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_copyv_async(
    std::span<driver::host_copy const> copies,
    cudaStream_t stream,
    std::shared_ptr<void const> keep);

  /**
   * @brief Write @p segments to @p fd, each from the host memory its @c buffer names.
   *
   * Never blocks.  The future yields the bytes written, and fails with the @c std::system_error
   * of the first segment that failed, once nothing of the request is in flight.  @p segments
   * and the sources are the caller's, and alive until the future is ready; @p keep is held
   * until then.  The set's writer and its worker start with the first write.
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_writev_async(
    int fd, std::span<driver::segment> segments, std::shared_ptr<void const> keep);

  /**
   * @brief Write @p segments to @p fd, each from the device memory its @c buffer names.
   *
   * Never blocks.  The sources are read on @p stream (null: the default stream) behind the
   * work the caller had queued there, through the set's staging, and the future is ready once
   * the bytes are written, with how many.  @p segments is copied; the sources are alive and
   * unchanged until then.  @p fd may be open with O_DIRECT: the request writes the whole
   * 4 KiB blocks around its bytes, zeros where it names none, so two requests in flight never
   * name bytes of one block, and a file whose last block is partly named is left a whole
   * number of blocks long.
   *
   * @param keep Held until the request is over.
   * @param budget The staging the request may hold at once (null: no bound); kept alive by
   *               @p keep.  Not the budget of a device read: another worker counts in it.
   * @throws not_implemented_error for a set without a GPU
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    int fd,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep,
    driver::staging_budget* budget);

 private:
  struct read_half;
  struct write_half;
  [[nodiscard]] read_half& reads();
  [[nodiscard]] write_half& writes();

  local_set_options const _options;
  std::once_flag _read_once;
  std::unique_ptr<read_half> _read;
  std::once_flag _write_once;
  std::unique_ptr<write_half> _write;
};

/**
 * @brief A REST reader that several S3 driver sets read through: one worker thread, one ring
 *        and one pool of connections (leaving from one NIC when its options name a source
 *        address), whose reap hook serves the device planner of every set attached to it.
 *
 * The hooks run on the reader's worker, in turn, each with every free connection: what one
 * planner queues beyond the free connections waits in the reader's queue, and each planner
 * bounds its own staging.  Any thread.
 */
class shared_rest_reader {
 public:
  /// @throws as rest_reader does
  explicit shared_rest_reader(driver::rest_options options);
  /// Stops the reader.  Nothing is attached by then.
  ~shared_rest_reader();

  shared_rest_reader(shared_rest_reader const&)            = delete;
  shared_rest_reader& operator=(shared_rest_reader const&) = delete;

  [[nodiscard]] driver::rest_reader& reader() noexcept { return *_reader; }
  [[nodiscard]] driver::rest_options const& options() const noexcept { return _options; }

  /// Add @p hook to those the worker calls after its passes; it must outlive its detach().
  /// @return what detach() names it by
  [[nodiscard]] std::uint64_t attach(driver::reap_hook hook);

  /**
   * @brief Remove the hook @p id.  Once this returns, the worker runs neither the hook nor
   *        anything that completes a request queued before (it has finished a pass since).
   *        Not on the reader's worker.
   */
  void detach(std::uint64_t id) noexcept;

  /// The hooks attached now.
  [[nodiscard]] std::size_t attached() const;

 private:
  struct fan {
    shared_rest_reader* self;
    bool operator()(std::size_t free_slots) const noexcept { return self->fan_out(free_slots); }
  };
  struct entry {
    std::uint64_t id;
    driver::reap_hook hook;
  };
  /// The reader's one hook: every attached hook in turn, starting one further each pass.
  bool fan_out(std::size_t free_slots) noexcept;

  driver::rest_options const _options;
  mutable std::mutex _lock;
  std::condition_variable _passed;  ///< a pass ended while someone waited in detach()
  std::vector<entry> _hooks;        ///< under `_lock`
  std::uint64_t _next_id{1};        ///< under `_lock`
  std::uint64_t _passes{0};         ///< fan_out calls; under `_lock`
  std::size_t _waiting{0};          ///< detach() calls waiting for a pass; under `_lock`
  std::size_t _first{0};            ///< the hook that goes first next pass; under `_lock`
  fan const _fan{this};
  std::optional<driver::rest_reader> _reader;  ///< last: stopped before the rest goes
};

struct s3_set_options {
  /// The GPU of the destinations of device reads and of their streams; -1 for a set that reads
  /// into host memory only.
  int device{-1};
  /// The NUMA node of the set's staging and worker.
  int numa{0};
  /// Where the staging blocks of device reads come from; it outlives the set.  Required with a
  /// `device`.
  memory::fixed_size_host_memory_resource* staging{nullptr};
  /// The most staging one chunk holds: what one copy to the device moves.
  std::size_t chunk_bytes{16UL << 20};
  /// Chunks fetching at once (0: one for every connection).  Each keeps one block of the
  /// resource for good, so this is also what the set holds of it when it has never read.
  std::size_t staging_slots{0};
  /// What a chunk keeps of its staging once it grew to it, for the next read to find (rounded
  /// to blocks, one at least, `chunk_bytes` at most).  The rest goes back when the set idles.
  std::size_t staging_keep_bytes{0};
  /// As local_set_options::pressure.
  std::atomic<std::uint64_t>* pressure{nullptr};
  /// Parts of device writes in staging at once.  From its first device write on, the set keeps
  /// a part (`rest.config.write_split_bytes`) of the resource for each, so that a write never
  /// waits for memory.
  std::size_t write_slots{4};
  /// The store: who signs, the connections (`config.max_connections` of them), the addresses
  /// they leave from and how the worker threads run.
  driver::rest_options rest{};
  /// The reader the set's reads go through, shared with other sets (null: the set makes its
  /// own from `rest`).  Writes always go through the set's own writer, made from `rest`.
  std::shared_ptr<shared_rest_reader> shared{};
};

/// Objects of an S3 store, read over the set's own connections.
class s3_driver_set {
 public:
  /// @throws std::invalid_argument for a `device` without `staging`
  explicit s3_driver_set(s3_set_options options);
  /// Finishes every read already made, its copies too, then stops the workers.  Not on one of
  /// the set's own workers.
  ~s3_driver_set();

  s3_driver_set(s3_driver_set const&)            = delete;
  s3_driver_set& operator=(s3_driver_set const&) = delete;

  [[nodiscard]] int device() const noexcept { return _options.device; }
  [[nodiscard]] int numa() const noexcept { return _options.numa; }

  /// The reader of the set's host reads, started by the first call: for what is not a read of
  /// an object, like a listing (`rest::object_store_lister`) or `warm`.  It lives as long as
  /// the set.
  [[nodiscard]] driver::rest_reader& host_reader();

  /// The size and ETag of an object (one HEAD).  Never blocks.
  [[nodiscard]] exec::semi_future<driver::rest_object> stat(std::string bucket, std::string key);

  /// The last @p bytes of an object with its size and ETag, in one request.  Never blocks.
  [[nodiscard]] exec::semi_future<driver::rest_tail> tail(std::string bucket,
                                                          std::string key,
                                                          std::size_t bytes);

  /**
   * @brief Read @p segments of @p object, each into the host memory its @c buffer names.
   *
   * Never blocks.  The future yields the bytes read: less than asked only where a segment
   * passes the end of the object.  It fails with the error of the first GET that failed for
   * good (@c object_changed_error when the object is no longer the one of its strong ETag),
   * once nothing of the request is in flight.  @p segments and the destinations are the
   * caller's, and alive until the future is ready; @p keep is held until then and keeps
   * @p object alive.
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_readv_async(driver::rest_object const& object,
                                                                std::span<driver::segment> segments,
                                                                std::shared_ptr<void const> keep);

  /**
   * @brief Read @p segments of @p object, each into the device memory its @c buffer names.
   *
   * Never blocks.  The copies to the destinations are queued on @p stream (null: the default
   * stream), behind the work the caller had queued there, and the future is ready once the
   * last of them is queued, with the bytes they move.
   *
   * @param keep Held until the request is over, its copies too; it keeps @p object alive.
   * @param budget The staging the request may hold at once (null: no bound); kept alive by
   *               @p keep.
   * @throws not_implemented_error for a set without a GPU
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    driver::rest_object const& object,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep,
    driver::staging_budget* budget);

  /**
   * @brief Queue copies of bytes that are in pinned host memory already (a cache's) to the
   *        device memory each names, on the set's GPU: no staging and no read.
   *
   * They are queued on @p stream like the copies of a device read, and the future is ready
   * once the last of them is queued, with the bytes they move.  @p copies is the caller's,
   * alive until then.
   *
   * @param keep Held until the copies have run: what keeps the host memory as it is.
   * @throws not_implemented_error for a set without a GPU
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_copyv_async(
    std::span<driver::host_copy const> copies,
    cudaStream_t stream,
    std::shared_ptr<void const> keep);

  /**
   * @brief Write @p object: @p segments are all of its bytes, in order from offset 0, each in
   *        the host memory its @c buffer names.
   *
   * Never blocks.  The future is ready once the store has committed the object (one PUT, or a
   * multipart upload for more than `rest.config.write_split_bytes`), with the bytes written;
   * @c object.size and @c object.etag are then those of the object.  It fails with the error
   * of the request that failed for good, and the upload is aborted.  @p object, @p segments
   * and the sources are the caller's, and alive until the future is ready; @p keep is held
   * until then.  The set's writer, with connections of its own, starts with the first write.
   *
   * @param create_new Fail with @c std::errc::file_exists when the key is taken.
   * @throws std::invalid_argument when the segments are not the object's bytes in order
   */
  [[nodiscard]] exec::semi_future<std::size_t> host_writev_async(
    driver::rest_object& object,
    std::span<driver::segment> segments,
    bool create_new,
    std::shared_ptr<void const> keep);

  /**
   * @brief Write @p object: @p segments are its bytes, in offset order, each in the device
   *        memory its @c buffer names.  The object ends where the last of them does, and the
   *        bytes that none names are zeros.
   *
   * Never blocks.  The sources are read on @p stream (null: the default stream) behind the
   * work the caller had queued there, a part at a time through the set's staging, and the
   * future is ready once the store has committed the object, with the bytes of the segments.
   * @p segments is copied; @p object and the sources are the caller's, alive and unchanged
   * until the future is ready.
   *
   * @param keep Held until the request is over; it keeps @p object alive.
   * @param budget The staging the request may hold at once (null: no bound), but for one part;
   *               kept alive by @p keep.
   * @throws not_implemented_error for a set without a GPU, std::invalid_argument when the
   *         segments are not in offset order or overlap
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    driver::rest_object& object,
    std::span<driver::segment const> segments,
    bool create_new,
    cudaStream_t stream,
    std::shared_ptr<void const> keep,
    driver::staging_budget* budget);

  /// Delete an object; one that is already gone counts as deleted.  Never blocks.
  [[nodiscard]] exec::semi_future<void> remove(std::string bucket, std::string key);

 private:
  struct read_half;
  struct write_half;
  [[nodiscard]] read_half& reads();
  [[nodiscard]] write_half& writes();

  s3_set_options const _options;
  std::once_flag _read_once;
  std::unique_ptr<read_half> _read;
  std::once_flag _write_once;
  std::unique_ptr<write_half> _write;
};

struct gds_set_options {
  /// The GPU of the destinations and of their streams, and of the set's device staging.
  int device{0};
  /// cuFile transfers in flight at once.
  unsigned lanes{16};
  /// Slots of registered device memory the transfers go through (0: two for every lane), and
  /// the bytes of one: a multiple of 4 KiB.  The set holds them all from its first read on.
  std::size_t staging_slots{0};
  std::size_t slot_bytes{1UL << 20};
  /// How the worker thread runs.
  driver::thread_options thread{};
};

/// Files of a local file system, read into device memory through cuFile (GPUDirect Storage).
/// Host memory is read through a @c local_driver_set.
class gds_driver_set {
 public:
  explicit gds_driver_set(gds_set_options options);
  /// Finishes every read already made, its copies too, then stops the worker.  Not on the
  /// set's own worker.
  ~gds_driver_set();

  gds_driver_set(gds_driver_set const&)            = delete;
  gds_driver_set& operator=(gds_driver_set const&) = delete;

  [[nodiscard]] int device() const noexcept { return _options.device; }

  /**
   * @brief Start the set, if it has not been: its device staging, registered with cuFile, and
   *        its reader.  Any thread; blocks the first time.
   *
   * @return Whether the set reads.  It does not in a build without cuFile, without libcufile
   *         or its driver, or when the GPU has no memory left for the staging (logged once):
   *         its files are then read through a @c local_driver_set.
   */
  [[nodiscard]] bool ready() noexcept;

  /**
   * @brief Read @p segments of the file of @p handle, each into the device memory its
   *        @c buffer names.
   *
   * Never blocks, on a set that is ready().  The copies to the destinations are queued on
   * @p stream (null: the default stream), behind the work the caller had queued there, and the
   * future is ready once the last of them is queued, with the bytes they move.
   *
   * @param handle The file's @c CUfileHandle_t, registered until the request is over.
   * @param size The file's size: nothing is read from there on.
   * @param keep Held until the request is over, its copies too.
   * @throws not_implemented_error for a set that is not ready()
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_readv_async(
    void* handle,
    std::uint64_t size,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep);

  /**
   * @brief As ready(), for writes: the set's write staging (as many slots again) and its
   *        writer, started on the first call.
   *
   * @return Whether the set writes; when not, its files are written through a
   *         @c local_driver_set.
   */
  [[nodiscard]] bool ready_to_write() noexcept;

  /**
   * @brief Write @p segments to the file of @p handle, each from the device memory its
   *        @c buffer names.
   *
   * Never blocks, on a set that is ready_to_write().  The sources are read on @p stream (null:
   * the default stream), behind the work the caller had queued there; the future is ready once
   * the bytes are written, with how many.  The file is written in whole 4 KiB blocks, as
   * local_driver_set::device_writev_async writes it.
   *
   * @param handle The file's @c CUfileHandle_t, registered until the request is over.
   * @param keep Held until the request is over.
   * @throws not_implemented_error for a set that is not ready_to_write()
   */
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    void* handle,
    std::span<driver::segment const> segments,
    cudaStream_t stream,
    std::shared_ptr<void const> keep);

 private:
  struct read_half;
  struct write_half;

  gds_set_options const _options;
  std::once_flag _read_once;
  std::unique_ptr<read_half> _read;
  std::once_flag _write_once;
  std::unique_ptr<write_half> _write;
};

}  // namespace cucascade::io::file
