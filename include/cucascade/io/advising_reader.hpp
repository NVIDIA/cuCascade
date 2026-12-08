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

#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/column_admission.hpp>
#include <cucascade/io/io_context.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>

namespace cucascade::io {

/// What an @ref advising_reader asks of whoever opened it, such as a @ref scan_cache.
struct reader_hooks {
  /// Called with the reader's object when a read fails with @ref object_changed_error, before the
  /// error reaches the caller. May be null.
  std::function<void(io_object const&)> on_object_changed;
  /// The opened object of another path, or null. Used to lower the eviction priority of the chunks
  /// that the admission policy released in other files. May be null.
  std::function<std::shared_ptr<io_object>(std::string const&)> find_object;
};

/**
 * @brief Reads one object through the prefetching cache, advising what it reads first.
 *
 * The cache keeps only the chunks that a request advised, and a reader such as libcudf's parquet
 * reader reads exact column-chunk ranges without advising anything. This class closes that gap:
 * each read of at least @c min_advise_bytes is passed to a @ref column_admission policy, and the
 * chunk-aligned ranges it admits are advised to the cache, at the priority it chose, before the
 * read runs. Smaller reads, and reads the policy refuses, go straight to the cache and are not
 * kept; smaller reads still count towards their columns' ranks. A host read that the footer bytes
 * saved at open cover is served from them.
 *
 * It has no libcudf dependency: a class that subclasses @c cudf::io::datasource wraps it, and is
 * built together with the libcudf it runs with.
 *
 * Each advised read gets its own request handle, since an advise attaches to one handle. The cache
 * uses the handle only while it starts the read, so the handle is dropped then, and the chunks it
 * advised become eligible for eviction, in their priority order, as soon as nothing reads them.
 * Safe to call from several threads.
 */
class advising_reader {
 public:
  /**
   * @param context The io context that serves the reads and owns the cache.
   * @param object The opened object.
   * @param admission Policy that decides what to advise, keyed by the object's path. Shared
   * between all the files of a scan.
   * @param min_advise_bytes Reads smaller than this are not advised. 0 advises nothing.
   * @param hooks What the reader asks of whoever opened it.
   * @throws std::invalid_argument If @p context, @p object or @p admission is null.
   */
  advising_reader(std::shared_ptr<ioctx> context,
                  std::shared_ptr<io_object> object,
                  std::shared_ptr<column_admission> admission,
                  std::size_t min_advise_bytes,
                  reader_hooks hooks = {});
  ~advising_reader();

  advising_reader(advising_reader const&)            = delete;
  advising_reader& operator=(advising_reader const&) = delete;

  /// Size of the object in bytes.
  [[nodiscard]] std::size_t size() const;

  /// Whether reads can go straight into device memory.
  [[nodiscard]] bool supports_device_read() const;

  /// Read [offset, offset + size) into host memory and wait for it.
  [[nodiscard]] std::size_t host_read(std::size_t offset, std::size_t size, std::uint8_t* dst);

  /// Start reading [offset, offset + size) into host memory. If the cache must evict to stage the
  /// read, the read does not wait for it and goes ahead uncached; the synchronous @ref host_read
  /// waits.
  ///
  /// Both asynchronous read methods return a deferred future: `wait_for` and `wait_until` report
  /// `std::future_status::deferred`. Getting, waiting on or destroying the future joins the read,
  /// so keep @p dst alive until then and join from outside the I/O completion path.
  [[nodiscard]] std::future<std::size_t> host_read_async(std::size_t offset,
                                                         std::size_t size,
                                                         std::uint8_t* dst);

  /// Start reading [offset, offset + size) into device memory. The read is not ordered with the
  /// work already on @p stream, and synchronizing the stream does not wait for it. Finish any prior
  /// use of @p dst before starting the read, and wait on the returned future before using the
  /// data. The future is deferred, as for host_read_async().
  [[nodiscard]] std::future<std::size_t> device_read_async(std::size_t offset,
                                                           std::size_t size,
                                                           std::uint8_t* dst,
                                                           ::cuda::stream_ref stream);

 private:
  /// The request handle a read of [offset, offset + size) must start through: a new one that has
  /// advised the admitted ranges, or null if the read is small, refused, or there is no cache.
  /// @p wait_for_eviction Whether staging the advised chunks may wait for an eviction pass.
  /// @p host Whether the read is into host memory, which the footer bytes can serve.
  std::unique_ptr<cache::cache_handle> route(std::size_t offset,
                                             std::size_t size,
                                             bool wait_for_eviction,
                                             bool host);

  /// @p read, calling the object-changed callback if it fails with @ref object_changed_error.
  std::future<std::size_t> report_changes(std::future<std::size_t> read) const;

  std::shared_ptr<ioctx> _context;
  std::shared_ptr<io_object> _object;
  std::shared_ptr<column_admission> _admission;
  std::size_t _min_advise_bytes;
  reader_hooks _hooks;
};

}  // namespace cucascade::io
