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

#include <cucascade/io/advising_reader.hpp>
#include <cucascade/io/column_admission.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/object_cache.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/io/rest/config.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cucascade::io {

/// Settings of a @ref scan_cache.
struct scan_cache_config {
  /// Size of the pinned host cache, in bytes. All of it is allocated when the cache is created.
  std::size_t cache_bytes{0};

  /// Cache chunk size, in bytes (see @ref default_cache_chunk_bytes). A power of two of at most
  /// 64 MiB, the largest chunk the cache supports.
  std::size_t block_bytes{default_cache_chunk_bytes};

  /// Share of the pool in use at which the evictor starts. Leave headroom below 1.0 for the pinned
  /// staging blocks of reads that are not cached, which come from the same pool: an uncached device
  /// read stages up to @c rest.max_segment_bytes per GET, and the constructor warns when the
  /// headroom cannot hold one such segment per reactor.
  double eviction_threshold{0.97};

  /// Share of the pool that one eviction pass frees, in (0, 1].
  double eviction_batch{0.02};

  /// Share of the cache that admitted columns may fill, counted in whole cache chunks.
  double admission_budget{0.96};

  /// Reads smaller than this are not cached. 0 caches nothing.
  std::size_t min_advise_bytes{default_cache_chunk_bytes};

  /// REST reactor threads.
  std::size_t reactors{4};

  /// REST reactor settings, assigned whole to the io context. The defaults differ from
  /// @c rest::config's in two places, from measurement: 256 connections per reactor (reading from
  /// S3, 4 x 256 was faster than 16 x 128, which spent time on connect and stall retries), and a
  /// 5 s @c stall_time_s, so a GET that gets no bytes is retried instead of holding a query up for
  /// the 30 s default. Cache fills of one read are merged into slices of up to
  /// @c max_segment_bytes.
  rest::config rest = [] {
    rest::config c;
    c.max_connections = 256;
    c.stall_time_s    = 5;
    return c;
  }();

  /// The footer bytes the kept handles of opened files may hold, in pageable host memory (see
  /// @ref scan_cache::open). Beyond it the least recently opened files are dropped and opened again
  /// on their next use.
  std::size_t footer_cache_bytes{1UL << 30};

  /// Threads that pin the cache when it is created.
  std::size_t pinning_threads{8};

  /// NUMA node to place the cache on. Unset places it on the node of the current CUDA device, read
  /// from its PCI device's sysfs entry (see @c memory::gpu_numa_node), and falls back to -1 if that
  /// is not known. -1 leaves the placement
  /// to the CUDA driver, which pins one pool at a time: about 0.3 s per GiB, against about 0.2 s
  /// per GiB on a node, and the driver path cannot use more than one thread.
  std::optional<int> numa_node;

  /// Object store endpoint, region, credentials, TLS and transport. Requests are signed in the
  /// @c Authorization header unless this says otherwise.
  object_store_config object_store = [] {
    object_store_config store;
    store.s3_signing_mode = object_store_config::signing_mode::header;
    return store;
  }();
};

/**
 * @brief A host-memory cache for the parquet reads of object-store scans, as a single object.
 *
 * Assembles what a reader needs to use the prefetching cache: the pinned host cache, the REST io
 * context, a @ref column_admission policy that decides which columns to keep, and an @ref
 * object_cache that makes reopening a file free. @ref open returns an @ref
 * advising_reader that a reader reads through; its reads are advised to the cache under the
 * admission policy.
 *
 * The cache is pinned when the object is created, which takes about 0.2 s per GiB when it is placed
 * on a NUMA node (the default), so that the first query does not pay for it.
 *
 * Every reader from @ref open shares ownership of the cache, so a reader may outlive this object:
 * the cache is released when the last of them is destroyed.
 *
 * Thread-safe.
 */
class scan_cache {
 public:
  /// @throws std::invalid_argument If @c config.block_bytes is not a power of two of at most
  /// 64 MiB, @c config.cache_bytes is smaller than one block, @c config.eviction_batch is not in
  /// (0, 1], or another fraction is not in [0, 1].
  /// @throws std::runtime_error If the REST io context or the prefetching cache cannot be created.
  explicit scan_cache(scan_cache_config const& config);
  ~scan_cache();

  scan_cache(scan_cache const&)            = delete;
  scan_cache& operator=(scan_cache const&) = delete;
  scan_cache(scan_cache&&)                 = delete;
  scan_cache& operator=(scan_cache&&)      = delete;

  /**
   * @brief Open an object-store object for reading.
   *
   * The first open of a path resolves its size, version tag and footer with one request, shared by
   * concurrent first opens; later opens of it need none. The reader advises its reads to the cache
   * under the admission policy (see @ref advising_reader).
   *
   * Every read the store serves carries the version tag as @c If-Match, so bytes of two versions
   * of an object are never mixed. If the object was overwritten since it was opened, such a read
   * fails with @ref object_changed_error and the handle is dropped, so the next open reads the new
   * version, and its layout is forgotten by the admission policy, so registering the new footer
   * takes effect. Until a read reaches the store, an overwritten object whose footer and chunks are
   * all cached is read at the version it was opened at. An object opened without a strong version
   * tag cannot be checked and is opened again every time.
   */
  [[nodiscard]] std::unique_ptr<advising_reader> open(std::string const& path);

  /// Register the column chunks of one file with the admission policy (see
  /// @ref column_admission::register_layout).
  void register_layout(std::string const& path,
                       std::string const& table,
                       std::vector<std::string> const& columns,
                       std::span<std::uint32_t const> column_of_chunk,
                       std::span<std::uint64_t const> offsets,
                       std::span<std::uint64_t const> sizes);

  /// Per-column admission accounting.
  [[nodiscard]] std::vector<column_stats> stats() const;

  /// Counters of the prefetching cache (reads, hits, misses, evictions) as text.
  [[nodiscard]] std::string summary() const;

  /// The same counters as numbers, cumulative since the cache was created.
  [[nodiscard]] cache::fs_cache::counters_snapshot counters() const;

 private:
  /// What the cache is made of, owned jointly by this object and every reader it opened.
  struct state;

  std::shared_ptr<state> _state;
};

}  // namespace cucascade::io
