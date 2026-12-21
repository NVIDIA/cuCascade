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

#include <cucascade/exec/invocable.hpp>
#include <cucascade/io/byte_range.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/execution/read_route.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/types.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace cucascade::io {

/// Why a datasource did or did not start a prefetch, so the readahead can
/// attribute a refusal instead of only counting one.  A refusal is normal --
/// the readahead offers work the read path is free to turn down -- but the
/// reason decides whether it means "we are out of memory" or "we are too late".
enum class prefetch_refusal : std::uint8_t {
  /// IO went out.
  issued,
  /// No prefetching cache for this scan, so there was never anything to issue.
  no_cache,
  /// The executor had already started reading this split: prefetching now would
  /// issue the same IO a second time and race the reader for its chunks.
  consumer_ahead,
  /// The cache could not retain staging buffers through the point where IO was
  /// issued.  Normal allocation pressure is reported earlier by prepare().
  memory_pressure,
  /// The cache refused for a reason of its own (already loading, request
  /// cancelled, backend cannot serve vectored host reads), or found nothing to
  /// claim, in which case the completion reports @c {ok = true, covered} (see
  /// @c datasource::prefetch_async).
  other,
};

/// How preparing one datasource's prefetch request turned out.  Kept apart from
/// a plain bool because "there was nothing to prepare" and "the pool had nothing
/// to give" are opposite answers to "should the readahead be worried".
enum class prepare_result : std::uint8_t {
  /// The request owns staging buffers and its chunks can now be claimed.
  prepared,
  /// The pool could not satisfy the request. It remains queued for a retry.
  allocation_failed,
  /// The consumer reached this split before preparation completed.
  fallen_behind,
  /// No request on this datasource: no prefetching cache, or no fadvise.
  nothing_to_prepare,
};

// ---------------------------------------------------------------------------
// datasource
// ---------------------------------------------------------------------------

/**
 * @brief One reader's handle over an @c io_object read through an @c ioctx.
 *
 * Every read forwards to the ioctx's cache-aware read APIs (which return
 * @c exec::semi_future), or to a bound @c read_route, and this layer converts
 * the result to a @c std::future.  The class is part of the cudf-free io core;
 * the @c cudf::io::datasource adapter over it is @c cucascade::io::cudf_datasource
 * (<cucascade/cudf/datasource.hpp>, in the cucascade-cudf bundle).
 *
 * Ownership model: one scan owns one @c datasource.  The underlying
 * @c io_object can be shared across multiple datasources (e.g. when
 * the same file is scanned in different pipelines), but the datasource
 * itself stores per-scan state (notably the @c cache_handle returned
 * by an @c fadvise call) and is therefore not safe to share.
 *
 * The future of an asynchronous read owns the read: getting, waiting on or destroying it waits
 * until the read has finished, so a destination only has to outlive its future.  The futures are
 * deferred, so @c wait_for and @c wait_until return @c std::future_status::deferred.  A device
 * read finishes only once its copy has run on the read's stream.  Do not destroy a future on a
 * thread that completes reads, such as a reactor or cache completion thread, or while the read's
 * stream waits on the destroying thread.
 */
class datasource {
 public:
  /// Reads @p io_obj through @p io_ctx, and records the object's identity as
  /// observed in the ioctx's metadata store (@c metadata_store::open_observed).
  explicit datasource(std::shared_ptr<ioctx> io_ctx, std::shared_ptr<io_object> io_obj);

  ~datasource();

  datasource(datasource const&)            = delete;
  datasource& operator=(datasource const&) = delete;
  datasource(datasource&&)                 = delete;
  datasource& operator=(datasource&&)      = delete;

  // ---- Context accessors ---------------------------------------------------

  [[nodiscard]] std::shared_ptr<ioctx> io_ctx() const { return _io_ctx; }

  /// The underlying io_object this datasource reads through.  Exposed so
  /// callers that received the datasource from @c open_datasource can still
  /// reach the io_object (e.g. as the metadata-store cache key).
  [[nodiscard]] const io_object& get_io_object() const noexcept { return *_io_object; }

  /// Backend-parsed metadata for this datasource's io_object, looked up in the
  /// ioctx's metadata store: published for an equal object identity (null when
  /// there is none). Independent of the prefetching machinery.
  [[nodiscard]] std::shared_ptr<io_object_metadata> metadata() const;

  /// Publish @p metadata for this datasource's io_object in the ioctx's
  /// metadata store (see @c cache::metadata_store::register_metadata: an entry
  /// already published for the same identity is kept).  False only without an
  /// ioctx or io_object.
  [[nodiscard]] bool store_metadata(std::shared_ptr<io_object_metadata> metadata);

  // ---- Reads -----------------------------------------------------------------

  /// Size of the object in bytes.
  [[nodiscard]] size_t size() const;

  /// Whether reads can land directly in device memory: the bound route's answer
  /// when a route is bound, else the ioctx's.
  [[nodiscard]] bool supports_device_read() const;

  [[nodiscard]] bool supports_vector_host_read() const;

  /// Whether a device read of the given size is preferred over a host read
  /// (same as @c supports_device_read).
  [[nodiscard]] bool is_device_read_preferred(size_t) const;

  /// Read up to @p size bytes at @p offset into caller-owned host memory;
  /// returns the number of bytes read (short at end of object).
  size_t host_read(size_t offset, size_t size, uint8_t* dst);

  /// Read into caller-owned host memory using the requested queue tier and NUMA node.
  size_t host_read(size_t offset, size_t size, uint8_t* dst, io_req_hint hint);

  /// Asynchronous form of @c host_read (see the class comment for the future's contract).
  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst);

  /// Asynchronous host read with the same scheduling hint as @c host_read.
  std::future<size_t> host_read_async(size_t offset, size_t size, uint8_t* dst, io_req_hint hint);

  /// Read up to @p size bytes at @p offset into device memory at @p dst and
  /// synchronize @p stream; returns the number of bytes read.
  size_t device_read(size_t offset, size_t size, uint8_t* dst, ::cuda::stream_ref stream);

  /// Asynchronous form of @c device_read: the future settles once the copy has
  /// run on @p stream (see the class comment for the future's contract).
  std::future<size_t> device_read_async(size_t offset,
                                        size_t size,
                                        uint8_t* dst,
                                        ::cuda::stream_ref stream);

  /// \brief Vectored form of @c device_read_async: read every range into its own
  /// device destination in a single dispatch.
  ///
  /// \note Callers holding many ranges (e.g. a parquet scan's column chunks)
  /// should prefer this over one @c device_read_async per range: it costs one
  /// request instead of N, and lets the backend fuse and order the whole batch.
  ///
  /// \p priority is the reactor queue tier (see @c io_priority); @c automatic
  /// resolves to high, as for every device read.
  ///
  /// The future settles only once every range has stopped touching its
  /// destination (failed and cancelled siblings included); on success the bytes
  /// are in place without further synchronization of \p stream.  The caller
  /// keeps every destination alive until then (see
  /// @c ioctx::device_readv_async_io).
  std::future<size_t> device_read_ranges_async(std::span<const slice> slices,
                                               ::cuda::stream_ref stream,
                                               io_priority priority = io_priority::automatic);

  /// \brief Vectored host read with request-wide priority and NUMA defaults.
  /// A range with an explicit NUMA node overrides the node in @p hint.
  std::future<size_t> host_read_ranges_async(std::span<const slice> slices, io_req_hint hint = {});

  std::future<size_t> host_read_ranges_async(std::span<const slice> slices, io_priority priority)
  {
    return host_read_ranges_async(slices, io_req_hint{.priority = priority});
  }

  // ---- Advisory IO ---------------------------------------------------------

  /// \brief Return a fresh datasource that shares this one's @c ioctx and
  /// @c io_object (so it points at the same file) but carries an
  /// empty @c cache_handle.
  ///
  /// \note Used when a single file is split across multiple scans (e.g. several
  /// row_group_slices from the same parquet file).  Each split owns its
  /// own datasource via @c duplicate so it can call @c fadvise without
  /// stomping on another scan's handle — io_objects are deliberately
  /// shareable across datasources, but handles are not.
  [[nodiscard]] std::unique_ptr<datasource> duplicate() const;

  /// \brief Hint the IO layer about @p ranges that this scan will (or might) read
  /// soon.
  ///
  /// Hands @p ranges to the prefetching cache, stashes the returned
  /// @c cache_handle on this datasource (which disposes the request when
  /// it goes away) and drives it to @c scan_stage::initialized.  No-op when the
  /// cache is unavailable.  A second inserting call while an active handle is
  /// already stored is a caller bug and only logs a warning: the datasource
  /// lifecycle expects one insert per scan.
  void fadvise(std::span<const byte_range> ranges,
               std::optional<int> dev_id,
               std::uint8_t eviction_priority = 0);

  /// Drive the stashed handle's consumer stage to @p site.
  void update(cache::scan_stage site);

  /// Allocate staging buffers for the stashed request, ahead of prefetching it.
  /// @p wait_for_eviction lets the call wait on the evictor rather than fail on
  /// a momentarily empty pool.  See @c fs_cache::prepare.
  prepare_result prepare_prefetch(bool wait_for_eviction);

  /// Issue prefetch IO for the stashed handle.  @p on_done fires exactly once
  /// with the outcome — inline when no IO is issued, otherwise from the IO
  /// completion.  Coverage is separate from success: another loader can own
  /// chunks that this prefetch skipped (see @c fs_cache::prefetch).  Returns
  /// @c prefetch_refusal::issued when IO went out, and otherwise why it did not.
  /// A refusal (@c no_cache, @c consumer_ahead, a request not prepared or
  /// abandoned, or one the cache refused) reports
  /// @c {ok = false, covered = false}, with one exception: when nothing was
  /// claimable — every requested chunk already resident or loading for another
  /// reader — the cache settles @c {ok = true, covered}, and this still returns
  /// @c other (or @c consumer_ahead if the consumer started reading meanwhile).
  /// @c covered then says whether this call found the requested bytes
  /// resident; it pins nothing (see @c cache::prefetch_result::covered).
  prefetch_refusal prefetch_async(exec::invocable<void(cache::prefetch_result) noexcept> on_done);

  /// Why this datasource's prefetch failed, if it did: null otherwise, and
  /// null when no prefetch was ever issued.  Set before the prefetch's
  /// completion callback fires and before @c wait_until_ready would return.
  [[nodiscard]] std::exception_ptr prefetch_failure() const noexcept;

  /// True iff reads and prefetches through this datasource consult the
  /// ioctx's @c fs_cache: the ioctx has one initialized and its backend can use
  /// it, and no route is bound (@ref bind_route).  Computed live, so it tracks the
  /// ioctx's @c initialize_cache / @c shutdown_cache transitions.
  [[nodiscard]] bool uses_fs_cache() const noexcept;

  /// Diagnostics: how long demand reads through this datasource waited on its
  /// in-flight prefetch (see @c cache::cache_handle::demand_wait_ns).
  [[nodiscard]] std::uint64_t demand_wait_ns() const noexcept
  {
    return _prefetch_handle.demand_wait_ns();
  }

  /// Diagnostics: cache chunks named by this datasource's request (0 without one).
  [[nodiscard]] std::size_t cache_chunk_count() const noexcept
  {
    auto const chunks = _prefetch_handle.chunks();
    return chunks ? chunks->size() : 0;
  }

  // ---- Assigned execution ----------------------------------------------------

  /**
   * @brief Send every read of this datasource to @p route (execution/read_route.hpp), or back
   *        to the @c ioctx with a null route.
   *
   * A bound datasource never enters the balancing or the staging of its @c ioctx: each
   * @c host_read / @c device_read form, synchronous or not, becomes one call on the route, which
   * reads on the context, under the lease and into the storage its owner admitted.  The futures
   * keep their contract (a device read finishes once its copy has run on the read's stream), and
   * ranges are clamped to the object's size as before.  The object's identity, its metadata and
   * the metadata store are untouched.
   *
   * The prefetching cache is out of the picture while a route is bound: @ref uses_fs_cache is
   * false, @ref fadvise does nothing and @ref prefetch_async reports @c no_cache.  Read-ahead on
   * this path is the business of whoever owns the route (see @c read_handle).
   *
   * Per-scan state, like the cache handle: @ref duplicate does not copy it.  Bind before the
   * scan reads and do not rebind while reads are in flight.
   */
  void bind_route(std::shared_ptr<read_route> route) noexcept { _route = std::move(route); }

  /// The route reads go to, or null when they go to the @c ioctx.
  [[nodiscard]] std::shared_ptr<read_route> const& route() const noexcept { return _route; }

  /// Whether the backend serving this datasource would rather be handed one
  /// batched request than a stream of small reads.  See @c ioctx::prefers_bulk_io.
  [[nodiscard]] bool prefers_bulk_io() const noexcept;

 private:
  std::shared_ptr<ioctx> _io_ctx;
  std::shared_ptr<io_object> _io_object;
  /// Handle of the most recent insert into the prefetching cache, or empty
  /// if none was made.  Disposing it lets the cache reclaim the request.
  cache::cache_handle _prefetch_handle;
  /// Where reads go instead of @c _io_ctx, when set (@ref bind_route).
  std::shared_ptr<read_route> _route;
};

/// Open a datasource for @p path on @p io_ctx: creates the backend-appropriate
/// io_object (local fds / object-store HEAD / ...) and wraps it in a
/// @c datasource bound to that ioctx.  Throws on unsupported / unreachable
/// paths (callers that want a check-without-open should use
/// @c ioctx::supports()).
[[nodiscard]] std::unique_ptr<datasource> open_datasource(std::shared_ptr<ioctx> io_ctx,
                                                          std::string path);

/// As above, forwarding @p hint to the backend's io_object resolution so it can,
/// e.g., prefetch a parquet footer in the same round-trip as the size
/// (@c open_hint::parquet_footer_probe).  Backends that cannot act on the hint
/// fall back to the plain open.
[[nodiscard]] std::unique_ptr<datasource> open_datasource(std::shared_ptr<ioctx> io_ctx,
                                                          std::string path,
                                                          open_hint hint);

/// As above, with the object's size already known (e.g. from an S3
/// ListObjectsV2 response), so a backend that can act on it skips its size
/// discovery entirely (no HEAD for object stores).
[[nodiscard]] std::unique_ptr<datasource> open_datasource(std::shared_ptr<ioctx> io_ctx,
                                                          std::string path,
                                                          std::uint64_t known_size);

}  // namespace cucascade::io
