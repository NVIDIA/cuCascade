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

#include <cucascade/cuda/stream.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/io/cache/config.hpp>
#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/io/uri_parser.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cucascade::io {

enum class io_context_type { uring, restful, s3rdma, cufile };

/// Hint passed to @c open_io_object so a backend can tailor how it resolves an
/// object's metadata.  @c generic resolves the size however is cheapest for the
/// scheme (a HEAD for object stores).  @c parquet_footer_probe asks the backend
/// to resolve the size *and* stash the object's trailing bytes in one
/// round-trip (a suffix-range GET), so the parquet footer reads that follow are
/// served locally instead of costing extra round-trips.
enum class open_hint { generic, parquet_footer_probe };

namespace cache {
class fs_cache;
class cache_handle;
}  // namespace cache

class datasource;

// The I/O execution contract (cucascade/io/io_execution.hpp).
class rx_context;
class tx_context;
struct managed_execution_config;
namespace detail {
class managed_execution;
}

}  // namespace cucascade::io

namespace cucascade::memory {
class topology_index;
}  // namespace cucascade::memory

namespace cucascade::memory {
class memory_reservation_manager;
}  // namespace cucascade::memory

namespace cucascade::io {

// ---------------------------------------------------------------------------
// ioctx
// ---------------------------------------------------------------------------

/**
 * @brief Abstract shared context passed to every datasource.
 *
 * Holds resources that are shared across all datasources (cache, reactor
 * threads, ...). Extend this class to provide a concrete I/O backend.
 *
 * @warning A transfer's future settles on a reactor's worker thread, so a
 *          continuation that runs inline there (e.g. through
 *          @c exec::inline_executor) may drop the last reference to the ioctx.
 *          A worker cannot join itself: a @c templated_ioctx destroyed there
 *          leaves its reactors to a detached thread that joins and destroys
 *          them, so whatever they borrow must outlive them, and an armed
 *          prefetching cache must already be shut down (see
 *          @ref shutdown_cache).  Keeping a reference elsewhere until the
 *          continuation has run avoids both.
 */
class ioctx : public std::enable_shared_from_this<ioctx> {
 public:
  ioctx();
  virtual ~ioctx();

  [[nodiscard]] virtual io_context_type type() const noexcept = 0;

  /// Start the backend's reactors: launch their worker threads and allocate
  /// per-reactor staging.  Deferred from construction so an ioctx can be built
  /// and parked (e.g. in a per-query map of contexts) without spending thread
  /// or pinned-memory resources until it is first used.  Must be called before
  /// the read API is exercised.  Idempotent.  Backends with no reactors
  /// (blocking) inherit the default no-op.
  virtual void start() {}

  virtual void shutdown() noexcept = 0;

  /// Open the backend-appropriate io_object for @p path (local fds / an
  /// object-store HEAD / ...).  Throws on unsupported / unreachable paths
  /// (callers that want a check-without-open should use @c supports()).
  /// @c open_datasource wraps the result in a @c cucascade::io::datasource
  /// (<cucascade/io/datasource.hpp>); callers can also drive the read APIs
  /// below directly.
  ///
  /// A leading @c file: URI scheme is stripped HERE, at the single funnel above
  /// the @c create_io_object virtual, rather than at each call site (see
  /// @c strip_file_scheme): an un-stripped URI would reach a local backend's
  /// "unsupported path" throw, which surfaces as a runtime fallback rather than
  /// a clean decline.
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path)
  {
    return stamped(create_io_object(strip_file_scheme(path)));
  }

  /// As above, forwarding @p hint to the backend's io_object resolution so it
  /// can, e.g., prefetch a parquet footer in the same round-trip as the size.
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path, open_hint hint)
  {
    return stamped(create_io_object(strip_file_scheme(path), hint));
  }

  /// As above, with the object's size already known (e.g. from an S3
  /// ListObjectsV2 response), so a backend that can act on it skips its size
  /// discovery entirely (no HEAD for object stores).
  [[nodiscard]] std::shared_ptr<io_object> open_io_object(std::string path,
                                                          std::uint64_t known_size)
  {
    return stamped(create_io_object(strip_file_scheme(path), known_size));
  }

  /**
   * @brief Open (and, depending on @p options, create) @p path for writing.
   *
   * The returned object is accepted by the write API below and may also be
   * read through this ioctx (reads clamp to its growing @c size()).  A leading
   * @c file: scheme is stripped, as for @ref open_io_object.  Opening with
   * @c write_mode::create_or_truncate or @c write_mode::create_new changes (or
   * replaces) the file's bytes, so it invalidates the path in this ioctx's
   * cache and metadata store like a write does.
   *
   * @throws not_implemented_error (a @c std::system_error with
   *         @c std::errc::not_supported) when the backend
   *         cannot write; @c std::system_error with the @c errno of the failed
   *         open otherwise (e.g. @c ENOENT for @c write_mode::open_existing on a
   *         missing file, @c EEXIST for @c write_mode::create_new).
   */
  [[nodiscard]] std::shared_ptr<io_object> open_io_object_for_write(
    std::string path, write_open_options options = {});

  /// Open the backend's connections to whatever serves @p bucket_url, ahead of
  /// the first read, so a query does not pay connection setup on its hot path.
  ///
  /// @p bucket_url names a container, not an object -- @c "s3://my-bucket".  A
  /// full object URL is accepted and its key ignored, since connections are per
  /// endpoint and the object adds nothing to the identity.  Deliberately not an
  /// @c io_object: opening one is itself a round trip over the connection being
  /// warmed, which would leave the warm-up nothing left to hide, and it would
  /// tie warm-up traffic to individual data files.
  ///
  /// Best-effort by contract: it must not throw and must not block the caller,
  /// and a failed warm-up is never a reason to fail a read.  For a transport
  /// that is what warms, even a rejected request is a success -- a 403 still
  /// completed the DNS lookup, the TCP connect and the TLS handshake, which is
  /// all that was being bought.
  ///
  /// The default is a no-op, which is the right answer for every backend whose
  /// "connection" is a file descriptor it already holds.
  virtual void warmup(std::string_view /*bucket_url*/) noexcept {}

  /// Whether this backend can serve reads for @p path.  Backends should
  /// validate scheme/protocol support and any backend-specific
  /// preconditions (e.g. file existence for local-disk backends).
  [[nodiscard]] virtual bool supports(std::string_view path) const noexcept = 0;

  // -- Backend capabilities ---------------------------------------------------

  /// Whether the backend can stream data directly into device memory
  /// (e.g. via O_DIRECT + GDS).  Used by @c datasource (and through it the
  /// @c cudf_datasource adapter) to answer the equivalent queries.
  [[nodiscard]] virtual bool supports_device_read() const noexcept = 0;

  [[nodiscard]] virtual bool supports_host_to_device_read() const noexcept = 0;

  /// Whether the backend can serve a batch of host reads in a single dispatch
  /// (cf. @c host_readv_async_io).  When false, the prefetching layer
  /// cannot amortise per-request overhead and must fall back to
  /// @c scan_stage::none.
  [[nodiscard]] virtual bool supports_vector_host_read() const noexcept = 0;

  /// Whether the backend can efficiently serve a batch of device reads.
  /// Backends may still process mixed slices serially when this is false.
  [[nodiscard]] virtual bool supports_device_range_read() const noexcept = 0;

  /// Whether the backend implements the write API (@ref open_io_object_for_write,
  /// @ref host_write, ..., @ref flush).  Conservatively false.
  [[nodiscard]] virtual bool supports_write() const noexcept { return false; }

  /// Whether the backend accepts device-memory write sources
  /// (@ref device_write_async and the device segments of the vector forms).
  /// Conservatively false; implies @ref supports_write.
  [[nodiscard]] virtual bool supports_device_write() const noexcept { return false; }

  /// Whether this backend would rather be handed one batched request covering
  /// everything a reader needs than a stream of small reads as the reader walks
  /// the file.
  ///
  /// Unlike the supports_* flags this is a preference, not a capability: a
  /// backend that says no can still serve a batch, and one that says yes can
  /// still serve small reads.  It reflects what the request itself costs.  For
  /// an object store a read is a round trip, so the shape of the request set
  /// dominates and knowing all of it up front is worth a great deal; for a local
  /// file a read is a syscall against page cache or NVMe, and batching buys
  /// little while forcing the caller to materialise ranges it may not need.
  ///
  /// Conservatively false: a backend opts in.
  [[nodiscard]] virtual bool prefers_bulk_io() const noexcept { return false; }

  /// The smallest unit this backend can address, in bytes.  A read is widened
  /// out to a multiple of it before being issued: a local file opened O_DIRECT
  /// can only transfer whole pages, while an object store addresses single
  /// bytes and pays nothing for an odd offset.
  ///
  /// Conservatively 1 -- a backend that has not opted in is never widened.
  [[nodiscard]] virtual std::size_t min_alignment_requirement() const noexcept { return 1; }

  /// The largest gap between two ranges still worth bridging into one request,
  /// in bytes.  The bridged bytes are fetched and discarded, traded against the
  /// cost of a second request: a page for a local file, a whole round trip for
  /// an object store, which is why the two want very different answers.
  ///
  /// Conservatively 0 -- only adjacent ranges are fused.
  [[nodiscard]] virtual std::size_t merge_gap_size() const noexcept { return 0; }

  /// How the cache should fuse adjacent reads into one slice for this backend
  /// (see @c read_fusion_hint).  Fusing pays where a read is a round trip: an
  /// object store serves a 4 MiB range in barely more time than a 1 MiB one.
  ///
  /// Conservatively disabled -- a backend that has not opted in gets one slice
  /// per cache chunk.
  [[nodiscard]] virtual read_fusion_hint read_fusion() const noexcept { return {}; }

  /// How many scan tasks the readahead manager may keep in flight against this
  /// backend at once, as configured on its reactors.  Zero means this backend
  /// opts out of readahead scheduling entirely.
  ///
  /// The bound is a property of the backend, not of the query: it reflects the
  /// queue depth the device is worth driving at (see the per-backend defaults
  /// on each reactor config).  The base returns 0 so a backend that has not
  /// opted in is never scheduled against.
  [[nodiscard]] virtual std::size_t n_max_concurrent_scans() const noexcept { return 0; }

  /// Size of one staging block on this backend's reactors, in bytes.  A reactor
  /// that fills cache chunks computes each fragmented fill's extent with
  /// @c cache::fill_span(fill, chunk->offset, staging_block_size), so this MUST
  /// equal @c fs_cache::chunk_size() — @ref initialize_cache checks it.
  ///
  /// Conservatively 0 — a backend that has not opted in does not stage through
  /// cache chunks and is not checked.
  [[nodiscard]] virtual std::size_t staging_block_size() const noexcept { return 0; }

  /**
   * @brief The RX contexts of the I/O execution contract behind this context, one per physical
   *        driver (the connections of one REST reactor, the ring of one local reactor, the lanes
   *        of one cuFile reactor, ...).
   *
   * Through one of them a caller leases the driver's execution, attaches the storage the bytes
   * go to and submits straight to that driver: such a read is not load-balanced across the pool
   * and takes no staging of this context.  @c capacity() of each says which GPU and NUMA node
   * its driver serves, and @c capabilities() what it reads into: a cuFile context lists, for
   * every reactor, the lanes that read into device memory (@c rx_device) and then the ring that
   * reads into host memory (@c rx_host, also the path of a file cuFile could not register).
   * Each pointer keeps this context alive, so the context must be owned by a
   * @c std::shared_ptr (@c std::bad_weak_ptr otherwise).
   *
   * Empty for a backend that has no complete leased read path: its callers stay on the managed
   * calls above.
   */
  [[nodiscard]] virtual std::vector<std::shared_ptr<rx_context>> rx_contexts() { return {}; }

  /// The same for writes.  Empty for a backend without a complete leased write path.
  [[nodiscard]] virtual std::vector<std::shared_ptr<tx_context>> tx_contexts() { return {}; }

  /**
   * @brief Run the asynchronous read calls of this context on its RX contexts, through default
   *        staging (execution/managed_ioctx.hpp).  Opt-in; off until called.
   *
   * Afterwards a read into caller memory -- @ref host_read_async, @ref device_read_async and the
   * vectored forms, with or without a cache in front (the reads the cache issues for bytes it
   * does not hold in chunks included) -- takes a window of the staging configured here, is filled
   * by one RX context, which is free again as soon as the bytes are validated, and for a device
   * destination is copied by @c config.copies.  The futures keep their contract: they settle
   * when the destination is usable.  What stays on the reactors' own queues and staging: reads
   * that fill cache chunks, slices with scattered device parts, the synchronous @ref host_read,
   * writes and flushes.
   *
   * Each host RX context gets its own reader and takes its floor of staging now
   * (@c managed_reader_config::floor_windows); device RX contexts (cuFile lanes) are not used.
   * A read goes to the context of the destination's GPU, else of the hinted NUMA node, else to
   * the next in turn; @c io_priority::low reads run behind every other read of their context.
   *
   * Lifetime: the context must be owned by a @c std::shared_ptr.  @ref pre_destroy (hence the
   * destructor of every backend) disables the path.  Do not race this call or
   * @ref disable_managed_execution with reads, as for @ref initialize_cache.
   *
   * @throws std::invalid_argument for an incomplete config; a @c std::system_error of
   *         @c io_exec_errc::not_supported when the backend has no RX context that reads into
   *         host memory; whatever taking the staging floor throws.  Nothing changes then.
   */
  void enable_managed_execution(managed_execution_config config);

  /// Back to the reactors' own queues and staging.  Managed reads in flight drain; ones still
  /// waiting for staging fail with @c io_exec_errc::shutdown.  Idempotent.
  void disable_managed_execution() noexcept;

  [[nodiscard]] bool managed_execution_enabled() const noexcept { return _managed != nullptr; }

  /// Build the prefetching cache.  One-shot — calling twice is a no-op
  /// after the first successful build.  The cache holds a raw
  /// back-pointer to this ioctx and stays alive until @ref
  /// shutdown_cache is called (or this ioctx is destroyed).  The cache
  /// builds and owns its @c buffer_pool from @p reservation_manager's
  /// HOST-tier memory spaces; @p buffer_pool_slabs sizes that pool.
  ///
  /// The cache constructs itself in an "armed" or "unarmed" state
  /// depending on @c supports_vector_host_read(); the ioctx is unaware
  /// of that distinction — it simply forwards lookups through @c cache().
  void initialize_cache(
    cucascade::memory::memory_reservation_manager& reservation_manager,
    io::cache::config const& cache_config,
    std::shared_ptr<const cucascade::memory::topology_index> topology_index) noexcept;

  /// Tear down the cache (drains background workers and any in-flight
  /// IO via @c admission_control).  Idempotent.  The owner (scan
  /// manager) calls this BEFORE releasing the @c buffer_pool the cache
  /// was constructed with — otherwise workers may issue final IO
  /// against a destroyed pool.
  ///
  /// It also waits for every asynchronous write still in flight on this ioctx:
  /// each holds a pending cache invalidation (see the write API) that must run
  /// before the cache goes.  A write gated on a busy caller stream therefore
  /// delays this call until the stream reaches it, and calling it from a
  /// continuation running on one of this ioctx's reactor threads can deadlock
  /// on writes that reactor still has to finish.  The same holds for
  /// @ref pre_destroy.
  void shutdown_cache() noexcept;

  /// Every concrete derived class MUST call this as the very first
  /// statement in its destructor.  It drains the cache (so its workers
  /// stop issuing IO) while the derived object's reactors / handles
  /// are still alive.  Without this, the cache's defensive shutdown
  /// in @c ~ioctx would run AFTER the derived part of the
  /// object has been destroyed, and worker callbacks would reach
  /// already-destroyed reactors.
  ///
  /// Idempotent — calling @c shutdown_cache directly before this is
  /// fine.  Cheap when no cache was ever initialised.
  void pre_destroy() noexcept
  {
    shutdown_cache();
    disable_managed_execution();
  }

  [[nodiscard]] cache::fs_cache* cache() noexcept { return _cache.get(); }

  /// True iff @c host_read / @c device_read should consult the cache
  /// before falling through to the backend.  Computed live so it tracks
  /// @ref initialize_cache / @ref shutdown_cache transitions.
  [[nodiscard]] inline bool uses_fs_cache() const noexcept { return can_use_fs_cache() && _cache; }

  /// Per-file metadata cache that lives independently of the prefetching
  /// cache.  Always available — callers that have parsed file metadata
  /// (e.g. a parquet footer) park it here so a later scan of the same
  /// path can skip the parse without depending on whether the
  /// prefetching machinery has been wired up.
  [[nodiscard]] cache::metadata_store& metadata_store() noexcept { return *_metadata_store; }
  [[nodiscard]] cache::metadata_store const& metadata_store() const noexcept
  {
    return *_metadata_store;
  }

  // -- Physical range alignment ------------------------------------------------

  /// Align each input range's ends outward to the backend's I/O alignment and
  /// coalesce overlapping/adjacent results into a minimal set of aligned,
  /// non-overlapping ranges (sorted by offset).  @p alignment is a lower bound:
  /// when unset, or smaller than the backend's optimal alignment, the backend
  /// uses its own alignment instead.  Input ranges with a negative offset or a
  /// non-positive size are dropped, and no result ends past INT64_MAX (an end
  /// clamped there may be unaligned).
  [[nodiscard]] virtual std::vector<byte_range> align_and_coalesce(
    std::span<const byte_range> ranges,
    std::optional<size_t> alignment = std::nullopt) const noexcept = 0;

  // -- Cache-aware reads --------------------------------------------------------
  //
  // The read entry points callers should use: when the prefetching cache is
  // armed they serve (and account) the read through it, otherwise they fall
  // through to the backend primitives (*_io below).  @p handle is the scan's
  // cache_handle (from a prior fadvise/insert), passed as a raw pointer
  // so the cache can consume/observe it; it may be null when the caller made
  // no prefetch reservation.  All async variants return @c exec::semi_future.
  //
  // @p priority picks the reactor queue tier (see @ref io_priority).  Left at
  // @c automatic, every read goes high (demand); only an explicit @c low
  // goes low.  A backend without tiered queues ignores it.

  /// Host reads use @p hint for queue priority and NUMA locality.
  size_t host_read(const io_object& obj,
                   size_t offset,
                   size_t size,
                   uint8_t* dst,
                   cache::cache_handle* handle = nullptr,
                   io_req_hint hint            = {});

  size_t host_read(const io_object& obj,
                   size_t offset,
                   size_t size,
                   uint8_t* dst,
                   cache::cache_handle* handle,
                   io_priority priority)
  {
    return host_read(obj, offset, size, dst, handle, io_req_hint{.priority = priority});
  }

  [[nodiscard]] exec::semi_future<size_t> host_read_async(const io_object& obj,
                                                          size_t offset,
                                                          size_t size,
                                                          uint8_t* dst,
                                                          cache::cache_handle* handle = nullptr,
                                                          io_req_hint hint            = {});

  [[nodiscard]] exec::semi_future<size_t> host_read_async(const io_object& obj,
                                                          size_t offset,
                                                          size_t size,
                                                          uint8_t* dst,
                                                          cache::cache_handle* handle,
                                                          io_priority priority)
  {
    return host_read_async(obj, offset, size, dst, handle, io_req_hint{.priority = priority});
  }

  [[nodiscard]] exec::semi_future<size_t> device_read_async(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    ::cuda::stream_ref stream,
    cache::cache_handle* handle = nullptr,
    io_priority priority        = io_priority::automatic);

  // -- Writes -------------------------------------------------------------------
  //
  // The write entry points callers should use.  They validate, drop everything
  // the prefetching cache and the metadata store hold for the object's path
  // (again once the write settled, before the future resolves, so a prefetch
  // that raced the write is dropped too), and forward to the backend hooks
  // below.
  //
  // Invalidation scope:
  //  - It covers THIS ioctx's cache and metadata store only.  Another ioctx
  //    caching the same path stays stale: read written files through the
  //    writing ioctx (or one without a cache).
  //  - It matches the path string as given (@c object_path()); no
  //    normalisation, so "/a//b", "/a/./b" or a symlink to it are other paths.
  //  - A reader holding a cache handle taken before the write keeps its view
  //    of the old bytes; readers that start afterwards see the new ones.
  //  - It reads the cache pointer unsynchronised, like the read wrappers: do
  //    not race writes with initialize_cache() / shutdown_cache().
  //
  // Semantics shared by every form:
  //  - @p obj must come from @ref open_io_object_for_write (otherwise
  //    @c std::errc::bad_file_descriptor); a backend without writes reports
  //    @c not_implemented_error (a @c std::system_error with
  //    @c std::errc::not_supported).
  //  - Writes are never clamped: one at or past EOF extends the file (a gap
  //    reads back as zeros) and @c obj.size() grows to cover every completed
  //    write before its future resolves.  A new io_object opened afterwards,
  //    through any backend, sees the bytes; @ref flush is for durability only.
  //  - Any alignment is accepted.  4 KiB-aligned offsets and sizes let the
  //    backend bypass the page cache entirely (O_DIRECT); unaligned heads and
  //    tails go through it.
  //  - A future resolves with the total bytes requested once every byte was
  //    written.  On error it fails with the first error, but only after every
  //    operation of the request has stopped touching the source and the file;
  //    bytes already written stay written.
  //  - SOURCE LIFETIME: a source buffer must stay valid and unmodified until
  //    the future resolves.  A device source is copied on @p stream when the
  //    backend starts the write, so the write observes all work enqueued on
  //    @p stream before the call (and possibly work enqueued after it); in
  //    particular do not release the source with a stream-ordered free before
  //    the future resolved.  No buffer registration is required.
  //  - Concurrent writes to disjoint ranges are safe, also when they share a
  //    block or page.  Overlapping writes in flight together, or reads of a
  //    range being written, give unspecified bytes; the segments of one vector
  //    call must not overlap (@c std::invalid_argument).
  //  - @p priority picks the reactor queue tier as for reads (@c automatic ->
  //    high).  Asynchronous forms never throw: every error, including invalid
  //    arguments, arrives through the future.
  //  - Zero-size writes return 0 without I/O; zero-size segments are dropped.

  /// Synchronously write @p size bytes of host memory @p src at @p offset on
  /// the calling thread.  @return @p size.  @throws on any error.
  std::size_t host_write(const io_object& obj,
                         std::size_t offset,
                         std::size_t size,
                         const std::uint8_t* src);

  [[nodiscard]] exec::semi_future<std::size_t> host_write_async(
    const io_object& obj,
    std::size_t offset,
    std::size_t size,
    const std::uint8_t* src,
    io_priority priority = io_priority::automatic) noexcept;

  /// Write @p size bytes of device memory @p src (stream-ordered on @p stream,
  /// see SOURCE LIFETIME above) at @p offset. A null @p stream is the legacy
  /// default stream.
  [[nodiscard]] exec::semi_future<std::size_t> device_write_async(
    const io_object& obj,
    std::size_t offset,
    std::size_t size,
    const std::uint8_t* src,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Vectored host write: every segment's @c src is host memory.
  [[nodiscard]] exec::semi_future<std::size_t> host_writev_async(
    const io_object& obj,
    std::span<const write_slice> slices,
    io_priority priority = io_priority::automatic) noexcept;

  /// Vectored device write: every segment's @c src is device memory, read in
  /// stream order on @p stream. A null @p stream is the legacy default stream.
  [[nodiscard]] exec::semi_future<std::size_t> device_writev_async(
    const io_object& obj,
    std::span<const write_slice> slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Host and device segments in one request (one future); the device
  /// segments are read in stream order on @p stream.  No segment may overlap
  /// another, host or device. A null @p stream is the legacy default stream.
  [[nodiscard]] exec::semi_future<std::size_t> mixed_writev_async(
    const io_object& obj,
    std::span<const write_slice> host_slices,
    std::span<const write_slice> device_slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// Make every write whose future resolved before this call durable
  /// (@c fdatasync for local files), on the calling thread.  Writes still in
  /// flight are not covered.  @throws on any error.
  void flush(const io_object& obj);

  /// Asynchronous @ref flush, executed by a reactor.
  [[nodiscard]] exec::semi_future<void> flush_async(
    const io_object& obj, io_priority priority = io_priority::automatic) noexcept;

  // -- Removal -----------------------------------------------------------------
  //
  // Delete the object @p path names (a leading @c file: scheme is stripped, as
  // for @ref open_io_object).  Removing an object that does not exist succeeds:
  // the post-condition "no such object" holds either way.  The path is
  // invalidated in this ioctx's cache and metadata store before the request is
  // issued and again once it settled, before the caller sees the outcome, as
  // for a write.
  //
  // Backends that do not implement it (the local-file backends today: DISK
  // spaces remove their files with std::filesystem) report
  // @c not_implemented_error (a @c std::system_error with
  // @c std::errc::not_supported).
  //
  // The returned future may be dropped: the request keeps running and settles
  // on its own (the future's state is shared with the backend's promise).  It
  // still belongs to this ioctx, though: destroying the ioctx (or shutting it
  // down) cancels a removal that has not completed yet, so a caller that
  // releases the last reference to the ioctx should wait for the future first.

  /// Remove @p path asynchronously.  Never throws: every error, including an
  /// unsupported backend, arrives through the future.
  [[nodiscard]] exec::semi_future<void> remove_io_object_async(
    std::string path, io_priority priority = io_priority::automatic) noexcept;

  /// Remove @p path and wait.  @throws on any error (see above).
  void remove_io_object(std::string const& path);

  // -- Backend primitives (cache-unaware) ----------------------------------------

  virtual size_t host_read_io(const io_object& obj, size_t offset, size_t size, uint8_t* dst) = 0;

  /// Locality-aware synchronous read. Backends without placement can ignore the hint.
  virtual size_t host_read_io(
    const io_object& obj, size_t offset, size_t size, uint8_t* dst, io_req_hint /*hint*/)
  {
    return host_read_io(obj, offset, size, dst);
  }

  virtual exec::semi_future<size_t> host_read_async_io(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    io_priority priority = io_priority::automatic) noexcept;

  /// Submit a scalar host read with an explicit scheduling hint.
  exec::semi_future<size_t> host_read_async_io(
    const io_object& obj, size_t offset, size_t size, uint8_t* dst, io_req_hint hint) noexcept;

  virtual exec::semi_future<size_t> device_read_async_io(
    const io_object& obj,
    size_t offset,
    size_t size,
    uint8_t* dst,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  virtual exec::semi_future<size_t> host_readv_async_io(
    const io_object& obj,
    std::span<const slice> slices,
    io_priority priority = io_priority::automatic) noexcept;

  /// Per-range NUMA overrides take precedence over the request's default.
  exec::semi_future<size_t> host_readv_async_io(const io_object& obj,
                                                std::span<const slice> slices,
                                                io_req_hint hint) noexcept;

  /// Read every slice of @p slices into its device destination, ordered after
  /// the work queued on @p stream before the call. A null @p stream is the
  /// legacy default stream. The future resolves to the
  /// total bytes read: each slice is clamped to EOF, the size recorded on @p obj
  /// (a slice starting past it reads 0 bytes), and every clamped byte is
  /// delivered -- a file that shrank below that size after the open fails the
  /// read instead of resolving with bytes that were never written to the
  /// destination (the uring and cuFile backends fail it with a @c std::system_error
  /// of @c std::errc::io_error; another backend may report its own exception type).
  /// It settles only once every
  /// slice has stopped touching its destination -- a failed or cancelled slice
  /// does not settle the future while a sibling is still writing.  On success
  /// the bytes are in place: no further synchronization of @p stream is needed
  /// to finish the read (ordering later consumer work is the caller's
  /// business).  The destinations must stay valid until the future settles.
  virtual exec::semi_future<size_t> device_readv_async_io(
    const io_object& obj,
    std::span<const slice> slices,
    ::cuda::stream_ref stream,
    io_priority priority = io_priority::automatic) noexcept;

  /// The sole asynchronous backend hook. All scalar/vector host/device APIs
  /// construct prepared slices and forward here; reactors perform physical
  /// chunking only after queue and slot pressure are known.
  virtual exec::semi_future<size_t> mixed_readv_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept = 0;

  /// Where every asynchronous read ends up: the managed execution path when it is enabled and
  /// serves the request (@ref enable_managed_execution), @ref mixed_readv_async_io otherwise.
  exec::semi_future<size_t> host_device_readv_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept;

  /// Backend hook behind @ref host_write.  The default throws
  /// @c not_implemented_error (@c std::errc::not_supported).
  virtual std::size_t host_write_io(const io_object& obj,
                                    std::size_t offset,
                                    std::size_t size,
                                    const std::uint8_t* src);

  /// The sole asynchronous backend write hook: every asynchronous write form
  /// builds write slices (@c make_host_write_slice / @c make_device_write_slice)
  /// and forwards here.  An implementation validates them with
  /// @c validate_write_slices.  The default resolves with
  /// @c not_implemented_error.  Contract: the returned future must resolve
  /// before this ioctx is destroyed (the front end's completion pass touches
  /// its metadata store) -- reactor-backed contexts join their reactors in
  /// their destructor, eager ones resolve before returning.
  virtual exec::semi_future<std::size_t> mixed_writev_async_io(
    const io_object& obj, std::vector<prepared_io_slice>&& slices) noexcept;

  /// Backend hook behind @ref flush.  The default throws
  /// @c not_implemented_error (@c std::errc::not_supported).
  virtual void flush_io(const io_object& obj);

  /// Backend hook behind @ref flush_async.  The default resolves with
  /// @c not_implemented_error.
  virtual exec::semi_future<void> flush_async_io(const io_object& obj,
                                                 io_priority priority) noexcept;

  /// Backend hook behind @ref remove_io_object_async (scheme already stripped,
  /// priority resolved).  The default resolves with @c not_implemented_error.
  /// Same completion contract as @ref mixed_writev_async_io: the future must
  /// resolve before this ioctx is destroyed.
  virtual exec::semi_future<void> remove_io_object_async_io(std::string path,
                                                            io_priority priority) noexcept;

  bool can_use_fs_cache() const noexcept
  {
    return supports_vector_host_read() || supports_host_to_device_read();
  }

 protected:
  /// Backend hook: open native handles / resolve metadata for @p path and
  /// return a populated io_object.  Invoked by @c open_datasource; not part of
  /// the public surface (callers receive a ready @c datasource).  Throws
  /// on unsupported / unreachable paths.
  virtual std::shared_ptr<io_object> create_io_object(std::string path) = 0;

  /// Hinted variant.  The base implementation ignores @p hint and delegates to
  /// the required @c create_io_object(path); a backend that can act on the hint
  /// (e.g. rest_ioctx's suffix-range footer probe) overrides this.  Kept a
  /// distinct virtual — not a defaulted argument on the pure virtual above — so
  /// the hint dispatches on the dynamic type instead of binding statically.
  virtual std::shared_ptr<io_object> create_io_object(std::string path, open_hint hint);

  /// Known-size variant.  The base implementation ignores @p known_size and
  /// delegates to the required @c create_io_object(path); a backend whose size
  /// discovery would otherwise cost a round-trip overrides this to build the
  /// io_object without one.  Same distinct-virtual rationale as the hint
  /// variant above.
  virtual std::shared_ptr<io_object> create_io_object(std::string path, std::uint64_t known_size);

  /// Backend hook behind @ref open_io_object_for_write (scheme already
  /// stripped).  The default throws @c not_implemented_error
  /// (@c std::errc::not_supported).
  virtual std::shared_ptr<io_object> create_io_object_for_write(std::string path,
                                                                write_open_options options);

  /// Owned by this ioctx.  Built by @ref initialize_cache, destroyed
  /// by @ref shutdown_cache (or the ioctx destructor as a safety net,
  /// though callers are expected to drive the lifecycle explicitly so
  /// reactors stay alive while workers drain).
  std::unique_ptr<cache::fs_cache> _cache;

  /// Independent of the prefetching machinery — exposed via @c metadata_store().  Shared with
  /// the completions of asynchronous writes, which can outlive the ioctx (see
  /// @c ~templated_ioctx).
  std::shared_ptr<cache::metadata_store> _metadata_store{std::make_shared<cache::metadata_store>()};

  /// Drop what the prefetching cache (when attached) and the metadata store
  /// hold for @p object_path.  The write front ends call it around every
  /// write; a backend whose written bytes become visible later (an object
  /// store's commit) calls it again at that point.
  void invalidate_cached(std::string_view object_path) noexcept;

 private:
  /// Set while the managed execution path is enabled.
  std::shared_ptr<detail::managed_execution> _managed;

  exec::semi_future<size_t> submit_host_readv(const io_object& obj,
                                              std::span<const slice> slices,
                                              io_req_hint hint) noexcept;

  /// Shared body of the asynchronous write forms: validate, build the write
  /// slices, invalidate the object's path, dispatch to @ref mixed_writev_async_io
  /// and invalidate again once the write settled.
  exec::semi_future<std::size_t> submit_write(const io_object& obj,
                                              std::span<const write_slice> host_slices,
                                              std::span<const write_slice> device_slices,
                                              ::cuda::stream_ref stream,
                                              io_priority priority) noexcept;

  /// Stamp a freshly opened object with its path's metadata epoch.
  std::shared_ptr<io_object> stamped(std::shared_ptr<io_object> object) noexcept
  {
    if (object != nullptr) _metadata_store->stamp(*object);
    return object;
  }
};

}  // namespace cucascade::io
