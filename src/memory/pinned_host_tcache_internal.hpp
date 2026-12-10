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

#pragma once

/**
 * @file
 * Internals of pinned_host_tcache_resource.
 *
 * Ownership and concurrency, field by field, is documented on each struct.
 * "Owner" below means the one thread that currently uses a heap: the thread it
 * is attached to, the thread holding instance::_shared_mutex for the shared
 * heap, or a thread that unlinked an orphaned heap from the instance list under
 * instance::_mutex. Everything an owner writes without an atomic is handed to
 * the next owner through that mutex (or through thread exit, which takes it).
 *
 * Block lifecycle (I1: blocks are never read or written; I4: only clean blocks
 * are shared):
 *
 *   span free bits  --refill-->  clean bin  --allocate*-->  user
 *   user --deallocate_sync--> clean bin --overflow--> span (owner bit or remote bit)
 *   user --deallocate(S)--> stream bin of S (active set)
 *        active set --rebind--> parked set --rebind back--> active set
 *        active set --seal (event on S)--> limbo batch --event done--> clean bin / span
 *        parked / limbo / thread exit --> orphan list --event done or device sync--> clean
 */

#include <cucascade/memory/detail/pinned_host_tcache_size_classes.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace cucascade {
namespace memory {
namespace detail {
namespace tcache {

struct heap;
class instance;

/// Size class value of a span not assigned to any class.
inline constexpr std::uint8_t no_class = 0xFF;
/// Bitmap words per span (1024 blocks of 64 B at most).
inline constexpr unsigned span_words = static_cast<unsigned>(span_size / min_block_size / 64);

/// The stream value of an unbound heap; never a valid handle.
[[nodiscard]] inline cudaStream_t unbound_stream() noexcept
{
  return reinterpret_cast<cudaStream_t>(~std::uintptr_t{0});  // NOLINT(performance-no-int-to-ptr)
}

/// Whether @p stream names a different stream in every thread, so that its
/// handle value says nothing across threads. `cudaStreamPerThread` always; the
/// default handle 0 only if this library itself is compiled with per-thread
/// default-stream semantics (then 0 is each thread's own default stream; with
/// the legacy semantics it is the process-wide legacy stream).
[[nodiscard]] inline bool is_per_thread_handle(cudaStream_t stream) noexcept
{
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
  if (stream == nullptr) { return true; }
#endif
  return stream == cudaStreamPerThread;
}

/// A process-unique id of the calling thread (never reused, unlike thread
/// pointers); assigned on first use. Slow paths only.
[[nodiscard]] std::uint64_t current_thread_serial() noexcept;

/// A counter written by one thread at a time and read by any (stats).
/// Relaxed load + store, so no atomic read-modify-write on the writer's side.
template <typename T>
class single_writer_counter {
 public:
  void add(T delta) noexcept
  {
    _value.store(static_cast<T>(_value.load(std::memory_order_relaxed) + delta),
                 std::memory_order_relaxed);
  }
  void sub(T delta) noexcept
  {
    _value.store(static_cast<T>(_value.load(std::memory_order_relaxed) - delta),
                 std::memory_order_relaxed);
  }
  [[nodiscard]] T get() const noexcept { return _value.load(std::memory_order_relaxed); }

 private:
  std::atomic<T> _value{0};
};
using counter        = single_writer_counter<std::uint64_t>;
using signed_counter = single_writer_counter<std::int64_t>;

/**
 * @brief A fixed-capacity LIFO array of block pointers of one size class.
 *
 * `count` is written only by the owner of the structure holding the bin, with
 * relaxed stores; other threads read it relaxed for statistics only. `slots`
 * is owner-only. `cap` is immutable.
 */
struct bin {
  std::atomic<std::uint32_t> count{0};
  std::uint32_t cap{0};
  void** slots{nullptr};

  [[nodiscard]] std::uint32_t size() const noexcept
  {
    return count.load(std::memory_order_relaxed);
  }
  void set_size(std::uint32_t n) noexcept { count.store(n, std::memory_order_relaxed); }
};

/**
 * @brief Blocks of every class, all freed on one stream or all covered by one event.
 *
 * The unit that moves, in O(1), between a heap's active stream bins, its parked
 * table, its limbo FIFO, the instance orphan list and the spare lists. Sets are
 * allocated by the instance, live until it is destroyed (instance::_all_sets),
 * and have exactly one holder at a time; the holder (a heap owner, or a thread
 * holding instance::_mutex for the instance lists) is the only writer of every
 * field. `bins[c].count` is also read relaxed by stats.
 */
struct block_set {
  block_set* next{nullptr};
  cudaStream_t stream{unbound_stream()};  ///< Compared only, never passed to CUDA later
  int device{-1};                         ///< Device of @ref stream when last looked up
  bool needs_device_sync{false};          ///< Clean only after a device synchronize
  bool sync_counted{false};               ///< Counted in instance::_orphan_sync_bytes
  bool small{false};                      ///< One slot per class (single-free event batches)
  /// Orphaned without an event and keyed by a handle that names one stream in
  /// every thread: a later call on that stream may record its event
  /// (instance::adopt_tagged_orphans). Guarded by instance::_mutex while orphaned.
  bool tagged{false};
  /// For a per-thread handle (is_per_thread_handle): the serial of the thread
  /// whose stream it is; only that thread may adopt it. 0 for other handles.
  std::uint64_t tag_thread{0};
  cudaEvent_t event{nullptr};  ///< Recorded after the last free (limbo)
  int event_device{-1};
  std::uint64_t lru{0};
  std::size_t bytes{0};  ///< Sum of the block sizes held
  std::array<bin, num_classes> bins{};
  std::unique_ptr<void*[]> storage;
};

/// Where a span is; owner-only (or instance::_mutex for instance_cached).
enum class span_state : std::uint8_t { unassigned, partial, full, heap_cached, instance_cached };

/**
 * @brief Out-of-band metadata of one 64 KiB span.
 *
 * Fields above `remote_bits` belong to the span's owner heap. `base` and the
 * class fields change only while no block of the span is outside it, so a
 * non-owner that frees a block (and therefore received it through a chain of
 * synchronized hand-offs) reads them race-free.
 *
 * Remote-free protocol (non-owners; wait-free except the push CAS):
 *   1. `remote_bits[w].fetch_or(mask, release)`
 *   2. `if (pending.fetch_add(n, acq_rel) == 0)` push the span on
 *      `owner->remote_head` (CAS, release). Only the 0 -> n transition pushes,
 *      and only the owner lowers `pending`, after popping the span, so a span
 *      is on the stack at most once.
 * Owner drain (after `remote_head.exchange(nullptr, acquire)`):
 *   read `remote_next`; loop { n = pending.load(acquire); merge every
 *   `remote_bits[w].exchange(0, acquire)` into `free_bits` (merged += bits);
 *   acked += n; until `pending.fetch_sub(n, acq_rel) == n` }.
 * A remote that set its bit but has not yet incremented `pending` makes
 * `remote_merged > remote_acked` once its bit was merged; it will push the span
 * again. A span is retired (reused for another class or heap) only when every
 * block is merged free AND `remote_merged == remote_acked`, i.e. no remote is
 * between steps 1 and 2 and none can start (every block is free).
 */
struct span_meta {
  std::byte* base{nullptr};
  heap* owner{nullptr};
  span_meta* prev{nullptr};  ///< Owner's partial list / caches
  span_meta* next{nullptr};
  std::uint32_t block_size{0};
  std::uint16_t block_count{0};
  std::uint8_t size_class{no_class};
  span_state state{span_state::unassigned};
  std::uint32_t free_count{0};  ///< Set bits in free_bits
  std::uint64_t remote_merged{0};
  std::uint64_t remote_acked{0};
  std::array<std::uint64_t, span_words> free_bits{};

  alignas(64) std::array<std::atomic<std::uint64_t>, span_words> remote_bits{};
  std::atomic<std::uint64_t> pending{0};
  span_meta* remote_next{nullptr};  ///< Written by the one pusher, read by the owner
};

/// A superblock from the pool and the metadata of its spans.
struct superblock {
  void* ptr{nullptr};
  std::size_t bytes{0};
  std::uint32_t span_count{0};
  std::unique_ptr<span_meta[]> spans;
};

/**
 * @brief Process-wide map from a span-aligned address to its metadata (I6).
 *
 * Two-level radix over bits [47:16]: a static first level of 64 Ki pointers to
 * lazily mmap'ed leaves of 64 Ki entries. Lookups are lock-free (acquire
 * loads); entries are written on the growth path and by instance destruction.
 * Leaves are never freed.
 */
class page_map {
 public:
  /// The span containing @p ptr, or nullptr if no live superblock covers it.
  [[nodiscard]] static span_meta* lookup(void const* ptr) noexcept;
  /// Map every span of @p sb. @throws std::bad_alloc (leaf mmap) or rmm::bad_alloc (address >=
  /// 2^48)
  static void insert(superblock const& sb);
  static void erase(superblock const& sb) noexcept;
};

/// Shared between an instance and the threads whose heaps it may outlive.
///
/// Phases (guarded by mutex): alive (threads hand their caches back at exit);
/// quiesced (`alive == false`, `inst != nullptr`: an exiting thread only
/// unmarks its heap, which the destructor deletes); destroyed
/// (`inst == nullptr`: an exiting thread deletes its heap itself).
struct control_block {
  std::mutex mutex;         ///< Serializes thread exit against teardown
  bool alive{true};         ///< Guarded by mutex
  instance* inst{nullptr};  ///< Guarded by mutex; nullptr once destroyed
  std::atomic<std::uint32_t> refs{1};

  void acquire() noexcept { refs.fetch_add(1, std::memory_order_relaxed); }
  void release() noexcept
  {
    if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) { delete this; }
  }
};

/// Cached device of a stream handle (compared, never dereferenced).
struct stream_device {
  cudaStream_t stream{unbound_stream()};
  int device{-1};
  std::uint64_t lru{0};
};

/// Slow-path counters of a heap (single writer).
struct heap_counters {
  counter refills;
  counter flushes;
  counter rebinds;
  counter seals;
  counter event_queries;
  counter blocking_syncs;
  counter driver_calls;
  counter remote_frees;
  counter orphaned_sets;
  counter quarantined_blocks;
  counter evictions;
  counter orphans_sealed_by_stream;
  counter allocate_slow_paths;
  counter shared_heap_frees;
  counter blocking_reclaims;
  counter events_created;
  counter events_destroyed;
  counter event_pool_misses;
};

/**
 * @brief One thread's cache of one instance.
 *
 * All plain fields are owner-only. Atomics: `owner_thread` (written on
 * attach/detach, read relaxed by cached-heap callers on any thread), `active`
 * and bin counts (owner writes relaxed, stats read), `remote_head` (MPSC
 * stack, see span_meta), counters (single writer, stats read).
 */
struct heap {
  // --- hot -------------------------------------------------------------
  instance* inst{nullptr};
  std::uint64_t inst_id{0};
  std::atomic<std::uintptr_t> owner_thread{0};  ///< Thread pointer of the attached thread
  cudaStream_t bound{unbound_stream()};  ///< Stream of `active`; unbound => active may be null
  /// Last stream an allocation on a switch found no parked blocks for: further
  /// allocations on it skip the switch slow path until the next rebind.
  cudaStream_t alloc_miss{unbound_stream()};
  std::atomic<block_set*> active{nullptr};
  std::array<bin, num_classes> clean{};

  // --- cold, owner-only -------------------------------------------------------
  std::array<span_meta*, num_classes> partial{};  ///< Spans with free blocks, per class
  std::unique_ptr<span_meta*[]> span_cache;       ///< Fully free spans
  std::uint32_t span_cache_cap{0};
  std::atomic<std::uint32_t> span_cache_count{0};  ///< Owner writes relaxed; stats reads

  std::unique_ptr<block_set*[]> parked;
  std::uint32_t parked_count{0};
  std::size_t parked_bytes{0};

  block_set* limbo_head{nullptr};
  block_set* limbo_tail{nullptr};
  std::uint32_t limbo_count{0};
  std::size_t limbo_bytes{0};

  block_set* spare{nullptr};
  std::uint32_t owned_sets{0};  ///< active + parked + limbo + spare

  std::unique_ptr<stream_device[]> devices;
  std::uint32_t device_cache_cap{0};
  std::uint64_t lru_clock{0};
  /// Idle events per device: the heap's event pool. Reserved for the heap's
  /// quota (set_budget) at creation, filled when the heap first sees the
  /// device; the seal path only pops from it.
  std::vector<std::vector<cudaEvent_t>> events;
  std::vector<std::uint8_t> event_pool_ready;  ///< Per device: filled once
  std::vector<std::uint32_t> event_deficit;    ///< Per device: events lost to orphaned sets
  std::uint32_t event_deficit_total{0};

  std::unique_ptr<void*[]> clean_storage;
  bool is_shared{false};
  bool batches_only{false};  ///< Never binds a stream: every stream free is its own event batch

  // --- lifetime: attach state is written under instance::_mutex (attach) or
  // control_block::mutex + instance::_mutex (thread exit); tls_next is the
  // attached thread's.
  bool attached{false};
  /// Set (release) by the destructor of the instance for a heap still attached
  /// to a live thread; that thread then deletes the heap (acquire) at its next
  /// lookup miss instead of keeping it until it exits.
  std::atomic<bool> dead{false};
  heap* tls_next{nullptr};
  heap* list_next{nullptr};  ///< Instance orphan / spare heap lists (instance::_mutex)
  control_block* cb{nullptr};

  // --- remote frees ---------------------------------------------------------
  alignas(64) std::atomic<span_meta*> remote_head{nullptr};

  // --- statistics (single writer) -------------------------------------------
  alignas(64) std::array<signed_counter, num_classes> span_out{};  ///< Taken - returned
  std::array<counter, num_classes> parked_blocks{};
  std::array<counter, num_classes> limbo_blocks{};
  /// Spans assigned to each class and the free (merged) blocks in them; written
  /// by whoever owns the heap (its thread, or a thread holding it unlinked).
  std::array<counter, num_classes> assigned_spans{};
  std::array<signed_counter, num_classes> span_free_blocks{};
  heap_counters stats{};
};

/// Validates @p config. @throws std::invalid_argument
[[nodiscard]] pinned_host_tcache_config validate_config(pinned_host_tcache_config config);

/**
 * @brief State behind a pinned_host_tcache_resource.
 */
class instance {
 public:
  instance(std::uint64_t id, cudaMemPool_t pool, pinned_host_tcache_config const& config);
  ~instance();

  instance(instance const&)            = delete;
  instance& operator=(instance const&) = delete;

  // ---- heaps
  /// The calling thread's heap after the TLS cache missed: attached, adopted,
  /// a spare, or (may_allocate) a new one. nullptr if none is available without
  /// allocating, or the thread is exiting.
  heap* acquire_heap(bool may_allocate);
  /// The calling thread's attached heap, if any. Never allocates.
  [[nodiscard]] heap* find_heap() const noexcept;
  /// Thread-exit path: no CUDA call, no allocation. Caller holds cb->mutex.
  void detach_at_thread_exit(heap& h) noexcept;

  // ---- small path
  void* allocate_small(heap* h, unsigned c, cudaStream_t stream, bool sync);
  void deallocate_small(heap* h, void* ptr, unsigned c, cudaStream_t stream, bool sync) noexcept;

  void trim();
  [[nodiscard]] pinned_host_tcache_stats stats() const;
  [[nodiscard]] pinned_host_tcache_config const& config() const noexcept { return _config; }

  std::uint64_t const id;
  control_block* const cb;
  /// Large-path bytes allocated minus freed through this instance (another
  /// instance may free them, so one instance's value can go negative).
  std::atomic<std::int64_t> large_live_bytes{0};

 private:
  // heaps
  std::unique_ptr<heap> create_heap(bool shared);
  void attach(heap& h) noexcept;
  void* allocate_on(heap& h, unsigned c, cudaStream_t stream, bool sync);
  void deallocate_on(heap& h, void* ptr, unsigned c, cudaStream_t stream, bool sync) noexcept;

  // clean bins and spans
  void push_clean(heap& h, unsigned c, void* ptr) noexcept;
  void flush_clean_half(heap& h, unsigned c) noexcept;
  void return_to_spans(heap& h, unsigned c, void* const* ptrs, std::uint32_t n) noexcept;
  void local_free(heap& h, span_meta& s, std::uint32_t index) noexcept;
  void link_partial(heap& h, span_meta& s) noexcept;
  void unlink_partial(heap& h, span_meta& s) noexcept;
  void maybe_retire(heap& h, span_meta& s) noexcept;
  void push_heap_span(heap& h, span_meta& s) noexcept;
  void release_heap_spans(heap& h, std::uint32_t keep) noexcept;
  void drain_remote(heap& h) noexcept;
  static void remote_push(span_meta& s) noexcept;

  // refill and growth
  void refill(heap& h, unsigned c);
  void maybe_threshold_reclaim(heap& h) noexcept;
  void take_from_partial(heap& owner, unsigned c, bin& dest, std::uint32_t want) noexcept;
  span_meta* take_cached_span(heap& h) noexcept;
  span_meta* take_instance_span(heap& h) noexcept;
  void assign_span(heap& h, span_meta& s, unsigned c) noexcept;
  span_meta* grow(heap& h, bool allow_blocking);
  void add_superblock(heap& h);
  /// Drains the remote frees of orphaned heaps and (try-lock) the shared heap,
  /// moves their free spans to the instance, and gives @p want blocks of class
  /// @p c from their partial spans to @p thief (nullptr: none).
  void drain_orphan_heaps(heap* thief, unsigned c, std::uint32_t want) noexcept;
  void return_direct(void* ptr, unsigned c) noexcept;

  // block sets, streams and events
  block_set* new_set(bool small);
  [[nodiscard]] std::uint32_t set_budget(heap const& h) const noexcept
  {
    return h.batches_only ? _small_set_budget : _set_budget;
  }
  // Instance spare-set lists (caller holds _mutex).
  block_set* pop_spare_locked(bool small) noexcept;
  void push_spare_locked(block_set* set) noexcept;
  [[nodiscard]] std::uint64_t live_bytes_unlocked() const noexcept;
  void top_up_sets(heap& h);
  block_set* take_spare_set(heap& h) noexcept;
  void give_spare_set(heap& h, block_set* set) noexcept;
  void release_clean_set(heap& h, block_set* set) noexcept;
  void quarantine_set(heap& h, block_set* set) noexcept;
  /// Hands @p set to the orphan list; with @p replace (not at thread exit) the
  /// heap takes an instance spare set in the same lock, so evictions do not
  /// drain its sets.
  void orphan_set(heap& h, block_set* set, bool replace) noexcept;
  /// Records an event on @p stream (from the heap's spare pooled events) for up
  /// to a few event-less orphans tagged with @p stream (I2(b) under the I3b
  /// obligation). One relaxed load when there are none.
  void adopt_tagged_orphans(heap& h, cudaStream_t stream, int device) noexcept;
  void move_class_counts(heap& h, block_set const& set, int from, int to) noexcept;
  int device_of(heap& h, cudaStream_t stream, bool refresh, bool may_fill) noexcept;
  void note_device(int device) noexcept;
  std::uint32_t create_events(heap& h, int device, std::uint32_t n) noexcept;
  std::uint32_t take_instance_events(heap& h, int device, std::uint32_t n) noexcept;
  void fill_event_pool(heap& h, int device) noexcept;
  void replenish_events(heap& h) noexcept;
  void settle_events(heap& h) noexcept
  {
    if (h.event_deficit_total != 0) { replenish_events(h); }
  }
  cudaEvent_t take_event(heap& h, int device) noexcept;
  void give_event(heap& h, cudaEvent_t event, int device) noexcept;
  bool record(heap& h, block_set& set, cudaStream_t stream) noexcept;
  bool sync_stream(heap& h, cudaStream_t stream) noexcept;
  void seal(heap& h, cudaStream_t stream, int c) noexcept;
  void push_limbo(heap& h, block_set* set) noexcept;
  void poll_limbo(heap& h) noexcept;
  void enforce_limbo_bound(heap& h) noexcept;
  bool rebind(heap& h, cudaStream_t stream) noexcept;
  bool rebind_to(heap& h, cudaStream_t stream) noexcept;
  void park(heap& h, block_set* set) noexcept;
  bool rebind_for_allocation(heap& h, cudaStream_t stream, unsigned c) noexcept;
  void free_with_event(heap& h, void* ptr, unsigned c, cudaStream_t stream) noexcept;
  enum class reclaim_mode : std::uint8_t {
    poll,           ///< Event queries only; skipped if another reclaim runs
    blocking_try,   ///< Plus a device synchronize; skipped if another reclaim runs
    blocking_wait,  ///< Plus a device synchronize; waits for a running reclaim
  };
  std::uint64_t reclaim(heap& h, reclaim_mode mode) noexcept;
  struct sync_result {
    bool ok;    ///< Every synchronize succeeded
    bool full;  ///< Every device with an active primary context was covered
  };
  /// Synchronizes every visible device whose primary context is active (never
  /// creating one); if that cannot be queried, the devices in _devices_seen and
  /// the current device (full == false).
  sync_result synchronize_devices(heap* h) noexcept;
  void top_up_spare_heaps() noexcept;
  void note_adoptable() noexcept;

  void destroy() noexcept;

 public:
  void quiesce() noexcept;
  /// Called by the heap acquisition path of a thread: deletes the thread's
  /// heaps whose instance was destroyed while the thread lived.
  static void prune_dead(heap*& list) noexcept;

 private:
  pinned_host_tcache_config const _config;
  cudaMemPool_t const _pool;
  bool const _event_per_free;
  std::array<std::uint32_t, num_classes> _bin_cap{};  ///< Clean bins
  std::uint32_t _bin_total{0};
  std::array<std::uint32_t, num_classes> _stream_cap{};  ///< Stream bins (full block sets)
  std::uint32_t _stream_total{0};
  std::uint32_t _set_budget{0};
  std::uint32_t _small_set_budget{0};
  int _device_count{0};
  cudaStream_t _growth_stream{nullptr};

  // Everything below is guarded by _mutex unless noted.
  mutable std::mutex _mutex;
  std::vector<heap*>
    _heaps;  ///< Every heap; attached ones are deleted by their thread if we die first
  heap* _orphan_heaps{nullptr};
  heap* _spare_heaps{nullptr};
  std::vector<std::unique_ptr<block_set>> _all_sets;
  block_set* _spare_sets{nullptr};
  block_set* _spare_small_sets{nullptr};
  // Mirrors read relaxed on allocation slow paths; on their own cache line,
  // away from _mutex and the lists it guards.
  alignas(64) std::atomic<std::uint32_t> _spare_full{0};  ///< Length of _spare_sets
  std::atomic<std::uint32_t> _tagged_orphans{0};          ///< Sets in the tag buckets
  std::atomic<std::uint32_t> _event_orphans{0};           ///< Sets with an event in _orphan_sets
  std::atomic<std::uint32_t> _sync_orphan_count{0};       ///< Orphans only a device sync releases
  std::atomic<bool> _sync_reclaim_due{false};             ///< A sync threshold was crossed
  alignas(64) char _mirror_pad{0};
  /// Tagged (event-less) orphans, hashed by stream handle so that adoption
  /// looks at one short chain. Not in _orphan_sets: only a device synchronize
  /// or an adoption releases them, so polls skip them.
  static constexpr std::size_t tag_buckets = 64;
  std::array<block_set*, tag_buckets> _tagged{};
  std::array<std::mutex, tag_buckets> _tag_locks;  ///< One per bucket; taken alone
  [[nodiscard]] static std::size_t tag_bucket(cudaStream_t s) noexcept
  {
    auto const v = reinterpret_cast<std::uintptr_t>(s);
    return static_cast<std::size_t>((v >> 4) ^ (v >> 10)) & (tag_buckets - 1);
  }
  /// Instance event pool per device: events of orphaned sets after reclaim.
  /// Reserved (in new_set) for every event that can exist, so pushes on
  /// noexcept paths never allocate.
  std::vector<std::vector<cudaEvent_t>> _event_pool;
  block_set* _orphan_sets{nullptr};  ///< Orphans with an event (polled)
  /// Untagged orphans that only a device synchronize releases (polls skip them).
  block_set* _sync_orphans{nullptr};
  /// Orphaned bytes that need a device synchronize, and orphaned blocks per
  /// class (relaxed atomics: updated under _mutex or a tag-bucket lock).
  std::atomic<std::uint64_t> _orphan_sync_bytes{0};
  std::array<std::atomic<std::uint64_t>, num_classes> _orphan_blocks{};
  std::vector<span_meta*> _span_cache;  ///< Reserved for every span, so pushes never allocate
  std::vector<superblock> _superblocks;
  std::uint64_t _spans_total{0};
  std::uint64_t _reserved_bytes{0};
  std::uint64_t _superblock_allocations{0};
  std::uint64_t _uncarved_bytes{0};  ///< Superblock bytes outside 64 KiB-aligned spans
  std::uint64_t _orphaned_heaps{0};

  std::mutex _growth_mutex;  ///< Serializes growth; taken before _mutex
  /// One reclaimer at a time. Never held across a lock another allocation path
  /// needs; taken before _mutex, never while holding _growth_mutex for a
  /// blocking reclaim.
  std::mutex _reclaim_mutex;

  /// Orphaned + spare heaps (mirror of the lists, written under _mutex, read
  /// relaxed): lets a heapless thread skip _mutex when there is nothing to adopt.
  std::atomic<std::uint32_t> _adoptable{0};
  std::atomic<std::uint32_t> _spare_count{0};
  std::uint32_t _spare_target{0};

  /// Blocks a heapless deallocate_sync returned straight to their spans.
  std::array<std::atomic<std::int64_t>, num_classes> _direct_returned{};
  std::atomic<std::uint64_t> _direct_remote_frees{0};

  /// Devices a freeing stream belonged to (bit per device; set with fetch_or on
  /// first sight of a device by a heap, read by reclaim).
  std::unique_ptr<std::atomic<std::uint64_t>[]> _devices_seen;
  std::size_t _devices_seen_words{0};

  mutable std::mutex _shared_mutex;  ///< Guards _shared_heap (threads without a heap)
  heap* _shared_heap{nullptr};
};

}  // namespace tcache
}  // namespace detail
}  // namespace memory
}  // namespace cucascade
