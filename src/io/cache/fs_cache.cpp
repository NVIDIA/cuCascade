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

#include <cucascade/cuda/device_copy_batch.hpp>
#include <cucascade/cuda/event.hpp>
#include <cucascade/exec/semi_future.hpp>
#include <cucascade/exec/try.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/reactor_affinity.hpp>
#include <cucascade/io/types.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/topology_index.hpp>
#include <cucascade/utils/error_utils.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::io::cache {

/// One version of a cached object, keyed by @c io_object::identity_cache_key().
/// Shared by the cache map, handles and in-flight reads.  Opening a new version
/// of the same object path marks older ones @c retired and drops them from the
/// map; the last owner's deleter hands their chunk buffers back to the pool.
struct cache_generation {
  /// Materialise a chunk for every offset in @p incoming, fold the matching
  /// entry of @p desired into its populated extent, and count the calling
  /// request as a subscriber of each.  @p desired runs index-parallel to
  /// @p incoming.  Records each acquired subscription in @p result (which
  /// must be empty), in @p incoming order, as it is acquired; an offset past
  /// EOF stays null.  The caller owns the rollback of what was recorded, even
  /// when acquisition throws part-way.  @p before_materialise, when set, runs
  /// once the chunks already materialised are subscribed and recorded and
  /// before any missing one is materialised, only when some are missing, with
  /// no lock held (a test seam).
  void subscribe_chunks(std::span<const size_t> incoming,
                        std::span<const chunk_fill> desired,
                        std::vector<cached_chunk*>& result,
                        std::function<void()> const* before_materialise = nullptr);

  std::vector<cached_chunk*> fetch_chunks(std::size_t offset,
                                          std::size_t size,
                                          coverage_policy policy) const;

  /// Slot index covering byte @p off.  Callers must bounds-check against
  /// @c slots.size() — a read past EOF has no slot.
  [[nodiscard]] std::size_t slot_of(std::size_t off) const noexcept { return off / chunk_size; }

  mutable std::shared_mutex mtx;
  std::shared_ptr<const io_object> io_obj;
  std::string key;          ///< @c io_object::identity_cache_key()
  std::string object_path;  ///< @c io_object::object_path(), for grouping generations
  /// Direct-mapped: slot i covers [i * chunk_size, (i + 1) * chunk_size);
  /// nullptr means that chunk has never been materialised.  Sized once at
  /// creation — exactly the capacity the old sorted vector reserved — so a
  /// lookup is an index instead of a search.
  std::vector<cached_chunk*> slots;
  chunk_arena arena;  ///< owns the chunks `slots` points at; append-only
  std::vector<cached_chunk*> reclaim_claimed;
  std::vector<std::byte*> reclaim_batch;
  size_t file_size{0};
  size_t chunk_size{1};
  std::atomic<bool> retired{false};
  /// Retired by @c fs_cache::invalidate (its object was written): unlike a
  /// generation superseded by a new version, it is never handed out again,
  /// even to a request for the same key.
  std::atomic<bool> invalidated{false};
};

namespace {
using size_terminal = exec::invocable<void(exec::try_t<std::size_t>&&) &&>;

#ifdef CUCASCADE_HAS_LEGACY_IO
[[nodiscard]] bool resident_covers(cached_chunk const& chunk,
                                   chunk_fill const& required,
                                   std::size_t chunk_size) noexcept
{
  auto const [lo, hi] = fill_span(required, chunk.offset, chunk_size);
  auto const snapshot = chunk.state.load();
  return (snapshot.state() == chunk_state::cached || snapshot.state() == chunk_state::in_use) &&
         covers(snapshot.fill(), chunk.offset, chunk_size, lo, hi);
}

[[nodiscard]] bool extents_resident(std::span<cached_chunk* const> chunks,
                                    std::span<chunk_fill const> required,
                                    std::size_t chunk_size) noexcept
{
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    if (!resident_covers(*chunks[i], required[i], chunk_size)) { return false; }
  }
  return true;
}
#endif  // CUCASCADE_HAS_LEGACY_IO

/// What one @ref reclaim_chunk_buffers pass did: chunks whose buffers went back
/// to the pool, and chunks that hold a buffer it could not take (pinned,
/// loading, or being evicted by someone else).  In a NUMA-scoped pass @c stuck
/// may also count a chunk that passed a stale node hint but now holds another
/// node's buffer and is pinned or loading: its claim is refused, so the node
/// check after the claim never sees it.
struct reclaim_outcome {
  std::size_t reclaimed{0};
  std::size_t stuck{0};
};

using reclaim_claim_hook = std::function<void(cached_chunk const&)>;

/// Return the buffers of up to @p max_chunks of @p generation's chunks to
/// @p pool, skipping chunks a live request subscribes to when
/// @p only_unsubscribed, and chunks whose buffer came from another node than
/// @p numa_filter when one is given.  The caller holds @c generation.mtx
/// exclusively (the scratch vectors are the generation's) or is its last owner.
/// @p before_claim, when set, runs just before each claim (a test seam).
reclaim_outcome reclaim_chunk_buffers(
  cache_generation& generation,
  buffer_pool& pool,
  bool only_unsubscribed,
  std::size_t max_chunks                 = std::numeric_limits<std::size_t>::max(),
  std::optional<int> numa_filter         = std::nullopt,
  reclaim_claim_hook const* before_claim = nullptr) noexcept
{
  auto& claimed = generation.reclaim_claimed;
  auto& batch   = generation.reclaim_batch;
  claimed.clear();
  reclaim_outcome outcome;
  // A chunk's node describes its buffer only to the thread that claimed it:
  // numa_node is stored before mark_allocated() publishes the buffer and does
  // not change until a preparation after the claimant's mark_empty(), and a
  // successful mark_evicting() acquires that publication.  Read before the
  // claim, it may describe a buffer that has since left the slot.
  auto const node_of = [](cached_chunk const* c) {
    return c->numa_node.load(std::memory_order_relaxed);
  };
  for (cached_chunk* c : generation.slots) {
    if (claimed.size() >= max_chunks) { break; }
    if (c == nullptr) { continue; }
    auto const snap = c->state.load();
    if (snap.state() == chunk_state::empty) { continue; }
    if (numa_filter) {
      // A queued chunk has no buffer, and so no node, yet.
      if (snap.state() == chunk_state::queued) { continue; }
      // Only a hint, not trusted: holding the generation lock does not stop
      // the evictor from emptying this slot, or a preparation from refilling
      // it with another node's buffer, before the claim below.  The hint only
      // spares chunks clearly on another node from being claimed (and hidden
      // from their readers) for nothing; the check after the claim decides.
      if (node_of(c) != *numa_filter) { continue; }
    }
    if (only_unsubscribed && snap.subscribers() != 0) { continue; }
    if (before_claim != nullptr && *before_claim) { (*before_claim)(*c); }
    chunk_state::value prior{};
    if (!c->state.mark_evicting(only_unsubscribed, prior)) {
      ++outcome.stuck;  // pinned, loading, or already being evicted by someone else
      continue;
    }
    if (numa_filter && node_of(c) != *numa_filter) {
      // The slot was refilled from another node since the hint.  That buffer
      // is not ours to take: put the chunk back exactly as the claim found it
      // (state, extent, current subscribers).  It is neither reclaimed nor
      // stuck -- it never held a buffer this sweep may take.
      [[maybe_unused]] bool const restored = c->state.cancel_evicting(prior);
      assert(restored && "only this claimant can move the chunk out of evicting");
      continue;
    }
    // Still `evicting`, so no refill can have attached a buffer yet.
    c->clear_eviction_priority();
    claimed.push_back(c);  // capacity reserved at creation: one per slot
  }
  std::ranges::sort(claimed, {}, node_of);
  for (auto run = claimed.begin(); run != claimed.end();) {
    int const numa = node_of(*run);
    batch.clear();
    for (; run != claimed.end() && node_of(*run) == numa; ++run) {
      cached_chunk* c = *run;
      batch.push_back(reinterpret_cast<std::byte*>(c->data));
      c->data     = nullptr;
      std::ignore = c->state.mark_empty();
    }
    pool.deallocate_bulk(std::span<std::byte* const>(batch), numa);
  }
  outcome.reclaimed = claimed.size();
  claimed.clear();
  batch.clear();
  return outcome;
}

struct generation_deleter {
  std::shared_ptr<buffer_pool> pool;
  std::shared_ptr<std::shared_mutex> retire_mtx;

  void operator()(cache_generation* generation) const noexcept
  {
    std::size_t stuck = 0;
    {
      std::unique_lock lk(*retire_mtx);
      stuck = reclaim_chunk_buffers(*generation, *pool, /*only_unsubscribed=*/false).stuck;
      delete generation;
    }
    if (stuck > 0) {
      CUCASCADE_LOG_WARN(
        "[fs_cache] {} chunk(s) still pinned or loading when their generation was "
        "released; their buffers were not reclaimed",
        stuck);
    }
  }
};

#ifdef CUCASCADE_HAS_LEGACY_IO
/// One chunk-sized piece of a device read: resident (no destination, no IO), a load into the
/// claimed @c chunk, or a miss the reactor stages (no chunk).
struct device_piece {
  range needed;
  std::uint8_t* dst;    ///< null for a resident piece
  cached_chunk* chunk;  ///< claimed chunk of a load, else null
  std::size_t owner;    ///< index of the caller's range the piece belongs to

  [[nodiscard]] bool resident() const noexcept { return dst == nullptr; }
  [[nodiscard]] bool load() const noexcept { return chunk != nullptr; }
};

/// Where slice @p index of @p count ends when a run of whole pieces [first, last) is cut
/// evenly: at the piece boundary nearest that slice's share of the run, without passing
/// @p max_bytes.  @p end_of gives the file offset a piece ends at; @p run_begin and @p run_end
/// bound the run and @p slice_begin is where this slice starts.
template <typename EndOf>
[[nodiscard]] std::size_t even_cut(std::size_t first,
                                   std::size_t last,
                                   std::size_t index,
                                   std::size_t count,
                                   std::size_t run_begin,
                                   std::size_t run_end,
                                   std::size_t slice_begin,
                                   std::size_t max_bytes,
                                   EndOf&& end_of)
{
  if (index + 1 >= count) { return last; }
  auto const goal = run_begin + (run_end - run_begin) / count * (index + 1);
  auto end        = first + 1;
  while (end < last) {
    auto const with    = end_of(end);
    auto const without = end_of(end - 1);
    if (with - slice_begin > max_bytes) { break; }
    if (with > goal && (without >= goal || with - goal >= goal - without)) { break; }
    ++end;
  }
  return end;
}

/**
 * @brief Turn the claimed chunks of a prefetch into fill slices.
 *
 * Without fusion every chunk is its own slice.  With it, chunks whose fill spans touch and
 * that sit on one NUMA node share a slice of at most @c read_fusion_hint::slice_bytes, which
 * the reactor then fetches with as few reads as its segment size allows.  A run stops at a
 * chunk this prefetch could not claim (it is simply absent from @p chunks) and at a fill that
 * does not reach its chunk's edge: a slice must not name bytes no fill covers.
 */
void build_prefetch_slices(std::span<cached_chunk* const> chunks,
                           std::span<range const> fills,
                           read_fusion_hint const& fusion,
                           std::size_t chunk_bytes,
                           int fallback_numa,
                           std::vector<prepared_io_slice>& out)
{
  auto numa_of = [fallback_numa](cached_chunk const* chunk) {
    auto const node = chunk->numa_node.load(std::memory_order_relaxed);
    return node < 0 ? fallback_numa : node;
  };
  out.reserve(chunks.size());
  for (std::size_t first = 0; first < chunks.size();) {
    auto const node = numa_of(chunks[first]);
    auto last       = first + 1;
    if (fusion.enabled()) {
      while (last < chunks.size() && fills[last].offset == fills[last - 1].end() &&
             numa_of(chunks[last]) == node) {
        ++last;
      }
    }
    auto const run_begin = fills[first].offset;
    auto const run_end   = fills[last - 1].end();
    auto const count     = fusion.slice_count(run_end - run_begin);
    for (std::size_t index = 0; first < last; ++index) {
      auto const end = even_cut(first,
                                last,
                                index,
                                count,
                                run_begin,
                                run_end,
                                fills[first].offset,
                                fusion.max_bytes,
                                [&](std::size_t i) { return fills[i].end(); });
      range const rng{fills[first].offset, fills[end - 1].end() - fills[first].offset};
      out.emplace_back(
        rng,
        host_buffer{std::vector<cached_chunk*>{chunks.begin() + static_cast<std::ptrdiff_t>(first),
                                               chunks.begin() + static_cast<std::ptrdiff_t>(end)}});
      out.back().hint.preferred_numa = node;
      if (fusion.enabled()) { out.back().min_read_bytes = chunk_bytes; }
      first = end;
    }
  }
}

/**
 * @brief Turn the pieces of a device read into slices.
 *
 * Without fusion every load and every miss is its own slice, in request order.  With it the
 * pieces are taken in file order and neighbours of one kind share a slice:
 *  - loads, when they name consecutive chunks and their ranges touch;
 *  - misses, when the gap between them is at most @p gap (the bytes in the gap are fetched and
 *    dropped, which costs less than a second round trip).
 * A resident piece between two others ends the run, and so does a change of kind: a load
 * reads into cache chunks and a miss into reactor staging, and one physical read cannot do
 * both.  Pieces of different requests land in different device buffers, so a fused slice
 * carries its destinations as parts; without scatter support only pieces that are contiguous
 * in the destination as well are fused.
 */
void build_device_slices(std::vector<device_piece>& pieces,
                         read_fusion_hint const& fusion,
                         std::size_t gap,
                         std::size_t chunk_bytes,
                         ::cuda::stream_ref stream,
                         int device_id,
                         std::shared_ptr<prepared_io_completion> const& completion,
                         std::vector<prepared_io_slice>& out)
{
  // Slice of pieces [first, end), plus @p tail when given: the head of a piece cut in two.
  auto emit = [&](std::size_t first, std::size_t end, device_piece const* tail = nullptr) {
    auto const count = end - first + (tail != nullptr ? 1U : 0U);
    auto at          = [&](std::size_t i) -> device_piece const& {
      return i < end - first ? pieces[first + i] : *tail;
    };
    range const rng{at(0).needed.offset, at(count - 1).needed.end() - at(0).needed.offset};
    // One destination when every piece continues the previous one inside the same caller
    // range.  Touching addresses are not enough: two device buffers can sit back to back, and
    // a copy must not run from one allocation into the next.
    bool single = true;
    for (std::size_t i = 1; i < count && single; ++i) {
      single = at(i).owner == at(i - 1).owner && at(i).needed.offset == at(i - 1).needed.end();
    }
    std::shared_ptr<std::vector<device_part> const> parts;
    if (!single) {
      std::vector<device_part> built;
      built.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        auto const& piece = at(i);
        if (i != 0 && piece.owner == at(i - 1).owner &&
            piece.needed.offset == built.back().rng.end()) {
          built.back().rng.size += piece.needed.size;
        } else {
          built.push_back(device_part{piece.needed, piece.dst});
        }
      }
      parts = std::make_shared<std::vector<device_part> const>(std::move(built));
    }
    device_buffer destination{at(0).dst, stream, device_id};
    if (at(0).load()) {
      std::vector<cached_chunk*> chunks;
      chunks.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        chunks.push_back(at(i).chunk);
      }
      out.emplace_back(rng, host_buffer{std::move(chunks)}, std::move(destination));
      out.back().on_complete = completion;
    } else {
      out.emplace_back(rng, std::move(destination));
    }
    out.back().d_parts = std::move(parts);
    if (fusion.enabled()) { out.back().min_read_bytes = chunk_bytes; }
  };

  out.reserve(pieces.size());
  if (!fusion.enabled()) {
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      emit(i, i + 1);
    }
    return;
  }

  auto by_offset = [](device_piece const& a, device_piece const& b) {
    return a.needed.offset < b.needed.offset;
  };
  if (!std::ranges::is_sorted(pieces, by_offset)) { std::ranges::stable_sort(pieces, by_offset); }

  auto joins = [&](device_piece const& a, device_piece const& b) {
    if (a.load() != b.load() || b.needed.offset < a.needed.end()) { return false; }
    auto const hole       = b.needed.offset - a.needed.end();
    bool const same_place = hole == 0 && b.owner == a.owner;
    if (!fusion.scatter && !same_place) { return false; }
    if (a.load()) { return hole == 0 && b.chunk->offset == a.chunk->offset + chunk_bytes; }
    return hole <= gap;
  };
  for (std::size_t first = 0; first < pieces.size();) {
    if (pieces[first].resident()) {
      ++first;
      continue;
    }
    auto last = first + 1;
    while (last < pieces.size() && !pieces[last].resident() &&
           joins(pieces[last - 1], pieces[last])) {
      ++last;
    }
    auto const run_begin = pieces[first].needed.offset;
    auto const run_end   = pieces[last - 1].needed.end();
    auto const count     = fusion.slice_count(run_end - run_begin);
    auto const cap       = fusion.slice_bytes(run_end - run_begin);
    for (std::size_t index = 0; first < last; ++index) {
      if (pieces[first].load()) {
        // Chunks stay whole: cut at the chunk boundary nearest an even share.
        auto const end = even_cut(first,
                                  last,
                                  index,
                                  count,
                                  run_begin,
                                  run_end,
                                  pieces[first].needed.offset,
                                  fusion.max_bytes,
                                  [&](std::size_t i) { return pieces[i].needed.end(); });
        emit(first, end);
        first = end;
        continue;
      }
      auto end = first + 1;
      while (end < last && pieces[end].needed.end() - pieces[first].needed.offset <= cap) {
        ++end;
      }
      // A miss has no chunk to keep whole, so the slice ends exactly at the cap: the piece
      // that straddles it gives its head to this slice and keeps the rest for the next.
      auto const limit = pieces[first].needed.offset + cap;
      if (end < last && !pieces[first].load() && pieces[end].needed.offset < limit) {
        auto& next      = pieces[end];
        auto const head = limit - next.needed.offset;
        device_piece const tail{range{next.needed.offset, head}, next.dst, nullptr, next.owner};
        next.needed.offset += head;
        next.needed.size -= head;
        next.dst += head;
        emit(first, end, &tail);
      } else {
        emit(first, end);
      }
      first = end;
    }
  }
}
#endif  // CUCASCADE_HAS_LEGACY_IO
}  // namespace

struct fs_cache::cached_copy_retirement {
  std::vector<cached_chunk*> pins;
  std::shared_ptr<cache_generation> generation;
  std::shared_ptr<exec::completion_controller::slot> lifetime;
  std::shared_ptr<grouped_coordinator> coordinator;
  std::latch published{1};
  std::atomic<bool> finished{false};
  bool pins_released{false};
  /// Set (before @ref signal_published) when the copies were retired by their
  /// own event rather than a stream lane; see retire_pins_after_stream.
  std::unique_ptr<cucascade::cuda::cuda_event> copies_done;

  ~cached_copy_retirement() { release_pins(); }

  void release_pins() noexcept
  {
    if (pins_released) { return; }
    for (auto* chunk : pins) {
      chunk->state.release_read();
    }
    pins_released = true;
  }

  void signal_published() noexcept
  {
    if (!published.try_wait()) { published.count_down(); }
  }

  /// Wait for a lane-retired request (see fs_cache::wait_for_retirement for
  /// one retired by its own event).
  void wait_and_finish(exec::cuda_event_completion_poll& poll) noexcept
  {
    while (!finished.load(std::memory_order_acquire)) {
      switch (poll.wait_for_progress()) {
        case exec::cuda_event_completion_poll::progress::made: break;
        case exec::cuda_event_completion_poll::progress::none:
          // Another drainer may have popped our callback and be immediately
          // about to invoke it outside the lane lock.
          std::this_thread::yield();
          break;
        case exec::cuda_event_completion_poll::progress::undelivered:
          std::ignore = poll.fail_all(cudaErrorUnknown);
          break;
      }
    }
  }

  void finish(cudaError_t status) noexcept
  {
    if (finished.exchange(true, std::memory_order_acq_rel)) { return; }
    release_pins();
    generation.reset();
    if (status == cudaSuccess) {
      coordinator->on_complete();
    } else {
      coordinator->report_error(status);
    }
  }
};

cache_handle::cache_handle(prefetch_request req,
                           std::shared_ptr<cache_generation> generation) noexcept
  : _generation(std::move(generation)), _req(std::move(req))
{
}

/// What a handle pinned and claimed through the front end without I/O.  Shared with the
/// reads and copies that use it (cache_handle::pins), which only keep it alive: the handle's
/// thread is the one that changes it.
struct cache_handle::held {
  /// Keeps the chunks alive, and the cache waiting at its end, while their memory is in use.
  std::shared_ptr<cache_generation> generation;
  exec::completion_controller::slot lifetime;
  std::shared_ptr<producer_stage> producer;
  /// One per chunk of the request: 0 neither, 1 pinned, 2 claimed.
  std::vector<std::uint8_t> state;
  std::vector<cached_chunk*> pinned;
  std::vector<chunk_view> hits;  ///< sorted by offset
  std::vector<cached_chunk*> claimed;
  std::vector<chunk_view> fills;  ///< index-parallel with `claimed`
  std::size_t unbacked{0};

  held()                       = default;
  held(held const&)            = delete;
  held& operator=(held const&) = delete;

  /// The claims go back unread: nothing was published.
  void fail_claims() noexcept
  {
    if (claimed.empty()) { return; }
    for (auto* chunk : claimed) {
      std::ignore = chunk->state.mark_load_failed();
    }
    claimed.clear();
    fills.clear();
    if (producer) { std::ignore = producer->mark_load_failed(); }
  }

  ~held()
  {
    fail_claims();
    for (auto* chunk : pinned) {
      chunk->state.release_read();
    }
  }
};

cache_handle::~cache_handle()
{
  if (_req.consumer) { _req.consumer->mark_disposed(); }
}

cache_handle::cache_handle(cache_handle&& o) noexcept
  : _generation(std::move(o._generation)),
    _req(std::move(o._req)),
    _demand_wait_ns(o._demand_wait_ns.exchange(0, std::memory_order_relaxed)),
    _held(std::move(o._held))
{
  o._req = {};
}

std::span<chunk_view const> cache_handle::hits() const noexcept
{
  return _held ? std::span<chunk_view const>{_held->hits} : std::span<chunk_view const>{};
}

std::span<chunk_view const> cache_handle::fills() const noexcept
{
  return _held ? std::span<chunk_view const>{_held->fills} : std::span<chunk_view const>{};
}

std::size_t cache_handle::unbacked_bytes() const noexcept { return _held ? _held->unbacked : 0; }

std::shared_ptr<void const> cache_handle::pins() const noexcept { return _held; }

void cache_handle::unpin() noexcept { _held.reset(); }

cache_handle& cache_handle::operator=(cache_handle&& o) noexcept
{
  if (this != &o) {
    if (_req.consumer) { _req.consumer->mark_disposed(); }
    _held       = std::move(o._held);
    _req        = std::move(o._req);
    o._req      = {};
    _generation = std::move(o._generation);
    _demand_wait_ns.store(o._demand_wait_ns.exchange(0, std::memory_order_relaxed),
                          std::memory_order_relaxed);
  }
  return *this;
}

void cache_handle::update(scan_stage stage) noexcept
{
  if (!_req.consumer) { return; }
  auto const mapped = to_consumer_stage(stage);
  if (!mapped) { return; }
  std::ignore = _req.consumer->mark(*mapped);
}

bool cache_handle::is_active() const noexcept { return _req.is_active(); }

producer_stage::value cache_handle::producer_state() const noexcept
{
  return _req.producer ? _req.producer->get() : producer_stage::initialized;
}

bool cache_handle::is_prefetch_in_flight() const noexcept
{
  return _req.producer && _req.producer->get() == producer_stage::loading;
}

bool cache_handle::has_started_reading() const noexcept
{
  return _req.consumer && _req.consumer->get() >= consumer_stage::reading;
}

bool cache_handle::wait_until_ready() noexcept
{
  if (!_req.producer) { return false; }
  return _req.producer->wait_till_not_loading();
}

bool cache_handle::wait_until_prepared() noexcept
{
  if (!_req.producer) { return false; }
  return _req.producer->wait_until_prepared();
}

std::exception_ptr cache_handle::failure() const noexcept
{
  if (!_req.failure) { return nullptr; }
  std::lock_guard lk(_req.failure->mtx);
  return _req.failure->failure;
}

std::shared_ptr<const std::vector<cached_chunk*>> cache_handle::chunks() const noexcept
{
  return _req.chunks;
}

cache_handle::operator bool() const noexcept { return static_cast<bool>(_req); }

void cache_generation::subscribe_chunks(std::span<const size_t> incoming,
                                        std::span<const chunk_fill> desired,
                                        std::vector<cached_chunk*>& result,
                                        std::function<void()> const* before_materialise)
{
  assert(incoming.size() == desired.size());
  assert(result.empty());
  result.resize(incoming.size(), nullptr);

  // Claim an already-materialised chunk for this request: count the subscriber
  // and widen the extent it is expected to hold.  merge_fill is itself gated on
  // the chunk's state — it widens only a chunk that has not been loaded yet, so
  // a chunk already `cached` at a narrower extent keeps advertising exactly the
  // bytes somebody wrote, and a request needing more of it correctly misses.
  auto claim = [](cached_chunk* c, chunk_fill want) {
    c->state.add_subscriber();
    std::ignore = c->state.merge_fill(want);
  };

  // Phase 1: under the shared lock, take every slot that is already populated.
  // Only the offsets whose slot is still empty need the exclusive lock.
  std::vector<size_t> missing_indices;  // indices into `incoming`/`result`
  {
    std::shared_lock lock(mtx);
    for (size_t i = 0; i < incoming.size(); ++i) {
      auto const slot = slot_of(incoming[i]);
      if (slot >= slots.size()) { continue; }  // past EOF: leave result[i] null
      if (auto* c = slots[slot]) {
        claim(c, desired[i]);
        result[i] = c;
      } else {
        missing_indices.push_back(i);
      }
    }
    if (missing_indices.empty()) { return; }
  }

  // A throw here stands for growing `missing_indices` or the first
  // `arena.emplace` failing: the existing chunks are subscribed and recorded,
  // and no missing one is materialised.  It does not model a phase-2 failure
  // after some missing chunk was already materialised, subscribed and recorded.
  if (before_materialise != nullptr && *before_materialise) { (*before_materialise)(); }

  // Phase 2: materialise the missing chunks.  Another writer may have filled
  // some of our slots between unlocking and re-locking, so re-check each one.
  {
    std::unique_lock lock(mtx);
    for (size_t idx : missing_indices) {
      auto const slot = slot_of(incoming[idx]);
      auto*& entry    = slots[slot];
      if (entry == nullptr) { entry = arena.emplace(incoming[idx]); }
      claim(entry, desired[idx]);
      result[idx] = entry;
    }
  }
}

std::vector<cached_chunk*> cache_generation::fetch_chunks(std::size_t offset,
                                                          std::size_t size,
                                                          coverage_policy policy) const
{
  if (size == 0) { return {}; }

  auto const first_slot = slot_of(offset);
  auto const last_slot  = slot_of(offset + size - 1);

  std::vector<cached_chunk*> result;
  result.reserve(last_slot - first_slot + 1);

  std::shared_lock lock(mtx);
  if (last_slot >= slots.size()) { return {}; }  // request runs past EOF

  for (auto slot = first_slot; slot <= last_slot; ++slot) {
    auto* c = slots[slot];
    if (c == nullptr) {
      if (policy == coverage_policy::full) { return {}; }  // gap: no positional coverage
      continue;
    }
    result.push_back(c);
  }
  return result;
}

fs_cache::fs_cache(cucascade::memory::memory_reservation_manager& reservation_manager,
                   ioctx* io_ctx,
                   const config& cfg,
                   std::shared_ptr<const cucascade::memory::topology_index> topology_index)
  : _cfg(cfg),
    _pool(std::make_shared<buffer_pool>(
      reservation_manager, cfg.min_prefetching_budget_fraction, cfg.eviction_threshold_fraction)),
    _io_ctx(io_ctx),
    _topology_index(std::move(topology_index)),
    _armed(_io_ctx == nullptr || _io_ctx->can_use_fs_cache()),
    _retire_mtx(std::make_shared<std::shared_mutex>())
{
  _chunk_size          = _pool->chunk_size();
  auto const max_bytes = chunk_state::max_chunk_bytes();
  if (_chunk_size == 0) { throw std::invalid_argument("fs_cache: chunk size must be non-zero"); }
  // Also false for NaN.
  if (!(_cfg.eviction_batch_fraction > 0.0 && _cfg.eviction_batch_fraction <= 1.0)) {
    throw std::invalid_argument(std::format(
      "fs_cache: eviction_batch_fraction must be in (0, 1], got {}", _cfg.eviction_batch_fraction));
  }
  if (_chunk_size > max_bytes) {
    throw std::invalid_argument(
      std::format("fs_cache: chunk size {} exceeds the {}-byte maximum", _chunk_size, max_bytes));
  }

  _evictor_thread = std::jthread([this](const std::stop_token& st) { evict_loop(st); },
                                 _evictor_stop_source.get_token());
}

exec::completion_controller::slot fs_cache::acquire_inflight_io() noexcept
{
  std::lock_guard lock(_inflight_io_mtx);
  if (_shutting_down.load(std::memory_order_acquire)) { return {}; }
  return _inflight_io.acquire();
}

void fs_cache::drain_inflight_io() noexcept
{
  std::latch drained{1};
  // Armed before close(), so both orderings land exactly once: with no IO
  // outstanding the callback runs inline on close(), otherwise the last slot to
  // drop fires it from its IO thread.
  auto subscription = _inflight_io.on_completion([&drained] { drained.count_down(); });
  {
    std::lock_guard lock(_inflight_io_mtx);
    _inflight_io.close();
  }
  drained.wait();
}

void fs_cache::reclaim_all_chunks() noexcept
{
  std::size_t stuck = 0;
  std::vector<std::shared_ptr<cache_generation>> current;
  {
    std::unique_lock lk(_map_mtx);
    std::unique_lock glk(*_retire_mtx);
    for (auto& [_, generation] : _file_cache) {
      std::unique_lock elk(generation->mtx);
      // Ignoring subscribers is safe here: no query can be concurrently
      // executing while a cache is reset/torn down. mark_evicting() still
      // unconditionally refuses a chunk with an active pin, so this can
      // never pull a buffer out from under a live reader.
      stuck += reclaim_chunk_buffers(*generation, *_pool, /*only_unsubscribed=*/false).stuck;
      current.push_back(std::move(generation));
    }
    // Retired generations are out of _file_cache but may still be held by a
    // reader of the old version; reclaim them too rather than leaving their
    // buffers checked out until that reader lets go.  Holding them in
    // `current` keeps their deleter (which takes _retire_mtx) from running here.
    for (auto& [_, family] : _generations_by_path) {
      for (auto const& weak : family) {
        auto generation = weak.lock();
        if (!generation || !generation->retired.load(std::memory_order_acquire)) { continue; }
        std::unique_lock elk(generation->mtx);
        stuck += reclaim_chunk_buffers(*generation, *_pool, /*only_unsubscribed=*/false).stuck;
        current.push_back(std::move(generation));
      }
    }
    _file_cache.clear();
    _generations_by_path.clear();
  }
  current.clear();
  if (stuck > 0) {
    CUCASCADE_LOG_WARN(
      "[fs_cache] {} chunk(s) still pinned at cache teardown; their buffers were not "
      "reclaimed",
      stuck);
  }
}

fs_cache::~fs_cache()
{
  _shutting_down.store(true, std::memory_order_release);
  _evictor_stop_source.request_stop();

  // The IO completions write into file entries this object owns, so they have
  // to have run before any of it is torn down.
  drain_inflight_io();
  _evictor_thread.join();
  // A synchronous eviction request queued behind the stop sentinel must not
  // leave its caller parked after the worker exits.
  drain_and_abandon(_eviction_queue);

  // Every retirement has drained. Detach so the poll destructor never reaches
  // for caller-owned stream handles that may be destroyed before the cache.
  _completion_poll.detach();
  std::ignore = _completion_poll.quiesce();

  // evict_loop breaks out on the stop signal without reclaiming (see its
  // shutdown check), so every chunk still resident here would otherwise leak
  // its buffer out of the underlying fixed_size_host_memory_resource for the
  // rest of the process's life. Reclaim everything ourselves now that no IO
  // or evictor activity can race chunk state.
  reclaim_all_chunks();
}

// ===========================================================================
// insert
// ===========================================================================

std::shared_ptr<cache_generation> fs_cache::get_or_create_generation(const io_object& obj)
{
  return get_or_create_generation(obj.identity_cache_key(), obj.object_path(), obj.size(), &obj);
}

std::shared_ptr<cache_generation> fs_cache::get_or_create_generation(std::string const& key,
                                                                     std::string const& path,
                                                                     std::size_t size,
                                                                     const io_object* obj)
{
  // Keyed by the object's identity, not its locator: separate opens of an
  // unchanged file (equal local stat identity) share one generation, so
  // adjacent splits share their boundary chunks, while a replaced file or a
  // new object version gets a new generation that retires the old one.
  {
    std::shared_lock lk(_map_mtx);
    if (auto it = _file_cache.find(key); it != _file_cache.end()) { return it->second; }
  }

  std::vector<std::shared_ptr<cache_generation>> superseded;
  std::shared_ptr<cache_generation> created;
  {
    std::unique_lock ulk(_map_mtx);
    auto it = _file_cache.find(key);
    if (it != _file_cache.end()) { return it->second; }

    auto& family = _generations_by_path[path];
    std::erase_if(family, [](auto const& weak) { return weak.expired(); });
    for (auto const& weak : family) {
      // An invalidated generation holds bytes from before a write: never reuse it.
      if (auto alive = weak.lock();
          alive && alive->key == key && !alive->invalidated.load(std::memory_order_acquire)) {
        return alive;
      }
    }

    created            = std::shared_ptr<cache_generation>(new cache_generation(),
                                                generation_deleter{_pool, _retire_mtx});
    created->file_size = size;
    if (obj != nullptr) { created->io_obj = obj->shared_from_this(); }
    created->key         = key;
    created->object_path = path;
    created->chunk_size  = _chunk_size;
    // One slot per chunk-aligned position in the file — the same capacity the
    // sorted chunk vector used to reserve, but indexable instead of searchable.
    auto const n_slots = size / _chunk_size + static_cast<size_t>(size % _chunk_size != 0);
    created->slots.assign(n_slots, nullptr);
    created->reclaim_claimed.reserve(n_slots);
    created->reclaim_batch.reserve(n_slots);
    family.reserve(family.size() + 1);
    superseded.reserve(family.size());
    _file_cache.emplace(key, created);

    for (auto const& weak : family) {
      auto older = weak.lock();
      if (!older || older->retired.load(std::memory_order_acquire)) { continue; }
      older->retired.store(true, std::memory_order_release);
      if (auto old_it = _file_cache.find(older->key);
          old_it != _file_cache.end() && old_it->second == older) {
        _file_cache.erase(old_it);
      }
      superseded.push_back(std::move(older));
    }
    family.push_back(created);
  }
  for (auto const& older : superseded) {
    reclaim_idle_chunks(*older);
  }
  return created;
}

void fs_cache::reclaim_idle_chunks(cache_generation& generation) noexcept
{
  std::unique_lock elk(generation.mtx);
  std::ignore = reclaim_chunk_buffers(generation, *_pool, /*only_unsubscribed=*/true);
}

std::size_t fs_cache::generation_count(std::string_view object_path) const noexcept
{
  std::shared_lock lk(_map_mtx);
  auto const it = _generations_by_path.find(object_path);
  if (it == _generations_by_path.end()) { return 0; }
  return static_cast<std::size_t>(
    std::ranges::count_if(it->second, [](auto const& weak) { return !weak.expired(); }));
}

void fs_cache::invalidate(std::string_view object_path) noexcept
{
  if (_shutting_down.load(std::memory_order_acquire)) { return; }
  try {
    {
      // Most writes target paths the cache never saw (spill files, outputs).
      std::shared_lock lk(_map_mtx);
      if (!_generations_by_path.contains(object_path)) { return; }
    }
    // Retiring a generation is allocation-free and comes first: once a write
    // returns, no generation of the path is handed out again, whatever happens
    // below.  Only collecting them for the eager reclaim of their idle chunks
    // allocates; if that fails, a retired generation's chunks are reclaimed when
    // its last owner lets go of it instead.
    std::vector<std::shared_ptr<cache_generation>> retired;
    {
      std::unique_lock ulk(_map_mtx);
      auto const it = _generations_by_path.find(object_path);
      if (it == _generations_by_path.end()) { return; }
      bool collect = true;
      try {
        retired.reserve(it->second.size());
      } catch (...) {
        collect = false;
      }
      for (auto const& weak : it->second) {
        auto generation = weak.lock();
        if (!generation || generation->invalidated.load(std::memory_order_acquire)) { continue; }
        // Same retirement a superseding generation performs
        // (get_or_create_generation), plus the flag that keeps the generation
        // from being handed out again.
        generation->invalidated.store(true, std::memory_order_release);
        generation->retired.store(true, std::memory_order_release);
        if (auto map_it = _file_cache.find(generation->key);
            map_it != _file_cache.end() && map_it->second == generation) {
          _file_cache.erase(map_it);
        }
        if (collect) { retired.push_back(std::move(generation)); }  // capacity reserved
      }
    }
    for (auto const& generation : retired) {
      reclaim_idle_chunks(*generation);
    }
  } catch (...) {
    // Only taking the map lock can fail here (std::system_error).
    CUCASCADE_LOG_ERROR("[fs_cache] invalidate failed for '{}'", object_path);
  }
}

fs_cache::pending_invalidation::pending_invalidation(
  fs_cache* cache, std::string object_path, exec::completion_controller::slot slot) noexcept
  : _cache(cache), _object_path(std::move(object_path)), _slot(std::move(slot))
{
}

fs_cache::pending_invalidation::pending_invalidation(pending_invalidation&& other) noexcept
  : _cache(std::exchange(other._cache, nullptr)),
    _object_path(std::move(other._object_path)),
    _slot(std::move(other._slot))
{
}

fs_cache::pending_invalidation& fs_cache::pending_invalidation::operator=(
  pending_invalidation&& other) noexcept
{
  if (this != &other) {
    fire();
    _cache       = std::exchange(other._cache, nullptr);
    _object_path = std::move(other._object_path);
    _slot        = std::move(other._slot);
  }
  return *this;
}

void fs_cache::pending_invalidation::fire() noexcept
{
  auto* const cache = std::exchange(_cache, nullptr);
  if (cache == nullptr) { return; }
  cache->invalidate(_object_path);
  // Releasing the slot last lets a destructor waiting in drain_inflight_io()
  // proceed only once the invalidation is done with the cache.
  _slot = {};
}

fs_cache::pending_invalidation fs_cache::invalidate_later(std::string object_path) noexcept
{
  auto slot = acquire_inflight_io();
  if (!slot) { return {}; }
  return pending_invalidation{this, std::move(object_path), std::move(slot)};
}

std::size_t fs_cache::retired_generation_count() const noexcept
{
  std::shared_lock lk(_map_mtx);
  std::size_t retired = 0;
  for (auto const& [_, family] : _generations_by_path) {
    for (auto const& weak : family) {
      if (auto generation = weak.lock();
          generation && generation->retired.load(std::memory_order_acquire)) {
        ++retired;
      }
    }
  }
  return retired;
}

cache_handle fs_cache::initiate_prefetching_request(const io_object& obj,
                                                    std::span<const byte_range> ranges,
                                                    std::optional<int> gpu_id,
                                                    std::uint8_t eviction_priority)
{
  if (!_armed) { return cache_handle(); }

  std::vector<range> asked;
  asked.reserve(ranges.size());
  for (const auto& r : ranges) {
    if (r.offset() < 0 || r.size() <= 0) { continue; }
    asked.push_back({static_cast<size_t>(r.offset()), static_cast<size_t>(r.size())});
  }
  return advise(get_or_create_generation(obj),
                obj.shared_from_this(),
                asked,
                std::max<size_t>(1, _io_ctx->min_alignment_requirement()),
                _io_ctx->merge_gap_size(),
                gpu_id,
                eviction_priority);
}

cache_handle fs_cache::fadvise(file::file_identity const& file,
                               std::span<range const> ranges,
                               int gpu,
                               std::size_t alignment,
                               std::size_t gap,
                               std::uint8_t eviction_priority)
{
  if (!_armed) { return cache_handle(); }
  return advise(
    get_or_create_generation(
      file.id.cache_key(file.uri), file.uri, static_cast<std::size_t>(file.id.size), nullptr),
    nullptr,
    ranges,
    std::max<std::size_t>(1, alignment),
    gap,
    gpu >= 0 ? std::optional<int>{gpu} : std::nullopt,
    eviction_priority);
}

cache_handle fs_cache::advise(std::shared_ptr<cache_generation> generation,
                              std::shared_ptr<const io_object> obj,
                              std::span<range const> ranges,
                              std::size_t alignment,
                              std::size_t gap,
                              std::optional<int> gpu_id,
                              std::uint8_t eviction_priority)
{
  auto& file               = *generation;
  auto const size          = file.file_size;
  const size_t chunk_bytes = _chunk_size;

  // Normalise the request set to what the backend actually addresses BEFORE
  // mapping it onto chunks.
  //
  // Widen each range to the backend's alignment (a page for an O_DIRECT file, a
  // single byte for an object store), then fuse ranges close enough that
  // bridging the gap beats issuing a second request.  Doing it here, once, is
  // what stops a chunk being touched by several small ranges anchored to
  // opposite edges -- `merge` folds those to a whole-chunk fill, and the whole
  // chunk is then read to serve a few kilobytes.
  std::vector<std::pair<size_t, size_t>> spans;  // [lo, hi), aligned and EOF-clamped
  spans.reserve(ranges.size());
  for (const auto& r : ranges) {
    auto const lo = r.offset;
    if (r.size == 0 || lo >= size) { continue; }

    auto const logical_size = std::min(r.size, size - lo);
    auto const logical_hi   = lo + logical_size;
    auto const aligned_lo   = lo - (lo % alignment);
    auto aligned_hi         = logical_hi;
    if (auto const remainder = aligned_hi % alignment; remainder != 0) {
      auto const delta = alignment - remainder;
      aligned_hi       = delta > size - aligned_hi ? size : aligned_hi + delta;
    }
    if (aligned_hi > aligned_lo) { spans.emplace_back(aligned_lo, aligned_hi); }
  }
  std::ranges::sort(spans);

  std::vector<std::pair<size_t, size_t>> merged;
  merged.reserve(spans.size());
  for (auto const& [lo, hi] : spans) {
    // `<=` so exactly-adjacent ranges fuse even at gap 0.
    if (!merged.empty() && (lo <= merged.back().second || lo - merged.back().second <= gap)) {
      merged.back().second = std::max(merged.back().second, hi);
    } else {
      merged.emplace_back(lo, hi);
    }
  }

  // Enumerate the chunk-aligned positions the merged ranges touch, together
  // with the extent each one is actually wanted for.  Still derived from the
  // ranges rather than a chunk-aligned coalesce of them: coalescing to chunk
  // granularity would pull in whole chunks that no range touches, and since
  // every chunk issues its own IO segment sized to its extent, those chunks
  // would be pure over-read.
  std::vector<std::pair<size_t, chunk_fill>> wanted;
  for (auto const& [lo, hi] : merged) {
    auto off = (lo / chunk_bytes) * chunk_bytes;
    while (off < hi) {
      wanted.emplace_back(off, needed_fill(off, chunk_bytes, lo, hi));
      if (chunk_bytes > std::numeric_limits<size_t>::max() - off) { break; }
      off += chunk_bytes;
    }
  }
  std::ranges::sort(wanted, {}, [](auto const& w) { return w.first; });

  // Collapse to unique offsets, folding the extents of ranges that share a chunk.
  std::vector<size_t> chunk_offsets;  // sorted, unique, chunk-aligned
  std::vector<chunk_fill> desired;    // index-parallel with chunk_offsets
  chunk_offsets.reserve(wanted.size());
  desired.reserve(wanted.size());
  for (auto const& [off, fill] : wanted) {
    if (!chunk_offsets.empty() && chunk_offsets.back() == off) {
      desired.back() = merge(desired.back(), fill);
    } else {
      chunk_offsets.push_back(off);
      desired.push_back(fill);
    }
  }

  prefetch_request req;
  req.obj        = std::move(obj);
  req.producer   = std::make_shared<producer_stage>();
  req.consumer   = std::make_shared<consumer_stage>();
  req.failure    = std::make_shared<prefetch_failure_slot>();
  req.generation = generation;
  req.timestamp  = _ticker.load(std::memory_order_relaxed);

  // Until the evictor owns the request, this guard owns every subscription
  // acquired for it: a failure part-way through acquisition, allocating the
  // request or enqueueing it drops each one exactly once.  `generation` keeps
  // the recorded chunks alive until the rollback completes.
  auto subscribed = std::make_shared<std::vector<cached_chunk*>>();
  struct subscription_rollback {
    std::vector<cached_chunk*> const& chunks;
    bool committed = false;
    ~subscription_rollback()
    {
      if (committed) { return; }
      for (auto* chunk : chunks) {
        if (chunk != nullptr) { chunk->state.drop_subscriber(); }
      }
    }
  } rollback{*subscribed};
  auto& chunks_to_fetch = *subscribed;
  file.subscribe_chunks(chunk_offsets, desired, chunks_to_fetch, &_before_chunk_materialise);
  // Offsets past EOF have no slot.  Drop them while keeping the requested
  // extents index-parallel, reusing the normalized extents instead of
  // allocating a second per-chunk vector.
  std::size_t count = 0;
  for (std::size_t i = 0; i < chunks_to_fetch.size(); ++i) {
    if (!chunks_to_fetch[i]) continue;
    chunks_to_fetch[count] = chunks_to_fetch[i];
    desired[count++]       = desired[i];
  }
  chunks_to_fetch.resize(count);
  desired.resize(count);
  // Raise (never lower) the eviction priority of every chunk this request names. A reclaim that
  // races this clears it; prepare raises it again when it attaches the refill's buffers.
  for (auto* c : chunks_to_fetch) {
    c->raise_eviction_priority(eviction_priority);
  }
  req.eviction_priority = eviction_priority;
  req.required_fills    = std::make_shared<const std::vector<chunk_fill>>(std::move(desired));
  req.chunks            = subscribed;
  // Prefer the target GPU's node, then the node that initiated the prefetch.
  if (gpu_id && _topology_index) { req.preferred_numa = _topology_index->numa_node_of(*gpu_id); }

  if (req.preferred_numa < 0) req.preferred_numa = current_numa_node();
  std::ignore              = req.producer->mark_queued();
  prefetch_request tracked = req;
  tracked.obj.reset();
  if (_before_request_enqueue) { _before_request_enqueue(); }
  if (!_eviction_queue.enqueue(cache_request{std::move(tracked)})) { throw std::bad_alloc(); }
  rollback.committed = true;  // The evictor now owns exactly one release per subscription.

  return cache_handle(std::move(req), std::move(generation));
}

prepare_result fs_cache::prepare_request(prefetch_request& req, bool wait_for_eviction)
{
  // Never allocate for a request the consumer has already moved past.  A request
  // is handed to the evictor when it is created, and once its consumer disposes
  // the evictor releases its subscriber references and retires it from the
  // batch -- so buffers attached after that point are named by nothing, and
  // nothing will ever reclaim them.  Abandon instead: terminal and notified, so
  // no waiter is stranded on the transient `preparing` stage.
  if (!req.chunks || req.has_fallen_behind()) {
    req.producer->mark_abandoned();
    return prepare_result::fallen_behind;
  }

  auto const producer_state = req.producer->get();
  if (producer_state >= producer_stage::prepared && producer_state != producer_stage::abandoned) {
    return prepare_result::prepared;
  }
  if (producer_state != producer_stage::queued) { return prepare_result::unavailable; }

  std::ignore        = _completion_poll.drain_all();
  auto const& chunks = *req.chunks;
  // A reclaim since this request raised its chunks cleared their priority. Raise them again on
  // every path that leaves the request retryable, so a refill of a range this request named, by
  // this request or by another, keeps the priority even if this request is never retried.
  auto const restore_eviction_priority = [&] {
    for (auto* c : chunks) {
      c->raise_eviction_priority(req.eviction_priority);
    }
  };

  auto n_chunks_needed = static_cast<std::size_t>(std::ranges::count_if(
    chunks, [](cached_chunk* c) { return c->state.get_state() == chunk_state::empty; }));

  int numa_allocated = req.preferred_numa;
  auto buffers       = _pool->allocate_bulk(n_chunks_needed, numa_allocated);
  if (buffers.size() != n_chunks_needed) {
    auto const shortage = n_chunks_needed - buffers.size();
    if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
    if (!wait_for_eviction) {
      // Get reclamation moving without stalling the scan-input constructor.
      // Keep the completion so a readahead retry can wait for this pass
      // instead of enqueueing a duplicate demand for the same shortfall.
      if ((!req.pending_eviction || req.pending_eviction->try_wait()) &&
          !_shutting_down.load(std::memory_order_acquire)) {
        auto processed = std::make_shared<std::latch>(1);
        if (_eviction_queue.enqueue(
              cache_request{eviction_request{shortage * _chunk_size, processed}})) {
          req.pending_eviction = std::move(processed);
        }
      }
      restore_eviction_priority();
      return prepare_result::allocation_failed;
    }

    // Wait until the evictor has completed a pass for this shortfall before
    // retrying. The producer stays queued throughout, so memory pressure never
    // makes the request terminal.
    if (req.has_fallen_behind()) {
      req.producer->mark_abandoned();
      return prepare_result::fallen_behind;
    }
    if (req.pending_eviction) {
      req.pending_eviction->wait();
      req.pending_eviction.reset();
    } else {
      evict_sync(shortage * _chunk_size);
    }
    if (req.has_fallen_behind()) {
      req.producer->mark_abandoned();
      return prepare_result::fallen_behind;
    }

    numa_allocated = req.preferred_numa;
    buffers        = _pool->allocate_bulk(n_chunks_needed, numa_allocated);
    if (buffers.size() != n_chunks_needed) {
      if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
      restore_eviction_priority();
      return prepare_result::allocation_failed;
    }
  }

  // Allocation and synchronous eviction can take long enough for the consumer
  // to reach this split. Recheck immediately before attaching.
  if (req.has_fallen_behind()) {
    if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }
    req.producer->mark_abandoned();
    return prepare_result::fallen_behind;
  }

  for (auto* c : chunks) {
    if (buffers.empty()) { break; }
    if (c->state.mark_queued()) {
      auto* buffer = buffers.back();
      buffers.pop_back();
      c->data = reinterpret_cast<uint8_t*>(buffer);
      // Before mark_allocated(): its release publishes the node with the buffer.
      c->numa_node.store(numa_allocated, std::memory_order_relaxed);
      if (!c->state.mark_allocated()) {
        // Hand the buffer back with the chunk describing itself as holding
        // nothing: `data` is only ever written under `queued`, so a chunk left
        // there pointing at a freed buffer would never be corrected.
        c->data = nullptr;
        c->numa_node.store(-1, std::memory_order_relaxed);
        buffers.push_back(buffer);
      }
    }
  }

  if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa_allocated); }

  // The count above and this walk are not atomic against the evictor or a
  // reclaim: a chunk still `evicting` when the shortfall was sized may be
  // `empty` by the time the loop reaches it and take a buffer meant for
  // another, so the request can come out of the loop short.  It may instead
  // come back `allocated` or `cached` with its own buffer (a NUMA-scoped
  // reclaim undid a claim on another node's buffer), or still be `evicting` at
  // the check below, which then fails the request retryably.  Publishing a
  // short request anyway would promise buffers it does not have -- the
  // prefetch would claim nothing, settle `ready`, and the consumer would pay
  // for every chunk as a miss.
  if (_before_prepare_publish) { _before_prepare_publish(); }
  // Before the check: a request that comes out short has still attached buffers, and the chunks
  // it lost to a reclaim are empty and will be refilled.
  restore_eviction_priority();
  if (!all_chunks_have_buffers(chunks)) { return prepare_result::allocation_failed; }

  // Only now is there something to publish, so only now does the producer enter
  // the `preparing` window: every path above leaves it `queued` and retryable,
  // which is what `allocation_failed` promises its caller.
  if (!req.producer->mark_preparing()) {
    auto const state = req.producer->get();
    return state >= producer_stage::prepared && state != producer_stage::abandoned
             ? prepare_result::prepared
             : prepare_result::unavailable;
  }

  std::ignore = req.producer->mark_prepared();
  return prepare_result::prepared;
}

std::shared_ptr<cache_generation> fs_cache::generation_for(const io_object& obj,
                                                           cache_handle* handle) const
{
  if (handle != nullptr && *handle && handle->_generation) { return handle->_generation; }
  // Built before the lock: identity() is virtual and the key allocates, and
  // writers of the map wait behind this shared lock.
  auto const key = obj.identity_cache_key();
  std::shared_lock lk(_map_mtx);
  auto const it = _file_cache.find(key);
  return it == _file_cache.end() ? nullptr : it->second;
}

std::vector<cached_chunk*> fs_cache::ranges_in_cache(cache_generation const* generation,
                                                     size_t offset,
                                                     size_t size,
                                                     coverage_policy policy,
                                                     cache_handle* handle) const
{
  auto chunks = ranges_in_handle(offset, size, policy, handle);
  if (!chunks.empty()) { return chunks; }
  if (generation == nullptr) { return {}; }
  return generation->fetch_chunks(offset, size, policy);
}

std::vector<cached_chunk*> fs_cache::ranges_in_handle(std::size_t offset,
                                                      std::size_t size,
                                                      coverage_policy policy,
                                                      cache_handle* handle) const
{
  if (handle == nullptr || !*handle) { return {}; }
  auto requested = handle->chunks();
  if (!requested) { return {}; }
  return find_entry(*requested, offset, size, policy, _chunk_size);
}

void fs_cache::await_inflight_prefetch(const io_object& obj,
                                       std::span<const slice> requests,
                                       cache_handle* handle) const
{
  if (handle == nullptr || !*handle) { return; }

  for (auto const& raw : requests) {
    if (raw.size() == 0 || raw.dst == nullptr || raw.offset() >= obj.size()) { continue; }
    auto const request_size = std::min(raw.size(), obj.size() - raw.offset());
    auto const chunks =
      ranges_in_handle(raw.offset(), request_size, coverage_policy::partial, handle);
    auto const has_loading_chunk = std::ranges::any_of(chunks, [](cached_chunk const* chunk) {
      return chunk->state.get_state() == chunk_state::loading;
    });
    if (has_loading_chunk && handle->is_prefetch_in_flight()) {
      // The prefetch runs on the low tier.  This demand read now waits on it,
      // but the reactor's bounded low service (uring::config::
      // low_service_interval) keeps it progressing even while other high
      // requests keep arriving, so the wait is bounded.
      auto const wait_start = std::chrono::steady_clock::now();
      std::ignore           = handle->wait_until_ready();
      auto const waited     = std::chrono::steady_clock::now() - wait_start;
      handle->_demand_wait_ns.fetch_add(
        static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count()),
        std::memory_order_relaxed);
      return;
    }
  }
}

std::vector<staged_extent> fs_cache::pin_resident(const io_object& obj,
                                                  std::span<const range> ranges)
{
  /// A read pin on one chunk, with what keeps the chunk and the cache's memory in place.
  struct chunk_pin {
    chunk_pin(std::shared_ptr<cache_generation> owner,
              std::shared_ptr<exec::completion_controller::slot> in_flight) noexcept
      : lifetime(std::move(in_flight)), generation(std::move(owner))
    {
    }
    chunk_pin(chunk_pin const&)            = delete;
    chunk_pin& operator=(chunk_pin const&) = delete;
    ~chunk_pin()
    {
      if (chunk != nullptr) { chunk->state.release_read(); }
    }

    cached_chunk* chunk{nullptr};  ///< set once the pin is taken
    // Released last (members go in reverse order): the cache's teardown waits for it, and by
    // then neither the pin nor this reference to the generation is left.
    std::shared_ptr<exec::completion_controller::slot> lifetime;
    std::shared_ptr<cache_generation> generation;
  };

  std::vector<staged_extent> out;
  auto admission = acquire_inflight_io();
  if (!admission) { return out; }
  auto const lifetime   = std::make_shared<exec::completion_controller::slot>(std::move(admission));
  auto const generation = generation_for(obj, nullptr);
  if (generation == nullptr) { return out; }

  std::size_t pinned = 0;
  for (auto const& raw : ranges) {
    if (raw.empty() || raw.offset >= obj.size()) { continue; }
    range const wanted{raw.offset, std::min(raw.size, obj.size() - raw.offset)};
    auto const chunks =
      generation->fetch_chunks(wanted.offset, wanted.size, coverage_policy::partial);
    for (auto* chunk : chunks) {
      range const needed = intersect(wanted, range{chunk->offset, _chunk_size});
      if (needed.empty()) { continue; }
      // Everything that can throw comes before the pin, so a pin is never left behind.
      auto pin = std::make_shared<chunk_pin>(generation, lifetime);
      out.emplace_back();
      if (!chunk->state.try_pin_covering(chunk->offset, _chunk_size, needed.offset, needed.end())) {
        out.pop_back();
        continue;
      }
      pin->chunk     = chunk;
      auto& extent   = out.back();
      extent.file    = needed;
      extent.status  = extent_status::valid;
      extent.storage = owned_span{
        chunk->data + (needed.offset - chunk->offset),
        needed.size,
        std::move(pin),
        storage_placement{
          storage_kind::host_pinned, chunk->numa_node.load(std::memory_order_relaxed), -1}};
      ++pinned;
    }
  }
  _counters.hits.fetch_add(pinned, std::memory_order_relaxed);
  return out;
}

#ifdef CUCASCADE_HAS_LEGACY_IO
exec::semi_future<std::size_t> fs_cache::host_read_async(const io_object& obj,
                                                         size_t offset,
                                                         size_t size,
                                                         uint8_t* dst,
                                                         cache_handle* handle,
                                                         io_req_hint hint)
{
  if (size == 0) { return exec::make_semi_future<std::size_t>(0); }
  if (dst == nullptr) {
    return exec::make_semi_future<std::size_t>(
      std::make_exception_ptr(std::invalid_argument("host read destination is null")));
  }
  if (offset >= obj.size()) { return exec::make_semi_future<std::size_t>(0); }
  size = std::min(size, obj.size() - offset);
  slice request{offset, size, dst};
  return host_read_ranges_async(obj, std::span<slice const>{&request, 1}, handle, hint);
}

std::size_t fs_cache::host_read(const io_object& obj,
                                size_t offset,
                                size_t size,
                                uint8_t* dst,
                                cache_handle* handle,
                                io_req_hint hint)
{
  auto future = host_read_async(obj, offset, size, dst, handle, hint);
  return std::move(future).get();
}

exec::semi_future<std::size_t> fs_cache::host_read_ranges_async(const io_object& obj,
                                                                std::span<const slice> requests,
                                                                cache_handle* handle,
                                                                io_req_hint hint)
{
  if (requests.empty()) { return exec::make_semi_future<std::size_t>(0); }

  struct hit_copy {
    cached_chunk* chunk;
    range requested;
    std::uint8_t* dst;
  };

  std::vector<cached_chunk*> claimed;
  std::vector<hit_copy> hits;
  std::shared_ptr<cache_generation> generation;
  try {
    std::ignore = _completion_poll.drain_all();
    await_inflight_prefetch(obj, requests, handle);
    std::vector<prepared_io_slice> prepared;
    std::size_t logical_bytes = 0;
    std::size_t n_hits        = 0;
    std::size_t n_loads       = 0;
    std::size_t n_misses      = 0;
    auto admission            = acquire_inflight_io();
    if (!admission) { throw std::runtime_error("fs_cache is shutting down"); }
    auto lifetime     = std::make_shared<exec::completion_controller::slot>(std::move(admission));
    generation        = generation_for(obj, handle);
    auto const fusion = _io_ctx->read_fusion();

    for (auto const& raw : requests) {
      if (raw.size() == 0) { continue; }
      if (raw.dst == nullptr) { throw std::invalid_argument("host readv destination is null"); }
      if (raw.offset() >= obj.size()) { continue; }
      auto const request_size = std::min(raw.size(), obj.size() - raw.offset());
      if (request_size > std::numeric_limits<std::size_t>::max() - logical_bytes) {
        throw std::overflow_error("host cache read byte count overflow");
      }
      logical_bytes += request_size;

      auto const range_hint = hint.for_host_range(raw.preferred_numa);
      range const request_rng{raw.offset(), request_size};
      auto chunks = ranges_in_cache(
        generation.get(), request_rng.offset, request_rng.size, coverage_policy::partial, handle);
      std::size_t ci       = 0;
      auto const first     = (request_rng.offset / _chunk_size) * _chunk_size;
      auto const last      = ((request_rng.end() - 1) / _chunk_size) * _chunk_size;
      auto const positions = ((last - first) / _chunk_size) + 1;

      // Consecutive positions of one kind share a slice, up to `slice_cap` bytes (0: never):
      // their file ranges and their destinations in `raw.dst` are both contiguous.  A run
      // ends at a resident position and where loads and misses meet, because the two kinds
      // read into different memory.
      auto const slice_cap = fusion.enabled() ? fusion.slice_bytes(request_size) : std::size_t{0};
      std::vector<cached_chunk*> load_run;
      range load_rng{};
      std::uint8_t* load_dst = nullptr;
      io_req_hint load_hint{};
      bool miss_open  = false;
      auto flush_load = [&] {
        if (load_run.empty()) { return; }
        auto completion = std::make_shared<prepared_io_completion>(
          [this, needed = load_rng, piece_dst = load_dst, lifetime](
            std::span<cached_chunk* const> completed, bool host_ok) noexcept {
            std::ignore = lifetime;
            if (!host_ok) {
              for (auto* current : completed) {
                std::ignore = current->state.mark_load_failed();
              }
              return;
            }
            for (auto* current : completed) {
              auto const copy_rng = intersect(needed, range{current->offset, _chunk_size});
              if (!copy_rng.empty()) {
                std::memcpy(piece_dst + (copy_rng.offset - needed.offset),
                            current->data + (copy_rng.offset - current->offset),
                            copy_rng.size);
              }
            }
            for (auto* current : completed) {
              std::ignore = current->state.mark_cached();
            }
          });
        prepared_io_slice io_slice{load_rng, host_buffer{std::move(load_run)}};
        load_run                = {};
        io_slice.min_read_bytes = fusion.enabled() ? _chunk_size : std::size_t{0};
        io_slice.hint           = load_hint;
        io_slice.on_complete    = std::move(completion);
        prepared.push_back(std::move(io_slice));
      };

      for (std::size_t position = 0; position < positions; ++position) {
        auto const off = first + position * _chunk_size;
        while (ci < chunks.size() && chunks[ci]->offset < off) {
          ++ci;
        }
        cached_chunk* chunk =
          ci < chunks.size() && chunks[ci]->offset == off ? chunks[ci] : nullptr;
        range const needed = intersect(request_rng, range{off, _chunk_size});
        auto* piece_dst    = raw.dst + (needed.offset - request_rng.offset);

        if (chunk != nullptr &&
            chunk->state.try_pin_covering(off, _chunk_size, needed.offset, needed.end())) {
          hits.push_back(hit_copy{chunk, needed, piece_dst});
          flush_load();
          miss_open = false;
          ++n_hits;
          continue;
        }

        chunk_fill fill;
        if (chunk != nullptr && _io_ctx->supports_vector_host_read() &&
            chunk->state.take_loading_merging(
              needed_fill(off, _chunk_size, needed.offset, needed.end()), fill)) {
          claimed.push_back(chunk);
          auto piece_hint = range_hint;
          if (piece_hint.preferred_numa < 0) {
            piece_hint.preferred_numa = chunk->numa_node.load(std::memory_order_relaxed);
          }
          if (!load_run.empty() &&
              (load_rng.size + needed.size > slice_cap || needed.offset != load_rng.end() ||
               piece_hint.preferred_numa != load_hint.preferred_numa)) {
            flush_load();
          }
          if (load_run.empty()) {
            load_rng  = needed;
            load_dst  = piece_dst;
            load_hint = piece_hint;
          } else {
            load_rng.size += needed.size;
          }
          load_run.push_back(chunk);
          miss_open = false;
          ++n_loads;
          continue;
        }

        flush_load();
        if (miss_open && prepared.back().rng.size + needed.size <= slice_cap) {
          prepared.back().rng.size += needed.size;
        } else {
          prepared.emplace_back(needed, host_buffer{piece_dst});
          prepared.back().hint           = range_hint;
          prepared.back().min_read_bytes = fusion.enabled() ? _chunk_size : std::size_t{0};
          miss_open                      = true;
        }
        ++n_misses;
      }
      flush_load();
    }

    bool const has_backend = !prepared.empty();
    exec::semi_future<std::size_t> result_future;
    if (has_backend) {
      auto coordinator = std::make_shared<grouped_coordinator>(logical_bytes, 1);
      result_future    = coordinator->get_future();
      size_terminal terminal{
        [coordinator, owner = generation](exec::try_t<std::size_t>&& result) mutable noexcept {
          owner.reset();
          if (result.has_exception()) {
            coordinator->report_error(std::move(result).exception());
          } else {
            coordinator->on_complete();
          }
        }};

      auto io_future = _io_ctx->host_device_readv_async_io(obj, std::move(prepared));
      claimed.clear();
      std::move(io_future).install_callback(std::move(terminal));
    } else {
      claimed.clear();
    }

    // Dispatch first, then satisfy resident pieces while the backend is already
    // filling the misses. A read pin keeps each source stable for the memcpy.
    for (auto const& copy : hits) {
      std::memcpy(copy.dst,
                  copy.chunk->data + (copy.requested.offset - copy.chunk->offset),
                  copy.requested.size);
      copy.chunk->state.release_read();
    }
    hits.clear();

    _counters.hits.fetch_add(n_hits, std::memory_order_relaxed);
    _counters.h2d.fetch_add(n_loads, std::memory_order_relaxed);
    _counters.misses.fetch_add(n_misses, std::memory_order_relaxed);

    if (has_backend) { return result_future; }
    return exec::make_semi_future<std::size_t>(logical_bytes);
  } catch (...) {
    for (auto const& copy : hits) {
      copy.chunk->state.release_read();
    }
    for (auto* chunk : claimed) {
      std::ignore = chunk->state.mark_load_failed();
    }
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }
}

exec::semi_future<std::size_t> fs_cache::device_read_async(const io_object& obj,
                                                           size_t offset,
                                                           size_t size,
                                                           uint8_t* dst,
                                                           ::cuda::stream_ref stream,
                                                           cache_handle* handle,
                                                           io_priority priority)
{
  if (size == 0) { return exec::make_semi_future<std::size_t>(0); }
  if (dst == nullptr) {
    return exec::make_semi_future<std::size_t>(
      std::make_exception_ptr(std::invalid_argument("device read destination is null")));
  }
  if (offset >= obj.size()) { return exec::make_semi_future<std::size_t>(0); }
  size = std::min(size, obj.size() - offset);
  slice request{offset, size, dst};
  return device_read_ranges_async(
    obj, std::span<slice const>{&request, 1}, stream, handle, priority);
}

exec::semi_future<std::size_t> fs_cache::device_read_ranges_async(
  const io_object& obj,
  std::span<const io::slice> requests,
  ::cuda::stream_ref stream,
  cache_handle* handle,
  io_priority priority)
{
  if (requests.empty()) { return exec::make_semi_future<std::size_t>(0); }
  // Pin null to legacy semantics before the read crosses a thread boundary.
  if (stream.get() == nullptr) { stream = ::cuda::stream_ref{cudaStreamLegacy}; }

  bool const cache_while_reading = _io_ctx->supports_host_to_device_read();
  int device_id                  = -1;
  std::optional<rmm::cuda_set_device_raii> device_guard;

  std::vector<cached_chunk*> pinned;
  std::vector<cached_chunk*> claimed;
  cucascade::cuda::device_copy_batch cached_copies;
  std::vector<prepared_io_slice> prepared;
  std::vector<device_piece> pieces;
  auto const fusion         = _io_ctx->read_fusion();
  std::size_t logical_bytes = 0;
  std::size_t reads         = 0;
  std::size_t hits          = 0;
  std::size_t loads         = 0;
  std::size_t misses        = 0;

  std::shared_ptr<exec::completion_controller::slot> lifetime;
  std::shared_ptr<cache_generation> generation;
  std::shared_ptr<prepared_io_completion> completion;
  std::shared_ptr<cached_copy_retirement> retirement;
  std::shared_ptr<grouped_coordinator> coordinator;
  exec::semi_future<std::size_t> result_future;
  size_terminal backend_terminal;
  bool has_backend{false};
  bool has_cached{false};

  try {
    std::ignore = _completion_poll.drain_all();
    await_inflight_prefetch(obj, requests, handle);
    auto admission = acquire_inflight_io();
    if (!admission) { throw std::runtime_error("fs_cache is shutting down"); }
    lifetime   = std::make_shared<exec::completion_controller::slot>(std::move(admission));
    generation = generation_for(obj, handle);
    completion = std::make_shared<prepared_io_completion>(
      [lifetime](std::span<cached_chunk* const> completed, bool host_ok) noexcept {
        std::ignore = lifetime;
        publish_chunk_fill(completed, host_ok);
      });
    for (auto const& raw : requests) {
      if (raw.size() == 0) { continue; }
      if (raw.dst == nullptr) { throw std::invalid_argument("device readv destination is null"); }
      if (raw.offset() >= obj.size()) { continue; }
      auto const owner = buffer_device(raw.dst, stream);
      if (device_id < 0) {
        device_id = owner;
        device_guard.emplace(rmm::cuda_device_id{owner});
      } else if (device_id != owner) {
        throw std::invalid_argument("cached device read ranges must share one stream device");
      }
      auto const request_size = std::min(raw.size(), obj.size() - raw.offset());
      if (request_size > std::numeric_limits<std::size_t>::max() - logical_bytes) {
        throw std::overflow_error("device cache read byte count overflow");
      }
      logical_bytes += request_size;
      ++reads;

      range const request_rng{raw.offset(), request_size};
      auto chunks = ranges_in_cache(
        generation.get(), request_rng.offset, request_rng.size, coverage_policy::partial, handle);
      std::size_t ci       = 0;
      auto const first     = (request_rng.offset / _chunk_size) * _chunk_size;
      auto const last      = ((request_rng.end() - 1) / _chunk_size) * _chunk_size;
      auto const positions = ((last - first) / _chunk_size) + 1;

      for (std::size_t position = 0; position < positions; ++position) {
        auto const off = first + position * _chunk_size;
        while (ci < chunks.size() && chunks[ci]->offset < off) {
          ++ci;
        }
        cached_chunk* chunk =
          ci < chunks.size() && chunks[ci]->offset == off ? chunks[ci] : nullptr;
        range const needed = intersect(request_rng, range{off, _chunk_size});
        auto* device_dst   = raw.dst + (needed.offset - request_rng.offset);

        if (chunk != nullptr &&
            chunk->state.try_pin_covering(off, _chunk_size, needed.offset, needed.end())) {
          pinned.push_back(chunk);
          cached_copies.add(device_dst, chunk->data + (needed.offset - chunk->offset), needed.size);
          // A resident piece issues no IO, but it ends the run on either side of it.
          if (fusion.enabled()) { pieces.push_back({needed, nullptr, nullptr, reads}); }
          ++hits;
          continue;
        }

        chunk_fill fill;
        if (cache_while_reading && chunk != nullptr &&
            chunk->state.take_loading_merging(
              needed_fill(off, _chunk_size, needed.offset, needed.end()), fill)) {
          claimed.push_back(chunk);
          pieces.push_back({needed, device_dst, chunk, reads});
          ++loads;
          continue;
        }

        pieces.push_back({needed, device_dst, nullptr, reads});
        ++misses;
      }
    }

    build_device_slices(pieces,
                        fusion,
                        _io_ctx->merge_gap_size(),
                        _chunk_size,
                        stream,
                        device_id,
                        completion,
                        prepared);

    has_backend = !prepared.empty();
    has_cached  = !pinned.empty();
    auto const task_count =
      static_cast<std::size_t>(has_backend) + static_cast<std::size_t>(has_cached);
    if (task_count != 0) {
      coordinator   = std::make_shared<grouped_coordinator>(logical_bytes, task_count);
      result_future = coordinator->get_future();
      if (has_backend) {
        backend_terminal = size_terminal{
          [coordinator, owner = generation](exec::try_t<std::size_t>&& result) mutable noexcept {
            owner.reset();
            if (result.has_exception()) {
              coordinator->report_error(std::move(result).exception());
            } else {
              coordinator->on_complete();
            }
          }};
      }

      if (has_cached) {
        retirement              = std::make_shared<cached_copy_retirement>();
        retirement->pins        = std::move(pinned);
        retirement->generation  = generation;
        retirement->lifetime    = lifetime;
        retirement->coordinator = coordinator;

        exec::invocable<void()> completion_task{
          [this, retirement]() noexcept { wait_for_retirement(*retirement); }};
        _completion_waiters.schedule(std::move(completion_task));
      }
    }
  } catch (...) {
    for (auto* chunk : pinned) {
      chunk->state.release_read();
    }
    for (auto* chunk : claimed) {
      std::ignore = chunk->state.mark_load_failed();
    }
    return exec::make_semi_future<std::size_t>(std::current_exception());
  }

  _counters.n_reads.fetch_add(reads, std::memory_order_relaxed);
  _counters.hits.fetch_add(hits, std::memory_order_relaxed);
  _counters.h2d.fetch_add(loads, std::memory_order_relaxed);
  _counters.misses.fetch_add(misses, std::memory_order_relaxed);

  if (has_backend) {
    auto const resolved = resolve_priority(priority, io_priority::high);
    for (auto& io_slice : prepared) {
      io_slice.hint.priority = resolved;
    }
    auto io_future = _io_ctx->host_device_readv_async_io(obj, std::move(prepared));
    // From this point the prepared-slice callbacks own every loading transition.
    claimed.clear();
    std::move(io_future).install_callback(std::move(backend_terminal));
  } else {
    claimed.clear();
  }

  if (has_cached) { retire_pins_after_stream(stream, cached_copies, std::move(retirement)); }

  if (has_backend || has_cached) { return result_future; }
  return exec::make_semi_future<std::size_t>(logical_bytes);
}
#endif  // CUCASCADE_HAS_LEGACY_IO

void fs_cache::poll_event_retirements() noexcept
{
  // One at a time, settled outside the lock: settling resolves the read's
  // future, whose continuations may issue more reads.
  for (;;) {
    std::shared_ptr<cached_copy_retirement> ready;
    cudaError_t status = cudaSuccess;
    {
      std::lock_guard lock(_event_retirements_mutex);
      for (auto& entry : _event_retirements) {
        status = entry->copies_done->query_raw_status();
        if (status == cudaErrorNotReady) continue;
        ready = std::move(entry);
        entry = std::move(_event_retirements.back());
        _event_retirements.pop_back();
        break;
      }
    }
    if (ready == nullptr) return;
    if (status != cudaSuccess) std::ignore = cudaGetLastError();
    ready->finish(status);
  }
}

void fs_cache::wait_for_retirement(cached_copy_retirement& retirement) noexcept
{
  retirement.published.wait();
  if (retirement.copies_done == nullptr) {
    retirement.wait_and_finish(_completion_poll);
    return;
  }
  // Poll rather than block on this request's event: a held stream would keep
  // this waiter, and with it every request queued behind it, from settling
  // reads whose copies are done.
  constexpr auto poll_interval = std::chrono::microseconds{50};
  while (!retirement.finished.load(std::memory_order_acquire)) {
    poll_event_retirements();
    if (retirement.finished.load(std::memory_order_acquire)) return;
    std::ignore = _completion_poll.drain_all();
    std::this_thread::sleep_for(poll_interval);
  }
}

void fs_cache::retire_pins_after_stream(::cuda::stream_ref stream,
                                        cucascade::cuda::device_copy_batch const& copies,
                                        std::shared_ptr<cached_copy_retirement> retirement) noexcept
{
  if (stream.get() == cudaStreamPerThread || stream.get() == cudaStreamLegacy) {
    // Default handles alias streams across threads (PTDS) or devices (legacy).
    // Record on the submitter so another stream cannot retire these pins early.
    std::unique_ptr<cucascade::cuda::cuda_event> done;
    try {
      done = std::make_unique<cucascade::cuda::cuda_event>(cudaEventDisableTiming);
      std::lock_guard lock(_event_retirements_mutex);
      _event_retirements.reserve(_event_retirements.size() + _event_retirements_reserved + 1);
      ++_event_retirements_reserved;
    } catch (...) {
      done.reset();
    }
    cudaError_t status = cudaErrorUnknown;
    if (done != nullptr) {
      try {
        status = copies.enqueue(stream);
      } catch (...) {
        status = cudaErrorUnknown;
      }
      if (status == cudaSuccess) { status = cudaEventRecord(done->get(), stream.get()); }
      {
        std::lock_guard lock(_event_retirements_mutex);
        --_event_retirements_reserved;
        if (status == cudaSuccess) {
          retirement->copies_done = std::move(done);
          _event_retirements.push_back(retirement);  // within the reserved capacity
        }
      }
      if (status == cudaSuccess) {
        retirement->signal_published();
        return;
      }
    } else {
      // No event: run the copies and wait for them on this thread.
      try {
        status = copies.enqueue(stream);
      } catch (...) {
        status = cudaErrorUnknown;
      }
    }
    // Copies may be queued without an event to wait on: synchronize before the
    // pins go.
    auto const sync = cudaStreamSynchronize(stream.get());
    std::ignore     = cudaGetLastError();
    retirement->finish(status == cudaSuccess ? sync : status);
    retirement->signal_published();
    return;
  }

  exec::retire_lane* lane = nullptr;
  try {
    lane = &_completion_poll.lane_for(stream.get());
  } catch (...) {
    // Registration is bounded. If it cannot accept another stream, preserve
    // correctness with one blocking synchronization rather than losing pins.
  }

  if (lane == nullptr) {
    cudaError_t status = cudaErrorUnknown;
    try {
      status = copies.enqueue(stream);
      if (status == cudaSuccess) { status = cudaStreamSynchronize(stream.get()); }
    } catch (...) {
      status = cudaErrorUnknown;
    }
    retirement->finish(status);
    retirement->signal_published();
    return;
  }

  try {
    cudaError_t commit_status = cudaSuccess;
    {
      // The submission lock keeps ticket order identical to stream enqueue order.
      auto submission            = lane->begin();
      cudaError_t enqueue_status = cudaErrorUnknown;
      try {
        enqueue_status = copies.enqueue(stream);
      } catch (...) {
        enqueue_status = cudaErrorUnknown;
      }
      submission.on_retire([retirement, enqueue_status](cudaError_t stream_status) noexcept {
        retirement->finish(enqueue_status == cudaSuccess ? stream_status : enqueue_status);
      });
      commit_status = submission.commit();
      retirement->signal_published();
    }
    // Logged once the submission lock is released: a host sink may take its own lock, which
    // another thread may hold while submitting on this lane.
    if (commit_status != cudaSuccess) {
      CUCASCADE_LOG_ERROR("fs_cache: failed to publish cached-copy completion: {}",
                          cudaGetErrorString(commit_status));
    }
  } catch (...) {
    // A failure while staging the retirement may follow partially-enqueued
    // copies. Synchronize before releasing their source pins.
    cudaError_t status = cudaErrorUnknown;
    try {
      status = cudaStreamSynchronize(stream.get());
    } catch (...) {
      status = cudaErrorUnknown;
    }
    retirement->finish(status);
    retirement->signal_published();
  }
}

fs_cache::counters_snapshot fs_cache::sample_counters() const noexcept
{
  // Each counter is monotonic, but these relaxed loads are not one atomic
  // snapshot across counters. Counter writers never take the reporting mutex.
  return {
    _counters.n_reads.load(std::memory_order_relaxed),
    _counters.hits.load(std::memory_order_relaxed),
    _counters.h2d.load(std::memory_order_relaxed),
    _counters.misses.load(std::memory_order_relaxed),
    _counters.evictions.load(std::memory_order_relaxed),
  };
}

std::string fs_cache::format_summary(counters_snapshot const& sample,
                                     counters_snapshot const& baseline)
{
  // Global totals plus the deltas since the baseline (the last closed
  // reporting interval), reported separately.
  return std::format(
    "fs_cache: "
    "global[reads={} hits={} h2d={} miss={} evictions={}] "
    "last_cycle[reads={} hits={} h2d={} miss={} evictions={}]",
    sample.n_reads,
    sample.hits,
    sample.h2d,
    sample.misses,
    sample.evictions,
    sample.n_reads - baseline.n_reads,
    sample.hits - baseline.hits,
    sample.h2d - baseline.h2d,
    sample.misses - baseline.misses,
    sample.evictions - baseline.evictions);
}

std::string fs_cache::summary() const
{
  counters_snapshot sample, baseline;
  {
    std::lock_guard lock(_summary_mutex);
    sample   = sample_counters();
    baseline = _last_reported;
  }
  return format_summary(sample, baseline);
}

std::string fs_cache::prepare_for_query()
{
  counters_snapshot sample, baseline;
  {
    std::lock_guard lock(_summary_mutex);
    sample         = sample_counters();
    baseline       = _last_reported;
    _last_reported = sample;
    _ticker.fetch_add(1, std::memory_order_relaxed);
  }
  // Logging can overlap another refresh. Every log site must use this captured
  // report, never resample counters or advance the baseline after logging.
  auto report = format_summary(sample, baseline);
  CUCASCADE_LOG_TRACE("fs_cache: summary of cache performance {}", report);
  return report;
}

// ===========================================================================

std::size_t fs_cache::claimed_bytes() const noexcept
{
  return _pool ? _pool->total_allocated_bytes() : 0;
}

std::size_t fs_cache::releasable_bytes(std::optional<int> numa_node) const noexcept
{
  return _pool ? (numa_node ? _pool->releasable_bytes(*numa_node) : _pool->releasable_bytes()) : 0;
}

staging_lease fs_cache::lease_staging(std::optional<int> gpu_id) const
{
  if (!_armed || !_pool) { return {}; }
  // The same choice a prefetch request makes for its chunks.
  int numa = -1;
  if (gpu_id && _topology_index) { numa = _topology_index->numa_node_of(*gpu_id); }
  if (numa < 0) { numa = current_numa_node(); }
  return staging_lease{_pool, _pool->arena_numa_for(numa)};
}

std::size_t fs_cache::reserved_staging_bytes() const noexcept
{
  return _pool ? _pool->reserved_staging_bytes() : 0;
}

void fs_cache::evict(std::size_t bytes_to_free)
{
  // Nothing to free, nothing holding memory, or a cache on its way down -- in
  // the last case the evictor is already reclaiming everything it can, and a
  // demand queued behind the stop sentinel would never be looked at.
  if (bytes_to_free == 0 || !_armed || _shutting_down.load(std::memory_order_relaxed)) { return; }
  _eviction_queue.enqueue(cache_request{eviction_request{bytes_to_free, nullptr}});
}

std::size_t fs_cache::reclaim(reclaim_mode mode,
                              std::size_t target_bytes,
                              std::optional<int> numa_node)
{
  if (target_bytes == 0 || !_armed || _shutting_down.load(std::memory_order_acquire)) { return 0; }
  // Whole chunks are the only granularity there is: a target of part of a
  // chunk still costs the whole thing.
  auto const chunk_bytes = std::max<std::size_t>(_chunk_size, 1);
  std::size_t const budget =
    target_bytes / chunk_bytes + static_cast<std::size_t>(target_bytes % chunk_bytes != 0);

  // Snapshot every live generation, current and retired, under the map's
  // shared lock only; the sweep below runs without it.  Holding the owners
  // keeps each generation (and its chunks) alive until the sweep is done.
  std::vector<std::shared_ptr<cache_generation>> generations;
  {
    std::shared_lock lk(_map_mtx);
    for (auto const& [_, family] : _generations_by_path) {
      for (auto const& weak : family) {
        if (auto generation = weak.lock()) { generations.push_back(std::move(generation)); }
      }
    }
  }
  // Retired generations first: no later open can hit their chunks.
  std::ranges::stable_partition(generations, [](auto const& generation) {
    return generation->retired.load(std::memory_order_acquire);
  });

  // idle: mark_evicting(true) spares every chunk a live request still names.
  // forced: mark_evicting(false) also takes those.  Both refuse a chunk that
  // is pinned by a reader or loading, so no in-flight read loses its buffer.
  bool const only_unsubscribed = mode == reclaim_mode::idle;
  std::size_t reclaimed        = 0;
  for (auto const& generation : generations) {
    if (reclaimed >= budget) { break; }
    std::unique_lock elk(generation->mtx);
    reclaimed += reclaim_chunk_buffers(*generation,
                                       *_pool,
                                       only_unsubscribed,
                                       budget - reclaimed,
                                       numa_node,
                                       &_before_reclaim_claim)
                   .reclaimed;
  }
  if (reclaimed > 0) { _counters.evictions.fetch_add(reclaimed, std::memory_order_relaxed); }
  return reclaimed * chunk_bytes;
}

void fs_cache::evict_sync(std::size_t bytes_to_free)
{
  if (bytes_to_free == 0 || !_armed || _shutting_down.load(std::memory_order_acquire)) { return; }
  auto processed = std::make_shared<std::latch>(1);
  if (!_eviction_queue.enqueue(cache_request{eviction_request{bytes_to_free, processed}})) {
    return;
  }
  processed->wait();
}

void fs_cache::drain_and_abandon(request_queue_type& queue) noexcept
{
  cache_request entry;
  while (queue.try_dequeue(entry)) {
    if (auto* req = std::get_if<prefetch_request>(&entry); req != nullptr && *req) {
      req->producer->mark_abandoned();
    } else if (auto* eviction = std::get_if<eviction_request>(&entry);
               eviction != nullptr && eviction->processed != nullptr) {
      eviction->processed->count_down();
    }
    entry = {};
  }
}

prepare_result fs_cache::prepare(cache_handle& handle, bool wait_for_eviction)
{
  if (!handle) { return prepare_result::unavailable; }
  return prepare_request(handle._req, wait_for_eviction);
}

std::size_t fs_cache::pin(cache_handle& handle)
{
  auto& req = handle._req;
  if (!req || !req.chunks || !req.required_fills ||
      req.required_fills->size() != req.chunks->size()) {
    return 0;
  }
  auto const& chunks   = *req.chunks;
  auto const& required = *req.required_fills;
  auto const file_size = handle._generation->file_size;
  // What a fill covers of the file: the last chunk ends with it.
  auto const span_of = [&](chunk_fill fill, cached_chunk const& chunk) {
    auto [lo, hi] = fill_span(fill, chunk.offset, _chunk_size);
    return std::pair{lo, std::min(hi, file_size)};
  };

  if (!handle._held) {
    auto held        = std::make_shared<cache_handle::held>();
    held->generation = handle._generation;
    held->producer   = req.producer;
    held->state.assign(chunks.size(), 0);
    held->pinned.reserve(chunks.size());
    held->hits.reserve(chunks.size());
    held->claimed.reserve(chunks.size());
    held->fills.reserve(chunks.size());
    held->lifetime = acquire_inflight_io();
    handle._held   = std::move(held);
  }
  auto& held = *handle._held;
  // A cache that is shutting down hands out no memory: everything is the caller's to read.
  bool const open = static_cast<bool>(held.lifetime);

  std::size_t missing = 0;
  held.unbacked       = 0;
  bool pinned_more    = false;
  bool claimed_more   = false;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    auto* const chunk = chunks[i];
    if (held.state[i] == 1) { continue; }
    if (held.state[i] == 2) {
      // Claimed by an earlier call and not inserted yet: still the caller's to read.
      continue;
    }
    auto const [lo, hi] = span_of(required[i], *chunk);
    if (lo >= hi) { continue; }
    chunk_fill fill;
    if (open && chunk->state.try_pin_covering(chunk->offset, _chunk_size, lo, hi)) {
      held.state[i] = 1;
      held.pinned.push_back(chunk);
      held.hits.push_back({lo, hi - lo, chunk->data + (lo - chunk->offset)});
      pinned_more = true;
    } else if (open && chunk->state.take_loading(fill)) {
      // The claim's own extent, which other requests may have widened: publishing says that
      // all of it was read.
      auto const [from, to] = span_of(fill, *chunk);
      held.state[i]         = 2;
      held.claimed.push_back(chunk);
      held.fills.push_back({from, to - from, chunk->data + (from - chunk->offset)});
      claimed_more = true;
    } else {
      held.unbacked += hi - lo;
    }
  }
  if (pinned_more) { std::ranges::sort(held.hits, {}, &chunk_view::offset); }
  if (claimed_more) { std::ignore = req.producer->mark_loading(); }
  for (auto const& fill : held.fills) {
    missing += fill.size;
  }
  return missing + held.unbacked;
}

void fs_cache::insert(cache_handle& handle, bool ok) noexcept
{
  if (!handle._held || handle._held->claimed.empty()) { return; }
  auto& held = *handle._held;
  if (!ok) {
    for (std::size_t i = 0; i < held.state.size(); ++i) {
      if (held.state[i] == 2) { held.state[i] = 0; }
    }
    held.fail_claims();
    return;
  }
  for (std::size_t i = 0; i < held.claimed.size(); ++i) {
    // A claim is this handle's alone, so the chunk is still loading.
    if (held.claimed[i]->state.mark_cached_pinned()) {
      held.pinned.push_back(held.claimed[i]);
      held.hits.push_back(held.fills[i]);
    }
  }
  for (auto& state : held.state) {
    if (state == 2) { state = 1; }
  }
  held.claimed.clear();
  held.fills.clear();
  std::ranges::sort(held.hits, {}, &chunk_view::offset);
  std::ignore = handle._req.producer->mark_ready();
}

#ifdef CUCASCADE_HAS_LEGACY_IO
bool fs_cache::prefetch(cache_handle& handle,
                        exec::invocable<void(prefetch_result) noexcept> on_done)
{
  auto& req   = handle._req;
  auto settle = [&on_done](prefetch_result result) {
    on_done(result);
    return false;
  };

  if (!req || req.has_fallen_behind() || !req.chunks) { return settle({}); }
  if (!_io_ctx->supports_vector_host_read()) { return settle({}); }
  if (!req.producer->mark_loading()) { return settle({}); }

  std::vector<prepared_io_slice> prepared;
  std::vector<cached_chunk*> claimed_chunks;
  std::vector<range> claimed_fills;  // index-parallel with claimed_chunks
  std::shared_ptr<exec::invocable<void(prefetch_result) noexcept>> done_owner;
  size_terminal terminal;
  // A request without one requested extent per chunk (only a hand-built one can
  // lack them) has unknown coverage: report it as not covered.
  auto const& required = req.required_fills;
  bool covered         = required != nullptr && required->size() == req.chunks->size();
  auto fail_setup      = [&]() noexcept {
    for (auto* chunk : claimed_chunks) {
      std::ignore = chunk->state.mark_load_failed();
    }
    std::ignore = req.producer->mark_load_failed();
    if (done_owner != nullptr) {
      (*done_owner)({});
    } else {
      on_done({});
    }
    return false;
  };

  try {
    if (_before_prefetch_claim) { _before_prefetch_claim(); }
    claimed_chunks.reserve(req.chunks->size());
    claimed_fills.reserve(req.chunks->size());
    for (std::size_t i = 0; i < req.chunks->size(); ++i) {
      auto* c = (*req.chunks)[i];
      auto const [needed_lo, needed_hi] =
        covered ? fill_span((*required)[i], c->offset, _chunk_size) : std::pair<size_t, size_t>{};
      // Claim the chunk and preserve the promised fill as this prefetch's logical
      // range. The reactor owns any further physical chunking and alignment.
      chunk_fill fill;
      if (c->state.take_loading(fill)) {
        auto const [seg_lo, seg_hi] = fill_span(fill, c->offset, _chunk_size);
        covered = covered && covers(fill, c->offset, _chunk_size, needed_lo, needed_hi);
        claimed_chunks.push_back(c);
        claimed_fills.push_back(range{seg_lo, seg_hi - seg_lo});
      } else if (covered) {
        // Read state and extent together. A loading chunk belongs to another
        // IO, whose completion this prefetch does not observe. Never promote
        // that incomplete coverage when our own submitted subset finishes.
        covered = resident_covers(*c, (*required)[i], _chunk_size);
      }
    }
    build_prefetch_slices(claimed_chunks,
                          claimed_fills,
                          _io_ctx->read_fusion(),
                          _chunk_size,
                          req.preferred_numa,
                          prepared);
  } catch (...) {
    return fail_setup();
  }
  if (prepared.empty()) {
    // Nothing was claimable: the ranges are already cached or host-backed, or
    // demand reached them before the prefetch could attach buffers.
    std::ignore = req.producer->mark_ready();
    return settle({true, covered});
  }

  if (req.is_cancelled()) { return fail_setup(); }

  try {
    auto admission = acquire_inflight_io();
    if (!admission) { throw std::runtime_error("fs_cache is shutting down"); }
    auto lifetime   = std::make_shared<exec::completion_controller::slot>(std::move(admission));
    auto completion = std::make_shared<prepared_io_completion>(
      [lifetime](std::span<cached_chunk* const> completed, bool host_ok) noexcept {
        std::ignore = lifetime;
        publish_chunk_fill(completed, host_ok);
      });
    done_owner =
      std::make_shared<exec::invocable<void(prefetch_result) noexcept>>(std::move(on_done));
    terminal = size_terminal{
      [req, done_owner, covered, chunk_size = _chunk_size, owner = handle._generation](
        exec::try_t<size_t>&& res) mutable noexcept {
        auto const ok = res.has_value();
        bool const resident =
          ok && covered && extents_resident(*req.chunks, *req.required_fills, chunk_size);
        owner.reset();
        if (!ok && req.failure) {
          std::lock_guard lk(req.failure->mtx);
          req.failure->failure = std::move(res).exception();
        }
        std::ignore = ok ? req.producer->mark_ready() : req.producer->mark_load_failed();
        (*done_owner)({ok, resident});
      }};
    for (auto& slice : prepared) {
      slice.on_complete   = completion;
      slice.hint.priority = io_priority::low;
    }
  } catch (...) {
    return fail_setup();
  }

  auto io_future = _io_ctx->host_device_readv_async_io(*req.obj, std::move(prepared));
  std::move(io_future).install_callback(std::move(terminal));
  return true;
}
#endif  // CUCASCADE_HAS_LEGACY_IO

void fs_cache::evict_loop(const std::stop_token& st)
{
  std::stop_callback cb(st, [this]() {
    CUCASCADE_LOG_TRACE("fs_cache: evict_loop received stop request, unblocking queue");
    // unblock the worker if it's waiting on an empty queueue
    _eviction_queue.enqueue(cache_request{});
  });

  // One queued prefetch request plus whether its per-chunk subscriber
  // references have been handed back yet.
  struct tracked_request {
    prefetch_request req;
    bool released{false};
  };

  std::vector<tracked_request> eviction_batch;
  // Reclaimed buffers grouped by their origin NUMA node so each group can be
  // returned to the arena it came from.
  std::unordered_map<int, std::vector<std::byte*>> reclaim_by_numa;
  // Reclaim candidates by eviction priority, refilled every round.
  std::array<std::vector<cached_chunk*>, cached_chunk::eviction_priority_levels> by_priority;
  while (!_shutting_down && !st.stop_requested()) {
    cache_request entry;
    _eviction_queue.wait_dequeue(entry);

    // Bytes explicitly demanded this round, summed across every eviction
    // request absorbed below.  Summed rather than maxed: two callers each short
    // by their own amount are short by the total, and serving only the larger
    // leaves the other one still waiting.
    std::size_t requested_bytes = 0;
    bool eviction_requested     = false;
    std::vector<std::shared_ptr<std::latch>> processed;
    auto acknowledge_evictions = [&processed] {
      for (auto const& completion : processed) {
        completion->count_down();
      }
      processed.clear();
    };
    auto absorb = [&](cache_request&& e) {
      std::visit(
        [&](auto&& r) {
          using T = std::decay_t<decltype(r)>;
          if constexpr (std::is_same_v<T, prefetch_request>) {
            // A falsy request is the wakeup sentinel and names no chunks, so
            // there is nothing to track -- it has already done its job by
            // getting the loop past wait_dequeue.
            if (r) { eviction_batch.push_back({std::move(r), false}); }
          } else {
            // An explicit demand has to survive into the eviction decision
            // below rather than be skipped past, or the back-pressure signal
            // does nothing and the pool never recovers.
            eviction_requested = true;
            // Saturating: a demand for everything (SIZE_MAX) joined by another one in the same
            // round must not wrap around to a small demand.
            requested_bytes =
              r.bytes_to_free > std::numeric_limits<std::size_t>::max() - requested_bytes
                ? std::numeric_limits<std::size_t>::max()
                : requested_bytes + r.bytes_to_free;
            if (r.processed != nullptr) { processed.push_back(std::move(r.processed)); }
          }
        },
        std::move(e));
    };

    // Accumulate newly-queued requests into the persistent batch.  The batch is
    // NOT cleared each round: a request is retired only once every chunk it
    // named has been reclaimed or taken over, so chunks that are busy this
    // round stay candidates for a later one instead of being lost.
    absorb(std::move(entry));
    while (_eviction_queue.try_dequeue(entry)) {
      absorb(std::move(entry));
    }
    _eviction_batch_size.store(eviction_batch.size(), std::memory_order_relaxed);

    if (_shutting_down || st.stop_requested()) {
      acknowledge_evictions();
      break;
    }

    std::ignore = _completion_poll.drain_all();

    std::shared_lock generation_lk(*_retire_mtx);
    std::erase_if(eviction_batch,
                  [](tracked_request const& er) { return er.req.generation.expired(); });

    // Hand back the subscriber reference of every request whose consumer is
    // gone — exactly once, which is what makes the count an accurate reference
    // count rather than a heuristic.  Pairing the decrement with the request's
    // retirement (and not with reads) is what lets a chunk be shared: a chunk
    // stops being protected only when its LAST subscriber goes away.
    for (auto& er : eviction_batch) {
      if (er.released || !er.req || !er.req.chunks || !er.req.is_cancelled()) { continue; }
      for (cached_chunk* c : *er.req.chunks) {
        c->state.drop_subscriber();
      }
      er.released = true;
    }

    // Retire a request once it has released its references and every chunk it
    // named is either reclaimed or now owned by somebody else.  Counting our
    // own evictions instead would strand every request that shares a chunk:
    // whoever loses the race to reclaim it could never reach its own count.
    std::erase_if(eviction_batch, [](tracked_request const& er) {
      if (!er.req || !er.req.chunks) { return true; }
      if (!er.released) { return false; }
      return std::ranges::all_of(*er.req.chunks, [](cached_chunk const* c) {
        auto const snap = c->state.load();
        return snap.state() == chunk_state::empty || snap.subscribers() != 0;
      });
    });

    // When disposing on idle we reclaim everything; otherwise we only evict
    // under memory pressure and stop once enough chunks are free again.  Memory
    // pressure is HOST usage over the eviction threshold while the cache holds
    // more than its prefetching floor (buffer_pool::should_start_evicting).
    bool const should_evict =
      _cfg.dispose_on_idle || eviction_requested || _pool->should_start_evicting();
    if (!should_evict) {
      acknowledge_evictions();
      continue;
    }

    // Under pressure the target is a fraction of what the pool holds; an
    // explicit demand raises it to at least what was asked for.  A floor rather
    // than a replacement, so a demand that arrives while the pool is ALSO over
    // its own threshold does not talk the evictor down to the smaller of the
    // two -- both reasons to free memory are still true.
    size_t need = 0;
    // Reclaims past this many are pressure's, and pressure may take from each
    // NUMA arena only what that arena holds above its floor (floor_allowance).
    // Under dispose_on_idle everything goes, so nothing is floor-bounded.
    size_t floor_unbounded = std::numeric_limits<size_t>::max();
    if (_cfg.dispose_on_idle) {
      need = std::numeric_limits<size_t>::max();
    } else {
      if (_pool->should_start_evicting()) {
        // Pressure alone never takes the cache below its prefetching floor: the
        // batch is a share of what the pool holds, capped at what it holds
        // above the floor.  An explicit demand (below) is not capped -- it asks
        // for room by name, typically so a new prefetch can recycle old chunks.
        need = std::min(std::max<size_t>(
                          1,
                          static_cast<size_t>(static_cast<double>(_pool->total_allocated_chunks()) *
                                              _cfg.eviction_batch_fraction)),
                        _pool->chunks_above_floor());
      }
      // Rounded up: freeing whole chunks is the only granularity there is, so a
      // demand for part of one still costs the whole thing.  Without adding first,
      // which would wrap a demand for everything (SIZE_MAX) around to none.
      auto const chunk_bytes = std::max<size_t>(_pool->chunk_size(), 1);
      auto const demanded =
        requested_bytes / chunk_bytes + static_cast<size_t>(requested_bytes % chunk_bytes != 0);
      need            = std::max(need, demanded);
      floor_unbounded = demanded;
    }
    // Per-arena chunks pressure may still take, filled in on first use.
    std::unordered_map<int, size_t> floor_allowance;
    auto const take_floor_allowance = [&](int numa) {
      auto [it, inserted] = floor_allowance.try_emplace(numa, 0);
      if (inserted) {
        it->second = _pool->releasable_bytes(numa) / std::max<size_t>(_pool->chunk_size(), 1);
      }
      if (it->second == 0) { return false; }
      --it->second;
      return true;
    };

    for (auto& [_, buffers] : reclaim_by_numa) {
      buffers.clear();
    }

    // Pass 0 reclaims only chunks no live request is subscribed to.  If that
    // cannot meet the target, pass 1 sweeps again ignoring subscriptions: a
    // starved allocator is worse than a cache miss, and mark_evicting still
    // refuses any chunk a reader has pinned, so the fallback can never pull a
    // buffer out from under a live read — it only costs a future hit.  That
    // fallback belongs to the pressure and explicit-demand paths only: under
    // dispose_on_idle the target is unbounded, so pass 1 would run every round
    // and strip chunks another live request still names — and a chunk somebody
    // is still subscribed to is not idle.
    size_t reclaimed   = 0;
    int const n_passes = _cfg.dispose_on_idle ? 1 : 2;
    // Chunks carry an eviction priority (raised by the requests that name them); lower priorities
    // are reclaimed first, and within one priority the oldest request first. One sweep sorts the
    // chunks that hold a buffer into a bucket per priority, keeping that order within each.
    for (auto& bucket : by_priority) {
      bucket.clear();
    }
    for (auto& er : eviction_batch) {
      if (!er.released || !er.req || !er.req.chunks) { continue; }
      for (cached_chunk* c : *er.req.chunks) {
        if (!c->state.load().is_reclaimable()) { continue; }
        by_priority[c->eviction_priority.load(std::memory_order_relaxed)].push_back(c);
      }
    }
    for (int pass = 0; pass < n_passes && reclaimed < need; ++pass) {
      bool const respect_subscribers = (pass == 0);
      for (std::size_t level = 0; level < by_priority.size() && reclaimed < need; ++level) {
        auto const priority = static_cast<std::uint8_t>(level);
        for (cached_chunk* c : by_priority[level]) {
          if (reclaimed >= need) { break; }
          // A request raised it since the sweep: not a candidate this round. A chunk named by
          // requests of different priorities sits in one bucket, the one its priority had at the
          // sweep, so a second entry for it is skipped below as no longer reclaimable.
          if (c->eviction_priority.load(std::memory_order_relaxed) != priority) { continue; }
          // A single relaxed load answers the whole question: does this chunk
          // hold a reclaimable buffer, and is anybody still subscribed to it?
          auto const snap = c->state.load();
          if (!snap.is_reclaimable()) { continue; }
          if (respect_subscribers && snap.subscribers() != 0) { continue; }
          chunk_state::value prior{};
          if (!c->state.mark_evicting(respect_subscribers, prior)) { continue; }
          // A raise that landed between the check above and the claim: give the chunk back.
          if (c->eviction_priority.load(std::memory_order_relaxed) != priority) {
            [[maybe_unused]] bool const restored = c->state.cancel_evicting(prior);
            assert(restored && "only this claimant can move the chunk out of evicting");
            continue;
          }
          // Read after the claim, so it is the node of the buffer just taken.
          int const numa = c->numa_node.load(std::memory_order_relaxed);
          // Past the explicit demand, pressure must leave each arena its floor:
          // a surplus on one NUMA node does not license eviction on another.
          if (reclaimed >= floor_unbounded && !take_floor_allowance(numa)) {
            [[maybe_unused]] bool const restored = c->state.cancel_evicting(prior);
            assert(restored && "only this claimant can move the chunk out of evicting");
            continue;
          }
          // Still `evicting`, so no refill can have attached a buffer yet.
          c->clear_eviction_priority();
          reclaim_by_numa[numa].push_back(reinterpret_cast<std::byte*>(c->data));
          c->data     = nullptr;
          std::ignore = c->state.mark_empty();  // also clears the populated extent
          ++reclaimed;
          _counters.evictions.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }

    generation_lk.unlock();

    // Return each NUMA group to its own arena (origin-safe).
    for (auto& [numa, buffers] : reclaim_by_numa) {
      if (!buffers.empty()) { _pool->deallocate_bulk(std::move(buffers), numa); }
    }
    acknowledge_evictions();
  }
}

}  // namespace cucascade::io::cache
