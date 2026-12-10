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

// Slow paths of pinned_host_tcache_resource: spans and superblocks, remote
// frees, stream binding, sealing, limbo, orphans and reclaim, statistics and
// destruction. See pinned_host_tcache_internal.hpp for the data structures.

#include "pinned_host_tcache_internal.hpp"

#include <cucascade/error.hpp>
#include <cucascade/log/logging.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace cucascade {
namespace memory {
namespace detail {
namespace tcache {

namespace {

/// Extra single-free batches a batches-only heap keeps beyond its limbo bound,
/// so a burst of frees with pending GPU work does not fall back to a
/// synchronize while orphaned batches wait for reclaim (about 1 KiB each).
constexpr std::uint32_t event_batch_reserve = 64;

[[nodiscard]] std::uintptr_t align_up(std::uintptr_t value, std::uintptr_t alignment) noexcept
{
  return (value + alignment - 1) & ~(alignment - 1);
}

[[nodiscard]] unsigned words_of(span_meta const& s) noexcept
{
  return (static_cast<unsigned>(s.block_count) + 63U) / 64U;
}

// ---------------------------------------------------------------------------
// page_map storage: plain pointers accessed through std::atomic_ref, so that
// zero-filled (never touched) memory is a valid empty map.
// ---------------------------------------------------------------------------

constexpr unsigned page_shift      = 16;  // span_size
constexpr unsigned leaf_bits       = 16;
constexpr unsigned root_bits       = 16;
constexpr std::size_t leaf_entries = std::size_t{1} << leaf_bits;
constexpr std::size_t root_entries = std::size_t{1} << root_bits;
constexpr unsigned address_bits    = page_shift + leaf_bits + root_bits;  // 48
static_assert(std::size_t{1} << page_shift == span_size);

using leaf_t = span_meta*;  // leaf: leaf_entries of these
constinit leaf_t* g_root[root_entries]{};

[[nodiscard]] leaf_t* leaf_for(std::uintptr_t address, bool create)
{
  auto const root_index = static_cast<std::size_t>(address >> (page_shift + leaf_bits));
  std::atomic_ref<leaf_t*> slot(g_root[root_index]);
  leaf_t* leaf = slot.load(std::memory_order_acquire);
  if (leaf != nullptr || !create) { return leaf; }
  void* mem = ::mmap(nullptr,
                     leaf_entries * sizeof(leaf_t),
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1,
                     0);
  if (mem == MAP_FAILED) { throw std::bad_alloc(); }
  auto* fresh      = static_cast<leaf_t*>(mem);
  leaf_t* expected = nullptr;
  if (slot.compare_exchange_strong(
        expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
    return fresh;
  }
  ::munmap(mem, leaf_entries * sizeof(leaf_t));
  return expected;
}

}  // namespace

span_meta* page_map::lookup(void const* ptr) noexcept
{
  auto const address = reinterpret_cast<std::uintptr_t>(ptr);
  if ((address >> address_bits) != 0) { return nullptr; }
  leaf_t* leaf = nullptr;
  try {
    leaf = leaf_for(address, false);
  } catch (...) {
    return nullptr;
  }
  if (leaf == nullptr) { return nullptr; }
  auto const index = static_cast<std::size_t>((address >> page_shift) & (leaf_entries - 1));
  return std::atomic_ref<leaf_t>(leaf[index]).load(std::memory_order_acquire);
}

void page_map::insert(superblock const& sb)
{
  for (std::uint32_t i = 0; i < sb.span_count; ++i) {
    auto const address = reinterpret_cast<std::uintptr_t>(sb.spans[i].base);
    if ((address >> address_bits) != 0) {
      throw rmm::bad_alloc(
        "pinned_host_tcache_resource: pool memory above the 48-bit address range");
    }
    leaf_t* leaf     = leaf_for(address, true);
    auto const index = static_cast<std::size_t>((address >> page_shift) & (leaf_entries - 1));
    std::atomic_ref<leaf_t>(leaf[index]).store(&sb.spans[i], std::memory_order_release);
  }
}

void page_map::erase(superblock const& sb) noexcept
{
  for (std::uint32_t i = 0; i < sb.span_count; ++i) {
    auto const address = reinterpret_cast<std::uintptr_t>(sb.spans[i].base);
    if ((address >> address_bits) != 0) { continue; }
    leaf_t* leaf = nullptr;
    try {
      leaf = leaf_for(address, false);
    } catch (...) {
      leaf = nullptr;
    }
    if (leaf == nullptr) { continue; }
    auto const index = static_cast<std::size_t>((address >> page_shift) & (leaf_entries - 1));
    std::atomic_ref<leaf_t> entry(leaf[index]);
    if (entry.load(std::memory_order_relaxed) == &sb.spans[i]) {
      entry.store(nullptr, std::memory_order_release);
    }
  }
}

// ---------------------------------------------------------------------------
// Construction and destruction
// ---------------------------------------------------------------------------

pinned_host_tcache_config validate_config(pinned_host_tcache_config config)
{
  auto fail = [](std::string const& what) {
    throw std::invalid_argument("pinned_host_tcache_resource: " + what);
  };
  if (config.small_threshold > max_small_size) {
    fail("small_threshold must be at most " + std::to_string(max_small_size));
  }
  if (config.superblock_size < (std::size_t{2} << 20) || config.superblock_size % span_size != 0) {
    fail("superblock_size must be a multiple of 64 KiB and at least 2 MiB");
  }
  if (config.max_bin_blocks < 2 || config.max_bin_blocks > 1024) {
    fail("max_bin_blocks must be in [2, 1024]");
  }
  if (config.max_limbo_batches < 1) { fail("max_limbo_batches must be at least 1"); }
  if (config.max_parked_streams > 64) { fail("max_parked_streams must be at most 64"); }
  if (config.thread_span_cache_spans < 2 || config.thread_span_cache_spans > 4096) {
    fail("thread_span_cache_spans must be in [2, 4096]");
  }
  if (config.spare_heaps > 64) { fail("spare_heaps must be at most 64"); }
  return config;
}

namespace {

[[nodiscard]] int visible_devices()
{
  int count = 0;
  if (::cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)::cudaGetLastError();
    count = 0;
  }
  if (count <= 0) {
    throw std::invalid_argument("pinned_host_tcache_resource: no CUDA devices are visible");
  }
  return count;
}

}  // namespace

instance::instance(std::uint64_t instance_id,
                   cudaMemPool_t pool,
                   pinned_host_tcache_config const& config)
  : id(instance_id),
    cb(new control_block{}),
    _config(config),  // validated by the facade, before anything is allocated
    _pool(pool),
    _event_per_free(config.stream_policy == tcache_stream_policy::event_per_free)
{
  cb->inst = this;
  try {
    for (unsigned c = 0; c < num_classes; ++c) {
      std::size_t const by_bytes = _config.bin_bytes / class_size(c);
      _bin_cap[c] =
        static_cast<std::uint32_t>(std::clamp<std::size_t>(by_bytes, 2, _config.max_bin_blocks));
      _bin_total += _bin_cap[c];
      // Stream bins hold what the stream cache may (8 blocks of 32 KiB by default).
      std::size_t const by_stream = _config.stream_cache_bytes / class_size(c);
      _stream_cap[c] =
        static_cast<std::uint32_t>(std::clamp<std::size_t>(by_stream, 2, _config.max_bin_blocks));
      _stream_total += _stream_cap[c];
    }
    _spare_target = static_cast<std::uint32_t>(_config.spare_heaps);
    _set_budget =
      static_cast<std::uint32_t>(1 + _config.max_parked_streams + _config.max_limbo_batches);
    _small_set_budget =
      static_cast<std::uint32_t>(_config.max_limbo_batches + 1) + event_batch_reserve;
    _device_count       = visible_devices();
    _devices_seen_words = (static_cast<std::size_t>(_device_count) + 63) / 64;
    _devices_seen       = std::make_unique<std::atomic<std::uint64_t>[]>(_devices_seen_words);
    _event_pool.resize(static_cast<std::size_t>(_device_count));
    CUCASCADE_CUDA_TRY(::cudaStreamCreateWithFlags(&_growth_stream, cudaStreamNonBlocking));

    auto shared = create_heap(true);
    _heaps.reserve(16);
    _heaps.push_back(shared.get());
    _shared_heap = shared.release();
    for (std::uint32_t i = 0; i < _spare_target; ++i) {
      auto spare = create_heap(false);
      std::lock_guard<std::mutex> lock(_mutex);
      _heaps.push_back(spare.get());
      spare->list_next = _spare_heaps;
      _spare_heaps     = spare.release();
      _spare_count.fetch_add(1, std::memory_order_relaxed);
      note_adoptable();
    }

    for (std::size_t i = 0; i < _config.initial_superblocks; ++i) {
      add_superblock(*_shared_heap);
    }
  } catch (...) {
    destroy();
    throw;
  }
}

instance::~instance() { destroy(); }

void instance::quiesce() noexcept
{
  std::lock_guard<std::mutex> lifetime(cb->mutex);
  cb->alive = false;
}

void instance::destroy() noexcept
{
#ifndef NDEBUG
  // A quiesced instance is torn down with a group that frees each other's
  // blocks: its own live count is not meaningful (the group reports instead).
  bool grouped = false;
  {
    std::lock_guard<std::mutex> lifetime(cb->mutex);
    grouped = !cb->alive;
  }
  if (auto const live = grouped ? 0 : live_bytes_unlocked(); live != 0) {
    CUCASCADE_LOG_WARN(
      "pinned_host_tcache_resource destroyed with {} bytes of small allocations still live", live);
  }
#endif
  std::uint64_t failures = 0;
  auto destroy_event     = [&failures](cudaEvent_t event) noexcept {
    if (::cudaEventDestroy(event) != cudaSuccess) {
      (void)::cudaGetLastError();
      ++failures;
    }
  };
  {
    std::lock_guard<std::mutex> lifetime(cb->mutex);
    cb->alive = false;  // quiesce (idempotent)
    // Blocks freed on streams may still be read by GPU work; the memory goes
    // back to the pool below, so wait for every device that may run it.
    (void)synchronize_devices(nullptr);

    for (heap* h : _heaps) {
      for (auto& per_device : h->events) {
        for (cudaEvent_t event : per_device) {
          destroy_event(event);
        }
        per_device.clear();
      }
      // A heap still attached to a live thread is deleted by that thread (at
      // its next lookup miss or at exit); everything else goes now.
      if (h->attached) {
        h->dead.store(true, std::memory_order_release);
      } else {
        delete h;
      }
    }
    _heaps.clear();
    _shared_heap  = nullptr;
    _spare_heaps  = nullptr;
    _orphan_heaps = nullptr;
    for (auto& set : _all_sets) {
      if (set->event != nullptr) { destroy_event(set->event); }
    }
    _all_sets.clear();
    for (auto& per_device : _event_pool) {
      for (cudaEvent_t event : per_device) {
        destroy_event(event);
      }
      per_device.clear();
    }
    _spare_sets       = nullptr;
    _spare_small_sets = nullptr;
    _orphan_sets      = nullptr;
    _sync_orphans     = nullptr;
    _tagged.fill(nullptr);
    _span_cache.clear();

    for (auto const& sb : _superblocks) {
      page_map::erase(sb);
      if (::cudaFreeAsync(sb.ptr, _growth_stream) != cudaSuccess) { (void)::cudaGetLastError(); }
    }
    _superblocks.clear();
    if (_growth_stream != nullptr) {
      if (::cudaStreamSynchronize(_growth_stream) != cudaSuccess) { (void)::cudaGetLastError(); }
      if (::cudaStreamDestroy(_growth_stream) != cudaSuccess) { (void)::cudaGetLastError(); }
      _growth_stream = nullptr;
    }
    cb->inst = nullptr;  // destroyed: exiting threads delete their heaps themselves
  }
  // Report after unlocking: a log sink may call back into cuCascade.
  if (failures != 0) {
    CUCASCADE_LOG_WARN("pinned_host_tcache_resource: {} cudaEventDestroy calls failed at teardown",
                       failures);
  }
  cb->release();
}

// ---------------------------------------------------------------------------
// Heaps and block sets
// ---------------------------------------------------------------------------

block_set* instance::new_set(bool small)
{
  auto set           = std::make_unique<block_set>();
  set->small         = small;
  set->storage       = std::unique_ptr<void*[]>(new void*[small ? num_classes : _stream_total]);
  std::size_t offset = 0;
  for (unsigned c = 0; c < num_classes; ++c) {
    std::uint32_t const cap = small ? 1 : _stream_cap[c];
    set->bins[c].cap        = cap;
    set->bins[c].slots      = set->storage.get() + offset;
    offset += cap;
  }
  std::lock_guard<std::mutex> lock(_mutex);
  _all_sets.push_back(std::move(set));
  // Every event that can exist fits in the instance pool: at most one per set
  // plus each heap's quota (one per set it was created with).
  std::size_t const needed = 2 * _all_sets.size();
  for (auto& per_device : _event_pool) {
    if (per_device.capacity() < needed) {
      per_device.reserve(std::max(needed, 2 * per_device.capacity()));
    }
  }
  return _all_sets.back().get();
}

std::unique_ptr<heap> instance::create_heap(bool shared)
{
  auto h             = std::make_unique<heap>();
  h->inst            = this;
  h->inst_id         = id;
  h->cb              = cb;
  h->is_shared       = shared;
  h->batches_only    = shared || _event_per_free;
  h->clean_storage   = std::unique_ptr<void*[]>(new void*[_bin_total]);
  std::size_t offset = 0;
  for (unsigned c = 0; c < num_classes; ++c) {
    h->clean[c].cap   = _bin_cap[c];
    h->clean[c].slots = h->clean_storage.get() + offset;
    offset += _bin_cap[c];
  }
  h->span_cache_cap = static_cast<std::uint32_t>(_config.thread_span_cache_spans);
  h->span_cache     = std::unique_ptr<span_meta*[]>(new span_meta*[h->span_cache_cap]);
  h->parked         = std::unique_ptr<block_set*[]>(
    new block_set*[std::max<std::size_t>(_config.max_parked_streams, 1)]);
  // Handles a thread cycles through (a stream pool) stay cached beyond the parked table.
  h->device_cache_cap =
    static_cast<std::uint32_t>(std::max<std::size_t>(_config.max_parked_streams + 2, 32));
  h->devices = std::make_unique<stream_device[]>(h->device_cache_cap);
  // Event pools: room for the whole quota per device, so every event can come
  // home without being destroyed; filled when the heap first sees a device.
  auto const devices = static_cast<std::size_t>(_device_count);
  h->events.resize(devices);
  for (auto& per_device : h->events) {
    per_device.reserve(set_budget(*h));
  }
  h->event_pool_ready.assign(devices, 0);
  h->event_deficit.assign(devices, 0);
  // Every set the heap may need, so that frees never allocate (I8).
  for (std::uint32_t i = 0; i < set_budget(*h); ++i) {
    block_set* set = new_set(h->batches_only);
    set->next      = h->spare;
    h->spare       = set;
    ++h->owned_sets;
  }
  return h;
}

block_set* instance::pop_spare_locked(bool small) noexcept
{
  block_set*& list = small ? _spare_small_sets : _spare_sets;
  block_set* set   = list;
  if (set != nullptr) {
    list      = set->next;
    set->next = nullptr;
    if (!small) { _spare_full.fetch_sub(1, std::memory_order_relaxed); }
  }
  return set;
}

void instance::push_spare_locked(block_set* set) noexcept
{
  block_set*& list = set->small ? _spare_small_sets : _spare_sets;
  set->next        = list;
  list             = set;
  if (!set->small) { _spare_full.fetch_add(1, std::memory_order_relaxed); }
}

void instance::top_up_sets(heap& h)
{
  std::uint32_t const budget = set_budget(h);
  auto const reserve =
    h.batches_only ? 0U
                   : static_cast<std::uint32_t>(_config.max_parked_streams + 1) +
                       std::min<std::uint32_t>(_tagged_orphans.load(std::memory_order_relaxed), 64);
  bool const short_of_sets =
    h.owned_sets < budget || _spare_full.load(std::memory_order_relaxed) < reserve;
  if (short_of_sets && _event_orphans.load(std::memory_order_relaxed) != 0) {
    // Completed orphans come back before new sets are made.
    (void)reclaim(h, reclaim_mode::poll);
  }
  if (h.owned_sets < budget) {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      while (h.owned_sets < budget) {
        block_set* set = pop_spare_locked(h.batches_only);
        if (set == nullptr) { break; }
        set->next = h.spare;
        h.spare   = set;
        ++h.owned_sets;
      }
    }
    while (h.owned_sets < budget) {
      block_set* set = new_set(h.batches_only);
      set->next      = h.spare;
      h.spare        = set;
      ++h.owned_sets;
    }
  }
  if (h.batches_only) { return; }
  // Instance reserve for evictions (orphan_set takes a replacement from it):
  // one per event-less tagged orphan (they come back once their stream is used
  // again) plus a parked table's worth.
  while (_spare_full.load(std::memory_order_relaxed) < reserve) {
    block_set* set = new_set(false);
    std::lock_guard<std::mutex> lock(_mutex);
    push_spare_locked(set);
  }
}

block_set* instance::take_spare_set(heap& h) noexcept
{
  if (h.spare == nullptr) { poll_limbo(h); }
  for (int attempt = 0; attempt < 2 && h.spare == nullptr; ++attempt) {
    {
      std::lock_guard<std::mutex> lock(_mutex);
      if (block_set* set = pop_spare_locked(h.batches_only); set != nullptr) {
        set->next = h.spare;
        h.spare   = set;
        ++h.owned_sets;
      }
    }
    // Last resort before the caller synchronizes: completed orphaned batches.
    if (h.spare == nullptr && attempt == 0) { (void)reclaim(h, reclaim_mode::poll); }
  }
  block_set* set = h.spare;
  if (set != nullptr) {
    h.spare   = set->next;
    set->next = nullptr;
  }
  return set;
}

void instance::give_spare_set(heap& h, block_set* set) noexcept
{
  assert(set->bytes == 0);
  set->stream            = unbound_stream();
  set->device            = -1;
  set->needs_device_sync = false;
  set->sync_counted      = false;
  set->tagged            = false;
  set->next              = nullptr;
  // A normal heap keeps a parked table's worth of sets above its budget: the
  // sets its evictions give away come back through its limbo, and keeping them
  // spares the instance lock on every stream change of a stream-cycling thread.
  std::uint32_t const keep =
    set_budget(h) +
    (h.batches_only ? 0U : static_cast<std::uint32_t>(_config.max_parked_streams + 1));
  if (set->small != h.batches_only || h.owned_sets > keep) {
    --h.owned_sets;
    std::lock_guard<std::mutex> lock(_mutex);
    push_spare_locked(set);
    return;
  }
  set->next = h.spare;
  h.spare   = set;
}

void instance::move_class_counts(heap& h, block_set const& set, int from, int to) noexcept
{
  // 0: not counted per heap (active stream bins, orphan list), 1: parked, 2: limbo.
  for (unsigned c = 0; c < num_classes; ++c) {
    std::uint32_t const n = set.bins[c].size();
    if (n == 0) { continue; }
    if (from == 1) { h.parked_blocks[c].sub(n); }
    if (from == 2) { h.limbo_blocks[c].sub(n); }
    if (to == 1) { h.parked_blocks[c].add(n); }
    if (to == 2) { h.limbo_blocks[c].add(n); }
  }
}

void instance::orphan_set(heap& h, block_set* set, bool replace) noexcept
{
  --h.owned_sets;
  h.stats.orphaned_sets.add(1);
  if (set->event != nullptr && set->event_device >= 0 && set->event_device < _device_count) {
    // The event leaves with the set; the heap replaces it on the hand-off slow
    // path (settle_events), never at thread exit (I7).
    ++h.event_deficit[static_cast<std::size_t>(set->event_device)];
    ++h.event_deficit_total;
  }
  for (unsigned c = 0; c < num_classes; ++c) {
    if (auto const n = set->bins[c].size(); n != 0) {
      _orphan_blocks[c].fetch_add(n, std::memory_order_relaxed);
    }
  }
  set->tagged          = false;
  set->tag_thread      = 0;
  bool const sync_only = set->needs_device_sync || set->event == nullptr;
  if (sync_only) {
    set->needs_device_sync = true;
    set->sync_counted      = true;
    auto const bytes =
      _orphan_sync_bytes.fetch_add(set->bytes, std::memory_order_relaxed) + set->bytes;
    auto const count = _sync_orphan_count.fetch_add(1, std::memory_order_relaxed) + 1U;
    // A per-thread handle (cudaStreamPerThread) names a different stream in
    // every thread: tagged only with its thread's serial, and not at thread
    // exit (replace == false), after which nobody calls on that stream again.
    // The legacy / default handles are process-wide (see is_per_thread_handle).
    bool const per_thread = is_per_thread_handle(set->stream);
    set->tagged =
      set->event == nullptr && set->stream != unbound_stream() && (!per_thread || replace);
    set->tag_thread = set->tagged && per_thread ? current_thread_serial() : 0;
    if (bytes > _config.orphan_sync_threshold_bytes || count > _config.orphan_sync_threshold_sets) {
      // The next allocation slow path reclaims them with a device synchronize.
      _sync_reclaim_due.store(true, std::memory_order_relaxed);
    }
  }
  if (set->tagged) {
    std::size_t const b = tag_bucket(set->stream);
    std::lock_guard<std::mutex> bucket(_tag_locks[b]);
    set->next  = _tagged[b];
    _tagged[b] = set;
    _tagged_orphans.fetch_add(1, std::memory_order_relaxed);
  } else if (sync_only) {
    // Polls skip these: only a device synchronize releases them.
    std::lock_guard<std::mutex> lock(_mutex);
    set->next     = _sync_orphans;
    _sync_orphans = set;
  } else {
    std::lock_guard<std::mutex> lock(_mutex);
    _event_orphans.fetch_add(1, std::memory_order_relaxed);
    set->next    = _orphan_sets;
    _orphan_sets = set;
  }
  // Evictions must not drain the heap: if it has no spare set left, take one
  // from the instance, or bring back orphans whose events completed.
  if (!replace || h.spare != nullptr) { return; }
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (block_set* spare = pop_spare_locked(h.batches_only); spare != nullptr) {
      spare->next = h.spare;
      h.spare     = spare;
      ++h.owned_sets;
      return;
    }
  }
  (void)reclaim(h, reclaim_mode::poll);
}

void instance::adopt_tagged_orphans(heap& h, cudaStream_t stream, int device) noexcept
{
  if (_tagged_orphans.load(std::memory_order_relaxed) == 0) { return; }
  if (device < 0 || device >= _device_count) { return; }
  // A per-thread handle only matches sets this very thread tagged.
  std::uint64_t const me = is_per_thread_handle(stream) ? current_thread_serial() : 0;
  // Only pooled events the heap's own seals can spare (no creation, no miss).
  auto& pool             = h.events[static_cast<std::size_t>(device)];
  std::size_t const keep = _config.max_limbo_batches + 1;
  if (pool.size() <= keep) { return; }
  std::size_t const budget = std::min<std::size_t>(pool.size() - keep, 4);
  block_set* taken         = nullptr;
  {
    // One bucket lock: unlink and take them off the orphan accounting (they
    // become this heap's limbo batches below).
    std::size_t const b = tag_bucket(stream);
    std::lock_guard<std::mutex> bucket(_tag_locks[b]);
    std::size_t n = 0;
    for (block_set** link = &_tagged[b]; *link != nullptr && n < budget;) {
      block_set* set = *link;
      if (set->stream != stream || set->tag_thread != me) {
        link = &set->next;
        continue;
      }
      *link       = set->next;
      set->tagged = false;
      set->next   = taken;
      taken       = set;
      _tagged_orphans.fetch_sub(1, std::memory_order_relaxed);
      for (unsigned c = 0; c < num_classes; ++c) {
        if (auto const k = set->bins[c].size(); k != 0) {
          _orphan_blocks[c].fetch_sub(k, std::memory_order_relaxed);
        }
      }
      if (set->sync_counted) {
        _orphan_sync_bytes.fetch_sub(set->bytes, std::memory_order_relaxed);
        _sync_orphan_count.fetch_sub(1, std::memory_order_relaxed);
        set->sync_counted = false;
      }
      ++n;
    }
  }
  // This call has the stream in hand (I3): an event recorded on it now follows
  // every free of those sets (I2(b), relying on handle == stream, I3b). The
  // sealed sets become this heap's limbo batches: its own limbo polling
  // releases them (event back to its pool, set to its spares); limbo overflow
  // orphans them with their events as usual.
  bool sealed_any = false;
  while (taken != nullptr) {
    block_set* const set    = taken;
    taken                   = set->next;
    cudaEvent_t const event = pool.back();
    pool.pop_back();
    h.stats.driver_calls.add(1);
    ++h.owned_sets;
    if (::cudaEventRecord(event, stream) != cudaSuccess) {
      // Rare: hand it back event-less (the device sync still covers it).
      (void)::cudaGetLastError();
      pool.push_back(event);
      set->needs_device_sync = true;
      set->event             = nullptr;
      orphan_set(h, set, false);
      continue;
    }
    set->event             = event;
    set->event_device      = device;
    set->needs_device_sync = false;
    h.stats.seals.add(1);
    h.stats.orphans_sealed_by_stream.add(1);
    push_limbo(h, set);
    sealed_any = true;
  }
  if (sealed_any) { enforce_limbo_bound(h); }
}

void instance::release_clean_set(heap& h, block_set* set) noexcept
{
  // Every block of the set is clean (I4): fill the clean bins, the rest goes home.
  for (unsigned c = 0; c < num_classes; ++c) {
    auto& from            = set->bins[c];
    std::uint32_t const n = from.size();
    if (n == 0) { continue; }
    auto& to                 = h.clean[c];
    std::uint32_t const have = to.size();
    std::uint32_t const k    = std::min(n, to.cap - have);
    std::memcpy(to.slots + have, from.slots + (n - k), k * sizeof(void*));
    to.set_size(have + k);
    if (n > k) { return_to_spans(h, c, from.slots, n - k); }
    from.set_size(0);
  }
  set->bytes = 0;
  if (set->event != nullptr) {
    give_event(h, set->event, set->event_device);
    set->event = nullptr;
  }
  give_spare_set(h, set);
}

void instance::quarantine_set(heap& h, block_set* set) noexcept
{
  // Ordering unknown after a CUDA failure: never hand these blocks out again.
  std::uint64_t lost = 0;
  for (auto& b : set->bins) {
    lost += b.size();
    b.set_size(0);
  }
  h.stats.quarantined_blocks.add(lost);
  set->bytes = 0;
  if (set->event != nullptr) {
    give_event(h, set->event, set->event_device);
    set->event = nullptr;
  }
  give_spare_set(h, set);
}

// ---------------------------------------------------------------------------
// Allocation / deallocation behind the fast paths
// ---------------------------------------------------------------------------

void* instance::allocate_on(heap& h, unsigned c, cudaStream_t stream, bool sync)
{
  bool const stream_reuse = !sync && !_event_per_free && !h.is_shared;
  h.stats.allocate_slow_paths.add(1);
  // A crossed orphan threshold is acted on here, on any allocation slow path
  // (never under _shared_mutex: heapless threads need it).
  if (!h.is_shared) { maybe_threshold_reclaim(h); }
  top_up_sets(h);  // relaxed loads unless short
  for (;;) {
    if (stream_reuse && h.bound == stream) {
      block_set* set        = h.active.load(std::memory_order_relaxed);
      auto& b               = set->bins[c];
      std::uint32_t const n = b.size();
      if (n != 0) {
        b.set_size(n - 1);
        set->bytes -= class_size(c);
        return b.slots[n - 1];
      }
    }
    // Blocks parked for this very stream are as good as a stream-bin hit.
    if (stream_reuse && h.bound != stream && h.alloc_miss != stream) {
      if (rebind_for_allocation(h, stream, c)) { continue; }
      // Remember the miss: the inline fast path serves this stream from the
      // clean bins until the next rebind.
      h.alloc_miss = stream;
    }
    auto& b               = h.clean[c];
    std::uint32_t const n = b.size();
    if (n != 0) {
      b.set_size(n - 1);
      return b.slots[n - 1];
    }
    settle_events(h);
    refill(h, c);
  }
}

void instance::deallocate_on(
  heap& h, void* ptr, unsigned c, cudaStream_t stream, bool sync) noexcept
{
  if (sync) {
    push_clean(h, c, ptr);
    return;
  }
  std::size_t const size = class_size(c);
  if (_event_per_free || h.is_shared || size > _config.stream_cache_bytes) {
    free_with_event(h, ptr, c, stream);
    return;
  }
  if (h.bound != stream && !rebind(h, stream)) {
    // No block set to bind the stream to: order the block by waiting instead.
    if (sync_stream(h, stream)) {
      push_clean(h, c, ptr);
    } else {
      h.stats.quarantined_blocks.add(1);
    }
    return;
  }
  block_set* set = h.active.load(std::memory_order_relaxed);
  if (set->bins[c].size() == set->bins[c].cap) {
    seal(h, stream, static_cast<int>(c));
    set = h.active.load(std::memory_order_relaxed);
  }
  if (set->bytes + size > _config.stream_cache_bytes) {
    seal(h, stream, -1);
    set = h.active.load(std::memory_order_relaxed);
  }
  auto& b               = set->bins[c];
  std::uint32_t const n = b.size();
  assert(n < b.cap && set->bytes + size <= _config.stream_cache_bytes);
  b.slots[n] = ptr;
  b.set_size(n + 1);
  set->bytes += size;
}

void instance::push_clean(heap& h, unsigned c, void* ptr) noexcept
{
  auto& b = h.clean[c];
  if (b.size() == b.cap) { flush_clean_half(h, c); }
  std::uint32_t const n = b.size();
  b.slots[n]            = ptr;
  b.set_size(n + 1);
}

void instance::flush_clean_half(heap& h, unsigned c) noexcept
{
  // The older (bottom) half goes back to its spans; the hot top stays.
  auto& b               = h.clean[c];
  std::uint32_t const n = b.size();
  std::uint32_t const k = std::max<std::uint32_t>(n / 2, 1);
  return_to_spans(h, c, b.slots, k);
  std::memmove(b.slots, b.slots + k, (n - k) * sizeof(void*));
  b.set_size(n - k);
  h.stats.flushes.add(1);
}

// ---------------------------------------------------------------------------
// Spans: owner frees, remote frees, retirement
// ---------------------------------------------------------------------------

void instance::link_partial(heap& h, span_meta& s) noexcept
{
  auto& head = h.partial[s.size_class];
  s.prev     = nullptr;
  s.next     = head;
  if (head != nullptr) { head->prev = &s; }
  head    = &s;
  s.state = span_state::partial;
}

void instance::unlink_partial(heap& h, span_meta& s) noexcept
{
  assert(s.state == span_state::partial);
  if (s.prev != nullptr) {
    s.prev->next = s.next;
  } else {
    h.partial[s.size_class] = s.next;
  }
  if (s.next != nullptr) { s.next->prev = s.prev; }
  s.prev = s.next = nullptr;
  s.state         = span_state::full;
}

void instance::maybe_retire(heap& h, span_meta& s) noexcept
{
  // Retire only when no remote free is between its bit and its count (see
  // span_meta): then no thread can touch the span until it is reassigned.
  if (s.free_count != s.block_count || s.remote_merged != s.remote_acked) { return; }
  unlink_partial(h, s);
  h.assigned_spans[s.size_class].sub(1);
  h.span_free_blocks[s.size_class].sub(s.block_count);
  s.size_class = no_class;
  push_heap_span(h, s);
}

void instance::push_heap_span(heap& h, span_meta& s) noexcept
{
  std::uint32_t count = h.span_cache_count.load(std::memory_order_relaxed);
  if (count == h.span_cache_cap) {
    release_heap_spans(h, h.span_cache_cap / 2);
    count = h.span_cache_count.load(std::memory_order_relaxed);
  }
  s.state             = span_state::heap_cached;
  s.owner             = &h;
  h.span_cache[count] = &s;
  h.span_cache_count.store(count + 1, std::memory_order_relaxed);
}

void instance::release_heap_spans(heap& h, std::uint32_t keep) noexcept
{
  std::uint32_t const count = h.span_cache_count.load(std::memory_order_relaxed);
  if (count <= keep) { return; }
  {
    std::lock_guard<std::mutex> lock(_mutex);
    for (std::uint32_t i = keep; i < count; ++i) {
      span_meta* s = h.span_cache[i];
      s->state     = span_state::instance_cached;
      s->owner     = nullptr;
      // Reserved for every span at growth, so this never allocates.
      _span_cache.push_back(s);
    }
  }
  h.span_cache_count.store(keep, std::memory_order_relaxed);
}

void instance::local_free(heap& h, span_meta& s, std::uint32_t index) noexcept
{
  std::uint32_t const word = index >> 6;
  std::uint64_t const bit  = std::uint64_t{1} << (index & 63U);
  assert((s.free_bits[word] & bit) == 0 && "block freed twice");
  s.free_bits[word] |= bit;
  h.span_free_blocks[s.size_class].add(1);
  if (s.free_count++ == 0) { link_partial(h, s); }
  if (s.free_count == s.block_count) { maybe_retire(h, s); }
}

void instance::remote_push(span_meta& s) noexcept
{
  heap* const owner = s.owner;
  span_meta* head   = owner->remote_head.load(std::memory_order_relaxed);
  do {
    s.remote_next = head;
  } while (!owner->remote_head.compare_exchange_weak(
    head, &s, std::memory_order_release, std::memory_order_relaxed));
}

void instance::return_to_spans(heap& h, unsigned c, void* const* ptrs, std::uint32_t n) noexcept
{
  if (n == 0) { return; }
  h.span_out[c].sub(static_cast<std::int64_t>(n));
  std::size_t const block_size = class_size(c);

  // Consecutive remote frees into one span are batched: one fetch_or per
  // bitmap word, one fetch_add (and at most one push) per span.
  span_meta* remote          = nullptr;
  std::uint32_t word         = 0;
  std::uint64_t mask         = 0;
  std::uint64_t remote_n     = 0;
  std::uint64_t remote_total = 0;
  auto flush_word            = [&]() noexcept {
    if (mask != 0) { remote->remote_bits[word].fetch_or(mask, std::memory_order_release); }
    mask = 0;
  };
  auto flush_span = [&]() noexcept {
    if (remote == nullptr) { return; }
    flush_word();
    remote_total += remote_n;
    if (remote->pending.fetch_add(remote_n, std::memory_order_acq_rel) == 0) {
      remote_push(*remote);
    }
    remote   = nullptr;
    remote_n = 0;
  };

  for (std::uint32_t i = 0; i < n; ++i) {
    auto* const p = static_cast<std::byte*>(ptrs[i]);
    span_meta* s  = page_map::lookup(p);
    assert(s != nullptr && "block of a destroyed instance in a surviving cache");
    if (s == nullptr) { continue; }
    // I6: a block comes back in the class it was handed out in; differing
    // small thresholds between cross-freeing instances would break this.
    assert(s->size_class == c && "size class mismatch (small_threshold differs?)");
    auto const offset = static_cast<std::size_t>(p - s->base);
    assert(offset % block_size == 0);
    auto const index = static_cast<std::uint32_t>(offset / block_size);
    if (s->owner == &h) {
      local_free(h, *s, index);
      continue;
    }
    std::uint32_t const w = index >> 6;
    if (s != remote) {
      flush_span();
      remote = s;
      word   = w;
    } else if (w != word) {
      flush_word();
      word = w;
    }
    mask |= std::uint64_t{1} << (index & 63U);
    ++remote_n;
  }
  flush_span();
  if (remote_total != 0) { h.stats.remote_frees.add(remote_total); }
}

void instance::drain_remote(heap& h) noexcept
{
  if (h.remote_head.load(std::memory_order_relaxed) == nullptr) { return; }
  span_meta* s = h.remote_head.exchange(nullptr, std::memory_order_acquire);
  while (s != nullptr) {
    span_meta* const next = s->remote_next;  // before acknowledging: a later push rewrites it
    assert(s->owner == &h && (s->state == span_state::partial || s->state == span_state::full));
    std::uint32_t const before = s->free_count;
    unsigned const words       = words_of(*s);
    for (;;) {
      std::uint64_t const n = s->pending.load(std::memory_order_acquire);
      for (unsigned w = 0; w < words; ++w) {
        if (s->remote_bits[w].load(std::memory_order_relaxed) == 0) { continue; }
        std::uint64_t const bits = s->remote_bits[w].exchange(0, std::memory_order_acquire);
        assert((s->free_bits[w] & bits) == 0 && "block freed twice");
        s->free_bits[w] |= bits;
        auto const k = static_cast<std::uint32_t>(std::popcount(bits));
        s->free_count += k;
        s->remote_merged += k;
        h.span_free_blocks[s->size_class].add(k);
      }
      s->remote_acked += n;
      if (s->pending.fetch_sub(n, std::memory_order_acq_rel) == n) { break; }
    }
    if (before == 0 && s->free_count != 0) { link_partial(h, *s); }
    if (s->free_count == s->block_count) { maybe_retire(h, *s); }
    s = next;
  }
}

// ---------------------------------------------------------------------------
// Refill and growth
// ---------------------------------------------------------------------------

void instance::assign_span(heap& h, span_meta& s, unsigned c) noexcept
{
  assert(s.pending.load(std::memory_order_relaxed) == 0);
  s.owner       = &h;
  s.size_class  = static_cast<std::uint8_t>(c);
  s.block_size  = static_cast<std::uint32_t>(class_size(c));
  s.block_count = static_cast<std::uint16_t>(blocks_per_span(c));
  s.free_count  = s.block_count;
  h.assigned_spans[c].add(1);
  h.span_free_blocks[c].add(s.block_count);
  s.remote_merged = 0;
  s.remote_acked  = 0;
  s.free_bits.fill(0);
  unsigned const full_words = s.block_count / 64U;
  for (unsigned w = 0; w < full_words; ++w) {
    s.free_bits[w] = ~std::uint64_t{0};
  }
  if (unsigned const rest = s.block_count % 64U; rest != 0) {
    s.free_bits[full_words] = (std::uint64_t{1} << rest) - 1;
  }
  link_partial(h, s);
}

span_meta* instance::take_instance_span(heap& h) noexcept
{
  std::lock_guard<std::mutex> lock(_mutex);
  if (_span_cache.empty()) { return nullptr; }
  span_meta* s = _span_cache.back();
  _span_cache.pop_back();
  s->state = span_state::heap_cached;
  s->owner = &h;
  return s;
}

span_meta* instance::take_cached_span(heap& h) noexcept
{
  std::uint32_t count = h.span_cache_count.load(std::memory_order_relaxed);
  if (count == 0) {
    // One lock per batch of half the thread cache (rpmalloc-style transfer).
    std::lock_guard<std::mutex> lock(_mutex);
    std::uint32_t const want = std::max<std::uint32_t>(h.span_cache_cap / 2, 1);
    while (count < want && !_span_cache.empty()) {
      span_meta* s = _span_cache.back();
      _span_cache.pop_back();
      s->state              = span_state::heap_cached;
      s->owner              = &h;
      h.span_cache[count++] = s;
    }
    h.span_cache_count.store(count, std::memory_order_relaxed);
  }
  if (count == 0) { return nullptr; }
  span_meta* s = h.span_cache[--count];
  h.span_cache_count.store(count, std::memory_order_relaxed);
  return s;
}

void instance::take_from_partial(heap& owner, unsigned c, bin& dest, std::uint32_t want) noexcept
{
  // Called by the owner of @p owner (its thread, or whoever unlinked or locked it).
  std::uint32_t n      = dest.size();
  want                 = std::min(want, dest.cap - n);
  std::uint32_t got    = 0;
  std::size_t const bs = class_size(c);
  while (got < want && owner.partial[c] != nullptr) {
    span_meta& s         = *owner.partial[c];
    unsigned const words = words_of(s);
    std::uint32_t taken  = 0;
    for (unsigned w = 0; w < words && got < want; ++w) {
      std::uint64_t bits = s.free_bits[w];
      while (bits != 0 && got < want) {
        auto const i = static_cast<unsigned>(std::countr_zero(bits));
        bits &= bits - 1;
        dest.slots[n + got] = s.base + (static_cast<std::size_t>(w) * 64U + i) * bs;
        ++got;
        ++taken;
      }
      s.free_bits[w] = bits;
    }
    s.free_count -= taken;
    owner.span_free_blocks[c].sub(taken);
    if (s.free_count == 0) { unlink_partial(owner, s); }
  }
  dest.set_size(n + got);
  owner.span_out[c].add(static_cast<std::int64_t>(got));
}

void instance::refill(heap& h, unsigned c)
{
  h.stats.refills.add(1);
  top_up_spare_heaps();  // a relaxed load unless spares ran out
  // Order: completed limbo batches, remote frees, the heap's spans of this
  // class, free spans (heap, then instance), orphaned batches (event polls),
  // blocks stranded in orphaned / shared heaps, the orphan-threshold reclaim,
  // a new superblock.
  poll_limbo(h);
  if (h.clean[c].size() != 0) { return; }
  drain_remote(h);
  std::uint32_t const want = std::max<std::uint32_t>(h.clean[c].cap / 2, 1);
  // The shared heap is used under _shared_mutex, which heapless threads need:
  // it never blocks on a device synchronize.
  bool const may_block = !h.is_shared;
  int stage            = 0;
  int grows            = 0;
  for (;;) {
    if (h.clean[c].size() != 0) { return; }
    if (h.partial[c] != nullptr) {
      take_from_partial(h, c, h.clean[c], want);
      return;
    }
    if (span_meta* s = take_cached_span(h); s != nullptr) {
      assign_span(h, *s, c);
      continue;
    }
    switch (stage++) {
      case 0: (void)reclaim(h, reclaim_mode::poll); continue;
      case 1: drain_orphan_heaps(&h, c, want); continue;
      case 2:
        if (may_block) { maybe_threshold_reclaim(h); }
        continue;
      default: break;
    }
    // grow() returns nullptr after a blocking reclaim released blocks; bound
    // the retries (then it reports exhaustion instead of reclaiming again).
    if (span_meta* s = grow(h, may_block && ++grows <= 4); s != nullptr) { assign_span(h, *s, c); }
  }
}

span_meta* instance::grow(heap& h, bool allow_blocking)
{
  std::exception_ptr exhausted;
  {
    std::lock_guard<std::mutex> growth(_growth_mutex);
    // Another thread may have grown while this one waited.
    if (span_meta* s = take_instance_span(h); s != nullptr) { return s; }
    try {
      add_superblock(h);
      return take_instance_span(h);
    } catch (pinned_host_pool_exhausted const&) {
      if (!allow_blocking) { throw; }
      exhausted = std::current_exception();
    }
  }
  // Exhausted. Outside _growth_mutex (a device synchronize may wait on
  // unrelated GPU work): wait for a running reclaim, reclaim with a device
  // synchronize, and let the caller retry; give up only if nothing came back.
  std::uint64_t const released = reclaim(h, reclaim_mode::blocking_wait);
  settle_events(h);
  drain_orphan_heaps(nullptr, 0, 0);
  bool spans_back = false;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    spans_back = !_span_cache.empty();
  }
  if (released != 0 || spans_back || h.span_cache_count.load(std::memory_order_relaxed) != 0) {
    return nullptr;
  }
  std::rethrow_exception(exhausted);
}

void instance::add_superblock(heap& h)
{
  std::size_t bytes = _config.superblock_size;
  void* ptr         = nullptr;
  auto give_back    = [&]() noexcept {
    if (::cudaFreeAsync(ptr, _growth_stream) != cudaSuccess) { (void)::cudaGetLastError(); }
  };
  for (int attempt = 0;; ++attempt) {
    h.stats.driver_calls.add(2);
    auto status = ::cudaMallocFromPoolAsync(&ptr, bytes, _pool, _growth_stream);
    if (status != cudaSuccess) {
      (void)::cudaGetLastError();
      auto message = "pinned_host_tcache_resource: growing by " + std::to_string(bytes) +
                     " bytes failed: " + ::cudaGetErrorString(status);
      if (status == cudaErrorMemoryAllocation) { throw pinned_host_pool_exhausted(message); }
      throw rmm::bad_alloc(message);
    }
    // The pool may order this block behind earlier frees on other streams:
    // wait, so every block carved from it is clean (I2, I4).
    status = ::cudaStreamSynchronize(_growth_stream);
    if (status != cudaSuccess) {
      (void)::cudaGetLastError();
      give_back();
      CUCASCADE_CUDA_TRY(status);
    }
    if ((reinterpret_cast<std::uintptr_t>(ptr) & (span_size - 1)) == 0 || attempt == 1) { break; }
    // Aligned below 64 KiB: one span would be lost. Ask for 64 KiB more instead,
    // so every configured span fits (slack <= 64 KiB per superblock).
    give_back();
    bytes += span_size;
  }

  superblock sb;
  sb.ptr           = ptr;
  sb.bytes         = bytes;
  auto const begin = reinterpret_cast<std::uintptr_t>(ptr);
  auto const first = align_up(begin, span_size);
  auto const end   = begin + bytes;
  sb.span_count    = first < end ? static_cast<std::uint32_t>((end - first) / span_size) : 0;
  bool inserted    = false;
  try {
    if (sb.span_count == 0) {
      throw rmm::bad_alloc("pinned_host_tcache_resource: superblock holds no aligned span");
    }
    sb.spans = std::make_unique<span_meta[]>(sb.span_count);
    for (std::uint32_t i = 0; i < sb.span_count; ++i) {
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      sb.spans[i].base  = reinterpret_cast<std::byte*>(first + i * span_size);
      sb.spans[i].state = span_state::instance_cached;
    }
    inserted = true;
    page_map::insert(sb);
    std::lock_guard<std::mutex> lock(_mutex);
    _superblocks.reserve(_superblocks.size() + 1);
    _span_cache.reserve(_spans_total + sb.span_count);
    for (std::uint32_t i = 0; i < sb.span_count; ++i) {
      _span_cache.push_back(&sb.spans[i]);
    }
    _spans_total += sb.span_count;
    _reserved_bytes += bytes;
    _uncarved_bytes += bytes - static_cast<std::size_t>(sb.span_count) * span_size;
    ++_superblock_allocations;
    _superblocks.push_back(std::move(sb));
  } catch (...) {
    if (inserted) { page_map::erase(sb); }
    give_back();
    throw;
  }
}

void instance::drain_orphan_heaps(heap* thief, unsigned c, std::uint32_t want) noexcept
{
  auto scavenge = [&](heap& victim) noexcept {
    // The caller owns @p victim (unlinked under _mutex, or _shared_mutex held).
    drain_remote(victim);
    if (thief != nullptr && thief->clean[c].size() < want) {
      take_from_partial(victim, c, thief->clean[c], want - thief->clean[c].size());
    }
    release_heap_spans(victim, 0);
  };
  heap* list = nullptr;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    list          = _orphan_heaps;
    _orphan_heaps = nullptr;
  }
  if (list != nullptr) {
    heap* last = nullptr;
    for (heap* oh = list; oh != nullptr; oh = oh->list_next) {
      scavenge(*oh);
      last = oh;
    }
    std::lock_guard<std::mutex> lock(_mutex);
    last->list_next = _orphan_heaps;
    _orphan_heaps   = list;
  }
  // The shared heap's spans would otherwise wait for its next user. Try-lock:
  // never wait for a heapless thread, and never when the caller holds it.
  if (thief == nullptr || !thief->is_shared) {
    std::unique_lock<std::mutex> shared(_shared_mutex, std::try_to_lock);
    if (shared.owns_lock() && _shared_heap != nullptr) { scavenge(*_shared_heap); }
  }
}

void instance::return_direct(void* ptr, unsigned c) noexcept
{
  // A heapless deallocate_sync: the block is clean, so it goes straight back
  // to its span as a remote free (lock-free, allocation-free).
  auto* const p = static_cast<std::byte*>(ptr);
  span_meta* s  = page_map::lookup(p);
  assert(s != nullptr && s->size_class == c);
  if (s == nullptr) { return; }
  auto const index =
    static_cast<std::uint32_t>(static_cast<std::size_t>(p - s->base) / class_size(c));
  s->remote_bits[index >> 6].fetch_or(std::uint64_t{1} << (index & 63U), std::memory_order_release);
  if (s->pending.fetch_add(1, std::memory_order_acq_rel) == 0) { remote_push(*s); }
  _direct_returned[c].fetch_add(1, std::memory_order_relaxed);
  _direct_remote_frees.fetch_add(1, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Streams, events, sealing, limbo
// ---------------------------------------------------------------------------

void instance::note_device(int device) noexcept
{
  if (device < 0 || static_cast<std::size_t>(device) >= _devices_seen_words * 64) { return; }
  auto& word              = _devices_seen[static_cast<std::size_t>(device) / 64];
  std::uint64_t const bit = std::uint64_t{1} << (static_cast<unsigned>(device) % 64U);
  if ((word.load(std::memory_order_relaxed) & bit) == 0) {
    word.fetch_or(bit, std::memory_order_relaxed);
  }
}

int instance::device_of(heap& h, cudaStream_t stream, bool refresh, bool may_fill) noexcept
{
  std::uint32_t slot   = 0;
  std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
  int device           = -1;
  bool cached          = false;
  for (std::uint32_t i = 0; i < h.device_cache_cap; ++i) {
    auto& entry = h.devices[i];
    if (entry.stream == stream) {
      if (!refresh) {
        entry.lru = ++h.lru_clock;
        device    = entry.device;
        cached    = true;
        break;
      }
      slot   = i;
      oldest = 0;
      break;
    }
    if (entry.lru < oldest) {
      oldest = entry.lru;
      slot   = i;
    }
  }
  if (!cached) {
    // First sight of this handle (I3: we are inside the call that received it).
    h.stats.driver_calls.add(1);
    if (::cudaStreamGetDevice(stream, &device) != cudaSuccess) {
      (void)::cudaGetLastError();
      h.stats.driver_calls.add(1);
      if (::cudaGetDevice(&device) != cudaSuccess) {
        (void)::cudaGetLastError();
        device = -1;
      }
    }
    h.devices[slot] = stream_device{stream, device, ++h.lru_clock};
    note_device(device);
  }
  // First sight of the device by this heap: fill its event pool in one go, so
  // that sealing never creates an event.
  if (may_fill && device >= 0 && device < _device_count &&
      h.event_pool_ready[static_cast<std::size_t>(device)] == 0) {
    fill_event_pool(h, device);
  }
  return device;
}

std::uint32_t instance::create_events(heap& h, int device, std::uint32_t n) noexcept
{
  // Creates up to @p n events on @p device into the heap's pool (reserved for
  // the heap's whole quota, so this never allocates host memory).
  auto& pool  = h.events[static_cast<std::size_t>(device)];
  int current = -1;
  h.stats.driver_calls.add(1);
  if (::cudaGetDevice(&current) != cudaSuccess) {
    (void)::cudaGetLastError();
    return 0;
  }
  bool switched = false;
  if (device != current) {
    h.stats.driver_calls.add(1);
    if (::cudaSetDevice(device) != cudaSuccess) {
      (void)::cudaGetLastError();
      return 0;
    }
    switched = true;
  }
  std::uint32_t made = 0;
  while (made < n && pool.size() < pool.capacity()) {
    cudaEvent_t event = nullptr;
    h.stats.driver_calls.add(1);
    if (::cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
      (void)::cudaGetLastError();
      break;
    }
    pool.push_back(event);
    ++made;
  }
  h.stats.events_created.add(made);
  if (switched) {
    h.stats.driver_calls.add(1);
    if (::cudaSetDevice(current) != cudaSuccess) { (void)::cudaGetLastError(); }
  }
  return made;
}

std::uint32_t instance::take_instance_events(heap& h, int device, std::uint32_t n) noexcept
{
  auto& pool = h.events[static_cast<std::size_t>(device)];
  std::lock_guard<std::mutex> lock(_mutex);
  auto& shared       = _event_pool[static_cast<std::size_t>(device)];
  std::uint32_t took = 0;
  while (took < n && !shared.empty() && pool.size() < pool.capacity()) {
    pool.push_back(shared.back());
    shared.pop_back();
    ++took;
  }
  return took;
}

void instance::fill_event_pool(heap& h, int device) noexcept
{
  auto const d = static_cast<std::size_t>(device);
  // The quota: one event per set the heap may hold at once, so the pool cannot
  // run dry while all its sets are home.
  std::uint32_t const quota = set_budget(h);
  std::uint32_t const want  = quota - static_cast<std::uint32_t>(h.events[d].size());
  std::uint32_t got         = take_instance_events(h, device, want);
  if (got < want) { got += create_events(h, device, want - got); }
  if (got < want) {
    // Creation failed: retry at the next hand-off; sealing meanwhile falls back
    // to a synchronize (counted as a pool miss).
    h.event_deficit[d] += want - got;
    h.event_deficit_total += want - got;
  }
  h.event_pool_ready[d] = 1;
}

void instance::replenish_events(heap& h) noexcept
{
  // Hand-off slow path: events that left on orphaned sets are replaced from the
  // instance pool, and created (in a batch) only if that is empty.
  for (std::size_t d = 0; d < h.event_deficit.size() && h.event_deficit_total != 0; ++d) {
    std::uint32_t const missing = h.event_deficit[d];
    if (missing == 0) { continue; }
    auto const device = static_cast<int>(d);
    std::uint32_t got = take_instance_events(h, device, missing);
    if (got < missing && _event_orphans.load(std::memory_order_relaxed) != 0) {
      // Orphans whose events completed hand them back first (non-blocking).
      (void)reclaim(h, reclaim_mode::poll);
      got += take_instance_events(h, device, missing - got);
    }
    // Create only what the heap's own seals need (the adoption headroom above
    // it waits for events coming back through reclaim).
    std::size_t const keep = _config.max_limbo_batches + 1;
    std::size_t const have = h.events[d].size();
    if (got < missing && have < keep) {
      got += create_events(
        h, device, std::min<std::uint32_t>(missing - got, static_cast<std::uint32_t>(keep - have)));
    }
    h.event_deficit[d] -= got;
    h.event_deficit_total -= got;
  }
}

cudaEvent_t instance::take_event(heap& h, int device) noexcept
{
  // Seal path: a pop from the pre-filled pool, nothing else.
  if (device >= 0 && device < _device_count) {
    auto& pool = h.events[static_cast<std::size_t>(device)];
    if (!pool.empty()) {
      cudaEvent_t const event = pool.back();
      pool.pop_back();
      return event;
    }
  }
  h.stats.event_pool_misses.add(1);
  return nullptr;
}

void instance::give_event(heap& h, cudaEvent_t event, int device) noexcept
{
  if (event == nullptr) { return; }
  if (device >= 0 && device < _device_count) {
    auto& pool = h.events[static_cast<std::size_t>(device)];
    if (pool.size() < pool.capacity()) {
      pool.push_back(event);  // reserved for the quota: never allocates
      return;
    }
    std::lock_guard<std::mutex> lock(_mutex);
    auto& shared = _event_pool[static_cast<std::size_t>(device)];
    if (shared.size() < shared.capacity()) {
      shared.push_back(event);
      return;
    }
  }
  // Not reachable by the accounting (both pools are reserved for every event
  // that can exist); kept so that a bug costs a destroy, not an allocation.
  h.stats.events_destroyed.add(1);
  h.stats.driver_calls.add(1);
  // No logging here: callers may hold internal locks and a log sink may call back.
  if (::cudaEventDestroy(event) != cudaSuccess) { (void)::cudaGetLastError(); }
}

bool instance::record(heap& h, block_set& set, cudaStream_t stream) noexcept
{
  int device        = set.device;
  cudaEvent_t event = take_event(h, device);
  if (event == nullptr) { return false; }
  h.stats.driver_calls.add(1);
  if (::cudaEventRecord(event, stream) != cudaSuccess) {
    (void)::cudaGetLastError();
    give_event(h, event, device);
    // The cached device may be stale (handle reuse): look it up again, retry
    // once. No pool is filled here: a device first seen now misses (the caller
    // synchronizes) and gets its pool at the next bind.
    device     = device_of(h, stream, true, false);
    set.device = device;
    if (block_set* active = h.active.load(std::memory_order_relaxed);
        active != nullptr && h.bound == stream) {
      active->device = device;
    }
    event = take_event(h, device);
    if (event == nullptr) { return false; }
    h.stats.driver_calls.add(1);
    if (::cudaEventRecord(event, stream) != cudaSuccess) {
      (void)::cudaGetLastError();
      give_event(h, event, device);
      return false;
    }
  }
  set.event        = event;
  set.event_device = device;
  h.stats.seals.add(1);
  return true;
}

bool instance::sync_stream(heap& h, cudaStream_t stream) noexcept
{
  h.stats.blocking_syncs.add(1);
  h.stats.driver_calls.add(1);
  if (::cudaStreamSynchronize(stream) != cudaSuccess) {
    (void)::cudaGetLastError();
    return false;
  }
  return true;
}

void instance::push_limbo(heap& h, block_set* set) noexcept
{
  set->next = nullptr;
  if (h.limbo_tail != nullptr) {
    h.limbo_tail->next = set;
  } else {
    h.limbo_head = set;
  }
  h.limbo_tail = set;
  ++h.limbo_count;
  h.limbo_bytes += set->bytes;
  move_class_counts(h, *set, 0, 2);
}

namespace {
block_set* pop_limbo(heap& h) noexcept
{
  block_set* set = h.limbo_head;
  h.limbo_head   = set->next;
  if (h.limbo_head == nullptr) { h.limbo_tail = nullptr; }
  set->next = nullptr;
  --h.limbo_count;
  h.limbo_bytes -= set->bytes;
  return set;
}
}  // namespace

void instance::poll_limbo(heap& h) noexcept
{
  while (h.limbo_head != nullptr) {
    h.stats.event_queries.add(1);
    h.stats.driver_calls.add(1);
    cudaError_t const status = ::cudaEventQuery(h.limbo_head->event);
    if (status == cudaErrorNotReady) { return; }
    block_set* set = pop_limbo(h);
    move_class_counts(h, *set, 2, 0);
    if (status == cudaSuccess) {
      release_clean_set(h, set);  // I2(b)
    } else {
      (void)::cudaGetLastError();
      set->needs_device_sync = true;
      orphan_set(h, set, true);
    }
  }
}

void instance::enforce_limbo_bound(heap& h) noexcept
{
  bool polled = false;
  while (h.limbo_count > _config.max_limbo_batches || h.limbo_bytes > _config.max_limbo_bytes) {
    if (!polled) {
      polled = true;
      poll_limbo(h);
      continue;
    }
    // Still pending: hand the oldest to the instance instead of blocking.
    block_set* set = pop_limbo(h);
    move_class_counts(h, *set, 2, 0);
    orphan_set(h, set, true);
  }
}

void instance::seal(heap& h, cudaStream_t stream, int c) noexcept
{
  block_set* active = h.active.load(std::memory_order_relaxed);
  assert(active != nullptr && h.bound == stream);
  block_set* batch = take_spare_set(h);
  if (batch == nullptr) {
    // No set for a batch: wait for the stream instead; everything it cached is clean then.
    if (sync_stream(h, stream)) {
      for (unsigned k = 0; k < num_classes; ++k) {
        auto& b               = active->bins[k];
        std::uint32_t const n = b.size();
        for (std::uint32_t i = 0; i < n; ++i) {
          push_clean(h, k, b.slots[i]);
        }
        b.set_size(0);
      }
    } else {
      std::uint64_t lost = 0;
      for (auto& b : active->bins) {
        lost += b.size();
        b.set_size(0);
      }
      h.stats.quarantined_blocks.add(lost);
    }
    active->bytes = 0;
    return;
  }

  if (c < 0) {
    // Bytes trigger: the whole active set becomes the batch, the spare takes its place.
    batch->stream = stream;
    batch->device = active->device;
    std::swap(batch, active);
    // Now `batch` holds the blocks, `active` is the fresh set.
  } else {
    // Bin trigger: the older half of the full bin goes into the batch.
    auto& from            = active->bins[static_cast<unsigned>(c)];
    auto& to              = batch->bins[static_cast<unsigned>(c)];
    std::uint32_t const n = from.size();
    std::uint32_t const k = std::max<std::uint32_t>(n / 2, 1);
    std::memcpy(to.slots, from.slots, k * sizeof(void*));
    std::memmove(from.slots, from.slots + k, (n - k) * sizeof(void*));
    to.set_size(k);
    from.set_size(n - k);
    std::size_t const moved = static_cast<std::size_t>(k) * class_size(static_cast<unsigned>(c));
    active->bytes -= moved;
    batch->bytes  = moved;
    batch->stream = stream;
    batch->device = active->device;
  }

  // One driver call per batch, never per block.
  if (!record(h, *batch, stream)) {
    if (sync_stream(h, stream)) {
      release_clean_set(h, batch);
    } else {
      quarantine_set(h, batch);
    }
  } else {
    push_limbo(h, batch);
  }
  if (c < 0) {
    active->device = batch->device >= 0 ? batch->device : active->device;
    h.active.store(active, std::memory_order_relaxed);
  }
  enforce_limbo_bound(h);
  if (block_set const* bound = h.active.load(std::memory_order_relaxed); bound != nullptr) {
    adopt_tagged_orphans(h, stream, bound->device);
  }
}

void instance::free_with_event(heap& h, void* ptr, unsigned c, cudaStream_t stream) noexcept
{
  block_set* batch = take_spare_set(h);
  if (batch == nullptr) {
    if (sync_stream(h, stream)) {
      push_clean(h, c, ptr);
    } else {
      h.stats.quarantined_blocks.add(1);
    }
    return;
  }
  batch->bins[c].slots[0] = ptr;
  batch->bins[c].set_size(1);
  batch->bytes  = class_size(c);
  batch->stream = stream;
  batch->device = device_of(h, stream, false, true);
  if (!record(h, *batch, stream)) {
    if (sync_stream(h, stream)) {
      release_clean_set(h, batch);
    } else {
      quarantine_set(h, batch);
    }
    return;
  }
  push_limbo(h, batch);
  enforce_limbo_bound(h);
}

void instance::park(heap& h, block_set* set) noexcept
{
  set->lru = ++h.lru_clock;
  if (_config.max_parked_streams == 0 || set->bytes > _config.max_parked_bytes) {
    set->needs_device_sync = true;
    orphan_set(h, set, true);
    return;
  }
  while (h.parked_count >= _config.max_parked_streams ||
         h.parked_bytes + set->bytes > _config.max_parked_bytes) {
    // Evict the least recently used stream. Its handle cannot be used any more
    // (I3), so only a device synchronize can prove its blocks clean.
    std::uint32_t victim = 0;
    for (std::uint32_t i = 1; i < h.parked_count; ++i) {
      if (h.parked[i]->lru < h.parked[victim]->lru) { victim = i; }
    }
    h.stats.evictions.add(1);
    block_set* evicted = h.parked[victim];
    h.parked[victim]   = h.parked[--h.parked_count];
    h.parked_bytes -= evicted->bytes;
    move_class_counts(h, *evicted, 1, 0);
    evicted->needs_device_sync = true;
    orphan_set(h, evicted, true);
  }
  h.parked[h.parked_count++] = set;
  h.parked_bytes += set->bytes;
  move_class_counts(h, *set, 0, 1);
}

bool instance::rebind_to(heap& h, cudaStream_t stream) noexcept
{
  h.stats.rebinds.add(1);
  h.alloc_miss       = unbound_stream();
  block_set* current = h.active.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0; i < h.parked_count; ++i) {
    if (h.parked[i]->stream != stream) { continue; }
    // Pointer moves only; the old stream is never touched (I3).
    block_set* next = h.parked[i];
    h.parked[i]     = h.parked[--h.parked_count];
    h.parked_bytes -= next->bytes;
    move_class_counts(h, *next, 1, 0);
    h.active.store(next, std::memory_order_relaxed);
    h.bound = stream;
    if (current != nullptr) {
      if (current->bytes != 0) {
        park(h, current);
      } else {
        give_spare_set(h, current);
      }
    }
    return true;
  }
  block_set* next = nullptr;
  if (current != nullptr && current->bytes == 0) {
    next    = current;
    current = nullptr;
  } else {
    next = take_spare_set(h);
    if (next == nullptr) { return false; }
  }
  next->stream = stream;
  next->device = device_of(h, stream, false, true);
  h.active.store(next, std::memory_order_relaxed);
  h.bound = stream;
  if (current != nullptr) { park(h, current); }
  return true;
}
bool instance::rebind(heap& h, cudaStream_t stream) noexcept
{
  if (!rebind_to(h, stream)) { return false; }
  // A slow path with the stream in hand: give its event-less orphans an event.
  adopt_tagged_orphans(h, stream, h.active.load(std::memory_order_relaxed)->device);
  return true;
}

bool instance::rebind_for_allocation(heap& h, cudaStream_t stream, unsigned c) noexcept
{
  for (std::uint32_t i = 0; i < h.parked_count; ++i) {
    if (h.parked[i]->stream != stream) { continue; }
    if (h.parked[i]->bins[c].size() == 0) { return false; }
    h.stats.rebinds.add(1);
    h.alloc_miss       = unbound_stream();
    block_set* current = h.active.load(std::memory_order_relaxed);
    block_set* next    = h.parked[i];
    h.parked[i]        = h.parked[--h.parked_count];
    h.parked_bytes -= next->bytes;
    move_class_counts(h, *next, 1, 0);
    h.active.store(next, std::memory_order_relaxed);
    h.bound = stream;
    if (current != nullptr) {
      if (current->bytes != 0) {
        park(h, current);
      } else {
        give_spare_set(h, current);
      }
    }
    adopt_tagged_orphans(h, stream, next->device);
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Reclaim
// ---------------------------------------------------------------------------

namespace {

/// `CUresult cuDevicePrimaryCtxGetState(CUdevice, unsigned int*, int*)` and
/// `CUresult cuDeviceGet(CUdevice*, int)`, spelled with plain types so that no
/// driver header (or link-time libcuda) is needed; CUresult and CUdevice are int.
using primary_ctx_state_fn = int (*)(int, unsigned int*, int*);
using device_get_fn        = int (*)(int*, int);

struct driver_entry_points {
  primary_ctx_state_fn primary_ctx_state{nullptr};
  device_get_fn device_get{nullptr};
};

void* driver_symbol(char const* name) noexcept
{
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult result{};
#if CUDART_VERSION >= 12050
  cudaError_t const status =
    ::cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &result);
#else
  cudaError_t const status = ::cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, &result);
#endif
  if (status != cudaSuccess || result != cudaDriverEntryPointSuccess) {
    (void)::cudaGetLastError();
    return nullptr;
  }
  return fn;
}

/// Resolved once per process; both null if the runtime cannot provide them.
driver_entry_points const& driver() noexcept
{
  static driver_entry_points const points = [] {
    driver_entry_points p;
    p.primary_ctx_state =
      reinterpret_cast<primary_ctx_state_fn>(driver_symbol("cuDevicePrimaryCtxGetState"));
    p.device_get = reinterpret_cast<device_get_fn>(driver_symbol("cuDeviceGet"));
    if (p.primary_ctx_state == nullptr || p.device_get == nullptr) { p = driver_entry_points{}; }
    return p;
  }();
  return points;
}

}  // namespace

instance::sync_result instance::synchronize_devices(heap* h) noexcept
{
  std::uint64_t calls = 1;
  std::uint64_t syncs = 0;
  int current         = -1;
  if (::cudaGetDevice(&current) != cudaSuccess) {
    // Without the current device it cannot be restored: switch nothing.
    (void)::cudaGetLastError();
    if (h != nullptr) { h->stats.driver_calls.add(calls); }
    return {false, false};
  }
  bool ok       = true;
  bool switched = false;
  auto sync_on  = [&](int device) noexcept {
    ++calls;
    if (device != current || switched) {
      if (::cudaSetDevice(device) != cudaSuccess) {
        (void)::cudaGetLastError();
        ok = false;
        return;
      }
      switched = true;
      ++calls;
    }
    ++syncs;
    if (::cudaDeviceSynchronize() != cudaSuccess) {
      (void)::cudaGetLastError();
      ok = false;
    }
  };
  auto const& entry = driver();
  bool const full   = entry.primary_ctx_state != nullptr;
  if (full) {
    // Every device that has an active primary context, i.e. every device on
    // which a runtime stream (and so pending work) can exist. Synchronizing a
    // device without one would create it, so those are skipped.
    for (int device = 0; device < _device_count; ++device) {
      int handle         = 0;
      unsigned int flags = 0;
      int active         = 0;
      calls += 2;
      if (entry.device_get(&handle, device) != 0 ||
          entry.primary_ctx_state(handle, &flags, &active) != 0) {
        ok = false;
        continue;
      }
      if (active != 0) { sync_on(device); }
    }
  } else {
    // Fallback: the devices freeing streams were seen on (their contexts
    // exist). Only if none was seen, the current device; a set whose device is
    // unknown is not released on the strength of this (see reclaim).
    bool any_seen = false;
    for (std::size_t w = 0; w < _devices_seen_words; ++w) {
      std::uint64_t bits = _devices_seen[w].load(std::memory_order_relaxed);
      while (bits != 0) {
        auto const device =
          static_cast<int>(w * 64 + static_cast<unsigned>(std::countr_zero(bits)));
        bits &= bits - 1;
        any_seen = true;
        sync_on(device);
      }
    }
    if (!any_seen) { sync_on(current); }
  }
  if (switched) {
    ++calls;
    if (::cudaSetDevice(current) != cudaSuccess) { (void)::cudaGetLastError(); }
  }
  if (h != nullptr) {
    h->stats.driver_calls.add(calls);
    h->stats.blocking_syncs.add(syncs);
  }
  return {ok, full};
}

std::uint64_t instance::reclaim(heap& h, reclaim_mode mode) noexcept
{
  // One reclaimer at a time; the others skip, except a thread about to report
  // exhaustion, which waits for the running reclaim and then tries itself.
  std::unique_lock<std::mutex> one(_reclaim_mutex, std::defer_lock);
  if (mode == reclaim_mode::blocking_wait) {
    one.lock();
  } else if (!one.try_lock()) {
    return 0;
  }
  block_set* list = nullptr;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    list         = _orphan_sets;
    _orphan_sets = nullptr;
    _event_orphans.store(0, std::memory_order_relaxed);  // all taken; re-added below
    if (mode != reclaim_mode::poll) {
      while (_sync_orphans != nullptr) {
        block_set* const set = _sync_orphans;
        _sync_orphans        = set->next;
        set->next            = list;
        list                 = set;
      }
    }
  }
  if (mode != reclaim_mode::poll) {
    // Only a device synchronize can release tagged (event-less) orphans.
    for (std::size_t b = 0; b < tag_buckets; ++b) {
      std::lock_guard<std::mutex> bucket(_tag_locks[b]);
      while (_tagged[b] != nullptr) {
        block_set* const set = _tagged[b];
        _tagged[b]           = set->next;
        set->next            = list;
        list                 = set;
      }
    }
  }
  if (list == nullptr) { return 0; }

  auto query = [&](block_set& set) noexcept {
    h.stats.event_queries.add(1);
    h.stats.driver_calls.add(1);
    cudaError_t const status = ::cudaEventQuery(set.event);
    if (status == cudaSuccess) { return true; }  // I2(b)
    if (status != cudaErrorNotReady) {
      (void)::cudaGetLastError();
      set.needs_device_sync = true;  // never clean by its event: quarantined until it is
    }
    return false;
  };
  block_set* ready   = nullptr;
  block_set* waiting = nullptr;
  auto put           = [](block_set*& into, block_set* set) noexcept {
    set->next = into;
    into      = set;
  };
  for (block_set* set = list; set != nullptr;) {
    block_set* const next = set->next;
    bool const done       = set->event != nullptr && !set->needs_device_sync && query(*set);
    put(done ? ready : waiting, set);
    set = next;
  }
  if (mode != reclaim_mode::poll && waiting != nullptr) {
    h.stats.blocking_reclaims.add(1);
    sync_result const synced = synchronize_devices(&h);
    if (synced.ok) {
      // I2(c) for sets without an event: every device that can run work was
      // synchronized after their frees (in the fallback only those whose
      // device is known). A set with an event is released only on its own
      // event's success.
      block_set* still = nullptr;
      while (waiting != nullptr) {
        block_set* const next = waiting->next;
        bool done             = false;
        if (waiting->event != nullptr) {
          done = query(*waiting);
        } else {
          done = synced.full || waiting->device >= 0;
        }
        put(done ? ready : still, waiting);
        waiting = next;
      }
      waiting = still;
    }
  }

  std::uint64_t released = 0;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    for (block_set* set = ready; set != nullptr; set = set->next) {
      for (unsigned c = 0; c < num_classes; ++c) {
        std::uint32_t const n = set->bins[c].size();
        if (n != 0) { _orphan_blocks[c].fetch_sub(n, std::memory_order_relaxed); }
        released += n;
      }
      if (set->sync_counted) {
        _orphan_sync_bytes.fetch_sub(set->bytes, std::memory_order_relaxed);
        _sync_orphan_count.fetch_sub(1, std::memory_order_relaxed);
      }
      set->sync_counted = false;
      if (set->tagged) {
        set->tagged = false;
        _tagged_orphans.fetch_sub(1, std::memory_order_relaxed);
      }
      // Its event goes to the instance pool (reserved: never allocates), not to
      // the reclaiming heap, whose quota is already complete.
      if (set->event != nullptr) {
        auto& pool = _event_pool[static_cast<std::size_t>(set->event_device)];
        if (pool.size() < pool.capacity()) {
          pool.push_back(set->event);
          set->event = nullptr;
        }
      }
    }
    block_set* tagged_back = nullptr;
    while (waiting != nullptr) {
      block_set* const next = waiting->next;
      if (waiting->needs_device_sync && !waiting->sync_counted) {
        waiting->sync_counted = true;
        _orphan_sync_bytes.fetch_add(waiting->bytes, std::memory_order_relaxed);
        _sync_orphan_count.fetch_add(1, std::memory_order_relaxed);
      }
      block_set** into = &_orphan_sets;
      if (waiting->tagged) {
        into = &tagged_back;
      } else if (waiting->needs_device_sync) {
        into = &_sync_orphans;
      } else {
        _event_orphans.fetch_add(1, std::memory_order_relaxed);
      }
      waiting->next = *into;
      *into         = waiting;
      waiting       = next;
    }
    waiting = tagged_back;
  }
  while (waiting != nullptr) {  // tagged sets go back to their buckets
    block_set* const set = waiting;
    waiting              = set->next;
    std::size_t const b  = tag_bucket(set->stream);
    std::lock_guard<std::mutex> bucket(_tag_locks[b]);
    set->next  = _tagged[b];
    _tagged[b] = set;
  }
  one.unlock();
  while (ready != nullptr) {
    block_set* const next    = ready->next;
    ready->next              = nullptr;
    ready->needs_device_sync = false;
    ++h.owned_sets;
    release_clean_set(h, ready);
    ready = next;
  }
  return released;
}

void instance::maybe_threshold_reclaim(heap& h) noexcept
{
  // Thread churn would otherwise let orphans that only a device synchronize
  // can reclaim grow without bound (pinned bytes, and host memory for their
  // block sets). orphan_set raises the flag; any allocation slow path acts.
  if (!_sync_reclaim_due.load(std::memory_order_relaxed)) { return; }
  if (!_sync_reclaim_due.exchange(false, std::memory_order_relaxed)) { return; }
  auto over = [&] {
    return _orphan_sync_bytes.load(std::memory_order_relaxed) >
             _config.orphan_sync_threshold_bytes ||
           _sync_orphan_count.load(std::memory_order_relaxed) > _config.orphan_sync_threshold_sets;
  };
  if (!over()) { return; }
  (void)reclaim(h, reclaim_mode::blocking_try);
  // What came back may land in spans of exited threads' heaps: sweep them.
  drain_orphan_heaps(nullptr, 0, 0);
  if (over()) { _sync_reclaim_due.store(true, std::memory_order_relaxed); }  // busy or failed
}

void instance::trim()
{
  // Never attaches a heap (W1): the thread's own heap if it has one, else the
  // shared heap, whose blocking reclaim is acceptable for an explicit trim.
  auto run = [&](heap& h) {
    (void)reclaim(h, reclaim_mode::blocking_wait);
    settle_events(h);
    if (h.is_shared) {
      // Not a thread's working cache: what the reclaim put in its bins goes
      // back to the spans (remote frees to their owners), then its own spans.
      for (unsigned c = 0; c < num_classes; ++c) {
        auto& b = h.clean[c];
        if (b.size() != 0) {
          return_to_spans(h, c, b.slots, b.size());
          b.set_size(0);
        }
      }
      drain_remote(h);
      release_heap_spans(h, 0);
    }
    // Last, so that the remote frees pushed above are merged: orphaned heaps
    // retire their fully free spans to the instance.
    drain_orphan_heaps(h.is_shared ? &h : nullptr, 0, 0);
  };
  if (heap* h = find_heap(); h != nullptr) {
    run(*h);
    return;
  }
  std::lock_guard<std::mutex> lock(_shared_mutex);
  run(*_shared_heap);
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

std::uint64_t instance::live_bytes_unlocked() const noexcept
{
  // Same sums as stats(), without allocating (the destructor uses it).
  std::lock_guard<std::mutex> lock(_mutex);
  std::uint64_t live = 0;
  for (unsigned c = 0; c < num_classes; ++c) {
    std::int64_t n = -static_cast<std::int64_t>(_orphan_blocks[c].load(std::memory_order_relaxed)) -
                     _direct_returned[c].load(std::memory_order_relaxed);
    for (heap const* h : _heaps) {
      n += h->span_out[c].get() - h->clean[c].size() -
           static_cast<std::int64_t>(h->parked_blocks[c].get() + h->limbo_blocks[c].get());
      if (block_set const* active = h->active.load(std::memory_order_relaxed); active != nullptr) {
        n -= active->bins[c].size();
      }
    }
    if (n > 0) { live += static_cast<std::uint64_t>(n) * class_size(c); }
  }
  return live;
}

pinned_host_tcache_stats instance::stats() const
{
  pinned_host_tcache_stats out{};
  out.classes.resize(num_classes);
  std::array<std::int64_t, num_classes> taken{};
  std::array<std::int64_t, num_classes> clean{};
  std::array<std::int64_t, num_classes> streamed{};
  std::array<std::int64_t, num_classes> parked{};
  std::array<std::int64_t, num_classes> limbo{};
  std::array<std::int64_t, num_classes> orphaned{};

  std::lock_guard<std::mutex> lock(_mutex);
  for (heap const* h : _heaps) {
    block_set const* active = h->active.load(std::memory_order_relaxed);
    for (unsigned c = 0; c < num_classes; ++c) {
      taken[c] += h->span_out[c].get();
      clean[c] += h->clean[c].size();
      parked[c] += static_cast<std::int64_t>(h->parked_blocks[c].get());
      limbo[c] += static_cast<std::int64_t>(h->limbo_blocks[c].get());
      if (active != nullptr) { streamed[c] += active->bins[c].size(); }
    }
    out.spans_heap_cached += h->span_cache_count.load(std::memory_order_relaxed);
    bool orphaned = false;
    for (heap const* oh = _orphan_heaps; oh != nullptr && !orphaned; oh = oh->list_next) {
      orphaned = oh == h;
    }
    std::uint64_t heap_spans      = h->span_cache_count.load(std::memory_order_relaxed);
    std::uint64_t heap_free_bytes = heap_spans * span_size;
    for (unsigned c = 0; c < num_classes; ++c) {
      auto const spans = h->assigned_spans[c].get();
      auto const free  = std::max<std::int64_t>(h->span_free_blocks[c].get(), 0);
      out.classes[c].assigned_spans += spans;
      out.classes[c].span_free_blocks += static_cast<std::uint64_t>(free);
      heap_spans += spans;
      heap_free_bytes += static_cast<std::uint64_t>(free) * class_size(c);
    }
    if (orphaned) {
      out.orphan_heap_spans += heap_spans;
      out.orphan_heap_free_bytes += heap_free_bytes;
    }
    auto const& s = h->stats;
    out.refills += s.refills.get();
    out.flushes += s.flushes.get();
    out.rebinds += s.rebinds.get();
    out.seals += s.seals.get();
    out.event_queries += s.event_queries.get();
    out.blocking_syncs += s.blocking_syncs.get();
    out.driver_calls += s.driver_calls.get();
    out.remote_frees += s.remote_frees.get();
    out.orphaned_sets += s.orphaned_sets.get();
    out.quarantined_blocks += s.quarantined_blocks.get();
    out.evictions += s.evictions.get();
    out.orphans_sealed_by_stream += s.orphans_sealed_by_stream.get();
    out.shared_heap_frees += s.shared_heap_frees.get();
    out.blocking_reclaims += s.blocking_reclaims.get();
    out.allocate_slow_paths += s.allocate_slow_paths.get();
    out.events_created += s.events_created.get();
    out.events_destroyed += s.events_destroyed.get();
    out.event_pool_misses += s.event_pool_misses.get();
  }
  for (unsigned c = 0; c < num_classes; ++c) {
    orphaned[c] = static_cast<std::int64_t>(_orphan_blocks[c].load(std::memory_order_relaxed));
    // Returned straight to spans by heapless frees: no heap counted them back.
    taken[c] -= _direct_returned[c].load(std::memory_order_relaxed);
  }
  out.direct_remote_frees    = _direct_remote_frees.load(std::memory_order_relaxed);
  out.block_sets             = _all_sets.size();
  out.sync_orphan_sets       = _sync_orphan_count.load(std::memory_order_relaxed);
  out.heaps                  = _heaps.size();
  out.orphaned_heaps         = _orphaned_heaps;
  out.reserved_bytes         = _reserved_bytes;
  out.superblocks            = _superblocks.size();
  out.superblock_allocations = _superblock_allocations;
  out.spans_total            = _spans_total;
  out.uncarved_bytes         = _uncarved_bytes;
  out.spans_instance_cached  = _span_cache.size();
  auto const cached          = out.spans_heap_cached + out.spans_instance_cached;
  out.spans_in_use           = out.spans_total > cached ? out.spans_total - cached : 0;
  auto const clamp           = [](std::int64_t v) {
    return static_cast<std::uint64_t>(std::max<std::int64_t>(v, 0));
  };
  for (unsigned c = 0; c < num_classes; ++c) {
    auto& cls             = out.classes[c];
    cls.block_size        = class_size(c);
    cls.clean_bin_blocks  = clamp(clean[c]);
    cls.stream_bin_blocks = clamp(streamed[c]);
    cls.parked_blocks     = clamp(parked[c]);
    cls.limbo_blocks      = clamp(limbo[c]);
    cls.orphaned_blocks   = clamp(orphaned[c]);
    cls.net_taken_blocks  = taken[c];
    out.span_free_bytes += cls.span_free_blocks * class_size(c);
    out.span_tail_bytes +=
      cls.assigned_spans * (span_size - std::size_t{blocks_per_span(c)} * class_size(c));
    cls.live_blocks = clamp(taken[c] - clean[c] - streamed[c] - parked[c] - limbo[c] - orphaned[c]);
    out.live_bytes += cls.live_blocks * cls.block_size;
  }
  out.large_net_bytes  = large_live_bytes.load(std::memory_order_relaxed);
  out.large_live_bytes = clamp(out.large_net_bytes);
  return out;
}

}  // namespace tcache
}  // namespace detail

pinned_host_tcache_stats& pinned_host_tcache_stats::operator+=(
  pinned_host_tcache_stats const& other)
{
  for (auto [mine, theirs] : {std::pair{&reserved_bytes, other.reserved_bytes},
                              std::pair{&superblocks, other.superblocks},
                              std::pair{&spans_total, other.spans_total},
                              std::pair{&spans_in_use, other.spans_in_use},
                              std::pair{&spans_heap_cached, other.spans_heap_cached},
                              std::pair{&spans_instance_cached, other.spans_instance_cached},
                              std::pair{&live_bytes, other.live_bytes},
                              std::pair{&large_live_bytes, other.large_live_bytes},
                              std::pair{&heaps, other.heaps},
                              std::pair{&orphaned_heaps, other.orphaned_heaps},
                              std::pair{&refills, other.refills},
                              std::pair{&flushes, other.flushes},
                              std::pair{&rebinds, other.rebinds},
                              std::pair{&seals, other.seals},
                              std::pair{&event_queries, other.event_queries},
                              std::pair{&blocking_syncs, other.blocking_syncs},
                              std::pair{&blocking_reclaims, other.blocking_reclaims},
                              std::pair{&evictions, other.evictions},
                              std::pair{&orphans_sealed_by_stream, other.orphans_sealed_by_stream},
                              std::pair{&shared_heap_frees, other.shared_heap_frees},
                              std::pair{&direct_remote_frees, other.direct_remote_frees},
                              std::pair{&allocate_slow_paths, other.allocate_slow_paths},
                              std::pair{&block_sets, other.block_sets},
                              std::pair{&sync_orphan_sets, other.sync_orphan_sets},
                              std::pair{&span_free_bytes, other.span_free_bytes},
                              std::pair{&span_tail_bytes, other.span_tail_bytes},
                              std::pair{&uncarved_bytes, other.uncarved_bytes},
                              std::pair{&orphan_heap_spans, other.orphan_heap_spans},
                              std::pair{&orphan_heap_free_bytes, other.orphan_heap_free_bytes},
                              std::pair{&driver_calls, other.driver_calls},
                              std::pair{&superblock_allocations, other.superblock_allocations},
                              std::pair{&remote_frees, other.remote_frees},
                              std::pair{&orphaned_sets, other.orphaned_sets},
                              std::pair{&quarantined_blocks, other.quarantined_blocks},
                              std::pair{&events_created, other.events_created},
                              std::pair{&events_destroyed, other.events_destroyed},
                              std::pair{&event_pool_misses, other.event_pool_misses}}) {
    *mine += theirs;
  }
  if (classes.size() < other.classes.size()) { classes.resize(other.classes.size()); }
  for (std::size_t c = 0; c < other.classes.size(); ++c) {
    auto& mine        = classes[c];
    auto const& their = other.classes[c];
    mine.block_size   = their.block_size;
    mine.live_blocks += their.live_blocks;
    mine.clean_bin_blocks += their.clean_bin_blocks;
    mine.stream_bin_blocks += their.stream_bin_blocks;
    mine.parked_blocks += their.parked_blocks;
    mine.limbo_blocks += their.limbo_blocks;
    mine.orphaned_blocks += their.orphaned_blocks;
    mine.net_taken_blocks += their.net_taken_blocks;
    mine.assigned_spans += their.assigned_spans;
    mine.span_free_blocks += their.span_free_blocks;
  }
  // Recompute what depends on the (signed) net counters.
  large_net_bytes += other.large_net_bytes;
  large_live_bytes = large_net_bytes > 0 ? static_cast<std::uint64_t>(large_net_bytes) : 0;
  live_bytes       = 0;
  for (auto& cls : classes) {
    std::int64_t const live =
      cls.net_taken_blocks -
      static_cast<std::int64_t>(cls.clean_bin_blocks + cls.stream_bin_blocks + cls.parked_blocks +
                                cls.limbo_blocks + cls.orphaned_blocks);
    cls.live_blocks = live > 0 ? static_cast<std::uint64_t>(live) : 0;
    live_bytes += cls.live_blocks * cls.block_size;
  }
  return *this;
}

}  // namespace memory
}  // namespace cucascade
