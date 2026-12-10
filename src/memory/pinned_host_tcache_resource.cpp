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

// Front end of pinned_host_tcache_resource: the thread-local heap lookup, the
// lock-free fast paths, heap attach / adoption / thread exit, and the large
// path. The heap machinery behind the fast paths is in
// pinned_host_tcache_heap.cpp.

#include "pinned_host_tcache_fast.hpp"
#include "pinned_host_tcache_internal.hpp"

#include <cucascade/error.hpp>
#include <cucascade/memory/pinned_host_tcache_resource.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace cucascade {
namespace memory {

namespace detail {
namespace tcache {

namespace {

/// Instance ids; 0 marks an empty TLS entry.
std::atomic<std::uint64_t> g_next_instance_id{1};

/// Thread-local cache of {instance id, heap}. Trivially constructible and
/// destructible so the fast path reads it without a TLS init guard, and it
/// stays readable while the thread's other thread_local destructors run.
struct tls_entry {
  std::uint64_t id;
  heap* h;
};
inline constexpr int tls_ways = 4;
struct tls_state {
  tls_entry entries[tls_ways];
  std::uint64_t serial;  ///< current_thread_serial(), 0 until first asked
  heap* attached;        ///< Heaps attached to this thread, via heap::tls_next
  bool exiting;          ///< The reaper ran: no further heap is attached
};
constinit thread_local tls_state t_tls{};

/// Its destructor detaches the thread's heaps at thread exit. Registered (by
/// the C++ runtime) the first time a heap is attached to the thread.
struct tls_reaper {
  bool armed{false};
  tls_reaper() noexcept                    = default;
  tls_reaper(tls_reaper const&)            = delete;
  tls_reaper& operator=(tls_reaper const&) = delete;
  ~tls_reaper();
};
thread_local tls_reaper t_reaper;

tls_reaper::~tls_reaper()
{
  // I7: nothing on this path calls CUDA; I8: nothing allocates.
  t_tls.exiting = true;
  for (auto& entry : t_tls.entries) {
    entry = tls_entry{0, nullptr};
  }
  heap* h        = t_tls.attached;
  t_tls.attached = nullptr;
  while (h != nullptr) {
    heap* const next        = h->tls_next;
    control_block* const cb = h->cb;
    bool destroyed          = false;
    {
      std::lock_guard<std::mutex> lock(cb->mutex);
      if (cb->alive) {
        cb->inst->detach_at_thread_exit(*h);  // hands the caches back
      } else if (cb->inst != nullptr) {
        h->attached = false;  // quiesced: its destructor deletes the heap
        h->tls_next = nullptr;
      } else {
        destroyed = true;  // its sets and events are gone; the heap is ours
      }
    }
    if (destroyed) { delete h; }
    cb->release();
    h = next;
  }
}

[[nodiscard]] inline heap* cached_heap(std::uint64_t id) noexcept
{
  auto const& front = t_tls.entries[0];
  return front.id == id ? front.h : nullptr;
}

void install_front(std::uint64_t id, heap* h) noexcept
{
  for (int i = tls_ways - 1; i > 0; --i) {
    t_tls.entries[i] = t_tls.entries[i - 1];
  }
  t_tls.entries[0] = tls_entry{id, h};
}

}  // namespace

void instance::prune_dead(heap*& list) noexcept
{
  for (heap** link = &list; *link != nullptr;) {
    heap* const h = *link;
    if (!h->dead.load(std::memory_order_acquire)) {
      link = &h->tls_next;
      continue;
    }
    *link = h->tls_next;
    for (auto& entry : t_tls.entries) {
      if (entry.h == h) { entry = tls_entry{0, nullptr}; }
    }
    control_block* const cb = h->cb;
    delete h;  // its instance is gone and touches it no more
    cb->release();
  }
}

namespace {
std::atomic<std::uint64_t> g_next_thread_serial{1};
}  // namespace

std::uint64_t current_thread_serial() noexcept
{
  if (t_tls.serial == 0) {
    t_tls.serial = g_next_thread_serial.fetch_add(1, std::memory_order_relaxed);
  }
  return t_tls.serial;
}

// ---------------------------------------------------------------------------
// Heap lookup, attach, adoption, thread exit
// ---------------------------------------------------------------------------

heap* instance::find_heap() const noexcept
{
  for (int i = 0; i < tls_ways; ++i) {
    if (t_tls.entries[i].id == id) {
      heap* const h = t_tls.entries[i].h;
      if (i != 0) {
        for (int j = i; j > 0; --j) {
          t_tls.entries[j] = t_tls.entries[j - 1];
        }
        t_tls.entries[0] = tls_entry{id, h};
      }
      return h;
    }
  }
  for (heap* h = t_tls.attached; h != nullptr; h = h->tls_next) {
    if (h->inst_id == id) {
      install_front(id, h);
      return h;
    }
  }
  return nullptr;
}

void instance::attach(heap& h) noexcept
{
  // Called with h unlinked from every instance list; `attached` was set under _mutex.
  h.owner_thread.store(thread_pointer(), std::memory_order_relaxed);
  h.tls_next     = t_tls.attached;
  t_tls.attached = &h;
  cb->acquire();
  // Arms the reaper: the first odr-use of t_reaper registers its destructor.
  t_reaper.armed = true;
  install_front(id, &h);
}

void instance::note_adoptable() noexcept
{
  // Caller holds _mutex.
  _adoptable.store(
    static_cast<std::uint32_t>(_orphaned_heaps) + _spare_count.load(std::memory_order_relaxed),
    std::memory_order_relaxed);
}

heap* instance::acquire_heap(bool may_allocate)
{
  if (t_tls.exiting) { return nullptr; }
  if (heap* h = find_heap(); h != nullptr) { return h; }
  prune_dead(t_tls.attached);
  // A heapless thread retries on each free; this keeps that check cheap.
  if (!may_allocate && _adoptable.load(std::memory_order_relaxed) == 0) { return nullptr; }

  heap* h = nullptr;
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_orphan_heaps != nullptr) {
      h             = _orphan_heaps;
      _orphan_heaps = h->list_next;
      --_orphaned_heaps;
    } else if (_spare_heaps != nullptr) {
      h            = _spare_heaps;
      _spare_heaps = h->list_next;
      _spare_count.fetch_sub(1, std::memory_order_relaxed);
    }
    note_adoptable();
    if (h != nullptr) {
      h->list_next = nullptr;
      h->attached  = true;
    }
  }
  if (h == nullptr) {
    if (!may_allocate) { return nullptr; }
    auto created = create_heap(false);
    std::lock_guard<std::mutex> lock(_mutex);
    _heaps.push_back(created.get());
    h           = created.release();
    h->attached = true;
  }
  attach(*h);
  // An adopted heap replaces the events its previous thread's exit handed over.
  settle_events(*h);
  if (may_allocate) {
    top_up_sets(*h);
    top_up_spare_heaps();
  }
  return h;
}

void instance::top_up_spare_heaps() noexcept
{
  // Spares let threads whose first calls are frees get a heap without
  // allocating (I8). Called from allocation slow paths; a relaxed load when full.
  try {
    while (_spare_count.load(std::memory_order_relaxed) < _spare_target) {
      auto spare = create_heap(false);
      std::lock_guard<std::mutex> lock(_mutex);
      _heaps.push_back(spare.get());
      spare->list_next = _spare_heaps;
      _spare_heaps     = spare.release();
      _spare_count.fetch_add(1, std::memory_order_relaxed);
      note_adoptable();
    }
  } catch (...) {
    // Only an optimization; such threads use the shared heap meanwhile.
  }
}

void instance::detach_at_thread_exit(heap& h) noexcept
{
  // I7: no CUDA call. I8: no allocation (every container below was reserved).
  drain_remote(h);
  for (unsigned c = 0; c < num_classes; ++c) {
    auto& b = h.clean[c];
    if (b.size() != 0) {
      return_to_spans(h, c, b.slots, b.size());
      b.set_size(0);
    }
  }
  // Stream-ordered blocks cannot be checked without CUDA: the orphan list keeps
  // them until an event query or a device synchronize proves them clean.
  if (block_set* active = h.active.load(std::memory_order_relaxed); active != nullptr) {
    h.active.store(nullptr, std::memory_order_relaxed);
    h.bound      = unbound_stream();
    h.alloc_miss = unbound_stream();
    if (active->bytes != 0) {
      move_class_counts(h, *active, -1, 0);
      active->needs_device_sync = true;
      orphan_set(h, active, false);
    } else {
      give_spare_set(h, active);
    }
  }
  while (h.parked_count != 0) {
    block_set* set = h.parked[--h.parked_count];
    h.parked_bytes -= set->bytes;
    move_class_counts(h, *set, 1, 0);
    set->needs_device_sync = true;
    orphan_set(h, set, false);
  }
  while (h.limbo_head != nullptr) {
    block_set* set = h.limbo_head;
    h.limbo_head   = set->next;
    --h.limbo_count;
    h.limbo_bytes -= set->bytes;
    move_class_counts(h, *set, 2, 0);
    orphan_set(h, set, false);
  }
  h.limbo_tail = nullptr;
  release_heap_spans(h, 0);

  h.owner_thread.store(0, std::memory_order_relaxed);
  h.tls_next = nullptr;
  std::lock_guard<std::mutex> lock(_mutex);
  h.attached    = false;
  h.list_next   = _orphan_heaps;
  _orphan_heaps = &h;
  ++_orphaned_heaps;
  note_adoptable();
}

// ---------------------------------------------------------------------------
// Small path entry points behind the fast paths
// ---------------------------------------------------------------------------

void* instance::allocate_small(heap* h, unsigned c, cudaStream_t stream, bool sync)
{
  if (h == nullptr) { h = acquire_heap(true); }
  if (h == nullptr) {
    std::lock_guard<std::mutex> lock(_shared_mutex);
    return allocate_on(*_shared_heap, c, stream, sync);
  }
  return allocate_on(*h, c, stream, sync);
}

void instance::deallocate_small(
  heap* h, void* ptr, unsigned c, cudaStream_t stream, bool sync) noexcept
{
  if (h == nullptr) {
    try {
      h = acquire_heap(false);  // never allocates
    } catch (...) {
      h = nullptr;
    }
  }
  if (h == nullptr) {
    if (sync) {
      return_direct(ptr, c);  // clean: no heap needed
      return;
    }
    std::lock_guard<std::mutex> lock(_shared_mutex);
    _shared_heap->stats.shared_heap_frees.add(1);
    deallocate_on(*_shared_heap, ptr, c, stream, sync);
    settle_events(*_shared_heap);
    return;
  }
  deallocate_on(*h, ptr, c, stream, sync);
  // Hand-off slow path: replace events that left on orphaned sets.
  settle_events(*h);
}

unsigned checked_class(std::size_t bytes, std::size_t alignment)
{
  if (!valid_alignment(alignment)) {
    throw std::invalid_argument(
      "pinned_host_tcache_resource: alignment " + std::to_string(alignment) +
      " is not a power of two no larger than " + std::to_string(max_alignment));
  }
  return class_for(bytes, alignment);
}

}  // namespace tcache
}  // namespace detail

// ---------------------------------------------------------------------------
// pinned_host_tcache_resource
// ---------------------------------------------------------------------------

namespace {

namespace tc = detail::tcache;

[[nodiscard]] std::uint64_t next_instance_id() noexcept
{
  return tc::g_next_instance_id.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

pinned_host_tcache_resource::pinned_host_tcache_resource(pinned_host_mempool_resource& upstream,
                                                         int numa_node,
                                                         pinned_host_tcache_config config)
  : _id(next_instance_id()),
    _small_threshold(config.small_threshold),
    _stream_cache_bytes(config.stream_cache_bytes),
    _numa_node(numa_node),
    _pool(upstream.pool_for_numa_node(numa_node)),
    _upstream(&upstream),
    _impl(nullptr)
{
  // Validate before allocating anything, so a bad configuration leaks nothing.
  config = tc::validate_config(config);
  if (_pool == nullptr) {
    throw std::invalid_argument(
      "pinned_host_tcache_resource: the upstream has no pool for NUMA node " +
      std::to_string(numa_node));
  }
  _impl = new tc::instance(_id, _pool, config);
}

void pinned_host_tcache_resource::quiesce() noexcept { _impl->quiesce(); }

pinned_host_tcache_resource::~pinned_host_tcache_resource() { delete _impl; }

pinned_host_tcache_config const& pinned_host_tcache_resource::config() const noexcept
{
  return _impl->config();
}

pinned_host_tcache_stats pinned_host_tcache_resource::stats() const { return _impl->stats(); }

void pinned_host_tcache_resource::trim() { _impl->trim(); }

pinned_host_tcache_resource::thread_cache* pinned_host_tcache_resource::local_cache() noexcept
{
  if (auto* h = tc::cached_heap(_id); h != nullptr) { return h; }
  return _impl->find_heap();
}

pinned_host_tcache_resource::thread_cache* pinned_host_tcache_resource::validate(
  thread_cache* cache) const noexcept
{
  // A wrapper's cache may be stale (its thread exited and the heap was
  // adopted) or belong to another instance; either falls back to the lookup.
  if (cache == nullptr || cache->inst_id != _id ||
      cache->owner_thread.load(std::memory_order_relaxed) != tc::thread_pointer()) {
    return tc::cached_heap(_id);
  }
  return cache;
}

void* pinned_host_tcache_resource::allocate(::cuda::stream_ref stream,
                                            std::size_t bytes,
                                            std::size_t alignment)
{
  return allocate_impl(tc::cached_heap(_id), stream.get(), false, bytes, alignment);
}

void* pinned_host_tcache_resource::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  return allocate_impl(tc::cached_heap(_id), nullptr, true, bytes, alignment);
}

void pinned_host_tcache_resource::deallocate(::cuda::stream_ref stream,
                                             void* ptr,
                                             std::size_t bytes,
                                             std::size_t alignment) noexcept
{
  deallocate_impl(tc::cached_heap(_id), stream.get(), false, ptr, bytes, alignment);
}

void pinned_host_tcache_resource::deallocate_sync(void* ptr,
                                                  std::size_t bytes,
                                                  std::size_t alignment) noexcept
{
  deallocate_impl(tc::cached_heap(_id), nullptr, true, ptr, bytes, alignment);
}

void* pinned_host_tcache_resource::allocate(thread_cache* cache,
                                            ::cuda::stream_ref stream,
                                            std::size_t bytes,
                                            std::size_t alignment)
{
  return allocate_impl(validate(cache), stream.get(), false, bytes, alignment);
}

void* pinned_host_tcache_resource::allocate_sync(thread_cache* cache,
                                                 std::size_t bytes,
                                                 std::size_t alignment)
{
  return allocate_impl(validate(cache), nullptr, true, bytes, alignment);
}

void pinned_host_tcache_resource::deallocate(thread_cache* cache,
                                             ::cuda::stream_ref stream,
                                             void* ptr,
                                             std::size_t bytes,
                                             std::size_t alignment) noexcept
{
  deallocate_impl(validate(cache), stream.get(), false, ptr, bytes, alignment);
}

void pinned_host_tcache_resource::deallocate_sync(thread_cache* cache,
                                                  void* ptr,
                                                  std::size_t bytes,
                                                  std::size_t alignment) noexcept
{
  deallocate_impl(validate(cache), nullptr, true, ptr, bytes, alignment);
}

void* pinned_host_tcache_resource::allocate_large(cudaStream_t stream,
                                                  std::size_t bytes,
                                                  std::size_t alignment)
{
  if (!tc::valid_alignment(alignment)) {
    throw std::invalid_argument(
      "pinned_host_tcache_resource: alignment " + std::to_string(alignment) +
      " is not a power of two no larger than " + std::to_string(tc::max_alignment));
  }
  void* ptr         = nullptr;
  auto const status = ::cudaMallocFromPoolAsync(&ptr, bytes, _pool, stream);
  if (status != cudaSuccess) {
    (void)::cudaGetLastError();
    auto message = "pinned_host_tcache_resource: allocating " + std::to_string(bytes) +
                   " bytes failed: " + ::cudaGetErrorString(status);
    if (status == cudaErrorMemoryAllocation) { throw pinned_host_pool_exhausted(message); }
    throw rmm::bad_alloc(message);
  }
  if ((reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) != 0) {
    if (::cudaFreeAsync(ptr, stream) != cudaSuccess) { (void)::cudaGetLastError(); }
    throw rmm::bad_alloc("pinned_host_tcache_resource: pool returned memory aligned below " +
                         std::to_string(alignment));
  }
  _impl->large_live_bytes.fetch_add(static_cast<std::int64_t>(bytes), std::memory_order_relaxed);
  return ptr;
}

void pinned_host_tcache_resource::deallocate_large(cudaStream_t stream,
                                                   void* ptr,
                                                   std::size_t bytes) noexcept
{
  // The pool is found from the pointer, so any instance can free it.
  if (::cudaFreeAsync(ptr, stream) != cudaSuccess) {
    (void)::cudaGetLastError();
    return;
  }
  _impl->large_live_bytes.fetch_sub(static_cast<std::int64_t>(bytes), std::memory_order_relaxed);
}

}  // namespace memory
}  // namespace cucascade
