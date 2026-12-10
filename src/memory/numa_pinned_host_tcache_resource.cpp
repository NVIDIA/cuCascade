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

// Per-NUMA-node dispatch over pinned_host_tcache_resource instances. The hot
// path is one thread-local access (the routing block below) and the instances'
// cached-heap entry points.

#include "pinned_host_tcache_fast.hpp"
#include "rseq_cpu.hpp"

#include <cucascade/memory/numa_pinned_host_tcache_resource.hpp>
#include <cucascade/memory/thread_numa.hpp>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cucascade {
namespace memory {

namespace {

/// Wrapper ids; never reused, 0 marks an empty routing entry.
std::atomic<std::uint64_t> g_next_wrapper_id{1};

/// The calling thread's routing for one wrapper: its node's instance slot
/// (`pinned_threads`) and its thread cache of every instance. Trivially
/// constructible and destructible: nothing to clean up at thread exit, and an
/// entry of a destroyed wrapper is never matched again (ids are not reused).
/// The cached thread_cache pointers are validated by the instances on use, so
/// a stale one (its thread's heaps were handed back during thread exit) only
/// costs a fallback lookup.
struct routing_entry {
  std::uint64_t id;
  std::uint32_t slot;
  std::uint32_t pad;
  pinned_host_tcache_resource::thread_cache* caches[numa_pinned_host_tcache_resource::cached_nodes];
};
/// Two wrappers used alternately by one thread both stay routed.
inline constexpr int routing_ways = 2;
struct routing_block {
  routing_entry entries[routing_ways];
};
constinit thread_local routing_block t_routing{};

/// Marks a CPU without a node in the cpu->slot table.
inline constexpr std::uint8_t unknown_cpu = 0xFF;

/// 1 + the largest id in /sys/devices/system/cpu/possible ("0-19", "0,2-5"),
/// or the configured CPU count if it cannot be read.
[[nodiscard]] std::size_t possible_cpu_count()
{
  std::size_t count = 0;
  if (std::FILE* f = std::fopen("/sys/devices/system/cpu/possible", "r"); f != nullptr) {
    char buf[4096]      = {};
    std::size_t const n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    unsigned long value = 0;
    bool in_number      = false;
    for (std::size_t i = 0; i <= n; ++i) {
      char const ch = i < n ? buf[i] : '\0';
      if (ch >= '0' && ch <= '9') {
        value     = value * 10 + static_cast<unsigned long>(ch - '0');
        in_number = true;
        continue;
      }
      if (in_number) { count = std::max<std::size_t>(count, value + 1); }
      value     = 0;
      in_number = false;
    }
  }
  if (count == 0) {
    count = static_cast<std::size_t>(std::max(::sysconf(_SC_NPROCESSORS_CONF), 1L));
  }
  return std::min<std::size_t>(count, std::size_t{1} << 16);
}

[[nodiscard]] std::uint64_t next_wrapper_id() noexcept
{
  return g_next_wrapper_id.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

struct numa_pinned_host_tcache_resource::route {
  pinned_host_tcache_resource* instance;
  pinned_host_tcache_resource::thread_cache** cache;  ///< nullptr beyond cached_nodes
  std::uint32_t slot;
};

numa_pinned_host_tcache_resource::numa_pinned_host_tcache_resource(
  pinned_host_mempool_resource& upstream, numa_pinned_host_tcache_config config)
  : _id(next_wrapper_id()), _config(std::move(config))
{
  auto const& listed =
    _config.numa_nodes.empty() ? upstream.config().numa_nodes : _config.numa_nodes;
  for (int const node : listed) {
    if (std::find(_nodes.begin(), _nodes.end(), node) == _nodes.end()) { _nodes.push_back(node); }
  }
  if (_nodes.empty()) {
    throw std::invalid_argument("numa_pinned_host_tcache_resource: no NUMA nodes configured");
  }
  for (int const node : _nodes) {
    if (node < -1 || node > max_node_id) {
      throw std::invalid_argument("numa_pinned_host_tcache_resource: invalid NUMA node id " +
                                  std::to_string(node));
    }
  }
  if (_nodes.size() > 254) {  // slots fit in a byte next to the unknown-CPU marker
    throw std::invalid_argument("numa_pinned_host_tcache_resource: more than 254 nodes");
  }
  // Build the sysfs cpu->node table now, not inside a later (noexcept) free.
  (void)numa_node_of_cpu(0);
  auto const index_of = [&](int node) -> std::ptrdiff_t {
    auto const it = std::find(_nodes.begin(), _nodes.end(), node);
    return it == _nodes.end() ? -1 : it - _nodes.begin();
  };
  int fallback = _config.fallback_numa_node;
  if (fallback < 0) {
    fallback = index_of(upstream.config().fallback_numa_node) >= 0
                 ? upstream.config().fallback_numa_node
                 : _nodes.front();
  } else if (index_of(fallback) < 0) {
    throw std::invalid_argument("numa_pinned_host_tcache_resource: fallback NUMA node " +
                                std::to_string(fallback) + " is not one of the configured nodes");
  }
  _config.fallback_numa_node = fallback;
  _fallback_slot             = static_cast<std::uint32_t>(index_of(fallback));

  // Instances first (an invalid tcache config throws here, before anything is shared).
  _instances.reserve(_nodes.size());
  for (int const node : _nodes) {
    _instances.push_back(
      std::make_unique<pinned_host_tcache_resource>(upstream, node, _config.tcache));
    _by_slot.push_back(_instances.back().get());
  }

  int const max_node = *std::max_element(_nodes.begin(), _nodes.end());
  _slot_by_node.assign(static_cast<std::size_t>(std::max(max_node, 0) + 1), _fallback_slot);
  for (std::size_t slot = 0; slot < _nodes.size(); ++slot) {
    if (_nodes[slot] >= 0) {
      _slot_by_node[static_cast<std::size_t>(_nodes[slot])] = static_cast<std::uint32_t>(slot);
    }
  }
  if (auto const minus_one = index_of(-1); minus_one >= 0) {
    _neg_slot = static_cast<std::uint32_t>(minus_one);
  } else {
    _neg_slot = _fallback_slot;
  }

  _migrating = _config.policy == numa_thread_policy::migrating_threads;
  _resolver  = _config.node_resolver;
  if (_migrating) {
    if (_config.use_rseq) {
      auto const where = detail::find_rseq();
      _rseq            = where.usable;
      _rseq_offset     = where.offset;
    }
    // Every possible CPU id (sparse layouts and offline CPUs included); CPUs
    // without a node now are marked unknown and take the cached path per call.
    std::size_t const n = possible_cpu_count();
    _slot_by_cpu.assign(n, unknown_cpu);
    for (std::size_t cpu = 0; cpu < n; ++cpu) {
      int const node = _config.cpu_node_override != nullptr
                         ? _config.cpu_node_override(static_cast<int>(cpu))
                         : numa_node_of_cpu(static_cast<int>(cpu));
      if (node >= 0) { _slot_by_cpu[cpu] = static_cast<std::uint8_t>(slot_of_node(node)); }
    }
  }
}

numa_pinned_host_tcache_resource::~numa_pinned_host_tcache_resource()
{
  // Two-phase teardown: the instances free each other's blocks, so no exiting
  // thread may hand caches back to any of them once one is being destroyed.
  for (auto const& instance : _instances) {
    instance->quiesce();
  }
  _by_slot.clear();
  _instances.clear();
}

std::uint32_t numa_pinned_host_tcache_resource::slot_of_node(int node) const noexcept
{
  if (node < 0) { return _neg_slot; }
  auto const n = static_cast<std::size_t>(node);
  return n < _slot_by_node.size() ? _slot_by_node[n] : _fallback_slot;
}

std::uint32_t numa_pinned_host_tcache_resource::resolve_slot_now() noexcept
{
  return slot_of_node(_resolver != nullptr ? _resolver() : refresh_thread_numa_node());
}

void* numa_pinned_host_tcache_resource::install_route() noexcept
{
  // The second entry in place (two wrappers alternating: no copying), else
  // install this wrapper in front and keep the previous front as second.
  routing_entry& second = t_routing.entries[1];
  if (second.id == _id) { return &second; }
  _routing_slow.fetch_add(1, std::memory_order_relaxed);
  routing_entry& front = t_routing.entries[0];
  second               = front;
  front                = routing_entry{};
  front.id             = _id;
  front.slot           = _migrating ? 0 : resolve_slot_now();
  return &front;
}

void numa_pinned_host_tcache_resource::store_cache(std::uint32_t slot) noexcept
{
  // Called after an instance slow path: find our entry again rather than
  // trusting a pointer taken before it (the slow path could, in principle,
  // have routed through another wrapper on this thread).
  for (auto& entry : t_routing.entries) {
    if (entry.id == _id) {
      entry.caches[slot] = _by_slot[slot]->local_cache();
      return;
    }
  }
}

inline numa_pinned_host_tcache_resource::route
numa_pinned_host_tcache_resource::route_call() noexcept
{
  routing_entry* e = &t_routing.entries[0];
  if (e->id != _id) [[unlikely]] { e = static_cast<routing_entry*>(install_route()); }
  std::uint32_t slot = e->slot;
  if (_migrating) {
    if (_resolver != nullptr) [[unlikely]] {
      slot = slot_of_node(_resolver());
    } else {
      int const cpu    = _rseq ? detail::rseq_cpu_at(_rseq_offset) : -1;
      std::uint8_t hit = unknown_cpu;
      if (static_cast<unsigned>(cpu) < _slot_by_cpu.size()) [[likely]] {
        hit = _slot_by_cpu[static_cast<std::size_t>(cpu)];
      }
      slot = hit != unknown_cpu
               ? hit
               : slot_of_node(cached_thread_numa_node(_config.numa_refresh_interval));
    }
  }
  return {_by_slot[slot], slot < cached_nodes ? &e->caches[slot] : nullptr, slot};
}

namespace {

/// The routed thread cache if it is still this thread's (it is not once the
/// thread's exit handed its heaps back); nullptr makes the instance look up or
/// create the thread's heap.
[[nodiscard]] inline pinned_host_tcache_resource::thread_cache* usable(
  pinned_host_tcache_resource::thread_cache** cache) noexcept
{
  auto* const c = *cache;
  return c != nullptr && c->owner_thread.load(std::memory_order_relaxed) == tc::thread_pointer()
           ? c
           : nullptr;
}

}  // namespace

// The routed cache belongs to the routed instance by construction (one per
// slot), so only its thread is checked before the instance's inline fast path.

void* numa_pinned_host_tcache_resource::allocate(::cuda::stream_ref stream,
                                                 std::size_t bytes,
                                                 std::size_t alignment)
{
  route const r = route_call();
  if (r.cache == nullptr) [[unlikely]] { return r.instance->allocate(stream, bytes, alignment); }
  if (auto* c = usable(r.cache); c != nullptr) [[likely]] {
    return r.instance->allocate_impl(c, stream.get(), false, bytes, alignment);
  }
  _routing_slow.fetch_add(1, std::memory_order_relaxed);
  void* ptr = r.instance->allocate_impl(nullptr, stream.get(), false, bytes, alignment);
  store_cache(r.slot);
  return ptr;
}

void numa_pinned_host_tcache_resource::deallocate(::cuda::stream_ref stream,
                                                  void* ptr,
                                                  std::size_t bytes,
                                                  std::size_t alignment) noexcept
{
  route const r = route_call();
  if (r.cache == nullptr) [[unlikely]] {
    r.instance->deallocate(stream, ptr, bytes, alignment);
    return;
  }
  if (auto* c = usable(r.cache); c != nullptr) [[likely]] {
    r.instance->deallocate_impl(c, stream.get(), false, ptr, bytes, alignment);
    return;
  }
  _routing_slow.fetch_add(1, std::memory_order_relaxed);
  r.instance->deallocate_impl(nullptr, stream.get(), false, ptr, bytes, alignment);
  store_cache(r.slot);
}

void* numa_pinned_host_tcache_resource::allocate_sync(std::size_t bytes, std::size_t alignment)
{
  route const r = route_call();
  if (r.cache == nullptr) [[unlikely]] { return r.instance->allocate_sync(bytes, alignment); }
  if (auto* c = usable(r.cache); c != nullptr) [[likely]] {
    return r.instance->allocate_impl(c, nullptr, true, bytes, alignment);
  }
  _routing_slow.fetch_add(1, std::memory_order_relaxed);
  void* ptr = r.instance->allocate_impl(nullptr, nullptr, true, bytes, alignment);
  store_cache(r.slot);
  return ptr;
}

void numa_pinned_host_tcache_resource::deallocate_sync(void* ptr,
                                                       std::size_t bytes,
                                                       std::size_t alignment) noexcept
{
  route const r = route_call();
  if (r.cache == nullptr) [[unlikely]] {
    r.instance->deallocate_sync(ptr, bytes, alignment);
    return;
  }
  if (auto* c = usable(r.cache); c != nullptr) [[likely]] {
    r.instance->deallocate_impl(c, nullptr, true, ptr, bytes, alignment);
    return;
  }
  _routing_slow.fetch_add(1, std::memory_order_relaxed);
  r.instance->deallocate_impl(nullptr, nullptr, true, ptr, bytes, alignment);
  store_cache(r.slot);
}

int numa_pinned_host_tcache_resource::refresh_thread_node() noexcept
{
  (void)route_call();  // make sure this thread has our entry
  if (_migrating) {
    if (_resolver == nullptr) { (void)refresh_thread_numa_node(); }
    return current_node();
  }
  for (auto& entry : t_routing.entries) {
    if (entry.id == _id) {
      entry.slot = resolve_slot_now();
      return _nodes[entry.slot];
    }
  }
  return current_node();
}

int numa_pinned_host_tcache_resource::current_node() noexcept
{
  route const r = route_call();
  for (std::size_t slot = 0; slot < _by_slot.size(); ++slot) {
    if (_by_slot[slot] == r.instance) { return _nodes[slot]; }
  }
  return _nodes[_fallback_slot];
}

pinned_host_tcache_resource& numa_pinned_host_tcache_resource::resource_for_node(
  int numa_node) noexcept
{
  return *_by_slot[slot_of_node(numa_node)];
}

numa_pinned_host_tcache_stats numa_pinned_host_tcache_resource::stats() const
{
  numa_pinned_host_tcache_stats out{};
  out.routing_slow_paths = _routing_slow.load(std::memory_order_relaxed);
  out.nodes.reserve(_nodes.size());
  for (std::size_t slot = 0; slot < _nodes.size(); ++slot) {
    auto s = _by_slot[slot]->stats();
    out.total += s;
    out.nodes.push_back({_nodes[slot], std::move(s)});
  }
  return out;
}

void numa_pinned_host_tcache_resource::trim()
{
  for (auto* instance : _by_slot) {
    instance->trim();
  }
}

}  // namespace memory
}  // namespace cucascade
