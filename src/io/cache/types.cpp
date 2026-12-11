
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

#include <cucascade/io/cache/types.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <rmm/aligned.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>

namespace cucascade::io::cache {

buffer_pool::buffer_pool(cucascade::memory::memory_reservation_manager& reservation_manager,
                         double floor_fraction,
                         double eviction_threshold_fraction)
{
  auto host_mrs = reservation_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (host_mrs.empty()) {
    throw std::invalid_argument("buffer_pool: no host memory resources provided");
  }

  // Also maps NaN to 0: std::clamp would pass it through.
  floor_fraction = floor_fraction > 0.0 ? std::min(floor_fraction, 1.0) : 0.0;
  eviction_threshold_fraction =
    eviction_threshold_fraction > 0.0 ? std::min(eviction_threshold_fraction, 1.0) : 0.0;

  // Chunk size is the host MR's block size; the floors below are whole chunks.
  _chunk_bytes =
    host_mrs.front()->get_memory_resource_of<cucascade::memory::Tier::HOST>()->get_block_size();

  // No memory is set aside here.  The floor is policy only: chunks are charged
  // to their HOST space when allocated, so an empty cache costs nothing.
  std::for_each(host_mrs.begin(), host_mrs.end(), [&](auto const* space) {
    auto const capacity = static_cast<double>(space->get_max_memory());
    auto const floor    = rmm::align_up(std::size_t(capacity * floor_fraction), _chunk_bytes);
    _numa_to_arena_index[space->get_device_id()] = _host_arenas.size();
    // Empty until somebody reserves staging: an empty reservation charges
    // nothing and every chunk allocated under it is charged like an unreserved
    // one.  The manager owns its spaces mutably; the span only exposes them const.
    auto reservation =
      const_cast<cucascade::memory::memory_space*>(space)->make_reservation_upto(0);
    _host_arenas.push_back(
      host_arena{space->get_device_id(),
                 space->template get_memory_resource_of<cucascade::memory::Tier::HOST>(),
                 std::move(reservation)});
    _arena_floor.push_back(floor);
    _floor_bytes += floor;
    _max_allowed_budget_for_prefetching +=
      rmm::align_down(std::size_t(capacity * eviction_threshold_fraction), _chunk_bytes);
  });
  _arena_chunks   = std::make_unique<std::atomic<std::size_t>[]>(_host_arenas.size());
  _arena_reserved = std::make_unique<std::atomic<std::size_t>[]>(_host_arenas.size());
}

buffer_pool::~buffer_pool() = default;

std::vector<std::byte*> buffer_pool::allocate_bulk_from(size_t n, int numa_node)
{
  if (n == 0) return {};
  auto it = _numa_to_arena_index.find(numa_node);
  if (it == _numa_to_arena_index.end()) return {};
  auto& arena = _host_arenas.at(it->second);
  try {
    // allocate_multiple_blocks throws rmm::out_of_memory on exhaustion rather
    // than returning empty, so an OOM here simply means this arena can't serve
    // the request.
    auto blocks = arena.mr->allocate_multiple_blocks(n * _chunk_bytes, arena.reservation.get());
    if (!blocks) return {};
    auto out = blocks->release_blocks();
    _arena_chunks[it->second].fetch_add(out.size(), std::memory_order_relaxed);
    _n_allocated_chunks.fetch_add(out.size(), std::memory_order_relaxed);
    return out;
  } catch (std::exception const&) {
    return {};
  }
}

std::vector<std::byte*> buffer_pool::allocate_bulk(size_t n, int& numa_node)
{
  if (n == 0) return {};

  // Start at the preferred NUMA's arena (if known) and wrap around so every
  // arena is tried before giving up — caching on a remote node still beats a
  // cache miss.
  size_t start = 0;
  if (auto it = _numa_to_arena_index.find(numa_node); it != _numa_to_arena_index.end()) {
    start = it->second;
  }

  for (size_t i = 0; i < _host_arenas.size(); ++i) {
    auto const index = (start + i) % _host_arenas.size();
    auto& arena      = _host_arenas.at(index);
    try {
      auto blocks = arena.mr->allocate_multiple_blocks(n * _chunk_bytes, arena.reservation.get());
      if (!blocks) continue;
      numa_node = arena.numa_id;
      auto out  = blocks->release_blocks();
      _arena_chunks[index].fetch_add(out.size(), std::memory_order_relaxed);
      _n_allocated_chunks.fetch_add(out.size(), std::memory_order_relaxed);
      return out;
    } catch (std::exception const&) {
      // This arena is exhausted; fall through to the next one.
      continue;
    }
  }
  return {};
}

void buffer_pool::deallocate_bulk(std::vector<std::byte*>&& out, int numa) noexcept
{
  deallocate_bulk(std::span<std::byte* const>(out), numa);
  out.clear();
}

void buffer_pool::deallocate_bulk(std::span<std::byte* const> blocks, int numa) noexcept
{
  if (blocks.empty()) return;
  auto const it = _numa_to_arena_index.find(numa);
  assert(it != _numa_to_arena_index.end() && "deallocate_bulk: no arena for this NUMA node");
  if (it == _numa_to_arena_index.end()) return;  // release builds drop the blocks (see header)
  auto const index = it->second;
  auto& arena      = _host_arenas[index];
  // Back to the MR they came from, under the reservation they were allocated
  // under: what was inside it frees room there, the rest is credited to the
  // HOST space.  Nothing on this path allocates.
  arena.mr->return_blocks(blocks, arena.reservation.get());
  _arena_chunks[index].fetch_sub(blocks.size(), std::memory_order_relaxed);
  _n_allocated_chunks.fetch_sub(blocks.size(), std::memory_order_relaxed);
}

std::size_t buffer_pool::releasable_bytes(int numa) const noexcept
{
  auto const it = _numa_to_arena_index.find(numa);
  if (it == _numa_to_arena_index.end()) { return 0; }
  auto const index = it->second;
  auto const held  = _arena_chunks[index].load(std::memory_order_relaxed) * _chunk_bytes;
  // Chunks inside the staging reservation give the space nothing back either.
  auto const kept =
    std::max(_arena_floor[index], _arena_reserved[index].load(std::memory_order_relaxed));
  return held > kept ? held - kept : 0;
}

std::size_t buffer_pool::reserve_staging(int numa, std::size_t bytes)
{
  auto const it = _numa_to_arena_index.find(numa);
  if (it == _numa_to_arena_index.end() || bytes == 0) { return 0; }
  auto const index = it->second;
  auto& arena      = _host_arenas[index];
  // Whole chunks; a request too large to round up is capped at the space's limit below anyway.
  auto const max_chunks = std::numeric_limits<std::size_t>::max() / _chunk_bytes;
  auto const want =
    std::min(bytes / _chunk_bytes + (bytes % _chunk_bytes != 0), max_chunks) * _chunk_bytes;

  std::lock_guard lock(_staging_mutex);
  // Growing is all or nothing, so halve the step on a refusal: a space under
  // pressure still grants what it has, to within one chunk.
  std::size_t granted = 0;
  for (auto step = want; step >= _chunk_bytes && granted < want;) {
    step = std::min(step, want - granted);
    if (arena.reservation->grow_by(step)) {
      granted += step;
    } else {
      step = step / 2 / _chunk_bytes * _chunk_bytes;
    }
  }
  _arena_reserved[index].fetch_add(granted, std::memory_order_relaxed);
  return granted;
}

void buffer_pool::release_staging(int numa, std::size_t bytes) noexcept
{
  auto const it = _numa_to_arena_index.find(numa);
  if (it == _numa_to_arena_index.end() || bytes == 0) { return; }
  auto const index = it->second;
  auto& arena      = _host_arenas[index];
  std::lock_guard lock(_staging_mutex);
  auto const reserved = _arena_reserved[index].load(std::memory_order_relaxed);
  auto const keep     = reserved - std::min(bytes, reserved);
  arena.mr->shrink_reservation_to(*arena.reservation, keep);
  _arena_reserved[index].store(keep, std::memory_order_relaxed);
}

std::size_t buffer_pool::reserved_staging_bytes(int numa) const noexcept
{
  auto const it = _numa_to_arena_index.find(numa);
  return it == _numa_to_arena_index.end()
           ? 0
           : _arena_reserved[it->second].load(std::memory_order_relaxed);
}

std::size_t buffer_pool::reserved_staging_bytes() const noexcept
{
  std::size_t total = 0;
  for (std::size_t i = 0; i < _host_arenas.size(); ++i) {
    total += _arena_reserved[i].load(std::memory_order_relaxed);
  }
  return total;
}

int buffer_pool::arena_numa_for(int numa) const noexcept
{
  return _numa_to_arena_index.contains(numa) ? numa : _host_arenas.front().numa_id;
}

std::size_t buffer_pool::releasable_bytes() const noexcept
{
  std::size_t total = 0;
  for (auto const& arena : _host_arenas) {
    total += releasable_bytes(arena.numa_id);
  }
  return total;
}

size_t buffer_pool::prefetching_floor_bytes() const noexcept { return _floor_bytes; }

size_t buffer_pool::max_allowed_budget_for_prefetching() const noexcept
{
  return _max_allowed_budget_for_prefetching;
}

size_t buffer_pool::max_system_wide_usage() const noexcept
{
  size_t total = 0;
  for (auto const& arena : _host_arenas) {
    total += arena.mr->get_total_allocated_bytes();
  }
  return total;
}

bool buffer_pool::should_start_evicting() const noexcept
{
  if (chunks_above_floor() == 0) { return false; }
  return max_system_wide_usage() > max_allowed_budget_for_prefetching();
}

std::size_t buffer_pool::chunks_above_floor() const noexcept
{
  // Per arena, like releasable_bytes: one NUMA node's surplus does not license
  // eviction from another's floor.
  return releasable_bytes() / _chunk_bytes;
}

}  // namespace cucascade::io::cache
